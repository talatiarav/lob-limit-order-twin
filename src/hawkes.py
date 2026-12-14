"""Multivariate Hawkes process with exponential kernels
    phi_ij(t) = alpha_ij * beta_ij * exp(-beta_ij t)         (alpha = branching matrix)
Convention: alpha[i, j] = excitation of type i by an event of type j.

* hawkes_nll         : the O(n) log-likelihood, one shared beta (as specified)
* nll_pair           : per-pair beta_ij (lazy per-entry decay, ~11 exp/event)
* fit_hawkes         : L-BFGS-B on log-parameters + spectral-radius penalty
* time_rescaling     : compensator increments (should be Exp(1)) for the QQ test
* Seasonality        : deterministic time-change so that a stationary Hawkes can be
                       fitted to a day with an intraday activity profile
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy import optimize, stats as sps

D = 6


# ----------------------------------------------------------------- likelihoods
@njit(cache=True)
def hawkes_nll(mu, alpha, beta, times, types, T):
    d = len(mu)
    R = np.zeros(d)          # R[j] = sum_k exp(-beta * (t - t_k^j))
    ll, last = 0.0, 0.0
    for n in range(len(times)):
        t, i = times[n], types[n]
        R *= np.exp(-beta * (t - last))
        lam = mu[i]
        for j in range(d):
            lam += alpha[i, j] * beta * R[j]
        ll += np.log(lam)
        R[i] += 1.0
        last = t
    ll -= mu.sum() * T
    for n in range(len(times)):
        j = types[n]
        c = 1.0 - np.exp(-beta * (T - times[n]))
        for i in range(d):
            ll -= alpha[i, j] * c
    return -ll


@njit(cache=True)
def nll_pair(mu, alpha, B, times, types, T):
    d = len(mu)
    R = np.zeros((d, d))
    tl = np.zeros((d, d))
    ll = 0.0
    for n in range(len(times)):
        t, i = times[n], types[n]
        lam = mu[i]
        for j in range(d):
            R[i, j] *= np.exp(-B[i, j] * (t - tl[i, j]))
            tl[i, j] = t
            lam += alpha[i, j] * B[i, j] * R[i, j]
        ll += np.log(lam)
        for a in range(d):
            R[a, i] *= np.exp(-B[a, i] * (t - tl[a, i]))
            tl[a, i] = t
            R[a, i] += 1.0
    ll -= mu.sum() * T
    for n in range(len(times)):
        j = types[n]
        for i in range(d):
            ll -= alpha[i, j] * (1.0 - np.exp(-B[i, j] * (T - times[n])))
    return -ll


@njit(cache=True)
def _total_shared(x, times, types, seg, Ts):
    mu = np.exp(x[:D])
    alpha = np.exp(x[D:D + D * D]).reshape(D, D)
    beta = np.exp(x[D + D * D])
    tot = 0.0
    for k in range(len(Ts)):
        tot += hawkes_nll(mu, alpha, beta, times[seg[k]:seg[k + 1]], types[seg[k]:seg[k + 1]], Ts[k])
    return tot


@njit(cache=True)
def _total_pair(x, times, types, seg, Ts):
    mu = np.exp(x[:D])
    alpha = np.exp(x[D:D + D * D]).reshape(D, D)
    B = np.exp(x[D + D * D:]).reshape(D, D)
    tot = 0.0
    for k in range(len(Ts)):
        tot += nll_pair(mu, alpha, B, times[seg[k]:seg[k + 1]], types[seg[k]:seg[k + 1]], Ts[k])
    return tot


@njit(cache=True, parallel=True)
def _grad_shared(x, times, types, seg, Ts, h):
    p = len(x)
    g = np.zeros(p)
    f0 = _total_shared(x, times, types, seg, Ts)
    for k in prange(p):
        xp = x.copy()
        xp[k] += h
        g[k] = (_total_shared(xp, times, types, seg, Ts) - f0) / h
    return f0, g


@njit(cache=True, parallel=True)
def _grad_pair(x, times, types, seg, Ts, h):
    p = len(x)
    g = np.zeros(p)
    f0 = _total_pair(x, times, types, seg, Ts)
    for k in prange(p):
        xp = x.copy()
        xp[k] += h
        g[k] = (_total_pair(xp, times, types, seg, Ts) - f0) / h
    return f0, g


# ------------------------------------------------------------------ time-rescaling
@njit(cache=True)
def compensator_increments(mu, alpha, B, times, types, T):
    """For each event, the compensator accumulated since the previous event of
    the SAME type.  Under the true model these are iid Exp(1).  Returns
    (increments, types_of_increments)."""
    d = len(mu)
    R = np.zeros((d, d))
    I = np.zeros((d, d))          # integral of alpha*B*R up to tl
    tl = np.zeros((d, d))
    prev = np.zeros(d)            # compensator at the previous event of each type
    seen = np.zeros(d, np.bool_)
    out = np.empty(len(times))
    ot = np.empty(len(times), np.int64)
    m = 0
    for n in range(len(times)):
        t, i = times[n], types[n]
        lam_int = mu[i] * t
        for j in range(d):
            dt = t - tl[i, j]
            e = np.exp(-B[i, j] * dt)
            I[i, j] += alpha[i, j] * R[i, j] * (1.0 - e)
            R[i, j] *= e
            tl[i, j] = t
            lam_int += I[i, j]
        if seen[i]:
            out[m] = lam_int - prev[i]
            ot[m] = i
            m += 1
        prev[i] = lam_int
        seen[i] = True
        for a in range(d):
            dt = t - tl[a, i]
            e = np.exp(-B[a, i] * dt)
            I[a, i] += alpha[a, i] * R[a, i] * (1.0 - e)
            R[a, i] *= e
            tl[a, i] = t
            R[a, i] += 1.0
    return out[:m], ot[:m]


def time_rescaling(fit, times, types, T):
    inc, ty = compensator_increments(fit.mu, fit.alpha, fit.Bmat, times, types, T)
    return [inc[ty == k] for k in range(D)]


# ------------------------------------------------------------------ fitting
@dataclass
class HawkesFit:
    mu: np.ndarray
    alpha: np.ndarray
    beta: object                 # float (shared) or (D,D) matrix
    nll: float
    n_events: int
    n_params: int
    mode: str
    converged: bool = True
    nit: int = 0

    @property
    def Bmat(self):
        return np.full((D, D), float(self.beta)) if np.isscalar(self.beta) or np.ndim(self.beta) == 0 \
            else np.asarray(self.beta, float)

    @property
    def rho(self):
        return float(np.max(np.abs(np.linalg.eigvals(self.alpha))))

    @property
    def aic(self):
        return 2 * self.n_params + 2 * self.nll

    @property
    def bic(self):
        return self.n_params * np.log(self.n_events) + 2 * self.nll

    def mean_rates(self):
        return np.linalg.solve(np.eye(D) - self.alpha, self.mu)


def pack_days(day_times, day_types, day_T):
    seg = np.r_[0, np.cumsum([len(t) for t in day_times])].astype(np.int64)
    return (np.concatenate(day_times).astype(np.float64), np.concatenate(day_types).astype(np.int64),
            seg, np.asarray(day_T, float))


def eval_nll(fit, day_times, day_types, day_T):
    tot = 0.0
    for t, ty, T in zip(day_times, day_types, day_T):
        tot += nll_pair(fit.mu, fit.alpha, fit.Bmat, t, ty, T)
    return tot


RHO_MAX = 0.98


def _penalty(x, n):
    a = np.exp(x[D:D + D * D]).reshape(D, D)
    rho = np.max(np.abs(np.linalg.eigvals(a)))
    return 1e3 * n * max(0.0, rho - RHO_MAX) ** 2


def fit_hawkes(day_times, day_types, day_T, mode="shared", init=None, maxiter=300, verbose=False):
    times, types, seg, Ts = pack_days(day_times, day_types, day_T)
    N = len(times)
    rates = np.bincount(types, minlength=D) / Ts.sum()
    if init is None:
        x0 = np.r_[np.log(0.4 * rates), np.log(np.full(D * D, 0.05)) + 0.0, np.log(5.0)]
        x0[D:D + D * D].reshape(D, D)[np.diag_indices(D)] = np.log(0.2)
    else:
        x0 = init.copy()
    if mode == "shared":
        total, gradf, nb = _total_shared, _grad_shared, 1
        lo_b, hi_b = np.log(0.05), np.log(500)
        if len(x0) != D + D * D + 1:
            x0 = np.r_[x0[:D + D * D], np.log(np.mean(np.exp(x0[D + D * D:])))]
    else:
        total, gradf, nb = _total_pair, _grad_pair, D * D
        if len(x0) == D + D * D + 1:
            x0 = np.r_[x0, np.full(D * D - 1, x0[-1])]
        lo_b, hi_b = np.log(0.05), np.log(500)
    bounds = ([(np.log(1e-4), np.log(5.0))] * D + [(np.log(1e-7), np.log(3.0))] * (D * D)
              + [(lo_b, hi_b)] * nb)
    cnt = [0]

    def fun(x):
        f, g = gradf(x, times, types, seg, Ts, 1e-6)
        pen = _penalty(x, N)
        if pen > 0:
            gp = np.zeros_like(x)
            for k in range(D, D + D * D):
                xp = x.copy(); xp[k] += 1e-6
                gp[k] = (_penalty(xp, N) - pen) / 1e-6
            g = g + gp
        cnt[0] += 1
        if verbose and cnt[0] % 20 == 0:
            print(f"  [{mode}] eval {cnt[0]} nll/N={f / N:.5f}", flush=True)
        return (f + pen) / N, g / N

    res = optimize.minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                            options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-7, maxcor=30))
    x = res.x
    mu = np.exp(x[:D])
    alpha = np.exp(x[D:D + D * D]).reshape(D, D)
    if mode == "shared":
        beta = float(np.exp(x[-1]))
        k = D + D * D + 1
    else:
        beta = np.exp(x[D + D * D:]).reshape(D, D)
        k = D + D * D + D * D
    nll = float(total(x, times, types, seg, Ts))
    fit = HawkesFit(mu, alpha, beta, nll, N, k, mode, bool(res.success), int(res.nit))
    fit.x = x
    return fit


# ------------------------------------------------------------------ seasonality
class Seasonality:
    """Piecewise-constant intraday rate profile s(t) with mean 1 over the window.
    Operational time tau(t) = int_0^t s(u) du; a Hawkes process is fitted and
    simulated in tau and mapped back with the inverse."""

    def __init__(self, t_lo, t_hi, bin_sec=300.0):
        self.t_lo, self.t_hi, self.bin = t_lo, t_hi, bin_sec
        self.edges = np.arange(t_lo, t_hi + bin_sec, bin_sec)
        self.edges[-1] = t_hi
        self.s = np.ones(len(self.edges) - 1)
        self._cum()

    def _cum(self):
        w = np.diff(self.edges)
        self.tau_edges = np.r_[0.0, np.cumsum(self.s * w)]
        self.T_op = self.tau_edges[-1]

    def fit(self, days):
        w = np.diff(self.edges)
        c = np.zeros(len(w))
        for d in days:
            c += np.histogram(d.ev["t"].values, self.edges)[0]
        s = c / w
        s = np.convolve(np.pad(s, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")   # mild smoothing
        self.s = s / (np.sum(s * w) / w.sum())
        self._cum()
        return self

    def to_op(self, t):
        return np.interp(t, self.edges, self.tau_edges)

    def from_op(self, tau):
        return np.interp(tau, self.tau_edges, self.edges)


# ------------------------------------------------------------------ plotting
def qq_plot(inc_by_type, names, ax_list=None, title=""):
    import matplotlib.pyplot as plt
    if ax_list is None:
        fig, ax_list = plt.subplots(2, 3, figsize=(11, 6.5))
        ax_list = ax_list.ravel()
    for k, ax in enumerate(ax_list):
        x = np.sort(inc_by_type[k])
        if len(x) == 0:
            continue
        q = sps.expon.ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
        ks = sps.kstest(x, "expon").statistic
        ax.plot(q, x, ".", ms=2)
        m = max(q.max(), x.max()) * 1.02
        ax.plot([0, m], [0, m], "k--", lw=1)
        ax.set_title(f"{names[k]}  KS={ks:.3f}", fontsize=9)
        ax.set_xlabel("Exp(1) quantile"); ax.set_ylabel("rescaled")
    return ax_list


def ks_exp(inc_by_type):
    return [float(sps.kstest(x, "expon").statistic) if len(x) > 10 else np.nan for x in inc_by_type]

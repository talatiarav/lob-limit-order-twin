"""The digital twin: Hawkes event clock + matching engine + empirical placement /
size / cancel models + optional state-dependent baselines.

    mode 1 (spec):  lambda_i(t) = mu_i * m_i(x) + sum_j alpha_ij beta_ij R_ij(t)
    mode 2       :  lambda_i(t) = m_i(x) * (mu_i + sum_j alpha_ij beta_ij R_ij(t)),   m_i = exp(theta_i.x + th0_i)
    x = [imbalance(level 1), log(bid depth5 / ref), log(ask depth5 / ref), min(spread-1, 3)]   (frozen between events)

Because x changes only at events, intensity only decays between events and
Ogata thinning with the current total as the upper bound stays valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize

from . import book as B
from . import data as D_
from . import hawkes as H
from .synth_market import BASE_TICK, TICK_LOBSTER, to_lobster

ND = 24                                  # placement offsets d = -3 .. 20
D_VALS = np.arange(-3, 21)
NC = 10                                  # cancel levels d = 0 .. 9
NFEAT = 4
MID0 = 2048


# =========================================================================== params
@dataclass
class TwinParams:
    mu: np.ndarray
    alpha: np.ndarray
    Bmat: np.ndarray
    theta: np.ndarray                    # (6, NFEAT)
    depth_ref: float
    place_p: np.ndarray                  # (3 spread buckets, ND)
    cancel_p: np.ndarray                 # (NC,)
    p_partial: float
    frac_samples: np.ndarray
    lim_sizes: np.ndarray
    mkt_sizes: np.ndarray
    seas: object = None
    state_mode: int = 2                  # 0 none | 1 multiplier on baseline mu only (spec) | 2 on whole intensity
    th0: np.ndarray = None               # (6,) intercepts keeping the mean multiplier at 1
    info: dict = field(default_factory=dict)

    def copy_with(self, **kw):
        import copy
        c = copy.copy(self)
        for k, v in kw.items():
            setattr(c, k, v)
        return c


# =========================================================================== calibration
@njit(cache=True)
def excitation_matrix(mu, alpha, B, times, types):
    d = len(mu)
    n = len(times)
    R = np.zeros((d, d))
    E = np.zeros((n, d))
    last = 0.0
    for k in range(n):
        t = times[k]
        dt = t - last
        for a in range(d):
            for b in range(d):
                R[a, b] *= np.exp(-B[a, b] * dt)
        for a in range(d):
            s = 0.0
            for b in range(d):
                s += alpha[a, b] * B[a, b] * R[a, b]
            E[k, a] = s
        j = types[k]
        for a in range(d):
            R[a, j] += 1.0
        last = t
    return E


def state_features(day, depth_ref):
    e = day.ev
    pre = day.pre
    db = pre[:, [3, 7, 11, 15, 19]].sum(1)
    da = pre[:, [1, 5, 9, 13, 17]].sum(1)
    x = np.stack([e["imb"].values,
                  np.clip(np.log(np.maximum(db, 1) / depth_ref), -2, 2),
                  np.clip(np.log(np.maximum(da, 1) / depth_ref), -2, 2),
                  np.clip(e["spread"].values - 1, 0, 3).astype(float)], 1)
    return x


def fit_state_dependence(days, fit, seas, depth_ref, mode=2, ridge=1e-3):
    """Multinomial partial likelihood of the event TYPE given an event occurs.
    mode 2: p(i) ~ e^{theta_i.x} (mu_i + E_i)            (offset-logit, convex)
    mode 1: p(i) ~ mu_i e^{theta_i.x} + E_i              (as in the brief)"""
    X, E, C = [], [], []
    for d in days:
        tau = seas.to_op(d.ev["t"].values) - seas.to_op(d.t_lo)
        c = d.ev["code"].values.astype(np.int64)
        E.append(excitation_matrix(fit.mu, fit.alpha, fit.Bmat, tau, c))
        X.append(state_features(d, depth_ref)); C.append(c)
    X, E, C = np.vstack(X), np.vstack(E), np.concatenate(C)
    mu = fit.mu
    n = len(C)
    onehot = np.eye(6)[C]

    def fun(th):
        th = th.reshape(6, NFEAT)
        m = np.exp(X @ th.T)
        if mode == 2:
            a = m * (mu[None, :] + E); da = a
        else:
            da = mu[None, :] * m; a = da + E
        tot = a.sum(1)
        ll = np.log(a[np.arange(n), C]).sum() - np.log(tot).sum()
        w = onehot / a - (1.0 / tot)[:, None]
        g = np.einsum("nk,nf->kf", w * da, X)
        return -(ll) / n + ridge * (th ** 2).sum(), (-g / n + 2 * ridge * th).ravel()

    res = optimize.minimize(fun, np.zeros(6 * NFEAT), jac=True, method="L-BFGS-B",
                            bounds=[(-4, 4)] * (6 * NFEAT))
    th = res.x.reshape(6, NFEAT)
    ll0 = fun(np.zeros(6 * NFEAT))[0]
    th0 = -np.log(np.exp(X @ th.T).mean(0))            # keep the average multiplier at 1
    return th, th0, dict(ll_gain_per_event=float(ll0 - res.fun))


def fit_placement(days):
    ev = pd.concat([d.ev for d in days])
    ev = ev[ev["code"].isin([2, 3])]
    spr = ev["spread"].values
    bucket = np.clip(spr, 1, 3) - 1
    dd = np.clip(ev["dist"].values, -3, 20)
    cnt = np.zeros((3, ND))
    for b in range(3):
        cnt[b] = np.bincount((dd[bucket == b] + 3).astype(int), minlength=ND)[:ND]
    P = np.zeros_like(cnt)
    gammas = []
    for b in range(3):
        c = cnt[b] if cnt[b].sum() > 500 else cnt.sum(0)
        p = c / c.sum()
        tail_mass = p[D_VALS >= 6].sum()
        dv = np.arange(3, 13)
        pv = p[dv + 3]
        ok = pv > 0
        gam = -np.polyfit(np.log(dv[ok]), np.log(pv[ok]), 1)[0] if ok.sum() >= 3 else 2.0
        gam = float(np.clip(gam, 0.5, 6.0))
        gammas.append(gam)
        tail = np.zeros(ND)
        tv = D_VALS >= 6
        w = D_VALS[tv].astype(float) ** (-gam)
        tail[tv] = tail_mass * w / w.sum()
        q = p.copy()
        q[tv] = tail[tv]
        P[b] = q / q.sum()
    return P, gammas


def fit_cancel_level(days):
    ev = pd.concat([d.ev for d in days])
    ev = ev[ev["code"].isin([4, 5])]
    dd = ev["dist"].values
    dd = dd[(dd >= 0) & (dd < NC)]
    p = np.bincount(dd.astype(int), minlength=NC)[:NC].astype(float)
    return p / p.sum()


def calibrate_twin(fit_days, fit, seas, state_mode=2) -> TwinParams:
    ev = pd.concat([d.ev for d in fit_days])
    pre = np.vstack([d.pre for d in fit_days])
    depth_ref = float(np.mean(np.r_[pre[:, [3, 7, 11, 15, 19]].sum(1), pre[:, [1, 5, 9, 13, 17]].sum(1)]))
    place_p, gam = fit_placement(fit_days)
    cancel_p = fit_cancel_level(fit_days)
    canc = ev[ev["code"].isin([4, 5])]
    p_partial = float((canc["raw_type"] == 2).mean())
    fr = ev["cancel_frac"].dropna().values
    fr = np.clip(fr, 0.01, 0.99) if len(fr) else np.array([0.5])
    lim = ev.loc[ev["code"].isin([2, 3]), "size"].values.astype(np.int64)
    mkt = ev.loc[ev["code"].isin([0, 1]), "size"].values.astype(np.int64)
    if state_mode:
        theta, th0, info = fit_state_dependence(fit_days, fit, seas, depth_ref, mode=state_mode)
    else:
        theta, th0, info = np.zeros((6, NFEAT)), np.zeros(6), {}
    info["tail_gamma"] = gam
    return TwinParams(fit.mu.copy(), fit.alpha.copy(), fit.Bmat.copy(), theta, depth_ref, place_p, cancel_p,
                      p_partial, fr, lim, mkt, seas, state_mode, th0, info)


# =========================================================================== simulator
@njit(cache=True)
def _cat(p):
    u = np.random.random()
    acc = 0.0
    for k in range(len(p)):
        acc += p[k]
        if u <= acc:
            return k
    return len(p) - 1


@njit(cache=True)
def seed_book(ORD, LVL, META, MSG, lim_sizes, mid, nlev):
    for k in range(nlev):
        for _ in range(2):
            B.add_order(ORD, LVL, META, MSG, 0.0, B.BID, mid - 1 - k, lim_sizes[np.random.randint(0, len(lim_sizes))], 0)
            B.add_order(ORD, LVL, META, MSG, 0.0, B.ASK, mid + k, lim_sizes[np.random.randint(0, len(lim_sizes))], 0)


@njit(cache=True)
def _features(LVL, META, depth_ref, x):
    bb, ba = META[B.M_BB], META[B.M_BA]
    sb = LVL[B.BID, bb, 2] if bb >= 0 else 0
    sa = LVL[B.ASK, ba, 2] if ba < META[B.M_G] else 0
    x[0] = (sb - sa) / max(1.0, float(sb + sa))
    db = max(1.0, float(B.depth_top(LVL, META, B.BID, 5)))
    da = max(1.0, float(B.depth_top(LVL, META, B.ASK, 5)))
    x[1] = min(2.0, max(-2.0, np.log(db / depth_ref)))
    x[2] = min(2.0, max(-2.0, np.log(da / depth_ref)))
    x[3] = min(3.0, max(0.0, float(META[B.M_BA] - META[B.M_BB] - 1)))


@njit(cache=True)
def _apply_event(typ, t, ORD, LVL, META, MSG, place_p, cancel_p, p_partial, frac_samples,
                 lim_sizes, mkt_sizes, cprob):
    bb, ba = META[B.M_BB], META[B.M_BA]
    spread = max(1, ba - bb)
    if typ <= 1:
        B.market_order(ORD, LVL, META, MSG, t, 1 if typ == 0 else 0, mkt_sizes[np.random.randint(0, len(mkt_sizes))], 0)
    elif typ <= 3:
        row = place_p[min(spread, 3) - 1]
        # zero offsets that would cross: improvement d=-k needs k <= spread-1
        tot = 0.0
        for k in range(ND):
            dv = k - 3
            cprob[k] = row[k] if (dv >= 0 or -dv <= spread - 1) else 0.0
            tot += cprob[k]
        u = np.random.random() * tot
        acc = 0.0
        kk = ND - 1
        for k in range(ND):
            acc += cprob[k]
            if u <= acc:
                kk = k
                break
        d = kk - 3
        sz = lim_sizes[np.random.randint(0, len(lim_sizes))]
        if typ == 2:
            B.add_order(ORD, LVL, META, MSG, t, B.BID, bb - d, sz, 0)
        else:
            B.add_order(ORD, LVL, META, MSG, t, B.ASK, ba + d, sz, 0)
    else:
        side = B.BID if typ == 4 else B.ASK
        tot = 0.0
        for k in range(NC):
            px = bb - k if side == B.BID else ba + k
            ok = px >= 0 and px < META[B.M_G] and LVL[side, px, 2] > 0
            cprob[k] = cancel_p[k] if ok else 0.0
            tot += cprob[k]
        if tot <= 0.0:
            return
        u = np.random.random() * tot
        acc = 0.0
        kk = NC - 1
        for k in range(NC):
            acc += cprob[k]
            if u <= acc:
                kk = k
                break
        px = bb - kk if side == B.BID else ba + kk
        o = B.pick_order(ORD, LVL, side, px, np.random.random(), 1)     # never cancel the agent's orders
        if o < 0:
            return
        if np.random.random() < p_partial and ORD[o, 1] > 1:
            f = frac_samples[np.random.randint(0, len(frac_samples))]
            q = max(1, min(ORD[o, 1] - 1, int(f * ORD[o, 1])))
            B.cancel_order(ORD, LVL, META, MSG, t, o, q)
        else:
            B.cancel_order(ORD, LVL, META, MSG, t, o, 0)
    B.ensure_two_sided(ORD, LVL, META, MSG, t, 500)


@njit(cache=True)
def advance(t_end, S, Rm, mu, alpha, Bm, theta, th0, use_state, depth_ref, place_p, cancel_p, p_partial,
            frac_samples, lim_sizes, mkt_sizes, ORD, LVL, META, MSG, SNAP, EVT, L, log_snap):
    """Run the Hawkes/thinning loop until the clock S[0] passes t_end.
    S = [clock, n_events]; Rm = (6,6) excitation state at S[0]."""
    x = np.zeros(NFEAT)
    lam = np.zeros(6)
    cprob = np.zeros(max(ND, NC))
    snap = np.zeros(4 * L, np.int64)
    t = S[0]
    nev = int(S[1])
    while True:
        if use_state > 0:
            _features(LVL, META, depth_ref, x)
        mult = np.ones(6)
        for i in range(6):
            if use_state > 0:
                sx = th0[i]
                for f in range(NFEAT):
                    sx += theta[i, f] * x[f]
                mult[i] = min(5.0, max(0.2, np.exp(sx)))
        tot = 0.0
        for i in range(6):
            e = 0.0
            for j in range(6):
                e += alpha[i, j] * Bm[i, j] * Rm[i, j]
            if use_state == 1:
                lam[i] = mu[i] * mult[i] + e
            else:
                lam[i] = mult[i] * (mu[i] + e)
            tot += lam[i]
        typ = -1
        while typ < 0:
            w = np.random.exponential(1.0 / tot)
            if t + w >= t_end:
                # advance excitation state to t_end and stop (clock = t_end)
                for a in range(6):
                    for b in range(6):
                        Rm[a, b] *= np.exp(-Bm[a, b] * (t_end - t))
                S[0] = t_end
                S[1] = nev
                return nev
            t += w                                          # advance by EVERY candidate, rejected or not
            new_tot = 0.0
            for i in range(6):
                e = 0.0
                for j in range(6):
                    Rm[i, j] *= np.exp(-Bm[i, j] * w)
                for j in range(6):
                    e += alpha[i, j] * Bm[i, j] * Rm[i, j]
                if use_state == 1:
                    lam[i] = mu[i] * mult[i] + e
                else:
                    lam[i] = mult[i] * (mu[i] + e)
                new_tot += lam[i]
            if np.random.random() * tot <= new_tot:
                u = np.random.random() * new_tot
                acc = 0.0
                typ = 5
                for i in range(6):
                    acc += lam[i]
                    if u <= acc:
                        typ = i
                        break
            else:
                tot = new_tot                              # tighten the bound (intensity only decays)
        k0 = META[B.M_MSG]
        _apply_event(typ, t, ORD, LVL, META, MSG, place_p, cancel_p, p_partial, frac_samples,
                     lim_sizes, mkt_sizes, cprob)
        for a in range(6):
            Rm[a, typ] += 1.0
        k1 = META[B.M_MSG]
        if log_snap == 1 and k1 > k0:
            B.snapshot(LVL, META, snap, L)
            for r in range(k0, k1):
                SNAP[r, :] = snap
            if nev < EVT.shape[0]:
                EVT[nev] = typ
        nev += 1
        S[0] = t
        S[1] = nev
        if k1 >= MSG.shape[0] - 64:
            return nev


class TwinSim:
    """Persistent simulator state (used both for whole-day scorecard runs and for
    step-wise RL / agent interaction)."""

    def __init__(self, params: TwinParams, seed=0, max_rows=900_000, L=5):
        self.p = params
        self.L = L
        self.book = B.Book(max_orders=max_rows, max_msgs=max_rows, G=4096)
        self.snap = np.zeros((max_rows if True else 1, 4 * L), np.int64)
        self.evt = np.zeros(max_rows, np.int64)
        self.reset(seed)

    def reset(self, seed, warm=0.0, snap=True):
        bk = self.book
        bk.LVL[:, :, 0] = -1; bk.LVL[:, :, 1] = -1; bk.LVL[:, :, 2] = 0
        bk.META[:] = 0
        bk.META[B.M_BB] = -1; bk.META[B.M_BA] = bk.G; bk.META[B.M_G] = bk.G
        B.seed_nb(seed)
        seed_book(bk.ORD, bk.LVL, bk.META, bk.MSG, self.p.lim_sizes, MID0, 12)
        bk.META[B.M_MSG] = 0
        self.S = np.zeros(2)
        self.R = np.zeros((6, 6))
        self.log_snap = 1 if snap else 0
        if warm > 0:
            self.run_to(warm, log=False)
            bk.META[B.M_MSG] = 0
            self.S[1] = 0

    def run_to(self, t_end, log=True):
        p, bk = self.p, self.book
        return advance(float(t_end), self.S, self.R, p.mu, p.alpha, p.Bmat, p.theta, p.th0,
                       int(p.state_mode), p.depth_ref, p.place_p, p.cancel_p, p.p_partial,
                       p.frac_samples, p.lim_sizes, p.mkt_sizes, bk.ORD, bk.LVL, bk.META, bk.MSG,
                       self.snap, self.evt, self.L, self.log_snap if log else 0)


def simulate_day(params: TwinParams, seed, T_real, t_lo, warm=600.0, L=5) -> D_.Day:
    """One independent simulated day, returned as a Day through the SAME loader as real data."""
    seas = params.seas
    sim = TwinSim(params, seed, L=L)
    sim.reset(seed, warm=warm, snap=True)
    sim.S[0] = 0.0
    sim.log_snap = 1
    # clock continues from warm: restart the clock at 0 for the logged day
    sim.S[:] = 0.0
    sim.run_to(seas.T_op if seas is not None else T_real)
    bk = sim.book
    n = int(bk.META[B.M_MSG])
    msg, snap = bk.MSG[:n].copy(), sim.snap[:n].copy()
    tau = msg[:, 0]
    msg[:, 0] = seas.from_op(tau) if seas is not None else tau + t_lo
    m, s = to_lobster(msg, snap, L)
    t_hi = t_lo + T_real
    day = D_.build_day(m, s, f"twin-{seed}", t_open=t_lo, t_close=t_hi, trim=0.0, L=L, jitter_seed=seed,
                       source="twin")
    day.t_lo, day.t_hi = t_lo, t_hi
    return day


def simulate_days(params, n_days, T_real, t_lo, seed0=1000, L=5):
    return [simulate_day(params, seed0 + k, T_real, t_lo, L=L) for k in range(n_days)]

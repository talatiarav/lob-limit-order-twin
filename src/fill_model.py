"""Step 6 - data-science models trained on twin data vs real data.

A. Fill probability of a limit order placed at the best price (queue model, labelled
   identically on real and twin event streams).
B. Sign of the next mid-price change from imbalance + recent flow.
The key experiment: train on TWIN, test on REAL held-out; compare with train on REAL.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve

ORDER_SIZES = np.array([100, 200, 500])
TAU = 5.0
FEATS_A = ["queue_ahead", "order_size", "imbalance", "spread", "flow20", "flow100", "tod", "tod_sq", "side"]
FEATS_B = ["imb1", "imb_depth3", "spread", "flow10", "flow50", "flow200", "tod", "tod_sq"]


# ------------------------------------------------------------------ A: fill labels
@njit(cache=True)
def _fill_labels(t, code, size, px, px_last, pre, idx, sides, osz, tau, post_best_px, post_best_sz, L):
    """sides: 0 = bid order, 1 = ask order. Returns 0/1 'fully filled within tau'."""
    n = len(t)
    out = np.zeros(len(idx), np.int8)
    for q in range(len(idx)):
        i = idx[q]
        s = sides[q]
        p = post_best_px[q]
        ahead = float(post_best_sz[q])
        need = float(osz[q])
        t_end = t[i] + tau
        j = i + 1
        filled = 0
        while j < n and t[j] <= t_end:
            c = code[j]
            if s == 0:
                hit = (c == 1)               # market sell hits bids
                canc = (c == 4)
            else:
                hit = (c == 0)
                canc = (c == 5)
            if hit:
                if s == 0:
                    through = px_last[j] < p
                    at_touch = px[j] == p
                else:
                    through = px_last[j] > p
                    at_touch = px[j] == p
                if through:
                    filled = 1
                    break
                if at_touch:
                    ahead -= size[j]
                    if ahead + need <= 0.0:
                        filled = 1
                        break
            elif canc and px[j] == p:
                # pro-rata: the cancelled order was ahead of us with prob ahead/level
                lvl = 0.0
                if s == 0:
                    for k in range(L):
                        if pre[j, 4 * k + 2] == p:
                            lvl = float(pre[j, 4 * k + 3])
                else:
                    for k in range(L):
                        if pre[j, 4 * k] == p:
                            lvl = float(pre[j, 4 * k + 1])
                if lvl > 0:
                    ahead -= size[j] * max(0.0, ahead) / lvl
            j += 1
        out[q] = filled
    return out


def _tod(day, t):
    f = (t - day.t_lo) / (day.t_hi - day.t_lo)
    return f, (f - 0.5) ** 2


def _flow(ev_code, size, k):
    """rolling sum over the previous k events of signed market-order volume (buy +, sell -), /1000"""
    v = np.where(ev_code == 0, size, np.where(ev_code == 1, -size, 0)).astype(float) / 1000.0
    c = np.cumsum(np.r_[0.0, v])
    idx = np.arange(1, len(v) + 1)
    lo = np.maximum(idx - k, 0)
    return c[idx] - c[lo]


def build_fill_dataset(day, stride=25, seed=0):
    ev = day.ev
    n = len(ev)
    rng = np.random.default_rng(seed)
    base = np.arange(200, n - 400, stride) + rng.integers(0, stride, len(np.arange(200, n - 400, stride)))
    base = base[base < n - 400]
    idx = np.repeat(base, 2)
    sides = np.tile([0, 1], len(base))
    osz = rng.choice(ORDER_SIZES, len(idx))
    post = day.post
    bpx, bsz = post[idx, 2], post[idx, 3]
    apx, asz = post[idx, 0], post[idx, 1]
    p = np.where(sides == 0, bpx, apx)
    q0 = np.where(sides == 0, bsz, asz)
    y = _fill_labels(ev["t"].values, ev["code"].values.astype(np.int64), ev["size"].values.astype(np.int64),
                     ev["px"].values.astype(np.int64), ev["px_last"].values.astype(np.int64),
                     day.pre.astype(np.int64), idx.astype(np.int64), sides.astype(np.int64),
                     osz.astype(np.int64), TAU, p.astype(np.int64), q0.astype(np.int64), 10 if day.pre.shape[1] >= 40 else 5)
    own = np.where(sides == 0, bsz, asz).astype(float)
    oth = np.where(sides == 0, asz, bsz).astype(float)
    imb = (own - oth) / np.maximum(own + oth, 1)
    f20, f100 = _flow(ev["code"].values, ev["size"].values, 20), _flow(ev["code"].values, ev["size"].values, 100)
    sgn = np.where(sides == 0, -1.0, 1.0)             # pressure TOWARD our quote (sells hit bids)
    spread = (apx - bpx).astype(float)
    tod, tod2 = _tod(day, ev["t"].values[idx])
    X = np.column_stack([own / 100.0, osz / 100.0, imb, spread, sgn * f20[idx], sgn * f100[idx], tod, tod2, sides])
    return X, y.astype(int), idx


# ------------------------------------------------------------------ B: direction
def build_direction_dataset(day, stride=10, seed=0):
    ev = day.ev
    n = len(ev)
    mid = ev["mid_post"].values
    chg = np.flatnonzero(np.r_[False, mid[1:] != mid[:-1]])
    rng = np.random.default_rng(seed)
    idx = np.arange(300, n - 300, stride)
    j = np.searchsorted(chg, idx, side="right")
    ok = j < len(chg)
    idx, j = idx[ok], j[ok]
    nxt = chg[j]
    y = (mid[nxt] > mid[nxt - 1]).astype(int)
    post = day.post
    bsz, asz = post[idx, 3].astype(float), post[idx, 1].astype(float)
    imb1 = (bsz - asz) / np.maximum(bsz + asz, 1)
    b3 = post[idx][:, [3, 7, 11]].sum(1).astype(float); a3 = post[idx][:, [1, 5, 9]].sum(1).astype(float)
    imb3 = (b3 - a3) / np.maximum(b3 + a3, 1)
    spread = (post[idx, 0] - post[idx, 2]).astype(float)
    code, size = ev["code"].values, ev["size"].values
    tod, tod2 = _tod(day, ev["t"].values[idx])
    X = np.column_stack([imb1, imb3, spread, _flow(code, size, 10)[idx], _flow(code, size, 50)[idx],
                         _flow(code, size, 200)[idx], tod, tod2])
    return X, y, idx


def stack(days, builder, **kw):
    Xs, ys, ds = [], [], []
    for k, d in enumerate(days):
        X, y, _ = builder(d, seed=k, **kw)
        Xs.append(X); ys.append(y); ds.append(np.full(len(y), k))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ds)


def make_models():
    return {"logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
            "hgb": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=4,
                                                  l2_regularization=1.0, random_state=0)}


def auc_cal(model, X, y, bins=10):
    p = model.predict_proba(X)[:, 1]
    fr, mp = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return dict(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                cal_pred=mp, cal_obs=fr, base_rate=float(y.mean()))


def paired_gap_ci(m_real, m_twin, X, y, n_boot=300, seed=0):
    """95% bootstrap CI of AUC(real-trained) - AUC(twin-trained) on the same resampled test rows."""
    pr, pt = m_real.predict_proba(X)[:, 1], m_twin.predict_proba(X)[:, 1]
    rng = np.random.default_rng(seed)
    g = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        g.append(roc_auc_score(y[i], pr[i]) - roc_auc_score(y[i], pt[i]))
    return [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]


def blockwise_cv_auc(model_fn, X, y, k=5):
    """contiguous time blocks (data is time-ordered): train on k-1 blocks, test on the held-out block."""
    n = len(y)
    edges = np.linspace(0, n, k + 1).astype(int)
    aucs = []
    for b in range(k):
        te = np.arange(edges[b], edges[b + 1])
        tr = np.r_[np.arange(0, max(edges[b] - 50, 0)), np.arange(min(edges[b + 1] + 50, n), n)]   # small purge gap
        m = model_fn().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def run_experiment(twin_days, real_fit_days, real_test_days):
    """Returns nested dict res[task][train_source][model] -> metrics on REAL held-out days."""
    res = {}
    for task, builder, kw, names in (("A_fill", build_fill_dataset, dict(stride=25), FEATS_A),
                                     ("B_direction", build_direction_dataset, dict(stride=10), FEATS_B)):
        Xt, yt, _ = stack(twin_days, builder, **kw)
        Xr, yr, _ = stack(real_fit_days, builder, **kw)
        Xh, yh, _ = stack(real_test_days, builder, **kw)
        h = len(twin_days) // 2
        Xa, ya, _ = stack(twin_days[:h], builder, **kw)
        Xb, yb, _ = stack(twin_days[h:], builder, **kw)
        res[task] = dict(features=names, n=dict(twin=len(yt), real_fit=len(yr), real_test=len(yh)),
                         base_rate=dict(twin=float(yt.mean()), real_fit=float(yr.mean()), real_test=float(yh.mean())))
        for mname, mk in make_models().items():
            twin_m = make_models()[mname].fit(Xt, yt)
            real_m = make_models()[mname].fit(Xr, yr)
            ref_m = make_models()[mname].fit(Xa, ya)
            r = dict(twin_on_real=auc_cal(twin_m, Xh, yh), real_on_real=auc_cal(real_m, Xh, yh),
                     twin_on_twin=auc_cal(ref_m, Xb, yb))
            r["gap_auc"] = r["real_on_real"]["auc"] - r["twin_on_real"]["auc"]
            r["gap_ci95"] = paired_gap_ci(real_m, twin_m, Xh, yh)
            r["blockcv_real_test"] = blockwise_cv_auc(lambda m=mname: make_models()[m], Xh, yh, 5)
            res[task][mname] = r
    return res

"""Empirical target statistics (Step 2). The SAME functions are applied to real
days and to twin-generated days, so any difference is a model difference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .data import Day, BIG

SIG_DTS = np.array([1, 2, 5, 10, 30, 60, 120, 300])
RET_HORIZONS = (1, 10, 60)
ACF_MAXLAG = 1000
SIZE_BINS = np.array([0, 100, 200, 300, 500, 1000, 2000, 10 ** 9])
IMB_BINS = np.linspace(-1, 1, 11)
IMPACT_SEC = 5.0


def grid_state(day: Day, dt=1.0):
    """State sampled on a regular grid: index of last event <= grid time."""
    g = day.t_lo + np.arange(0, int(day.T // dt)) * dt
    idx = np.searchsorted(day.ev["t"].values, g, side="right") - 1
    ok = idx >= 0
    return g[ok], idx[ok]


def spread_samples(day):
    g, idx = grid_state(day)
    e = day.ev
    return (e["ask_px_post"].values[idx] - e["bid_px_post"].values[idx]).astype(int)


def book_shape(day, nlev=5):
    g, idx = grid_state(day)
    post = day.post[idx]
    bid = np.stack([post[:, 4 * k + 3] for k in range(nlev)], 1).mean(0)
    ask = np.stack([post[:, 4 * k + 1] for k in range(nlev)], 1).mean(0)
    return bid, ask


def event_rates(day):
    return np.bincount(day.ev["code"].values, minlength=6) / day.T


def interarrivals(day):
    t, c = day.ev["t"].values, day.ev["code"].values
    return [np.diff(t[c == k]) for k in range(6)]


def signed_flow_acf(day, maxlag=ACF_MAXLAG):
    c = day.ev["code"].values
    s = np.where(c == 0, 1.0, np.where(c == 1, -1.0, 0.0))[c <= 1]
    x = s - s.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:maxlag + 1]
    return ac[1:] / ac[0]


def mid_on_grid(day, dt=1.0):
    g, idx = grid_state(day, dt)
    e = day.ev
    return g, 0.5 * (e["ask_px_post"].values[idx] + e["bid_px_post"].values[idx])


def returns(day, horizon):
    g, m = mid_on_grid(day, 1.0)
    h = int(horizon)
    return m[h:] - m[:-h]


def signature(day):
    g, m = mid_on_grid(day, 1.0)
    out = []
    for d in SIG_DTS:
        r = m[int(d)::int(d)] - m[:-int(d):int(d)][:len(m[int(d)::int(d)])]
        out.append(np.sum(r ** 2) / (len(r) * d))      # variance per second
    return np.array(out)


def price_impact(day, horizon=IMPACT_SEC):
    """Mean signed mid move (ticks) `horizon` s after a market order, by size bin."""
    e = day.ev
    t = e["t"].values
    mo = np.flatnonzero(e["code"].values <= 1)
    sign = np.where(e["code"].values[mo] == 0, 1.0, -1.0)
    mid_pre = e["mid"].values[mo]
    j = np.searchsorted(t, t[mo] + horizon, side="right") - 1
    ok = j < len(t) - 1
    mid_fut = 0.5 * (e["ask_px_post"].values[j] + e["bid_px_post"].values[j])
    move = sign * (mid_fut - mid_pre)
    size = e["size"].values[mo]
    b = np.digitize(size, SIZE_BINS) - 1
    sums = np.zeros(len(SIZE_BINS) - 1)
    cnt = np.zeros_like(sums)
    sq = np.zeros_like(sums)
    for k in range(len(sums)):
        sel = ok & (b == k)
        cnt[k] = sel.sum()
        sums[k] = move[sel].sum()
        sq[k] = (move[sel] ** 2).sum()
    return sums, cnt, sq


def imbalance_vs_move(day, dt=1.0):
    g, idx = grid_state(day, dt)
    e = day.ev
    bs, as_ = e["bid_sz_post"].values[idx], e["ask_sz_post"].values[idx]
    imb = (bs - as_) / np.maximum(bs + as_, 1)
    mid = 0.5 * (e["ask_px_post"].values[idx] + e["bid_px_post"].values[idx])
    mv = mid[1:] - mid[:-1]
    imb = imb[:-1]
    b = np.clip(np.digitize(imb, IMB_BINS) - 1, 0, len(IMB_BINS) - 2)
    s = np.bincount(b, weights=mv, minlength=len(IMB_BINS) - 1)
    n = np.bincount(b, minlength=len(IMB_BINS) - 1).astype(float)
    return s, n


def compute_stats(days, max_samples=300_000):
    """Pool/average per-day statistics into one dict (the 'scorecard targets')."""
    rng = np.random.default_rng(0)
    S = {"n_days": len(days)}
    sp = np.concatenate([spread_samples(d) for d in days])
    S["spread_samples"] = sp
    S["spread_pmf"] = np.bincount(np.clip(sp, 0, 10), minlength=11)[1:] / len(sp)
    bb, aa = zip(*[book_shape(d) for d in days])
    S["book_bid"], S["book_ask"] = np.mean(bb, 0), np.mean(aa, 0)
    S["rates"] = np.mean([event_rates(d) for d in days], 0)
    ia = [interarrivals(d) for d in days]
    S["interarrival"] = [np.concatenate([x[k] for x in ia]) for k in range(6)]
    S["acf"] = np.mean([signed_flow_acf(d) for d in days], 0)
    S["ret"], S["kurt"], S["ret_std"] = {}, {}, {}
    for h in RET_HORIZONS:
        r = np.concatenate([returns(d, h) for d in days])
        S["ret"][h] = r
        S["kurt"][h] = float(sps.kurtosis(r, fisher=True))
        S["ret_std"][h] = float(r.std())
    S["sig_dt"] = SIG_DTS
    S["sig"] = np.mean([signature(d) for d in days], 0)
    imp = [price_impact(d) for d in days]
    sums, cnt, sq = (sum(x[i] for x in imp) for i in range(3))
    S["imp_edges"] = SIZE_BINS
    S["imp_n"] = cnt
    S["imp_mean"] = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
    S["imp_se"] = np.sqrt(np.maximum(sq / np.maximum(cnt, 1) - S["imp_mean"] ** 2, 0) / np.maximum(cnt, 1))
    im = [imbalance_vs_move(d) for d in days]
    s, n = sum(x[0] for x in im), sum(x[1] for x in im)
    S["imb_edges"] = IMB_BINS
    S["imb_n"] = n
    S["imb_mean"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    # cap stored samples
    for k in ("spread_samples",):
        if len(S[k]) > max_samples:
            S[k] = rng.choice(S[k], max_samples, replace=False)
    for h in RET_HORIZONS:
        if len(S["ret"][h]) > max_samples:
            S["ret"][h] = rng.choice(S["ret"][h], max_samples, replace=False)
    S["interarrival"] = [x if len(x) <= max_samples else rng.choice(x, max_samples, replace=False)
                         for x in S["interarrival"]]
    return S

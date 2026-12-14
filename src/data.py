"""LOBSTER loader + event typing.

Event codes used everywhere downstream
    0 market buy   (LOBSTER type 4 with dir = -1: a resting SELL was hit)
    1 market sell  (LOBSTER type 4 with dir = +1: a resting BUY was hit)
    2 limit buy added       (type 1, dir +1)
    3 limit sell added      (type 1, dir -1)
    4 bid cancel            (types 2 and 3, dir +1)
    5 ask cancel            (types 2 and 3, dir -1)

Consecutive type-4 rows with the same raw timestamp and direction are one
sweeping market order; they are merged into ONE event (size = sum).
Types 5 (hidden), 6 (cross) and 7 (halt) are dropped.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LEVELS = 10
BIG = 10 ** 9
CODE_NAMES = ["MktBuy", "MktSell", "LimBuy", "LimSell", "BidCancel", "AskCancel"]


@dataclass
class Day:
    date: str
    ev: pd.DataFrame            # one row per event
    pre: np.ndarray             # (n, 4L) book BEFORE event, tick units
    post: np.ndarray            # (n, 4L) book AFTER event
    t_lo: float                 # analysis window (seconds after midnight)
    t_hi: float
    tick: int = 100
    source: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def T(self):
        return self.t_hi - self.t_lo

    def __len__(self):
        return len(self.ev)


def _snap_to_ticks(snap, tick, L):
    s = snap.astype(np.int64).copy()
    for k in range(L):
        for c, miss in ((4 * k, BIG), (4 * k + 2, -BIG)):
            bad = np.abs(s[:, c]) >= 9_000_000_000
            s[:, c] = np.where(bad, miss, s[:, c] // tick)
    return s


def jitter_times(t, seed=0, eps=1e-9):
    """Break timestamp ties with ~1e-9 s jitter while PRESERVING file order
    (the book snapshots are order-dependent): offset = eps * (rank within tie + U(0,1))."""
    rng = np.random.default_rng(seed)
    t = np.asarray(t, float).copy()
    new_grp = np.r_[True, t[1:] != t[:-1]]
    grp = np.cumsum(new_grp) - 1
    start = np.flatnonzero(new_grp)
    rank = np.arange(len(t)) - start[grp]
    t = t + eps * (rank + rng.uniform(0, 1, len(t)))
    t = np.maximum.accumulate(t)
    for _ in range(50):
        bad = np.flatnonzero(np.diff(t) <= 0)
        if len(bad) == 0:
            break
        t[bad + 1] = t[bad] + 1e-10
    return t


def build_day(msg: pd.DataFrame, book: np.ndarray, date="", t_open=34200.0, t_close=57600.0,
              trim=900.0, tick=100, L=LEVELS, jitter_seed=0, source="") -> Day:
    """msg: columns time,type,id,size,price,dir ; book: (n, 4L) LOBSTER orderbook rows."""
    assert len(msg) == len(book)
    m = msg.reset_index(drop=True).copy()
    snap = _snap_to_ticks(book, tick, L)
    pre = np.vstack([np.full((1, snap.shape[1]), 0, np.int64), snap[:-1]])
    # fabricate a neutral "pre" for the first row (it is trimmed away anyway)
    pre[0] = snap[0]
    m["row"] = np.arange(len(m))
    m["px"] = (m["price"] // tick).astype(np.int64)

    # ---- order-size tracking (size remaining before each row) ----
    delta = np.where(m["type"] == 1, m["size"], np.where(m["type"].isin([2, 3, 4]), -m["size"], 0))
    m["delta"] = delta
    g = m.groupby("id")
    has_add = g["type"].transform("first") == 1
    m["rem_before"] = np.where(has_add, g["delta"].cumsum() - m["delta"], -1)

    # ---- keep types 1-4 ----
    keep = m["type"].isin([1, 2, 3, 4]).values
    m, pre_r, post_r = m[keep].reset_index(drop=True), pre[keep], snap[keep]

    # ---- merge sweeps: consecutive type-4, same raw time & dir ----
    is4 = (m["type"] == 4).values
    same_prev = np.zeros(len(m), bool)
    same_prev[1:] = (is4[1:] & is4[:-1] & (m["time"].values[1:] == m["time"].values[:-1])
                     & (m["dir"].values[1:] == m["dir"].values[:-1]))
    grp = np.cumsum(~same_prev) - 1
    first = np.flatnonzero(~same_prev)
    last = np.r_[first[1:] - 1, len(m) - 1]
    ev = m.iloc[first].copy().reset_index(drop=True)
    ev["size"] = np.add.reduceat(m["size"].values, first)
    ev["n_rows"] = last - first + 1
    ev["px_last"] = m["px"].values[last]
    ev["rem_before"] = m["rem_before"].values[first]
    pre_e, post_e = pre_r[first], post_r[last]

    # ---- 6-code typing ----
    rt, d = ev["type"].values, ev["dir"].values
    code = np.full(len(ev), -1)
    code[(rt == 4) & (d == -1)] = 0      # resting sell hit -> BUY market order
    code[(rt == 4) & (d == 1)] = 1
    code[(rt == 1) & (d == 1)] = 2
    code[(rt == 1) & (d == -1)] = 3
    code[np.isin(rt, [2, 3]) & (d == 1)] = 4
    code[np.isin(rt, [2, 3]) & (d == -1)] = 5
    ev["code"] = code
    ev["raw_type"] = rt
    ev["t_raw"] = ev["time"].values
    ev["t"] = jitter_times(ev["time"].values, jitter_seed)

    # ---- pre-event top of book ----
    ev["ask_px"], ev["ask_sz"] = pre_e[:, 0], pre_e[:, 1]
    ev["bid_px"], ev["bid_sz"] = pre_e[:, 2], pre_e[:, 3]
    ev["ask_px_post"], ev["bid_px_post"] = post_e[:, 0], post_e[:, 2]
    ev["ask_sz_post"], ev["bid_sz_post"] = post_e[:, 1], post_e[:, 3]
    two = (np.abs(pre_e[:, 0]) < BIG) & (np.abs(pre_e[:, 2]) < BIG)
    two_post = (np.abs(post_e[:, 0]) < BIG) & (np.abs(post_e[:, 2]) < BIG)
    ev["spread"] = np.where(two, ev["ask_px"] - ev["bid_px"], 0)
    ev["mid"] = np.where(two, (ev["ask_px"] + ev["bid_px"]) / 2.0, np.nan)
    ev["mid_post"] = np.where(two_post, (ev["ask_px_post"] + ev["bid_px_post"]) / 2.0, np.nan)
    den = (ev["bid_sz"] + ev["ask_sz"]).clip(lower=1)
    ev["imb"] = np.where(two, (ev["bid_sz"] - ev["ask_sz"]) / den, 0.0)
    # distance of the order price from OWN-side best (neg = improves the touch)
    own_best = np.where(ev["dir"] == 1, ev["bid_px"], ev["ask_px"])
    dist = np.where(ev["dir"] == 1, own_best - ev["px"], ev["px"] - own_best)
    ev["dist"] = np.where(np.isin(code, [2, 3, 4, 5]) & two, dist, 0)
    # fraction of the order removed (partial cancels), when the order was tracked
    ev["cancel_frac"] = np.where((rt == 2) & (ev["rem_before"] > 0), ev["size"] / ev["rem_before"].clip(lower=1), np.nan)

    # ---- window: continuous trading, drop first/last `trim` seconds ----
    lo, hi = t_open + trim, t_close - trim
    ok = (code >= 0) & two & two_post & (ev["t"].values >= lo) & (ev["t"].values <= hi)
    ev = ev[ok].reset_index(drop=True)
    cols = ["t", "code", "size", "px", "dir", "id", "raw_type", "n_rows", "px_last", "rem_before",
            "bid_px", "bid_sz", "ask_px", "ask_sz", "spread", "mid", "mid_post", "imb", "dist",
            "cancel_frac", "bid_px_post", "ask_px_post", "bid_sz_post", "ask_sz_post"]
    return Day(date=date, ev=ev[cols], pre=pre_e[ok], post=post_e[ok], t_lo=lo, t_hi=hi,
               tick=tick, source=source)


_NAME = re.compile(r"(?P<tk>.+?)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<s>\d+)_(?P<e>\d+)_message_(?P<L>\d+)\.csv$")


def find_days(root):
    """-> list of dicts(date, ticker, msg, book, t_open, t_close, L) sorted by date"""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "*_message_*.csv"))):
        m = _NAME.search(os.path.basename(p))
        if not m:
            continue
        bp = p.replace("_message_", "_orderbook_")
        if os.path.exists(bp):
            out.append(dict(date=m["date"], ticker=m["tk"], msg=p, book=bp, L=int(m["L"]),
                            t_open=int(m["s"]) / 1000.0, t_close=int(m["e"]) / 1000.0))
    return sorted(out, key=lambda d: d["date"])


def load_lobster_day(info: dict, trim=900.0, tick=100, jitter_seed=0) -> Day:
    msg = pd.read_csv(info["msg"], header=None, names=["time", "type", "id", "size", "price", "dir"])
    book = pd.read_csv(info["book"], header=None).values
    L = info["L"]
    if book.shape[1] > 4 * LEVELS:
        book = book[:, :4 * LEVELS]
    return build_day(msg, book, info["date"], info["t_open"], info["t_close"], trim, tick,
                     L=min(L, LEVELS), jitter_seed=jitter_seed, source=info["msg"])


def load_all(root, **kw):
    return [load_lobster_day(i, **kw) for i in find_days(root)]


def split_days(days, n_fit=3):
    """Chronological split: first n_fit days for fitting, the rest held out."""
    return days[:n_fit], days[n_fit:]

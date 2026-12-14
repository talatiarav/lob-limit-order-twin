"""Limit order book matching engine (price-time priority), numba-compiled.

Prices are integer *grid indices* (tick units). All state lives in four plain
numpy arrays so that numba functions can take them directly and results are
cache-able:

    ORD  (M, 8) int64 : px, sz, side, prev, next, owner, alive, oid
    LVL  (2, G, 3) int64 : head, tail, qty   (side 0 = bid, 1 = ask)
    META (8,) int64 : best_bid, best_ask, n_orders, n_msgs, G, ...
    MSG  (C, 7) float64 : t, type, oid, size, px, dir, owner   (LOBSTER-style log)

LOBSTER conventions in the log: type 1 new, 2 partial cancel, 3 delete,
4 visible execution.  ``dir`` is the side of the *resting* order (+1 bid,
-1 ask).  So an execution row with dir = -1 means a resting sell was hit,
i.e. the aggressor was a BUY market order.
"""
from __future__ import annotations

import numpy as np
from numba import njit

BID, ASK = 0, 1
NONE = -1
# META slots
M_BB, M_BA, M_N, M_MSG, M_G = 0, 1, 2, 3, 4
SENT_ASK = 9999999999
SENT_BID = -9999999999


class Book:
    """Thin container around the numpy state."""

    def __init__(self, max_orders=400_000, max_msgs=600_000, G=4096):
        self.ORD = np.zeros((max_orders, 8), np.int64)
        self.LVL = np.full((2, G, 3), -1, np.int64)
        self.LVL[:, :, 2] = 0
        self.META = np.zeros(8, np.int64)
        self.META[M_BB] = -1
        self.META[M_BA] = G
        self.META[M_G] = G
        self.MSG = np.zeros((max_msgs, 7), np.float64)
        self.G = G

    @property
    def best_bid(self):
        return int(self.META[M_BB])

    @property
    def best_ask(self):
        return int(self.META[M_BA])

    def arrays(self):
        return self.ORD, self.LVL, self.META, self.MSG

    def add(self, t, side, px, sz, owner=0):
        return add_order(self.ORD, self.LVL, self.META, self.MSG, t, side, px, sz, owner)

    def cancel(self, t, oid, sz=0):
        return cancel_order(self.ORD, self.LVL, self.META, self.MSG, t, oid, sz)

    def market(self, t, buy, sz, owner=0):
        return market_order(self.ORD, self.LVL, self.META, self.MSG, t, buy, sz, owner)

    def level_qty(self, side, px):
        return int(self.LVL[side, px, 2])

    def queue(self, side, px):
        """Resting order ids at a level, in time priority."""
        out, o = [], int(self.LVL[side, px, 0])
        while o >= 0:
            out.append(o)
            o = int(self.ORD[o, 4])
        return out


@njit(cache=True)
def seed_nb(s):
    np.random.seed(s)


@njit(cache=True)
def _log(MSG, META, t, typ, oid, sz, px, d, owner):
    k = META[M_MSG]
    if k < MSG.shape[0]:
        MSG[k, 0] = t
        MSG[k, 1] = typ
        MSG[k, 2] = oid
        MSG[k, 3] = sz
        MSG[k, 4] = px
        MSG[k, 5] = d
        MSG[k, 6] = owner
        META[M_MSG] = k + 1


@njit(cache=True)
def _fix_best_after_empty(LVL, META, side, px):
    """Level (side, px) just became empty; move best pointer if needed."""
    G = META[M_G]
    if side == BID:
        if px == META[M_BB]:
            p = px - 1
            while p >= 0 and LVL[BID, p, 2] <= 0:
                p -= 1
            META[M_BB] = p
    else:
        if px == META[M_BA]:
            p = px + 1
            while p < G and LVL[ASK, p, 2] <= 0:
                p += 1
            META[M_BA] = p


@njit(cache=True)
def add_order(ORD, LVL, META, MSG, t, side, px, sz, owner):
    """Rest a new limit order. Returns order id, or -1 if rejected
    (off-grid, would cross, capacity)."""
    G = META[M_G]
    n = META[M_N]
    if px < 1 or px > G - 2 or sz <= 0 or n >= ORD.shape[0]:
        return -1
    if side == BID and px >= META[M_BA]:
        return -1
    if side == ASK and px <= META[M_BB]:
        return -1
    ORD[n, 0] = px
    ORD[n, 1] = sz
    ORD[n, 2] = side
    ORD[n, 5] = owner
    ORD[n, 6] = 1
    ORD[n, 7] = n
    ORD[n, 4] = -1
    tail = LVL[side, px, 1]
    ORD[n, 3] = tail
    if tail >= 0:
        ORD[tail, 4] = n
    else:
        LVL[side, px, 0] = n
    LVL[side, px, 1] = n
    LVL[side, px, 2] += sz
    META[M_N] = n + 1
    if side == BID and px > META[M_BB]:
        META[M_BB] = px
    if side == ASK and px < META[M_BA]:
        META[M_BA] = px
    _log(MSG, META, t, 1, n, sz, px, 1 if side == BID else -1, owner)
    return n


@njit(cache=True)
def _unlink(ORD, LVL, o):
    side, px = ORD[o, 2], ORD[o, 0]
    p, nx = ORD[o, 3], ORD[o, 4]
    if p >= 0:
        ORD[p, 4] = nx
    else:
        LVL[side, px, 0] = nx
    if nx >= 0:
        ORD[nx, 3] = p
    else:
        LVL[side, px, 1] = p


@njit(cache=True)
def cancel_order(ORD, LVL, META, MSG, t, oid, sz):
    """Cancel `sz` shares of an order (sz<=0 or >= remaining -> delete).
    Returns shares removed (0 if the order is not alive)."""
    if oid < 0 or oid >= META[M_N] or ORD[oid, 6] == 0:
        return 0
    side, px, rem = ORD[oid, 2], ORD[oid, 0], ORD[oid, 1]
    d = 1 if side == BID else -1
    if sz <= 0 or sz >= rem:
        _unlink(ORD, LVL, oid)
        ORD[oid, 6] = 0
        ORD[oid, 1] = 0
        LVL[side, px, 2] -= rem
        _log(MSG, META, t, 3, oid, rem, px, d, ORD[oid, 5])
        if LVL[side, px, 2] <= 0:
            _fix_best_after_empty(LVL, META, side, px)
        return rem
    ORD[oid, 1] = rem - sz
    LVL[side, px, 2] -= sz
    _log(MSG, META, t, 2, oid, sz, px, d, ORD[oid, 5])
    return sz


@njit(cache=True)
def market_order(ORD, LVL, META, MSG, t, buy, sz, owner):
    """Aggressive order. buy=1 lifts asks, buy=0 hits bids.
    Returns (filled, last_price). One type-4 row is logged per resting order
    touched, with dir = side of the RESTING order (-1 when a buy lifts asks)."""
    filled = 0
    last_px = -1
    rem = sz
    side = ASK if buy == 1 else BID
    d = -1 if buy == 1 else 1
    while rem > 0:
        px = META[M_BA] if buy == 1 else META[M_BB]
        if px < 0 or px >= META[M_G]:
            break
        o = LVL[side, px, 0]
        if o < 0:
            _fix_best_after_empty(LVL, META, side, px)
            break
        take = min(rem, ORD[o, 1])
        ORD[o, 1] -= take
        LVL[side, px, 2] -= take
        _log(MSG, META, t, 4, o, take, px, d, ORD[o, 5])
        rem -= take
        filled += take
        last_px = px
        if ORD[o, 1] <= 0:
            _unlink(ORD, LVL, o)
            ORD[o, 6] = 0
            if LVL[side, px, 2] <= 0:
                _fix_best_after_empty(LVL, META, side, px)
    return filled, last_px


@njit(cache=True)
def pick_order(ORD, LVL, side, px, u, exclude_owner):
    """Pick an order at a level with probability proportional to its size,
    ignoring orders of `exclude_owner` (-1 = none excluded). u in [0,1)."""
    tot = 0
    o = LVL[side, px, 0]
    while o >= 0:
        if ORD[o, 5] != exclude_owner:
            tot += ORD[o, 1]
        o = ORD[o, 4]
    if tot <= 0:
        return -1
    target = u * tot
    acc = 0.0
    o = LVL[side, px, 0]
    last = -1
    while o >= 0:
        if ORD[o, 5] != exclude_owner:
            acc += ORD[o, 1]
            last = o
            if acc > target:
                return o
        o = ORD[o, 4]
    return last


@njit(cache=True)
def snapshot(LVL, META, out, L):
    """Fill `out` (length 4L) in LOBSTER orderbook order:
    ask_px1, ask_sz1, bid_px1, bid_sz1, ask_px2, ..."""
    G = META[M_G]
    p = META[M_BA]
    k = 0
    while k < L:
        while p < G and LVL[ASK, p, 2] <= 0:
            p += 1
        if p < G:
            out[4 * k] = p
            out[4 * k + 1] = LVL[ASK, p, 2]
            p += 1
        else:
            out[4 * k] = SENT_ASK
            out[4 * k + 1] = 0
        k += 1
    p = META[M_BB]
    k = 0
    while k < L:
        while p >= 0 and LVL[BID, p, 2] <= 0:
            p -= 1
        if p >= 0:
            out[4 * k + 2] = p
            out[4 * k + 3] = LVL[BID, p, 2]
            p -= 1
        else:
            out[4 * k + 2] = SENT_BID
            out[4 * k + 3] = 0
        k += 1


@njit(cache=True)
def depth_top(LVL, META, side, L):
    """Total size in the best L non-empty levels of a side."""
    G = META[M_G]
    tot = 0
    k = 0
    if side == ASK:
        p = META[M_BA]
        while k < L and p < G:
            if LVL[ASK, p, 2] > 0:
                tot += LVL[ASK, p, 2]
                k += 1
            p += 1
    else:
        p = META[M_BB]
        while k < L and p >= 0:
            if LVL[BID, p, 2] > 0:
                tot += LVL[BID, p, 2]
                k += 1
            p -= 1
    return tot


@njit(cache=True)
def ensure_two_sided(ORD, LVL, META, MSG, t, refill_size):
    """If a side was emptied, post a refill order two ticks off the other side."""
    if META[M_BB] < 0 and META[M_BA] < META[M_G]:
        add_order(ORD, LVL, META, MSG, t, BID, META[M_BA] - 2, refill_size, 0)
    if META[M_BA] >= META[M_G] and META[M_BB] >= 0:
        add_order(ORD, LVL, META, MSG, t, ASK, META[M_BB] + 2, refill_size, 0)

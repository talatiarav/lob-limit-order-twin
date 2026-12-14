"""Replay backend: run the SAME environment on real LOBSTER events.

No market impact from our own orders, and queue position is approximated, so fills
are optimistic.  Three fill models bound the effect:
    pessimistic : fill only if the market trades THROUGH our price
    queue       : displayed queue ahead is depleted by executions at our price (and pro-rata cancels)
    optimistic  : fill as soon as any trade prints at or through our price
"""
from __future__ import annotations

import numpy as np

from .env import LOT

FILL_MODELS = ("pessimistic", "queue", "optimistic")


class ReplayBackend:
    def __init__(self, days, fill_model="queue", horizon=300.0):
        assert fill_model in FILL_MODELS
        self.days, self.fm, self.H = days, fill_model, horizon
        self.name = f"replay-{fill_model}"
        self._cache = []
        for d in days:
            e = d.ev
            self._cache.append(dict(t=e["t"].values, code=e["code"].values, size=e["size"].values,
                                    px=e["px"].values, pl=e["px_last"].values, post=d.post, pre=d.pre))

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        k = int(rng.integers(0, len(self.days)))
        d, c = self.days[k], self._cache[k]
        self.c, self.d = c, d
        self.t = float(rng.uniform(d.t_lo + 60, d.t_hi - self.H - 60))
        self.i = int(np.searchsorted(c["t"], self.t, side="right")) - 1
        self.q = {0: None, 1: None}               # side -> [price, ahead]

    def bbo(self):
        p = self.c["post"][self.i]
        return int(p[2]), int(p[0])

    def top_sizes(self):
        p = self.c["post"][self.i]
        return int(p[3]), int(p[1])

    def mid(self):
        bb, ba = self.bbo()
        return 0.5 * (bb + ba)

    def queue_ahead(self, side):
        q = self.q[side]
        return None if q is None else max(q[1], 0.0)

    def _displayed(self, side, px):
        p = self.c["post"][self.i]
        L = p.shape[0] // 4
        for k in range(L):
            if side == 0 and p[4 * k + 2] == px:
                return float(p[4 * k + 3])
            if side == 1 and p[4 * k] == px:
                return float(p[4 * k + 1])
        return 0.0

    def set_quotes(self, off_bid, off_ask):
        bb, ba = self.bbo()
        for side, off in ((0, off_bid), (1, off_ask)):
            if off is None:
                self.q[side] = None
                continue
            px = bb - off if side == 0 else ba + off
            if self.q[side] is not None and self.q[side][0] == px:
                continue
            self.q[side] = [px, self._displayed(side, px)]       # join the BACK of the visible queue

    def advance(self, dt):
        t_end = self.t + dt
        c = self.c
        fills = []
        n = len(c["t"])
        while self.i + 1 < n and c["t"][self.i + 1] <= t_end:
            self.i += 1
            j = self.i
            code, px, pl, sz = c["code"][j], c["px"][j], c["pl"][j], c["size"][j]
            for side in (0, 1):
                q = self.q[side]
                if q is None:
                    continue
                p = q[0]
                hit_code = 1 if side == 0 else 0
                canc_code = 4 if side == 0 else 5
                if code == hit_code:
                    through = pl < p if side == 0 else pl > p
                    reach = pl <= p if side == 0 else pl >= p
                    touch = px == p
                    if self.fm == "optimistic":
                        f = reach
                    elif self.fm == "pessimistic":
                        f = through
                    else:
                        f = through
                        if not f and touch:
                            q[1] -= sz
                            f = q[1] + LOT <= 0
                    if f:
                        fills.append((1 if side == 0 else -1, float(p), 1.0))
                        self.q[side] = None
                elif code == canc_code and px == p and self.fm == "queue":
                    lvl = self._pre_level(j, side, p)
                    if lvl > 0:
                        q[1] -= sz * max(q[1], 0.0) / lvl
        self.t = t_end
        return fills

    def _pre_level(self, j, side, p):
        r = self.c["pre"][j]
        for k in range(r.shape[0] // 4):
            if side == 0 and r[4 * k + 2] == p:
                return float(r[4 * k + 3])
            if side == 1 and r[4 * k] == p:
                return float(r[4 * k + 1])
        return 0.0

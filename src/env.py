"""Gymnasium market-making environment with pluggable backends.

State : inventory, imbalance, spread, queue position of own quotes, time to close
Action: MultiDiscrete([5, 5]) = (bid, ask) in {0: off, 1..4: quote at best - (a-1) ticks}
Reward: delta mark-to-market PnL - phi * inventory^2          (ticks x lots; 1 lot = 100 sh)
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import book as B
from .twin import TwinSim, TwinParams

LOT = 100
NOFF = 4
INV_MAX = 10


# ===================================================================== twin backend
class TwinBackend:
    """Agent orders rest in the real matching engine (price-time priority, owner=1)."""

    def __init__(self, params: TwinParams, warm=300.0):
        self.sim = TwinSim(params, 0, max_rows=150_000, L=5)
        self.warm = warm
        self.name = "twin"

    def reset(self, seed):
        self.sim.reset(int(seed), warm=self.warm, snap=False)
        self.t = self.warm
        self.sim.S[0] = self.t
        self.oid = {0: -1, 1: -1}
        self.ptr = int(self.sim.book.META[B.M_MSG])
        self.horizon_t = None

    # --- market state -------------------------------------------------
    def bbo(self):
        m = self.sim.book.META
        return int(m[B.M_BB]), int(m[B.M_BA])

    def top_sizes(self):
        bb, ba = self.bbo()
        L = self.sim.book.LVL
        return int(L[0, bb, 2]), int(L[1, ba, 2])

    def mid(self):
        bb, ba = self.bbo()
        return 0.5 * (bb + ba)

    def queue_ahead(self, side):
        o = self.oid[side]
        bk = self.sim.book
        if o < 0 or bk.ORD[o, 6] == 0:
            return None
        ahead, k = 0, int(bk.LVL[side, bk.ORD[o, 0], 0])
        while k >= 0 and k != o:
            ahead += int(bk.ORD[k, 1])
            k = int(bk.ORD[k, 4])
        return ahead

    # --- actions ------------------------------------------------------
    def set_quotes(self, off_bid, off_ask):
        bk = self.sim.book
        bb, ba = self.bbo()
        for side, off in ((0, off_bid), (1, off_ask)):
            o = self.oid[side]
            alive = o >= 0 and bk.ORD[o, 6] == 1
            if off is None:
                if alive:
                    bk.cancel(self.t, o)
                self.oid[side] = -1
                continue
            px = bb - off if side == 0 else ba + off
            if alive and bk.ORD[o, 0] == px:
                continue
            if alive:
                bk.cancel(self.t, o)
            self.oid[side] = bk.add(self.t, side, px, LOT, owner=1)

    def advance(self, dt):
        self.t += dt
        self.sim.run_to(self.t, log=True)
        bk = self.sim.book
        k1 = int(bk.META[B.M_MSG])
        fills = []
        rows = bk.MSG[self.ptr:k1]
        sel = rows[(rows[:, 1] == 4) & (rows[:, 6] == 1)]
        for r in sel:
            fills.append((1 if r[5] == 1 else -1, float(r[4]), r[3] / LOT))   # +1: we BOUGHT
        self.ptr = k1
        return fills


# ===================================================================== environment
class MMEnv(gym.Env):
    metadata = {}

    def __init__(self, backend, horizon=300.0, dt=1.0, phi=0.002, inv_max=INV_MAX, adverse_tau=5):
        super().__init__()
        self.b, self.H, self.dt, self.phi, self.inv_max, self.tau = backend, horizon, dt, phi, inv_max, adverse_tau
        self.n_steps = int(round(horizon / dt))
        self.action_space = spaces.MultiDiscrete([NOFF + 1, NOFF + 1])
        self.observation_space = spaces.Box(-5, 5, (8,), np.float32)
        self._seed_counter = 0

    # ----------------------------------------------------------------
    def raw(self):
        bb, ba = self.b.bbo()
        return dict(mid=self.b.mid(), bb=bb, ba=ba, inv=self.inv, t_left=(self.n_steps - self.k) * self.dt)

    def _obs(self):
        bb, ba = self.b.bbo()
        sb, sa = self.b.top_sizes()
        imb = (sb - sa) / max(1, sb + sa)
        qb, qa = self.b.queue_ahead(0), self.b.queue_ahead(1)
        o = np.array([self.inv / self.inv_max, imb, min(ba - bb, 5) / 3.0,
                      0.0 if qb is None else min(qb / LOT, 20) / 10.0,
                      0.0 if qa is None else min(qa / LOT, 20) / 10.0,
                      float(qb is not None), float(qa is not None),
                      (self.n_steps - self.k) / self.n_steps], np.float32)
        return o

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            self._seed_counter += 1
            seed = int(self.np_random.integers(0, 2 ** 31 - 1))
        self.b.reset(seed)
        self.k, self.inv, self.cash = 0, 0.0, 0.0
        self.mtm_prev = 0.0
        self.mids = [self.b.mid()]
        self.fills = []          # (step, +1 buy / -1 sell, price, qty)
        self.inv_path, self.pnl_path, self.quote_steps = [0.0], [0.0], 0
        return self._obs(), {}

    def step(self, action):
        ab, aa = int(action[0]), int(action[1])
        ob = None if ab == 0 or self.inv >= self.inv_max else ab - 1
        oa = None if aa == 0 or self.inv <= -self.inv_max else aa - 1
        self.b.set_quotes(ob, oa)
        self.quote_steps += (ob is not None) + (oa is not None)
        for side, px, qty in self.b.advance(self.dt):
            self.inv += side * qty
            self.cash -= side * px * qty
            self.fills.append((self.k, side, px, qty))
        self.k += 1
        mid = self.b.mid()
        self.mids.append(mid)
        mtm = self.cash + self.inv * mid
        r = (mtm - self.mtm_prev) - self.phi * self.inv ** 2
        self.mtm_prev = mtm
        self.inv_path.append(self.inv); self.pnl_path.append(mtm)
        trunc = self.k >= self.n_steps
        info = self.episode_stats() if trunc else {}
        return self._obs(), float(r), False, trunc, info

    # ----------------------------------------------------------------
    def episode_stats(self):
        mids = np.array(self.mids)
        adv = []
        for (k, side, px, q) in self.fills:
            j = min(k + 1 + self.tau, len(mids) - 1)
            adv.append(-side * (mids[j] - mids[k + 1]) * q)         # >0: price moved against the fill
        n_f = sum(f[3] for f in self.fills)
        inv = np.array(self.inv_path)
        return dict(pnl=float(self.pnl_path[-1]), reward_inv_pen=float(self.phi * (inv ** 2).sum()),
                    n_fills=float(n_f), fill_rate=float(n_f / max(self.quote_steps, 1)),
                    mean_abs_inv=float(np.abs(inv).mean()), max_abs_inv=float(np.abs(inv).max()),
                    final_inv=float(inv[-1]), adverse=float(np.sum(adv) / max(n_f, 1)),
                    spread_capture=float(sum(side * (m - px) * q for (kk, side, px, q), m in
                                             zip(self.fills, [mids[f[0] + 1] for f in self.fills])) / max(n_f, 1)))

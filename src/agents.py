"""Avellaneda-Stoikov baseline (parameters fitted on the twin) and PPO training/evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .env import MMEnv, NOFF, INV_MAX


# ===================================================================== AS
def fit_as_market_params(day):
    """sigma^2 (ticks^2 / s) of the mid price and arrival-rate decay k from rate(delta)=A exp(-k delta),
    where rate(delta) = market orders per second whose deepest print is >= delta ticks from the pre-trade mid."""
    from . import stats as ST
    g, m = ST.mid_on_grid(day, 1.0)
    sigma2 = float(np.var(np.diff(m)))
    e = day.ev
    mo = e[e["code"] <= 1]
    depth = np.where(mo["code"] == 0, mo["px_last"] - mo["mid"], mo["mid"] - mo["px_last"])
    xs = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
    rate = np.array([(depth >= x).sum() for x in xs]) / day.T
    ok = rate > 0
    slope, icpt = np.polyfit(xs[ok], np.log(rate[ok]), 1)
    return dict(sigma2=sigma2, k=float(-slope), A=float(np.exp(icpt)))


class ASAgent:
    """Closed-form AS quotes, then snapped to the env's action grid (offsets 0..3 from the touch)."""
    name = "Avellaneda-Stoikov"

    def __init__(self, gamma, sigma2, k):
        self.g, self.s2, self.k = gamma, sigma2, k

    def act(self, env: MMEnv):
        r = env.raw()
        tl = max(r["t_left"], 1.0)
        res = r["mid"] - r["inv"] * self.g * self.s2 * tl
        delta = self.g * self.s2 * tl + (2.0 / self.g) * np.log(1.0 + self.g / self.k)
        bid_px, ask_px = res - delta / 2.0, res + delta / 2.0
        ob = int(np.clip(np.ceil(r["bb"] - bid_px), 0, NOFF - 1))       # offsets from the touch
        oa = int(np.clip(np.ceil(ask_px - r["ba"]), 0, NOFF - 1))
        return np.array([ob + 1, oa + 1])


class TouchAgent:
    name = "Quote-at-touch"
    def act(self, env): return np.array([1, 1])


class PPOAgent:
    def __init__(self, model, name):
        self.m, self.name = model, name

    def act(self, env):
        a, _ = self.m.predict(env._obs(), deterministic=True)
        return np.asarray(a)


def tune_gamma(env, sigma2, k, seeds, grid=(5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 3e-2, 1e-1)):
    best, rows = None, []
    for g in grid:
        d = evaluate(ASAgent(g, sigma2, k), env, seeds)
        rows.append(dict(gamma=g, mean_pnl=d.pnl.mean(), sharpe=d.pnl.mean() / (d.pnl.std() + 1e-9), mean_abs_inv=d.mean_abs_inv.mean()))
    df = pd.DataFrame(rows)
    # objective used for the penalised-PnL reward: pnl minus the same inventory penalty RL optimises
    df["objective"] = df.mean_pnl
    return float(df.loc[df.objective.idxmax(), "gamma"]), df


# ===================================================================== evaluation
def run_episode(agent, env, seed):
    env.reset(seed=seed)
    done = False
    info = {}
    while not done:
        _, _, te, tr, info = env.step(agent.act(env))
        done = te or tr
    return info


def evaluate(agent, env, seeds):
    return pd.DataFrame([run_episode(agent, env, s) for s in seeds])


def summarise(df, name, venue):
    p = df.pnl.values
    score = p - df.reward_inv_pen.values
    return dict(agent=name, venue=venue, n=len(p), score_mean=score.mean(), score_se=score.std(ddof=1) / np.sqrt(len(p)),
                pnl_mean=p.mean(), pnl_se=p.std(ddof=1) / np.sqrt(len(p)),
                sharpe_ep=p.mean() / (p.std(ddof=1) + 1e-9), mean_abs_inv=df.mean_abs_inv.mean(),
                inv_p95=float(np.percentile(df.max_abs_inv, 95)), fills=df.n_fills.mean(), fill_rate=df.fill_rate.mean(),
                adverse=df.adverse.mean())


# ===================================================================== PPO
def train_ppo(env_fn, seed, timesteps, log=False):
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    env = Monitor(env_fn())
    model = PPO("MlpPolicy", env, seed=seed, n_steps=2400, batch_size=300, n_epochs=6, learning_rate=3e-4,
                gamma=0.995, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2,
                policy_kwargs=dict(net_arch=[64, 64]), verbose=1 if log else 0, device="cpu")
    model.learn(total_timesteps=timesteps)
    return model

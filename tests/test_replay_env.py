import numpy as np
import pytest
from src import synth_market as sm, data, env, replay, agents


@pytest.fixture(scope="module")
def day():
    msg, snap, _ = sm.generate_day(11, t1=sm.T_OPEN + 3400)
    m, s = sm.to_lobster(msg, snap, 10)
    return data.build_day(m, s, "t", t_open=sm.T_OPEN, t_close=sm.T_OPEN + 3400, trim=100, L=10)


def test_fill_model_ordering(day):
    """pessimistic <= queue <= optimistic number of fills for the same quoting policy."""
    out = {}
    for fm in replay.FILL_MODELS:
        e = env.MMEnv(replay.ReplayBackend([day], fm), horizon=120)
        out[fm] = agents.evaluate(agents.TouchAgent(), e, range(15)).n_fills.sum()
    assert out["pessimistic"] <= out["queue"] <= out["optimistic"]
    assert out["optimistic"] > out["pessimistic"]


def test_as_reservation_price_shifts_against_inventory():
    class E:  # minimal stub exposing raw()
        def __init__(self, inv): self.inv = inv
        def raw(self): return dict(mid=100.0, bb=100, ba=101, inv=self.inv, t_left=100.0)
    a = agents.ASAgent(0.01, 0.7, 1.0)
    flat, long_ = a.act(E(0)), a.act(E(8))
    # long inventory -> bid pushed further from the touch, ask pulled toward it
    assert long_[0] >= flat[0] and long_[1] <= flat[1] and (long_ != flat).any()


def test_env_accounting_identity(day):
    e = env.MMEnv(replay.ReplayBackend([day], "queue"), horizon=100)
    e.reset(seed=3)
    tot = 0.0
    done = False
    while not done:
        _, r, te, tr, info = e.step(np.array([1, 1]))
        tot += r + e.phi * e.inv ** 2
        done = tr
    assert abs(tot - e.pnl_path[-1]) < 1e-6          # sum of dMTM == final MTM

import numpy as np
from scipy import stats as sps
from src import twin, synth_market as sm, data
from src import book as B


def _params(mu, alpha, beta=3.0, mode=0):
    lim = np.array([100, 200, 300]); mkt = np.array([100, 100, 200])
    place = np.zeros((3, twin.ND)); place[:, 3] = .6; place[:, 4] = .3; place[:, 5] = .1      # d = 0,1,2
    cancel = np.zeros(twin.NC); cancel[0] = 1.0
    return twin.TwinParams(np.asarray(mu, float), np.asarray(alpha, float), np.full((6, 6), beta),
                           np.zeros((6, twin.NFEAT)), 1000.0, place, cancel, 0.1, np.array([.5]),
                           lim, mkt, None, mode, np.zeros(6))


def test_no_excitation_reproduces_poisson():
    mu = np.array([.5, .5, 2.0, 2.0, 0, 0]); T = 4000.0
    sim = twin.TwinSim(_params(mu, np.zeros((6, 6))), seed=1, max_rows=400_000)
    sim.reset(1); sim.S[:] = 0
    n = sim.run_to(T)
    # total count ~ Poisson(sum(mu) T)
    lam = mu.sum() * T
    assert abs(n - lam) < 4 * np.sqrt(lam)
    # type mix ~ mu/sum(mu)
    ev = sim.evt[:n]
    frac = np.bincount(ev, minlength=6) / n
    assert np.allclose(frac, mu / mu.sum(), atol=0.015)
    # inter-arrival times ~ Exp(sum mu): KS test on distinct timestamps (sweeps share one)
    t = np.unique(sim.book.MSG[:int(sim.book.META[B.M_MSG]), 0])
    ks = sps.kstest(np.diff(t), "expon", args=(0, 1 / mu.sum())).pvalue
    assert ks > 0.001
    # dispersion index of counts in 10 s bins ~ 1 (Poisson), clearly not clustered
    c = np.histogram(t, bins=np.arange(0, T, 10.0))[0]
    assert 0.85 < c.var() / c.mean() < 1.2


def test_excitation_matches_theoretical_mean_rate():
    mu = np.array([.3, .3, 1.0, 1.0, 0, 0])
    a = np.zeros((6, 6)); a[0, 0] = .4; a[2, 2] = .3; a[3, 0] = .25
    T = 6000.0
    sim = twin.TwinSim(_params(mu, a, beta=2.0), seed=2, max_rows=600_000)
    sim.reset(2); sim.S[:] = 0
    n = sim.run_to(T)
    lam_bar = np.linalg.solve(np.eye(6) - a, mu)
    assert abs(n / T - lam_bar.sum()) / lam_bar.sum() < 0.03
    # and clustering is visible: dispersion index > 1
    t = np.unique(sim.book.MSG[:int(sim.book.META[B.M_MSG]), 0])
    c = np.histogram(t, bins=np.arange(0, T, 10.0))[0]
    assert c.var() / c.mean() > 1.3


def test_rejected_candidates_advance_time():
    """Regression for the classic thinning bug: time must advance on rejected candidates too.
    With strong decaying excitation the long-run rate would be badly biased if it did not."""
    mu = np.array([.2, 0, 0, 0, 0, 0]); a = np.zeros((6, 6)); a[0, 0] = .8
    sim = twin.TwinSim(_params(mu, a, beta=5.0), seed=3, max_rows=300_000)
    sim.reset(3); sim.S[:] = 0
    n = sim.run_to(8000.0)
    assert abs(n / 8000.0 - 0.2 / (1 - .8)) / 1.0 < 0.06

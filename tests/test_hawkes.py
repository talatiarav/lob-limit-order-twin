import numpy as np
from src.hawkes import hawkes_nll, nll_pair, compensator_increments, D


def test_likelihood_tiny_hand_computed_case():
    """d=2 (types 0,1). mu=[.5,.25], alpha=[[.2,.1],[.3,.4]], beta=2, events (t=1,type0),(t=2,type1), T=3."""
    mu = np.array([.5, .25]); a = np.array([[.2, .1], [.3, .4]]); b = 2.0
    times = np.array([1.0, 2.0]); types = np.array([0, 1])
    # event 1 (t=1,i=0): lam = mu0 = .5 ;  event 2 (t=2,i=1): R0 = e^{-2}
    lam1 = .5
    lam2 = .25 + a[1, 0] * b * np.exp(-2.0)
    ll = np.log(lam1) + np.log(lam2) - mu.sum() * 3.0
    ll -= (a[0, 0] + a[1, 0]) * (1 - np.exp(-b * 2.0))     # event type 0 at t=1, T-t=2
    ll -= (a[0, 1] + a[1, 1]) * (1 - np.exp(-b * 1.0))     # event type 1 at t=2, T-t=1
    assert np.isclose(hawkes_nll(mu, a, b, times, types, 3.0), -ll, rtol=1e-12)
    # per-pair version with all betas equal must agree
    assert np.isclose(nll_pair(mu, a, np.full((2, 2), b), times, types, 3.0), -ll, rtol=1e-12)


def test_pair_equals_shared_on_random_data():
    rng = np.random.default_rng(0)
    n = 500
    t = np.sort(rng.uniform(0, 100, n)); ty = rng.integers(0, D, n)
    mu = rng.uniform(.1, .5, D); a = rng.uniform(0, .1, (D, D)); b = 3.0
    assert np.isclose(hawkes_nll(mu, a, b, t, ty, 100.0), nll_pair(mu, a, np.full((D, D), b), t, ty, 100.0))


def test_time_rescaling_poisson_is_exp1():
    rng = np.random.default_rng(1)
    mu = np.array([1., 2., .5, 1., 1.5, .7]); T = 4000.0
    ev = [(t, k) for k in range(D) for t in np.sort(rng.uniform(0, T, rng.poisson(mu[k] * T)))]
    ev.sort(); times = np.array([e[0] for e in ev]); types = np.array([e[1] for e in ev])
    inc, ty = compensator_increments(mu, np.zeros((D, D)), np.full((D, D), 1.0), times, types, T)
    # alpha = 0 -> increments are mu_k * interarrival: mean 1
    assert abs(inc.mean() - 1.0) < 0.03

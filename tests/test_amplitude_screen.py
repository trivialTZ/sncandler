"""Checks of the optional bounded-mass template screen."""
import numpy as np
import pytest

from sncandler import _amplitude as A


def solve(rates, t, limits, bounds=(6., 13.)):
    return A.integrate(rates**2, t*rates, max(t**2), np.ones_like(rates), limits,
                       np.ones(len(limits)), 3., bounds, [7.6, 9., 10., 11.])


def compare(x, y):
    assert x["status"] == y["status"] == "finite"
    for prior in ("log", "linear"):
        a, b = x[prior], y[prior]
        assert a["log_p_limits"] == pytest.approx(b["log_p_limits"], abs=2.e-9)
        for case in ("joint", "measured"):
            aa, bb = a[case], b[case]
            for k in ("mean_logm", "sd_logm", "p_above"):
                assert aa[k] == pytest.approx(bb[k], abs=2.e-9)


def test_keep_a_different_set_when_limits_dominate(monkeypatch):
    # A row far from the measurement-only solution dominates with a limit.
    t = np.full(600, 120.)
    t[7] = 75.
    rate = t/1.e10
    # A two-times steeper upper-limit response costs the other rows
    # at least (2*120-3)**2 / 10 in negative log likelihood.
    lim = 2.*rate
    lim[7] *= .001
    trimmed = solve(rate, t, [lim])
    monkeypatch.setattr(A._Grid, "prune", lambda self, bounds: self)
    all_models = solve(rate, t, [lim])
    compare(trimmed, all_models)
    assert all_models["models_joint"] == all_models["n_models"] == 600
    assert all_models["log"]["joint"]["mean_logm"] == pytest.approx(10., abs=1.e-3)
    assert trimmed["models_measured"] == 599
    assert trimmed["models_joint"] == 1


@pytest.mark.parametrize("sn", [2., 18., 85., 700.])
@pytest.mark.parametrize("seed", [321, 105])
def test_match_full_grid_including_negative_templates(monkeypatch, sn, seed):
    g = np.random.default_rng(seed)
    n = 400
    t = g.uniform(-sn, sn, n)
    r = sn*10.**g.uniform(-12., -6., n)
    r[::51] = t[::51] = 0.
    limits = [g.uniform(-.3, 2., n)*r for _ in range(4)]
    arg = (r, t, limits)
    a = solve(*arg)
    perm = g.permutation(n)
    b = solve(r[perm], t[perm], [c[perm] for c in reversed(limits)])
    compare(a, b)
    monkeypatch.setattr(A._Grid, "prune", lambda self, bounds: self)
    full = solve(*arg)
    compare(a, full)
    if sn <= 2.:
        assert a["models_joint"] == a["models_measured"] == n
    if sn >= 85.:
        assert a["models_measured"] < n/10
        assert a["models_joint"] < n/5


def test_do_not_prune_an_entirely_flat_grid():
    n = 512
    a = solve(np.zeros(n), np.zeros(n), [])
    assert a["models_measured"] == a["models_joint"] == n
    assert a["log"]["joint"]["mean_logm"] == pytest.approx(9.5, abs=1.e-12)


def test_keep_a_peak_very_far_from_the_clipped_mode(monkeypatch):
    t = np.full(400, 800.)
    r = t/1.e10
    limits = [100.*r, 99.*r]
    a = solve(r, t, limits)
    monkeypatch.setattr(A._Grid, "prune", lambda self, bounds: self)
    full = solve(r, t, limits)
    compare(a, full)
    assert a["models_joint"] == len(t)
    assert a["log"]["log_p_limits"] < -1.e5


def test_likelihood_ceiling_and_both_prior_floors():
    # Check inequalities against a positive-weight dense Riemann sum.
    g = np.random.default_rng(678)
    n = 130
    t = g.uniform(-8., 25., n)
    rates = 10.**g.uniform(-1.5, 1., n)
    rates[::7] = t[::7] = 0.
    limits = [g.uniform(-2., 4., n) for _ in range(3)]
    grid = A._Grid(rates, t, 625., limits, 2.)
    bounds = (-1., 2.)
    ceiling, floor = grid._envelope(slice(None), bounds)
    x = np.linspace(-1., 2., 3001)
    z = grid.density(np.arange(n), 10.**x)
    assert np.all(z.max(axis=1) <= ceiling+1.e-10)
    for prior in (0., (x-2.)*np.log(10.)):
        integ = A.logsumexp(z+prior, axis=1)+np.log(.001)
        assert np.all(integ >= floor-1.e-10)


@pytest.mark.parametrize("shape", [(203,), (7, 29)])
def test_normal_tail_handles_both_extremes(shape):
    x = np.r_[-2000., -39., -34., -33.99, np.linspace(-20., 4., 195), 5., 8., 15., 35.].reshape(shape)
    before = x.copy()
    with np.errstate(under="ignore", divide="raise"):
        np.testing.assert_allclose(A._logcdf(x), A.log_ndtr(x), rtol=2.e-10, atol=0.)
    np.testing.assert_array_equal(x, before)


def test_skip_trial_on_an_interval_much_wider_than_the_likelihood(monkeypatch):
    grid = A._Grid(np.full(120, 5.e-8), np.full(120, 500.), 2.5e5, [], 3.)
    def stop(*args):
        pytest.fail("a very wide panel should bisect before evaluating the rules")
    monkeypatch.setattr(grid, "density", stop)
    assert grid.panel(7., 13., 13., grid.upper(7., 13.)) is None

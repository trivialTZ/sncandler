"""Finite mass posterior checks on synthetic stellar templates."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from sncandler import _amplitude as A


def inputs():
    # Two histories by two metallicities and two dust nodes.
    norm = np.arange(2., 10.).reshape(2, 4)
    t = np.array([[-3., 2., 3., .5], [4., 4.1, -1., .2]])
    live = np.array([[.65, .46], [.89, .5]])
    lim = [np.array([1., 1., 2., 2., 9., .4, .51, .1]), np.array([2., 3., 2., .5, 3., 1., 1., 2.])]
    return norm**2, t*norm, 23., live, lim, [.8, 1.2], 3.


def reference(args, bounds, linear, include, threshold):
    ff, f, chi, live, limits, sl, n = args
    live = np.repeat(live.ravel(), 2)
    def density(m):
        a = 10.**m/live
        prob = np.exp(-.5*(chi+a*a*ff.ravel()-2.*a*f.ravel()))
        if include:
            for response, sigma in zip(limits, sl):
                prob *= ndtr(n-response*a/sigma)
        return (10.**m if linear else 1.)*prob.mean()
    def integral(order, a):
        return quad(lambda x: density(x)*x**order, a, bounds[1], epsabs=1.e-16, epsrel=1.e-11)[0]
    norm, mu, m2 = [integral(k, bounds[0]) for k in range(3)]
    return mu/norm, np.sqrt(m2/norm-(mu/norm)**2), integral(0, threshold)/norm, norm


def test_probability_and_moments_match_independent_integrals():
    values = inputs()
    bounds = (-1.7, 1.3)
    r = A.integrate(*values, bounds, [-2., -.4, 0., .35, 5.])
    assert r["status"] == "finite" and r["n_models"] == 8
    for prior in ("log", "linear"):
        norms = []
        for group in ("measured", "joint"):
            info = r[prior][group]
            assert info["p_above"][-2.] == 1. and info["p_above"][5.] == 0.
            for cut in (-.4, 0., .35):
                mu, sd, p, norm = reference(values, bounds, prior == "linear", group == "joint", cut)
                assert info["mean_logm"] == pytest.approx(mu, abs=2.e-9)
                assert info["sd_logm"] == pytest.approx(sd, abs=2.e-9)
                assert info["p_above"][cut] == pytest.approx(p, abs=2.e-9)
            norms.append(norm)
        assert r[prior]["log_p_limits"] == pytest.approx(np.log(norms[1]/norms[0]), abs=2.e-9)

def single(t, norm, limits, bounds, cuts):
    return A.integrate(np.array([[norm**2]]), np.array([[t*norm]]), t**2, np.ones((1, 1)),
                       [np.array([s]) for s in limits], np.ones(len(limits)), 3., bounds, cuts)


def test_uninformative_and_negative_projection_are_integrable():
    a = single(0., 0., [], (7., 11.), [9.])
    assert a["log"]["joint"]["mean_logm"] == pytest.approx(9., abs=1.e-11)
    assert a["log"]["joint"]["sd_logm"] == pytest.approx(4./np.sqrt(12.), abs=1.e-10)
    assert a["log"]["joint"]["p_above"][9.] == pytest.approx(.5, abs=1.e-11)
    assert a["linear"]["joint"]["p_above"][9.] == pytest.approx((1.e11-1.e9)/(1.e11-1.e7), abs=1.e-11)
    for p in ("log", "linear"):
        assert a[p]["joint"] == a[p]["measured"]
        assert a[p]["log_p_limits"] == 0.
    b = single(-1.7, 1.e-9, [1.e-9], (7., 11.), [9.])
    assert b["log"]["joint"]["p_above"][9.] < b["log"]["measured"]["p_above"][9.] < .5


def test_reparameterizing_the_formed_mass_cannot_change_the_answer():
    ff, f, chi, live, limits, sl, n = inputs()
    scale = np.array([[3., .5], [.2, 9.]])
    a = np.repeat(scale, 2, axis=1)
    x = A.integrate(*inputs(), (-2., 2.), [-.4])
    y = A.integrate(ff*a*a, f*a, chi, live*scale, [v*a.ravel() for v in limits], sl, n, (-2., 2.), [-.4])
    for group in ("log", "linear"):
        assert y[group]["joint"]["mean_logm"] == pytest.approx(x[group]["joint"]["mean_logm"], abs=1.e-10)
        assert y[group]["joint"]["p_above"][-.4] == pytest.approx(x[group]["joint"]["p_above"][-.4], abs=1.e-10)


@pytest.mark.parametrize("sn", [4., 120., 4000., 80000.])
def test_linear_mass_closed_form_even_for_narrow_offcentre_peak(sn):
    mode = 2.118e9
    low, high = 4., 13.
    cut = np.log10(mode*(1.+.52/sn))
    a = single(sn, sn/mode, [], (low, high), [cut])
    assert a["status"] == "finite"
    tail = ndtr(-.52)/ndtr(sn*(1.-10.**low/mode))
    assert a["linear"]["joint"]["p_above"][cut] == pytest.approx(tail, abs=2.e-9)
    assert a["linear"]["joint"]["sd_logm"] > 0.


def test_competing_tight_constraints_with_no_template_near_the_data():
    r = single(200., 2.e-8, [6.e-8, 4.e-8], (6., 13.), [9., 10.])
    assert r["status"] == "finite"
    s = r["log"]
    assert np.isfinite(s["log_p_limits"]) and s["log_p_limits"] < -1000
    assert 8.7 < s["joint"]["mean_logm"] < 9.
    assert s["joint"]["p_above"][10.] < 1.e-8 < s["measured"]["p_above"][10.]


@pytest.mark.parametrize("b", [(), [1.], [2., 1.], [2., 2.], [np.nan, 1.], [-np.inf, 2.], [[1., 2.]], "12"])
def test_invalid_bounds(b):
    with pytest.raises(ValueError, match="amplitude_bounds"):
        A.check(b)


def test_refuse_unresolved_and_invalid_grids(monkeypatch):
    a = single(2., 1., [np.nan], (-1., 1.), [0.])
    assert a["status"] == "unavailable" and "log" not in a
    monkeypatch.setattr(A, "_MAX_PANELS", 1)
    b = single(600., 6.e-8, [], (4., 14.), [9.99])
    assert b["status"] == "unresolved" and "log" not in b

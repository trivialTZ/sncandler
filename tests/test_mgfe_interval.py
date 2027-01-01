"""SYNTHETIC additive index errors and pixel derivatives."""
import numpy as np
import pytest
from sncandler import hostspec as H


def measured(a, b, rho=0., sx=1., sy=1.):
    # One shared component of the pixel noise. The third pixel never enters.
    mg = dict(value=a, grad=np.array([sx, 0., 0.]))
    fe = dict(value=b, grad=np.array([rho * sy, np.sqrt(1. - rho**2) * sy, 0.]))
    return dict(Mgb=mg, Fe5270=fe, Fe5335=fe), np.array([1., 1., np.nan])


@pytest.mark.parametrize("confidence", [.5, .95, .997])
def test_equal_strengths_are_bounded_symmetrically(confidence):
    r, v = measured(8., 8.)
    o = H.mgfe_interval(r, v, confidence=confidence)
    assert o["status"] == "two_sided"
    delta = np.sqrt(-np.log1p(-confidence))
    np.testing.assert_allclose([o["lower"], o["upper"]], [8.-delta, 8.+delta], atol=1.e-11)


@pytest.mark.parametrize("a,b,rho", [
    (1., 5., 0.), (-.3, 1., -.2), (1.2, .8, .9), (5., 6., .95), (6., 5., -.97),
    (-.2, -.1, .99), (-.2, .8, -.99), (4., 3., 1.), (3., 3., -1.), (.1, .1, -1.),
    (4., 3., .99999999999), (4., 4., -.9999999), (20., 30., 0.)
])
def test_projected_extrema_against_independent_scan(a, b, rho):
    sx, sy = .8, .6
    r, v = measured(a, b, rho, sx, sy)
    out = H.mgfe_interval(r, v)
    width = np.sqrt(-2 * np.log(.05))
    theta = np.linspace(0., 2.*np.pi, 20001)
    x = a + width*sx*np.cos(theta)
    y = b + width*sy*(rho*np.cos(theta) + np.sqrt(1.-rho**2)*np.sin(theta))
    ok = (x >= 0.) & (y >= 0.)
    sample = np.sqrt(x[ok]*y[ok])
    assert sample.size
    assert out["upper"] == pytest.approx(sample.max(), abs=2.e-6)
    assert out["upper"] >= sample.max() - 1.e-10
    if (x.min() <= 0) or (y.min() <= 0):
        assert out["lower"] == 0 and out["status"] == "upper_limit"
    else:
        assert out["lower"] == pytest.approx(sample.min(), abs=2.e-6)
        assert out["lower"] <= sample.min() + 1.e-10
        assert out["status"] == "two_sided"
    assert out["cov"] == pytest.approx(sx * sy * rho)
    assert out["product_debiased"] == pytest.approx(a * b - sx * sy * rho)


@pytest.mark.parametrize("a,b,rho", [(-5., 2., .8), (-.1, -.1, -1.), (-2., -2., 0.), (-10., -10., 1.)])
def test_incompatible_with_absorption_has_no_interval(a, b, rho):
    o = H.mgfe_interval(*measured(a, b, rho))
    assert o["status"] == "incompatible"
    assert np.isnan(o["lower"]) and np.isnan(o["upper"]) and np.isnan(o["value"])
    assert o["mgb"] == a and o["fe"] == pytest.approx(b)


@pytest.mark.parametrize("a,b", [(0., 0.), (-np.sqrt(-2*np.log(.05)), 2.), (np.sqrt(-2*np.log(.05)), 6.)])
def test_axis_tangency(a, b):
    o = H.mgfe_interval(*measured(a, b))
    assert o["status"] == "upper_limit"
    assert o["lower"] == 0. and o["upper"] >= 0.
    if a < 0:
        assert o["upper"] == pytest.approx(0., abs=2.e-7)


def test_separate_iron_gradients_and_zero_variance():
    r, v = measured(4., 3.)
    r["Fe5335"] = dict(value=-1., grad=np.array([-.4, .2, 0.]))
    out = H.mgfe_interval(r, v)
    g = np.array([-.4 * .28, .72 + .2 * .28])
    assert out["fe_err"] == pytest.approx(np.linalg.norm(g))
    assert out["cov"] == pytest.approx(g[0])
    assert out["fe"] == pytest.approx(.72*3.-.28)
    assert (out["value"], out["err"]) == H.mgfe_from_indices(r, v)
    zero = H.mgfe_interval(r, np.zeros_like(v))
    assert zero["lower"] == pytest.approx(out["value"]) == zero["upper"]


@pytest.mark.parametrize("confidence", [0., -1., 1., 2., np.nan, np.inf])
def test_invalid_coverage(confidence):
    with pytest.raises(ValueError, match="confidence"):
        H.mgfe_interval(*measured(2., 3.), confidence=confidence)


def test_missing_and_invalid_gradients():
    r, v = measured(2., 3.)
    with pytest.raises(ValueError, match="variance"):
        H.mgfe_interval(r, [-1., 2., 0.])
    del r["Mgb"]["grad"]
    with pytest.raises(ValueError, match="gradient"):
        H.mgfe_interval(r, v)
    r["Mgb"]["value"] = np.nan
    out = H.mgfe_interval(r, v)
    assert out["status"] == "missing" and np.isnan(out["lower"]) and np.isnan(out["upper"])
    assert out["fe"] == pytest.approx(3.)


def test_missing_gaps_in_individual_bands():
    wave = np.arange(5160., 5400., .6)
    var = np.full_like(wave,.01)
    r = {name:H.lick(wave, np.ones_like(wave), var, name, return_gradient=True)
         for name in ("Mgb","Fe5270","Fe5335")}
    out = H.mgfe_interval(r,var)
    assert out["status"] == "missing"

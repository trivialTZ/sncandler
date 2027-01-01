"""Offline analytic light-curve and support checks for the Sérsic mixture."""
import numpy as np
import pytest
from scipy.special import gammainc, gammaincinv, gammaln

from sncandler import morph


@pytest.mark.parametrize("n", [.5, .504, .54, .586, .633, .719, .81, 1., 1.11, 1.54, 2., 2.85, 3.4, 4., 4.87, 5.5, 6., 6.28, 7.8, 8.])
def test_enclosed_light_and_differential_flux(n):
    r = np.geomspace(2.e-5, 1.e3, 809)
    t = gammaincinv(2*n, .5) * r**(1./n)
    exact = gammainc(2.*n, t)
    slope = np.exp(2*n*np.log(t) - t - gammaln(2*n) - np.log(n))
    a, s = morph.mog(n)
    assert np.isfinite(a).all() and np.isfinite(s).all()
    assert np.all(a >= 0.) and np.all(s > 0.)
    assert abs(a.sum() - 1.) < 1.e-12
    g = .5*(r[:, None]/s)**2
    assert np.max(np.abs((-np.expm1(-g)) @ a - exact)) < 1.e-4
    assert np.max(np.abs((2.*g*np.exp(-g)) @ a - slope)) < 3.e-4
    assert abs(-np.expm1(-.5/s**2) @ a - .5) < 3.e-6


def test_one_gaussian_is_exact():
    a, s = morph.mog(.5)
    assert (a > 0.).sum() == 1
    assert s[a.argmax()] == pytest.approx(1./np.sqrt(2.*np.log(2.)), abs=1.e-14, rel=0.)


def test_half_light_has_no_jump_at_grid_edges():
    r = np.geomspace(.001, 100., 31)

    def light(n):
        a, s = morph.mog(n)
        return -np.expm1(-.5*(r[:, None]/s)**2) @ a

    for n in np.geomspace(.5, 8., 121)[1:-1]:
        np.testing.assert_allclose(light(n*(1.-1.e-9)), light(n*(1.+1.e-9)), rtol=0., atol=1.e-8)


def test_nonnegative_solver_can_use_a_second_algorithm(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("Maximum number of iterations reached.")

    monkeypatch.setattr(morph, "nnls", fail)
    a, s = morph._mog_for_n(2.75)
    assert a.min() >= 0. and abs(a.sum()-1.) < 1.e-12
    assert abs(-np.expm1(-.5/s**2) @ a - .5) < 3.e-6

def test_mixture_return_values_cannot_poison_another_image():
    a, s = morph.mog(1.)
    a.fill(np.nan)
    s.fill(np.nan)
    b, widths = morph.mog(1.)
    assert np.isfinite(b).all() and np.isfinite(widths).all()


def test_point_response_does_not_build_a_galaxy_mixture(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("unexpected Sersic profile")

    data = np.zeros((11, 11))
    band = morph.Band(data, np.ones_like(data), np.ones((1, 1)))
    monkeypatch.setattr(morph, "mog", fail)
    image = band.render(5., 5., 0., 1., 1., 0.)
    data[5, 5] = 1.
    np.testing.assert_allclose(image, data, atol=1.e-14)

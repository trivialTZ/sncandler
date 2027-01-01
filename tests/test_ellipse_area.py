"""Synthetic elliptical apertures. Independent check by integrating horizontal chords."""
import numpy as np
import pytest
from scipy.integrate import quad

from sncandler import _aperture, imphot


def independent(m, dx, dy):
    inv = np.linalg.inv(m)
    a, b, c = (inv.T @ inv).ravel()[[0, 1, 3]]
    # Roots of the implicit conic at each side of the pixel.
    def chord(y):
        r = b*b*y*y-a*(c*y*y-1)
        if r <= 0:
            return 0.
        u, v = (-b*y + np.array([-1., 1.])*np.sqrt(r))/a
        return max(0., min(dx+.5, v)-max(dx-.5, u))

    y_lim = 1./np.sqrt(c-b*b/a)
    roots = [-y_lim, y_lim]
    for x in (dx-.5, dx+.5):
        d = (b*x)**2-c*(a*x*x-1)
        if d >= 0:
            roots.extend((-b*x+np.array([-1., 1.])*np.sqrt(d))/c)
    return quad(chord, dy-.5, dy+.5, epsabs=1.e-13, epsrel=1.e-12,
                points=[v for v in roots if dy-.5 < v < dy+.5])[0]


@pytest.mark.parametrize("matrix", [
    [[2., .7], [-.4, .91]], [[-3.4, .31], [1.2, -.7]],
    [[.21, -.2], [.04, .085]], [[1., 0.], [0., -1.]],
])
def test_independent_clipped_pixels(matrix):
    m = np.array(matrix)
    w = _aperture.ellipse((4, 6), 1.49, 1.57, m)
    for i, j in np.ndindex(w.shape):
        assert w[i, j] == pytest.approx(independent(m, j-1.49, i-1.57), abs=3.e-12)


@pytest.mark.parametrize("a,q,theta", [
    (7.88, .34, 1.3), (20., .01, .78), (.033, .2, .4), (2.8, .03, 0.),
    (12.5, .63, np.pi/2.), (13.2, .999, 2.1), (1.00001, .6, -.3),
])
def test_whole_ellipse(a, q, theta):
    m = imphot.ellipse_weights((64, 75), 32.46, 26.48, a, q, theta, sub=None)
    assert np.all((0 <= m) & (m <= 1))
    assert m.sum() == pytest.approx(np.pi*q*a*a, rel=1.e-12)
    n = imphot.ellipse_weights((75, 64), 26.48, 32.46, a, q, np.pi/2.-theta, sub=None)
    np.testing.assert_allclose(m, n.T, rtol=0., atol=5.e-13)
    if a < .1:
        assert m.sum() > 0. and not imphot.ellipse_weights((64, 75), 32.46, 26.48, a, q, theta).any()


def test_clipping_and_missing_pixels():
    w = imphot.ellipse_weights((60, 61), 23.4, 33.2, 12., .4, .9, sub=None)
    v = imphot.ellipse_weights((22, 23), 3.4, 3.2, 12., .4, .9, sub=None)
    np.testing.assert_allclose(w[30:52, 20:43], v, atol=1.e-13)
    image = np.ma.array(np.arange(506.).reshape(22, 23), mask=False)
    image[4, 1] = np.nan
    image[3, 2] = np.ma.masked
    r = [0., .01, .5, .5, 12.]
    f = imphot.curve_of_growth(image, 3.4, 3.2, 1., .4, .9, r, sub=None)
    assert f[0] == 0. and f[2] == f[3]
    assert f[-1] == pytest.approx(np.nansum(image.filled(0.)*v), rel=1.e-14)
    assert np.all(np.diff(f) >= 0)


def test_circle_and_tangency():
    for a in (.1, .5, 1., 1.001, 23.4):
        w = imphot.ellipse_weights((17, 18), 4.89, -.4, a, 1., .8, sub=None)
        np.testing.assert_allclose(w, _aperture.circle(w.shape, 4.89, -.4, a), atol=1.e-13)
    w = imphot.ellipse_weights((12, 11), 4., 7., 2.5, .6, 0., sub=None)
    assert np.count_nonzero(w[:, 7:]) == np.count_nonzero(w[9:, :]) == 0
    assert np.all(imphot.ellipse_weights((3, 7), 2., 1., 1.e5, .9, .1, sub=None) == 1.)
    assert not imphot.ellipse_weights((5, 4), -35., 5., 3., .9, .1, sub=None).any()


@pytest.mark.parametrize("sub", [0, -1, 3.4, True])
def test_sampling_must_be_explicit_integer(sub):
    with pytest.raises(ValueError, match="sub"):
        imphot.ellipse_weights((3, 4), 1., 1., 1., sub=sub)
    with pytest.raises(ValueError, match="sub"):
        imphot.curve_of_growth(np.ones((3, 4)), 1., 1., 1., .5, 0., [1.], sub=sub)


@pytest.mark.parametrize("q", [0., -1., np.nan, 1.5])
def test_no_silent_shape_changes(q):
    with pytest.raises(ValueError, match="axis ratio"):
        imphot.ellipse_weights((3, 4), 1., 1., 1., q, sub=None)


def test_degenerate_matrices():
    for m in ([1., 2.], np.zeros((2, 2)), [[1, 2], [2, 4]], [[1., np.nan], [0., 0.]]):
        with pytest.raises(ValueError, match="matrix"):
            _aperture.ellipse((10, 10), 1., 2., m)
    with pytest.raises(ValueError, match="centre"):
        _aperture.ellipse((10, 10), np.inf, 2., np.eye(2))

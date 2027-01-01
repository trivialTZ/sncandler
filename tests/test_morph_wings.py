"""SYNTHETIC: cropped Sérsic wings cannot reappear on the opposite image edge."""
import numpy as np
import pytest
from scipy.signal import fftconvolve
from scipy.special import ndtr
from sncandler import forced, morph


def gaussian(shape, source, margin=(0, 0)):
    x, y, re, n, q, theta = source
    assert n == .5
    sigma = re / np.sqrt(2.*np.log(2.))
    hy, hx = margin
    yy, xx = np.mgrid[-hy:shape[0]+hy, -hx:shape[1]+hx]
    c, s = np.cos(theta), np.sin(theta)
    u = (xx-x)*c + (yy-y)*s
    v = (yy-y)*c - (xx-x)*s
    return np.exp(-.5*(u*u+(v/q)**2)/sigma**2)/(2.*np.pi*sigma*sigma*q)


@pytest.mark.parametrize("shape,source", [
    ((33, 33), (4.8, 16., 30., .5, 1., .0)),
    ((29, 38), (1., 6., 19., .5, .24, .87)),
    ((28, 29), (23.4, 26., 14., .5, .32, -.6)),
    ((31, 41), (18., 12., 80., .5, .95, .1)),
])
def test_wide_gaussian_finite_stamp(shape, source):
    truth = gaussian(shape, source)
    m = forced.templates(shape, np.ones((1, 1)), [source])
    np.testing.assert_allclose(m[0], truth, rtol=0., atol=1.e-12)
    assert 0. < m.sum() < 1.
    for sky in [None, "constant"]:
        fit = forced.solve(truth, np.ones(shape), m, sky=sky)
        assert fit["flux"][0] == pytest.approx(1., abs=1.e-10)


@pytest.mark.parametrize("k", [1, 3])
def test_optical_integration_of_extended_galaxy(k):
    # Pixel-integrated circular Gaussian after optical convolution.
    shape = (29, 33)
    x, y, re, width = 3.9, 7.6, 16., 2.
    iy, ix = np.mgrid[-14*k:14*k+1, -14*k:14*k+1]
    psf = np.exp(-.5*(ix**2+iy**2)/(width*k)**2)
    s = np.hypot(width, re/np.sqrt(2.*np.log(2.)))
    dy = np.diff(ndtr((np.arange(shape[0]+1)-.5-y)/s))
    dx = np.diff(ndtr((np.arange(shape[1]+1)-.5-x)/s))
    expected = np.outer(dy, dx)
    m = forced.templates(shape, psf, [(x, y, re, .5, 1., 0.)], psf_oversample=k, psf_has_pixel=False)
    np.testing.assert_allclose(m[0], expected, rtol=0., atol=2.e-8)


def test_extended_source_convolution_all_psf_offsets():
    shape = (17, 19)
    source = (.3, 16., 15., .5, .48, .7)
    # An asymmetric off-axis ghost beyond half the width of the image.
    p = np.zeros((31, 35))
    p[15, 17], p[29, 32], p[1, 14] = .78, .17, .05
    truth = fftconvolve(gaussian(shape, source, (15, 17)), p, mode="valid")
    m = forced.templates(shape, p, [source])
    np.testing.assert_allclose(m[0], truth, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("n", [2.5, 4., 6., 8.])
def test_wings_do_not_change_for_larger_fft(n):
    src = [(6.1, 21.7, 7., n, .5, .4)]
    psf = morph.moffat_psf(3.2, half=13)
    a, b = [forced.templates((43, 51), psf, src, pad=pad) for pad in [2., 5.]]
    assert abs(a.sum()-b.sum()) < 1.e-4
    fit = forced.solve(a[0], np.ones_like(a[0]), b, sky=None)
    assert abs(fit["flux"][0]-1.) < 1.e-5

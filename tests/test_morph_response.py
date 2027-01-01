"""SYNTHETIC regression checks for a sampled, possibly signed effective PSF."""
import numpy as np
import pytest

from sncandler import morph


def signed_psf():
    # A normalised filter with genuine negative side lobes and nonzero edges.
    y, x = np.mgrid[-5:6, -7:8]
    p = np.exp(-0.5 * (x*x + y*y)) - 0.025 * np.exp(-0.06 * (x*x + y*y))
    return p / p.sum()


def test_scale_one_is_identity_for_a_signed_psf():
    p = signed_psf()
    np.testing.assert_allclose(morph.scale_psf(42*p, 1.0), p, atol=1e-14)
    # Tiny changes in scale must not discard an entire border.
    for scale in [1-1e-8, 1+1e-8]:
        np.testing.assert_allclose(morph.scale_psf(p, scale), p, rtol=0, atol=1e-8)


@pytest.mark.parametrize("has_pixel", [True, False])
@pytest.mark.parametrize("k", [1, 3])
def test_renderer_is_linear_in_unit_integral_psfs(has_pixel, k):
    p = signed_psf()
    q = np.abs(p)
    q /= q.sum()

    def image(psf):
        return morph.render((19, 21), 9.83, 9.40, 0.85, 1., q=0.63, theta=0.4,
                            psf=psf, oversample=k, psf_has_pixel=has_pixel)

    # A spatial or exposure mixture must give the mixture of the two images.
    np.testing.assert_allclose(image(7*p + 3*q), .7*image(p) + .3*image(q),
                               rtol=0, atol=1e-14)


@pytest.mark.parametrize("s", [.93, 1., 1.3])
def test_renderer_agrees_with_direct_optical_gaussian_integral(s):
    # Circular n=0.5 is Gaussian. Convolve analytically before integrating the pixel.
    from scipy.special import ndtr
    x0, y0 = 12.28, 11.63
    r = .59
    y, x = np.mgrid[-16:17, -16:17]
    p = np.exp(-.5*(x*x+y*y)/s**2)
    image = morph.render((25, 25), x0, y0, r*np.sqrt(2*np.log(2)), .5,
                         psf=p, oversample=7, psf_has_pixel=False)
    def axis(origin):
        return np.diff(ndtr((np.arange(26)-0.5-origin)/np.hypot(s, r)))
    expected = np.outer(axis(y0), axis(x0))
    # Finer quadrature cannot restore optical power beyond native Nyquist.
    # Allow for aliasing on both axes and a separate integration tolerance.
    alias_budget = 4 * ndtr(-np.pi * s)
    assert np.sum(np.abs(image - expected)) < alias_budget + .00025
    assert np.max(np.abs(image - expected)) < 1.e-4
    assert abs(image.sum() - 1.) < 1.e-4


@pytest.mark.parametrize("has_pixel", [True, False])
def test_replacing_psf_updates_pixel_response(has_pixel):
    data = np.zeros((25, 23))
    iv = np.ones_like(data)
    psf = morph.moffat_psf(2.3)
    band = morph.Band(data, iv, psf, psf_has_pixel=not has_pixel)
    args = (11.2, 12.4, .9, 1., .86, .2)
    band.set_psf(psf, psf_has_pixel=has_pixel)
    fresh = morph.Band(data, iv, psf, psf_has_pixel=has_pixel)
    np.testing.assert_allclose(band.render(*args), fresh.render(*args), atol=1e-14)


@pytest.mark.parametrize("p", [np.ones((4, 5)), np.ones(3), np.full((5, 5), np.nan),
                               np.zeros((5, 5)), -np.ones((3, 7))])
def test_psf_validation_matches_band(p):
    with pytest.raises(ValueError, match="PSF"):
        morph.render((9, 9), 4., 4., 1., 1., psf=p, oversample=1)
    with pytest.raises(ValueError, match="PSF"):
        morph.scale_psf(p, 1.2)


@pytest.mark.parametrize("scale", [0., -1., np.nan, np.inf])
def test_reject_invalid_stretch(scale):
    with pytest.raises(ValueError, match="scale"):
        morph.scale_psf(signed_psf(), scale)


def test_identity_degradation_agrees_for_a_signed_rectangular_psf():
    p = signed_psf()
    image = np.pad(p, ((10, 10), (8, 8)))
    result = morph.degrade(image, 1., p, 1., 1., 1., 15., 15.,
                           kernel=np.ones((1, 1)))
    assert result["psf"].shape[0] == result["psf"].shape[1]
    np.testing.assert_allclose(result["image"], image, atol=1.e-14)
    half = result["psf"].shape[0]//2
    np.testing.assert_allclose(result["psf"][half-5:half+6, half-7:half+8], p, atol=1.e-14)
    assert result["psf"].sum() == pytest.approx(1.)

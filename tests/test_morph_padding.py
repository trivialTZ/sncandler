"""Wide, asymmetric synthetic PSFs at cutout edges. Direct sums never wrap."""
import numpy as np
import pytest
from scipy.signal import fftconvolve

from sncandler import morph


def stamp(k, height=12, width=18):
    p = np.zeros((2 * height * k + 1, 2 * width * k + 1))
    p[height*k, width*k] = 1.
    p[height*k, (width-17)*k] = .02
    p[(height-11)*k, (width+2)*k] = .011
    p[(height+2)*k, (width+4)*k] = -.003
    return p / p.sum()


def test_an_off_image_psf_wing_cannot_wrap_into_a_small_cutout():
    p = np.zeros((29, 29))
    p[14, 14], p[14, 1] = 1., .02
    a = np.ones((9, 9))
    b = morph.Band(a, a, p)
    r = b.render(0., 1., 0., 1., 1., 0.)
    truth = np.zeros_like(a)
    truth[1, 0] = 1. / 1.02
    np.testing.assert_allclose(r, truth, atol=1.e-14)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("sampling", ["fourier", "point"])
def test_asymmetric_wide_psf_convolves_light_outside_all_four_edges(k, sampling):
    a = np.ones((11, 15))
    p = stamp(k)
    b = morph.Band(a, a, p, psf_oversample=k, sampling=sampling)
    x0, y0, sigma = 2.4, .35, 7.6
    y, x = np.mgrid[-12*k:(a.shape[0]-1+12)*k+1, -18*k:(a.shape[1]-1+18)*k+1] / k
    g = np.exp(-.5*((x-x0)**2+(y-y0)**2)/sigma**2)/(2.*np.pi*sigma**2)
    expected = fftconvolve(g, p, mode="valid")[::k, ::k]
    image = b.render(x0, y0, sigma*np.sqrt(2.*np.log(2.)), .5, 1., 0.)
    np.testing.assert_allclose(image, expected, rtol=0., atol=1.e-13)


@pytest.mark.parametrize("has_pixel", [True, False])
def test_changed_psf_size_refreshes_shape_and_preserves_integration_in_refits(has_pixel):
    a = np.ones((11, 13))
    small = np.ones((1, 1))
    b = morph.Band(a, a, small, pad=2.6, psf_oversample=2, psf_has_pixel=has_pixel)
    old = b.N
    p = stamp(2)
    b.set_psf(p, psf_has_pixel=has_pixel)
    assert b.N[1] > old[1]
    args = (1.2, 2., 1., 1.3, .8, -.3)
    fresh = morph.Band(a, a, p, pad=2.6, psf_oversample=2, psf_has_pixel=has_pixel)
    clone, = morph._rebanded([b], 1.)
    for v in [b, clone]:
        assert v.N == fresh.N
        np.testing.assert_allclose(v.render(*args), fresh.render(*args), atol=1.e-14)
    b.set_psf(small, psf_has_pixel=has_pixel)
    assert b.N == old
    assert (b.box is None) == has_pixel


def test_zero_radius_in_point_sampling_is_a_point_source():
    a = np.ones((11, 15))
    p = morph.moffat_psf(2.6, half=8)
    args = (3., 5., 0., 1., 1., 0.)
    expected = morph.Band(a, a, p).render(*args)
    np.testing.assert_allclose(morph.Band(a, a, p, sampling="point").render(*args), expected)


@pytest.mark.parametrize("pad", [.8, np.nan, np.inf, False, None])
def test_padding_is_an_expansion_factor(pad):
    a = np.ones((7, 9))
    with pytest.raises(ValueError, match="pad"):
        morph.Band(a, a, a, pad=pad)

def test_padding_an_elongated_kernel_does_not_expand_the_other_axis(monkeypatch):
    from sncandler import forced
    original = morph.Band
    grids = []

    def report(*args, **kwargs):
        b = original(*args, **kwargs)
        grids.append(b.N)
        return b

    monkeypatch.setattr(morph, "Band", report)
    p = np.ones((41, 3))
    t = forced.templates((3, 77), p, [(38., 1.)])
    assert grids[0][0] >= 43
    assert 154 <= grids[0][1] <= 180
    assert t.sum() == pytest.approx(3. / 41.)

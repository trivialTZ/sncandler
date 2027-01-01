"""Independent integrations over square detector pixels for PSF width fits."""
import numpy as np
import pytest
from scipy.special import ndtr

from sncandler import morph


def gaussian(axis, width, pixel):
    if pixel:
        return ndtr((axis+.5)/width) - ndtr((axis-.5)/width)
    return np.exp(-.5*(axis/width)**2)


def setup(k, pixel, x, y, change, sigma=.61):
    h = 11
    t = np.arange(-k*h, k*h+1)/k
    a = gaussian(t, sigma, pixel)
    p = np.outer(a, a)
    axis = np.arange(-h, h+1)
    if pixel:
        # Scale the whole effective response around the displaced centre.
        u = gaussian((axis-x)/change, sigma, True)/change
        v = gaussian((axis-y)/change, sigma, True)/change
    else:
        # Stretch the optical profile, then integrate the detector once.
        u = gaussian(axis-x, sigma*change, True)
        v = gaussian(axis-y, sigma*change, True)
    return 3.71+800*np.outer(v, u), p, [(h+x, h+y)]


@pytest.mark.parametrize("pixel", [False, True])
@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize("change,x,y", [(1., .49, -.39), (.94, -.22, .14), (1.075, .08, -.03)])
def test_recover_scale_of_fine_input(pixel, k, change, x, y):
    d, p, pos = setup(k, pixel, x, y, change)
    ratios = change+np.arange(-3, 4)*.013
    width, err = morph.psf_scale_from_stars(d, np.full_like(d, 4.), p, pos, scales=ratios,
                                            psf_oversample=k, psf_has_pixel=pixel, half=6, return_err=True)
    assert width[0] == pytest.approx(change, abs=.0006)
    assert np.isfinite(err[0]) and 0 < err[0] < .01


@pytest.mark.parametrize("kw", [
    dict(psf_oversample=0), dict(psf_oversample=True), dict(psf_oversample=1.5),
    dict(psf_has_pixel=None), dict(psf_has_pixel="false"),
])
def test_check_response_even_before_rejecting_stamps(kw):
    d, p, _ = setup(1, True, 0., 0., 1.)
    with pytest.raises(ValueError):
        morph.psf_scale_from_stars(d, np.ones_like(d), p, [], scales=[.95, 1., 1.05], **kw)

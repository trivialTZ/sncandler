"""Synthetic spectra on non-square pixels, tests in angular coordinates."""
import numpy as np
import pytest
from astropy.wcs import WCS

from sncandler import _aperture, hostspec


class Affine:
    """Centre given in pixels, CD in degrees."""
    def __init__(self, cd):
        self.pixel_scale_matrix = np.asarray(cd)/3600.

    def all_world2pix(self, x, y, origin):
        return x, y


def block(cd, n=65):
    data = np.ones((5, n, n))
    y, x = np.mgrid[:n, :n]-n//2
    u, v = np.array(cd) @ np.stack((x.ravel(), y.ravel()))
    data[:3] = np.array([u*u, v*v, u*v]).reshape(3, n, n)
    data[3] = x+2*y
    return dict(wcs=Affine(cd), data=data, var=np.ones_like(data), fwhm=2., unit=1.,
                instrument="MUSE", wave_vac=np.arange(5000., 5005.), frame_in="vacuum")


@pytest.mark.parametrize("cd", [
    [[-.2, 0.], [0., .5]], [[.5, -.15], [0., .35]], [[.2, -.3], [-.6, -.4]],
    [[0., 1.], [-.25, 0.]], [[1., -.1], [.04, -.24]],
])
def test_shape_matters_for_nonuniform_light(cd):
    cube = block(cd)
    a = hostspec.extract_aperture(cube, 32.1, 31.2, 1.7)
    w = _aperture.ellipse((65, 65), 32.1, 31.2, 1.7*np.linalg.inv(cd))
    np.testing.assert_allclose(a.flux, np.sum(cube["data"]*w, axis=(1, 2)), atol=1.e-10)
    np.testing.assert_allclose(a.ivar, 1./(w*w).sum(), rtol=1.e-10)
    assert a.attrs["coverage"] == pytest.approx(1.)
    assert a.flux.iloc[-1] == pytest.approx(np.pi*1.7**2/abs(np.linalg.det(cd)))
    assert a.attrs["pixel_area_arcsec2"] == pytest.approx(abs(np.linalg.det(cd)))


@pytest.mark.parametrize("cd", [
    [[-.2, 0.], [0., .5]], [[.5, -.15], [0., .35]], [[.2, -.3], [-.6, -.4]],
    [[0., 1.], [-.25, 0.]], [[.4, .39], [0., -.28]],
])
@pytest.mark.parametrize("sigma", [.015, .08, .2, .5, .95])
def test_blur_covariance_in_the_sky(cd, sigma):
    cube = block(cd, n=101)
    orig = hostspec.extract_aperture(cube, 50., 50., .87)
    t = hostspec.extract_aperture(cube, 50., 50., .87, sigma)
    delta = (t.flux-orig.flux)/orig.flux.iloc[-1]
    np.testing.assert_allclose(delta, [sigma**2, sigma**2, 0., 0., 0.], atol=2.e-10, rtol=2.e-9)
    assert t.attrs["coverage"] == pytest.approx(1., abs=1.e-10)
    assert t.attrs["n_eff"] > orig.attrs["n_eff"]


@pytest.mark.parametrize("cd", [[[.25, .11], [0., -.55]], [[-.4, 0.], [0., .7]]])
def test_half_plane_symmetry_after_blur(cd):
    cube = block(cd)
    t = hostspec.extract_aperture(cube, -.5, 32., 1.3, .43)
    assert t.attrs["coverage"] == pytest.approx(.5, abs=1.e-11)
    assert t.attrs["coverage_geometric"] == pytest.approx(.5, abs=1.e-11)
    assert t.flux.iloc[-1] == pytest.approx(.5*np.pi*1.3**2/abs(np.linalg.det(cd)))
    assert np.allclose(t.fraction_retained, .5)


def test_astropy_reversed_axes_and_polar_position():
    cd = [[.13, .45], [-.35, .06]]
    cube = block(cd)
    w = WCS(naxis=2)
    w.wcs.ctype = ["DEC--TAN", "RA---TAN"]
    w.wcs.crval, w.wcs.crpix = [89.7, 359.999], [33., 33.]
    w.wcs.cd = np.array(cd)/3600.
    w.wcs.set()
    cube["wcs"] = w
    t = hostspec.extract_aperture(cube, 359.999, 89.7, 1.8, .4)
    assert t.attrs["x_pix"] == pytest.approx(32., abs=1.e-7)
    assert t.attrs["y_pix"] == pytest.approx(32., abs=1.e-7)
    assert t.flux.iloc[-1] == pytest.approx(np.pi*1.8**2/abs(np.linalg.det(cd)), rel=1.e-8)


@pytest.mark.parametrize("cd", [np.zeros((2, 2)), np.array([[np.nan, 1.], [1., 2.]]),
                                 np.array([[.4, -.1], [-.8, .2]])])
def test_singular_geometry(cd):
    cube = block(np.eye(2))
    cube["wcs"] = Affine(cd)
    with pytest.raises(ValueError, match="pixel scale"):
        hostspec.extract_aperture(cube, 32., 32., 1.)


@pytest.mark.parametrize("r", [0., -1., np.nan, np.inf])
def test_radius(r):
    with pytest.raises(ValueError, match="radius"):
        hostspec.extract_aperture(block([[1., .1], [0., 1.]]), 32., 32., r)

def test_distortion_changes_area_away_from_reference():
    from astropy.wcs import Sip
    cd = np.diag([-.4, .4])
    cube = block(cd)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    w.wcs.crval, w.wcs.crpix = [359.999, -30.], [33., 33.]
    w.wcs.cd = cd/3600.
    a = np.zeros((3, 3))
    a[2, 0] = .002
    w.sip = Sip(a, np.zeros_like(a), None, None, w.wcs.crpix)
    cube["wcs"] = w
    pos = w.pixel_to_world(51., 20.)
    t = hostspec.extract_aperture(cube, pos.ra.deg, pos.dec.deg, .7)
    area = .4**2*(1.+2.*.002*19.)
    assert t.attrs["pixel_area_arcsec2"] == pytest.approx(area, rel=5.e-7)
    assert t.flux.iloc[-1] == pytest.approx(np.pi*.7**2/area, rel=5.e-7)


def test_reflected_grid_gives_same_weight_for_the_same_source():
    cd = np.array([[-.25, -.1], [.08, .36]])
    cube = block(cd)
    cube["data"][0, 15, 1] += 3.e4
    t = hostspec.extract_aperture(cube, .3, 16., 1., .23)
    cube["data"] = cube["data"][:, :, ::-1]
    cube["wcs"] = Affine(cd @ np.diag([-1., 1.]))
    v = hostspec.extract_aperture(cube, 63.7, 16., 1., .23)
    np.testing.assert_allclose(t.flux, v.flux, rtol=1.e-10)
    np.testing.assert_allclose(t.ivar, v.ivar, rtol=1.e-10)
    assert t.attrs["coverage"] == pytest.approx(v.attrs["coverage"], rel=1.e-10)

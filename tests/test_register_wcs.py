"""SYNTHETIC. Register a cube on a rectangular/skew grid using a known WCS offset."""
import numpy as np
import pytest
from astropy.wcs import WCS

from sncandler import starpop as sp


def setup(cd, shift, flip=(False, False)):
    def make(off, reverse):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"][::(-1 if reverse else 1)]
        w.wcs.crval = [359.999, 70.][::(-1 if reverse else 1)]
        w.wcs.crpix = np.array([19., 19.])+off
        w.wcs.cd = cd[::(-1 if reverse else 1)]/3600.
        w.wcs.set()
        return w
    wc, wr = make(shift, flip[0]), make([0., 0.], flip[1])
    y, x = np.mgrid[:36, :36]-18.
    a = np.exp(-.5*((x/3.)**2+(y/4.)**2))+.7*np.exp(-((x+6.)**2+(y-5.)**2)/5.)
    data = np.broadcast_to(a, (32, *x.shape))
    cube = dict(wcs=wc, wave_vac=np.linspace(5600., 6700., 32), data=data, var=np.ones_like(data),
                instrument="MUSE", unit=1.e-20, fwhm=2.5, frame_in="vacuum")
    return cube, (a.copy(), wr)


@pytest.mark.parametrize("cd", [np.diag([-.2, .5]), np.array([[-.3, .3], [0., .4]]),
                                np.array([[.4, .3], [-.3, .4]])])
@pytest.mark.parametrize("flip", [(False, False), (False, True), (True, False), (True, True)])
def test_registration_uses_each_pixel_axis(cd, flip):
    shift = np.array([2., -1.])
    cube, reference = setup(cd, shift, flip=flip)
    r = sp.register_cube(cube, reference, max_shift=2., coarse=.2, fine=.1, smooth_fwhm=.8)
    assert r["status"] == "ok"
    np.testing.assert_allclose([r["dx_pix"], r["dy_pix"]], shift, atol=1.e-6)
    np.testing.assert_allclose([r["dx_as"], r["dy_as"]], np.linalg.norm(cd, axis=0)*shift, atol=1.e-7)
    assert r["shift_as"] == pytest.approx(np.linalg.norm(cd@shift), abs=1.e-7)
    assert r["rho_peak"] == pytest.approx(1., abs=1.e-8)
    site = sp.site_spectrum(cube, 359.999, 70., 1., registration=r)
    assert site["site"].attrs["x_pix"] == pytest.approx(18., abs=1.e-6)
    assert site["site"].attrs["y_pix"] == pytest.approx(18., abs=1.e-6)
    assert site["position_used"] == "registered"


@pytest.mark.parametrize("flip", [(False, False), (True, True)])
def test_old_registration_uses_the_recorded_scale(flip):
    cd = np.diag([-.2, .5])
    cube, _ = setup(cd, [2., -1.], flip=flip)
    s = np.sqrt(abs(np.linalg.det(cd)))
    reg = dict(status="ok", pixscale_as=s, dx_as=s*2., dy_as=-s)
    site = sp.site_spectrum(cube, 359.999, 70., .9, registration=reg)["site"]
    assert site.attrs["x_pix"] == pytest.approx(18., abs=1.e-6)
    assert site.attrs["y_pix"] == pytest.approx(18., abs=1.e-6)


def test_nearby_sky_reference_in_another_coordinate_frame():
    cd = np.diag([-.4, .4])
    cube, (img, w) = setup(cd, [1., -2.])
    # A Galactic WCS using a rotated tangent basis for the same pointing.
    center = w.pixel_to_world(18., 18.).galactic
    a, b = center.spherical_offsets_to(w.pixel_to_world([19., 18.], [18., 19.]).galactic)
    other = WCS(naxis=2)
    other.wcs.ctype = ["GLON-TAN", "GLAT-TAN"]
    other.wcs.crpix = [19., 19.]
    other.wcs.crval = [center.l.deg, center.b.deg]
    other.wcs.cd = np.array([a.deg, b.deg])
    other.wcs.set()
    r = sp.register_cube(cube, (img, other), max_shift=2., coarse=.4, fine=.1)
    assert r["status"] == "ok"
    np.testing.assert_allclose([r["dx_pix"], r["dy_pix"]], [1., -2.], atol=1.e-6)

@pytest.mark.parametrize("ra", [0., 120., 359.999])
def test_coincident_pixel_edges_do_not_lose_footprint_due_to_rounding(ra):
    cube, (img, w) = setup(np.diag([-.4, .4]), [0., 0.])
    for header in (cube["wcs"], w):
        header.wcs.crval = [ra, 16.]
        header.wcs.set()
    r = sp.register_cube(cube, (img, w), max_shift=1., coarse=.4, min_overlap=1.)
    assert r["status"] == "ok"
    assert r["frac_overlap"] == 1.
    assert r["rho_zero"] == pytest.approx(1., abs=1.e-10)

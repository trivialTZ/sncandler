"""SYNTHETIC. Registration must ignore masked spectra and missing reference pixels."""
import numpy as np
import pytest
from astropy.wcs import WCS

from sncandler import hostspectra, imphot, starpop as sp


def make():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [150., 2.], [14., 14.]
    w.wcs.cdelt = [-.4/3600., .4/3600.]
    y, x = np.mgrid[:28, :28]
    img = np.exp(-((x-14.)**2+(y-12.)**2)/5.)+.6*np.exp(-((x-20.)**2+(y-7.)**2)/6.)
    d = np.broadcast_to(img, (32, *img.shape)).copy()
    cube = dict(data=np.ma.array(d, mask=False), var=np.ma.array(np.ones_like(d), mask=False),
                wcs=w, wave_vac=np.linspace(5600., 6800., len(d)))
    return cube, (np.ma.array(img.copy(), mask=False), w)


def align(cube, ref, **kw):
    return sp.register_cube(cube, ref, max_shift=1.2, smooth_fwhm=.5, coarse=.4, fine=.2, **kw)


def test_broadband_sparse_variance_and_masked_spectra():
    cube, (im, _) = make()
    cube["data"].data[0, 12, :] = 1.e15
    cube["data"].mask[0, 12, 1] = True
    cube["var"][0, 12, 2:6] = [np.nan, -1., 0., np.inf]
    cube["var"].mask[0, 12, 6] = True
    cube["data"][0, 12, 7] = np.inf
    cube["var"][:-1, 8, 8] = 0.
    cube["data"].mask[:, 10, 10] = True
    got = sp._broadband(cube, (5600., 6800.), chunk=7)
    np.testing.assert_allclose(got[12, 1:8], im[12, 1:8], rtol=1.e-12)
    assert np.isnan(got[8, 8]) and np.isnan(got[10, 10])
    # A masked or non-finite wavelength inside the band is also absent.
    cube["wave_vac"] = np.ma.array(cube["wave_vac"], mask=False)
    cube["wave_vac"].mask[4] = True
    cube["wave_vac"][14] = np.nan
    cube["data"][[4, 14]] = 1.e6
    assert sp._broadband(cube, (5600., 6800.))[15, 15] == pytest.approx(im[15, 15])


@pytest.mark.parametrize("kind", ["reference", "cube", "variance"])
def test_outliers_cannot_move_the_solution(kind):
    cube, (ref, w) = make()
    if kind == "reference":
        ref.data[12, 16] = 1.e9
        ref.mask[12, 16] = True
    else:
        cube["data"].data[:, 12, 16] = 1.e9
        cube["data" if kind == "cube" else "var"].mask[:, 12, 16] = True
    r = align(cube, (ref, w))
    assert r["status"] == "ok"
    assert r["rho_peak"] > .998
    assert r["shift_as"] < .01
    assert r["n_overlap"] <= r["n_cube"] <= ref.size
    assert .8 < r["frac_overlap"] <= 1.


def test_reference_with_a_small_island_of_data():
    cube, (ref, w) = make()
    ref.mask[:] = True
    ref.mask[5:19, 8:22] = False
    assert align(cube, (ref, w))["status"] == "rejected"
    r = align(cube, (ref, w), min_overlap=.2)
    assert r["status"] == "ok"
    assert .2 < r["frac_overlap"] < .3


def test_flat_or_invalid_reference():
    cube, (ref, w) = make()
    assert align(cube, (np.ones_like(ref), w))["status"] == "rejected"
    ref.mask[:] = True
    assert align(cube, (ref, w))["status"] == "rejected"
    cube["var"][:] = 0.
    assert align(cube, (ref, w))["status"] == "cube image mostly blank"


@pytest.mark.parametrize("minimum", [np.nan, -.1, 1.1])
def test_bad_overlap(minimum):
    with pytest.raises(ValueError, match="min_overlap"):
        align(*make(), min_overlap=minimum)


def test_site_masks_legacy_cutout_using_ivar(monkeypatch):
    cube, (ref, w) = make()
    iv = np.ma.array(np.ones((1, *ref.shape)), mask=False)
    iv[0, 12, 1:5] = [0., np.nan, -2., np.inf]
    iv.mask[0, 12, 5] = True
    ref.mask[12, 6] = True
    monkeypatch.setattr(imphot, "legacy_cutout", lambda *a, **k: dict(image=ref[None], ivar=iv, wcs=w))
    seen = []

    def record(cube, reference):
        seen.append(sp._reference(reference)[0])
        return dict(status="rejected")

    def finish(*args, **kw):
        raise RuntimeError("stop after alignment")

    monkeypatch.setattr(sp, "register_cube", record)
    monkeypatch.setattr(sp, "site_spectrum", finish)
    with pytest.raises(RuntimeError, match="stop after alignment"):
        hostspectra.site(cube, 150., 2., .03, radius_arcsec=1.5)
    assert len(seen) == 1
    assert np.isnan(seen[0][12, 1:7]).all()
    np.testing.assert_allclose(seen[0][13], ref[13])

@pytest.mark.parametrize("kw", [
    {"fine": 0.}, {"coarse": 0.}, {"max_shift": np.inf}, {"max_shift": -2.},
    {"min_rho": -2.}, {"min_rho": np.nan}, {"smooth_fwhm": -1.}, {"smooth_fwhm": np.nan},
])
def test_invalid_registration_parameters(kw):
    with pytest.raises(ValueError, match="registration"):
        sp.register_cube(*make(), **kw)


def test_no_overlap_is_missing_correlation():
    cube, (im, w) = make()
    im.mask[:] = True
    r = align(cube, (im, w))
    assert r["status"] == "rejected" and r["n_overlap"] == 0
    assert np.isnan(r["rho_peak"]) and np.isnan(r["rho_zero"])

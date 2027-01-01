"""Point-source calibration must be independent of the target being sized."""
import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS

from sncandler import imphot, morph, query


def field(offsets):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = [359.9999, 0.], [101, 101], [-.25/3600, .25/3600]
    ra, dec = w.pixel_to_world_values(100. - 4*np.array(offsets), np.full(len(offsets), 100.))
    cat = pd.DataFrame(dict(type="PSF", ra=ra, dec=dec, flux_r=50., flux_ivar_r=100.,
                            sep=np.abs(offsets), shape_r=0., sersic=0., shape_e1=0., shape_e2=0.))
    cat.index = [8]*len(cat)
    return w, cat


def stamps(w):
    image = np.ones((1, 201, 201))
    return dict(wcs=w, image=image, ivar=image, xy=(100., 100.), bands="r", layer="ls-dr10", pixscale=.25)


def test_galaxy_is_not_a_reference_star_in_either_field(monkeypatch):
    w, cat = field([.75, -10.])
    _, wide = field([.75, -10., 10.])
    monkeypatch.setattr(query, "legacy_surveys", lambda *a, **kw: wide)
    monkeypatch.setattr(imphot, "legacy_cutout", lambda *a, **kw: stamps(w))
    calls = []

    def obtain(im, iv, xy, **kw):
        calls.append(xy)
        return dict(psf=morph.moffat_psf(3.), fwhm_pix=3., width_sd=.04, n_stars=len(xy),
                    beta=3.5, psf_oversample=1, phase_resultant=(.1, .1))

    monkeypatch.setattr(morph, "star_psf", obtain)
    monkeypatch.setattr(morph, "fit_sersic", lambda *a, **kw: dict(status="ok", flags=[]))
    fit = morph.from_legacy(359.9999, 0., "r", catalogue=cat, mask_neighbours=False)
    assert fit["psf_info"]["r"]["field_arcsec"] == 240.
    np.testing.assert_allclose(calls, [[(140., 100.), (60., 100.)]], atol=1.e-7)


def test_no_circular_psf_without_independent_stars(monkeypatch):
    w, cat = field([.75, -10.])
    monkeypatch.setattr(query, "legacy_surveys", lambda *a, **kw: cat)
    monkeypatch.setattr(imphot, "legacy_cutout", lambda *a, **kw: stamps(w))
    monkeypatch.setattr(morph, "star_psf", lambda *a, **kw: pytest.fail("target should be excluded"))
    f = morph.from_legacy(359.9999, 0., "r", catalogue=cat, mask_neighbours=False,
                          max_sep=.9, psf_oversample=3)
    assert f["status"] == "failed" and any("no oversampled" in flag for flag in f["flags"])


def test_exclusion_removes_star_but_keeps_bright_neighbour_veto():
    w, cat = field([.75, 5.5, -10.])
    xy = morph.psf_stars(cat, w, (201, 201), exclude=(359.9999, 0., 1.))
    np.testing.assert_allclose(xy, [(140., 100.)])


@pytest.mark.parametrize("gap", [0., .025, .265, .75])
def test_unresolved_bright_neighbour(gap):
    w, cat = field([2., 2.+gap, -10.])
    cat["type"] = ["PSF", "EXP", "PSF"]
    xy = morph.psf_stars(cat, w, (201, 201))
    np.testing.assert_allclose(xy, [(140., 100.)])


def test_duplicated_catalogue_marker_and_faint_companion_do_not_veto():
    w, cat = field([.5, .6, 2.])
    cat["type"] = [b"PSF ", b"DUP ", b"EXP "]
    cat["flux_r"] = [50., 100., .5]
    np.testing.assert_allclose(morph.psf_stars(cat, w, (201, 201)), [(98., 100.)])


@pytest.mark.parametrize("column,value", [("ra", np.inf), ("dec", 100.), ("flux_r", np.nan),
                                          ("flux_ivar_r", np.inf), ("flux_ivar_r", 0.)])
def test_invalid_measurements_cannot_calibrate(column, value):
    w, cat = field([-10., 10.])
    cat.iloc[0, cat.columns.get_loc(column)] = value
    with np.errstate(invalid="raise"):
        np.testing.assert_allclose(morph.psf_stars(cat, w, (201, 201)), [(60., 100.)])


def test_standalone_star_selection_accepts_native_columns_and_masks():
    from astropy.table import MaskedColumn, Table
    w, cat = field([-10., 10.])
    source = Table.from_pandas(cat.reset_index(drop=True))
    source["flux_ivar_r"] = MaskedColumn([1.e3, 1.e3], mask=[True, False])
    source.rename_columns(source.colnames, [c.upper() for c in source.colnames])
    np.testing.assert_allclose(morph.psf_stars(source, w, (201, 201)), [(60., 100.)])


@pytest.mark.parametrize("exclude", [(0., 0., -1.), (0., np.inf, 1.), (0., 95., 1.), (0., 0.)])
def test_bad_exclusion(exclude):
    w, cat = field([-10., 10.])
    with pytest.raises(ValueError, match="exclude"):
        morph.psf_stars(cat, w, (201, 201), exclude=exclude)


def test_footprint_uses_requested_half_size(monkeypatch):
    w, cat = field([-21., 21.])
    monkeypatch.setattr(imphot, "legacy_cutout", lambda *a, **kw: stamps(w))
    calls = []
    monkeypatch.setattr(morph, "star_psf", lambda im, iv, xy, **kw: calls.append(xy))
    morph.psf_from_stars(359.9999, 0., "r", catalogue=cat, half=12, widen_arcsec=None)
    np.testing.assert_allclose(calls, [[(184., 100.), (16., 100.)]], atol=1.e-7)

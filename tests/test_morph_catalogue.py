"""Local Tractor rows may have been collected around a different position."""
import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS
from astropy.table import Table, MaskedColumn

from sncandler import imphot, morph


def rows():
    return pd.DataFrame(dict(ra=[359.999, .0001], dec=[0., 0.], type=["EXP", "DEV"],
        shape_r=[7., 1.1], shape_e1=[.1, -.05], shape_e2=[.2, .15], sersic=[1., 4.],
        sep=[0., 3.96], ref_cat="", gaia_phot_g_mean_mag=np.nan), index=[5, 5])


@pytest.fixture
def fit(monkeypatch):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [0., 0.], [51, 51]
    w.wcs.cdelt = [-.262 / 3600., .262 / 3600.]
    pixels = np.ones((1, 101, 101))
    cut = dict(wcs=w, image=pixels, ivar=pixels, xy=(50., 50.), bands="r", layer="ls-dr10", pixscale=.262)
    monkeypatch.setattr(imphot, "legacy_cutout", lambda *a, **kw: cut)
    monkeypatch.setattr(morph, "fit_sersic", lambda *a, **kw: dict(status="ok", flags=[]))
    monkeypatch.setattr(morph, "segment_mask", lambda *a: (np.zeros((101, 101), bool), None))
    def run(cat, **kw):
        return morph.from_legacy(0., 0., "r", catalogue=cat, psfs={"r": morph.moffat_psf(3.)}, **kw)
    return run


def test_cached_cone_recalculated_before_size_selection(fit):
    t = rows()
    original = t.copy()
    for x in (t, t.iloc[::-1]):
        f = fit(x)
        assert f["tractor_type"] == "DEV"
        assert f["tractor_sep"] == pytest.approx(.36, abs=1.e-8)
        assert f["size_arcsec"] == 30.
    pd.testing.assert_frame_equal(t, original)


def test_catalogue_without_precalculated_distance(fit):
    f = fit(rows().drop(columns="sep"))
    assert f["tractor_type"] == "DEV"
    assert f["tractor_sep"] == pytest.approx(.36, abs=1.e-8)


def test_primary_and_duplicate_markers_precede_association(fit):
    cat = rows()
    cat["brick_primary"] = ["t", "false"]
    cat["ra"] = [.0002, .0001]
    cat["sep"] = [.72, .36]
    assert fit(cat)["tractor_type"] == "EXP"
    cat["brick_primary"] = True
    cat["type"] = [b"EXP ", b"DUP "]
    assert fit(cat)["tractor_type"] == "EXP"


def test_sky_position_takes_precedence_over_invalid_zero_separation(fit):
    t = rows()
    t["dec"] = [95., 0.]
    assert fit(t)["tractor_type"] == "DEV"
    assert "tractor_sep" not in fit(t, max_sep=.25)


def test_sparse_native_catalogue_masks_angular_neighbour(fit):
    t = Table.from_pandas(rows()[["type", "ra", "dec"]].reset_index(drop=True))
    t["shape_r"] = MaskedColumn([1, 7], mask=[False, True])
    t.rename_columns(t.colnames, [x.upper() for x in t.colnames])
    f = fit(t)
    assert f["masked_frac"] > 0.
    assert f["tractor_type"] == "DEV"
    assert np.isnan(f["tractor_shape_r"]) and np.isnan(f["tractor_sersic"])
    assert np.isnan(f["tractor_e1"]) and np.isnan(f["tractor_e2"])
    assert f["size_arcsec"] == 30.


def test_no_verified_position_inside_matching_radius(fit):
    t = rows().head(1)
    assert "tractor_type" not in fit(t)


@pytest.mark.parametrize("distance", [-1., np.nan, np.inf])
def test_invalid_match_distance(fit, distance):
    with pytest.raises(ValueError, match="max_sep"):
        fit(rows(), max_sep=distance)


def test_gaia_selection_without_magnitude():
    cat = rows().drop(columns="gaia_phot_g_mean_mag")
    cat["type"] = [b"PSF ", b"PSF "]
    cat["ref_cat"] = [b"G3 ", b"G3 "]
    x, y, r = imphot.stars_to_mask(cat, 0., 0.)
    np.testing.assert_allclose([x, y, r], [[359.999], [0.], [2.]])


def test_ignore_invalid_gaia_positions():
    t = rows()
    t["type"] = "PSF"
    t["ref_cat"] = "G3"
    t["dec"] = [np.nan, 93.]
    assert not len(imphot.stars_to_mask(t, 0., 0.)[0])

def test_secondary_detections_do_not_define_or_hide_calibration_stars():
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [0., 0.], [51, 51]
    w.wcs.cdelt = [-.262 / 3600., .262 / 3600.]
    cat = pd.DataFrame(dict(ra=[0., 1./3600, 7./3600], dec=0., type="PSF", flux_r=50.,
                           flux_ivar_r=100., brick_primary=[b"T", b"F", b"F"], ref_cat="G3"))
    np.testing.assert_allclose(morph.psf_stars(cat, w, (101, 101)), [(50., 50.)])
    assert not len(imphot.stars_to_mask(cat, 0., 0.)[0])
    assert not morph.catalogue_mask(cat, w, (101, 101), 0., 0., 1., .262).any()


def test_far_side_position_has_no_projected_mask(fit):
    cat = rows()
    cat["ra"] = [180., .0001]
    cat["type"] = ["PSF", "DEV"]
    cat["ref_cat"] = ["G3", ""]
    assert fit(cat)["masked_frac"] == 0.


def test_incomplete_gaia_mask_is_flagged(fit):
    cat = rows().drop(columns="ref_cat")
    f = fit(cat)
    assert any("ref_cat" in flag for flag in f["flags"])
    f = fit(cat, mask_neighbours=False)
    assert not any("ref_cat" in flag for flag in f["flags"])

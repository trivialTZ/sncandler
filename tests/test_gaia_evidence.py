"""SYNTHETIC astrometric evidence for the same source in separate catalogue and image paths."""
import numpy as np
import pandas as pd
import pytest

from sncandler import bigphot, hosts, imphot, query


def profile(**values):
    base = dict(type="PSF", ref_cat="GE", ra=201., dec=4., shape_r=0., shape_e1=0., shape_e2=0.,
                flux_r=5., gaia_phot_g_mean_mag=19., pmra=0., pmra_ivar=1., pmdec=0., pmdec_ivar=1.,
                parallax=0., parallax_ivar=1.)
    return pd.DataFrame([{**base, **values}])


@pytest.mark.parametrize("changes, expected", [
    ({"parallax": -12.}, False),
    ({"parallax": 5.}, True),
    ({"parallax": -12., "pmra": -5.}, True),
    ({"parallax": 100., "parallax_ivar": -1.}, False),
    ({"parallax": np.inf}, False),
    ({"pmdec": np.inf}, False),
    ({"pmra": 1., "pmra_ivar": np.inf}, False),
    ({"pmdec": -4., "pmra": 3.}, True),
    ({"gaia_phot_g_mean_mag": 17.}, True),
    ({"gaia_phot_g_mean_mag": 18.}, False),
    ({"gaia_phot_g_mean_mag": 0.}, False),
    ({"gaia_phot_g_mean_mag": -999.}, False),
    ({"gaia_phot_g_mean_mag": np.nan}, False),
    ({"ref_cat": "T2"}, True),
    ({"type": "REX", "parallax": 12.}, False),
])
def test_tractor_motion_is_two_sided_parallax_is_positive(changes, expected):
    t = profile(**changes)
    before = t.copy()
    assert hosts.candidates_from_tractor(t, star_snr=5).is_star.tolist() == [expected]
    assert hosts.candidates_from_tractor(t, star_snr=5, gaia_is_star=False).is_star.tolist() == [False]
    pd.testing.assert_frame_equal(t, before)


def test_nonzero_star_threshold_needs_positive_evidence_in_partial_table():
    t = profile(parallax=-9.).drop(columns=["pmra_ivar", "pmdec"])
    assert hosts.candidates_from_tractor(t).is_star.tolist() == [True]  # legacy opt-in to all PSF matches
    assert hosts.candidates_from_tractor(t, star_snr=5).is_star.tolist() == [False]
    assert hosts.candidates_from_tractor(t.assign(parallax=7.), star_snr=5).is_star.tolist() == [True]
    t = t.drop(columns=["parallax", "gaia_phot_g_mean_mag"])
    assert hosts.candidates_from_tractor(t, star_snr=5).is_star.tolist() == [False]


@pytest.mark.parametrize("plx, pmra, expected", [(-5., 0., 0), (5., 0., 1), (-5., -4., 1), (np.inf, 0., 0)])
def test_negative_parallax_by_itself_does_not_mask_the_nucleus(plx, pmra, expected):
    t = profile(parallax=plx, pmra=pmra)
    assert len(imphot.stars_to_mask(t, 201., 4.)[0]) == expected
    assert len(imphot.stars_to_mask(t, 201., 4.01)[0]) == 1


def test_esa_and_noirlab_agree_on_motion_sign_and_invalid_errors(monkeypatch):
    src = pd.DataFrame(dict(ra=[201.] * 5, dec=[4.] * 5, phot_g_mean_mag=17., parallax_over_error=[-8., 8., 1., 0., 0.],
                            parallax=[-8., 8., 1., 0., 0.], parallax_error=1., pmra=[0., 1., -4., 4., 9.],
                            pmra_error=[1., 1., 1., 0., 1.], pmdec=[0., 0., -3., 0., np.nan], pmdec_error=1.))
    monkeypatch.setattr(query, "tap", lambda *a, **kw: src.copy())
    with np.errstate(all="raise"):
        a = bigphot.gaia_stars(201., 4., 60.)
        b = query.gaia(201., 4.)
    for t in (a, b):
        np.testing.assert_allclose(t.plx_snr, [-8., 8., 1., 0., 0.])
        np.testing.assert_allclose(t.pm_snr, [0., 1., 5., 0., 9.])
    assert a.columns.tolist() == ["ra", "dec", "g", "plx_snr", "pm_snr"]


def test_missing_both_components_does_not_claim_zero_motion(monkeypatch):
    t = pd.DataFrame(dict(ra=[201.], dec=4., phot_g_mean_mag=17., parallax=np.inf, parallax_error=1.,
                          pmra=4., pmra_error=0., pmdec=0., pmdec_error=np.nan))
    monkeypatch.setattr(query, "tap", lambda *a, **kw: t.copy())
    row = query.gaia(201., 4.).iloc[0]
    assert np.isnan(row.pm_snr) and np.isnan(row.plx_snr)


@pytest.mark.parametrize("key", ["pm_snr", "plx_snr"])
def test_nonfinite_significance_never_triggers_a_flag_or_rejects_a_galaxy(key):
    gaia = pd.DataFrame(dict(ra=[201.], dec=[4.], pm_snr=0., plx_snr=0.)).assign(**{key: np.inf})
    gal = profile(type="EXP", shape_r=2.)
    c = hosts.candidates_from_tractor(gal)
    assert not hosts.mark_gaia_stars(c, gaia).is_star.iloc[0]
    d = query.decide_tables(201., 4., .04, dict(ls=gal, gaia=gaia))
    assert d.host is not None and "stellar_overlap" not in d.review_flags


def test_moving_foreground_star_still_triggers_review_with_partial_motion():
    gal = profile(type="EXP", shape_r=2., pmra=-26.).drop(columns=["parallax", "pmdec", "pmdec_ivar"])
    d = query.decide_tables(201., 4., .04, dict(ls=gal))
    assert d.host is not None and "stellar_overlap" in d.review_flags

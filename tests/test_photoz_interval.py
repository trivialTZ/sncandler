"""SYNTHETIC intervals. Malformed redshifts must not vote for or against a candidate."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as h, query as q

RA, DEC = 150., 2.


def row(**extra):
    return dict(ra=RA+.4/3600., dec=DEC, type="EXP", shape_r=.8, shape_e1=0., shape_e2=0., flux_g=4., flux_r=6., flux_z=9., **extra)


def table(lo, md, hi, **extra):
    return pd.DataFrame([row(z_phot_l95=lo, z_phot_median=md, z_phot_u95=hi, **extra)])


def profile(**kw):
    t = pd.DataFrame([dict(ra=RA, dec=DEC, a_arcsec=.8, q=.9, pa_deg=0., flux=6., **kw)])
    return h.candidates_from_profiles(t, 22.5, catalog="test").iloc[0]


def decide(t):
    return q.decide_tables(RA, DEC, .2, dict(ls=t))


BAD = [(.7, .72, .25), (-99., .23, .25), (.4, .1, .8), (99., 99., 99.), (.1, .15, np.inf),
       (.15, .15, .16), (.1, .12, .12), (.01, .02, 99.), (-.03, -.01, .23), (-1., .1, .3), (.2, 99., .5)]


@pytest.mark.parametrize("lo,md,hi", BAD)
def test_invalid_quantiles_are_not_support_or_exclusion(lo, md, hi):
    t = table(lo, md, hi)
    c = h.candidates_from_tractor(t).iloc[0]
    p = profile(zphot_lo=lo, zphot=md, zphot_hi=hi)
    for r in (c, p):
        assert r.zphot_invalid and pd.isna(r.zphot_lo) and pd.isna(r.zphot_hi) and pd.isna(r.zphot)
        assert h._source_z_weight(r, .2, .001, None, h.NEARBY) == h.NEARBY.zw_unknown
    o = decide(t)
    ref = decide(pd.DataFrame([row()]))
    assert not o.host.zphot_excludes and not o.host._zphot_ok
    assert (o.klass, o.p_host) == (ref.klass, ref.p_host)


@pytest.mark.parametrize("lo,md,hi", [(-.06,.01,.19), (.15,.17,.3), (.51,.56,.64)])
def test_legal_signed_lower_bound_and_disagreement_are_retained(lo, md, hi):
    t = table(lo, md, hi)
    for r in (h.candidates_from_tractor(t).iloc[0], profile(zphot_lo=lo,zphot=md,zphot_hi=hi)):
        assert not r.zphot_invalid
        assert (r.zphot_lo, r.zphot, r.zphot_hi) == (lo, md, hi)
    g = decide(t).host
    assert g.zphot_excludes == (lo > .25)
    assert g._zphot_ok == (lo < .25)


@pytest.mark.parametrize("col", ["z_phot_l95", "z_phot_median", "z_phot_u95"])
def test_incomplete_legacy_intervals_do_not_vote(col):
    t = table(.45, .49, .5)
    for x in (t.drop(columns=col), t.assign(**{col:pd.NA})):
        r = h.candidates_from_tractor(x).iloc[0]
        assert r.zphot_invalid and pd.isna(r.zphot_lo) and pd.isna(r.zphot_hi)
        assert not decide(x).host.zphot_excludes


def test_generic_interval_only_and_median_only():
    a = profile(zphot_lo=.4, zphot_hi=.7)
    assert not a.zphot_invalid and pd.isna(a.zphot)
    assert h._source_z_weight(a, .2, .001, None, h.NEARBY) == h.NEARBY.zw_phot_no
    b = profile(zphot=.4)
    assert not b.zphot_invalid and b.zphot == .4
    assert h._source_z_weight(b, .2, .001, None, h.NEARBY) == h.NEARBY.zw_unknown


def test_absent_catalogue_rows_and_none_code_are_not_corruptions():
    t = pd.concat([pd.DataFrame([row()]), table(-99., -99., -99.), table(np.nan, np.nan, np.nan)], ignore_index=True)
    c = h.candidates_from_tractor(t)
    assert not c.zphot_invalid.any() and c[["zphot_lo","zphot","zphot_hi"]].isna().all().all()


@pytest.mark.parametrize("bad", [99., np.inf, pd.NA, -99., 20.])
def test_invalid_reference_z_does_not_veto_unknown_profile(bad):
    c = h.candidates_from_tractor(pd.DataFrame([row(z_spec=bad)])).iloc[0]
    assert np.isnan(c.zspec) and c.zspec_src == ""
    assert h._source_z_weight(c, .2, .001, None, h.NEARBY) == h.NEARBY.zw_unknown
    c.zspec = 99.
    assert h._source_z_weight(c, .2, .001, None, h.NEARBY) == h.NEARBY.zw_unknown


def test_bad_photometry_does_not_erase_good_spectral_evidence():
    t = table(.4,.1,.8, z_spec=.2, survey="SDSS")
    c = h.candidates_from_tractor(t).iloc[0]
    assert c.zphot_invalid and c.zspec == .2 and c.zspec_src == "LS:SDSS"
    assert decide(t).host.zspec_state == "consistent"


def test_direct_candidate_with_reversed_bounds_also_cannot_vote():
    r = profile(zphot_lo=.1,zphot=.2,zphot_hi=.3)
    r.zphot_lo, r.zphot_hi = .7, .4
    assert h._source_z_weight(r, .2, .001, None, h.NEARBY) == h.NEARBY.zw_unknown
    engine = h._Scene(RA, DEC, .2, .001, [r.to_frame().T.infer_objects()], None, h.NEARBY, None)
    obj = engine.galaxy(RA, DEC)
    assert not obj.zphot_excludes and not obj._zphot_ok

"""Synthetic Tractor fields with known centres. No data services."""
from dataclasses import asdict
import numpy as np
import pandas as pd
import pytest
from sncandler import hosts as H, hostrank as K, hostreview, hostscene

RA, DEC = 11., 0.
A, B = RA + 1. / 3600, RA + 4. / 3600


def field():
    return pd.DataFrame(dict(ra=[A, B], dec=DEC, type=["REX", "EXP"], shape_r=[.5, 1.4],
                             shape_e1=0., shape_e2=0., flux_r=[.4, 150.], flux_z=[.4, 150.],
                             flux_g=[.4, 150.], fracflux_r=[2., .15],
                             ls_id=[2**55 + 3, 2**55 + 7]))


def original():
    return H.HostDecision("ok", "doubtful", 3., H.Galaxy(A, DEC, catalog="LS", type="REX",
                                                       families={"DLR"}), p_host=.53, p_none=.04)


def rank(t=None, d=None):
    return K.rank(RA, DEC, H.candidates_from_tractor(field() if t is None else t),
                  original() if d is None else d)


def test_distinct_lead_keeps_original_and_raw_ids():
    t, d = field(), original()
    untouched = asdict(d)
    r = rank(t, d)
    assert r.changed and r.choice == (B, DEC)
    assert r.positions == ((B, DEC), (A, DEC))
    assert r.ranked[0].source_id == 2**55 + 7
    assert r.reason == "stronger_profile" and not r.provisional
    assert r.gap > np.log(4.)
    assert asdict(d) == untouched
    pd.testing.assert_frame_equal(t, field())
    assert rank(t.iloc[::-1], d) == r
    assert rank(pd.concat([t, t]), d) == r


def test_recover_beyond_light_radius_and_keep_only_as_provisional():
    t = field().iloc[[0]].copy()
    t["ra"] = RA + 3.1/3600
    t["fracflux_r"] = 0.
    r = rank(t, H.HostDecision("incomplete", "incomplete", 0.))
    assert r.ranked[0].dlr > 5 and r.provisional and r.choice == (t.ra.iloc[0], DEC)
    assert not r.changed
    assert K.from_tractor(RA, DEC, t).provisional
    t["ra"] += 6./3600
    r = rank(t, H.HostDecision("no_host", "no_host", 0.))
    assert r.choice is None and not r.positions and not r.provisional


@pytest.mark.parametrize("mod", ["firm", "spectrum", "other_family", "review", "z", "other_catalogue"])
def test_no_geometry_override_for_protected_evidence(mod):
    d = original()
    if mod == "firm":
        d.klass = "firm"
    elif mod == "spectrum":
        d.host.zspec_state = "consistent"
        d.host.zspec = .05
    elif mod == "other_family":
        d.host.families.add("CAT")
    elif mod == "review":
        d.require_review("discordant_spectra", "check individual fibres")
    elif mod == "z":
        d.evidence["z"] = .06
    else:
        d.host.catalog = "PS1"
    r = rank(d=d)
    assert not r.changed and r.positions == ((A, DEC), (B, DEC))


@pytest.mark.parametrize("blend", [np.nan, np.inf, 1.1, -1])
def test_unreliable_blend_is_never_a_new_leader(blend):
    t = field()
    t.loc[1, "fracflux_r"] = blend
    assert not rank(t).changed


def test_compact_source_can_be_reviewed_but_not_override():
    t = field()
    t.loc[1, ["type", "shape_r", "ra"]] = ["PSF", 0., RA + .35/3600]
    r = rank(t)
    assert not r.changed and r.ranked[0].kind == "PSF" and len(r.positions) == 2
    t["ref_cat"] = ["", "G2"]
    assert len(rank(t).ranked) == 1


def test_unusable_data_abstain_and_empty_fields_stay_empty():
    d = original()
    c = H.candidates_from_tractor(field())
    c.loc[1, "unfitted_gaia"] = True
    assert len(K.rank(RA, DEC, c, d).ranked) == 1
    for k, val in (("flux_r", 0.), ("flux_r", np.nan), ("a", 0.), ("dec", 95.), ("q", -1.)):
        bad = H.candidates_from_tractor(field())
        bad.loc[1, k] = val
        assert K.rank(RA, DEC, bad, d).positions == ((A, DEC),)
    assert K.rank(RA, DEC, None, d).choice == (A, DEC)
    assert not rank(field().iloc[[1]]).changed
    assert K.rank(RA, DEC, pd.DataFrame(), H.HostDecision("no_host", "no_host", 0.)).choice is None
    with pytest.raises(ValueError):
        K.rank(np.nan, DEC, c, d)
    with pytest.raises(ValueError):
        K.rank(RA, DEC, c.assign(catalog="PS1"), d)


def test_ra_seam_rotation_and_radius_limit():
    t = field()
    c = H.candidates_from_tractor(t)
    c.ra = (c.ra - RA - .0005) % 360
    d = original()
    d.host.ra = c.ra.iat[0]
    u = K.rank(359.9995, DEC, c, d)
    assert u.changed and u.ranked[0].sep_arcsec == pytest.approx(4.)
    t.loc[1, "ra"] = RA + .04
    t.loc[1, "shape_r"] = 80.
    assert rank(t).positions == ((A, DEC),)


def test_four_centre_limit_and_consistent_image_adapter():
    t = field()
    more = pd.concat([t.iloc[[0]].assign(ra=RA-s/3600, ls_id=s) for s in [2, 3, 4, 5]])
    r = rank(pd.concat([t, more]))
    assert len(r.positions) == 4 and (A, DEC) in r.positions
    assert hostreview._positions(r, 1) == list(r.positions[:2])
    with pytest.raises(ValueError):
        hostreview._positions(r, -1)
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [41., 41.]
    w.wcs.crval = [RA, DEC]
    w.wcs.cdelt = [-.0001, .0001]
    frame = dict(image=np.zeros((81, 81)), ivar=np.ones((81, 81)), bands="r", fwhm=3.,
                 wcs=w, xy=(40., 40.), mjd_start=56000., mjd_end=58000.)
    scene = hostscene.fit_cutouts([frame], r, before_mjd=59000.)
    assert scene.candidate_radec == r.positions
    assert scene.proposed_index is None

def test_consider_evidence_on_the_other_galaxy_and_do_not_move_it():
    d = original()
    d.runner_up = H.Galaxy(B, DEC, catalog="LS", zspec=.03, zspec_state="no_transient_z")
    assert rank(d=d).reason == "protected"
    assert d.runner_up.zspec == .03 and np.isnan(d.host.zspec)
    d.host.dec = np.nan
    with pytest.raises(ValueError):
        rank(d=d)


def test_score_tie_does_not_break_an_abstention():
    t = field().iloc[[1]]
    pair = pd.concat([t.assign(ra=RA, dec=x/3600, ls_id=k) for k, x in enumerate([-1., 1.])])
    d = H.HostDecision("no_host", "no_host", 0.)
    r = rank(pair, d)
    assert r.choice is None and r.reason == "tied"
    assert rank(pair.iloc[::-1], d).ranked == r.ranked
    with pytest.raises(ValueError):
        hostreview._positions(r, 1)


def test_full_cone_adapter_agrees_with_separate_steps():
    from sncandler import query
    t = field()
    d = query.decide_tables(RA, DEC, np.nan, query.local_tables(RA, DEC, np.nan, t, ls_radius=60.))
    assert K.from_tractor(RA, DEC, t).positions == rank(t, d).positions
    assert K.from_tractor(RA, DEC, t.iloc[:0]).choice is None


def test_weak_preference_keeps_prior_and_reports_score_gap():
    t = field()
    t.loc[1, "flux_r"] = 4.
    r = rank(t)
    assert not r.changed and r.choice == (A, DEC)
    assert 0 < r.gap <= np.log(4.) and r.reason == "small_gap"

"""A vote group need not correspond to a single identified image centre."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H, query as Q, sky


def scene(offset=2., origin=71., z=.08):
    a = origin % 360.
    b = (a + offset/3600.) % 360.
    t = pd.DataFrame([dict(ra=a, dec=0., type="EXP", shape_r=2., shape_e1=0., shape_e2=0., flux_r=70.)])
    return a, b, dict(ls=t, sdss=pd.DataFrame([dict(ra=a, dec=0., z=z, z_err=.00012, **{"class": "GALAXY"})]))


@pytest.mark.parametrize("offset", [1.501, 2., 4.99])
@pytest.mark.parametrize("origin", [71., 359.9998])
def test_trusted_unresolved_vote_cannot_claim_a_different_profile(offset, origin):
    a,b,t = scene(offset, origin)
    lead = H.Vote("NEDLVS", b, 0., zspec=.0804)
    d = Q.decide_tables(a, 0., .08, t, z_err=.001, extra_votes=[lead])
    assert d.host.ra == b and d.host.catalog == "position_only"
    assert d.host.families == {"CAT"} and d.host.voters == ["NEDLVS"] and d.host.n_votes == 1
    assert d.host.zspec == .0804 and d.host.zspec_src == "voter_catalogue"
    assert "unresolved_vote" in d.review_flags and d.klass == "doubtful"
    assert np.isnan([d.p_host, d.p_none, d.p_other]).all()
    alt = d.runner_up
    assert alt.ra == a and alt.catalog == "LS"
    assert alt.zspec == .08 and alt.zspec_src == "SDSS" and alt.zspec_err == .00012
    assert alt.families == {"DLR"} and alt.voters == ["DLR"]
    row = d.row()
    assert row["host_voters"] == "NEDLVS" and row["alt_voters"] == "DLR"
    assert row["alt_ra"] == a and row["alt_catalog"] == "LS"
    assert d.host.isophote is None


def test_only_local_votes_and_local_ellipses_follow_each_centre():
    a,b,t = scene()
    ell = (8., .7, 90.)
    v = [H.Vote("GLADE", b, 0.), H.Vote("manual", b, 0.), H.Vote("SGA", a, 0., ellipse=ell)]
    d = Q.decide_tables(a, 0., .08, t, extra_votes=v)
    assert d.host.families == {"manual", "CAT"} and d.host.n_votes == 2
    assert d.host.isophote is None and np.isnan(d.host.zspec)
    assert d.runner_up.isophote == ell and set(d.runner_up.voters) == {"SGA", "DLR"}
    assert d.runner_up.zspec_src == "SDSS"


def test_local_sga_and_priority_only_position_do_not_lose_local_evidence():
    a,b,t = scene()
    lead = H.Vote("SGA", b, 0., ellipse=(10., .7, 1.), zspec=.08)
    d = Q.decide_tables(a, 0., .08, t, extra_votes=[lead])
    assert d.host.isophote == lead.ellipse
    assert d.runner_up is not None and d.runner_up.isophote is None
    assert d.host.n_votes == d.runner_up.n_votes == 1


def test_no_profile_vote_does_not_turn_a_nearby_source_into_an_alternative():
    a,b,t = scene()
    d = H.decide(a, 0., .08, [H.Vote("NEDLVS", b, 0.), H.Vote("PROST", b+.2/3600., 0.)],
                 [H.candidates_from_tractor(t["ls"])], rules=H.NEARBY)
    assert d.host.ra == b and d.host.n_votes == 2 and d.runner_up is None
    assert "unresolved_vote" not in d.review_flags


def test_near_and_separate_centres_keep_the_existing_treatment():
    for off in (.8, 1.49, 5.2):
        a,b,t = scene(off)
        d = Q.decide_tables(a, 0., .08, t, extra_votes=[H.Vote("NEDLVS", b, 0., zspec=.08)])
        assert "unresolved_vote" not in d.review_flags
        if off < 1.5:
            assert d.host.ra == a and d.host.families == {"CAT", "DLR"}


def test_legacy_rule_retains_first_vote_and_cluster_membership():
    a,b,t = scene()
    d = Q.decide_tables(a, 0., .08, t, extra_votes=[H.Vote("GLADE", b, 0.)], nearby=False)
    assert d.host.ra == b and d.host.families == {"CAT", "DLR"}
    assert "unresolved_vote" not in d.review_flags


def test_supplementary_catalogue_vote_matches_builtin_order_and_keeps_fibre_gate():
    a,b,t = scene()
    v = H.Vote("NEDLVS", b, 0., zspec=.0804)
    native = pd.DataFrame([dict(ra=b, dec=0., z=.0804, is_spec=True)])
    old = Q.decide_tables(a, 0., .08, dict(t, ned=native))
    d = Q.decide_tables(a, 0., .08, t, supplementary_votes=(x for x in [v]))
    assert d.host.ra == old.host.ra == a
    assert d.host.zspec == old.host.zspec == .08
    assert d.host.families == old.host.families == {"DLR"}
    assert d.klass == old.klass and d.p_host == old.p_host
    assert "unresolved_vote" not in d.review_flags


def test_cached_options_and_supplementary_order(monkeypatch):
    a,b,t = scene()
    monkeypatch.setattr(Q, "gather", lambda *args, **kw: (t, {}))
    v = H.Vote("NEDLVS", b, 0., zspec=.0804)
    d,err,_ = Q.find_host(a, 0., .08, supplementary_votes=[v])
    assert not err and d.host.ra == a
    assert Q._batch_signature(dict(supplementary_votes=[v])) != Q._batch_signature(dict(extra_votes=[v]))
    d = Q.decide_tables(a, 0., .08, t, supplementary_votes=[v], exclude={"NEDLVS"})
    assert d.host.ra == a and d.host.voters == ["DLR"]


def test_custom_counterpart_radius_not_default_or_fibre_radius():
    a,b,t = scene(2.)
    v = H.Vote("NEDLVS", b, 0., zspec=.079)
    d = Q.decide_tables(a, 0., .08, t, extra_votes=[v], rules=replace(H.NEARBY, counterpart_arcsec=2.5))
    assert d.host.ra == a and "unresolved_vote" not in d.review_flags
    assert d.host.zspec == .08 and np.isnan(d.host.voter_zspec)
    assert sky.separation(a,0,b,0) > H.NEARBY.spec_arcsec

def test_generator_and_sequence_use_the_same_tried_families():
    a,_,t = scene()
    # A discarded vote should still record that a family was consulted.
    v = H.Vote("GLADE", a + 1., 0.)
    one = Q.decide_tables(a, 0., .08, t, extra_votes=[v])
    two = Q.decide_tables(a, 0., .08, t, extra_votes=iter([v]))
    assert one.score == two.score and one.reasons == two.reasons


def test_repeated_catalogue_is_still_one_family():
    a,_,t = scene()
    one = Q.decide_tables(a, 0., .08, t, supplementary_votes=[H.Vote("GLADE", a, 0.)])
    two = Q.decide_tables(a, 0., .08, t, supplementary_votes=[H.Vote("GLADE", a, 0.), H.Vote("NEDLVS", a, 0.)])
    assert one.host.families == two.host.families == {"CAT", "DLR"}
    assert one.p_host == two.p_host and one.klass == two.klass


def test_a_lead_resolved_in_secondary_images_is_no_unmatched_position():
    a,b,t = scene()
    t["ps1"] = pd.DataFrame([dict(ra=b, dec=0., KronMag=18., KronRad=4.)])
    d = Q.decide_tables(a, 0., .08, t, extra_votes=[H.Vote("manual", b, 0.)])
    assert d.host.catalog == "PS1" and d.host.ra == b
    assert "unresolved_vote" not in d.review_flags


def test_a_distant_vote_with_its_own_spectrum_cannot_borrow_the_image_spectrum():
    a,b,t = scene()
    t["desi"] = pd.DataFrame([dict(ra=b, dec=0., z=.0806, z_err=.00006, spectype="GALAXY")])
    d = Q.decide_tables(a, 0., .08, t, extra_votes=[H.Vote("manual", b, 0.)])
    assert d.host.zspec == .0806 and d.host.zspec_src == "DESI" and d.host.zspec_err == .00006
    assert d.runner_up.zspec == .08 and d.runner_up.zspec_src == "SDSS"
    assert "unresolved_vote" in d.review_flags

"""SYNTHETIC scenes. Catalogue agreement belongs to a centre, not its neighbours."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from sncandler import hosts as H, query as Q, sky

A = 1 / 3600.
X = 183.


def ls(offset, size, flux, blend=0., kind="EXP"):
    return dict(ra=X + offset*A, dec=0., type=kind, shape_r=size, shape_e1=0., shape_e2=0.,
                flux_r=flux, fracflux_r=blend, fracflux_z=blend)


def spectrum(offset, z=.08):
    return dict(ra=X + offset*A, dec=0., z=z)


def image(offset, star=False):
    return dict(ra=X + offset*A, dec=0., KronMag=19., KronRad=4., is_star=star)


def match(rows, spectra=(), other=(), **kw):
    tables = dict(ls=pd.DataFrame(rows), desi=pd.DataFrame(spectra), ps1=pd.DataFrame(other))
    return Q.decide_tables(X + .15*A, 0., .08, tables, z_err=.001, **kw)


def check_review(d, flag):
    assert flag in d.review_flags and d.klass == "doubtful"
    assert np.isnan([d.p_host, d.p_none, d.p_other]).all()
    assert d.runner_up is not None
    assert d.row()["alt_ra"] == d.runner_up.ra


def test_fibre_gate_is_at_final_centre_not_at_vote_or_cluster():
    rows = [ls(0, 2., 100.)]
    for offset in (1.2, 2.):
        vote = H.Vote("CAT", X + offset*A, 0., zspec=.08)
        d = match(rows, extra_votes=[H.Vote("PROST", X, 0.), vote])
        assert d.host.ra == X
        assert np.isfinite(d.host.zspec) == (offset < 1.5)
        assert ("CAT" in d.host.families) == (offset < 1.5)
    d = match(rows, extra_votes=[H.Vote("CAT", X + 1.2*A, 0., zspec=.08)], rules=replace(H.NEARBY, spec_arcsec=1.))
    assert np.isnan(d.host.zspec)


def test_discordant_voters_are_order_independent():
    vs = [H.Vote("A", X, 0., zspec=.08), H.Vote("B", X + .2*A, 0., zspec=.09)]
    for order in [vs, vs[::-1]]:
        d = match([ls(0, 2., 100.)], extra_votes=order)
        assert d.host.zspec_state == "ambiguous" and np.isnan(d.host.zspec)
        assert "z_ambiguous" in d.review_flags


def test_a_direct_spectrum_does_not_hide_discordant_voters():
    vs = [H.Vote("A", X, 0., zspec=.08), H.Vote("B", X, 0., zspec=.26)]
    d = match([ls(0, 2., 100.)], [spectrum(0)], extra_votes=vs)
    assert d.host.zspec == .08 and "discordant_spectra" in d.review_flags
    assert d.klass == "doubtful" and np.isnan(d.p_host)


def test_knot_does_not_give_its_redshift_to_parent():
    rows = H.candidates_from_tractor(pd.DataFrame([ls(0, .4, 1.), ls(-3, 4., 30.)]))
    v = [H.Vote("DLR", X, 0.), H.Vote("CAT", X, 0., zspec=.08)]
    d = H.decide(X, 0., .08, v, [rows], rules=H.NEARBY)
    assert d.host.promoted and np.isnan(d.host.zspec)
    assert d.runner_up.ra == X and d.runner_up.zspec == .08


def test_blend_beyond_dlr_limit_includes_the_competing_light_without_stealing_a_redshift():
    # A very bright but distant-in-DLR object has little light at the SN.
    rows = [ls(0, .6, 1., 4.), ls(3.2, .55, 40.), ls(-4, .17, 60.)]
    for order in (rows, rows[::-1]):
        d = match(order)
        check_review(d, "blend_dominated")
        assert d.host.ra == X and d.runner_up.ra == X + 3.2*A
        assert d.runner_up.d_dlr(X + .15*A, 0.) > H.NEARBY.dlr_max
        assert np.isnan(d.host.zspec) and d.row()["host_blend"] == 4.
    assert "blend_dominated" not in match([ls(0, .6, 1.), *rows[1:]]).review_flags


@pytest.mark.parametrize("kind,size", [("PSF", .8), ("UNK", .6), ("EXP", 0.)])
def test_neighbour_must_be_a_resolved_galaxy(kind, size):
    d = match([ls(0, 4., 50., 8.), ls(3, size, 100., kind=kind)], [spectrum(3)], [image(3)])
    assert d.host.ra == X and not d.review_flags


@pytest.mark.parametrize("direction", [-1, 1])
def test_provisional_centre_requires_independent_image_and_spectrum(direction):
    other = direction * 3
    rows = [ls(0, 4., 100.), ls(other, 1., 70.)]
    vs = [H.Vote("SURVEY", X + other*A, 0.)]
    d = match(rows, [spectrum(other)], [image(other)], extra_votes=vs)
    check_review(d, "competing_centre")
    assert d.host.ra == X + other*A and d.host.zspec_src == "DESI"
    assert d.host.voters == ["SURVEY"] and d.runner_up.voters == ["DLR"]
    assert d.runner_up.ra == X and np.isnan(d.runner_up.zspec)
    assert d.sep_arcsec == pytest.approx(abs(other-.15))
    assert d.d_dlr == pytest.approx(d.host.d_dlr(X + .15*A, 0.))
    assert d.runner_up_light_share > .5
    for ps in [[], [image(other, True)], [image(0), image(other)]]:
        d = match(rows, [spectrum(other)], ps)
        check_review(d, "competing_centre")
        assert d.host.ra == X and d.runner_up.zspec_src == "DESI"
        assert np.isnan(d.host.zspec)
    for spec in [[], [spectrum(other, .22)], [spectrum(0), spectrum(other)]]:
        d = match(rows, spec, [image(other)])
        assert d.host.ra == X and "competing_centre" not in d.review_flags


def test_two_spectral_centres_or_a_shared_fibre_cannot_pick_a_unique_nucleus():
    rows = [ls(0, 5., 100.), ls(3, 1., 70.), ls(-3, 1., 60.)]
    d = match(rows, [spectrum(3), spectrum(-3)], [image(-3)])
    check_review(d, "competing_centre")
    assert d.host.ra == X
    d = match([rows[0], ls(2, 1., 80.)], [spectrum(1)], [image(2)])
    assert d.host.ra == X and "competing_centre" not in d.review_flags


def test_far_offset_nucleus_is_not_promoted_without_a_blend():
    rows = [ls(0, 5., 70.), ls(4, .4, 100.)]
    d = match(rows, [spectrum(4)], [image(4)])
    check_review(d, "competing_centre")
    assert d.host.ra == X
    d = match([ls(0, 5., 70., 4.), rows[1]], [spectrum(4)], [image(4)])
    check_review(d, "competing_centre")
    assert d.d_dlr > H.NEARBY.dlr_max and sky.separation(d.host.ra, 0., X, 0.) == pytest.approx(4.)
    assert d.runner_up.ra == X


def test_catalogue_cap_survives_a_low_raw_score():
    c = H.candidates_from_tractor(pd.DataFrame([ls(0., 3., 100.)]))
    vs = [H.Vote("NEDLVS", X, 0., zspec=.08)]
    d = H.decide(X + .1*A, 0., .08, vs, [c], rules=H.NEARBY)
    assert d.score <= H.NEARBY.cap and d.klass != "firm"
    assert d.p_host < H.NEARBY.p_firm


def test_discordance_or_second_fibre_position_vetoes_switch_even_with_one_resolved_neighbour():
    rows = [ls(0, 4., 100.), ls(3, 1., 70.)]
    tables = dict(ls=pd.DataFrame(rows), ps1=pd.DataFrame([image(3)]), desi=pd.DataFrame([spectrum(3)]))
    for spec in [spectrum(3, .12), spectrum(-4., .08)]:
        d = Q.decide_tables(X, 0., .08, dict(**tables, sdss=pd.DataFrame([spec])))
        check_review(d, "competing_centre")
        assert d.host.ra == X and np.isnan(d.host.zspec)
    d = match(rows, [dict(spectrum(3), spectype="QSO")], [image(3)])
    assert d.host.ra == X and d.klass == "doubtful"
    d = match(rows, [dict(spectrum(3), pedigree="sn_targeted_site_fibre")], [image(3)])
    assert d.host.ra == X and "competing_centre" not in d.review_flags


def test_other_centre_is_preserved_when_its_support_is_only_a_vote():
    rows = [ls(0, 4., 100.), ls(3, 1., 70.)]
    d = match(rows, extra_votes=[H.Vote("NEDLVS", X + 3*A, 0., zspec=.08)])
    assert np.isnan(d.host.zspec) and d.host.families == {"DLR"}
    assert d.runner_up.zspec == .08
    assert d.runner_up.families == {"CAT"}


def test_ps1_only_displaced_vote_names_a_brighter_peak_but_does_not_force_a_switch():
    ps = pd.DataFrame([image(0.), dict(image(3.), KronMag=17.)])
    cat = pd.DataFrame([dict(spectrum(3.), is_spec=True)])
    d = Q.decide_tables(X + .1*A, 0., .08, dict(ps1=ps, ned=cat))
    check_review(d, "offset_vote")
    assert d.host.ra == X and np.isnan(d.host.zspec)
    assert d.runner_up.zspec_src == "NED"
    assert d.runner_up.ra == X + 3*A


def test_a_blank_redshift_is_no_evidence():
    c = [H.candidates_from_tractor(pd.DataFrame([ls(3, 4., 1000.)]))]

    def decide(z, src, rank):
        spec = None if z is None else H.SpecZ(pd.DataFrame(dict(ra=X + 3*A, dec=0., z=z, src=src, rank=rank)))
        return H.decide(X, 0., .05, [H.Vote("DLR", X + 3*A, 0.)], c, spec, rules=H.NEARBY)
    none = decide(None, None, None)
    for blank in (np.nan, None, -99., np.inf):
        d = decide([blank], "mine", 0)
        assert (d.host.zspec_state, d.klass, d.p_host) == ("none", none.klass, none.p_host)
        for rank in ([0, 1], [0, 0]):                           # nor may it hide a good spectrum of the same galaxy
            d = decide([blank, .05], ["mine", "SDSS"], rank)
            assert d.host.zspec_state == "consistent" and d.host.zspec == .05 and not d.review_flags


def test_without_a_transient_redshift_a_spectrum_does_not_break_a_tie():
    c = [H.candidates_from_tractor(pd.DataFrame([ls(8, 4., 1000.), ls(-8, 4., 400.)]))]
    votes = [H.Vote("DLR", X + 8*A, 0.), H.Vote("MOST", X - 8*A, 0.)]
    faint = H.SpecZ(pd.DataFrame(dict(ra=[X - 8*A], dec=[0.], z=[.11], src="SDSS", rank=1)))
    for spec in (None, faint):
        assert H.decide(X, 0., np.nan, votes, c, spec, rules=H.NEARBY).host.flux_r == 1000.       # nothing to compare it with
    assert H.decide(X, 0., .11, votes, c, faint, rules=H.NEARBY).host.flux_r == 400.              # with a redshift it counts


def test_a_bright_background_galaxy_cannot_claim_a_foreground_galaxy_as_a_knot():
    for distance in (3., 7.):    # within one cluster of votes, then in two clusters
        rows = [dict(ls(0, .6, 1.), z_spec=.08), dict(ls(distance, 5., 30.), z_spec=.26)]
        for extra in ([], [H.Vote("SURVEY", X + distance*A, 0.)]):
            d = match(rows, extra_votes=extra)
            assert d.host.ra == X and d.host.zspec == .08 and not d.host.promoted
            if extra:
                assert d.runner_up.zspec == .26 and d.runner_up.zspec_state == "inconsistent"
        # The same evidence in a separate spectrum table must give the same answer.
        d = match([ls(0, .6, 1.), ls(distance, 5., 30.)], [spectrum(0), spectrum(distance, .26)],
                  extra_votes=[H.Vote("SURVEY", X + distance*A, 0.)])
        assert d.host.ra == X and d.host.zspec == .08


def test_a_rejected_background_galaxy_cannot_replace_an_unknown_redshift_candidate():
    for distance in (3., 7.):
        rows = [ls(0, .6, 1.), dict(ls(distance, 5., 30.), z_spec=.26)]
        for extra in ([], [H.Vote("SURVEY", X + distance*A, 0.)]):
            d = match(rows, extra_votes=extra)
            assert d.host.ra == X and d.host.zspec_state == "none"


def test_adjudicate_is_symmetric_and_can_reject_both():
    a, b = (X, 0.), (X + 8*A, 0.)
    c = [H.candidates_from_tractor(pd.DataFrame([ls(0, 10., 100.), ls(8, .5, 2.)]))]
    for first, second, winner in ((a, b, "a"), (b, a, "b")):
        assert H.adjudicate(X, 0., .08, first, second, candidates=c)["verdict"] == winner + "_firm"
        both_behind = H.SpecZ(pd.DataFrame([dict(spectrum(x, .26), src="SDSS") for x in (0, 8)]))
        votes = [H.Vote("SURVEY", X, 0.)]
        assert H.adjudicate(X, 0., .08, first, second, votes, c, both_behind)["verdict"] == "undecided"
        midpoint = [H.Vote("SURVEY", X + 4*A, 0.)]
        assert H.adjudicate(X, 0., .08, first, second, midpoint)["verdict"] == "undecided"


def test_offline_missing_redshifts_are_not_contradictions():
    rows = [H.candidates_from_tractor(pd.DataFrame([dict(ls(0, 2., 100.), z_spec=.08)]))]
    for sentinel in (-99., np.inf, pd.NA):
        d = H.decide(X, 0., sentinel, [H.Vote("DLR", X, 0.)], rows, rules=H.NEARBY)
        assert d.host.zspec_state == "no_transient_z" and not d.review_flags
        d = H.decide(X, 0., .08, [H.Vote("SURVEY", X, 0., zspec=sentinel)], rules=H.NEARBY)
        assert d.host.zspec_state == "none" and np.isnan(d.host.zspec)


def test_a_missing_position_cannot_hide_a_valid_match():
    d = match([ls(0, 2., 100.), ls(np.nan, 2., 100.)])
    assert d.host.ra == X and d.host.catalog == "LS" and np.isfinite(d.d_dlr)


def test_supernova_targeting_does_not_weight_the_light_of_a_neighbour():
    # Without an independent redshift, the brighter galaxy at equal d_DLR wins.
    rows = [ls(-4, 3., 100.), ls(4, 3., 120.)]
    no_z = match(rows)
    tagged = match(rows, [dict(spectrum(-4), pedigree="sn_targeted_site_fibre")])
    measured = match(rows, [spectrum(-4)])
    assert no_z.host.ra == X + 4*A and measured.host.ra == X - 4*A
    assert tagged.host.ra == no_z.host.ra and tagged.p_host == pytest.approx(no_z.p_host)


def test_conflicting_image_catalogue_spectrum_prevents_firm_identification():
    d = match([dict(ls(0, 2., 100.), z_spec=.3)], [spectrum(0)])
    assert d.klass == "doubtful" and "discordant_spectra" in d.review_flags
    assert np.isnan(d.p_host)


def test_offline_spectra_from_two_surveys_get_the_same_conflict_check():
    c = [H.candidates_from_tractor(pd.DataFrame([ls(0, 2., 100.)]))]
    votes = [H.Vote("DLR", X, 0.), H.Vote("SURVEY", X, 0.)]
    spec = H.SpecZ(pd.DataFrame([dict(spectrum(0), src="DESI", rank=0),
                                 dict(spectrum(0, .26), src="SDSS", rank=1)]))
    d = H.decide(X, 0., .08, votes, c, spec, rules=H.NEARBY)
    assert d.klass == "doubtful" and "discordant_spectra" in d.review_flags
    assert np.isnan(d.p_host)
    r = H.adjudicate(X, 0., .08, (X, 0.), (X+10*A, 0.), votes, c, spec)
    assert r["verdict"] == "undecided"


def test_a_transient_redshift_cannot_reject_a_galaxy_in_adjudication():
    c = [H.candidates_from_tractor(pd.DataFrame([ls(0, 2., 100.), ls(8, 2., 80.)]))]
    t = pd.DataFrame([dict(spectrum(8, .26), src="DESI")])
    for table, expected in ((t, "a_firm"), (t.assign(pedigree="sn_targeted_site_fibre"), "undecided")):
        r = H.adjudicate(X, 0., .08, (X, 0.), (X+8*A, 0.), [], c, H.SpecZ(table))
        assert r["verdict"] == expected

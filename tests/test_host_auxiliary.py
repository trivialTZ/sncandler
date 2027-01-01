"""Synthetic secondary photometry. Never mix unrelated galaxies into a host fit."""
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import bigphot, hostsed as h, query

RA, DEC, ARC = 0., 0., 1. / 3600.
OID = 1237654948916699211
LID = (11010 << 42) | (636 << 22) | 3


def sd(at=.2, **kwargs):
    r = dict(ra=(at * ARC) % 360, dec=0., sep=.2, objID=OID, type=3, clean=1,
             calibStatus_u=1, calibStatus_r=1, cModelFlux_u=2., cModelFluxIvar_u=10.,
             cModelFlux_r=20., cModelFluxIvar_r=12., modelFlux_u=1.5, modelFluxIvar_u=10.,
             modelFlux_r=18., modelFluxIvar_r=8.)
    return {**r, **kwargs}


def tractor(**kwargs):
    row = dict(ra=0., dec=0., shape_r=1., type="EXP", brick_primary=True, release=11010, brickid=636, objid=3,
               flux_g=10., flux_r=20., flux_z=30., flux_ivar_g=4., flux_ivar_r=4., flux_ivar_z=4.,
               mw_transmission_g=.8, mw_transmission_r=.9, mw_transmission_z=.96, ebv=.02)
    return pd.DataFrame([{**row, **kwargs}])


@pytest.fixture(autouse=True)
def block(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("unexpected archive call")
    for f in ("fetch", "legacy_surveys", "irsa_ebv", "patient", "tap", "nearby_galaxies"):
        monkeypatch.setattr(query, f, fail)
    monkeypatch.setattr(bigphot, "galaxy", fail)


def mock_live(monkeypatch, s, t=None, **options):
    src = ["sdss"]
    if t is not None:
        src.append("ls")
        monkeypatch.setattr(h, "_ls_rows", lambda *a: query.tractor_rows(RA, DEC, t))
    monkeypatch.setattr(h, "sdss_photometry", lambda *a: s)
    return h.assemble(RA, DEC, .05, sources=src, large="never", ebv_sfd=.02, **options)


@pytest.mark.parametrize("src,reason", [
    ([sd(2.6, sep=2.6)], "sdss_sep"),
    ([sd(-2.6, sep=.04)], "sdss_sep"),
    ([sd(clean=0)], "sdss_clean"),
    ([sd(clean="0")], "sdss_clean"),
    ([sd(clean=pd.NA)], "sdss_clean"),
    ([sd(type=6)], "sdss_type"),
    ([sd(calibStatus_u=0)], "sdss_calib"),
    ([sd(.4), sd(-.3, objID=OID+1)], "sdss_ambiguous"),
    ([sd(objID=float(OID))], "sdss_id")
])
def test_unusable_sdss_without_tractor_r_never_supplies_a_total(monkeypatch, src, reason):
    p = mock_live(monkeypatch, pd.DataFrame(src))
    u = p.table.set_index("band").loc["sdss_u"]
    assert u.status == "rejected" and not u.fit
    assert reason in json.loads(u["flags"])["why"]
    assert "sdss_objid" not in p.host


def test_rejected_sdss_cannot_reject_a_good_tractor_fit(monkeypatch):
    for row in (sd(2.4, sep=2.4, cModelFlux_r=800.), sd(clean=0, cModelFlux_r=800.),
                sd(calibStatus_r=0, cModelFlux_r=800.)):
        p = mock_live(monkeypatch, pd.DataFrame([row]), tractor())
        assert not p.table.set_index("band").loc["sdss_u","fit"]
        assert "r_tractor_minus_sdss_cmodel_mag" not in p.checks
        assert not any("catalogues do not see" in w for w in p.checks["warnings"])
    p = mock_live(monkeypatch, pd.DataFrame([sd(cModelFlux_r=800.)]), tractor())
    assert p.checks["r_tractor_minus_sdss_cmodel_mag"] > 3.
    assert p.host["sdss_objid"] == OID


def test_good_sdss_alone_and_custom_separation(monkeypatch):
    t = pd.DataFrame([sd(-.35, sep=0.)])
    p = mock_live(monkeypatch, t)
    assert p.table.fit.all()
    assert p.host["sdss_objid"] == OID
    assert p.checks["sdss_sep_arcsec"] == pytest.approx(.35)
    assert p.table.iloc[0].aperture == "cmodel_total"
    p = mock_live(monkeypatch, t, match_arcsec=.1)
    assert not p.table.fit.any()
    assert h.sdss_u_rule("LS", 4., -1.)[0] is False


def test_offline_sdss_matches_live_and_recomputes_position(monkeypatch):
    t = tractor(ra=359.9996)
    s = pd.DataFrame([sd(1., objID=OID+1), sd(-1.6, sep=100.)])
    orig = s.copy()
    p = h.assemble(RA, DEC, .05, tractor=t, sdss=s, ls_id=LID)
    assert p.checks["offline"]
    assert p.host["sdss_objid"] == OID and p.host["ls_id"] == LID
    assert p.checks["sdss_sep_arcsec"] == pytest.approx(.16, abs=1.e-8)
    assert p.table.set_index("band").loc["sdss_u","fit"]
    a = mock_live(monkeypatch, s, t, ls_id=LID)
    pd.testing.assert_frame_equal(a.table, p.table)
    pd.testing.assert_frame_equal(orig, s)
    pd.testing.assert_series_equal(pd.Series(a.host), pd.Series(p.host))


def test_offline_sdss_safety_and_empty_reply():
    p = h.assemble(RA, DEC, .05, tractor=tractor(), sdss=pd.DataFrame())
    assert p.table.set_index("band").loc["sdss_u","status"] == "no_match"
    p = h.assemble(RA, DEC, .05, tractor=pd.DataFrame(), sdss=pd.DataFrame([sd()]), ls_id=LID)
    assert p.checks["bad"] and not p.table.fit.any()
    for kw in [dict(), dict(tractor=None), dict(tractor=tractor(),sources="ls"),
               dict(tractor=tractor(),sources=("ls","sdss","ps1"))]:
        with pytest.raises(ValueError, match="tractor"):
            h.assemble(RA, DEC, .05, sdss=pd.DataFrame([sd()]), **kw)
    for bad in (None, pd.DataFrame([sd()]).drop(columns=["ra"])):
        with pytest.raises(ValueError, match="sdss"):
            h.assemble(RA, DEC, .05, tractor=tractor(), sdss=bad)


def test_ps1_nearby_wrong_source_never_supplies_a_total(monkeypatch):
    near = dict(ra=0., dec=0., sep=0., rKronMag=15., rKronMagErr=.02)
    far = dict(near, ra=2.7*ARC, sep=2.7)
    for rows, good in (([far],False), ([near, dict(near,ra=ARC,sep=1.)],False), ([near],True)):
        monkeypatch.setattr(h, "ps1_kron", lambda *a, **kw: pd.DataFrame(rows))
        p = h.assemble(RA, DEC, .05, sources="ps1", large="never", ebv_sfd=.02)
        r = p.table.set_index("band").loc["ps1_r"]
        assert bool(r.fit) == good
        if not good:
            assert r.status == "rejected" and np.isnan(r.flux)


def ps(at=.2, oid=OID, **options):
    r = dict(raStack=(at*ARC)%360., decStack=0., objID=str(oid), primaryDetection=True,
             bestDetection=False, rKronRad=3.0, rPSFMag=20.)
    for b, m in zip("grizy", [18., 17., 16.6, 16.1, 16.0]):
        r[b+"KronMag"],r[b+"KronMagErr"] = m,.03
    return {**r, **options}


def test_offline_ps1_alone_requires_explicit_dust_and_never_calls_an_archive():
    t = pd.DataFrame([ps()])
    p = h.assemble(RA, DEC, .005, ps1=t)
    assert p.checks["offline"] and not p.table.fit.any()
    assert p.table.status.eq("rejected").all()
    p = h.assemble(RA, DEC, .005, ps1=t, ebv_sfd=.03)
    assert p.checks["offline"] and p.host["ps1_objid"] == OID
    assert p.host["ra"] == .2*ARC and p.host["dec"] == 0.
    assert p.table.fit.all() and p.table.aperture.eq("kron").all() and len(p.table)==5
    assert any("Kron" in s for s in p.checks["warnings"])
    assert all(x["mw"]["ebv_sfd"] == .03 for x in p.ledger)
    out = h.fit(p, .05, n_sfh=80, n_draws=100, systematics=False, ml_check=False)
    assert "ps1_kron" in [f["code"] for f in out["flags"]]
    assert out["distance_method"] == "cmb_from_position"
    assert h.Photometry.from_json(p.to_json()).host["ps1_objid"] == OID


def test_offline_ps1_is_a_check_on_legacy_totals():
    p = h.assemble(RA, DEC, .04, ps1=pd.DataFrame([ps()]), tractor=tractor(), sdss=pd.DataFrame([sd()]), ls_id=LID)
    assert p.host["ls_id"] == LID and p.host["ps1_objid"] == OID
    assert not p.table.loc[p.table.band.str.startswith("ps1_"),"fit"].any()
    assert np.isfinite(p.checks["r_tractor_minus_ps1_kron_mag"])
    assert p.checks["ps1_sep_arcsec"] == pytest.approx(.2)
    assert p.checks["offline"] and p.host["ra"] == 0.


@pytest.mark.parametrize("reverse", [False,True])
def test_exact_position_checked_ps1_id_can_choose_in_a_crowded_field(reverse):
    t = pd.DataFrame([ps(.65,OID),ps(.1,OID+1,rKronMag=14.)])
    if reverse:
        t = t.iloc[::-1]
    p = h.assemble(RA, DEC, .05, ps1=t, ebv_sfd=0.)
    assert p.table.status.eq("rejected").all()
    p = h.assemble(RA, DEC, .05, ps1=t, ps1_id=str(OID), ebv_sfd=0.)
    assert p.checks["ps1_sep_arcsec"] == pytest.approx(.65)
    assert p.checks["ps1_nearby"] == 2 and p.host["ps1_objid"] == OID
    assert p.table.fit.all()
    assert p.table.set_index("band").loc["ps1_r","flux"] == pytest.approx(h.abmag_to_ujy(17., .03)[0])
    assert any("neigh" in s for s in p.checks["warnings"])


@pytest.mark.parametrize("rows", [
    [],[ps(.3,OID+1)],[ps(2.2),ps(.1,OID+1)],[ps(primaryDetection=0)],
    [ps(),ps(gKronMag=20.)],[ps(),ps(5.)],[ps(ps1_truncated=True)],[ps(ps1_conflict=True)]
])
def test_absent_conflicting_or_clipped_ps1_never_falls_back_to_another_id(rows):
    p = h.assemble(RA, DEC, .06, ps1=pd.DataFrame(rows), ps1_id=OID, ebv_sfd=.1)
    assert p.host == {} and p.checks["bad"] and p.checks["offline"]
    assert p.checks["expected_ps1_id"] == OID
    assert "ps1_identity" in [f["code"] for f in p.checks["flags"]]
    assert not p.table.fit.any() and not p.table.flux.notna().any()


def test_unpinned_duplicate_ps1_primary_remains_a_conflict_after_the_cone_cut():
    p = h.assemble(RA, DEC, .06, ps1=pd.DataFrame([ps(),ps(5.)]), ebv_sfd=.1)
    assert not p.table.fit.any() and p.table.status.eq("rejected").all()
    assert "ps1_objid" not in p.host


def test_exact_ps1_match_cannot_be_replaced_by_an_image_or_tractor(monkeypatch):
    def get(*args,**kw):
        return pd.DataFrame([ps(.9, OID), ps(.05,OID+1)])
    monkeypatch.setattr(h, "ps1_kron", get)
    p = h.assemble(RA, DEC, .005, ps1_id=OID, ebv_sfd=0.)
    assert p.host["ps1_objid"] == OID and p.table.fit.all()
    assert "ls_id" not in p.host and "offline" not in p.checks
    def outage(*a,**kw):
        raise query.SourceDown("synthetic outage")
    monkeypatch.setattr(h, "ps1_kron", outage)
    p = h.assemble(RA, DEC, .05, ps1_id=OID, ebv_sfd=0.)
    assert p.checks["bad"] and p.table.status.eq("source_down").all()
    p = h.assemble(20., -55., .05, ps1_id=OID, ebv_sfd=0.)
    assert p.checks["bad"] and p.table.status.eq("not_covered").all()


@pytest.mark.parametrize("v", [float(OID),0,False,-1,"0","1.3","",str(2**63)])
def test_ps1_id_requires_a_positive_integer(v):
    with pytest.raises(ValueError,match="ps1_id"):
        h.assemble(RA, DEC, .06, ps1_id=v)


def test_ps1_inputs_are_consistent_and_do_not_mix_online_data():
    t = pd.DataFrame([ps()])
    for kwargs in [dict(ps1=None), dict(ps1=t,sources=["ps1","galex"]),dict(ps1=t,large="always"),
                   dict(ps1=t,ls_layer="ls-dr11"),dict(ps1=t,sdss=pd.DataFrame()),
                   dict(ps1_id=OID,ls_id=LID),dict(ps1_id=OID,tractor=tractor()),
                   dict(ps1_id=OID,sources=["ls","ps1"]),dict(ps1_id=OID,large="always"),
                   dict(ps1_id=OID,ls_layer="ls-dr11")]:
        with pytest.raises(ValueError, match="ps1|tractor|ls_layer"):
            h.assemble(RA, DEC, .06, ebv_sfd=.01, **kwargs)

def sd_colours(**changes):
    return pd.DataFrame([sd(**{**dict(modelFlux_i=24., modelFluxIvar_i=2., calibStatus_i=1), **changes})])


@pytest.mark.parametrize("changes,options,band", [
    ({}, {}, "decam_r"),
    (dict(flux_r=-5., flux_i=15., flux_ivar_i=2., mw_transmission_i=.9), {}, "decam_i"),
    (dict(flux_ivar_r=0.), {}, "decam_g"),
    (dict(flux_r=.1, release=9011), {}, "bass_g"),
    (dict(flux_r=.1, release=9011, flux_g=1.5), {}, "mzls_z"),
    (dict(flux_r=1.51), {}, "decam_g"),   # >3 without the five per cent floor
    (dict(flux_r=1.51), dict(floors={"decam_r": 0.}), "decam_r"),
    ({}, dict(fit={"decam_r": False}), "decam_g"),
    ({}, dict(floors={"decam_r": .4, "decam_g": .4}), "decam_z"),
])
def test_detected_sdss_anchor_matches_direct_colour_measurements(monkeypatch, changes, options, band):
    t, s = tractor(**changes), sd_colours()
    kwargs = dict(sdss_bands="ui", sdss_anchor="detected", **options)
    p = h.assemble(RA, DEC, .05, tractor=t, sdss=s, **kwargs)
    a = mock_live(monkeypatch, s, t, **kwargs)
    pd.testing.assert_frame_equal(p.table, a.table)
    assert p.host["sdss_objid"] == OID
    assert p.checks["sdss_anchor"] == band
    assert p.checks["sdss_model_r_snr"] == pytest.approx(18. * np.sqrt(8.))
    native = h.tractor_measurements(t.iloc[0])
    anchor, = [m for m in native if m.band == band]
    expected = h.combine(native + h.sdss_measurements(s.iloc[0], anchor, "ui"), .02, **options)[0]
    pd.testing.assert_frame_equal(p.table, expected)
    rows = p.table.set_index("band").loc[["sdss_u", "sdss_i"]]
    assert rows.fit.all() and rows.source.eq("SDSS_DR17_model_x_" + band).all()
    assert all(json.loads(f)["anchor"] == band for f in rows["flags"])
    if changes.get("flux_ivar_r") == 0:
        assert "r_tractor_minus_sdss_cmodel_mag" not in p.checks


@pytest.mark.parametrize("ls,phot,why", [
    (dict(flux_r=0., flux_g=1., flux_z=-1.), {}, "no_detected_anchor"),
    (dict(shape_r=22.), {}, "large_host"),
    (dict(shape_r=np.nan), {}, "sdss_profile"),
    (dict(type="PSF"), {}, "sdss_profile"),
    ({}, dict(modelFlux_r=10., modelFluxIvar_r=1.), "sdss_model_r_snr"),
    ({}, dict(modelFlux_r=-70.), "sdss_model_r_snr"),
    ({}, dict(modelFluxIvar_r=0.), "sdss_model_r_snr"),
    ({}, dict(modelFluxIvar_r=np.inf), "sdss_model_r_snr"),
    ({}, dict(calibStatus_r=0), "sdss_calib"),
    ({}, dict(calibStatus_i=2), "sdss_calib"),
    ({}, dict(modelFluxIvar_i=0.), "sdss_colour_data"),
    ({}, dict(clean=0), "sdss_clean"),
])
def test_detected_anchor_never_substitutes_a_cmodel_or_an_incomplete_set(ls, phot, why):
    p = h.assemble(RA, DEC, .05, tractor=tractor(**ls), sdss=sd_colours(**phot), sdss_bands="ui", sdss_anchor="detected")
    rows = p.table.set_index("band").loc[["sdss_u", "sdss_i"]]
    assert not rows.fit.any() and rows.status.eq("rejected").all()
    assert all(json.loads(f)["why"] == why for f in rows["flags"])
    assert "sdss_objid" not in p.host and "sdss_anchor" not in p.checks


def test_detected_anchor_requires_a_calibration_and_a_unique_galaxy():
    s = sd_colours()
    for rows, why in [(s.drop(columns="calibStatus_r"), "sdss_calib"),
                      (s.drop(columns="calibStatus_u"), "sdss_calib"),
                      (pd.concat([s, s.assign(objID=OID + 1)]), "sdss_ambiguous")]:
        p = h.assemble(RA, DEC, .05, tractor=tractor(), sdss=rows, sdss_anchor="detected")
        assert json.loads(p.table.set_index("band").loc["sdss_u", "flags"])["why"] == why


def test_sdss_anchor_is_optional_and_rejects_invalid_requests_before_fetch():
    t = tractor(flux_ivar_r=0.)
    old = h.assemble(RA, DEC, .05, tractor=t, sdss=sd_colours())
    assert old.table.set_index("band").loc["sdss_u", "source"] == "SDSS_DR17_cmodel"
    for kw in [dict(sdss_anchor="r"), dict(sdss_anchor=True), dict(sources="sdss"), dict(sources="ls"),
               dict(large="always"), dict(sdss_bands=""), dict(sdss_bands="ur"), dict(sdss_bands="uu"),
               dict(sdss_bands="x"), dict(sdss_bands=None)]:
        with pytest.raises(ValueError, match="sdss_"):
            h.assemble(RA, DEC, .05, **{"sdss_anchor": "detected", **kw})

def test_detected_anchor_keeps_signed_colour_and_propagates_covariance():
    s = sd_colours(modelFlux_u=-.2)
    p = h.assemble(RA, DEC, .05, tractor=tractor(flux_ivar_r=0.), sdss=s, sdss_bands="ui", sdss_anchor="detected")
    colours = p.table.set_index("band").loc[["decam_g", "sdss_u", "sdss_i"]].reset_index()
    assert colours.loc[1, "flux"] < 0 and colours.fit.all()
    cov = h.flux_covariance(colours)
    assert cov[0, 1] < 0 and cov[1, 2] < 0 and cov[0, 2] > 0
    assert np.linalg.eigvalsh(cov)[0] > 0


def test_detected_anchor_uses_measured_r_for_aperture_diagnostics_only():
    # The g flux must never be compared to an r magnitude.
    s = sd_colours(cModelFlux_r=20.)
    p = h.assemble(RA, DEC, .05, tractor=tractor(flux_g=2.), sdss=s, fit={"decam_r": False}, sdss_anchor="detected")
    assert p.checks["sdss_anchor"] == "decam_g"
    assert p.checks["r_tractor_minus_sdss_cmodel_mag"] == pytest.approx(0.)

def test_missing_dust_correction_does_not_advertise_usable_sdss_colours():
    p = h.assemble(RA, DEC, .05, tractor=tractor(ebv=np.nan), sdss=sd_colours(), sdss_anchor="detected")
    row = p.table.set_index("band").loc["sdss_u"]
    assert row.status == "rejected" and not row.fit
    assert json.loads(row["flags"])["why"] == "missing Milky Way extinction"
    assert "sdss_anchor" not in p.checks

def assess_aperture(p, review=True, **extra):
    # Isolate grading of the r aperture check from real template mismatch.
    d = p.table[p.table.fit & p.table.status.eq("ok")]
    o = dict(flags=[], n_bands=len(d), chi2_min=1., logm_p50=10., logm_p16=9.9, logm_p84=10.1,
             log_ssfr_p16=-12., log_ssfr_p84=-11.9, log_age_lw_p16=9., log_age_lw_p84=9.1, rest_red_um=.85)
    return h._assess(o, dict(p.checks, **extra), d, .05, .05, False, dict(log_ssfr=2., log_age_lw=2.), False, False, aperture_review=review)


@pytest.mark.parametrize("survey,other", [("sdss", "cmodel"), ("ps1", "kron")])
@pytest.mark.parametrize("weak", ["tractor", "comparison"])
def test_review_of_unresolved_aperture_difference_is_opt_in(survey, other, weak):
    # A large magnitude difference from a noisy denominator or numerator.
    low = weak == "tractor"
    t = tractor(flux_r=1. if low else 20., flux_ivar_r=.0025 if low else 4.)
    if survey == "sdss":
        phot = pd.DataFrame([sd(cModelFlux_r=20. if low else 1., cModelFluxIvar_r=4. if low else .0025)])
    else:
        phot = pd.DataFrame([ps(rKronMag=19.25 if low else 20.45, rKronMagErr=.02 if low else 3.)])
    p = h.assemble(RA, DEC, .05, tractor=t, **{survey: phot})
    key = f"r_tractor_minus_{survey}_{other}"
    assert abs(p.checks[key + "_mag"]) > .9
    strict = assess_aperture(p, review=False)
    assert set(strict["grade"].values()) == {"bad"}
    assert not strict.get("aperture_review")
    o = assess_aperture(p)
    assert o["aperture_review"]
    assert set(o["grade"].values()) == {"weak"}
    f, = [f for f in o["flags"] if f["code"] == "aperture_mismatch"]
    assert f["level"] == "check" and "uncertain" in f["text"]
    assert not any("do not see the same light" in v for v in p.checks["warnings"])
    assert abs(p.checks[key + "_pull"]) <= 3.
    assert p.checks[key + "_min_snr"] <= 3.
    assert assess_aperture(p, bad=True)["grade_logm"] == "bad"
    assert assess_aperture(p, w1_minus_w2_vega=1.2)["grade_log_sfr"] == "bad"
    for held in ("decam_r", survey + "_r"):
        _, checks = h._withhold(p.table, [held], p.checks)
        assert not any(name.startswith(key) for name in checks)
    assert key + "_mag" in p.checks


def test_aperture_pull_uses_native_statistical_errors_and_preserves_large_conflicts():
    p = h.assemble(RA, DEC, .05, tractor=tractor(flux_r=1., flux_ivar_r=1.),
                   sdss=pd.DataFrame([sd(cModelFlux_r=20., cModelFluxIvar_r=4.)]))
    key = "r_tractor_minus_sdss_cmodel"
    assert p.checks[key + "_pull"] == pytest.approx(-19. / np.hypot(1., .5))
    assert p.checks[key + "_min_snr"] == pytest.approx(1.)
    assert assess_aperture(p)["grade_logm"] == "bad"
    assert any("do not see the same light" in v for v in p.checks["warnings"])


def test_ps1_aperture_pull_accounts_for_the_reference_offset():
    p = h.assemble(RA, DEC, .05, tractor=tractor(flux_r=20., flux_ivar_r=4.), ps1=pd.DataFrame([ps(rKronMag=20., rKronMagErr=.1)]))
    scale = 10**.04
    # Match the separate AB conventions used by the catalogue readers.
    kron = 10.**(.4 * (23.9 - 20.)) * scale
    expected = (20. * 3.631 - kron) / np.hypot(.5 * 3.631, kron * .1 * np.log(10.) / 2.5)
    assert p.checks["r_tractor_minus_ps1_kron_pull"] == pytest.approx(expected)


def test_one_weak_aperture_comparison_never_overrides_a_second_strong_conflict():
    p = h.assemble(RA, DEC, .05, tractor=tractor(), sdss=pd.DataFrame([sd(cModelFlux_r=1., cModelFluxIvar_r=.0025)]),
                   ps1=pd.DataFrame([ps(rKronMag=22.)]))
    o = assess_aperture(p)
    assert o["grade_logm"] == "bad"
    assert sorted(f["level"] for f in o["flags"] if f["code"] == "aperture_mismatch") == ["bad", "check"]

@pytest.mark.parametrize("snr,pull,grade", [
    (3., 3., "weak"), (3., -3., "weak"), (3., -3.0001, "bad"), (3.0001, 1., "bad"),
    (0., 1., "bad"), (np.nan, 1., "bad"), (1., np.nan, "bad"),
])
def test_aperture_review_requires_both_conditions_and_known_precision(snr, pull, grade):
    p = h.assemble(RA, DEC, .05, tractor=tractor())
    key = "r_tractor_minus_sdss_cmodel"
    checks = {key + "_mag": 1., key + "_pull": pull, key + "_min_snr": snr}
    assert assess_aperture(p, **checks)["grade_logm"] == grade
    assert assess_aperture(p, **{key + "_mag": 1.})["grade_logm"] == "bad"


@pytest.mark.parametrize("field,value", [
    ("cModelFlux_r", np.inf), ("cModelFlux_r", -1.), ("cModelFluxIvar_r", 0.), ("cModelFluxIvar_r", np.inf),
])
def test_invalid_cmodel_flux_or_error_never_produces_an_aperture_ratio(field, value):
    p = h.assemble(RA, DEC, .05, tractor=tractor(), sdss=sd_colours(**{field: value}))
    assert not any(k.startswith("r_tractor_minus_sdss_cmodel") for k in p.checks)
    assert p.table.set_index("band").loc["sdss_u", "fit"]

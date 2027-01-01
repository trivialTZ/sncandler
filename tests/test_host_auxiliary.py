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

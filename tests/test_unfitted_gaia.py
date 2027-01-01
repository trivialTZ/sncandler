"""SYNTHETIC Gaia positions retained in Legacy Surveys without a Tractor model."""
import numpy as np
import pandas as pd
import pytest

from sncandler import dossier, hostcard, hosts as H, hostsed, query as Q

RA, DEC, Z, ARC = 150., 0., .08, 1/3600.
KEY = (10010 << 40) | (10 << 20) | 3


def row(dx=.1, **kw):
    data = dict(ra=RA + ARC*dx, dec=DEC, type="PSF", ref_cat="GE", release=10010, brickid=10, objid=3,
                shape_r=0., shape_e1=0., shape_e2=0., gaia_phot_g_mean_mag=19.9, fitbits=131, ebv=.02)
    for b in "griz":
        data.update({"flux_"+b: 10., "nobs_"+b: 4, "flux_ivar_"+b: 0., "mw_transmission_"+b: .9})
    return {**data, **kw}


def scene(dx=.1):
    g = row(4., type="SER", ref_cat="L3", shape_r=8., fitbits=16, objid=4, flux_r=500., flux_ivar_r=4.)
    return pd.DataFrame([row(dx), g])


@pytest.mark.parametrize("change,drop,expected", [
    ({}, [], True), ({"fitbits":16}, [], True), ({"ref_cat":"G2 "}, [], True), ({"ref_cat":"G3"}, [], True),
    ({"release":9010}, ["flux_ivar_i"], True), ({"release":9011}, ["flux_ivar_i"], True),
    ({"release":9012}, ["flux_ivar_i"], True),
    ({"release":11011, "flux_ivar_i":np.nan}, [], True), ({"release":11010}, [], True),
    ({"release":8001}, [], False), ({}, ["flux_ivar_i"], False), ({}, ["flux_ivar_r"], False),
    ({"flux_ivar_i":1.}, [], False), ({"flux_ivar_g":np.nan}, [], False), ({"flux_ivar_r":-1.}, [], False),
    ({"flux_ivar_z":1e-7}, [], False), ({"type":"REX"}, [], False), ({"ref_cat":"T2"}, [], False),
    ({"ref_cat":""}, [], False), ({}, ["ref_cat"], False), ({}, ["release"], True),
])
def test_only_explicit_zero_weights_in_all_expected_optical_bands(change, drop, expected):
    t = pd.DataFrame([row(**change)]).drop(columns=drop)
    before = t.copy()
    c = H.candidates_from_tractor(t, gaia_is_star=False)
    assert bool(c.unfitted_gaia.iat[0]) == expected
    assert bool(c.has_profile.iat[0]) != expected
    assert not c.is_star.iat[0]
    pd.testing.assert_frame_equal(t, before)


def test_position_retained_without_a_model_cannot_vote_or_win_by_proximity():
    c = H.candidates_from_tractor(scene(), star_snr=5.)
    v, detail = H.dlr_vote(RA, DEC, c, Z, rules=H.NEARBY)
    assert v is not None and v.ra == pytest.approx(RA+4*ARC, abs=1.e-9)
    assert detail["n_within"] == 1
    d = Q.decide_tables(RA, DEC, Z, dict(ls=scene()))
    assert d.host.type == "SER" and d.host.source_id == KEY+1
    assert d.klass == "doubtful" and "unfitted_gaia" in d.review_flags
    assert np.isnan([d.p_host, d.p_none]).all()
    assert "unfitted_gaia" not in Q.decide_tables(RA, DEC, Z, dict(ls=scene(11.))).review_flags


def test_uncovered_position_and_different_source_catalogue():
    t = scene().iloc[:1]
    c = H.candidates_from_tractor(t, star_snr=5.)
    assert H.dlr_vote(RA, DEC, c, Z)[0] is None and H.image_gap(RA, DEC, c, None)
    a = Q.decide_tables(RA, DEC, Z, dict(ls=t))
    b = H.decide_many(pd.DataFrame([dict(ra=RA,dec=DEC,z=Z)]), c).iloc[0]
    for d in (a,b):
        assert d.status == "incomplete" and np.isnan([d.p_host, d.p_none]).all()
        assert "unfitted_gaia" in d.review_flags
    ps = pd.DataFrame([dict(ra=RA+.2*ARC, dec=DEC, KronMag=20., KronRad=3., is_star=False)])
    d = Q.decide_tables(RA, DEC, Z, dict(ls=t,ps1=ps))
    assert d.host.catalog == "PS1" and d.image_catalog == "PS1:ls_gap"
    assert "unfitted_gaia" in d.review_flags and d.klass == "doubtful"


def test_independent_catalogue_vote_survives_without_fabricating_a_model():
    c = H.candidates_from_tractor(scene().iloc[:1], star_snr=5.)
    vote = H.Vote("GLADE", RA, DEC, zspec=Z)
    d = H.decide(RA, DEC, Z, [vote], [c], rules=H.NEARBY)
    assert d.host.catalog == "position_only" and not d.host.has_profile
    assert "GLADE" in d.host.voters and d.host.zspec == pytest.approx(Z)
    assert "unfitted_gaia" in d.review_flags


def test_secure_stellar_motion_is_independent_of_tractor_weights():
    t = scene().assign(pmra=[-45.,0.], pmra_ivar=1.)
    c = H.candidates_from_tractor(t, star_snr=5.)
    assert c.is_star.iat[0] and c.unfitted_gaia.iat[0]
    d = Q.decide_tables(RA,DEC,Z,dict(ls=t))
    assert d.host.type == "SER" and "unfitted_gaia" not in d.review_flags


@pytest.mark.parametrize("key", [KEY,None])
def test_nearest_unfitted_gaia_cannot_supply_mass_or_photoz_or_switch_ls_id(key, monkeypatch):
    t = scene()
    t.loc[1,"ra"] = RA + 1.7*ARC
    t = Q.tractor_rows(RA, DEC, t.assign(z_phot_l95=.02, z_phot_median=.08, z_phot_u95=.18))
    p = hostsed.assemble(RA, DEC, Z, tractor=t, ls_id=key, ebv_sfd=.02)
    assert not p.table.fit.any() and not p.host.get("ls_id")
    assert any("Gaia" in m for m in p.checks["warnings"])
    if key is not None:
        assert p.checks["bad"] and p.checks["expected_ls_id"] == KEY
    monkeypatch.setattr(hostsed, "_ls_rows", lambda *a: t)
    monkeypatch.setattr(Q, "_legacy_field", lambda *a, **k: t)
    d = dossier.Dossier("SYNTHETIC")
    assert hostcard._row_at(d,RA,DEC,key) is None
    assert dossier._photo_z(d,hostcard.given_host(RA,DEC,ls_id=key)) is None
    assert hostcard._row_at(d,RA,DEC,KEY+1).objid == 4

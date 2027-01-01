"""SYNTHETIC. A positional identification is not a validation of every nearby spectrum."""
import json
import numpy as np
import pandas as pd
import pytest

from sncandler import dossier as D, hostcard, hosts as H, query as q, sky

RA, DEC = 37., -40.
SID = 10000 << 40 | 700 << 16 | 42


def six(cz=337):
    t = pd.DataFrame([dict(ra=RA, dec=DEC, Target=1234, Nz=1, cz=cz, e_cz=45, f_cz=0, r_cz=126, q_cz=4)])
    return q.sixdf_rows(t).assign(sep=0.)


def decision(z=np.nan, **tables):
    ls = pd.DataFrame([dict(ra=RA, dec=DEC, type="SER", shape_r=2., shape_e1=0., shape_e2=0., flux_r=100., ls_id=SID)])
    return q.decide_tables(RA+.0001, DEC, z, dict(ls=ls, **tables))


def primary(z, **kw):
    return pd.DataFrame([dict(ra=RA, dec=DEC, z=z, z_err=.0001, sep=0., **kw)])


@pytest.mark.parametrize("cz", [-123, 0, 337, 599])
def test_very_local_spectrum_kept_separate_from_position_confidence(cz):
    t = six(cz)
    d = decision(sixdf=t)
    assert t.is_spec.iat[0] and d.klass == "firm" and np.isfinite(d.p_host)
    assert d.host.zspec == cz / sky.C_KMS
    assert d.host.zspec_review == "nearby_6df"
    assert d.row()["host_zspec_review"] == d.host.zspec_review
    m = H.candidate_table(d).iloc[0]
    assert m.zspec == d.host.zspec and m.zspec_src == "6dFGS" and m.zspec_review == "nearby_6df"
    assert pd.isna(m.z) and m.z_source == "missing"
    # No blanket veto on genuine local spectra in DESI.
    other = decision(sixdf=t, desi=primary(cz / sky.C_KMS))
    assert not other.host.zspec_review and other.host.zspec_src == "DESI"
    assert H.candidate_table(other).iloc[0].z_source == "host_zspec"


def test_very_local_spectrum_never_replaces_explicit_input_or_sn_measurement():
    values = [dict(value=.0015, err=.0005, kind="spec", source="SN")]
    hd = dict(klass="firm", zspec=337/sky.C_KMS, zspec_err=.00015, state="consistent", src="6dFGS")
    assert D.choose_redshift(values, hd)[0]["source"] == "SN"
    assert D.choose_redshift([], dict(hd, state="no_transient_z"))[0] is None
    assert D.choose_redshift([], hd, dict(value=.0017))[0]["value"] == .0017
    assert D.choose_redshift([], dict(hd, zspec=.002, state="no_transient_z"))[0]["value"] == .002
    confirmed = dict(hd, src="DESI", state="no_transient_z")
    assert D.choose_redshift([], confirmed)[0]["value"] == hd["zspec"]
    assert D.choose_redshift([], dict(confirmed, zspec_review="discordant_spectra"))[0] is None


def test_conflicting_measurements_stay_withheld_through_a_csv(tmp_path):
    d = decision(desi=primary(.032), sdss=primary(.09))
    assert "discordant_spectra" in d.review_flags and d.host.zspec == .032
    path = tmp_path / "d.csv"
    pd.DataFrame([d.row()]).to_csv(path, index=False)
    frame = pd.read_csv(path, dtype={"host_source_id": "string"})
    for data in (d, frame, frame.drop(columns="host_zspec_review")):
        m = H.candidate_table(data, p_review=.8).iloc[0]
        assert m.p == .8 and m.zspec_review == "discordant_spectra"
        assert m.zspec_src == "DESI" and m.zspec == .032 and m.z_source == "missing"
        assert pd.isna(m.z)
        n = H.candidate_table(data, z=[.04], z_err=[.001], p_review=.8).iloc[0]
        assert n.z == .04 and n.z_err == .001 and n.z_source == "transient"


def test_site_spectrum_does_not_become_the_distance_of_a_candidate():
    d = decision(desi=primary(.05, pedigree="sn_targeted_site_fibre"))
    a = H.candidate_table(d).iloc[0]
    assert d.host.zspec == .05 and "sn_pedigree" in d.host.zspec_src
    assert a.zspec_review == "sn_pedigree" and a.z_source == "missing" and pd.isna(a.z)


def test_alternatives_preserve_spectrum_origin_and_conflicts():
    d = decision(desi=primary(.05))
    galaxy = H.Galaxy(RA+.01, DEC, zspec=.072, zspec_src="SDSS:sn_pedigree", zspec_state="no_transient_z")
    d.others = [(.2, galaxy)]
    row = d.row()
    assert "sn_pedigree" in json.loads(row["others"])[0]["zspec_src"]
    b = H.candidate_table(pd.DataFrame([row])).iloc[1]
    assert b.kind == "other" and b.zspec == .072 and b.zspec_review == "sn_pedigree"
    assert b.z_source == "missing" and pd.isna(b.z)
    assert H.candidate_table(d).iloc[0].z == .05


def test_reviewed_redshift_cannot_be_reintroduced_by_candidate_masses(monkeypatch, tmp_path):
    d = decision(sixdf=six())
    r = H.candidate_table(d)
    def fail(*a, **kw):
        pytest.fail("should not silently request a new redshift for a held candidate")
    monkeypatch.setattr(D, "run_list", fail)
    for table in (r, r.assign(z_source="host_zspec", z=r.zspec)):
        m = hostcard.candidate_masses(table, tmp_path)
        assert m.logm.isna().all() and "review" in m.logm_from.iat[0]


def test_provided_redshift_is_allowed_for_held_candidates(monkeypatch, tmp_path):
    r = H.candidate_table(decision(sixdf=six()), z=[.09], z_err=[.001])
    def fake(path, *a, **kw):
        t = pd.read_csv(path, dtype={"host_ls_id": "string"})
        assert len(t) == 1 and t.z.iat[0] == .09 and t.z_err.iat[0] == .001
        return 1, 1, pd.DataFrame({"host_ls_id": [str(SID)], "z":[.09], "host_logm":[10.3], "host_logm_grade":["ok"]})
    monkeypatch.setattr(D, "run_list", fake)
    assert hostcard.candidate_masses(r, tmp_path).logm.iat[0] == 10.3


@pytest.mark.parametrize("at_host", [False, True])
def test_nearby_6df_redshift_not_adopted_for_card(monkeypatch, at_host):
    monkeypatch.setattr(q, "sixdf_redshifts", lambda *a: six())
    for service in ("desi_redshifts", "sdss_redshifts", "twodf_redshifts", "vizier_redshifts"):
        monkeypatch.setattr(q, service, lambda *a: pd.DataFrame())
    monkeypatch.setattr(D, "_dust", lambda *a: None)
    seen = []
    monkeypatch.setattr(hostcard, "body", lambda d, hd, sn_ra, sn_dec, zh, *args: seen.append(zh))
    monkeypatch.setattr(q, "find_host", lambda *a, **kw: (decision(sixdf=six()), {}, {"sixdf": six()}))
    d = D.build(ra=RA, dec=DEC, parts=("host",), host_mode="quick", at_host=at_host, southern_spectra=True)
    assert d.get("host_class") == ("given" if at_host else "firm")
    assert d.get("host_zspec") == 337 / sky.C_KMS and d.err("host_zspec") == 45 / sky.C_KMS
    assert d.get("host_zspec_review") == "nearby_6df"
    assert d.get("z", None) is None and seen == [None]
    assert any("6dFGS" in v for v in d.notes)

@pytest.mark.parametrize("values", [[.10], [.10, .12], [.04], [.05, .04]])
def test_site_only_disagreement_does_not_act_like_a_host_measurement(values):
    no_fibre = decision(.04)
    site = pd.concat([primary(z, pedigree="sn_targeted_site_fibre") for z in values], ignore_index=True)
    d = decision(.04, desi=site)
    assert d.host.independent_z_state == "none" and d.host.zspec_review == "sn_pedigree"
    assert d.klass == no_fibre.klass and d.p_host == no_fibre.p_host and d.review_flags == no_fibre.review_flags
    assert d.evidence["spec"] == "sn"
    if len(values) == 2:
        assert np.isnan(d.host.zspec)
    else:
        assert d.host.zspec == values[0]


def test_independent_centre_search_can_supersede_sn_pedigree(monkeypatch):
    site = primary(.14, pedigree="sn_targeted_site_fibre")
    prior = decision(desi=site)
    monkeypatch.setattr(q, "find_host", lambda *a, **kw: (prior, {}, {"desi": site}))
    monkeypatch.setattr(q, "desi_redshifts", lambda *a: site)
    monkeypatch.setattr(q, "sdss_redshifts", lambda *a: primary(.076))
    d = D.Dossier("SYN")
    hd = D._host(d, RA, DEC, None, None, None, False)
    assert d.get("host_zspec_review") == "sn_pedigree"
    D._host_centre_z(d, hd, None, None)
    assert hd["zspec"] == .076 and hd["state"] == "no_transient_z" and not hd["zspec_review"]
    assert "host_zspec_review" not in d.values and d.get("host_zspec") == .076
    assert d.get("host_zspec_site") == .14 and hd["src"].startswith("SDSS")
    assert not any("sn_pedigree" in note for note in d.notes)
    assert D.choose_redshift([], hd)[0]["value"] == .076


def test_old_review_flag_still_counts_when_a_legacy_csv_field_is_blank():
    row = dict(decision(desi=primary(.06)).row(), review_flags="discordant_spectra", host_zspec_review="")
    m = H.candidate_table(pd.DataFrame([row])).iloc[0]
    assert m.z_source == "missing" and m.zspec_review == "discordant_spectra"
    row.update(review_flags="ambiguous_position|z_inconsistent")
    m = H.candidate_table(pd.DataFrame([row])).iloc[0]
    assert m.z_source == "missing" and m.zspec_review == "z_inconsistent"


def test_manual_rules_do_not_let_a_central_conflict_into_the_candidate_mass():
    ls = pd.DataFrame([dict(ra=RA, dec=DEC, type="SER", shape_r=2., shape_e1=.0, shape_e2=.0, flux_r=100., ls_id=SID)])
    d = q.decide_tables(RA, DEC, np.nan, dict(ls=ls, desi=primary(.04), sdss=primary(.1)), rules=H.RULES, nearby=False)
    assert not H.RULES.calibrated and d.host.zspec == .04
    assert H.candidate_table(d).iloc[0].zspec_review == "discordant_spectra"

def test_quoted_error_reaches_the_same_galaxy_in_both_mass_paths(monkeypatch, tmp_path):
    t = primary(.028).assign(z_err="0.00023")
    d = decision(desi=t, sdss=primary(.0281))
    monkeypatch.setattr(q, "find_host", lambda *a, **kw: (d, {}, {"desi": t}))
    hd = D._host(D.Dossier("SYNTHETIC"), RA, DEC, None, None, .1, False)
    assert hd["zspec_err"] == .00023
    c = H.candidate_table(d)
    assert c.z_source.iat[0] == "host_zspec" and c.z_err.iat[0] == hd["zspec_err"]
    assert c.zspec_err.iat[0] == d.row()["host_zspec_err"] == hd["zspec_err"]
    assert c.z_err[c.kind == "unseen"].isna().all()

    def fake(path, *args, **kwargs):
        g = pd.read_csv(path, dtype={"host_ls_id": "string"})
        assert len(g) == 1 and g.z.iat[0] == .028 and g.z_err.iat[0] == .00023
        return 1, 1, pd.DataFrame({"host_ls_id": [str(SID)], "z": [.028], "host_logm": [9.3], "host_logm_grade": ["ok"]})
    monkeypatch.setattr(D, "run_list", fake)
    assert hostcard.candidate_masses(c, tmp_path).logm.iat[0] == 9.3


def test_spectrum_error_follows_the_adopted_z_through_csv_and_alternatives(tmp_path):
    d = decision(sixdf=six(12000).assign(z_err=.8))
    row = d.row()
    # Independent stored candidate with a different redshift and quoted error.
    row["others"] = json.dumps([dict(light=.1, zspec=.042, zspec_src="SDSS", zspec_err=.00003, zphot=.3)])
    path = tmp_path / "SYNTHETIC.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    t = pd.read_csv(path, dtype={"host_source_id": "string"})
    x = H.candidate_table(t)
    assert x.z_err.iat[0] == pytest.approx(45/sky.C_KMS) and x.z_err.iat[1] == .00003
    assert np.isnan(x.z_err.iat[2])
    a = H.candidate_table(t, z=[.044], z_err=[.002])
    assert (a.z_err == .002).all() and a.zspec_err.iat[1] == .00003
    b = H.candidate_table(t, z=[.044])
    assert b.z_err.isna().all() and b.zspec_err.iat[0] == pytest.approx(45/sky.C_KMS)
    # Legacy flat rows without error information must still load.
    assert np.isnan(H.candidate_table(t.drop(columns="host_zspec_err")).z_err.iat[0])


@pytest.mark.parametrize("error", [-1., -99., np.inf, np.nan, 2., None, "mistyped", pd.NA])
def test_bad_quote_does_not_hide_a_real_redshift_or_borrow_another_error(error):
    d = decision(desi=primary(.035).assign(z_err=error), sdss=primary(.035))
    c = H.candidate_table(d).iloc[0]
    assert c.z == .035 and pd.isna(c.zspec_err) and pd.isna(c.z_err)
    assert pd.isna(H.candidate_table(pd.DataFrame([dict(d.row(), host_zspec_err=error)])).z_err.iat[0])


def test_a_median_has_no_single_error_even_if_equal_to_one_input():
    t = pd.concat([primary(.045 + dz).assign(z_err=e) for dz, e in [(0., .00001), (.0001, .00003), (-.0001, .00006)]])
    d = decision(desi=t, sdss=primary(.045))
    r = H.candidate_table(d).iloc[0]
    assert r.z == .045 and r.zspec_src == "DESI" and pd.isna(r.z_err) and pd.isna(r.zspec_err)


def test_spectrum_under_review_does_not_reuse_error():
    d = decision(sixdf=six())
    m = H.candidate_table(d).iloc[0]
    assert pd.isna(m.z_err) and m.zspec_err == pytest.approx(45 / sky.C_KMS)
    t = pd.concat([primary(.05).assign(z_err=.00008), primary(.051, pedigree="sn_targeted_site_fibre")], ignore_index=True)
    a = H.candidate_table(decision(desi=t)).iloc[0]
    assert a.z == .05 and a.z_err == .00008 and a.zspec_src == "DESI"

def led(z=.02, **kw):
    r = dict(ra=RA, dec=DEC, name="G", q=.8, pa_deg=0., a_arcsec=30., z=z, z_kind="spec", z_src="2MRS")
    return pd.DataFrame([{**r, **kw}])


def test_nearby_catalogue_cannot_erase_direct_spectra_or_their_uncertainty():
    two = q.twodf_rows(pd.DataFrame([dict(ra=RA, dec=DEC, Name="TGS000Z001", SeqNum="000037", z=.02, q_z=4)]))
    for source, t, label in [("sixdf", six(6000), "6dFGS"), ("twodf", two, "2dFGRS"), ("desi", primary(.02), "DESI")]:
        plain = decision(.02, **{source: t})
        together = decision(.02, leda=led(), **{source: t})
        assert plain.host.zspec_src == label == together.host.zspec_src
        assert plain.host.zspec == together.host.zspec
        np.testing.assert_allclose(plain.host.zspec_err, together.host.zspec_err, equal_nan=True)
        assert not together.host.zspec_review


def test_nearby_catalogue_keeps_a_conflicting_measurement_visible():
    d = decision(.02, leda=led(z=.02), sixdf=six(15000))
    assert "discordant_spectra" in d.review_flags and d.klass == "doubtful"
    assert d.host.zspec_src == "6dFGS" and d.host.zspec_review


def test_nearby_catalogue_cannot_promote_a_rejected_southern_spectrum():
    d = decision(.02, leda=led(z_src="6dFGS", q_cz=3), sixdf=six(6000).assign(q_cz=3))
    assert pd.isna(d.host.zspec) and pd.isna(d.host.zspec_err)


def test_nearby_catalogue_keeps_provenance_of_a_valid_native_measurement():
    s = six(6000).iloc[0]
    t = led(z=s.z, z_src="6dFGS", q_cz=4, Nz=1, r_cz=126, e_cz=45, f_cz=0, cz=6000)
    d = decision(.02, leda=t)
    assert d.host.zspec_src == "6dFGS" and d.host.zspec_err == pytest.approx(45/sky.C_KMS)

@pytest.mark.parametrize("conflict", [False, True])
def test_centre_spectrum_replaces_or_clears_the_same_uncertainty_everywhere(monkeypatch, conflict):
    site = primary(.14, pedigree="sn_targeted_site_fibre")
    prior = decision(desi=site)
    direct = primary(.076, SPECPRIMARY=1).rename(columns={"z_err": "Z_ERR"}).assign(Z_ERR=.00026)
    repeat = direct.assign(z=.25, SPECPRIMARY=0)
    other = primary(.19, ZCAT_PRIMARY=True, ZWARN=0, DELTACHI2=60.) if conflict else site
    monkeypatch.setattr(q, "find_host", lambda *a, **kw: (prior, {}, {"desi": site}))
    monkeypatch.setattr(q, "desi_redshifts", lambda *a: other)
    monkeypatch.setattr(q, "sdss_redshifts", lambda *a: pd.concat([repeat, direct], ignore_index=True))
    d = D.Dossier("SYN")
    hd = D._host(d, RA, DEC, None, None, None, False)
    assert hd["zspec_err"] == .0001 and hd["decision"].host.zspec_err == .0001
    D._host_centre_z(d, hd, None, None)
    record = hd["decision"].row()
    assert d.get("host_zspec_site") == .14
    if conflict:
        assert hd["state"] == "ambiguous" and hd["zspec_err"] is None
        assert np.isnan([record["host_zspec"], record["host_zspec_err"]]).all()
    else:
        assert hd["zspec"] == record["host_zspec"] == d.get("host_zspec") == .076
        assert hd["zspec_err"] == record["host_zspec_err"] == .00026
        assert "discordant_spectra" not in hd["decision"].review_flags

"""Profile and redshift provenance after a candidate CSV or a partially populated join."""

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier, hostcard

LS = "10000000000000023"
PS = "136320773913238291"


def frame(**overrides):
    row = dict(name="galaxy", ra=15., dec=1., z=.04, z_err=.002, kind="named",
               catalog="LS", source_id=LS, z_source="transient")
    return pd.DataFrame([{**row, **overrides}])


@pytest.fixture
def seen(monkeypatch):
    calls = []

    def build(name, z=None, z_err=None, host_ls_id=None, host_ps1_id=None, **kw):
        calls.append((z, z_err, host_ls_id, host_ps1_id))
        d = dossier.Dossier(name)
        if host_ls_id:
            d.put("host_ls_id", str(host_ls_id))
            d.put("host_ls_layer", "ls-dr10")
        if host_ps1_id:
            d.put("host_ps1_id", str(host_ps1_id))
        if z is None:
            d.put("host_logm_pz", 9., .21)
            d.put("host_logm_pz_grade", "weak")
            d.put("z_phot", .035)
            return d
        d.put("z", z)
        d.put("host_logm", 10.4, .11)
        d.put("host_logm_grade", "ok")
        d.put("host_logm_z_hel", z)
        d.put("host_logm_dl_mpc", 173.3)
        d.put("host_logm_distance_kind", "hubble")
        d.put("host_logm_photometry", "catalogues")
        return d
    monkeypatch.setattr(dossier, "build", build)
    return calls


def test_edited_csv_still_pins_both_surveys_and_separates_photoz(tmp_path, seen):
    data = pd.concat([frame(catalog=" ls ", z_source="Host_Zphot "),
                      frame(catalog="pS1 ", source_id=PS, z_source=" TRANSIENT "),
                      frame(kind=" Unseen ")])
    out = hostcard.candidate_masses(data, tmp_path)
    assert seen == [(None, None, int(LS), None), (.04, .002, None, int(PS))]
    assert out.logm_from.tolist() == ["photo-z", "z", ""]
    assert out.index.tolist() == [0, 0, 0]
    assert out.logm_ls_id.tolist() == [LS, "", ""]
    assert out.logm_ps1_id.tolist() == ["", PS, ""]
    assert out.logm_ls_layer.tolist() == ["ls-dr10", "", ""]
    np.testing.assert_allclose(out.logm_z, [.035, .04, np.nan])
    np.testing.assert_allclose(out.logm_dl_mpc, [np.nan, 173.3, np.nan])
    assert out.logm_distance_kind.tolist() == ["", "hubble", ""]
    assert out.logm_photometry.tolist() == ["", "catalogues", ""]
    assert data.z_source.iloc[0] == "Host_Zphot "


@pytest.mark.parametrize("source", [pd.NA, None, " ", "missing", "photometric", "host_zpht", "unconfirmed"])
def test_finite_z_with_lost_or_unknown_source_never_becomes_a_spectrum(tmp_path, seen, source):
    t = frame(z_source=source, zphot=.04)
    out = hostcard.candidate_masses(t, tmp_path)
    assert not seen
    assert out.logm.isna().all() and "redshift source" in out.logm_from.iat[0]


def test_lost_column_with_finite_photometric_estimate_needs_confirmation(tmp_path, seen):
    t = frame(zphot=.04).drop(columns="z_source")
    out = hostcard.candidate_masses(t, tmp_path)
    assert not seen and out.logm.isna().all()


def test_manual_z_without_redshift_columns_and_absent_z_are_still_supported(tmp_path, seen):
    t = frame().drop(columns="z_source")
    hostcard.candidate_masses(t, tmp_path)
    hostcard.candidate_masses(frame(z=np.nan, z_err=.3, z_source=pd.NA), tmp_path)
    assert seen == [(.04, .002, int(LS), None), (None, None, int(LS), None)]


@pytest.mark.parametrize("zspec", [.06, None, -99])
def test_host_spectrum_must_match_when_both_values_present(tmp_path, seen, zspec):
    out = hostcard.candidate_masses(frame(z_source="host_zspec", zspec=zspec), tmp_path)
    assert not seen and out.logm.isna().all()
    assert "spectrum" in out.logm_from.iat[0]


def test_explicit_transient_z_keeps_precedence_and_lost_id_blocks(tmp_path, seen):
    t = pd.concat([frame(zspec=.03, zspec_review="conflict", z_source="Transient "),
                   frame(catalog="ls", source_id=pd.NA)])
    out = hostcard.candidate_masses(t, tmp_path)
    assert seen == [(.04, .002, int(LS), None)]
    assert out.logm.iloc[0] == 10.4
    assert "missing LS identity" in out.logm_from.iloc[1]

def test_missing_source_column_cannot_release_a_held_spectrum(tmp_path, seen):
    c = frame(zspec=.04, zspec_review="discordant_spectra").drop(columns="z_source")
    out = hostcard.candidate_masses(c, tmp_path)
    assert not seen and "review" in out.logm_from.iat[0]


def test_non_numeric_redshift_still_raises(tmp_path, seen):
    with pytest.raises(ValueError, match="z = "):
        hostcard.candidate_masses(frame(z="bad-cell"), tmp_path)
    assert not seen


@pytest.mark.parametrize("column,value,reason", [
    ("host_ls_id", None, "identity"),
    ("host_requested_ls_id", str(int(LS) + 1), "identity"),
    ("host_logm_z_hel", .03, "redshift"),
    ("z", .03, "redshift"),
])
def test_conflicting_summary_is_never_used(monkeypatch, tmp_path, column, value, reason):
    m = dict(z=.04, host_requested_ls_id=LS, host_ls_id=LS, host_logm=10., host_logm_err=.1,
             host_logm_z_hel=.04, host_logm_photometry="catalogues", host_logm_grade="ok")
    m[column] = value
    monkeypatch.setattr(dossier, "run_list", lambda *a, **k: (1, 1, pd.DataFrame([m])))
    out = hostcard.candidate_masses(frame(), tmp_path)
    assert out.logm.isna().all() and reason in out.logm_from.iat[0]
    assert out.logm_ls_id.iat[0] == ""


def test_image_aperture_does_not_claim_a_catalogue_profile(monkeypatch, tmp_path):
    m = dict(z=.04, host_requested_ls_id=LS, host_logm=10., host_logm_err=.1,
             host_logm_z_hel=.04, host_logm_photometry="images", host_logm_grade="ok")
    monkeypatch.setattr(dossier, "run_list", lambda *a, **k: (1, 1, pd.DataFrame([m])))
    out = hostcard.candidate_masses(frame(), tmp_path)
    assert out.logm.iat[0] == 10.
    assert out.logm_photometry.iat[0] == "images"
    assert out.logm_ls_id.iat[0] == ""

def test_all_unseen_does_not_need_measurement_columns(tmp_path, seen):
    out = hostcard.candidate_masses(pd.DataFrame({"kind": ["unseen"]}), tmp_path)
    assert not seen and out.logm.isna().all()


@pytest.mark.parametrize("folded", [False, "False", 0, pd.NA])
def test_explicit_nonfolded_result_is_usable(monkeypatch, tmp_path, folded):
    m = dict(z=.04, host_ls_id=LS, host_folded=folded, host_logm=10., host_logm_err=.1,
             host_logm_z_hel=.04, host_logm_photometry="catalogues", host_logm_grade="ok")
    monkeypatch.setattr(dossier, "run_list", lambda *a, **k: (1, 1, pd.DataFrame([m])))
    out = hostcard.candidate_masses(frame(), tmp_path)
    assert out.logm.iat[0] == 10.


def test_wrong_photometric_profile_invalidates_mass(monkeypatch, tmp_path):
    m = dict(z_phot=.04, host_ls_id=LS, z_phot_ls_id=str(int(LS) + 1),
             host_logm_pz=10., host_logm_pz_err=.3, host_logm_pz_grade="ok")
    monkeypatch.setattr(dossier, "run_list", lambda *a, **k: (1, 1, pd.DataFrame([m])))
    out = hostcard.candidate_masses(frame(z_source="host_zphot"), tmp_path)
    assert out.logm.isna().all() and "LS identity" in out.logm_from.iat[0]

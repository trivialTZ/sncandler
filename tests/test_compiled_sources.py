"""Synthetic 2MRS rows and their native spectroscopy. No remote service."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H, query as Q, sky

RA, DEC = 37., -40.


def joined(code="F", error=32., *, repeat=None, glade=None, **extra):
    led = pd.DataFrame([dict(ra=RA, dec=DEC, PGC=71, logD25=1., logR25=0., PA=0.)])
    row = dict(ra=RA, dec=DEC, ID="00123570-1212312", cz=6000, n_cz=code, r_cz="2012example", e_cz=error)
    row.update(extra)
    mrs = pd.DataFrame([row] if repeat is None else [row, {**row, **repeat}])
    with patch.object(Q, "vizier", side_effect=[led, glade if glade is not None else pd.DataFrame(), mrs]) as service:
        result = Q.nearby_galaxies(RA, DEC)
    return result, service


def solve(rows, **kw):
    s = pd.DataFrame([dict(ra=RA, dec=DEC, type="EXP", shape_r=2., shape_e1=0., shape_e2=0., flux_r=9.)])
    return Q.decide_tables(RA+.0001, DEC, .02, dict(ls=s, leda=rows, **kw))


def test_compilation_keeps_exact_id_source_and_error():
    t, request = joined()
    last = request.call_args
    assert {"n_cz", "r_cz", "cz", "e_cz", "ID"} <= set(last.args[4])
    assert {"n_cz", "r_cz", "ID"} <= set(last.kwargs["id_columns"])
    row = t.iloc[0]
    assert row.z_src == "2MRS" and row.mrs_id == "00123570-1212312"
    assert row.mrs_code == "F" and row.mrs_ref == "2012example" and row.mrs_e_cz == 32
    assert row.z_err == pytest.approx(32 / sky.C_KMS)
    d = solve(t)
    assert d.host.zspec_src == "2MRS/F" and d.host.zspec == pytest.approx(6000 / sky.C_KMS)
    assert d.host.zspec_err == pytest.approx(32 / sky.C_KMS)
    assert H.candidate_table(d).zspec_err.iat[0] == pytest.approx(32 / sky.C_KMS)


@pytest.mark.parametrize("error", [0, -1, 999, 9999, np.nan, pd.NA, np.inf, "bad"])
def test_no_usable_error_does_not_remove_valid_measurement(error):
    t, _ = joined("N", error)
    assert np.isnan(t.z_err.iat[0])
    d = solve(t)
    assert d.host.zspec_src == "2MRS/N" and np.isnan(d.host.zspec_err)


def test_6df_compilation_cannot_bypass_a_native_quality_veto():
    six = pd.DataFrame([dict(ra=RA, dec=DEC, Target=1234, Nz=1, cz=6000, e_cz=45, f_cz=0, r_cz=126, q_cz=3)])
    t, _ = joined("6", 45.)
    assert t.z_kind.iat[0] == "review"
    assert t.z.iat[0] == pytest.approx(6000 / sky.C_KMS)
    assert t.mrs_code.iat[0] == "6"
    for rows in (t, t.assign(z_kind="spec", mrs_code=6.0)):
        d = solve(rows, sixdf=Q.sixdf_rows(six))
        assert np.isnan(d.host.zspec)
        assert d.host.zspec_src == "none"
        d = solve(rows, sixdf=Q.sixdf_rows(six.assign(q_cz=4)))
        assert d.host.zspec_src == "6dFGS" and d.host.zspec_err == pytest.approx(45 / sky.C_KMS)
    no_native = solve(t)
    assert np.isnan(no_native.host.zspec)
    assert any("2MRS/6" in lead and "review" in lead for lead in no_native.nearby_spectra)


def test_observed_uncertainty_takes_priority_over_a_stale_conversion():
    t, _ = joined("S", 24.)
    t["z_err"] = .12
    assert solve(t).host.zspec_err == pytest.approx(24./sky.C_KMS)
    assert t.z_err.iat[0] == .12
    repeated, _ = joined("S", 24., repeat={"e_cz": 90.})
    assert np.isfinite(repeated.z.iat[0]) and np.isnan(repeated.z_err.iat[0])


def test_unknown_origin_stays_in_the_inspection_table_only():
    t, _ = joined("?", 24.)
    assert t.z_kind.iat[0] == "review" and np.isnan(t.z_err.iat[0])
    assert np.isnan(solve(t).host.zspec)
    assert not H.SpecZ(t.assign(src="2MRS")).t.shape[0]
    assert np.isnan(H.SpecZ(t.assign(src="2MRS/6")).at(RA, DEC)[0])


def test_6df_compilation_does_not_overwrite_a_distance():
    g = pd.DataFrame([dict(ra=RA, dec=DEC, PGC=71, f_dL=2, zhelio=.019)])
    t, _ = joined("6", glade=g)
    assert (t.z_kind.iat[0], t.z_src.iat[0]) == ("distance", "GLADE+")
    assert np.isnan(t.z_err.iat[0]) and t.mrs_code.iat[0] == "6"
    assert t.mrs_cz.iat[0] == 6000


@pytest.mark.parametrize("code,excluded", [("N", "NEDLVS"), ("M", "NEDLVS"), ("S", "SDSS"), ("D", "2MRS")])
def test_compiled_origin_respects_excluded_sources(code, excluded):
    t, _ = joined(code)
    before = t.copy(deep=True)
    u, spec = H._nearby_spectra(RA, DEC, t, None, {excluded})
    assert spec is None and u.z.isna().all()
    pd.testing.assert_frame_equal(t, before)


def test_mixed_case_native_exclusion_works_in_the_nearby_table():
    s = Q.sixdf_rows(pd.DataFrame([dict(ra=RA, dec=DEC, Target=1, Nz=1, cz=6000, e_cz=45, f_cz=0, r_cz=126, q_cz=4)]))
    t = s.assign(a_arcsec=6., z_src="6dFGS", z_kind="spec")
    u, spec = H._nearby_spectra(RA, DEC, t, None, {"6dFGS"})
    assert spec is None and u.z.isna().all()


def test_two_origins_cannot_be_silently_resolved_by_input_order():
    a, _ = joined("F", repeat={"n_cz": "6"})
    b, _ = joined("6", repeat={"n_cz": "F"})
    assert a.z.isna().all() and b.z.isna().all()
    c, _ = joined("F", repeat={})
    assert c.z_kind.iat[0] == "spec" and c.mrs_code.iat[0] == "F"


def test_uncertain_profile_metadata_does_not_displace_a_valid_redshift():
    a, _ = joined("F", np.nan, repeat={})
    assert np.isfinite(a.z.iat[0]) and np.isnan(a.z_err.iat[0])
    b, _ = joined("S", repeat={"cz": 9000})
    assert b.z.isna().all()

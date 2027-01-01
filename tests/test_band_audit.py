"""SYNTHETIC. Hold out each flux without changing the distance, checks, or quality rules."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H


FAST = dict(n_sfh=120, n_draws=150, prior="flat", systematics=False, ml_check=False)


@pytest.fixture
def phot():
    t = pd.DataFrame(dict(
        band=["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1", "wise_w2"],
        flux=[650., 1250., 1730., 2160., 1690., 1030.],
        err_total=[33., 63., 87., 108., 85., 52.],
        status="ok", fit=True, source="synthetic", limit=np.nan,
    ))
    return H.Photometry(t, [], {}, dict(ra=162., dec=-2.))


def test_direct_distance_accepted_and_identical_to_explicit_leave_one_out(phot):
    got = H.check_bands(phot, .05, dl_mpc=97., pull_max=np.inf, **FAST)
    assert list(got) == ["band", "flux", "predicted", "pred_sd", "pull", "suspect"]
    ref, d = H.fit(phot, .05, dl_mpc=97., predict_bands=["wise_w1"], return_draws=True, **FAST)
    assert ref["distance_method"] == "supplied_dl"
    row = got[got.band.eq("wise_w1")].iloc[0]
    assert row.predicted == pytest.approx(d.flux_wise_w1.median(), rel=1.e-10)
    assert not got.suspect.any()
    with pytest.raises(ValueError, match="not both"):
        H.check_bands(phot, .05, .05, dl_mpc=100., **FAST)


@pytest.mark.parametrize("position, distance, method", [
    (True, {}, "cmb_from_position"), (False, {}, "heliocentric_fallback"),
    (True, {"z_cmb": .052}, "supplied_z_cmb"), (True, {"dl_mpc": 113.}, "supplied_dl"),
])
def test_audit_matches_each_direct_fit_and_keeps_original_diagnostics(phot, position, distance, method):
    if not position:
        phot.host = {}
    phot.checks["w1_minus_w2_vega"] = 1.1
    before = phot.to_json()
    baseline = H.fit(phot, .05, **distance, **FAST)
    got = H.check_bands(phot, .05, **distance, detailed=True, pull_max=np.inf, **FAST)
    assert len(got) == 6 and got.fitted.all()
    assert got.iteration.eq(1).all() and got.removed.eq("").all()
    for x in got.itertuples():
        out, d = H.fit(phot, .05, predict_bands=[x.band], return_draws=True, **distance, **FAST)
        assert x.source == "synthetic"
        assert x.n_bands == 5 and x.n_limits == 0
        assert x.bands == out["bands"] and x.band not in x.bands.split(",")
        assert x.distance_method == method and x.dl_mpc == pytest.approx(baseline["dl_mpc"])
        assert x.z_hel == .05 and np.isclose(x.z_cmb, baseline["z_cmb"], equal_nan=True)
        assert x.grade_logm == out["grade_logm"] and x.chi2_min == pytest.approx(out["chi2_min"])
        assert x.baseline_grade_logm == baseline["grade_logm"]
        assert x.baseline_chi2_min == pytest.approx(baseline["chi2_min"])
        assert "agn_w1w2" in x.baseline_flags.split("|")
        assert ("agn_w1w2" in x.flags.split("|")) == (not x.band.startswith("wise_"))
        assert (x.pred_p16, x.predicted, x.pred_p84) == pytest.approx(np.percentile(d["flux_" + x.band], [16, 50, 84]))
        assert x.pull == pytest.approx((x.flux - x.predicted) / np.hypot(x.err_total, x.pred_sd))
        if "bad" not in (x.grade_logm, x.baseline_grade_logm):
            assert x.logm_shift == pytest.approx(out["logm_p50"] - baseline["logm_p50"])
    assert phot.to_json() == before


def test_failed_photometry_stays_failed_even_when_refit_has_draws(phot):
    phot.checks = dict(method="bigphot", bad=True, flags=[dict(code="no_mw_dust", text="bad dust", level="bad")])
    a = H.check_bands(phot, .05, detailed=True, pull_max=np.inf, **FAST)
    assert a.grade_logm.eq("bad").all() and a.baseline_grade_logm.eq("bad").all()
    assert a["flags"].str.contains("bad_photometry").all()
    assert a.photometry_flags.eq("no_mw_dust").all()
    assert np.isfinite(a.pull).all() and a.logm_shift.isna().all()


def test_first_available_row_can_be_missing_or_rejected(phot):
    row = phot.table.iloc[[0]].assign(status="no_data", flux=np.nan)
    t = pd.concat([row, phot.table])
    a = H.check_bands(t, .05, .05, pull_max=np.inf, **FAST)
    assert a.flux.iloc[0] == 650. and np.isfinite(a.pull).all()


def test_conflicting_extra_rows_cannot_be_silently_picked(phot):
    row = phot.table.iloc[[0]].assign(band="ps1_i", fit=False)
    t = pd.concat([row, row.assign(flux=987.), phot.table])
    with pytest.raises(ValueError, match="duplicate.*ps1_i"):
        H.check_bands(t, .05, .05, **FAST)


def test_extra_checks_do_not_push_a_four_band_fit_below_four(phot):
    t = phot.table.iloc[:4].copy()
    t.loc[t.band.eq("decam_i"), "flux"] *= 3.
    t = pd.concat([t, t.iloc[[0]].assign(band="ps1_g", fit=False), t.iloc[[1]].assign(band="ps1_r", fit=False, flux=1.e6)])
    got = H.check_bands(t, .05, .05, **FAST).set_index("band")
    assert not got.loc["decam_i", "suspect"]
    assert got.loc["ps1_r", "suspect"]


def test_failed_fit_never_acquires_a_mass_through_iterative_clipping(phot):
    phot.table.loc[phot.table.band.eq("wise_w1"), "flux"] *= 5.
    first = H.fit(phot, .05, **FAST)
    got = H.check_bands(phot, .05, detailed=True, **FAST)
    assert first["grade_logm"] == "bad"
    assert got.baseline_grade_logm.eq("bad").all() and got.logm_shift.isna().all()
    assert got[got.iteration.eq(1) & got.suspect].band.tolist() == ["wise_w1"]
    later = got[got.iteration.eq(2)]
    assert len(later) == 5 and later.removed.eq("wise_w1").all()
    assert not later.bands.str.contains("wise_w1").any()
    assert H.fit(phot, .05, **FAST)["grade_logm"] == "bad"


def test_anchor_and_transfer_are_removed_together(phot):
    a = H.Measurement("decam_r", 1250., 12., "LS", "total", .85)
    c = H.sdss_measurements(dict(modelFlux_u=30., modelFluxIvar_u=.25, modelFlux_r=200., modelFluxIvar_r=1.), a)
    t, _ = H.combine([a] + c, .01)
    phot.table = pd.concat([t, phot.table[~phot.table.band.eq("decam_r")]], ignore_index=True)
    assert "unknown" in H.fit(phot, .05, **FAST)["aperture"].split(",")
    got = H.check_bands(phot, .05, detailed=True, pull_max=np.inf, colour_response=True, **FAST)
    r = got[got.band.eq("decam_r")].iloc[0]
    assert "sdss_u" in r.dependents.split(",") and "sdss_u" not in r.bands.split(",")
    assert "decam_r" in got[got.band.eq("sdss_u")].iloc[0].bands.split(",")


def test_insufficient_bands_have_failure_reason(phot):
    t = phot.table.iloc[:3]
    out = H.check_bands(t, .05, detailed=True, **FAST)
    assert len(out) == 3 and out.grade_logm.eq("bad").all() and out.n_bands.eq(2).all()
    assert out["flags"].str.contains("too_few_bands").all()
    assert out[["pull", "predicted", "logm_shift"]].isna().all().all()
    assert not out.suspect.any()


@pytest.mark.parametrize("bad", [-1., np.nan])
def test_invalid_pull_cut(phot, bad):
    with pytest.raises(ValueError, match="pull_max"):
        H.check_bands(phot, .05, pull_max=bad, **FAST)


@pytest.fixture
def wise():
    return pd.DataFrame(dict(band=["wise_w1", "wise_w2", "wise_w3", "wise_w4"],
                             flux=[100., 65., 280., 1200.], err_total=[2., 2., 7., 15.],
                             status="ok", fit=[True, True, False, False], limit=np.nan))


@pytest.mark.parametrize("i", range(4))
def test_ir_rejected_placeholder_does_not_mask_a_measured_band(wise, i):
    before = wise.iloc[[i]].assign(status="rejected")
    ref = H.ir_luminosity(wise, .03, .03)
    assert H.ir_luminosity(pd.concat([before, wise]), .03, .03) == ref
    assert H.ir_luminosity(pd.concat([wise, before]), .03, .03) == ref


@pytest.mark.parametrize("i", range(4))
def test_duplicate_wise_constraints_need_a_choice(wise, i):
    with pytest.raises(ValueError, match="duplicate.*wise_w" + str(i + 1)):
        H.ir_luminosity(pd.concat([wise, wise.iloc[[i]].assign(flux=5.)]), .05)


def test_ir_missing_status_does_not_fail_the_whole_fit(wise):
    wise["status"] = pd.array(["ok", "ok", "ok", pd.NA], dtype="string")
    out = H.ir_luminosity(wise, .05)
    assert out["mode"] == "measured" and out["band"] == "wise_w3"

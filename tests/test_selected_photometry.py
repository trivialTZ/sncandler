"""Rows after joining alternative archived measurements to one photometry table."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H


FAST = dict(n_sfh=48, n_draws=140, prior="flat", systematics=False, ir="off", ml_check=False, seed=13)
Z = .05


def data():
    vals = dict(decam_g=650., decam_r=1250., decam_i=1740., decam_z=2160., wise_w1=1690., wise_w2=1050.)
    return H.combine([H.Measurement(b, f, f/50., "test", "total", 1.) for b, f in vals.items()], .04)[0]


def fit(t, **kw):
    return H.fit(t, Z, Z, **dict(FAST, **kw))


def with_alternative(t, b="decam_g", disabled="False"):
    alt = t.loc[t.band.eq(b)].assign(fit=disabled, flux=1., source="inactive")
    return pd.concat([alt, t])  # repeated integer index


@pytest.mark.parametrize("disabled", [False, "False", 0, "0"])
def test_colour_mass_check_uses_selected_detections(disabled):
    t = data()
    ref = fit(t, ml_check=True)
    a = fit(with_alternative(t, disabled=disabled), ml_check=True)
    assert a["logm_p50"] == ref["logm_p50"]
    assert np.isfinite(ref["logm_colour"])
    assert a["logm_colour"] == ref["logm_colour"]
    assert a["grade_logm"] == ref["grade_logm"]


def test_colour_check_excludes_bands_explicitly_removed_from_fit():
    t = data()
    b = ["decam_r", "decam_i", "wise_w1", "wise_w2"]
    a = fit(t, bands=b, ml_check=True)
    assert np.isnan(a["logm_colour"])
    assert not any(f["code"] == "ml_colour" for f in a["flags"])


def sdss():
    anchor = H.Measurement("decam_r", 1250., 25., "test", "total", .83)
    raw = dict(modelFlux_g=111., modelFlux_r=200., modelFluxIvar_g=1., modelFluxIvar_r=1.)
    alt = H.sdss_measurements(raw, anchor, bands="g")[0]
    direct = H.Measurement("sdss_g", 620., 8., "test", "total")
    a = H.combine([anchor, direct], .04)[0]
    a = pd.concat([a, data().iloc[[2,3,4]]], ignore_index=True)
    b = H.combine([alt], .04)[0].assign(fit=False)
    return a, pd.concat([b, a])


@pytest.mark.parametrize("held", [(), ("wise_w1",), ("sdss_g",)])
def test_inactive_transferred_colour_cannot_replace_direct_response(held):
    t, both = sdss()
    opts = dict(colour_response=True, predict_bands=held, predictive_grid=True)
    ref = fit(t, **opts)
    for u in (both, pd.concat([t, both.iloc[:1]])):
        a = fit(u, **opts)
        assert not a["colour_response"]
        assert a["log_evidence"] == ref["log_evidence"]
        assert a["model_flux_best"] == ref["model_flux_best"]
        assert a.get("flux_prediction") == ref.get("flux_prediction")


@pytest.mark.parametrize("band", ["decam_g", "wise_w1"])
@pytest.mark.parametrize("supplied", [True, False])
def test_grid_forecast_uses_active_measurements_and_errors(band, supplied):
    t = data()
    c = pd.DataFrame(np.diag(t.err_total**2), index=t.band, columns=t.band) if supplied else None
    opts = dict(predict_bands=[band], predictive_grid=True, flux_cov=c)
    ref = fit(t, **opts)
    a = fit(with_alternative(t), **opts)
    assert a["flux_prediction"] == ref["flux_prediction"]
    assert a["flux_prediction"][band]["conditional_covariance"] == ("supplied" if supplied else "assembled")


@pytest.mark.parametrize("as_object", [False, True])
def test_pz_and_leave_one_out_preserve_the_choice(as_object):
    def prepare(t):
        return H.Photometry(t, [], {}, dict(ra=160., dec=-5.)) if as_object else t
    t = data()
    a, b = prepare(t), prepare(with_alternative(t))
    kw = dict(FAST, predict_bands="decam_g", predictive_grid=True, same_fluxes=False, discrete=True, z_cmb=[Z, Z+.01])
    ref = H.fit_pz(a, [Z, Z+.01], [1., 2.], **kw)
    got = H.fit_pz(b, [Z, Z+.01], [1., 2.], **kw)
    assert got["flux_prediction"] == ref["flux_prediction"]
    assert got["logm_p50"] == ref["logm_p50"]
    kw.pop("predict_bands")
    assert H.fit_pz(a, [Z, Z+.01], [1., 2.], **kw)["logm_p50"] == H.fit_pz(b, [Z, Z+.01], [1., 2.], **kw)["logm_p50"]


@pytest.mark.parametrize("grid", [True, False])
def test_leave_one_out_matches_table_without_alternative(grid):
    t = data()
    u = with_alternative(t)
    frozen = u.copy(deep=True)
    def check(table):
        return H.check_bands(table, Z, Z, detailed=True, predictive_grid=grid, pull_max=np.inf, **FAST)
    pd.testing.assert_frame_equal(check(t), check(u))
    pd.testing.assert_frame_equal(frozen, u)


def test_cannot_hide_two_active_rows_or_two_unresolved_extras():
    t = data()
    with pytest.raises(ValueError, match="duplicate.*decam_g"):
        fit(with_alternative(t, disabled=True))
    with pytest.raises(ValueError, match="duplicate.*decam_g"):
        fit(with_alternative(t), bands=t.band)
    v = with_alternative(t)
    v.loc[v.band == "decam_g", "fit"] = False
    with pytest.raises(ValueError, match="duplicate.*decam_g"):
        H.check_bands(v, Z, Z, extra="decam_g", **FAST)


def test_ir_auxiliary_rows_and_rejected_placeholders_remain_available():
    t = data()
    ir = H.combine([H.Measurement("wise_w3", 1100., 30., "test", "total", 1.)], .04)[0]
    assert not ir.fit.any()
    u = pd.concat([t, ir])
    ref = fit(u, ir="auto")
    assert ref["ir_band"] == "wise_w3"
    extra = ir.assign(status="rejected", flux=np.nan)
    a = fit(pd.concat([extra, with_alternative(u, b="wise_w1")]), ir="auto")
    assert a["ir_mode"] == ref["ir_mode"]
    assert a["log_lir_obs"] == ref["log_lir_obs"]
    assert a["logm_p50"] == ref["logm_p50"]


@pytest.mark.parametrize("response,forecast", [(True, False), (False, True), (True, True)])
def test_ambiguous_measured_prediction_is_not_a_choice(response, forecast):
    _, t = sdss()
    t["fit"] = True
    with pytest.raises(ValueError, match="duplicate.*sdss_g"):
        fit(t, predict_bands="sdss_g", colour_response=response, predictive_grid=forecast)


def test_selected_row_with_bad_data_does_not_reactivate_backup():
    t = with_alternative(data())
    t.loc[t.source.eq("test") & t.band.eq("decam_g"), "flux"] = np.nan
    a = fit(t, ml_check=True)
    assert "decam_g" not in a["flux_cov_order"]
    assert "dropped_nonfinite" in {v["code"] for v in a["flags"]}
    assert len(a["flux_cov_order"]) == 5


def test_forecast_for_one_auxiliary_measurement_behind_a_placeholder():
    t = data()
    t.loc[t.band.eq("decam_g"), "fit"] = False
    extra = t.iloc[[0]].assign(status="rejected", flux=np.nan)
    opts = dict(predict_bands="decam_g", predictive_grid=True)
    a = fit(pd.concat([extra, t]), **opts)
    ref = fit(t, **opts)
    assert a["flux_prediction"] == ref["flux_prediction"]

"""Synthetic end-to-end checks of the bounded stellar flux likelihood."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H


def phot(depth=450.):
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1", "decam_i"],
                             status=["ok"]*4+["limit"], fit=True, limit=[np.nan]*4+[depth],
                             flux=[650., 1250., 2160., 1690., np.nan], err_total=[33., 63., 108., 85., depth]))


FAST = dict(n_sfh=6, n_draws=300, systematics=False, ml_check=False, ir="off", prior="flat",
            spec=H.GridSpec(logz=(-.4, .1), av=(0., .5, 1.), log_tau=(-.5, .4), dlog_age=.35),
            thresholds=(9.6, 10., 10.4), threshold_method="grid")


def test_optional_check_does_not_change_sampler_and_grades():
    t = phot()
    a, u = H.fit(t, .05, .05, return_draws=True, **FAST)
    b, v = H.fit(t, .05, .05, return_draws=True, amplitude_bounds=(6., 13.), **FAST)
    pd.testing.assert_frame_equal(u, v)
    assert "amplitude_check" not in a
    for k in ("p_logm_above", "log_evidence", "grade", "flags", "chi2_min", "chi2_censored_min"):
        assert b[k] == a[k]
    check = b["amplitude_check"]
    assert check["n_models"] == 36 and check["n_limits"] == 1
    assert check["status"] == "finite"
    other = H.fit(phot(250.), .05, .05, seed=86, amplitude_bounds=(6., 13.), **FAST)
    for key in ("linear", "log"):
        assert check[key]["measured"] == other["amplitude_check"][key]["measured"]
        assert check[key]["log_p_limits"] > other["amplitude_check"][key]["log_p_limits"]
        assert set(check[key]["joint"]["p_above"]) == set(FAST["thresholds"])
        assert np.all(np.diff(list(check[key]["joint"]["p_above"].values())) <= 0.)


def test_components_never_inherit_one_anothers_mass_likelihood(monkeypatch):
    t = phot()
    def fit(share):
        monkeypatch.setattr(H, "_red_light", lambda *args: share)
        return H.fit(t, .05, .05, amplitude_bounds=(6., 13.), flux_confidence=.95, **dict(FAST, prior="auto"))
    a, b = fit(.22), fit(.81)
    c = a["amplitude_check"]
    assert c["status"] == "separate_grids" and c == b["amplitude_check"]
    assert c["flat"]["n_models"] != c["optical"]["n_models"]
    assert set(c["flat"]["log"]["joint"]["p_above"]) == set(FAST["thresholds"])
    t.loc[t.status.eq("ok"), "flux"] = -123.
    neg = fit(.5)
    assert neg["grade_logm"] == "bad" and "p_logm_above" not in neg
    assert neg["amplitude_check"]["status"] == "separate_grids"
    assert neg["amplitude_check"]["flat"]["status"] == "finite"


def test_bad_fit_and_missing_input_never_promoted():
    t = phot()
    t.loc[t.status.eq("ok"), "flux"] = -100.
    result = H.fit(t, .05, .05, amplitude_bounds=(7., 11.), **FAST)
    assert result["grade_logm"] == "bad" and "logm_p50" not in result
    assert result["amplitude_check"]["n_limits"] == 1
    assert result["amplitude_check"]["status"] == "finite"
    a = H.fit(t.iloc[:2], .05, .05, amplitude_bounds=(7., 11.), **FAST)
    assert a["amplitude_check"]["status"] == "unavailable"


def test_independent_prior_and_fixed_distance():
    t = phot()
    tag = dict(FAST, amplitude_bounds=(6., 13.), predict_bands="decam_i")
    a = H.fit(t, .05, .05, **tag)
    other = dict(tag, spec=H.GridSpec(logz=(-.4, .1), av=(0., .5, 1.), av_scale="mass", z_prior="flat"))
    b = H.fit(t, .05, .05, mass_norm_logsd=.4, **other)
    assert a["amplitude_check"] == b["amplitude_check"]
    assert a["amplitude_check"]["n_limits"] == 0
    with pytest.raises(ValueError, match="amplitude_bounds"):
        H.fit_pz(t, [.01, .05], [.1, .9], same_fluxes=True, **tag)

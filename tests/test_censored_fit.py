"""SYNTHETIC non-detections constrain fit quality even with mutually consistent detections."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from sncandler import hostsed as H


def project(models, obs, slopes, errors, n=3.):
    ff = np.sum(models**2, axis=1).reshape(2, -1)
    return H._censored_chi2(ff, (models @ obs).reshape(ff.shape), float(obs @ obs), slopes, errors, n)


@pytest.mark.parametrize("nlim", [1, 2, 4, 9])
@pytest.mark.parametrize("nsig", [1.5, 3., 5.])
def test_piecewise_projection_matches_scalar_search(nlim, nsig):
    rng = np.random.default_rng(202678+nlim)
    n = 20
    models = rng.normal(size=(n, 5))
    obs = np.array([1., 4., -1., 3., 8.])
    # Include negative model responses, missing sensitivity and ties.
    models[0] = 0.
    slopes = rng.normal(2., 3., (nlim, n))
    slopes[0, :3] = 0.
    err = np.linspace(.6, 1.4, nlim)
    if nlim>2:
        slopes[-1] = slopes[-2] * err[-1] / err[-2]
    expected = np.inf
    for j in range(n):
        def fun(a):
            return np.sum((obs - a * models[j])**2) + np.sum(np.maximum(0., a * slopes[:, j]/err - nsig)**2)
        opt = minimize_scalar(fun, method="bounded", bounds=(0., 1.e3), options={"xatol": 1.e-12})
        expected = min(expected, opt.fun, fun(0.))
    got = project(models, obs, slopes, err, nsig)
    assert got == pytest.approx(expected, abs=1.e-9)
    scale = np.logspace(-110, 110, n)
    adj = project(models * scale[:, None], obs, (slopes * scale)[::-1], err[::-1], nsig)
    assert adj == pytest.approx(got, abs=1.e-9)


def test_signed_and_extreme_models():
    a = np.array([[1.], [1.]])
    np.testing.assert_allclose(project(a, np.array([-2.]), np.ones((2,2)), np.ones(2)), 4.)
    assert project(a, np.array([10.]), np.full((1,2),1.e190), [1.e-160]) == pytest.approx(100.)
    assert project(a, np.array([10.]), np.full((1,2),1.e-190), [1.e160]) == pytest.approx(0.)
    assert project(a, np.array([10.]), np.ones((1,2)), [1.]) == pytest.approx(24.5)
    assert project(a, np.array([10.]), np.array([[1., 0.]]), [1.]) == pytest.approx(0.)


def test_nonfinite_template_does_not_induce_rejection():
    a = np.array([[1.], [1.]])
    assert project(a, np.array([10.]), np.array([[1., np.nan]]), [1.]) is None


def photo(limit=None):
    t = pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1"], flux=[650., 1250., 2160., 1690.],
                          err_total=[33., 63., 108., 85.], fit=True, status="ok", limit=np.nan))
    if limit is not None:
        t.loc[len(t)] = dict(band="decam_i", flux=np.nan, err_total=limit, fit=True, status="limit", limit=limit)
    return t


FAST = dict(prior="flat", ml_check=False, ir="off", n_sfh=100, n_draws=300, systematics=False)


def test_impossible_upper_limit_marks_mass_bad_even_if_detections_fit():
    out = H.fit(photo(10.), .05, .05, **FAST)
    assert out["chi2_min"] < .1 and out["chi2_p"] > .9
    assert out["grade_logm"] == "bad"
    assert set(out["grade"].values()) == {"bad"}
    assert any(f["code"] == "limits_inconsistent" and f["level"] == "bad" for f in out["flags"])
    assert out["chi2_censored_min"] > 100.
    assert out["chi2_censored_p_bound"] == pytest.approx(chi2.sf(out["chi2_censored_min"], 5), rel=1.e-11, abs=0.)
    assert out["limit_excess_best"]["decam_i"] == pytest.approx(out["model_flux_best"]["decam_i"]/10. - 3.)
    assert out["limit_excess_best"]["decam_i"] > 5.


def test_loose_limit_and_withheld_band_leave_ordinary_chi_square_intact():
    ref = H.fit(photo(), .05, .05, **FAST)
    out = H.fit(photo(1.e6), .05, .05, **FAST)
    assert out["chi2_censored_min"] == pytest.approx(ref["chi2_min"], abs=1.e-10)
    assert out["grade"] == ref["grade"]
    assert out["limit_excess_best"]["decam_i"] == 0.
    assert out["chi2_censored_p_bound"] == pytest.approx(chi2.sf(ref["chi2_min"], 5))
    withheld = H.fit(photo(10.), .05, .05, predict_bands=["decam_i"], **FAST)
    assert withheld["log_evidence"] == pytest.approx(ref["log_evidence"])
    assert withheld["grade"] == ref["grade"]
    for row in (ref, withheld):
        assert "chi2_censored_min" not in row and "limit_excess_best" not in row


def test_projection_recomputed_with_sigma_convention_and_dust_prior(monkeypatch):
    monkeypatch.setattr(H, "_red_light", lambda *a: .45)
    args = {**FAST, "prior": "auto"}
    o = H.fit(photo(200.), .05, .05, n_sigma_limit=2., **args)
    q = H.fit(photo(200.), .05, .05, n_sigma_limit=5., **args)
    assert o["prior"] == "mixed"
    assert o["chi2_censored_min"] > q["chi2_censored_min"]
    values = {k: v["chi2_censored_min"] for k, v in o["prior_components"].items()}
    assert set(values) == {"flat", "optical"}
    assert o["chi2_censored_min"] == values[o["chi2_censored_prior"]] == min(values.values())
    assert o["limit_excess_best"]["decam_i"] == pytest.approx(o["model_flux_best"]["decam_i"]/200. - 2.)

def test_fit_note_reports_the_distinct_joint_fit_and_diagnostic_refits():
    from sncandler import hostcard
    table = photo(10.)
    out = H.fit(table, .05, .05, **FAST)
    summary = hostcard._fit_note(out)
    assert "4 bands" in summary and "1 limit" in summary
    assert "chi2 0.0" in summary and f"{out['chi2_censored_min']:.1f}" in summary
    assert "1 limit" not in hostcard._fit_note(H.fit(photo(), .05, .05, **FAST))
    pulls = H.check_bands(table, .05, .05, detailed=True, pull_max=np.inf, **FAST)
    assert len(pulls) == 4
    np.testing.assert_allclose(pulls.baseline_chi2_censored_min, out["chi2_censored_min"])
    assert (pulls.chi2_censored_min >= pulls.chi2_min).all()
    assert (pulls.chi2_censored_p_bound <= 1.).all()

def test_loose_depth_never_blamed_for_a_bad_measured_colour():
    t = photo(1.e6)
    t.loc[1, "flux"] = 1670.
    o = H.fit(t, .05, .05, **FAST)
    assert H.CHI2_BAD <= o["chi2_p"] < H.CHI2_CHECK
    assert o["chi2_censored_p_bound"] < H.CHI2_CHECK
    codes = {f["code"] for f in o["flags"]}
    assert "chi2_high" in codes and "limits_inconsistent" not in codes
    assert o["chi2_censored_delta"] == pytest.approx(0., abs=1.e-9)


def test_tighter_limit_can_still_escalate_a_measured_colour_warning():
    t = photo(15.)
    t.loc[1, "flux"] = 1670.
    o = H.fit(t, .05, .05, **FAST)
    assert H.CHI2_BAD <= o["chi2_p"] < H.CHI2_CHECK
    assert o["chi2_censored_p_bound"] < H.CHI2_BAD
    assert o["grade_logm"] == "bad"
    assert "limits_inconsistent" in {f["code"] for f in o["flags"]}
    assert o["chi2_censored_delta"] > 100.
    assert o["chi2_censored_delta"] == o["chi2_censored_min"] - o["chi2_min"]
    pulls = H.check_bands(t, .05, .05, detailed=True, pull_max=np.inf, **FAST)
    np.testing.assert_allclose(pulls.baseline_chi2_censored_delta, o["chi2_censored_delta"])
    np.testing.assert_allclose(pulls.chi2_censored_delta, pulls.chi2_censored_min - pulls.chi2_min)


def test_prior_mixture_increment_compares_both_unions(monkeypatch):
    monkeypatch.setattr(H, "_red_light", lambda *a: .45)
    out = H.fit(photo(200.), .05, .05, n_sigma_limit=2., **dict(FAST, prior="auto"))
    values = list(out["prior_components"].values())
    assert len(values) == 2
    for o in [*values, out]:
        assert o["chi2_censored_delta"] == o["chi2_censored_min"] - o["chi2_min"]
    assert out["chi2_censored_delta"] == min(v["chi2_censored_min"] for v in values) - min(v["chi2_min"] for v in values)

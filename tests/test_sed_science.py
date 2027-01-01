"""SYNTHETIC photometry.  The fits use cached stellar templates only."""

import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H


@pytest.fixture
def photometry():
    """SYNTHETIC microJy. W3 constrains dust emission through the W1 correction."""
    return pd.DataFrame(dict(
        band=["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1", "wise_w2", "wise_w3"],
        flux=[650., 1250., 1730., 2160., 1690., 1030., 5070.],
        err_total=[33., 63., 87., 108., 85., 52., 254.],
        fit=[True] * 6 + [False], limit=np.nan, status="ok",
    ))


FAST = dict(systematics=False, ml_check=False, n_sfh=120, n_draws=100)


def transferred_photometry(scale=1., bands="ug"):
    anchor = H.Measurement("decam_r", 100. * scale, 10. * scale, "LS", "total", .85)
    row = dict(modelFlux_u=-2., modelFluxIvar_u=1., modelFlux_g=14., modelFluxIvar_g=4.,
               modelFlux_r=20., modelFluxIvar_r=.25)
    other = [H.Measurement(b, f, 4., "LS", "total") for b, f in
             [("decam_g", 70.), ("decam_z", 150.), ("wise_w1", 115.), ("wise_w2", 75.)]]
    t, log = H.combine([anchor] + H.sdss_measurements(row, anchor, bands=bands) + other, .04)
    return H.Photometry.from_json(H.Photometry(t, log, {}, {}).to_json())


def test_transfer_covariance_preserves_negative_flux_and_shared_denominator():
    p = transferred_photometry()
    det = p.table
    u, g, r = (float(det.set_index("band").flux[k]) for k in ("sdss_u", "sdss_g", "decam_r"))
    # Independent input errors in the r total, u and g fluxes, and the SDSS model r.
    # d(u_total)/d(r_total) and d(u_total)/d(r_model) have opposite signs.
    J = np.array([[r, 0.], [u, -u], [g, -g]])
    direct = J @ np.diag([.1**2, (2./20.)**2]) @ J.T
    C = np.diag(det.err_total.to_numpy() ** 2)
    C[:3, :3] += direct - np.diag(np.diag(direct))
    assert C[0, 1] < 0 and C[1, 2] < 0
    np.testing.assert_allclose(H.flux_covariance(det), C, rtol=1.e-12)
    np.testing.assert_allclose(H.flux_covariance(det.iloc[::-1]), C[::-1, ::-1], rtol=1.e-12)
    # Old serialised photometry held only the anchor name. It suffices for a single transferred colour.
    old = det.iloc[:2].copy()
    old.loc[1, "flags"] = '{"anchor": "decam_r"}'
    np.testing.assert_allclose(H.flux_covariance(old), C[:2, :2])


def test_one_colour_cannot_be_its_own_anchor():
    p = transferred_photometry(bands="ur")
    r = p.table.set_index("band").loc["sdss_r"]
    assert r.status == "rejected" and not r.fit


def test_transferred_colour_likelihood_matches_direct_gls():
    p = transferred_photometry()
    spec = H.GridSpec(logz=(0.,), av=(.4,))
    fit = H.fit(p, .05, .05, spec=spec, n_sfh=1, n_draws=20, ir="off", ml_check=False, systematics=False)
    assert fit["flux_cov_order"] == p.table.band.tolist()
    C = H.flux_covariance(p.table)
    np.testing.assert_allclose(fit["flux_cov"], C)
    model = np.array([fit["model_flux_best"][b] for b in p.table.band])
    residual = p.table.flux.to_numpy() - model
    assert fit["chi2_min"] == pytest.approx(residual @ np.linalg.solve(C, residual), abs=1.e-10)
    assert model @ np.linalg.solve(C, residual) == pytest.approx(0., abs=1.e-9)


def test_leave_anchor_out_also_holds_out_derived_photometry_and_checks():
    def fit(scale):
        p = transferred_photometry(scale)
        p.checks["r_tractor_minus_ps1_kron_mag"] = 2.5 * np.log10(scale)
        return H.fit(p, .05, .05, predict_bands="decam_r", **FAST)

    a, b = fit(1.), fit(10.)
    assert a["bands"] == "decam_g,decam_z,wise_w1,wise_w2"
    assert a["grade"] == b["grade"]
    assert a["model_flux_best"] == pytest.approx(b["model_flux_best"], rel=1.e-10)
    assert not any(s["code"] == "aperture_mismatch" for s in b["flags"])


def test_withheld_infrared_band_cannot_set_an_agn_grade(photometry):
    phot = H.Photometry(photometry, [], {"w1_minus_w2_vega": 1.5}, {})
    out = H.fit(phot, .05, .05, predict_bands="wise_w2", **FAST)
    assert not any(s["code"] == "agn_w1w2" for s in out["flags"])


def test_held_out_w1_cannot_change_its_own_prediction_through_the_infrared(photometry):
    def predict():
        checks = H.check_bands(photometry, 0.05, 0.05, pull_max=np.inf, **FAST)
        return checks.set_index("band").loc["wise_w1", "predicted"]

    expected = predict()
    photometry.loc[photometry.band == "wise_w1", "flux"] *= 10
    assert predict() == pytest.approx(expected, rel=1e-10)


def test_rejected_w1_cannot_reenter_through_the_infrared(photometry):
    ref = H.fit(photometry[photometry.band != "wise_w1"], 0.05, 0.05, **FAST)
    photometry.loc[photometry.band == "wise_w1", "err_total"] = np.nan
    result = H.fit(photometry, 0.05, 0.05, **FAST)
    assert result["ir_mode"] == "off"
    assert result["log_evidence"] == pytest.approx(ref["log_evidence"])


def test_photometry_failure_propagates_to_grades(photometry):
    flags = [dict(code="no_mw_dust", text="Milky Way correction unavailable", level="bad")]
    phot = H.Photometry(photometry, [], dict(method="bigphot", bad=True, flags=flags), {})
    result = H.fit(phot, 0.05, 0.05, **FAST)
    assert set(result["grade"].values()) == {"bad"}
    assert any(f["level"] == "bad" for f in result["flags"])


@pytest.mark.parametrize("flux", [-5., 5.])
def test_uv_forced_flux_is_fitted_but_does_not_count_as_a_detection(photometry, flux):
    uv = pd.DataFrame(dict(band=["galex_nuv"], flux=flux, err_total=10., fit=True, limit=np.nan, status="ok", detected=False))
    table = pd.concat([photometry.assign(detected=True), uv], ignore_index=True)
    result, draws = H.fit(table, 0.05, 0.05, return_draws=True, **FAST)
    assert result["dust"] == "calzetti"
    assert "flux_galex_nuv" in draws


@pytest.mark.parametrize("options", [
    dict(dust="smc"),
    dict(spec=H.GridSpec(z_prior="unknown")),
    dict(balmer="drpo", indices={"Hb": (1.0, 0.2)}),
    dict(ir=dict(mode="uppr", log_lir=10., err=0.2)),
])
def test_unknown_model_option_never_silently_selects_a_different_model(photometry, options):
    with pytest.raises(ValueError):
        H.fit(photometry, 0.05, 0.05, **FAST, **options)


def test_signed_target_needs_a_positive_total_for_colour_transfer():
    assert H.colour_transfer_total(-1., 2., 8., 0.1, 0.1, 0.1)[0] == -4.
    for total in (0., -8.):
        assert np.isnan(H.colour_transfer_total(-1., 2., total, 0.1, 0.1, 0.1)).all()


def test_incomplete_filter_coverage_cannot_constrain_the_stellar_fit(photometry):
    # At z=0.8 only part of GALEX FUV remains above the model's 912 A cutoff.
    uv = pd.DataFrame(dict(band=["galex_fuv"], flux=20., err_total=1., fit=True, limit=np.nan, status="ok"))
    table = pd.concat([photometry, uv], ignore_index=True)
    result = H.fit(table, 0.8, 0.8, **FAST)
    ref = H.fit(photometry, 0.8, 0.8, **FAST)
    assert result["n_bands"] == ref["n_bands"]
    assert result["log_evidence"] == pytest.approx(ref["log_evidence"])
    assert any("galex_fuv" in f["text"] for f in result["flags"])
    checks = H.check_bands(table, 0.8, 0.8, pull_max=np.inf, **FAST)
    assert "galex_fuv" not in set(checks.band)
    assert np.isfinite(checks.pull).all()
    with pytest.raises(ValueError, match="galex_fuv"):
        H.grid().band_matrix(["galex_fuv"], 1.0)
    with pytest.raises(ValueError, match="wise_w3"):
        H.grid().band_matrix(["wise_w3"], 1.2)


def test_predicting_a_band_does_not_add_a_measurement(photometry):
    # Keep a distinct censored measurement. The withheld band must not enter its likelihood either.
    uv = pd.DataFrame(dict(band=["galex_nuv"], flux=np.nan, err_total=15., fit=True, limit=15., status="limit"))
    table = pd.concat([photometry, uv], ignore_index=True)
    ref, ref_draws = H.fit(table[table.band != "wise_w1"], 0.05, 0.05, return_draws=True, **FAST)
    result, draws = H.fit(table, 0.05, 0.05, predict_bands=["wise_w1"], return_draws=True, **FAST)
    assert "wise_w1" not in result["bands"]
    assert result["n_limits"] == 1
    assert result["ir_mode"] == "off"
    for key in ("n_bands", "chi2_min", "chi2_p", "log_evidence", "logm_p50"):
        assert result[key] == pytest.approx(ref[key])
    assert np.isfinite(draws.flux_wise_w1).all()
    np.testing.assert_allclose(draws.logm, ref_draws.logm)


def test_three_copies_of_one_band_are_not_three_bands(photometry):
    with pytest.raises(ValueError, match="duplicate"):
        H.fit(photometry.iloc[[0, 0, 0]], 0.05, 0.05, **FAST)


def test_detections_need_no_limit_column_and_false_does_not_select_a_band(photometry):
    expected = H.fit(photometry, 0.05, 0.05, **FAST)
    table = photometry.drop(columns="limit").astype({"fit": str})
    result = H.fit(table, 0.05, 0.05, **FAST)
    assert result["log_evidence"] == pytest.approx(expected["log_evidence"])


@pytest.mark.parametrize("z", [None, np.inf, np.nan])
def test_invalid_redshift_is_reported_before_filter_selection(photometry, z):
    result = H.fit(photometry, z, **FAST)
    assert result["flags"][0]["code"] == "no_redshift"
    assert set(result["grade"].values()) == {"bad"}


def test_w3_k_correction_domain_depends_on_wavelength_redshift(photometry):
    assert H.ir_luminosity(photometry, z_hel=0.199, z_cmb=0.201)["mode"] == "measured"
    assert H.ir_luminosity(photometry, z_hel=0.201, z_cmb=0.199)["mode"] == "off"


def test_mgfe_error_follows_a_pixel_shared_by_both_iron_indices():
    wave = np.arange(5100., 5380.)
    flux = 1. - 0.2 * sum(np.exp(-0.5 * ((wave - c) / 4.)**2) for c in (5175., 5265., 5330.))
    shared = wave == 5310.
    var = np.full_like(wave, 1e-16)
    var[shared] = 0.04**2

    def index(offset):
        return H.spectral_indices(wave, flux + offset * shared, var)["MgFe"]

    h = 1e-6
    sigma = 0.04 * abs(index(h)[0] - index(-h)[0]) / (2 * h)
    assert index(0)[1] == pytest.approx(sigma, rel=1e-6)
    assert np.isnan(H.mgfe_prime(-1., -1., -1.)).all()


def test_explicit_ssp_grid_does_not_require_a_second_default_grid(photometry, monkeypatch):
    grid = H.grid()

    def unexpected_grid():
        pytest.fail("attempted to open a default grid despite an explicit SSP grid")

    monkeypatch.setattr(H, "grid", unexpected_grid)
    result = H.fit(photometry, 0.05, 0.05, g=grid, n_sfh=123, n_draws=100, systematics=False, ml_check=False)
    assert np.isfinite(result["logm_p50"])


def test_population_prior_is_not_credited_as_information_from_red_bands(photometry):
    # With only i, z, W1 and W2 most of the age constraint comes from the population prior.
    result = H.fit(photometry.iloc[2:6], 0.05, 0.05, prior="population", z_prior_logm=11.5, n_sfh=250, n_draws=300,
                   systematics=False, ml_check=False)
    assert result["grade_log_sfr"] == "weak"
    assert result["grade_log_age_lw"] == "weak"


def test_small_grid_does_not_turn_strongly_excluded_models_into_equal_draws(photometry):
    z = 0.05
    table = photometry.iloc[:6].copy()
    masses = H.continuity_draws(round(float(H.age_universe_gyr(z)), 2), 1)[0][0]
    table["flux"] = H.model_photometry(table.band, z, z, masses * 1e10, 0., 0.)[0][0]
    table["err_total"] = 0.05 * table.flux
    spec = H.GridSpec(logz=(0.,), av=(0., 2.))
    result, draws = H.fit(table, z, z, spec=spec, n_sfh=1, n_draws=100, ml_check=False, systematics=False, return_draws=True)
    assert result["ess"] == pytest.approx(1.)
    assert any(f["code"] == "few_models" for f in result["flags"])
    assert (draws.av == 0.).all()


def test_one_velocity_dispersion_error_is_shared_by_all_indices(photometry, monkeypatch):
    class SyntheticIndices:
        def composite(self, m, logz, sigma):
            x = (sigma - 150.) / 75.
            return {"Hb": np.full(len(m), 3. + 0.3 * x), "HdA": np.full(len(m), 4. - 0.45 * x)}

    monkeypatch.setattr(H, "index_grid", SyntheticIndices)
    indices = {"Hb": (3.2, 0.3), "HdA": (4.5, 0.3)}
    ref = H.fit(photometry, 0.05, 0.05, **FAST)
    result = H.fit(photometry, 0.05, 0.05, indices=indices, **FAST)
    noise = np.diag([0.3**2 + H.INDEX_FLOOR[k]**2 for k in indices])
    slope = np.array([0.3, -0.45])
    cov = noise + np.outer(slope, slope)
    residual = np.array([0.2, 0.5])
    expected = -0.5 * (residual @ np.linalg.solve(cov, residual) + np.log(np.linalg.det(cov) / np.linalg.det(noise)))
    assert result["log_evidence"] - ref["log_evidence"] == pytest.approx(expected)


def test_birth_clouds_attenuate_emission_and_young_continuum_consistently(photometry, monkeypatch):
    """SYNTHETIC mixture with one young and one old burst. Hb occupies a single model pixel."""
    g = H.grid()
    mass = np.zeros((1, g.age.size))
    mass[0, [0, -2]] = .001, .999
    monkeypatch.setattr(H, "continuity_draws", lambda *a, **kw: (mass, mass[:, 0], mass @ g.age / 1.e9, None))
    ref = g.line_ew(mass, 0.)
    px = np.flatnonzero((g.lam > 4845) & (g.lam < 4885))
    assert px.size == 1
    for eta in (1., 2., .5):
        spec = H.GridSpec(logz=(0.,), av=(1.,), eta=eta)
        fit, draws = H.fit(photometry, .05, .05, spec=spec, n_sfh=1, n_draws=4, ir="off",
                           ml_check=False, systematics=False, return_draws=True)
        extra = 10 ** (-.4 * (eta - 1.) * g.kcal[px[0]])
        expected = g.line_ew(mass * np.where(g.age < 1.e7, extra, 1.), 0.)
        np.testing.assert_allclose(draws.ew_hb, expected["hb"][0], rtol=1.e-12)
        if eta == 1.:
            assert fit["ew_ha_nii_p50"] == pytest.approx(ref["ha_nii"][0])
        else:
            assert (fit["ew_ha_nii_p50"] - ref["ha_nii"][0]) * (eta - 1.) < 0.
        assert fit["eta"] == eta


def test_birth_clouds_change_stellar_index_mixtures(photometry, monkeypatch):
    """SYNTHETIC. One grid point isolates the attenuation used by the index likelihood."""
    g, ig = H.grid(), H.index_grid()
    mass = np.zeros((1, g.age.size))
    mass[0, [0, -2]] = .001, .999
    monkeypatch.setattr(H, "continuity_draws", lambda *a, **kw: (mass, mass[:, 0], mass @ g.age / 1.e9, None))
    spec = H.GridSpec(logz=(0.,), av=(1.2,), eta=2.)
    idx = {"Hb": (3.2, .3), "Dn4000": (1.3, .05)}
    kw = dict(spec=spec, n_sfh=1, n_draws=4, ir="off", ml_check=False, systematics=False)
    f = H.fit(photometry, .05, .05, **kw, indices=idx, sigma_kms=150.)
    no_idx = H.fit(photometry, .05, .05, **kw)

    def redden(wave):
        av = 1.2 * np.where(g.age < 1.e7, 2., 1.)
        return mass * 10 ** (-.4 * av * np.interp(wave, g.lam, g.kcal))

    q = ig.at(0., 150.)
    dn = (redden(4050.) @ q["dn_r"]) / (redden(3900.) @ q["dn_b"])
    hb = ig.composite(redden(np.mean(ig.bands["Hb"][0])), 0., 150.)["Hb"]
    ref = {"Hb": hb[0], "Dn4000": dn[0]}
    assert f["index_model_best"] == pytest.approx(ref, rel=1.e-12)
    dlog = -.5 * sum((x - ref[name])**2 / (s**2 + H.INDEX_FLOOR[name]**2) for name, (x, s) in idx.items())
    assert f["log_evidence"] - no_idx["log_evidence"] == pytest.approx(dlog)


@pytest.mark.parametrize(("kwargs", "field"), [
    ({"n_draws": 0}, "n_draws"), ({"n_sfh": 0}, "n_sfh"), ({"n_sigma_limit": -1}, "n_sigma_limit"),
    ({"spec": H.GridSpec(eta=-.2)}, "eta"), ({"spec": H.GridSpec(eta=np.nan)}, "eta"),
    ({"spec": H.GridSpec(av=(-.1,))}, "av"), ({"spec": H.GridSpec(logz=())}, "logz"),
    ({"spec": H.GridSpec(logz=(np.nan,))}, "logz"), ({"spec": H.GridSpec(dust="kc13", delta=())}, "delta"),
    ({"family": "delayed", "spec": H.GridSpec(dlog_age=0.)}, "dlog_age"),
    ({"family": "delayed", "spec": H.GridSpec(min_age_gyr=20.)}, "min_age_gyr"),
])
def test_invalid_stellar_fit_grid(photometry, kwargs, field):
    with pytest.raises(ValueError, match=field):
        H.fit(photometry, .05, .05, **{**FAST, **kwargs})

def _independent_nodes(t, z, **kwargs):
    return H.fit_pz(t, z, np.ones(len(z)), same_fluxes=False, discrete=True, z_cmb=z, **{**FAST, "step": 0., **kwargs})


def test_ir_evidence_has_the_same_support_across_redshifts(photometry):
    z = [.199999, .200001]
    base = _independent_nodes(photometry, z, ir="off")
    a = _independent_nodes(photometry, z)
    np.testing.assert_allclose(a["z_weights"], base["z_weights"], rtol=1.e-10)
    assert a["ir_mode"] == "off" and a["ir_band"] == ""
    assert any(f["code"] == "pz_ir_common" for f in a["flags"])
    assert not any(f["code"] == "pz_ir_common" for f in base["flags"])
    assert a["logm_p50"] == base["logm_p50"]


def test_common_w4_survives_a_change_of_preferred_ir_band(photometry):
    z = [.199, .201]
    w4 = photometry.iloc[[-1]].assign(band="wise_w4", flux=6100., err_total=500.)
    t = pd.concat([photometry, w4], ignore_index=True)
    assert [H.ir_luminosity(t, x, x)["band"] for x in z] == ["wise_w3", "wise_w4"]
    independent = _independent_nodes(t, z)
    expected = []
    for x in z:
        c = next(v for v in H.ir_luminosity(t, x, x)["candidates"] if v["band"] == "wise_w4")
        expected.append(H.fit(t, x, x, ir=c, **FAST)["log_evidence"])
    expected = np.array(expected)
    np.testing.assert_allclose(independent["z_weights"], np.exp(expected - np.logaddexp.reduce(expected)), rtol=1.e-8)
    assert independent["ir_band"] == "wise_w4" and independent["ir_mode"] == "measured"
    assert "pz_ir_common" in [w["code"] for w in independent["flags"]]
    forced = _independent_nodes(t, z, ir="wise_w4")
    np.testing.assert_allclose(independent["z_weights"], forced["z_weights"])
    assert "pz_ir_common" not in [w["code"] for w in forced["flags"]]
    assert H.ir_luminosity(t, .15, .15, band="wise_w4")["band"] == "wise_w4"


@pytest.mark.parametrize("strength", ["measured", "upper"])
def test_ir_limit_or_detection_cannot_veto_only_one_prior_node(photometry, strength):
    t = photometry.copy()
    if strength == "upper":
        t.loc[t.band.eq("wise_w3"), ["flux", "err_total"]] = [210., 130.]
    assert H.ir_luminosity(t, .19, .19)["mode"] == strength
    z = [.19, .21]
    for policy in ("auto", "wise_w3"):
        a = _independent_nodes(t, z, ir=policy)
        assert a["ir_mode"] == "off" and "pz_ir_common" in {f["code"] for f in a["flags"]}
        np.testing.assert_allclose(a["z_weights"], _independent_nodes(t, z, ir="off")["z_weights"])
    # A photo-z already based on these fluxes keeps its input probabilities.
    b = H.fit_pz(t, z, [.9, .1], z_cmb=z, discrete=True, same_fluxes=True, **FAST)
    assert b["ir_mode"] == strength and b["ir_band"] == "wise_w3"
    assert "pz_ir_common" not in {f["code"] for f in b["flags"]}
    np.testing.assert_allclose(b["z_weights"], [.9, .1])


def test_ir_domain_uses_input_support_inside_a_cell(photometry):
    # One cell near the edge is represented below .2, but its upper end is outside the W3 model.
    z = [.12, .198, .201]
    a = _independent_nodes(photometry, z, step=.01)
    b = _independent_nodes(photometry, z, step=.01, ir="off")
    assert a["n_z"] == 2 and a["z_nodes"][-1] < .2
    np.testing.assert_allclose(a["z_weights"], b["z_weights"])
    assert a["ir_mode"] == "off"
    assert "pz_ir_common" in {f["code"] for f in a["flags"]}


def test_ir_domain_respects_the_heliocentric_grid_and_masked_bands(photometry):
    z = [.185, .199]
    a = H.fit_pz(
        photometry, z, [1., 1.], z_cmb=[.195, .21], same_fluxes=False, step=0., **FAST)
    assert a["ir_band"] == "wise_w3" and "pz_ir_common" not in {v["code"] for v in a["flags"]}
    a = _independent_nodes(photometry, [.199, .201], predict_bands=["wise_w1"])
    b = _independent_nodes(photometry, [.199, .201], predict_bands="wise_w1", ir="off")
    assert a["ir_mode"] == "off" and "pz_ir_common" not in {v["code"] for v in a["flags"]}
    np.testing.assert_allclose(a["z_weights"], b["z_weights"])
    with pytest.raises(ValueError, match="band"):
        H.ir_luminosity(photometry, .05, .05, band="wise_w2")


def test_user_ir_constraint_at_all_nodes_kept(photometry):
    ir = dict(mode="upper", log_lir=10.3, err=.25)
    r = _independent_nodes(photometry, [.1, .3], ir=ir)
    assert r["ir_mode"] == "upper" and r["ir_band"] == "given"
    assert "pz_ir_common" not in {v["code"] for v in r["flags"]}

def test_aperture_precision_changes_grade_but_never_refits_the_fluxes(photometry):
    key = "r_tractor_minus_sdss_cmodel"
    uncertain = {key + "_mag": 1., key + "_min_snr": 1., key + "_pull": -1.5}
    options = dict(FAST, ir="off", prior="flat", grid_quantiles=(.5,))

    def fit(checks, **kw):
        return H.fit(photometry, .05, .05, checks=checks, **options, **kw)

    a = fit({})
    c = fit(uncertain)
    assert c["grade_logm"] == "bad"
    b = fit(uncertain, aperture_review=True)
    assert b["aperture_review"]
    assert fit({key + "_mag": 1.}, aperture_review=True)["grade_logm"] == "bad"
    with pytest.raises(ValueError, match="aperture_review"):
        fit(uncertain, aperture_review="false")
    assert a["grade_logm"] == "ok" and b["grade_logm"] == "weak" and c["grade_logm"] == "bad"
    assert a["logm_grid_quantiles"] == b["logm_grid_quantiles"]
    assert "logm_grid_quantiles" not in c
    for k in ("chi2_min", "logm_p50", "model_flux_best"):
        assert a[k] == b[k] == c[k]

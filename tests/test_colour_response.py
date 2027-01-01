"""Analytic, synthetic cross-filter checks with the bundled response curves."""

import json
import numpy as np
import pytest

from sncandler import hostsed as h

FAST = dict(
    spec=h.GridSpec(logz=(0.0,), av=(0.4,)),
    n_sfh=1,
    n_draws=90,
    prior="flat",
    ir="off",
    ml_check=False,
    systematics=False,
)
Z = 0.056


def synthetic(band="decam_r", ebv=0.08, extra="ugiz"):
    # One physical spectrum. Evaluate it first in the native filters without any colour transfer.
    ls = [band, "decam_z", "wise_w1", "wise_w2"]
    obj = [h.Measurement(b, x, 3.0, "test", "total", 1.0) for b, x in zip(ls, [100.0, 150.0, 110.0, 62.0])]
    names = ["sdss_" + b for b in "ugriz"]
    true = h.fit(h.combine(obj, 0.0)[0], Z, Z, predict_bands=names, **FAST)["model_flux_best"]
    trans = lambda b: 10 ** (-0.4 * h.mw_coefficient(b) * ebv)
    factor = 0.93 if ebv else 1.0  # use released transmission for the anchor
    obs = [
        h.Measurement(b, true[b] * (factor if b == band else 1.0), 0.01, "LS", "tractor", factor if b == band else 1.0)
        for b in ls
    ]
    row = {}
    for b in "ugriz":
        native = "sdss_" + b
        row["modelFlux_" + b] = 0.691 * true[native] * trans(native) * 10 ** (0.4 * h.SDSS_AB_OFFSET[b]) / 3.631
        row["modelFluxIvar_" + b] = 1.0e6
    ms = obs + h.sdss_measurements(row, anchor=obs[0], bands=extra, transfer_floor=0.005)
    t, ledger = h.combine(ms, ebv, floors={m.band: 0.003 for m in ms})
    phot = h.Photometry.from_json(h.Photometry(t, ledger, {}, {}).to_json())
    return phot, true, factor / trans("sdss_r")


@pytest.mark.parametrize("band", ["decam_r", "bass_r"])
@pytest.mark.parametrize("ebv", [0.0, 0.08])
def test_transfer_is_ratio_of_band_integrals_not_ratio_of_central_wavelengths(band, ebv):
    p, native, correction = synthetic(band, ebv)
    multiplier = correction * native[band] / native["sdss_r"]
    assert abs(multiplier - 1.0) > 0.005
    observed = p.table.set_index("band")
    expected = np.array([native[b] * (multiplier if b.startswith("sdss_") else 1.0) for b in observed.index])
    np.testing.assert_allclose(observed.flux, expected, rtol=1.0e-12)
    direct = h.fit(p, Z, Z, colour_response=False, **FAST)
    out, x = h.fit(p, Z, Z, return_draws=True, colour_response=True, **FAST)
    assert direct["chi2_min"] > 1.0 and out["chi2_min"] < 1.0e-7
    assert out["colour_response"] and set(out["colour_factors"]) == {"sdss_" + b for b in "ugiz"}
    np.testing.assert_allclose([out["model_flux_best"][b] for b in observed.index], expected, rtol=1.0e-10)
    for b in "ugiz":
        key = "sdss_" + b
        assert out["model_flux_native"][key] == pytest.approx(native[key])
        assert out["colour_factors"][key] == pytest.approx(multiplier)
        np.testing.assert_allclose(x["flux_" + key] / x["native_flux_" + key], multiplier, rtol=1.0e-10)
    np.testing.assert_allclose(x.flux_decam_z / x.native_flux_decam_z, 1.0, rtol=1.0e-12)


def test_response_applied_to_composite_sed_and_shared_errors():
    p, native, correction = synthetic()
    tab = p.table
    tab.loc[tab.band == "sdss_g", "flux"] *= -1.0
    kw = {**FAST, "n_sfh": 122, "spec": h.GridSpec(logz=(-0.35, 0.02), av=(0.1, 0.6)), "colour_response": True}
    out, draw = h.fit(tab, Z, Z, return_draws=True, **kw)
    rev = h.fit(tab.iloc[::-1], Z, Z, **kw)
    np.testing.assert_allclose(out["logm_p50"], rev["logm_p50"], rtol=1.0e-10)
    np.testing.assert_allclose(
        draw.flux_sdss_g, draw.native_flux_sdss_g * correction * draw.native_flux_decam_r / draw.native_flux_sdss_r
    )
    v = out["model_flux_native"]
    assert out["model_flux_best"]["sdss_i"] == pytest.approx(v["sdss_i"] * v["decam_r"] / v["sdss_r"] * correction)
    cov = h.flux_covariance(tab)
    model = np.array([out["model_flux_best"][b] for b in tab.band])
    resid = tab.flux.values - model
    assert model @ np.linalg.solve(cov, resid) == pytest.approx(0.0, abs=1.0e-7)


def test_holdout_keeps_only_the_response_not_the_measurement():
    p, native, correction = synthetic(extra="g")
    tab = p.table

    def fit():
        return h.fit(p, Z, Z, predict_bands="sdss_g", colour_response=True, **FAST)

    out = fit()
    before = tab.loc[tab.band == "sdss_g", "flux"].iloc[0]
    assert out["model_flux_best"]["sdss_g"] == pytest.approx(before)
    tab.loc[tab.band == "sdss_g", "flux"] *= 3.0
    assert out["model_flux_best"] == pytest.approx(fit()["model_flux_best"])
    for hold in ("decam_r", "sdss_r"):
        cut = h.fit(p, Z, Z, predict_bands=hold, colour_response=True, **FAST)
        assert "sdss_g" not in cut["bands"] and not cut.get("colour_factors")
    alone = h.fit(p, Z, Z, colour_response=True, bands=["sdss_g", "decam_z", "wise_w1", "wise_w2"], **FAST)
    assert "decam_r" not in alone["bands"] and alone["colour_factors"]["sdss_g"] == pytest.approx(
        correction * native["decam_r"] / native["sdss_r"]
    )


def test_older_colour_table_needs_reassembly_for_response():
    p, _, _ = synthetic(extra="u")
    i = p.table.index[p.table.band == "sdss_u"][0]
    old = json.loads(p.table.at[i, "flags"])
    old.pop("transfer_factor", None)
    p.table.at[i, "flags"] = json.dumps(old)
    with pytest.raises(ValueError, match="reassemble"):
        h.fit(p, Z, Z, colour_response=True, **FAST)
    assert h.fit(p, Z, Z, colour_response=False, **FAST)["n_bands"] == 5
    with pytest.raises(ValueError, match="colour_response"):
        h.fit(p, Z, Z, colour_response="false", **FAST)


def test_plain_photometry_result_unchanged():
    p, _, _ = synthetic(extra="")
    a = h.fit(p, Z, Z, **FAST)
    b = h.fit(p, Z, Z, colour_response=True, **FAST)
    assert a["logm_p50"] == b["logm_p50"] and a["model_flux_best"] == b["model_flux_best"]


def test_systematic_refit_and_redshift_nodes_keep_requested_response():
    p, _, _ = synthetic(extra="ug")
    kw = {**FAST, "n_sfh": 240, "systematics": True, "colour_response": True}
    out = h.fit(p, Z, Z, **kw)
    manual = h.fit(p, Z, Z, **{**kw, "family": "delayed", "systematics": False, "n_draws": 500})
    assert out["logm_p50_other_family"] == pytest.approx(manual["logm_p50"])
    mixed, draw = h.fit_pz(p, [0.054, 0.059], [0.6, 0.4], same_fluxes=True, step=0.0, return_draws=True, **kw)
    assert mixed["colour_response"] and np.isfinite(draw.native_flux_sdss_r).all()


@pytest.mark.parametrize("field,value", [("status", "rejected"), ("status", "limit"), ("err", -1.), ("err", np.nan), ("flux", 0.)])
def test_unmeasured_anchor_never_generates_a_measured_colour(field, value):
    ref = h.Measurement("decam_r", 125., 3., "LS", "total", .88)
    setattr(ref, field, value)
    raw = {"modelFlux_" + b: 7. for b in "rug"} | {"modelFluxIvar_" + b: 1. for b in "rug"}
    m = h.sdss_measurements(raw, ref, bands="ug")
    assert len(m) == 2 and all(x.status == "rejected" and "anchor" in x.flags["why"] for x in m)


@pytest.mark.parametrize("floor", [np.nan, -.01, np.inf])
def test_no_silent_invalid_transfer_floor(floor):
    ref = h.Measurement("decam_r", 125., 3., "LS", "total", .88)
    with pytest.raises(ValueError, match="transfer_floor"):
        h.sdss_measurements({}, ref, bands="ug", transfer_floor=floor)


def test_shared_r_band_cannot_be_replaced_by_an_unrelated_measurement():
    # Taking the denominator from the wrong galaxy can leave a formally positive covariance.
    raw = {"modelFlux_" + b: 7. for b in "rug"} | {"modelFluxIvar_" + b: 1. for b in "rug"}
    ref = h.Measurement("decam_r", 125., 3., "LS", "total", .88)
    colours = h.sdss_measurements(raw, ref, bands="ug")
    good = h.combine([ref] + colours, .03)[0]
    np.testing.assert_allclose(h.flux_covariance(good).diagonal(), good.err_total ** 2)
    for field, value in [("flux", 119.), ("err", 4.), ("ab_offset", -.015), ("mw_transmission", .89)]:
        from dataclasses import replace
        alternative = replace(ref, **{field: value})
        with pytest.raises(ValueError, match="anchor"):
            h.combine([alternative] + colours, .03)
    changed = h.sdss_measurements(dict(raw, modelFlux_r=12.), ref, bands="u")
    with pytest.raises(ValueError, match="denominator"):
        h.combine([ref, changed[0], colours[1]], .03)


def test_direct_and_colour_inputs_can_share_a_missing_transmission():
    raw = {"modelFlux_" + b: 7. for b in "ru"} | {"modelFluxIvar_" + b: 1. for b in "ru"}
    ref = h.Measurement("decam_r", 125., 3., "LS", "total")
    c = h.sdss_measurements(raw, ref)
    t, ledger = h.combine(c+[ref], .035)
    assert t.fit.all()
    assert ledger[0]["transfer_factor"] == pytest.approx(10**(-.4*.035*(h.mw_coefficient(ref.band)-h.mw_coefficient("sdss_r"))))

@pytest.mark.parametrize("anchor", ["decam_g", "bass_g", "mzls_z"])
@pytest.mark.parametrize("ebv", [0., .08])
def test_cross_band_normalization_requires_the_ratio_response(anchor, ebv):
    p, native, correction = synthetic(anchor, ebv, extra="ui")
    # Even fairly noisy data can give a plausible fit to the wrong quantity.
    t = p.table
    t["err_total"] = np.hypot(t.err_total, .2*t.flux)
    with pytest.raises(ValueError, match="colour_response=True"):
        h.fit(p, Z, Z, **FAST)
    out = h.fit(p, Z, Z, colour_response=True, **FAST)
    assert out["grade_logm"] == "ok" and out["chi2_min"] < 1.e-7
    factor = correction * native[anchor] / native["sdss_r"]
    for key in ["sdss_u", "sdss_i"]:
        assert out["colour_factors"][key] == pytest.approx(factor)
        assert out["model_flux_best"][key] == pytest.approx(native[key]*factor)


def test_non_r_response_only_required_for_used_or_predicted_bands(tmp_path):
    p, _, _ = synthetic("decam_g", extra="ui")
    p.table.loc[p.table.band.str.startswith("sdss_"), "fit"] = False
    o = h.fit(p, Z, Z, **FAST)
    assert not o["colour_response"]
    with pytest.raises(ValueError, match="colour_response=True"):
        h.fit(p, Z, Z, predict_bands="sdss_u", **FAST)
    with pytest.raises(ValueError, match="colour_response=True"):
        h.fit_bagpipes(p, Z, Z, bands=list(p.table.band), workdir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_holding_out_cross_band_anchor_removes_dependent_measurements():
    p, _, _ = synthetic("decam_g", extra="ui")
    out = h.fit(p, Z, Z, predict_bands="decam_g", **FAST)
    assert set(out["bands"].split(",")) == {"decam_z", "wise_w1", "wise_w2"}
    assert not out["colour_response"]


@pytest.mark.parametrize("response", [False, True])
def test_source_name_cannot_disagree_with_saved_anchor(response):
    p, _, _ = synthetic(extra="ui")
    p.table.loc[p.table.band == "sdss_i", "source"] = "SDSS_DR17_model_x_decam_z"
    with pytest.raises(ValueError, match="anchor"):
        h.fit(p, Z, Z, colour_response=response, **FAST)
    with pytest.raises(ValueError, match="anchor"):
        h.flux_covariance(p.table)

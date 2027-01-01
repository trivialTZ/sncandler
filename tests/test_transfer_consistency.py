"""Protect shared SDSS colour errors after external joins and serialization."""
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as H


def panel():
    a = H.Measurement("decam_r", 125., 3., "LS", "total", .88, .01)
    raw = {"modelFlux_" + b: 7. for b in "rug"} | {"modelFluxIvar_" + b: 1. for b in "rug"}
    raw["modelFlux_u"] = -2.
    ms = H.sdss_measurements(raw, a, bands="ug")
    return H.combine([a] + ms + [H.Measurement("decam_i", 180., 5., "LS", "total")], .03)[0]


def edit(t, key, value):
    i = t.index[t.band == "sdss_g"][0]
    data = json.loads(t.at[i, "flags"])
    data[key] = value
    t.at[i, "flags"] = json.dumps(data)


@pytest.mark.parametrize("key,value", [
    ("anchor_err_frac", .008), ("anchor_err_frac", -.008), ("anchor_err_frac", "unknown"),
    ("anchor_err", 2.), ("anchor_flux", 120.), ("anchor_transmission", .83),
    ("anchor_ab_offset", .001), ("model_r_err_frac", .004), ("model_r_err_frac", -.04),
    ("model_r_flux", 16.), ("transfer_factor", 1.6), ("colour_denominator", "sdss_i"),
])
def test_contradictory_inputs_cannot_change_covariance_with_row_order(key, value):
    t = panel()
    edit(t, key, value)
    for frame in (t, t.iloc[::-1], t.iloc[[1, 2, 3]]):
        with pytest.raises(ValueError, match="anchor|denominator|colour"):
            H.flux_covariance(frame)


@pytest.mark.parametrize("key", ["flux", "err", "ab_offset", "mw_mag"])
def test_single_colour_can_detect_a_replaced_anchor(key):
    t = panel().iloc[[0, 2, 3]].copy()
    t.loc[t.band == "decam_r", key] *= 1.1
    with pytest.raises(ValueError, match="anchor"):
        H.flux_covariance(t)


def test_hash_distinguishes_the_recorded_denominator():
    t = panel()
    a = H.photometry_hash(t)
    edit(t, "model_r_flux", 100.)
    assert H.photometry_hash(t) != a


def test_loaded_inputs_keep_order_and_legacy_support():
    t = panel()
    c = H.flux_covariance(t)
    assert c[1, 2] < 0.
    u = H.Photometry.from_json(H.Photometry(t, [], {}, {}).to_json()).table
    np.testing.assert_allclose(H.flux_covariance(u.iloc[::-1]), c[::-1, ::-1])
    frame = t.iloc[[0, 1]].copy()
    frame.at[1, "flags"] = '{"anchor": "decam_r"}'
    np.testing.assert_allclose(H.flux_covariance(frame), c[:2, :2])
    np.testing.assert_allclose(H.flux_covariance(pd.concat([u.iloc[1:3], u.iloc[[0]]])), c[np.ix_([1, 2, 0], [1, 2, 0])])


def test_unmeasured_held_out_colour_cannot_affect_the_fit():
    t = panel()
    args = dict(n_sfh=48, n_draws=100, systematics=False, ml_check=False, prior="flat",
                ir="off", predict_bands=["sdss_g"])
    base = H.fit(t, .05, .05, **args)
    edit(t, "model_r_flux", 85.)
    r = H.fit(t, .05, .05, **args)
    assert r["flux_cov"] == base["flux_cov"]
    with pytest.raises(ValueError, match="denominator"):
        H.fit(t, .05, .05, **dict(args, predict_bands=[]))


def test_direct_transmission_checks_a_single_record_after_reassembly():
    t = panel().iloc[[0, 2, 3]].copy()
    edit(t, "anchor_transmission", .9)
    with pytest.raises(ValueError, match="anchor"):
        H.flux_covariance(t)


def test_missing_fraction_and_rounded_columns_stay_order_independent():
    t = panel()
    m = json.loads(t.at[1, "flags"])
    m.pop("anchor_err_frac")
    t.at[1, "flags"] = json.dumps(m)
    t.at[0, "err"] *= 1.0000002
    c = H.flux_covariance(t)
    np.testing.assert_allclose(H.flux_covariance(t.iloc[::-1])[::-1, ::-1], c, rtol=1.e-14)

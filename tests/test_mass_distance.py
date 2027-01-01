"""Hold the stellar population posterior fixed and replace only the host distance."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from sncandler import bigphot, hostsed as h


@pytest.fixture
def raw():
    x = np.array([9.5, 9.9, 10., 10., 10., 10.1, 10.4, 10.8, 10.8])
    d = pd.DataFrame({"logm": x})
    fit = dict(grade_logm="ok", grade={"logm": "ok"}, z_hel=.024, dl_mpc=100., distance_method="supplied_dl",
               logm_sys=.12, **h._summ(d, ["logm"]))
    return fit, d


def test_distance_shift_and_strict_threshold(raw):
    f, d = raw
    original = deepcopy(f)
    data = d.copy()
    same = h.mass_at_distance(f, d, 100.)
    assert same["p_logm_above"][10.] == 4 / 9
    assert same["logm_p50"] == 10.
    far = h.mass_at_distance(f, d, 150., thresholds=(10., 10.5))
    delta = 2 * np.log10(1.5)
    assert far["z_hel"] == .024 and far["dl_mpc"] == 150. and far["original_dl_mpc"] == 100.
    assert far["distance_method"] == "fixed_weights"
    assert far["logm_p50"] == pytest.approx(10. + delta)
    assert far["logm_p84"] == pytest.approx(f["logm_p84"] + delta)
    assert far["p_logm_above"][10.5] == np.mean(d.logm + delta > 10.5)
    assert far["p_logm_above_sys"][10.] == pytest.approx(ndtr((d.logm + delta - 10.) / .12).mean())
    assert far["grade_logm"] == "weak"
    assert f == original
    pd.testing.assert_frame_equal(d, data)


def test_asymmetric_draws_integrate_the_modulus_error(raw):
    f, d = raw
    out = h.mass_at_distance(f, d, 90., mu_err=.3)
    values = d.logm + 2 * np.log10(.9)
    for suffix, sig in [("", .12), ("_tot", np.hypot(.12, .12))]:
        for key, q in [("p2.5", .025), ("p16", .16), ("p50", .5), ("p84", .84), ("p97.5", .975)]:
            point = out["logm_" + key + suffix]
            assert ndtr((point - values) / sig).mean() == pytest.approx(q, abs=2e-11)
    assert out["p_logm_above"][10.] == pytest.approx(ndtr((values - 10.) / .12).mean())


def test_gaussian_limit_preserves_weak_and_no_fabricated_systematic(raw):
    f, d = raw
    f.pop("logm_sys")
    d["logm"] = 10.
    f.update(h._summ(d, ["logm"]), grade_logm="weak", grade=dict(logm="weak"))
    out = h.mass_at_distance(f, d, 100., mu_err=.2)
    assert out["grade_logm"] == "weak"
    assert out["p_logm_above"][10.] == pytest.approx(.5)
    assert "p_logm_above_sys" not in out and "logm_p16_tot" not in out
    assert out["logm_p16"] == pytest.approx(10. + .08 * ndtri(.16))
    assert h.mass_at_distance(f, d, 100.)["p_logm_above"][10.] == 0.


@pytest.mark.parametrize("kwargs", [
    {"dl_mpc": 0.}, {"dl_mpc": np.nan}, {"dl_mpc": True}, {"dl_mpc": -1.}, {"dl_mpc": "1.5"},
    {"mu_err": -1.}, {"mu_err": np.inf}, {"mu_err": np.nan}, {"mu_err": True},
    {"thresholds": (10, 10)}, {"thresholds": (np.nan,)},
])
def test_invalid_requests(raw, kwargs):
    with pytest.raises(ValueError):
        h.mass_at_distance(*raw, **{"dl_mpc": 100., **kwargs})


@pytest.mark.parametrize("case", ["bad", "rejected", "mixture", "varying_z", "corrupt", "other_fit",
                                  "lost_distance", "zero_distance", "bad_sys", "empty", "no_helio"])
def test_incompatible_fit_or_draws(raw, case):
    f, d = raw
    if case == "bad":
        f["grade_logm"] = "bad"
    elif case == "rejected":
        f["grade"]["logm"] = "bad"
    elif case == "mixture":
        f["distance_method"] = "redshift_mixture"
    elif case == "varying_z":
        d["z"] = np.linspace(.02, .05, len(d))
    elif case == "corrupt":
        d.loc[0, "logm"] = np.nan
    elif case == "other_fit":
        d["logm"] += .05
    elif case == "lost_distance":
        f["dist_dex_in_mass"] = .15
    elif case == "zero_distance":
        d["dl_mpc"] = 0.
    elif case == "bad_sys":
        f["logm_sys"] = np.inf
    elif case == "no_helio":
        f.pop("z_hel")
    else:
        d = d.iloc[:0]
    with pytest.raises(ValueError):
        h.mass_at_distance(f, d, 100.)

def test_real_fit_replaces_the_distance_error_once():
    t = pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1"],
                          flux=[300., 620., 920., 1100., 600.], err_total=[18., 35., 46., 66., 30.],
                          status="ok", limit=np.nan, fit=True))
    kw = dict(n_sfh=350, n_draws=400, systematics="table", ml_check=False, prior="flat", ir="off",
              return_draws=True, thresholds=(9.7, 10.), mass_norm_logsd=.09)
    a, x = h.fit(t, .029, dl_mpc=100., **kw)
    dist = dict(mpc=100., mu_err=.4, source="synthetic", kind="ladder")
    b, y = bigphot.fit(t, .029, dist, **kw)
    np.testing.assert_array_equal(x.logm, y.logm_nodist)
    same = h.mass_at_distance(b, y, 100., mu_err=.4, thresholds=kw["thresholds"])
    exact = h.mass_at_distance(b, y, 100., thresholds=kw["thresholds"])
    for key in ["p_logm_above", "p_logm_above_sys"]:
        assert same[key] == pytest.approx(b[key])
        assert exact[key] == pytest.approx(b[key + "_nodist"])
        assert exact[key] == pytest.approx(a[key])
    assert exact["logm_p50"] == pytest.approx(a["logm_p50"])
    assert exact["logm_p16"] == pytest.approx(a["logm_p16"])
    assert exact["logm_p84"] == pytest.approx(a["logm_p84"])
    # Older draws can be recovered with their individual distances.
    recovered = h.mass_at_distance(b, y.drop(columns="logm_nodist"), 80., mu_err=.1)
    assert recovered["p_logm_above"] == pytest.approx(h.mass_at_distance(a, x, 80., mu_err=.1)["p_logm_above"])
    # A broken row alignment cannot silently contaminate the new posterior.
    with pytest.raises(ValueError, match="distance"):
        h.mass_at_distance(b, y.assign(dl_mpc=np.roll(y.dl_mpc, 1)), 100.)
    with pytest.raises(ValueError):
        h.mass_at_distance(b, y.drop(columns=["dl_mpc", "logm_nodist"]), 100.)

def test_separated_components_do_not_move_the_median_to_the_middle_of_the_full_range(raw):
    # The middle two draws have equal nearest tails; the distant fourth is irrelevant here.
    f, _ = raw
    d = pd.DataFrame({"logm": [7., 9., 11., 11.5]})
    f.update(h._summ(d, ["logm"]))
    q = h.mass_at_distance(f, d, 100., mu_err=.01)
    assert q["logm_p50"] == pytest.approx(10., abs=1.e-7)


def test_cannot_apply_an_old_distance_error_with_incomplete_metadata(raw):
    f, d = raw
    f["dist_mu_err"] = .2
    with pytest.raises(ValueError, match="distance"):
        h.mass_at_distance(f, d, 100.)


@pytest.mark.parametrize("value", [None, "err", True, np.inf])
def test_malformed_summary_is_rejected(raw, value):
    f, d = raw
    f["logm_p50"] = value
    with pytest.raises(ValueError):
        h.mass_at_distance(f, d, 100.)

@pytest.mark.parametrize("snr", [.1,2.,4.999,5.])
def test_distance_change_does_not_restore_a_point_or_probability_for_a_limit(raw,snr):
    f,d=raw
    f.update(snr=snr,grade_logm="weak",grade=dict(logm="weak"),logm_grid_upper=11.1,grid_upper_confidence=.975)
    qa=h.mass_at_distance(f,d,150.,mu_err=.25)
    shift=2.*np.log10(1.5)
    assert qa["logm_grid_upper"]==pytest.approx(11.1+shift)
    assert qa["grid_upper_confidence"]==.975 and qa["limit_only"]==(snr<5.)
    if snr<5.:
        assert not any(k.startswith("p_logm_above") for k in qa)
        assert "logm_p50" not in qa and "logm_p16_tot" not in qa
        assert ("logm_p97.5" in qa)==(snr>=1.)
        if snr>=1.:
            assert qa["logm_p97.5"]>10.8+shift and qa["logm_p97.5_tot"]>qa["logm_p97.5"]
    else:
        assert np.isfinite(qa["logm_p50"]) and len(qa["p_logm_above"])==1

"""SYNTHETIC statistical mass quantiles before template sampling."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from sncandler import hostsed as H, bigphot as B, _massgrid


FAST = dict(n_sfh=96, n_draws=480, systematics="table", ml_check=False, seed=8, ir="off")
LEVELS = (.025, .16, .5, .84, .975)


def photometry(mixed=False):
    x = pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1"], flux=[300., 620., 1100., 600.],
                          err_total=[18., 35., 66., 30.], status="ok", limit=np.nan, fit=True))
    if mixed:
        x = pd.concat([x[:2], x[:1].assign(band="sdss_u", flux=150.)], ignore_index=True)
    return x


def models(masses, t, weights=None, levels=LEVELS):
    g = _massgrid.request("draws", (), levels)
    w = np.ones(len(masses)) if weights is None else np.asarray(weights)
    g.parts.append((1., w/w.sum(), np.asarray(masses), np.broadcast_to(t, w.shape)))
    return g


def values(g, sd=0.):
    return g.quantiles(dict(grade_logm="weak", mass_norm_logsd=sd))


@pytest.mark.parametrize("t", [.015, .35, 1., 2., 5., 100., 1.e5])
def test_one_normalization_including_replacement_atom(t):
    g = models([9.6], t)
    result = values(g)["logm_grid_quantiles"]
    assert tuple(result) == LEVELS
    for q in LEVELS:
        # Conditional CDF jumps from 0.5-P(nonpositive) to 0.5 at the fitted amplitude.
        if q < .5 - ndtr(-t):
            x = np.log10(1. + ndtri(q + ndtr(-t))/t)
        elif q <= .5:
            x = 0.
        else:
            x = np.log10(1. + ndtri(q)/t)
        assert result[q] == pytest.approx(9.6 + x, abs=1.e-8)
        if x == 0.:
            assert result[q] == 9.6


def test_grid_quantile_resolves_large_distance_scatter_once():
    g = models([10.], 1.e9)
    z = g.quantiles(dict(grade_logm="ok", mass_norm_logsd=.08, logm_sys=1.), distance_sd=.06)
    for level, mass in z["logm_grid_quantiles"].items():
        assert mass == pytest.approx(10. + .1*ndtri(level), abs=1.e-8)
    assert not z.get("logm_grid_ambiguous")


def test_flat_gap_is_explicit_not_an_arbitrary_midpoint():
    a = values(models([7., 11.], 1.e3))
    assert a["logm_grid_quantiles"][.5] is None
    lo, hi = a["logm_grid_ambiguous"][.5]
    assert 7. < lo < 7.1 and 10.9 < hi < 11.
    b = values(models([7., 11.], 1.e3, [.5001, .4999]))
    assert 7. < b["logm_grid_quantiles"][.5] < 7.1


@pytest.mark.parametrize("kw", [dict(grade_logm="bad"), dict(limit_only=True), dict(norm_unresolved=True)])
def test_censored_or_bad_has_no_grid_point_estimate(kw):
    g = models([10.], 3.)
    assert not g.quantiles(dict({"grade_logm": "weak"}, **kw))


@pytest.mark.parametrize("bad", [None, 1, ".5", (True,), (np.nan,), (0.,), (1.,), (-.5,), (1.1,),
                                 (.1, .1), (np.inf,), ("1",), (1.e-12,), np.ma.masked_equal([.5], .5)])
def test_invalid_levels_even_when_fit_fails(bad):
    with pytest.raises(ValueError, match="grid_quantiles"):
        H.fit(photometry()[:1], .04, .04, grid_quantiles=bad, **FAST)


@pytest.mark.parametrize("mixed", [False, True])
def test_selected_quantiles_are_independent_of_the_draws(mixed):
    t = photometry(mixed)
    opt = dict(FAST, return_draws=True, thresholds=(10.,))
    a, x = H.fit(t, .055, .055, grid_quantiles=iter([.84, .5, .16]), **opt)
    b, y = H.fit(t, .055, .055, **opt)
    pd.testing.assert_frame_equal(x, y, check_exact=True)
    for key in ("p_logm_above", "logm_p50", "grade_logm", "chi2_min", "prior", "log_evidence"):
        assert a[key] == b[key]
    assert "logm_grid_quantiles" not in b
    assert "threshold_method" not in a
    assert (a["prior"] == "mixed") == mixed
    z = a["logm_grid_quantiles"]
    assert tuple(z) == (.84, .5, .16) and z[.16] < z[.5] < z[.84]
    c = H.fit(t, .055, .055, grid_quantiles=tuple(z), threshold_method="grid",
              **dict(FAST, thresholds=list(z.values()), n_draws=130, seed=417))
    assert c["logm_grid_quantiles"] == z
    for q, value in z.items():
        assert c["p_logm_above"][value] == pytest.approx(1.-q, abs=2.e-8)
    json.dumps(c, default=lambda v: v.item())


@pytest.mark.parametrize("method", ["grid", "draws"])
def test_distance_scatter_and_common_scale(method):
    t = photometry()
    distance = dict(mpc=140., mu_err=.15, kind="test", source="synthetic")
    args = dict(FAST, prior="flat", mass_norm_logsd=.08, grid_quantiles=(.16, .5, .84))
    a = B.fit(t, .035, distance, threshold_method=method, thresholds=(10.,), **args)
    b = H.fit(t, .035, dl_mpc=140., **args)
    c = H.fit(t, .035, dl_mpc=140., **dict(args, mass_norm_logsd=.1))
    assert a["logm_grid_quantiles_nodist"] == b["logm_grid_quantiles"]
    assert a["logm_grid_quantiles"] == pytest.approx(c["logm_grid_quantiles"], abs=1.e-8)
    assert a["logm_grid_quantiles"][.84] > a["logm_grid_quantiles_nodist"][.84]
    d = B.fit(t, .035, distance, grid_quantiles=[.5], **dict(FAST, prior="flat", mass_norm_logsd=.08))
    assert d["logm_grid_quantiles"][.5] == pytest.approx(c["logm_grid_quantiles"][.5], abs=1.e-8)
    assert ("threshold_method" in a) == (method == "grid")
    assert "p_logm_above" not in d


@pytest.mark.parametrize("method", ["grid", "draws"])
def test_integrate_redshift_components_before_quantiles(method):
    t = photometry()
    z = [.025, .06]
    kw = dict(FAST, prior="flat", step=0., same_fluxes=True, discrete=True, z_cmb=z, return_draws=True,
              thresholds=(10.,), threshold_method=method)
    out, x = H.fit_pz(t, z, [.3, .7], grid_quantiles=(.16, .5, .84), **kw)
    ref, y = H.fit_pz(t, z, [.3, .7], **kw)
    pd.testing.assert_frame_equal(x, y, check_exact=True)
    assert out["p_logm_above"] == ref["p_logm_above"]
    assert out["z_weights"] == ref["z_weights"]
    q = out["logm_grid_quantiles"]
    nodes = [H.fit(t, r, r, threshold_method="grid", prior="flat", thresholds=q.values(), **FAST) for r in z]
    for p, m in q.items():
        prob = sum(w*g["p_logm_above"][m] for g, w in zip(nodes, out["z_weights"]))
        assert prob == pytest.approx(1.-p, abs=2.e-8)
    assert ("threshold_method" in out) == (method == "grid")


def test_no_quantiles_without_an_adoptable_grid():
    t = photometry()
    t["flux"] *= -1.
    a = H.fit(t, .05, .05, grid_quantiles=(.5,), **FAST)
    assert "error" in a and "logm_grid_quantiles" not in a

def test_bounds_even_when_width_is_less_than_one_floating_point_step():
    a = values(models([10.], 1.e19))
    np.testing.assert_allclose(list(a["logm_grid_quantiles"].values()), 10., atol=1.e-9, rtol=0.)


def test_grid_not_retained_by_function_cache():
    import gc
    import sys
    import weakref
    if sys.implementation.name != "cpython":
        pytest.skip("Immediate release is specific to CPython reference counting")
    enabled = gc.isenabled()
    gc.disable()
    try:
        g = models([10.], 5.)
        ref = weakref.ref(g)
        values(g)
        del g
        assert ref() is None
    finally:
        if enabled:
            gc.enable()

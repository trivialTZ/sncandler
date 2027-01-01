"""SYNTHETIC non-Gaussian mass posteriors, redshift nodes and a shared distance."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from sncandler import bigphot, hostsed as h, measure

FAST = dict(n_sfh=320, n_draws=450, systematics="table", ml_check=False, seed=8, ir="off")
THRESH = (9., 9.7, 10., 10.5)


def bands():
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1"], flux=[300., 620., 1100., 600.],
                             err_total=[18., 35., 66., 30.], status="ok", limit=np.nan, fit=True))


def test_above_uses_draws_with_strict_threshold_and_stable_weights():
    x = [8., 10., 11.]
    assert measure.posterior_above(x) == pytest.approx(1 / 3)
    assert measure.posterior_above(x, threshold=10, weights=[0., 1.e308, 1.e308]) == .5
    assert measure.posterior_above(x, weights=[5.e-324, 0., 5.e-324]) == .5
    np.testing.assert_allclose(measure.posterior_above(np.array(x).reshape(-1, 1), weights=[1., 2., 1.], extra_logsd=.2),
                               (ndtr(-10.) + 2 * .5 + ndtr(5.)) / 4)
    # A broad, asymmetric second peak is lost by a Gaussian about the median.
    q = np.repeat([9.3, 10.8], [65, 35])
    assert measure.posterior_above(q) == .35
    assert measure.posterior_above(q, extra_logsd=.2) == pytest.approx(.35, abs=.001)
    assert measure.prob_above(np.median(q), np.std(q), tail=False) < .2


@pytest.mark.parametrize("x,kw", [
    ([], {}), ([8., np.nan], {}), ([np.inf], {}), ([None], {}), (np.ma.array([9., 10.], mask=[False, True]), {}),
    (np.ones((2, 2)), {}), ([9., 11.], dict(weights=[1.])), ([9., 11.], dict(weights=[1., -1.])),
    ([9., 11.], dict(weights=[0., 0.])), ([9.], dict(weights=[np.nan])), ([9.], dict(threshold=np.nan)),
    ([9.], dict(threshold=[8., 10.])), ([9.], dict(extra_logsd=np.inf)), ([9.], dict(extra_logsd=-.1)),
])
def test_above_rejects_lost_draws_and_bad_weights(x, kw):
    with pytest.raises(ValueError):
        measure.posterior_above(x, **kw)


@pytest.mark.parametrize("thresholds", [(np.nan,), (np.inf,), (10., 10.), [None], ["10"], 10., (True,), [[10., 9.]]])
def test_thresholds_are_named_finite_distinct_numbers(thresholds):
    with pytest.raises(ValueError, match="thresholds"):
        h.fit_pz(bands(), [.02, .04], [1., 1.], same_fluxes=True, thresholds=thresholds, **FAST)
    with pytest.raises(ValueError, match="thresholds"):
        h.fit(bands(), .03, .03, thresholds=thresholds, **FAST)


@pytest.mark.parametrize("mixed", [False, True])
def test_threshold_uses_complete_draws_after_mixing_and_normalisation(mixed):
    t = bands()
    if mixed:
        t = pd.concat([t[:2], t[:1].assign(band="sdss_u", flux=150.)], ignore_index=True)
    arg = dict(FAST, mass_norm_logsd=.14)
    o, d = h.fit(t, .055, .055, thresholds=iter(THRESH), return_draws=True, **arg)
    same = h.fit(t, .055, .055, thresholds=THRESH, **arg)
    old = h.fit(t, .055, .055, **arg)
    assert (o["prior"] == "mixed") == mixed
    assert "p_logm_above" not in old and same["logm_p50"] == old["logm_p50"]
    for k in ("p_logm_above", "p_logm_above_sys"):
        assert o[k] == same[k] and tuple(o[k]) == THRESH
    for cut in THRESH:
        assert o["p_logm_above"][cut] == pytest.approx(np.mean(d.logm > cut))
        assert o["p_logm_above_sys"][cut] == pytest.approx(ndtr((d.logm - cut) / o["logm_sys"]).mean())


def test_distance_marginalised_once_even_without_returned_draws():
    a = dict(FAST, thresholds=THRESH, mass_norm_logsd=.12)
    dist = dict(kind="ladder", source="SYNTHETIC", mpc=90., mu_err=.55)
    raw, d = h.fit(bands(), .02, dl_mpc=90., return_draws=True, **a)
    o, with_dist = bigphot.fit(bands(), .02, dist=dist, return_draws=True, **a)
    same = bigphot.fit(bands(), .02, dist=dist, **a)
    assert isinstance(same, dict)
    assert (with_dist.logm != d.logm).any()
    for k in ("p_logm_above", "p_logm_above_sys"):
        assert raw[k] == o[k + "_nodist"] == same[k + "_nodist"]
        assert o[k] == same[k]
        sigma = np.hypot(.22, o["logm_sys"] if k.endswith("_sys") else 0.)
        for cut in THRESH:
            assert o[k][cut] == pytest.approx(ndtr((d.logm - cut) / sigma).mean())
    assert o["p_logm_above"] != raw["p_logm_above"]


def test_pz_integrates_before_output_resampling():
    z, w = np.array([.015, .028, .06]), np.array([.25, .50, .25])
    arg = dict(FAST, thresholds=THRESH, prior="flat", mass_norm_logsd=.14)
    o = h.fit_pz(bands(), z, w, z_cmb=z, same_fluxes=True, discrete=True, step=0., **arg)
    draws = [h.fit(bands(), x, x, return_draws=True, **dict(arg, seed=arg["seed"] + i, systematics=False))[1].logm for i, x in enumerate(z)]
    for c in THRESH:
        assert o["p_logm_above"][c] == pytest.approx(sum(a * np.mean(d > c) for a, d in zip(w, draws)))
        assert o["p_logm_above_sys"][c] == pytest.approx(sum(a * ndtr((d - c) / o["logm_sys"]).mean() for a, d in zip(w, draws)))


def test_no_probability_for_absent_mass_or_disabled_systematic():
    arg = dict(FAST, thresholds=(10.,), systematics=False)
    o = h.fit(bands(), .02, .02, **arg)
    assert 10. in o["p_logm_above"] and "p_logm_above_sys" not in o
    absent = bigphot.fit(bands()[:1], .02, dict(kind="ladder", source="SYNTHETIC", mpc=80., mu_err=.3), **arg)
    assert "p_logm_above" not in absent and absent["grade_logm"] == "bad"

@pytest.mark.parametrize("prior", [None, (10., .45)])
def test_nonfinite_cut_is_never_an_extreme_probability(prior):
    for tail in (False, True):
        p = measure.prob_above(10., .15, threshold=[np.nan, -np.inf, np.inf, 10.], tail=tail, prior=prior)
        assert np.isnan(p[:3]).all() and p[3] == .5


def test_zero_distance_error_and_iterator_do_not_smear_or_discard_any_diagnostic():
    distance = dict(kind="ladder", source="SYNTHETIC", mpc=85., mu_err=0.)
    o = bigphot.fit(bands(), .021, dist=distance, thresholds=iter(THRESH), **FAST)
    for key in ("p_logm_above", "p_logm_above_sys"):
        assert o[key] == o[key + "_nodist"] and tuple(o[key]) == THRESH

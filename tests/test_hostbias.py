"""Offline tests of sncandler.hostbias on SYNTHETIC supernovae.  Run: python -m pytest -q tests/test_hostbias.py"""
import warnings

import numpy as np
import pytest

from sncandler import cosmoshift, hostbias, popfit
from sncandler.sky import COSMO

EDGES = np.array([0.08, 0.25, 0.4, 0.55, 0.85])


def hubble(n=400, share=(0.6, 0.3), **more):
    """SYNTHETIC distances, errors and hosts: the share of class 1 changes linearly with redshift."""
    z = np.linspace(0.1, 0.8, n)
    return dict(z=z, mu=COSMO.mu(z), cov=np.repeat(np.diag([0.04, 0.3, 0.03])[None] ** 2, n, 0), p_low=np.interp(z, [0.1, 0.8], share)) | more


def shares(d, edges=EDGES):
    j = np.digitize(d["z"], edges) - 1
    s = np.bincount(j, d["p_low"]) / np.bincount(j)
    return s - s[0]


def test_grey_step_with_a_changing_host_mix():
    d, truth = hubble(), popfit.TRUTH | dict(gamma=0.05)
    b = hostbias.distance_bias(truth, d, edges=EDGES)
    assert np.allclose(b["dmu"], 0.05 * shares(d), atol=1e-12) and b["dmu"][-1] < -0.008
    assert np.allclose(b["table"][list(hostbias.PARTS)].sum(axis=1), b["dmu"]) and np.allclose(b["table"].grey, b["dmu"])
    assert b["cov"] is None and any("no covariance" in t for t in b["notes"])
    # null cases: the step removed as a number or per supernova, no step, no change of the mix
    for q in (dict(host_term=0.05), dict(host_term=0.05 * d["p_low"])):
        assert np.abs(hostbias.distance_bias(truth, d, edges=EDGES, **q)["dmu"]).max() < 1e-12
    assert np.abs(hostbias.distance_bias(popfit.TRUTH, d, edges=EDGES)["dmu"]).max() < 1e-12
    assert np.abs(hostbias.distance_bias(truth, hubble(share=(0.4, 0.4)), edges=EDGES)["dmu"]).max() < 1e-12


def test_dust_width_and_colour_without_a_limit_follow_the_closed_form():
    d, t = hubble(), popfit.TRUTH | dict(r=1.1, lt=-0.2, mx=0.6, mc=-0.01, gamma=0.02)
    al, be = 0.12, 3.2
    b = hostbias.distance_bias(t, d, edges=EDGES, alpha=al, beta=be)
    dust = (t["R0"] + t["r"] - be) * np.exp(t["lt0"] + t["lt"]) - (t["R0"] - be) * np.exp(t["lt0"])
    step = dict(grey=0.02, width=(al - t["alpha"]) * t["mx"], dust=dust) | {"intrinsic colour": (t["beta"] - be) * t["mc"]}
    for part, size in step.items():
        assert np.allclose(b["table"][part], size * shares(d), atol=1e-12), part
    only = hostbias.distance_bias(t, d, edges=EDGES, alpha=al, beta=be, counterfactual=dict(gamma=0.0))
    assert np.allclose(only["dmu"], 0.02 * shares(d), atol=1e-12)


@pytest.mark.parametrize("shape, selection, host", [
    (1, dict(m_lim=23.3, width=0.3, c_window=(-0.3, 0.3), x1_window=(-3, 3)), "class"),
    (2, dict(m_lim=23.3, width=0.3, k_c=0.5, c_window=(-0.3, 0.3), x1_window=(-1, 1)), "continuous")])
def test_with_a_selection_it_is_the_mean_of_the_draws(shape, selection, host):
    rng, m, copies = np.random.default_rng(3), 3, 60000
    A = rng.normal(size=(m, 3, 3)) * np.array([0.05, 0.35, 0.04])[None, :, None]
    d = dict(mu=np.array([41.0, 42.3, 42.9]), cov=A @ A.transpose(0, 2, 1) / 2 + np.diag([0.03, 0.2, 0.02]) ** 2, sigma_mu=np.full(m, 0.05))
    d |= dict(p_low=np.array([0.2, 0.5, 0.8])) if host == "class" else dict(host=np.array([-0.5, 0.0, 0.6]), host_err=np.full(m, 0.2), host_prior="flat")
    truth = popfit.TRUTH | dict(gamma=0.05, r=1.1, lt=0.4)
    b = hostbias.distance_bias(truth, d | dict(selection=selection), z=[0.3, 0.5, 0.7], edges=[0, 1], alpha=0.13, beta=3.1, dust_shape=shape)
    many = {k: np.repeat(v, copies, 0) if isinstance(v, np.ndarray) else v for k, v in d.items()}
    s = popfit.simulate(truth, many, selection=selection, seed=1, dust_shape=shape)
    r = (s["mB"] - s["mu"] + 0.13 * s["x1"] - 3.1 * s["c"]).reshape(m, copies)
    got, err = r.mean(1) - r.mean(), r.std(1) / np.sqrt(copies)
    assert np.ptp(got) > 0.03 and (np.abs(b["per_sn"] - got) < 4 * err).all()


def test_the_bias_of_a_survey_simulated_by_other_code():
    """popfit.world makes its own hosts, noise and cuts.  6 samples; the validation used 20 larger ones."""
    truth, got, want = dict(r=1.1, lt=-0.2), [], []
    for seed in range(6):
        s = popfit.world(6000, "deep", seed=seed, **truth)
        j, r = np.digitize(s["z"], EDGES) - 1, s["mB"] - s["mu"] + 0.15 * s["x1"] - 3.2 * s["c"]
        m = np.bincount(j, r, minlength=5)[:4] / np.bincount(j, minlength=5)[:4]
        got.append(m - m[0])
        inside = (s["z"] >= EDGES[0]) & (s["z"] <= EDGES[-1])
        assert inside.all()
        want.append(hostbias.distance_bias(popfit.TRUTH | truth, s, edges=EDGES, alpha=0.15, beta=3.2)["dmu"])
    got, want = np.array(got), np.mean(want, axis=0)
    err = got.std(0, ddof=1) / np.sqrt(len(got))
    assert want[-1] < -0.01 and (np.abs(got.mean(0) - want)[1:] < 0.006).all() and (np.abs(got.mean(0) - want)[1:] < 4.5 * err[1:]).all()


@pytest.fixture(scope="module")
def fitted():
    s = popfit.world(400, "deep", seed=11, r=1.1, gamma=0.05, limit=False)
    return s, popfit.fit(**popfit.inputs(s), n_start=1)


def test_errors_of_the_fit_reach_the_cosmology(fitted):
    s, f = fitted
    kw = dict(z=s["z"], edges=EDGES, alpha=0.15, beta=3.0)
    b = hostbias.distance_bias(f, **kw)
    C = b["cov"]
    assert b["dmu"][0] == b["err"][0] == 0 and (b["err"][1:] > 0).all() and np.allclose(C, C.T) and np.linalg.eigvalsh(C)[0] > -1e-12 * C.max()
    # against draws of the parameters
    q, rng = [], np.random.default_rng(0)
    v, U = np.linalg.eigh(popfit._spread(f))
    for _ in range(200):
        u = f["_u"] + (U * np.sqrt(np.maximum(v, 0))) @ rng.normal(size=len(v))
        q.append(hostbias.distance_bias(dict(zip(f["_layout"].names, f["_free"].full(u))), popfit.inputs(s), **kw)["dmu"])
    assert np.allclose(np.std(q, axis=0)[1:], b["err"][1:], rtol=0.35)
    assert np.allclose(hostbias.distance_bias(f, popfit.inputs(s), **kw)["dmu"], b["dmu"], atol=2e-5)             # the same data given again
    sn = cosmoshift.SNSample(s["z"], err=np.full(len(s["z"]), 0.15))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = cosmoshift.shift(b["dmu"], sn, edges=EDGES, cov_dmu=C, models="lcdm")
        w = cosmoshift.shift(b["per_sn"], sn, models="lcdm")
    assert t.err_shift[0] > 0 and np.sign(t["shift"][0]) == np.sign(w["shift"][0])


def test_a_fitted_limit_is_used():
    s = popfit.world(300, "deep", seed=5)
    f = popfit.fit(**popfit.inputs(s), n_start=1, depends=("width",), fixed=dict(beta=2.0, R0=3.0), fit_selection=("m_lim",))
    before = f["_data"].A.copy()
    b = hostbias.distance_bias(f, z=s["z"], edges=EDGES, alpha=0.15, beta=3.0)
    same = hostbias.distance_bias(f, popfit.inputs(s) | dict(selection=s["selection"] | dict(m_lim=f["params"]["m_lim"])), z=s["z"], edges=EDGES, alpha=0.15, beta=3.0)
    assert np.allclose(b["dmu"], same["dmu"], atol=1e-4) and b["dmu"][-1] < -0.003 and np.array_equal(before, f["_data"].A)


def test_two_surveys_keep_their_own_zero_point():
    d = hubble()
    far = d["z"] > 0.45
    t = {k: v for k, v in popfit.TRUTH.items() if k not in popfit.PER_GROUP} | {f"{k}[{u}]": popfit.TRUTH[k] for k in popfit.PER_GROUP for u in "ab"}
    t |= {"M[b]": -19.0, "gamma": 0.05}
    b = hostbias.distance_bias(t, d | dict(groups=np.where(far, "b", "a")), edges=EDGES)
    assert np.allclose(b["dmu"], 0.05 * shares(d), atol=1e-12)


def test_wrong_input_is_refused(fitted):
    s, f = fitted
    d, t = hubble(), popfit.TRUTH
    for bad in (dict(edges=[0.1, 0.5]), dict(edges=[0.8, 0.1]), dict(edges=[0.05, 0.08, 0.9]), dict(edges=EDGES, counterfactual=dict(tau0=0.1)),
                dict(edges=EDGES, reference=9), dict(edges=EDGES, host_term=np.zeros(3)), dict(edges=EDGES, z=d["z"][:5]), {}):
        with pytest.raises(ValueError):
            hostbias.distance_bias(t, d, **bad)
    with pytest.raises(ValueError, match="needs data"):
        hostbias.distance_bias(t, z=d["z"], edges=EDGES)
    with pytest.raises(ValueError, match="converge"):
        hostbias.distance_bias(f | dict(converged=False), z=s["z"], edges=EDGES)


def test_a_fit_with_error_scales_templates_and_other_types():
    """The bias of the type Ia supernovae is that of samples drawn from the same fit; the free distance scale is no part of it."""
    w = popfit.world(3000, "deep", seed=4, gamma=0.06, noise=1.4, stated=1 / 1.4, correlated=False, contam=(0.02, 0.05))
    T, names = popfit.distance_templates(w["z"], [0.0, 0.4, 0.6, 2.0])
    f = popfit.fit(**popfit.inputs(w), other=True, fit_errors="all", templates=T, template_names=names, n_start=1)
    edges = np.quantile(w["z"], [0, 0.35, 0.7, 1])
    b = hostbias.distance_bias(f, z=w["z"], edges=edges, alpha=0.13, beta=3.1)
    j, shift = np.clip(np.digitize(w["z"], edges) - 1, 0, 2), T[:, 0] @ [f["params"][f"t[{k}]"] for k in names]
    r, k = [], []
    for seed in range(12):
        s = popfit.simulate(f, seed=seed)
        good = ~s["is_other"] & np.isfinite(s["mB"])
        r.append((s["mB"] - w["mu"] - shift + 0.13 * s["x1"] - 3.1 * s["c"])[good])
        k.append(j[good])
    r, k = np.concatenate(r), np.concatenate(k)
    mean, err = np.array([r[k == i].mean() for i in range(3)]), np.array([r[k == i].std() / np.sqrt((k == i).sum()) for i in range(3)])
    assert (np.abs(b["dmu"] - (mean - mean[0]))[1:] < 3.5 * np.hypot(err, err[0])[1:]).all()
    assert f["params"]["err_scale"] > 1.2 and sum(any(t in n for n in b["notes"]) for t in ("fitted scales", "no part of dmu", "alone")) == 3
    # new data: the scale goes with the model, the templates stay behind; alternatives are refused
    d = {q: w[q] for q in ("cov", "mu", "p_low")} | dict(selection=w["selection"], z=w["z"])
    n = hostbias.distance_bias(f, d, edges=edges, alpha=0.13, beta=3.1)
    assert np.abs(n["dmu"] - b["dmu"]).max() < 0.004
    with pytest.raises(ValueError, match="alternatives"):
        hostbias.distance_bias(f, d | dict(alt=popfit.redshift_alternatives(w["z"], 0.03, prior="volume"), mu=None), edges=edges)

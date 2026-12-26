"""Offline tests of the parts of sncandler.popfit that allow a second kind of supernova, wrong light-curve errors, and nuisance templates.
All samples are SYNTHETIC.

Run: python -m pytest -q tests/test_popfit_kinds.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sncandler import popfit as P

FREE = dict(limit=False, c_window=None, x1_window=None)
ALL = ("mB", "x1", "c")
SECOND = {"other.M": -18.4, "other.x1": -0.3, "other.c": 0.15, "other.lsm": np.log(0.7), "other.lsx": np.log(1.5), "other.lsc": np.log(0.15), "other.rho": 0.3}


def model_of(d, other=None, prior=None, names=None, **k):
    """The data and the layout that fit makes from its arguments."""
    D = P._Data(**d)
    return D, P._Layout(D.q, D.groups, host_names=D.basis.names, basis=D.basis, other=P._second_kind(other, D), templates=P._template_spec(D, names, prior), **k)


def photoz(n, seed=1, K=5, **k):
    w = P.world(n, "deep", seed=seed, photo_z=(0.02, 0.04), **k)
    return {**P.inputs(w), "mu": None, "alt": P.redshift_alternatives(w["z"], w["z_err"], w["dy_dz"], K, prior="volume")}, w


# ------------------------------------------------------------------ the likelihood
def test_density_and_kept_fraction_of_the_second_kind():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3)) * np.array([0.5, 1.0, 0.1])[:, None]
    C, r = A @ A.T, np.array([0.3, -0.5, 0.05])
    V = np.array([C[i, j] for i, j in P.SIX])[:, None]
    assert np.isclose(P._log_normal(r[:, None], V)[0][0], stats.multivariate_normal.logpdf(r, cov=C), atol=1e-12)
    # the kept fraction against a fine sum over magnitude and colour; one row per case
    lim, k_c, width = np.array([23.3, 23.3, 22.0, np.inf, 23.3, 23.3]), np.array([0, 0.8, -1.5, 0, 0.5, 0]), np.array([0.35, 0.1, 0.35, 0, 0.35, 0.35])
    lo, hi = np.array([-0.3, -0.2, -0.3, -0.3, -np.inf, 0.9]), np.array([0.3, np.inf, 0.3, 0.3, np.inf, 1.0])
    D = P._Data(np.full(6, 24.0), np.zeros(6), np.zeros(6), np.tile(np.diag([0.05, 0.3, 0.04]) ** 2, (6, 1, 1)), np.full(6, 42.0), groups=np.arange(6), check=False,
                selection={str(i): dict(m_lim=lim[i], k_c=k_c[i], width=width[i], c_window=(lo[i], hi[i]), x1_window=(-2, 1)) for i in range(6)})
    m, V = np.tile([[-18.5], [-0.3], [0.15]], 6), np.tile(np.array([0.5, 0, 0.04, 2.2, 0, 0.025])[:, None], 6)
    got, G = P._normal_selected(D, m, V)
    y, c = np.linspace(-6, 6, 1201)[:, None], np.linspace(-1.6, 1.6, 3201)
    p = stats.multivariate_normal.pdf(np.stack(np.broadcast_arrays(y, c), -1), [0, 0], [[0.5, 0.04], [0.04, 0.025]])
    for i in range(6):
        kept = stats.norm.cdf((lim[i] - 42 + 18.5 - y - k_c[i] * (c + 0.15)) / width[i]) if width[i] else 1.0
        kept = p * kept * ((c + 0.15 > lo[i]) & (c + 0.15 < hi[i]))
        want = kept.sum() * 0.01 * 0.001 * np.diff(stats.norm.cdf(([-2 + 0.3, 1 + 0.3]) / np.sqrt(2.2)))[0]
        assert np.isclose(np.exp(got[i]), want, rtol=4e-3), i
    for a, step in ((m, 1e-4), (V, 1e-5)):                         # derivatives
        for j in range(len(a)):
            e = np.zeros_like(a)
            e[j] = step
            up, dn = (P._normal_selected(D, m + s * e if a is m else m, V + s * e if a is V else V)[0] for s in (1, -1))
            assert a is V and j in (1, 4) or np.allclose((up - dn) / (2 * step), G[j if a is m else 3 + j], atol=1e-5), j


CASES = [("near and deep", "selected", "linear"), ("near and deep", "before", "linear"), ("photo-z", "selected", "linear"), ("photo-z", "before", ("step", 0.1)), ("photo-z", "selected", ("with_z", 0.4))]


@pytest.mark.parametrize("sample, prior, basis", CASES)
def test_gradient(sample, prior, basis):
    rng = np.random.default_rng(3)
    if sample == "photo-z":
        d, w = photoz(50, host="linear", logm_err=0.3, **FREE)
        T = np.zeros((50, 5, 3, 2))
        T[:, :, 0, 0], T[:, :, :, 1] = np.nan_to_num(d["alt"]["z"]) > 0.4, rng.normal(size=(50, 5, 3)) * 0.05
    else:
        w = P.world(40, ("near", "deep"), seed=2, c_window=None, x1_window=None)
        d = P.inputs(w)
        T = rng.normal(size=(80, 3, 2)) * np.array([0.1, 0.3, 0.03])[:, None]
    n = len(w["mB"])
    p = rng.random(n)
    p[:5], p[5:15] = 1, np.nan                                    # certain, and unknown
    D, lay = model_of({**d, "p_ia": p, "templates": T, "host_basis": basis}, dict(slope_z=0.3, calibrate=True, prior=prior), prior=[[0.01, 0.004], [0.004, 0.02]], fit_errors=ALL,
                   fit_selection=("m_lim", "width") if sample != "photo-z" else ())
    s = lay.table(2, D.hs)
    t = P._start(D, lay, 0) + 0.5 * s * rng.normal(size=lay.K)
    g, f = P._evaluate(t, D, lay)[1], lambda e: P._evaluate(t + e, D, lay)[0]
    num = np.array([(8 * (f(e) - f(-e)) - f(2 * e) + f(-2 * e)) / (12 * e.sum()) for e in np.diag(1e-3 * s)])
    assert np.abs((g - num) * s).max() < 1e-7 * np.abs(g * s).max()


@pytest.mark.parametrize("prior", ["selected", "before"])
def test_draws_and_likelihood_are_the_same_model(prior):
    """At the true parameters the mean slope of ln L over drawn supernovae is zero, for every parameter: only then does the likelihood integrate to one
    for all of them.  Two kinds, scaled errors, templates, redshift alternatives and a selection at once."""
    d, w = photoz(6000, seed=4, K=3)
    T, names = P.distance_templates(d["alt"]["z"], 3)
    d |= dict(p_ia=np.where(w["z"] < 0.4, 0.8, np.nan), templates=T, z=w["z"])
    truth = {**P.TRUTH, "gamma": 0.05, "r": 0.6, **SECOND, "other.a": 0.5, "other.q0": -1.5, "other.q": 0.7, "le_m": 0.3, "le_x": 0.2, "le_c": -0.2, "p.A": 0.4, "p.B": 0.8} \
        | {f"t[{k}]": v for k, v in zip(names, (0.1, -0.05))}
    s = P.simulate(truth, data=d | dict(other=dict(prior=prior, slope_z=0.4), template_names=names), seed=1)
    assert s["kept"].all() and 0.05 < s["is_other"].mean() < 0.4 and s["fit_errors"] == ALL
    D, lay = model_of({k: v for k, v in P.inputs(s).items() if k not in P.OPTIONS}, s["other"], names=names, fit_errors=ALL)
    S = P._evaluate(np.array([truth[k] for k in lay.names]), D, lay, scores=True)
    pull = S[1].mean(1) / (S[1].std(1) / np.sqrt(D.n))
    assert np.abs(pull).max() < 4, dict(zip(lay.names, pull.round(1)))
    assert abs((1 - S[2]).mean() - s["is_other"].mean()) < 4 * np.sqrt(0.2 / 6000) and S[2][s["is_other"]].mean() < 0.5 < S[2][~s["is_other"]].mean()


def test_certain_types_and_switched_off_parts_change_nothing():
    w = P.world(200, "deep", seed=5, gamma=0.05, r=0.8)
    d = P.inputs(w)
    D, lay = model_of(d)
    t = np.array([w["truth"][k] for k in lay.names])
    want = P._evaluate(t, D, lay)
    D1, lay1 = model_of({**d, "p_ia": 1.0})
    assert lay1.other is None and P._evaluate(t, D1, lay1)[0] == want[0]
    few = np.ones(200)
    few[:3] = 0.5                                                 # three uncertain rows: all others keep their value exactly
    D2, lay2 = model_of({**d, "p_ia": few}, fit_errors=ALL)
    t2 = np.array([{**w["truth"], **SECOND}.get(k, 0.0) for k in lay2.names])
    a, b = P._evaluate(t, D, lay, scores=True), P._evaluate(t2, D2, lay2, scores=True)
    assert np.allclose(a[0][3:], b[0][3:], atol=1e-12) and (b[2][3:] == 1).all() and (b[2][:3] < 1).all()
    f, g = P.fit(**d, n_start=1), P.fit(**d, p_ia=np.ones(200), n_start=1)
    assert f["nll"] == g["nll"] and f["err"] == g["err"] and "p_ia_post" not in g and any("no second kind was fitted" in q for q in g["notes"])


# ------------------------------------------------------------------ fits
def test_other_types_no_longer_pass_for_a_dust_difference():
    """2 % and 6 % of the rows are 0.9 mag fainter and red.  The plain fit loses the step, the mixture does not, with or without a classifier."""
    w = P.world(4000, "deep", seed=6, gamma=0.08, r=0.8, contam=(0.02, 0.06), **FREE)
    d = P.inputs(w)
    assert abs(w["is_other"].mean() - w["share_other"].mean()) < 0.01
    plain, stated, free = (P.fit(**d, **k, n_start=1) for k in ({}, dict(p_ia=1 - w["share_other"]), dict(other=True)))
    assert plain["params"]["gamma"] < 0.08 - 3 * free["err"]["gamma"] and plain["params"]["r"] > 0.8 + 3 * free["err"]["r"]
    for f in (stated, free):
        assert f["converged"] and abs(f["params"]["gamma"] - 0.08) < 3 * f["err"]["gamma"] and abs(f["params"]["r"] - 0.8) < 3 * f["err"]["r"]
        assert abs(f["params"]["other.sm"] - 0.7) < 3 * f["err"]["other.sm"] and abs(f["other_share"] - w["is_other"].mean()) < 0.012
        assert f["p_ia_post"][w["is_other"]].mean() < 0.5 < 0.97 < f["p_ia_post"][~w["is_other"]].mean() and not f["notes"][:-1]
    half = P.fit(**d, p_ia=1 - w["share_other"] / 2, n_start=1)     # a classifier that knows of half of them only
    assert any("the data say" in q and "calibrate" in q for q in half["notes"])
    odds = [np.log(np.mean(k) / (1 - np.mean(k))) for k in (w["is_other"][w["host_true"] == h] for h in (0, 1))]
    assert abs(free["params"]["other.q0"] - odds[0]) < 3 * free["err"]["other.q0"] and abs(free["params"]["other.q"] - odds[1] + odds[0]) < 3 * free["err"]["other.q"]
    t = P.decompose(free)["table"]
    assert np.isfinite(t.value).all()


def test_pure_sample_with_a_free_share():
    w = P.world(2500, "deep", seed=7, gamma=0.05, **FREE)
    a, b = P.fit(**P.inputs(w), n_start=1), P.fit(**P.inputs(w), other=True, n_start=1)
    assert b["other_share"] < 0.01 and abs(a["params"]["gamma"] - b["params"]["gamma"]) < 0.3 * a["err"]["gamma"] and a["nll"] - b["nll"] < 10
    assert any("second kind" in q for q in b["notes"])


def test_calibration_of_a_classifier():
    """The odds of the classifier are wrong, and it does not know that hosts of class 1 hold more of the other types."""
    w = P.world(4000, "deep", seed=8, gamma=0.05, contam=(0.05, 0.2), **FREE)
    odds = np.log(0.88 / 0.12) + 3 * (np.random.default_rng(1).normal(size=4000) + 3 * ~w["is_other"]) - 4.5
    f = P.fit(**P.inputs(w), p_ia=1 / (1 + np.exp(-(odds - 0.5) / 0.7)), other=dict(calibrate=True), n_start=1)
    for k, v in {"p.B": 0.7, "other.q": np.log(0.2 / 0.8) - np.log(0.05 / 0.95), "gamma": 0.05, "other.M": -18.4}.items():
        assert abs(f["params"][k] - v) < 3 * f["err"][k], k


def test_scale_of_the_errors():
    w = P.world(5000, "deep", seed=9, gamma=0.05, noise=1.3, stated=1 / 1.3, **FREE)
    d = P.inputs(w)
    a, b = P.fit(**d, n_start=1), P.fit(**d, fit_errors=ALL, n_start=1)
    for k in ("m", "x", "c"):
        assert abs(b["params"][f"err_scale_{k}"] - 1.3) < 3 * b["err"][f"err_scale_{k}"]
    assert a["params"]["alpha"] < 0.15 - 4 * a["err"]["alpha"] and abs(b["params"]["alpha"] - 0.15) < 3 * b["err"]["alpha"] and a["nll"] - b["nll"] > 20
    same = P.fit(**{**d, "cov": np.tile(w["cov"].mean(0), (5000, 1, 1))}, fit_errors="x1", n_start=1)                # all errors alike: nothing to learn a scale from
    assert any("scale of the x1 errors is not measured" in q for q in same["notes"]) and not any("is not measured" in q for q in b["notes"])
    assert any("follow the distance" in q for q in b["notes"])    # a caution: a population that widens with distance would look the same
    two = P._Layout(1, ["a", "b"], fit_errors=("c",))             # every survey has its own
    assert two.names[-2:] == ["le_c[a]", "le_c[b]"]


def test_templates():
    w = P.world(4000, "deep", seed=10, gamma=0.05, **FREE)
    k = np.random.default_rng(0).random(4000) < np.where(w["host_true"] > 0.5, 1.15 - w["z"], w["z"] + 0.1)              # the host mix changes with redshift
    d = P.inputs(w | dict(kept=k))
    z = d["z"]
    d["mu"] = d["mu"] + 0.4 * (z - 0.5)
    T, names = P.distance_templates(z, [0.0, 0.35, 0.5, 0.65, 0.9])
    assert T.shape == (len(z), 3, 3) and (T[:, 1:] == 0).all() and np.array_equal(T[:, 0].sum(1), (z >= 0.35).astype(float))
    plain, f = P.fit(**d, n_start=1), P.fit(**d, templates=T, template_names=names, n_start=1)
    assert abs(f["params"]["gamma"] - 0.05) < 3 * f["err"]["gamma"] < 1.5 * abs(plain["params"]["gamma"] - 0.05)
    assert abs(f["params"]["t[z 0.65-0.9]"] + 0.4 * (z[z > 0.65].mean() - z[z < 0.35].mean())) < 3 * f["err"]["t[z 0.65-0.9]"]
    tight = P.fit(**d, templates=T, template_names=names, template_prior=1e-7, n_start=1)
    assert np.isclose(tight["nll"], plain["nll"], atol=1e-6) and np.isclose(tight["err"]["gamma"], plain["err"]["gamma"], rtol=1e-6)
    one = P.fit(**d, templates=np.ones((len(z), 3, 1)) * [[1.0], [0.0], [0.0]], n_start=1)                       # the same as M
    assert not one["converged"] and any("mainly" in q and "t[0]" in q and "M" in q for q in one["notes"])


def test_a_template_that_follows_the_host():
    """A shift that looks exactly like the step.  Free, it takes the step; with a prior of 0.03 mag the error of the step holds these 0.03 mag."""
    d = P.inputs(P.world(2500, "deep", seed=10, gamma=0.05, logm_err=0.0, **FREE))
    T = np.zeros((2500, 3, 1))
    T[:, 0, 0] = d["p_low"]
    plain, free, held = P.fit(**d, n_start=1), P.fit(**d, templates=T, template_names=["copy"], n_start=1), P.fit(**d, templates=T, template_prior=0.03, n_start=1)
    assert not free["converged"] and any("templates take most of what the data say on gamma" in q for q in free["notes"])
    assert all(np.isclose(held[k]["gamma"], np.hypot(0.03, plain["err"]["gamma"]), rtol=0.02) for k in ("err_hessian", "err_sandwich"))
    b = P.bootstrap(held, n_boot=30)
    assert 0.02 < b["sd"]["gamma"] < 0.045 and b["n_failed"] == 0


# ------------------------------------------------------------------ the other functions
def test_everything_at_once_and_new_data():
    d, w = photoz(1500, seed=11, K=3, contam=(0.05, 0.1), noise=1.2, stated=1 / 1.2, **FREE)
    T, names = P.distance_templates(d["alt"]["z"], 3)
    f = P.fit(**d, other=True, fit_errors=ALL, templates=T, template_names=names, template_prior=0.05, n_start=1)
    assert f["converged"] and f["alt_posterior"].shape == (1500, 3) and np.allclose(f["alt_posterior"].sum(1), 1)
    s = P.simulate(f, seed=1)
    assert abs(s["is_other"].mean() - f["other_share"]) < 0.02 and s["templates"].shape == T.shape and np.allclose(s["templates"], T)
    assert abs(np.std(s["x1"]) / np.std(d["x1"]) - 1) < 0.06 and abs(np.std(s["mB"] - w["mu"]) / np.std(d["mB"] - w["mu"]) - 1) < 0.08
    again = P.fit(**P.inputs(s), n_start=1)
    assert again["names"] == f["names"] and abs(again["params"]["gamma"] - f["params"]["gamma"]) < 5 * f["err"]["gamma"]
    b = P.bootstrap(f, n_boot=3)
    assert b["n_failed"] == 0 and len(b["draws"]) == 3
    e, v = photoz(600, seed=12, K=3, contam=(0.05, 0.1), noise=1.2, stated=1 / 1.2, **FREE)
    U = P.distance_templates(e["alt"]["z"], [0, *(float(q.split("-")[0][2:]) for q in names), 2])[0]
    t = P.transfer(f, {**e, "templates": U}, n_sim=40)
    assert t["p"] > 1e-3 and any("both kinds" in q for q in t["notes"]) and any("error scales" in q for q in t["notes"])
    assert P.transfer(f, {**e, "templates": U, "p_ia": np.full(600, 0.2)}, n_sim=40)["p"] < 1e-2                          # a wrong share does not pass
    with pytest.raises(ValueError, match="templates"):
        P.transfer(f, e, n_sim=40)


def test_what_the_model_lacks_is_refused():
    d = P.inputs(P.world(400, seed=13, **FREE))
    fixed = {k: v for k, v in P.TRUTH.items() if k != "M"}
    plain, typed = P.fit(**d, fixed=fixed, n_start=1), P.fit(**d, p_ia=np.full(400, 0.9), fixed=fixed | SECOND, n_start=1)
    for f, extra, why in ((plain, dict(p_ia=np.full(400, 0.9)), "no second kind"), (plain, dict(templates=np.ones((400, 3, 1))), "does not have"), (typed, {}, "give p_ia")):
        with pytest.raises(ValueError, match=why):
            P.simulate(f, data=d | extra)
        with pytest.raises(ValueError, match=why):
            P.transfer(f, d | extra, n_sim=40)
    for k, why in ((dict(p_ia=np.full(400, 1.2)), "between 0 and 1"), (dict(other="yes"), "other is True"), (dict(other=dict(speed=1)), "other is True"),
                   (dict(p_ia=np.zeros(400)), "0 for every"), (dict(other=dict(calibrate=True)), "calibrate needs"), (dict(other=dict(prior="after")), "before"),
                   (dict(fit_errors=("z",)), "fit_errors takes"), (dict(templates=np.ones((400, 2, 1))), "need"), (dict(templates=np.zeros((400, 3, 1))), "zero for every"),
                   (dict(template_prior=0.1), "need templates"), (dict(templates=np.ones((400, 3, 2)), template_prior=np.ones((2, 2))), "singular"), (dict(n_jobs=0), "n_jobs")):
        with pytest.raises(ValueError, match=why):
            P.fit(**d, **k)
    for bad in ([0.1, 0.5], [0.5, 0.1, 0.9], [0.0, 0.001, 2.0], 1):
        with pytest.raises(ValueError):
            P.distance_templates(d["z"], bad)


def test_processes_hold_everything(monkeypatch):
    """The sum over two processes, with a prior, fitted limits that differ between the supernovae, two surveys, templates and a second kind."""
    d = P.inputs(P.world(150, ("near", "deep"), seed=15))
    d["selection"] = {u: dict(q, m_lim=q["m_lim"] + 0.1 * np.sin(np.arange(300))) for u, q in d["selection"].items()}
    D, lay = model_of({**d, "p_ia": np.linspace(0.3, 1, 300), "templates": np.random.default_rng(1).normal(size=(300, 3, 2)) * 0.05}, prior=[0.02, 0.05], fit_errors="all",
                      fit_selection=("m_lim", "width"))
    t = P._start(D, lay, 0) + 0.5 * lay.table(2, D.hs)
    monkeypatch.setattr(P, "BLOCK", 100)
    workers = P._workers({"all": D}, lay, 2)
    try:
        a, b = P._evaluate(t, D, lay), P._evaluate(t, D, lay, workers=(workers, "all"))
    finally:
        for q in workers:
            q.shutdown()
    assert a[0] == b[0] and np.array_equal(a[1], b[1])            # the same pieces, added in the same order


def test_large_samples_and_processes(monkeypatch):
    """The start on a part of the sample, and the sum over processes, end at the same fit."""
    w = P.world(2500, "deep", seed=14, gamma=0.05, contam=(0.1, 0.1), **FREE)
    d = P.inputs(w)
    want = P.fit(**d, other=True, fit_errors="c")
    monkeypatch.setattr(P, "LARGE", 2000)
    monkeypatch.setattr(P, "N_START", 600)
    evaluate, calls = P._evaluate, []
    monkeypatch.setattr(P, "_evaluate", lambda theta, D, *a, **k: calls.append(D.n) or evaluate(theta, D, *a, **k))
    part = P.fit(**d, other=True, fit_errors="c")
    assert len(part["starts"]) == 2 and 600 <= min(calls) < 700 and calls.count(2500) < 2 * len(part["names"]) + 12         # one Hessian and a few steps, not a search
    both = P.fit(**d, other=True, fit_errors="c", n_jobs=2)
    for f in (part, both):
        assert f["converged"] and np.isclose(f["nll"], want["nll"], atol=1e-3)
        assert all(abs(f["params"][k] - want["params"][k]) < 0.05 * want["err"][k] and np.isclose(f["err"][k], want["err"][k], rtol=0.02) for k in f["names"])
    assert part["params"] == both["params"] and part["err"] == both["err"]


def test_bootstrap_starts_from_a_newton_step(monkeypatch):
    """A draw needs few evaluations, leaves out what it did not draw, ends where a search from the fit ends, and is the same in two processes."""
    f = P.fit(**P.inputs(P.world(1000, "near", seed=9)), n_start=1)
    evaluate, calls = P._evaluate, []
    monkeypatch.setattr(P, "_evaluate", lambda theta, D, *a, **k: calls.append(D.n) or evaluate(theta, D, *a, **k))
    b = P.bootstrap(f, n_boot=8, seed=1)
    assert b["n_failed"] == 0 and sum(calls) < 4 * 8 * 1000
    monkeypatch.undo()
    pd.testing.assert_frame_equal(b["draws"], P.bootstrap(f, n_boot=8, seed=1, n_jobs=2)["draws"], check_exact=True)
    D, lay, F = f["_data"], f["_layout"], f["_free"]
    w = np.random.default_rng(1).multinomial(1000, np.ones(1000) / 1000).astype(float)
    r = P._minimise(lambda u: P._project(P._evaluate(F.full(u), D, lay, w), F), f["_u"], *f["_range"], f["_scale"])
    assert all(abs(b["draws"].iloc[0] - r.x) < 0.1 * np.array([f["err"][k] for k in f["names"]]))
    with pytest.raises(ValueError, match="n_jobs"):
        P.bootstrap(f, n_boot=2, n_jobs=0)


def test_a_part_that_misleads_does_not_decide(monkeypatch):
    """Almost no dust: the part of the sample leads to a flat place that is no minimum.  The fit then starts anew with all rows."""
    d = P.inputs(P.world(900, "near", seed=4, lt0=np.log(0.005)))
    want = P.fit(**d, n_start=1)
    monkeypatch.setattr(P, "LARGE", 500)
    monkeypatch.setattr(P, "N_START", 300)
    finish, ok = P._finish, []
    monkeypatch.setattr(P, "_finish", lambda *a: (lambda o: ok.append(o["converged"]) or o)(finish(*a)))
    got = P.fit(**d, n_start=1)
    assert ok[0] is False and ok[-1] is True and want["converged"] and got["converged"] and abs(got["nll"] - want["nll"]) < 0.01 and got["at_bound"] == want["at_bound"]


@pytest.mark.parametrize("seed", [7, 11])
def test_a_part_does_not_pick_the_lesser_of_two_solutions(monkeypatch, seed):
    """Little dust: the likelihood has two maxima, and the part leads to the lower one, where the fit converges but leaves dust terms unmeasured."""
    d = P.inputs(P.world(900, "near", seed=seed, lt0=np.log(0.012)))
    want = P.fit(**d)
    monkeypatch.setattr(P, "LARGE", 500)
    monkeypatch.setattr(P, "N_START", 300)
    got = P.fit(**d)
    assert got["converged"] and got["nll"] < want["nll"] + 0.01


def test_a_variant_from_a_fit_costs_less(monkeypatch):
    """warm=f: the same answer as from the usual starts, in less than half the evaluations."""
    d = P.inputs(P.world(1200, "near", seed=5, gamma=0.04, r=0.8))
    f, evaluate, calls = P.fit(**d), P._evaluate, []
    monkeypatch.setattr(P, "_evaluate", lambda *a, **k: calls.append(1) or evaluate(*a, **k))
    cold = P.fit(**d, dust_shape=2)
    n, _ = len(calls), calls.clear()
    warm = P.fit(**d, dust_shape=2, warm=f)
    assert len(calls) < 0.55 * n and warm["converged"] and abs(warm["nll"] - cold["nll"]) < 1e-4
    assert all(abs(warm["params"][k] - cold["params"][k]) < 0.01 * cold["err"][k] and np.isclose(warm["err"][k], cold["err"][k], rtol=0.01) for k in cold["names"])

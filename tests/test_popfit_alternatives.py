"""Offline tests of the parts of sncandler.popfit that average each supernova over alternatives (redshifts, candidate hosts), let the
quantities follow other functions of the host, and take a selection per supernova.  All samples are SYNTHETIC.

Run: python -m pytest -q tests/test_popfit_alternatives.py
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from scipy import integrate, stats

from sncandler import popfit as P
from sncandler.sky import COSMO

HAS_SNCOSMO = importlib.util.find_spec("sncosmo") is not None
FREE = dict(limit=False, c_window=None, x1_window=None)


def theta_of(lay, truth):
    """Parameters of a layout: those of truth, 0 for slopes it does not name."""
    return np.array([truth.get(k, P.TRUTH.get(k, 0.0)) for k in lay.names])


def layout(D, **k):
    return P._Layout(D.q, D.groups, host_names=D.basis.names, basis=D.basis, **k)


def photoz(n, seed=1, photo_z=(0.02, 0.04), **k):
    """(arguments of fit without mu, the world) for a SYNTHETIC sample with photometric redshifts."""
    w = P.world(n, "deep", seed=seed, photo_z=photo_z, **k)
    return {**P.inputs(w), "mu": None}, w


def redshifts(w, n=9, **k):
    return P.redshift_alternatives(w["z"], w["z_err"], w["dy_dz"], n, prior="volume", **k)


# ------------------------------------------------------------------ alternatives
def test_one_alternative_is_the_plain_likelihood():
    w = P.world(150, "deep", seed=3, gamma=0.05, r=0.9)
    i = P.inputs(w)
    D = P._Data(**i)
    lay = layout(D)
    t = theta_of(lay, w["truth"])
    want = P._evaluate(t, D, lay, scores=True)
    exact = P.redshift_alternatives(w["z"], 0.0, (0.0, 2.0, -1.3))
    assert (np.isfinite(exact["weight"]).sum(1) == 1).all() and not exact["cov_add"][:, 0].any() and not exact["dy"][:, 0].any()
    thrice = dict(weight=np.tile([0.5, 0.2, 7.0], (150, 1)), mu=np.tile(w["mu"][:, None], (1, 3)))         # three times the same, on any scale of the weights
    for alt in (exact | dict(mu=w["mu"][:, None] * np.ones(9)), thrice, dict(weight=np.ones((150, 1)), p_low=w["p_low"][:, None])):
        A = P._Data(**{**i, **{k: None for k in ("mu", "p_low") if k in alt}}, alt=alt)
        got = P._evaluate(t, A, lay, scores=True)
        assert np.allclose(got[0], want[0], atol=1e-10) and np.allclose(got[1], want[1], atol=1e-7)
        assert np.allclose(P._pulls(t, A, lay), P._pulls(t, D, lay), atol=1e-8)
    assert np.allclose(P._alt_posterior(t, P._Data(**{**i, "mu": None}, alt=thrice), lay), np.array([0.5, 0.2, 7.0]) / 7.7)


def test_nine_redshifts_equal_the_integral_over_redshift():
    """Numerator and selected fraction of each supernova against a fine sum over the true redshift, with the exact mu(z), the shift of the light curve
    and of the windows at every step, made from plain rows alone."""
    d, w = photoz(40, seed=5, gamma=0.04, r=0.8)
    A = P._Data(**d, alt=redshifts(w))
    lay = layout(A)
    t = theta_of(lay, {"gamma": 0.04, "r": 0.8})
    got = P._evaluate(t, A, lay, scores=True)[0]
    q = np.linspace(-5, 5, 301)
    for i in range(0, 40, 4):
        z = w["z"][i] + w["z_err"][i] * q
        z = z[z > 0.002]
        vol = COSMO.comoving_mpc(z) ** 2 / np.sqrt(0.3 * (1 + z) ** 3 + 0.7) * (1 + z) ** 0.5
        p = stats.norm.pdf(z, w["z"][i], w["z_err"][i]) * vol
        dy = np.array([0.0, 2.0, -1.3])[:, None] * (z - w["z"][i])
        y = np.array([w["mB"][i], w["x1"][i], w["c"][i]])[:, None] + dy
        f, s = 0.0, 0.0
        for k in range(len(z)):                                   # a plain supernova at each redshift, with the windows moved like its values
            D = P._Data(*y[:, k:k + 1], w["cov"][i:i + 1], COSMO.mu(z[k:k + 1]), w["sigma_mu"][i:i + 1], p_low=w["p_low"][i:i + 1], check=False,
                        selection=dict(m_lim=23.3, width=0.35, c_window=np.array([-0.3, 0.3]) + dy[2, k], x1_window=np.array([-3, 3]) + dy[1, k]))
            F = lay.local(t, D.gi[D.obj], D.H)
            m, V = P._moments(F, D.Cr, D.vr)
            f += p[k] * np.exp(D.lw + P._log_density(D.y0 - m, V, F[8], F[7])[0]).sum()
            s += p[k] * np.exp(D.lw + P._log_selected(D, m, V, F[8], F[7])[0]).sum()
        want = np.log(f / s) + stats.norm.logcdf((23.3 - w["mB"][i]) / 0.35)
        assert abs(got[i] - want) < 5e-3, i


def test_selected_fraction_with_alternatives_equals_monte_carlo():
    """The kept share of supernovae drawn from the alternatives, judged on the values a fit at the wrong redshift reports."""
    alt = dict(weight=[[0.7, 0.3]], mu=[[42.3, 43.1]], dy=[[[0.05, 0.1, -0.04], [0.0, -0.3, 0.12]]], p_low=[[1.0, 0.2]],
               cov_add=np.array([[0.02 * np.eye(3), np.outer([-0.2, 0.05, -0.05], [-0.2, 0.05, -0.05])]]))
    C = np.diag([0.05, 0.3, 0.04])[None] ** 2
    D = P._Data([23.0], [0.0], [0.0], C, alt=alt, selection=dict(m_lim=23.3, width=0.35, k_c=0.5, c_window=(-0.2, 0.25), x1_window=(-2.0, 2.0)))
    D.tight[:] = True
    lay = layout(D)
    truth = {**P.TRUTH, "gamma": 0.2, "r": 0.8}
    t = theta_of(lay, truth)
    F = lay.local(t, D.gi[D.obj], D.H)
    m, V = P._moments(F, D.Cr, D.vr)
    p = np.exp(D.lw + P._log_selected(D, m, V, F[8], F[7])[0]).sum()
    rng, N = np.random.default_rng(0), 1_000_000
    k = (rng.random(N) < 0.3).astype(int)
    H = rng.random(N) < np.array([1.0, 0.2])[k]
    x, u, E = -0.4 + 0.6 * H + 0.9 * rng.normal(size=N), -0.05 + 0.04 * rng.normal(size=N), 0.08 * rng.exponential(size=N)
    y = np.array([-19.3 + np.array([42.3, 43.1])[k] + 0.2 * H - 0.15 * x + 2 * u + (3 + 0.8 * H) * E + 0.1 * rng.normal(size=N), x, u + E])
    y += np.array([0.05, 0.3, 0.04])[:, None] * rng.normal(size=(3, N))
    y += np.where(k == 0, np.sqrt(0.02) * rng.normal(size=(3, N)), np.array([-0.2, 0.05, -0.05])[:, None] * rng.normal(size=N))
    y -= np.array(alt["dy"][0]).T[:, k]
    kept = (y[0] + 0.5 * y[2] + 0.35 * rng.normal(size=N) < 23.3) & (y[2] > -0.2) & (y[2] < 0.25) & (np.abs(y[1]) < 2)
    assert abs(p - kept.mean()) < 4 * np.sqrt(p * (1 - p) / N) + 1e-3 * p


BASES = [dict(), dict(host_basis=("hinge", -0.2, 0.4)), dict(host_basis=("step", 0.1)), dict(host_basis=("with_z", 0.4)),
         dict(host_basis=lambda h, z: np.column_stack([np.tanh(h[:, 0]), h[:, 0] * z]), host_names=("bend", "hz"))]


@pytest.mark.parametrize("basis", BASES)
def test_gradient_with_alternatives_and_host_shapes(basis):
    d, w = photoz(60, host="linear", logm_err=0.3, **FREE)
    D = P._Data(**d, alt=redshifts(w, 5), **basis)
    lay = layout(D, depends=P.DEPENDS + ("width_scatter", "scatter"))
    s = lay.table(2, D.hs)
    t = P._start(D, lay, 0) + s * np.random.default_rng(1).normal(size=lay.K)
    g, f = P._evaluate(t, D, lay)[1], lambda e: P._evaluate(t + e, D, lay)[0]
    num = np.array([(8 * (f(e) - f(-e)) - f(2 * e) + f(-2 * e)) / (12 * e.sum()) for e in np.diag(1e-3 * s)])
    assert np.abs((g - num) * s).max() < 1e-7 * np.abs(g * s).max()


def test_gradient_of_limits_given_per_supernova():
    d, w = photoz(60, seed=4)
    z = w["z"]
    d["selection"] = dict(d["selection"], m_lim=23.5 - 0.3 * z, k_c=-1 + z, width=0.3 + 0.1 * z)
    D = P._Data(**d, alt=redshifts(w, 5))
    lay = layout(D, fit_selection=("m_lim", "width"))
    s = lay.table(2, D.hs)
    t = P._start(D, lay, 0)
    assert np.isclose(t[-2], np.mean(23.5 - 0.3 * z)) and np.isclose(np.exp(t[-1]), np.mean(0.3 + 0.1 * z))
    lim, wid = P._limits(t, D, lay)
    assert np.allclose(lim, 23.5 - 0.3 * z) and np.allclose(wid, 0.3 + 0.1 * z)
    t += s * np.random.default_rng(1).normal(size=lay.K)
    g = P._evaluate(t, D, lay)[1]
    num = np.array([(P._evaluate(t + e, D, lay)[0] - P._evaluate(t - e, D, lay)[0]) / (2 * e.sum()) for e in np.diag(1e-3 * s)])
    assert np.abs((g - num) * s).max() < 1e-3 * np.abs(g * s).max()


def test_pieces_of_a_large_sample_add_up(monkeypatch):
    d, w = photoz(90, seed=6)
    D = P._Data(**d, alt=redshifts(w))
    lay = layout(D)
    t = theta_of(lay, {"gamma": 0.1})
    weight = np.random.default_rng(0).integers(0, 3, 90)
    one = P._evaluate(t, D, lay), P._evaluate(t, D, lay, weight), P._pulls(t, D, lay), P._alt_posterior(t, D, lay)
    monkeypatch.setattr(P, "BLOCK", 200)
    assert len(D.parts()) > 4 and sum(p.N for _, p in D.parts()) == D.N
    many = P._evaluate(t, D, lay), P._evaluate(t, D, lay, weight), P._pulls(t, D, lay), P._alt_posterior(t, D, lay)
    for a, b in zip(one[:2], many[:2]):
        assert np.isclose(a[0], b[0], rtol=1e-12) and np.allclose(a[1], b[1], atol=2e-3)         # the number of colour nodes follows the widest row of a piece
    assert np.allclose(one[2], many[2]) and np.allclose(one[3], many[3]) and np.allclose(many[3].sum(1), 1)


def test_redshift_error_in_sigma_mu_doubles_the_step_and_alternatives_do_not():
    """Hosts of class 1 have photometric redshifts that are twice as uncertain.  No grey step and no dust difference."""
    d, w = photoz(2500, seed=11, photo_z=(0.015, 0.045), **FREE)
    f = P.fit(**d, alt=redshifts(w, 5), n_start=1)
    assert f["converged"] and abs(f["params"]["gamma"]) < 3 * f["err"]["gamma"] and abs(f["params"]["lt"]) < 3 * f["err"]["lt"]
    slope = (COSMO.mu(w["z"] + 1e-3) - COSMO.mu(w["z"] - 1e-3)) / 2e-3
    b = P.fit(**{**d, "mu": w["mu"], "sigma_mu": np.hypot(w["sigma_mu"], slope * w["z_err"])}, n_start=1)
    assert b["params"]["lt"] > 5 * b["err"]["lt"]
    assert any("sigma_mu is too large" in q for q in b["notes"]) and not any("sigma_mu" in q for q in f["notes"])
    z = (f["alt_posterior"] * np.nan_to_num(redshifts(w, 5)["z"])).sum(1)                          # the supernova sharpens its redshift
    assert f["alt_posterior"].shape == (2500, 5) and np.std(z - w["z_true"]) < 0.8 * np.std(w["z"] - w["z_true"])


def test_candidate_hosts_remove_the_dilution_by_wrong_labels():
    """A fifth of the labels is drawn at random.  Given as a second candidate with the class unknown, the step comes back."""
    w = P.world(4000, seed=12, gamma=0.12, logm_err=0.0, **FREE)
    rng, d = np.random.default_rng(2), P.inputs(w)
    share = np.mean(w["p_low"])
    wrong = rng.random(4000) < 0.2
    label = np.where(wrong, rng.random(4000) < share, w["p_low"])
    naive = P.fit(**{**d, "p_low": label}, n_start=1)
    alt = dict(weight=np.tile([0.8, 0.2], (4000, 1)), p_low=np.column_stack([label, np.full(4000, share)]))
    f = P.fit(**{**d, "p_low": None}, alt=alt, n_start=1)
    assert naive["params"]["gamma"] < 0.12 - 2.5 * naive["err"]["gamma"]
    assert abs(f["params"]["gamma"] - 0.12) < 3 * f["err"]["gamma"] and abs(f["params"]["mx"] - 0.6) < 3 * f["err"]["mx"]
    assert f["alt_posterior"][wrong & (label != w["p_low"]), 1].mean() > 0.23 > 0.2 > f["alt_posterior"][~wrong, 1].mean()


# ------------------------------------------------------------------ making alternatives
def test_redshift_alternatives_keep_the_moments():
    z, s, J = np.array([0.15, 0.45, 0.9]), np.array([0.02, 0.058, 0.0]), np.array([0.1, 2.0, -1.3])
    a = P.redshift_alternatives(z, s, J, 9, prior=None)
    w = np.nan_to_num(a["weight"])
    assert np.allclose(w.sum(1), 1) and np.isfinite(a["weight"]).sum(1).tolist() == [9, 9, 1]
    for i in range(2):                                            # mean and covariance of (mu, z) over all pieces against direct sums
        q = z[i] + s[i] * np.linspace(-5, 5, 20001)
        p = stats.norm.pdf(q, z[i], s[i])
        p, mu = p / p.sum(), COSMO.mu(q)
        assert np.isclose(w[i] @ a["z"][i], z[i], atol=1e-6) and np.isclose(w[i] @ a["mu"][i], p @ mu, atol=2e-4)
        v = np.array([mu - p @ mu, np.zeros_like(q), np.zeros_like(q)]).T - J * (q - z[i])[:, None]
        total = np.einsum("k,kij->ij", w[i], a["cov_add"][i])
        r = np.array([a["mu"][i] - p @ mu, np.zeros(9), np.zeros(9)]).T - a["dy"][i]
        assert np.allclose(total + (w[i, :, None] * r).T @ r, (p[:, None] * v).T @ v, rtol=5e-3)
        assert (np.linalg.eigvalsh(a["cov_add"][i]) > -1e-12).all()
    grid = np.linspace(0.01, 1.2, 4001)
    b = P.redshift_alternatives(None, pdf=(grid, stats.norm.pdf(grid, z[1], s[1])), dy_dz=J, prior=None)               # the same law as a table
    assert np.allclose(b["z"][0], a["z"][1], atol=1e-3) and np.allclose(b["cov_add"][0], a["cov_add"][1], atol=1e-3) and np.allclose(b["dy"][0], a["dy"][1], atol=2e-3)


def test_response_that_changes_with_redshift():
    z, s, grid = np.array([0.2, 0.45]), np.array([0.02, 0.04]), np.linspace(0, 1, 11)
    J = np.array([0.1, 2.0, -1.3])
    a, b = (P.redshift_alternatives(z, s, j, 7, prior="volume", z_fit=z + 0.01) for j in (J, (grid, np.tile(J, (11, 1)))))
    assert all(np.allclose(a[k], b[k], atol=1e-6) for k in a)
    bent = P.redshift_alternatives(z, s, (grid, np.column_stack([0 * grid, 40 * (grid - 0.3), 0 * grid - 1])), 7, prior=None)                 # x1 = 20 (z - 0.3)^2 + const.
    q = z[:, None] + s[:, None] * np.linspace(-5, 5, 4001)
    p = stats.norm.pdf(q, z[:, None], s[:, None])
    want = (p * 20 * ((q - 0.3) ** 2 - (z[:, None] - 0.3) ** 2)).sum(1) / p.sum(1)
    assert np.allclose((bent["weight"] * bent["dy"][:, :, 1]).sum(1), want, atol=2e-4)
    with pytest.raises(ValueError, match="table dy_dz"):
        P.redshift_alternatives(z, s, (grid, J), prior=None)


def test_redshift_alternatives_prior_and_outliers():
    a = P.redshift_alternatives(0.45, 0.058, n=9, prior=lambda z: np.exp(5 * z))                       # an exponential prior moves a normal law by 5 s^2
    assert np.isclose(np.nansum(a["weight"] * a["z"]), 0.45 + 5 * 0.058 ** 2, atol=2e-5)
    q = np.linspace(0.1, 0.8, 7001)
    vol = COSMO.comoving_mpc(q) ** 2 / np.sqrt(0.3 * (1 + q) ** 3 + 0.7) * np.sqrt(1 + q) * stats.norm.pdf(q, 0.45, 0.058)
    v = P.redshift_alternatives(0.45, 0.058, n=9, prior="volume")
    assert np.isclose(np.nansum(v["weight"] * v["z"]), integrate.simpson(vol * q, x=q) / integrate.simpson(vol, x=q), atol=2e-5)
    o = P.redshift_alternatives(0.45, 0.02, n=15, outlier=(0.05, 0.15), prior=None)
    assert np.isclose(np.nansum(o["weight"][np.abs(o["z"] - 0.45) > 0.1]), 0.05 * 2 * stats.norm.sf(0.1 / (0.15 * 1.45)), atol=0.01)
    low = P.redshift_alternatives(0.03, 0.03, n=5, prior=None)                                                     # nothing below z = 0
    assert np.nanmin(low["z"]) > 0 and np.isfinite(low["mu"][np.isfinite(low["weight"])]).all()
    for bad in (dict(z=-0.1, z_err=0.1), dict(z=0.1, z_err=-1), dict(z=0.1), dict(z=0.1, z_err=0.1, outlier=(1.0, 0.1)), dict(z=0.1, z_err=0.1, n=0),
                dict(z=None, pdf=([0.1, 0.2], [[0.0, 0.0]])), dict(z=0.1, z_err=0.01, prior=lambda z: 0 * z)):
        with pytest.raises(ValueError):
            P.redshift_alternatives(**dict(prior=None) | bad)
    with pytest.raises(ValueError, match="state prior"):
        P.redshift_alternatives(0.1, 0.01)


def test_merge_alternatives():
    hosts = dict(weight=np.array([[0.7, 0.3], [1.0, np.nan]]), p_low=np.array([[0.0, 1.0], [0.4, np.nan]]))
    z = P.redshift_alternatives([0.3, 0.5], [0.02, 0.03], (0, 2, -1.3), 3, prior=None)
    m = P.merge_alternatives(hosts, z)
    assert m["weight"].shape == (2, 6) and np.allclose(np.nansum(m["weight"], 1), 1) and np.allclose(m["weight"][0, 3:], 0.3 * z["weight"][0])
    assert np.allclose(m["mu"][0], np.tile(z["mu"][0], 2)) and np.allclose(m["p_low"][0], [0, 0, 0, 1, 1, 1]) and np.isnan(m["weight"][1, 3:]).all()
    twice = P.merge_alternatives(z, {k: v for k, v in z.items() if k in ("weight", "dy", "cov_add")})
    assert np.allclose(twice["dy"][0, 5], z["dy"][0, 1] + z["dy"][0, 2]) and np.allclose(twice["cov_add"][0, 5], z["cov_add"][0, 1] + z["cov_add"][0, 2])
    own = P.merge_alternatives(hosts, [z, P.redshift_alternatives([0.8, 0.9], [0.02, 0.03], (0, 2, -1.3), 3, prior=None)])                  # a redshift for each candidate
    assert np.allclose(own["z"][0, :3], z["z"][0]) and own["z"][0, 3:].min() > 0.7 and np.allclose(np.nansum(own["weight"], 1), 1)
    for bad in ((z, z), (hosts, [z]), (hosts, P.redshift_alternatives(0.3, 0.02, prior=None))):
        with pytest.raises(ValueError):
            P.merge_alternatives(*bad)


def test_bad_alternatives_are_refused():
    d, w = photoz(30, limit=False)
    a = redshifts(w, 3)
    for alt, why in ((a | dict(weight=-a["weight"]), "negative"), (a | dict(weight=np.zeros((30, 3))), "positive weight"), (a | dict(mu=a["mu"][:, :2]), "shape"),
                     (a | dict(speed=a["mu"]), "not understood"), ({k: v for k, v in a.items() if k != "weight"}, "weight"),
                     (a | dict(mu=np.full((30, 3), np.nan)), "not finite"), (a | dict(p_low=a["mu"]), "twice")):
        with pytest.raises(ValueError, match=why):
            P._Data(**d, alt=alt)
    with pytest.raises(ValueError, match="twice"):
        P.fit(**{**d, "mu": w["mu"]}, alt=a)
    with pytest.raises(ValueError, match="give mu"):
        P.fit(**d)


# ------------------------------------------------------------------ simulate, bootstrap, transfer, decompose
def test_simulate_draws_the_alternatives_through_the_selection():
    d, w = photoz(3000, seed=21, gamma=0.1)
    alt = redshifts(w, 7)
    s = P.simulate(w["truth"], data=d | dict(alt=alt), seed=1)
    assert s["SYNTHETIC"] and s["kept"].all() and "mu" not in s and s["alt_drawn"].min() >= 0 and np.abs(s["c"]).max() < 0.3
    for k in ("mB", "x1", "c"):                                   # the generator, with exact redshifts, and the draws agree
        a, b = (q[k] - (w["mu"] if k == "mB" else 0) for q in (w, s))
        assert abs(a.mean() - b.mean()) < 4 * np.hypot(a.std(), b.std()) / np.sqrt(3000) and abs(a.std() / b.std() - 1) < 0.07
    got = s["alt_drawn"], np.arange(3000)
    assert abs(np.mean(alt["z"][got[1], got[0]] - w["z_true"])) < 4 * np.std(w["z"] - w["z_true"]) * np.sqrt(2 / 3000)
    few = P.inputs(s | dict(kept=np.arange(3000) < 50))
    assert few["alt"]["mu"].shape == (50, 7) and "mu" not in few and P._Data(**few).n == 50


def test_other_functions_take_alternatives():
    small = {k: v for k, v in P.TRUTH.items() if k not in ("gamma", "M")}
    d, w = photoz(150, seed=22, **FREE)
    f = P.fit(**d, alt=redshifts(w, 3), fixed=small | dict(gamma=0.0), n_start=1)
    again = P.simulate(f, seed=3)
    assert set(again["alt"]) == set(redshifts(w, 3)) and P.fit(**P.inputs(again), fixed=small | dict(gamma=0.0), n_start=1)["converged"]
    b = P.bootstrap(f, n_boot=6)
    assert b["n_failed"] == 0 and 0.3 < b["sd"]["M"] / f["err"]["M"] < 2
    e, v = photoz(120, seed=23, **FREE)
    e["alt"] = redshifts(v, 3)
    t = P.transfer(f, e, n_sim=40)
    assert t["p"] > 1e-3 and t["dof"] == 12
    far = P.transfer(f, {**e, "mB": e["mB"] + 0.3}, n_sim=40)
    assert far["p"] < 1e-3


# ------------------------------------------------------------------ the shape of the dependence
def test_step_equals_the_class_fit():
    w = P.world(400, "deep", seed=31, gamma=0.05, logm_err=0.3)
    i = P.inputs(w)
    c = P._Data(**i)
    s = P._Data(**{**i, "p_low": None}, host=w["logm"] - 10, host_err=0.3, host_prior="flat", host_basis=("step", 0.0))
    assert s.basis.names == ["h<0"] and np.allclose(s.hs, c.hs)
    a, b = (P._evaluate(theta_of(layout(D), {k + e: v for k, v in dict(gamma=0.05, mx=0.6, r=0.5).items() for e in ("", "[h<0]")}), D, layout(D), scores=True) for D in (c, s))
    assert np.allclose(a[0], b[0], atol=1e-8) and np.allclose(a[1], b[1], atol=1e-6)


def test_cells_keep_mean_and_variance():
    m, s, knots = np.array([-0.5, 0.0, 0.3, 2.0, 0.1]), np.array([0.4, 0.4, 0.4, 0.1, 0.0]), np.array([0.0, 0.5])
    i, h, lw = P._cells(m, s, knots, 2)
    w = np.exp(lw)
    for k in range(5):
        x, p = h[i == k], w[i == k]
        assert np.isclose(p.sum(), 1, atol=1e-8) and np.isclose(p @ x, m[k], atol=1e-8) and np.isclose(p @ x ** 2 - m[k] ** 2, s[k] ** 2, atol=1e-7)
        if s[k]:
            assert np.isclose(p @ np.maximum(x, 0), stats.norm.expect(lambda q: np.maximum(q, 0), loc=m[k], scale=s[k]), atol=1e-6)          # exact for a hinge
    i, h, lw = P._cells(m, s, knots, 1)
    assert np.isclose(np.exp(lw)[(i == 0) & (h < 0)].sum(), stats.norm.cdf(1.25))


def test_a_slope_that_changes_with_redshift_is_found_and_a_line_has_no_bend():
    q = {k: v for k, v in P.TRUTH.items() if k not in ("gamma", "mx", "mc", "lt", "r")}
    q |= {"gamma[h]": 0.06, "gamma[z]": 0.0, "gamma[h z]": -0.3, "mx[h]": -0.4, "mx[z]": 0.5, "mx[h z]": 0.0}
    data = P.world(2500, "deep", "linear", seed=32, **FREE) | dict(host_basis=("with_z", 0.45))
    s = P.simulate(q | {f"{a}[{b}]": 0.0 for a in ("mc", "lt", "r") for b in ("h", "z", "h z")}, data=data, seed=2)
    f = P.fit(**P.inputs(s), n_start=1)
    assert f["converged"] and f["_layout"].host_names == ["h", "z", "h z"]
    for k in ("gamma[h]", "gamma[h z]", "gamma[z]", "mx[h]", "mx[z]", "mx[h z]", "r[h z]"):
        assert abs(f["params"][k] - q.get(k, 0.0)) < 3.3 * f["err"][k], k
    assert f["params"]["gamma[h z]"] < -4 * f["err"]["gamma[h z]"]
    near, far = (P.decompose(f, h1=1, h0=0, z=z)["table"].set_index("part").value["grey"] for z in (0.2, 0.7))
    assert np.isclose(near - far, -0.5 * f["params"]["gamma[h z]"])
    with pytest.raises(ValueError, match="redshift"):
        P.decompose(f)
    again = P.simulate(f, data=P.inputs(s), seed=5)                # the fitted model brings its host_basis along
    assert P.transfer(f, {k: v for k, v in P.inputs(again).items() if k != "host_basis"}, n_sim=40)["p"] > 1e-3
    t = P.compare_shapes({k: v for k, v in P.inputs(s).items() if k != "host_basis"}, shapes=("linear", ("hinge", 0.0)), n_start=1)
    bend = t["fits"][1]
    assert t["table"].d_nll[0] < 9 and t["table"].n_par.tolist() == [15, 20] and abs(bend["params"]["gamma[h>0]"]) < 3 * bend["err"]["gamma[h>0]"] and t["h1"] > 0 > t["h0"]
    assert list(t["table"]["shape"]) == ["linear", "hinge 0.0"] and np.isfinite(t["table"].err_grey).all()


def test_shapes_are_told_apart():
    w = P.world(3000, seed=33, gamma=0.08, **FREE)
    i = {**P.inputs(w), "p_low": None, "host": w["logm"] - 10, "host_err": w["logm_err"]}
    c = P.compare_shapes(i, h1=-0.6, h0=0.7, n_start=1)
    t = c["table"].set_index("shape")
    assert t.d_nll["step 0.0"] == 0 and t.d_nll["linear"] > 8 and "step" in c["notes"][0]
    assert t.d_aic["step 0.0"] == 0 and abs(t.grey["step 0.0"] - 0.08) < 3 * t.err_grey["step 0.0"]
    with pytest.raises(ValueError, match="each side"):            # the default of a line, 1 and 0, lies on one side of this step
        P.decompose(c["fits"][1])
    with pytest.raises(ValueError, match="continuous"):
        P.compare_shapes(P.inputs(w), shapes=("linear",), n_start=1)


def test_bad_host_shapes_are_refused():
    i = P.inputs(P.world(60, "deep", "linear", seed=34, limit=False))
    for basis, why in (("wave", "host_basis is"), (("step",), "increasing"), (("hinge", 1.0, 0.0), "increasing"), (("with_z",), "one redshift"), (("step", 9.0), "same value"),
                       (lambda h, z: h[:, 0], "shape")):
        with pytest.raises(ValueError, match=why):
            P._Data(**i, host_basis=basis)
    with pytest.raises(ValueError, match="give z"):
        P._Data(**{**i, "z": None}, host_basis=("with_z", 0.3))
    with pytest.raises(ValueError, match="continuous"):
        P._Data(**P.inputs(P.world(60, seed=34, limit=False)), host_basis=("step", 0.0))
    assert P._Data(**P.inputs(P.world(60, seed=34, limit=False)), host_basis=("with_z", 0.05)).basis.names == ["h", "z", "h z"]          # a class may change with redshift


# ------------------------------------------------------------------ a selection per supernova
def test_limits_per_supernova():
    w = P.world(300, "deep", seed=41, gamma=0.05)
    i = P.inputs(w)
    D = P._Data(**i)
    lay = layout(D)
    t, one = theta_of(lay, w["truth"]), np.ones(300)
    want = P._evaluate(t, D, lay)[0]
    same = P._Data(**{**i, "selection": dict(i["selection"], m_lim=23.3 * one, width=0.35 * one, k_c=0 * one)})
    assert P._evaluate(t, same, lay)[0] == want
    late, moved = w["z"] > 0.4, dict(m_lim=np.where(w["z"] > 0.4, 23.8, 23.4), k_c=np.where(w["z"] > 0.4, -0.5, 0.3))
    g = np.where(late, "late", "early")
    two = P._Data(**{**i, "groups": g, "selection": {u: dict(i["selection"], m_lim=m, k_c=k) for u, m, k in (("late", 23.8, -0.5), ("early", 23.4, 0.3))}})
    arrays = P._Data(**{**i, "selection": dict(i["selection"], **moved)})
    assert np.isclose(P._evaluate(t, two, layout(two, per_group=()))[0], P._evaluate(t, arrays, lay)[0], atol=1e-7)
    part = {u: dict(i["selection"], m_lim=moved["m_lim"][g == u], k_c=moved["k_c"]) for u in ("late", "early")}                  # of the survey, or of the whole table
    assert np.isclose(P._evaluate(t, P._Data(**{**i, "groups": g, "selection": part}), layout(two, per_group=()))[0], P._evaluate(t, arrays, lay)[0], atol=1e-7)
    s = P.simulate(w["truth"], data={**i, "selection": dict(i["selection"], **moved)}, seed=1)
    cut = P.inputs(s | dict(kept=w["z"] > 0.4))
    assert cut["selection"]["deep"]["m_lim"].shape == (late.sum(),) and (cut["selection"]["deep"]["m_lim"] == 23.8).all() and P._Data(**cut).n == late.sum()
    with pytest.raises(ValueError, match="one per supernova"):
        P._Data(**{**i, "selection": dict(m_lim=np.ones(7))})
    with pytest.raises(ValueError, match="finite m_lim"):
        P._Data(**{**i, "selection": dict(m_lim=np.where(late, np.nan, 24.0))})


@pytest.mark.skipif(not HAS_SNCOSMO, reason="requires sncandler[salt]")
def test_limits_from_depths_in_observed_bands():
    import sncosmo
    z = np.array([0.15, 0.15, 0.6])
    s = P.selection_from_depth(z, {"lssti": 23.5}, c_window=(-0.3, 0.3))
    m = sncosmo.Model("salt3")
    m.set(z=0.6, x0=10 ** (-0.4 * (23.0 - 10.635 + 0.27)), c=0.1)                                     # mB 23 in the convention of fit_salt
    f = m.bandflux("lssti", np.linspace(-16, 16, 161), 0.0, "ab").max()
    q = s["selection"]
    assert np.isclose(-2.5 * np.log10(f), 23.0 + (23.5 - q["m_lim"][2]) + 0.1 * q["k_c"][2], atol=0.01)
    assert q["m_lim"][0] == q["m_lim"][1] < q["m_lim"][2] and np.isclose(q["k_c"][0], -1.68, atol=0.05) and set(s["band"]) == {"lssti"}
    two = P.selection_from_depth(z, {"lssti": 23.5, "lsstg": 24.5})
    assert two["band"].tolist() == ["lsstg", "lsstg", "lssti"] and set(two["table"].columns) == {"z", "band", "D", "K"}
    with pytest.raises(ValueError, match="no band"):
        P.selection_from_depth([1.5], {"lsstg": 25.0})

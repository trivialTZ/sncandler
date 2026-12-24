"""Offline tests of sncandler.popfit on SYNTHETIC samples.  Run: python -m pytest -q tests/test_popfit.py

The density and the selected fraction are checked against direct numerical integration and Monte Carlo, the gradient against
differences, the fit against worlds with a known grey step and known dust.  Long recovery runs are in docs/VALIDATION.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from scipy import integrate, stats

from sncandler import dustlaw, popfit as P, standardize as st

DUST = dict(R0=2.8, r=1.1, lt0=np.log(0.10), lt=np.log(0.8))          # low-mass hosts: dust costs 3.9 instead of 2.8, 20 % less of it


def case(rng):
    """One row: ten local quantities and a noise covariance."""
    f = np.array([-19.3, 0.15, 2 + rng.normal(), 0.5 * rng.normal(), np.log(0.9), -0.05, np.log(rng.uniform(0.02, 0.06)), np.log(rng.uniform(0.01, 0.2)),
                  rng.uniform(1, 5), np.log(rng.uniform(0.03, 0.15))])
    s = np.array([0.05, 0.3, rng.uniform(0.01, 0.06)]) * rng.uniform(0.6, 2)
    return f, np.array([[1, 0.2, 0.7], [0.2, 1, 0.3], [0.7, 0.3, 1]]) * np.outer(s, s)


def fraction_by_grid(m, V, R, tau, shape, sel):
    """Selected fraction of one row for a colour window and a magnitude limit at 1 - 19.3 - mu, summed over colour and dust colour."""
    lo, hi = sel["c_window"]
    c, e = np.linspace(lo, hi, 401)[:, None], np.linspace(0, min(30 * tau, 1.5), 1501)
    b, d = V[2] / V[5], c - m[2] - e
    q = stats.gamma.pdf(e, shape, scale=tau / shape) * stats.norm.pdf(d, 0, np.sqrt(V[5])) * stats.norm.cdf(
        (sel["A"] - m[0] - sel["k_c"] * c - R * e - b * d) / np.sqrt(sel["width"] ** 2 + V[0] - V[2] * b))
    return integrate.simpson(integrate.simpson(q, x=e, axis=1), x=c[:, 0])


def one_row(f, C, off, **sel):
    """Data object of one supernova whose magnitude limit lies off mag beyond M + 1."""
    D = P._Data([0.0], [0.0], [0.0], C[None], [19.3 + 1 - off], sigma_mu=0.02, selection=dict(m_lim=1.0, **sel), check=False)
    m, V = P._moments(f[:, None], D.Cr, D.vr)
    return D, m, V


def test_density_equals_brute_force_integral():
    rng = np.random.default_rng(5)
    e = np.linspace(0, 3, 60001)
    for _ in range(12):
        f, C = case(rng)
        D, m, V = one_row(f, C, 0.0)
        d, tau = np.array([f[8], 0, 1]), np.exp(f[7])
        r = rng.normal(size=3) * [0.4, 1, 0.1] + d * rng.exponential() * tau
        S = V[[0, 1, 2, 1, 3, 4, 2, 4, 5], 0].reshape(3, 3)
        q = integrate.simpson(np.exp(-e / tau) / tau * stats.multivariate_normal(np.zeros(3), S).pdf(r - e[:, None] * d), x=e)
        assert np.isclose(P._log_density(r[:, None], V, f[8:9], f[7:8])[0][0], np.log(q), atol=1e-8)


@pytest.mark.parametrize("window,width,k_c", [((-0.3, 0.3), 0.35, 0.0), ((-0.1, 0.1), 0.05, 0.7), ((-0.3, 0.3), 0.2, -0.5)])
def test_selected_fraction_equals_double_integral(window, width, k_c):
    rng = np.random.default_rng(6)
    for off in (0.4, -0.3, -1.2):
        f, C = case(rng)
        D, m, V = one_row(f, C, off, width=width, k_c=k_c, c_window=window)
        tau, (m, V) = np.exp(f[7]), (m[:, 0], V[:, 0])
        c, e = np.linspace(*window, 401)[:, None], np.linspace(0, min(25 * tau, 1.2), 1201)
        b, d = V[2] / V[5], c - m[2] - e
        q = np.exp(-e / tau) / tau * stats.norm.pdf(d, 0, np.sqrt(V[5])) * stats.norm.cdf(
            (1 - D.mu[0] - m[0] - k_c * c - f[8] * e - b * d) / np.sqrt(width ** 2 + V[0] - V[2] * b))
        q = integrate.simpson(integrate.simpson(q, x=e, axis=1), x=c[:, 0])
        lp, _ = P._log_selected(D, m[:, None], V[:, None], f[8:9], f[7:8])
        assert np.isclose(lp[0], np.log(q), atol=3e-5 if q > 1e-5 else 3e-3)          # still right for one supernova in 10^10


@pytest.mark.parametrize("shape", [1, 2])
def test_one_sided_colour_selections_and_their_derivatives(shape):
    """Complementary cuts must partition the population, including in the red tail."""
    cut = np.array([-.10, .04, .25, 1.8])
    tau = np.full(len(cut), .04)
    m = np.zeros((3, len(cut)))
    V = np.ones((6, len(cut))) * .05 ** 2
    left, dl = P._colour_only(-np.inf, cut, shape, m, V, tau)
    right, dr = P._colour_only(cut, np.inf, shape, m, V, tau)
    assert np.allclose(np.exp(left) + np.exp(right), 1)
    assert np.allclose(np.exp(left) * dl + np.exp(right) * dr, 0, atol=1e-9)
    assert np.isfinite(right).all() and np.isfinite(dr).all()
    if shape == 1:
        assert np.allclose(right, stats.exponnorm.logsf(cut, tau / .05, scale=.05))
    both, _ = P._colour_only(cut, cut + .025, shape, m, V, tau)
    assert np.all(both < right)


def test_wide_windows_reproduce_the_magnitude_limit():
    """A cut past seven standard deviations has negligible effect on selection and derivatives."""
    f = np.array([-19.3, .15, 2., 0., np.log(.9), -.05, np.log(.04), np.log(.08), 3., np.log(.1)])
    D, m, V = one_row(f, np.zeros((3, 3)), .1, width=.15)
    want, grad = P._log_selected(D, m, V, f[8:9], f[7:8])
    for win in [dict(c_window=(-.4, np.inf)), dict(x1_window=(-10., 10.)), dict(c_window=(-.4, 1.), x1_window=(-10., 10.))]:
        D, m, V = one_row(f, np.zeros((3, 3)), .1, width=.15, **win)
        got, d = P._log_selected(D, m, V, f[8:9], f[7:8])
        assert np.allclose(got, want, atol=1e-5)
        assert np.allclose(d, grad, atol=.003)


@pytest.mark.parametrize("shape,limit", [(1, .05), (10, .25)])
def test_sharp_limit_with_noisy_colour(shape, limit):
    """Here brightness and colour are independent at fixed dust, leaving a one-dimensional integral."""
    D = P._Data([0.], [0.], [0.], np.zeros((1, 3, 3)), [0.], selection=dict(m_lim=limit, c_window=(-.3, .3)))
    m = np.array([[0., 0., -.05]]).T
    V = np.array([[.09**2, 0., 0., 1., 0., .12**2]]).T

    def density(e):
        p = stats.norm.cdf((limit - 5 * e) / .09)
        return stats.gamma.pdf(e, shape, scale=.08 / shape) * p * np.diff(stats.norm.cdf((np.array([-.25, .35]) - e) / .12))[0]

    def selected(t):
        return P._log_selected(D, m, V, np.array([5.]), np.array([np.log(.08) + t]), shape)

    lp, g = selected(0.)
    assert abs(lp[0] - np.log(integrate.quad(density, 0, np.inf)[0])) < 1e-5
    h = 1e-5
    assert np.allclose(g[10], (selected(h)[0] - selected(-h)[0]) / (2 * h), atol=1e-4)


def test_one_sided_width_keeps_colour_covariance():
    """A half-line in x1 can be a strong cut even though its length is infinite."""
    C = np.array([[[.05**2, 0, 0], [0, .25, .0225], [0, .0225, .0025]]])
    f = np.array([[-19.3, .15, 2., 0., np.log(.5), 0., np.log(.04), np.log(.08), 3., np.log(.1)]]).T
    D = P._Data([0.], [0.], [0.], C, [20.2], selection=dict(x1_window=(0., np.inf), c_window=(-.3, 0.)))
    m, V = P._moments(f, D.Cr, D.vr)
    got = P._log_selected(D, m, V, f[8], f[7])[0]
    sx, slope = np.sqrt(V[3, 0]), V[4, 0] / V[3, 0]
    sc = np.sqrt(V[5, 0] - slope * V[4, 0])

    def selected(x):
        p = stats.exponnorm.cdf([-.3, 0.], .08 / sc, loc=x * slope, scale=sc)
        return stats.norm.pdf(x, scale=sx) * (p[1] - p[0])

    assert np.allclose(np.exp(got), integrate.quad(selected, 0., np.inf)[0], atol=1e-7)


@pytest.mark.parametrize("x1_window,tight", [((-3, 3), False), ((-1, 1), True)])
def test_selected_fraction_with_width_window_equals_monte_carlo(x1_window, tight):
    rng, N = np.random.default_rng(8), 1_000_000
    for off in (0.5, 0.0):
        f, C = case(rng)
        D, m, V = one_row(f, C, off, width=0.2, c_window=(-0.3, 0.3), x1_window=x1_window)
        D.tight[:] = tight
        x, u, E = f[3] + np.exp(f[4]) * rng.normal(size=N), f[5] + np.exp(f[6]) * rng.normal(size=N), np.exp(f[7]) * rng.exponential(size=N)
        e = np.linalg.cholesky(C) @ rng.normal(size=(3, N))
        mB = f[0] + D.mu[0] - f[1] * x + f[2] * u + f[8] * E + np.hypot(np.exp(f[9]), 0.02) * rng.normal(size=N) + e[0]
        k = (mB + 0.2 * rng.normal(size=N) < 1) & (np.abs(u + E + e[2]) < 0.3) & (np.abs(x + e[1]) < x1_window[1])
        p = np.exp(P._log_selected(D, m, V, f[8:9], f[7:8])[0][0])
        assert abs(p - k.mean()) < 4 * np.sqrt(p * (1 - p) / N) + 1e-3 * p


@pytest.mark.parametrize("shape", [2, 3, 10])
def test_gamma_law_dust_equals_direct_integration(shape):
    """Dust colours from a gamma law: density, the three ways to the selected fraction, and the ratios of moments far in the tails."""
    rng, e = np.random.default_rng(shape), np.linspace(0, 3, 60001)
    for off in (0.6, 0.0, -0.8):
        f, C = case(rng)
        D, m, V = one_row(f, C, off, width=0.3, k_c=0.4, c_window=(-0.3, 0.3))
        R, lt, tau, A = f[8:9], f[7:8], np.exp(f[7]), 1 - D.mu[0]
        r = rng.normal(size=3) * [0.4, 1, 0.1] + np.array([f[8], 0, 1]) * tau
        S = V[[0, 1, 2, 1, 3, 4, 2, 4, 5], 0].reshape(3, 3)
        q = integrate.simpson(stats.gamma.pdf(e, shape, scale=tau / shape) * stats.multivariate_normal(np.zeros(3), S).pdf(r - e[:, None] * [f[8], 0, 1]), x=e)
        assert np.isclose(P._log_density(r[:, None], V, R, lt, shape)[0][0], np.log(q), atol=1e-7)
        both = P._log_selected(D, m, V, R, lt, shape)[0][0]
        assert np.isclose(both, np.log(fraction_by_grid(m[:, 0], V[:, 0], f[8], tau, shape, dict(A=A, k_c=0.4, width=0.3, c_window=(-0.3, 0.3)))), atol=2e-3)
        D.has_c[:] = False
        s = np.sqrt(0.3 ** 2 + V[0, 0] + 2 * 0.4 * V[2, 0] + 0.4 ** 2 * V[5, 0])
        q = integrate.simpson(stats.gamma.pdf(e, shape, scale=tau / shape) * stats.norm.cdf((A - m[0, 0] - 0.4 * m[2, 0] - (f[8] + 0.4) * e) / s), x=e)
        assert np.isclose(P._log_selected(D, m, V, R, lt, shape)[0][0], np.log(q), atol=1e-6)
        D.has_c[:], D.has_mag[:] = True, False
        t = np.sqrt(V[5, 0])
        q = integrate.simpson(stats.gamma.pdf(e, shape, scale=tau / shape) * (stats.norm.cdf((0.3 - m[2, 0] - e) / t) - stats.norm.cdf((-0.3 - m[2, 0] - e) / t)), x=e)
        assert np.isclose(P._log_selected(D, m, V, R, lt, shape)[0][0], np.log(q), atol=1e-6)
    x = np.array([-200.0, -30.5, -8.0, -4.1, -3.9, 1.0])
    got = P._ratios(x, P._log_mills(x), shape + 1)[-1]
    s = np.linspace(0, 1, 200001) * np.where(x < -4, 100 / np.abs(x), 14)[:, None]
    w = np.exp(-0.5 * s ** 2 + x[:, None] * s)
    assert np.allclose(got, integrate.simpson(s ** (shape + 1) * w, x=s) / integrate.simpson(s ** shape * w, x=s), rtol=1e-8)


def test_agrees_with_the_other_likelihoods_of_the_package():
    rng, n = np.random.default_rng(0), 50                          # dustlaw: colour and brightness only, one colour window
    C = np.zeros((n, 3, 3))
    C[:, [0, 1, 2], [0, 1, 2]] = [0.04 ** 2, 1e-12, 0.03 ** 2]
    C[:, 0, 2] = C[:, 2, 0] = 0.5 * 0.04 * 0.03
    c = rng.normal(0, 0.08, n)
    y = 3 * c + rng.normal(0, 0.3, n)
    D = P._Data(y, np.zeros(n), c, C, np.zeros(n), selection=dict(c_window=(-0.5, 0.5)))
    lay = P._Layout(0, D.groups)
    t = dict(M=0.02, alpha=0.0, beta=2.1, mx0=0.0, lsx0=0.0, mc0=-0.04, lsc0=np.log(0.045), lt0=np.log(0.07), R0=3.3, lsi0=np.log(0.11))
    ll = P._evaluate(np.array([t[k] for k in lay.names]), D, lay, scores=True)[0]
    q = dustlaw.joint_core_tail_loglike(c, y, 0.03, 0.04, 0.0006, -0.04, 0.02 - 2.1 * 0.04, 0.045, 0.11, 2.1, 3.3, 0.07, window=(-0.5, 0.5))
    assert np.allclose(ll - q, -P.HALF_LOG_2PI, atol=1e-10)
    w = P.world(n=400, seed=4, limit=False, c_window=None, x1_window=None, lt0=np.log(1e-4), gamma=0.05)          # no dust: the Tripp fit
    i = {**P.inputs(w), "host": w["host_true"], "p_low": None}
    f = P.fit(**i, fixed=dict(lt0=np.log(0.003), lt=0.0, R0=2.0, r=0.0), n_start=1)
    e = st.fit_tripp(i["mB"], i["x1"], i["c"], i["cov"], i["mu"], w["host_true"], sigma_mu=i["sigma_mu"])
    assert abs(f["params"]["gamma"] - e["step"]) < 3e-4 and abs(f["params"]["alpha"] - e["alpha"]) < 3e-4
    assert abs(f["err_hessian"]["gamma"] / e["err_step"] - 1) < 0.02


@pytest.mark.parametrize("shape", [1, 3])
@pytest.mark.parametrize("kw", [dict(), dict(survey=("near", "deep"), host="linear"), dict(survey="deep", k_c=0.8, x1_window=(-1, 1)), dict(limit=False)])
def test_gradient(kw, shape):
    i = P.inputs(P.world(n=60, seed=3, gamma=0.05, r=0.9, **kw))
    D = P._Data(**i)
    lay = P._Layout(D.q, D.groups, depends=P.DEPENDS + ("width_scatter", "scatter"), fit_selection=("m_lim", "width") if kw.get("limit", True) else (), dust_shape=shape)
    s = lay.table(2, D.hs)
    t = P._start(D, lay, 0) + s * np.random.default_rng(1).normal(size=lay.K)
    g = P._evaluate(t, D, lay)[1]
    num = np.array([(P._evaluate(t + e, D, lay)[0] - P._evaluate(t - e, D, lay)[0]) / (2 * e.sum()) for e in np.diag(1e-3 * s)])
    assert np.abs((g - num) * s).max() < 1e-3 * max(1, np.abs(g * s).max())


def test_dust_that_differs_is_not_a_grey_step():
    """No grey step, but dust costs more in low-mass hosts: the Tripp fit reports a step, the joint fit does not."""
    w = P.world(n=1500, seed=21, limit=False, **DUST)
    i = P.inputs(w)
    f = P.fit(**i)
    t = st.fit_tripp(i["mB"], i["x1"], i["c"], i["cov"], i["mu"], i["p_low"], sigma_mu=i["sigma_mu"])
    assert f["converged"] and not f["at_bound"]
    assert t["step"] > 5 * t["err_step"]
    assert abs(f["params"]["gamma"]) < 3 * f["err"]["gamma"]
    assert f["params"]["r"] > 3 * f["err"]["r"]
    for k in ("alpha", "beta", "R0", "r", "lt", "mx", "mc", "lsi0", "lsc0"):
        assert abs(f["params"][k] - w["truth"][k]) < 3.5 * f["err"][k], k


def test_dust_shape_removes_the_step_that_a_wrong_shape_makes():
    w = P.world(n=6000, seed=41, limit=False, c_window=None, x1_window=None, dust_shape=2, **{**DUST, "r": 1.6})
    one, two = (P.fit(**P.inputs(w), dust_shape=k, n_start=1) for k in (1, 2))
    assert one["params"]["gamma"] > 2.5 * one["err"]["gamma"] and one["params"]["tau0"] < 0.10 - 4 * one["err"]["tau0"]
    assert two["nll"] < one["nll"] - 2 and two["dust_shape"] == 2
    for k in ("gamma", "beta", "R0", "r", "lt0", "lt", "mc0", "lsc0"):
        assert abs(two["params"][k] - w["truth"][k]) < 3.5 * two["err"][k], k
    s, plain = (P.simulate(w["truth"], data=w, seed=2, dust_shape=k)["c"] for k in (2, 1))
    assert abs(stats.skew(s) - stats.skew(w["c"])) < 0.2 < stats.skew(plain) - stats.skew(s)                 # draws and fit share the shape
    with pytest.raises(ValueError, match="whole number"):
        P.fit(**P.inputs(w), dust_shape=1.5)


def test_grey_step_under_a_magnitude_limit():
    w = P.world(n=700, survey="deep", seed=22, gamma=0.08, R0=3.3)
    f = P.fit(**P.inputs(w))
    assert f["converged"]
    assert abs(f["params"]["gamma"] - 0.08) < 3 * f["err"]["gamma"] and f["params"]["gamma"] > 3 * f["err"]["gamma"]
    assert abs(f["params"]["r"]) < 3 * f["err"]["r"]
    blind = P.fit(**{**P.inputs(w), "selection": dict(c_window=(-0.3, 0.3))}, n_start=1)          # the limit left out: too little red dust
    assert blind["params"]["tau0"] < f["params"]["tau0"]


def test_continuous_host_with_errors():
    w = P.world(n=1500, host="linear", seed=23, limit=False, logm_err=0.4, gamma=-0.05, mx=-0.4, r=-0.5, R0=3.2)
    i = P.inputs(w)
    f, flat = P.fit(**i, n_start=1), P.fit(**i, n_start=1, host_prior="flat")
    for k in ("gamma", "mx", "r"):
        assert abs(f["params"][k] - w["truth"][k]) < 3 * f["err"][k], k
    assert abs(flat["params"]["mx"]) < 0.88 * abs(f["params"]["mx"])          # noise in the host variable flattens every slope


def test_two_competing_host_variables():
    w = P.world(n=1500, host="linear", seed=24, limit=False, logm_err=0.0, gamma=0.0)
    rng = np.random.default_rng(0)
    driver = 0.7 * w["host"] + 0.5 * rng.normal(size=1500)                     # the second variable carries the grey effect
    i = P.inputs(w) | dict(host=np.column_stack([w["host"], driver]), host_err=None, mB=w["mB"] + 0.06 * driver)
    f = P.fit(**i, host_names=("mass", "driver"), n_start=1)
    assert abs(f["params"]["gamma[mass]"]) < 3 * f["err"]["gamma[mass]"]
    assert abs(f["params"]["gamma[driver]"] - 0.06) < 3 * f["err"]["gamma[driver]"] < 0.06
    assert len(P.decompose(f, h1=(1, 1), h0=(0, 0))["table"]) == 5
    with pytest.raises(ValueError, match="distinct"):
        P.fit(**i, host_names=("mass", "mass"), n_start=1)


def test_a_noisy_host_variable_keeps_its_effect():
    """The mass carries everything but is known to 0.4 dex; the second variable follows the mass, is known exactly and does nothing."""
    w = P.world(n=2500, host="linear", seed=38, limit=False, logm_err=0.4, gamma=-0.08, mx=-0.6)
    other = 0.6 * w["host_true"] + np.random.default_rng(1).normal(0, 0.3, 2500)
    i = P.inputs(w) | dict(host=np.column_stack([w["host"], other]), host_err=np.column_stack([w["host_err"], np.zeros(2500)]))
    f = P.fit(**i, host_names=("mass", "other"), n_start=1)
    for k in ("gamma", "mx"):
        assert abs(f["params"][k + "[other]"]) < 2.5 * f["err"][k + "[other]"], k
        assert abs(f["params"][k + "[mass]"] - w["truth"][k]) < 3 * f["err"][k + "[mass]"], k


def test_true_host_values_equal_the_normal_formula():
    rng, T = np.random.default_rng(3), np.array([[0.5, 0.25, 0], [0.25, 0.3, 0], [0, 0, 0.2]])
    e = np.column_stack([rng.uniform(0.1, 0.5, 40000), np.full(40000, 0.2), np.zeros(40000)])
    true = rng.multivariate_normal([0.3, -0.2, 0.1], T, 40000)
    x, N = true + e * rng.normal(size=e.shape), e[:, :, None] ** 2 * np.eye(3)
    m, C = P._true_host(x, N, x, N.mean(0))
    G = T @ np.linalg.inv(T + N[7])
    assert np.allclose(m[7], [0.3, -0.2, 0.1] + G @ (x[7] - [0.3, -0.2, 0.1]), atol=0.02) and np.allclose(C[7], T - G @ T, atol=0.01)
    assert np.allclose(m[:, 2], x[:, 2]) and np.allclose(C[:, 2], 0, atol=1e-12)               # known exactly: stays
    z = np.einsum("ni,nij,nj->n", (true - m)[:, :2], np.linalg.inv(C[:, :2, :2]), (true - m)[:, :2])
    assert abs(z.mean() - 2) < 0.06                                                             # chi-square of the true values
    n, h = 320, x[:320, 0]                                                                      # a survey below 30 borrows the population of all rows
    D = P._Data(*np.zeros((3, n)), np.tile(np.eye(3), (n, 1, 1)), np.zeros(n), host=h, host_err=0.5, groups=np.repeat(["a", "b"], [300, 20]), check=False)
    t = h.var() - 0.25
    assert np.allclose(D.h_mean[300:, 0], h.mean() + t / (t + 0.25) * (h[300:] - h.mean())) and np.allclose(D.h_root[300:, 0, 0] ** 2, t * 0.25 / (t + 0.25))


def test_classes_that_are_rare_or_missing_in_a_survey():
    w = P.world(n=(400, 200), survey=("near", "deep"), seed=39, limit=False, gamma=0.05)
    i, deep = P.inputs(w), w["groups"] == "deep"
    i.pop("p_low")
    k = ~(deep & (w["host_true"] == 1))                                                         # the deep survey holds one kind of host only
    f = P.fit(**{a: (v[k] if isinstance(v, np.ndarray) else v) for a, v in i.items()}, host=w["host_true"][k], n_start=1)
    assert f["converged"] and abs(f["params"]["gamma"] - 0.05) < 3 * f["err"]["gamma"]
    k = (w["host_true"] == 1) | (np.arange(600) % 20 == 0)                                      # nine in ten hosts are of class 1
    assert w["host_true"][k].mean() > 0.9
    assert P.fit(**{a: (v[k] if isinstance(v, np.ndarray) else v) for a, v in i.items()}, host=w["host_true"][k], n_start=1)["n"] == k.sum()


def two_surveys(n=900, seed=43, **k):
    """SYNTHETIC: two surveys that differ in depth, zero point, mean width (by 0.8), mean colour (by 0.05) and host mix."""
    a, b = P.world(n, "near", seed=seed, mx0=-0.6, mc0=-0.07, **k), P.world(n, "deep", seed=seed + 1, mx0=0.2, mc0=-0.02, M=-19.2, **k)
    r, o = np.random.default_rng(seed), []
    for w, keep in ((a, (1.0, 0.3)), (b, (0.3, 1.0))):                                          # share kept of hosts above and below 10^10
        q = r.random(n) < np.where(w["p_low"] > 0.5, keep[1], keep[0])
        o.append({c: v[q] for c, v in P.inputs(w).items() if c != "selection"})
    return {c: np.concatenate([o[0][c], o[1][c]]) for c in o[0]} | {"selection": {"near": a["selection"], "deep": b["selection"]}}


def test_surveys_that_differ_in_mean_width_and_colour():
    d = two_surveys(gamma=0.05, limit=False)
    f, one = P.fit(**d, n_start=1), P.fit(**d, n_start=1, per_group=("M",))
    truth = {**P.TRUTH, "gamma": 0.05, "mx0[near]": -0.6, "mx0[deep]": 0.2, "mc0[near]": -0.07, "mc0[deep]": -0.02, "M[near]": -19.3, "M[deep]": -19.2}
    for k in ("gamma", "mx", "mc", "alpha", "mx0[near]", "mx0[deep]", "mc0[near]", "mc0[deep]", "M[near]", "M[deep]"):
        assert abs(f["params"][k] - truth[k]) < 3 * f["err"][k], k
    assert one["params"]["mx"] > 0.6 + 4 * one["err"]["mx"]                                     # one mean for both: the survey passes for the host
    assert "mx0" in P.fit(**{**d, "groups": None, "selection": d["selection"]["near"]}, n_start=1)["names"]
    s, near = P.simulate(f, seed=1), d["groups"] == "near"
    assert np.array_equal(s["x1"], P.simulate(f["params"], data=d, seed=1)["x1"])
    for k in (near, ~near):
        assert abs(s["x1"][k].mean() - d["x1"][k].mean()) < 0.2 and abs(s["c"][k].mean() - d["c"][k].mean()) < 0.02
    b = P.bootstrap(f, n_boot=8)
    assert b["n_failed"] == 0 and all(0.3 < b["sd"][k] / f["err"][k] < 2 for k in f["names"])
    new = {**P.inputs(P.world(300, "deep", seed=50, gamma=0.05, limit=False, mx0=0.2, mc0=-0.02, M=-19.2)), "groups": np.full(300, "new")}
    assert P.transfer(f, new, survey="deep", n_sim=40)["p"] > 1e-3 > P.transfer(f, new, survey="near", n_sim=40)["p"]
    with pytest.raises(ValueError, match="survey="):
        P.transfer(f, new)
    g = {**f, "at_bound": ["mx0[near]"]}
    assert np.isfinite(P.decompose(g, survey="deep")["table"].value).all() and np.isnan(P.decompose(g, survey="near")["table"].value[0])


def test_parts_of_the_survey_that_is_asked_for():
    """Dust set per survey: the parts differ, and decompose must not quietly take those of the first survey."""
    f = P.fit(**two_surveys(500, limit=False, **DUST), per_group=("M", "mx0", "mc0", "lt0"), n_start=1)
    with pytest.raises(ValueError, match="survey="):
        P.decompose(f)
    p = f["params"]
    for u in ("near", "deep"):
        t = p[f"tau0[{u}]"]
        assert np.isclose(P.decompose(f, survey=u)["table"].value[2], (p["R0"] + p["r"]) * t * np.exp(p["lt"]) - p["R0"] * t)


def test_notes_on_small_surveys_and_rare_classes():
    i = P.inputs(P.world(200, seed=44, limit=False))
    tiny, large = (P.fit(**{**i, "groups": np.arange(200) % k}, n_start=1)["notes"] for k in (20, 2))
    assert any("small surveys" in q for q in tiny) and not any("small surveys" in q for q in large)
    for p, says in ((np.arange(200) < 4, False), (np.full(200, 0.3), True)):                    # four certain labels are told apart by the hosts
        assert any("not by the hosts" in q for q in P.fit(**{**i, "p_low": p * 1.0}, n_start=1)["notes"]) == says


def test_example_of_the_module_docstring():
    """A table with the columns of an SNANA FITRES file, some rows cut away, goes through the lines of the docstring."""
    import pandas as pd
    from sncandler import frames, lightcurves, measure, sky
    w, f = P.world(n=500, seed=40, gamma=0.08), 2.5 / np.log(10)
    C, x0 = w["cov"], 10 ** (-0.4 * (w["mB"] - 10.5))
    t = pd.DataFrame(dict(mB=w["mB"], x1=w["x1"], c=w["c"], x0=x0, zCMB=w["z"], zHEL=w["z"], HOST_LOGMASS=w["logm"], HOST_LOGMASS_ERR=w["logm_err"],
                          mBERR=C[:, 0, 0] ** 0.5, x1ERR=C[:, 1, 1] ** 0.5, cERR=C[:, 2, 2] ** 0.5, COV_x1_c=C[:, 1, 2], COV_x1_x0=-C[:, 0, 1] * x0 / f, COV_c_x0=-C[:, 0, 2] * x0 / f))
    t = t[(t.c.abs() < 0.25) & (t.x1.abs() < 2.8)]
    d = dict(mB=t.mB, x1=t.x1, c=t.c, cov=lightcurves.salt_covariance(t), mu=sky.COSMO.mu(t.zCMB, t.zHEL), sigma_mu=frames.sigma_mu_from_velocity(t.zCMB),
             p_low=1 - measure.prob_above(t.HOST_LOGMASS, t.HOST_LOGMASS_ERR),
             selection=dict(m_lim=18.6, width=0.35, c_window=(-0.25, 0.25), x1_window=(-2.8, 2.8)))
    f = P.fit(**d)
    assert f["converged"] and abs(f["params"]["gamma"] - 0.08) < 3 * f["err"]["gamma"]
    assert P.decompose(f)["table"].part.tolist() == ["width", "intrinsic colour", "dust", "grey", "total"]


def test_limit_can_be_fitted():
    w = P.world(n=900, seed=25)
    i = P.inputs(w)
    i["selection"] = {**i["selection"], "m_lim": 18.9, "width": 0.2}
    f = P.fit(**i, fit_selection=("m_lim", "width"), n_start=1)
    assert abs(f["params"]["m_lim"] - 18.6) < 3.5 * f["err"]["m_lim"] < 0.6
    assert abs(f["params"]["width"] - 0.35) < 3.5 * f["err"]["width"]
    sample = P.simulate(f)
    for key in ("m_lim", "width"):
        assert np.isclose(P.inputs(sample)["selection"]["near"][key], f["params"][key])
    # Supplying new data gives that survey's selection precedence over fields in a fit's parameter dict.
    assert np.array_equal(P.simulate(f, data=i)["c"], P.simulate(f["params"], data=i)["c"])
    f["_theta"] = np.where(np.array(f["_layout"].names) == "m_lim", 17.0, f["_theta"])              # a fitted limit belongs to the fitted survey ...
    assert np.nanmedian(P.simulate(f)["mB"]) < np.nanmedian(P.simulate(f, data=i)["mB"]) - 0.2      # ... other data keep the one stated for them
    with pytest.raises(ValueError, match="positive width"):
        P.fit(**(i | dict(selection=dict(m_lim=25.))), fit_selection=("m_lim",))


def test_magnitude_zero_point_moves_only_the_intercept():
    d = P.inputs(P.world(180, seed=44, limit=False))
    a = P.fit(**d, n_start=1)
    b = P.fit(**(d | dict(mB=d["mB"] + 23)), n_start=1)
    assert a["converged"] and b["converged"]
    assert np.isclose(b["params"]["M"] - a["params"]["M"], 23.)
    assert np.isclose(a["params"]["gamma"], b["params"]["gamma"], atol=1e-7)
    assert np.isclose(a["nll"], b["nll"])


def test_what_the_data_do_not_measure_is_shown():
    none = P.fit(**P.inputs(P.world(n=300, seed=26, lt0=np.log(1e-4), limit=False)))             # a world without dust
    lost = set(none["at_bound"]) | set(none["weak"]) | ({"R0"} if not none["converged"] else set())
    assert lost & {"R0", "r", "lt0"} and none["notes"]
    assert all(np.isnan(none["params"][k]) and np.isnan(none["err"][k]) for k in none["at_bound"])
    narrow = P.fit(**P.inputs(P.world(n=300, seed=27, lsc0=np.log(0.005), limit=False)))         # no spread of the intrinsic colour: beta is free
    assert {"beta", "lsc0"} & (set(narrow["at_bound"]) | set(narrow["weak"]))
    flat = P.fit(**P.inputs(P.world(n=300, seed=28, lsi0=np.log(1e-3), limit=False)), n_start=1)
    if "lsi0" in flat["at_bound"]:
        assert np.isnan(flat["params"]["sigma_int"]) and np.isfinite(P.decompose(flat)["table"].value).all()
    assert any("depends=('width', 'colour', 'brightness')" in q for q in none["notes"])           # gamma is then less sure than it looks
    lost = {**flat, "_theta": np.where(np.array(flat["_layout"].names) == "lt0", np.log(1.4), flat["_theta"])}
    assert P.decompose(lost)["table"].value.isna().tolist() == [False, False, True, False, True]  # a mean dust colour of 1.4 mag is no amount of dust
    forced = {**flat, "at_bound": ["R0"]}
    t = P.decompose(forced)["table"].set_index("part")
    assert np.isnan(t.value["dust"]) and np.isfinite(t.value["total"]) and np.isfinite(t.value["grey"])


def test_pulls_equal_direct_integration():
    w = P.world(40, "near", seed=5, r=0.8, lt=-0.3, mx=0.6)
    d = P.inputs(w)
    for shape in (1, 3):
        D = P._Data(**d)
        lay, q = P._Layout(1, D.groups, dust_shape=shape), w["truth"]
        got = P._pulls(np.array([q.get(k, 0.0) for k in lay.names]), D, lay)
        E, step = np.linspace(0, 2.5, 50000, endpoint=False), 2.5 / 50000
        E = E + step / 2
        for i in range(0, 40, 5):
            total = np.zeros(3)
            for H, p in ((0, 1 - d["p_low"][i]), (1, d["p_low"][i])):
                tau, R = np.exp(q["lt0"] + q["lt"] * H) / shape, q["R0"] + q["r"] * H
                A = np.array([[-q["alpha"], q["beta"]], [1, 0], [0, 1]])
                V = A @ np.diag(np.exp([2 * q["lsx0"], 2 * q["lsc0"]])) @ A.T + d["cov"][i]
                V[0, 0] += np.exp(2 * q["lsi0"]) + d["sigma_mu"][i] ** 2
                mx, mc, S = q["mx0"] + q["mx"] * H, q["mc0"] + q["mc"] * H, np.linalg.inv(V[1:, 1:])
                r = np.array([np.full(len(E), d["x1"][i] - mx), d["c"][i] - mc - E])
                weight = p * np.sqrt(np.linalg.det(S)) * E ** (shape - 1) / tau ** shape * np.exp(-E / tau - 0.5 * np.einsum("in,ij,jn->n", r, S, r))
                mean = q["M"] + q["gamma"] * H - q["alpha"] * mx + q["beta"] * mc + R * E + V[0, 1:] @ S @ r
                total += [weight.sum(), weight @ mean, weight @ (mean ** 2 + V[0, 0] - V[0, 1:] @ S @ V[1:, 0])]
            m, v = total[1] / total[0], total[2] / total[0] - (total[1] / total[0]) ** 2
            assert got[i] == pytest.approx((d["mB"][i] - d["mu"][i] - m) / np.sqrt(v), abs=1e-6)


def test_other_types_in_the_sample_are_pointed_out():
    """SYNTHETIC: 1.5 % of supernovae 1.5 mag fainter than type Ia."""
    d = P.inputs(P.world(800, "near", seed=3, limit=False))
    clean = P.fit(**d, n_start=1)
    assert len(clean["pull"]) == 800 and not any("5 sigma" in q for q in clean["notes"])
    d["mB"][:12] += 1.5
    f = P.fit(**d, n_start=1)
    assert any("5 sigma" in q for q in f["notes"])
    assert set(np.flatnonzero(np.abs(f["pull"]) > 5)) <= set(range(12)) and (f["pull"][:12] > 5).sum() >= 6


def test_parts_add_up_to_the_raw_difference():
    w = P.world(n=8000, seed=29, limit=False, c_window=None, x1_window=None, gamma=0.05, **DUST)
    f, low, y = P.fit(**P.inputs(w), n_start=1), w["host_true"] == 1, w["mB"] - w["mu"]
    diff = lambda q: (q[low].mean() - q[~low].mean(), np.hypot(q[low].std() / low.sum() ** 0.5, q[~low].std() / (~low).sum() ** 0.5))      # noqa: E731
    for a, b in ((0.0, 0.0), (0.15, 3.0)):
        d = P.decompose(f, alpha=a, beta=b)
        t = d["table"].set_index("part")
        raw, err = diff(y + a * w["x1"] - b * w["c"])
        assert abs(t.value["total"] - raw) < 3 * err
        assert np.isclose(t.value[:4].sum(), t.value["total"]) and np.isclose(d["cov"].sum(), t.err["total"] ** 2)
    assert abs(P.decompose(f)["table"].value[0] + 0.15 * 0.6) < 0.02 and abs(P.decompose(f)["table"].value[3] - 0.05) < 0.02


def test_bootstrap_resamples_hosts():
    w = P.world(n=300, seed=30, limit=False, pairs=0.4)
    f = P.fit(**P.inputs(w), cluster=w["galaxy"], n_start=1)
    b = P.bootstrap(f, w["galaxy"], n_boot=25)
    assert len(b["draws"]) + b["n_failed"] == 25 and b["n_failed"] <= 2
    assert all(0.5 < b["sd"][k] / f["err"][k] < 2 for k in ("gamma", "alpha", "mx"))
    assert all(b["err"][k] >= 1.0999 * f["err"][k] for k in f["names"])
    assert np.isfinite(P.decompose(f, boot=b)["table"].err).all()


def test_copies_of_a_galaxy_do_not_shrink_the_error():
    """Every supernova three times under one galaxy name: the host bootstrap and the clustered sandwich must not gain from it."""
    w = P.world(n=200, seed=36, limit=False)
    i = {k: (np.concatenate([v] * 3) if k != "selection" else v) for k, v in P.inputs(w).items()}
    galaxy = np.tile(np.arange(200), 3)
    f, blind = P.fit(**i, cluster=galaxy, n_start=1), P.fit(**i, n_start=1)
    a, b = P.bootstrap(f, galaxy, n_boot=30)["sd"], P.bootstrap(blind, None, n_boot=30)["sd"]
    keys = ("gamma", "alpha", "mx", "lsx0", "M")
    assert 1.35 < np.median([a[k] / b[k] for k in keys]) < 2.2                  # root 3
    assert 1.5 < np.median([f["err"][k] / f["err_hessian"][k] for k in keys]) < 2.0
    parts = [P.decompose(q)["table"].err[3] for q in (f, blind)]                # and the parts use the larger error
    assert parts[0] > 1.4 * parts[1]
    assert P.bootstrap(f, n_boot=4)["draws"].equals(P.bootstrap(f, galaxy, n_boot=4)["draws"])
    with pytest.raises(ValueError, match="host ids"):
        P.bootstrap(f, galaxy[:-1], n_boot=2)


def test_bootstrap_keeps_hosts_shared_between_surveys_together():
    """Changing which survey is listed first cannot change how a shared galaxy is sampled."""
    d = P.inputs(P.world(40, survey=("near", "deep"), seed=53, limit=False, c_window=None, x1_window=None))
    galaxy = np.r_[np.arange(40), np.arange(20, 60)]
    fixed = {k: v for k, v in P.TRUTH.items() if k != "gamma"}

    def draws(order):
        q = {k: (v[order] if k != "selection" else v) for k, v in d.items()}
        f = P.fit(**q, cluster=galaxy[order], fixed=fixed, per_group=(), n_start=1)
        return P.bootstrap(f, n_boot=6)["draws"]["gamma"]

    assert np.allclose(draws(slice(None)), draws(slice(None, None, -1)), atol=1e-8)


def test_no_host_resampling_when_every_stratum_is_a_singleton():
    d = P.inputs(P.world(30, survey=("near", "deep"), seed=314, limit=False, c_window=None, x1_window=None))
    fixed = {k: v for k, v in P.TRUTH.items() if k != "gamma"}
    with pytest.raises(ValueError, match="two independent"):
        P.fit(**d, cluster=["one"] * 60, fixed=fixed, per_group=(), n_start=1)
    f = P.fit(**d, cluster=d["groups"], fixed=fixed, per_group=(), n_start=1)
    with pytest.raises(ValueError, match="resample"):
        P.bootstrap(f, n_boot=4)
    b = P.bootstrap(f, cluster=np.arange(60), n_boot=4)
    b["draws"] = b["draws"].iloc[[0, 0]]
    with pytest.raises(ValueError, match="identical"):
        P.decompose(f, boot=b)


def test_simulate_and_transfer_retain_the_host_prior():
    d = P.inputs(P.world(120, seed=17, host="linear", logm_err=.5, gamma=.15, limit=False, c_window=None, x1_window=None))
    f = P.fit(**d, fixed={k: v for k, v in P.TRUTH.items() if k != "gamma"}, host_prior="flat", n_start=1)
    ref = P.simulate(f, seed=11)
    same = P.simulate(f, data=d, seed=11)
    assert np.array_equal(same["host_true"], ref["host_true"])
    assert P.inputs(same)["host_prior"] == "flat"
    b = P.inputs(P.world(90, seed=18, host="linear", logm_err=.5, limit=False, c_window=None, x1_window=None))
    t = P.transfer(f, b, n_sim=30)
    assert t["table"].equals(P.transfer(f, b | dict(host_prior="flat"), n_sim=30)["table"])
    assert not t["table"].equals(P.transfer(f, b | dict(host_prior="normal"), n_sim=30)["table"])


def test_simulate_follows_the_model_and_the_selection():
    w = P.world(n=2500, seed=31, gamma=0.1, **DUST)
    s = P.simulate(w["truth"], data=w, seed=1)
    assert s["SYNTHETIC"] and s["kept"].all() and np.abs(s["c"]).max() < 0.3
    for k in ("mB", "x1", "c"):                                                 # generator and model agree through a magnitude limit
        a, b = w[k] - (w["mu"] if k == "mB" else 0), s[k] - (w["mu"] if k == "mB" else 0)
        assert abs(a.mean() - b.mean()) < 4 * np.hypot(a.std(), b.std()) / 50
        assert abs(a.std() / b.std() - 1) < 0.08
    f = P.fit(**P.inputs({k: (v[:500] if isinstance(v, np.ndarray) else v) for k, v in s.items()}), n_start=1)
    again = P.simulate(f, seed=2)
    assert again["mB"].shape == (500,) and abs(np.mean(again["x1"]) - np.mean(s["x1"][:500])) < 0.25
    with pytest.raises(ValueError, match="missing"):
        P.simulate({"M": -19.3}, data=w)
    assert np.allclose(P.simulate(f["params"], data=s, seed=2)["x1"], P.simulate(f, data=s, seed=2)["x1"])     # the parameters as fit returns them
    custom = P.simulate(f, selection=dict(c_window=(-.05, .05)), seed=2)
    assert np.abs(custom["c"]).max() <= .05 and custom["selection"]["near"]["c_window"] == (-.05, .05)
    assert np.array_equal(again["c"], P.simulate(f, seed=2)["c"])               # the override must leave the fit alone
    with pytest.raises(ValueError, match="tau0 and lt0"):
        P.simulate({**f["params"], "tau0": 0.2}, data=s)
    blind = P.fit(**{**P.inputs({k: (v[:200] if isinstance(v, np.ndarray) else v) for k, v in w.items()}), "p_low": np.full(200, 0.5)}, n_start=1)
    assert any("not by the hosts" in q for q in blind["notes"]) and not any("not by the hosts" in q for q in f["notes"])


def test_transfer_passes_with_the_same_physics_and_fails_without_the_step():
    A = P.fit(**P.inputs(P.world(n=700, seed=32, gamma=0.08, limit=False)), n_start=1)
    same = P.transfer(A, P.inputs(P.world(n=500, survey="deep", seed=33, gamma=0.08)), n_sim=60)
    other = P.transfer(A, P.inputs(P.world(n=500, survey="deep", seed=33, gamma=-0.08)), n_sim=60)
    assert same["p"] > 0.01 and same["table"].pull.abs().max() < 4
    e = same["table"]
    small = P.transfer(P.fit(**P.inputs(P.world(n=150, seed=37, gamma=0.08, limit=False)), n_start=1), P.inputs(P.world(n=500, survey="deep", seed=33, gamma=0.08)), n_sim=60)
    assert np.allclose(e.pull.abs(), (e.observed - e.predicted).abs() / np.hypot(e.err_sampling, e.err_parameters), rtol=0.35)
    assert small["table"].err_parameters.median() > 1.5 * e.err_parameters.median() > 0.5 * e.err_sampling.median()      # A's own error is in the pull
    assert other["p"] < 1e-3
    t = other["table"].set_index(["host", "quantity", "statistic"])
    assert t.pull[("class 1 (p_low)", "residual", "mean")] < -4 and abs(t.pull[("class 1 (p_low)", "x1", "mean")]) < 4
    shifted = P.inputs(P.world(n=500, survey="deep", seed=33, gamma=0.08))
    shifted["mB"] = shifted["mB"] + 0.15
    free = P.transfer(A, shifted, n_sim=60, zero_point="free")
    assert free["p"] > 0.01 and abs(free["offset"] - 0.15) < 4 * free["err_offset"]
    assert free["dof"] == same["dof"] - 1 == 11                                 # one offset removed: the two mean residuals are one number
    vague = P.transfer({**A, "cov": A["cov"] * 100}, P.inputs(P.world(n=300, seed=33, gamma=0.08, limit=False)), n_sim=60)
    assert any("agreement there says little" in q for q in vague["notes"]) and not any("says little" in q for q in same["notes"])


def test_shared_and_fixed_parameters():
    i = P.inputs(P.world(n=400, seed=34, limit=False, beta=3.0, R0=3.0))
    f = P.fit(**i, shared={"R0": "beta"}, depends=("width", "colour", "dust", "brightness"), n_start=1)
    assert f["params"]["R0"] == f["params"]["beta"] and "R0" not in f["names"]
    flagged = P.decompose({**f, "at_bound": ["beta"]})["table"].set_index("part")
    assert np.isnan(flagged.value["dust"]) and np.isnan(flagged.value["intrinsic colour"])
    g = P.fit(**i, fixed={"beta": 3.0, "gamma": 0.0}, n_start=1)
    assert g["params"]["beta"] == 3.0 and g["err"]["beta"] == 0.0 and g["nll"] > P.fit(**i, warm=g)["nll"] - 1e-6
    with pytest.raises(ValueError, match="parameters of this model"):
        P.fit(**i, fixed={"Rv": 3.1})


def test_transfer_with_gamma_dust_and_one_free_parameter():
    a = P.world(100, seed=314, dust_shape=2, limit=False)
    fit = P.fit(**P.inputs(a), fixed={k: v for k, v in a["truth"].items() if k != "gamma"}, dust_shape=2)
    b = P.inputs(P.world(100, seed=315, dust_shape=2, limit=False))
    t = P.transfer(fit, b, n_sim=32, boot=P.bootstrap(fit, n_boot=6))
    assert np.isfinite(t["p"])
    # Var(u) = .04^2 and Var(E) = .08^2 / 2, beta = 2, R = 3.
    assert np.isclose(t["beta"], (2 + 2 * 3) / 3)
    with pytest.raises(ValueError, match="n_sim"):
        P.transfer(fit, b, n_sim=8)
    single = P.transfer(fit, b | dict(p_low=np.ones(100)), n_sim=32)
    assert single["dof"] == 6 and np.isfinite(single["p"])
    assert any("p_low" in q for q in single["notes"])


def test_transfer_cannot_relabel_hosts_outside_the_stated_bins():
    a = P.world(100, seed=2, host="linear", limit=False)
    fit = P.fit(**P.inputs(a), fixed={k: v for k, v in a["truth"].items() if k != "gamma"})
    b = P.inputs(P.world(100, seed=13, host="linear", limit=False))
    with pytest.raises(ValueError, match="cover"):
        P.transfer(fit, b, bins=[-.1, .1], n_sim=20)
    with pytest.raises(ValueError, match="fewer than 10"):
        P.transfer(fit, b, bins=[-10, -9, 10], n_sim=20)


@pytest.fixture
def transfer_pair():
    kw = dict(limit=False, c_window=None, x1_window=None)
    d = P.inputs(P.world(100, seed=314, **kw))
    f = P.fit(**d, fixed={k: v for k, v in P.TRUTH.items() if k != "gamma"}, n_start=1)
    return f, P.inputs(P.world(80, seed=315, **kw))


def test_transfer_requires_supported_host_contrasts(transfer_pair):
    f, b = transfer_pair
    with pytest.raises(ValueError, match="fewer than 10"):
        P.transfer(f, b | dict(p_low=np.arange(80) < 1), n_sim=40)
    tiny = .5 + 1e-12 * (np.arange(80) % 2 - .5)
    t = P.transfer(f, b | dict(p_low=tiny), n_sim=40)
    assert t["dof"] == 6 and np.isclose(t["p"], P.transfer(f, b | dict(p_low=.5), n_sim=40)["p"])


def test_transfer_accepts_known_host_classes(transfer_pair):
    f, b = transfer_pair
    low = b["p_low"] >= .5
    binary = P.transfer(f, b | dict(host=low, p_low=None), n_sim=30)
    probability = P.transfer(f, b | dict(p_low=low), n_sim=30)
    assert binary["dof"] == probability["dof"] == 12
    assert np.allclose(binary["table"].observed, probability["table"].observed)


@pytest.mark.parametrize("bad_draw", [0, 1])
def test_transfer_never_compares_different_subsamples(transfer_pair, monkeypatch, bad_draw):
    f, b = transfer_pair
    draw, calls = P._draw, []

    def missing(*args):
        y, h = draw(*args)
        if len(calls) == bad_draw:  # One rejection sampler exhausted its budget, in the fixed or the varying model.
            y[:, 0] = np.nan
        calls.append(1)
        return y, h

    monkeypatch.setattr(P, "_draw", missing)
    with pytest.raises(ValueError, match="could not be drawn"):
        P.transfer(f, b, n_sim=40)


def test_transfer_flags_singular_prediction_covariance(transfer_pair, monkeypatch):
    f, b = transfer_pair
    monkeypatch.setattr(P, "_draw", lambda *args: (f["_data"].y[:, :80], None))
    with pytest.raises(ValueError, match="covariance"):
        P.transfer(f, b, n_sim=40)


def test_inputs_respects_masks_and_kept_rows():
    w = P.world(10, seed=17)
    w["x1"] = np.ma.array(w["x1"], mask=np.arange(10) == 0)
    with pytest.raises(ValueError, match="masked"):
        P._Data(**P.inputs(w))
    kept = (np.arange(10) != 0).astype(int)
    assert np.array_equal(P.inputs(w | dict(kept=kept))["x1"], w["x1"][1:])
    for k in (kept[:-1], kept + 1, np.ma.array(kept, mask=True)):
        with pytest.raises(ValueError, match="kept"):
            P.inputs(w | dict(kept=k))


def test_bad_input_is_refused():
    w = P.world(n=100, seed=35)
    i = P.inputs(w)
    with pytest.raises(ValueError, match="outside the selection"):
        P.fit(**{**i, "selection": dict(c_window=(-0.1, 0.1))})
    with pytest.raises(ValueError, match="centre the host"):
        P.fit(**{k: v for k, v in i.items() if k != "p_low"}, host=w["logm"])
    with pytest.raises(ValueError, match="not finite"):
        P.fit(**{**i, "c": np.where(np.arange(100) == 3, np.nan, i["c"])})
    with pytest.raises(ValueError, match="not both"):
        P.fit(**i, host=w["logm"] - 10)
    with pytest.raises(ValueError, match="no selection for"):
        P.fit(**{**i, "groups": np.repeat(["a", "b"], 50), "selection": {"a": {}}})
    with pytest.raises(ValueError, match="correlation above 1"):
        P.fit(**{**i, "cov": i["cov"] + np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]]) * 0.01})
    with pytest.raises(TypeError):
        P.fit(i["mB"], i["x1"], i["c"], i["cov"], i["mu"], i["p_low"])          # p_low must be named: host comes first in the signature


@pytest.mark.parametrize("updates, reason", [
    (dict(selection=dict(width=-.1, m_lim=18.5)), "width"),
    (dict(selection=dict(m_lim=np.nan)), "m_lim"),
    (dict(selection=dict(c_window=(np.nan, .5))), "window"),
    (dict(sigma_mu=-.1), "sigma_mu"),
    (dict(host_err=.2), "host_err"),
    (dict(p_low=None, host=[-1, 1], host_err=-.2), "host_err"),
    (dict(groups=["a", None]), "groups"),
    (dict(cov=np.tile([[1., .8, .8], [.8, 1., -.8], [.8, -.8, 1.]], (2, 1, 1))), "covariance"),
    (dict(cov=np.ma.array(np.zeros((2, 3, 3)), mask=True)), "mask"),
    (dict(c=np.ma.array([0., 0.], mask=[1, 0])), "mask"),
])
def test_invalid_errors_or_selection_cannot_be_used_in_the_likelihood(updates, reason):
    with pytest.raises(ValueError, match=reason):
        P._Data(**(P.inputs(P.world(2, seed=17)) | updates))


def test_world_options():
    w = P.world(n=(50, 70), survey=("near", "deep"), host="linear", dust_shape=2.0, logistic=True, x1_split=1.0, bend=0.05, pairs=0.2, correlated=False, seed=1)
    assert w["SYNTHETIC"] and len(w["mB"]) == 120 and set(w["groups"]) == {"near", "deep"} == set(w["selection"])
    assert np.all(w["cov"][:, 0, 2] == 0) and len(set(w["galaxy"])) < 120
    with pytest.raises(ValueError, match="unknown"):
        P.world(step=0.05)


def test_world_noiseless_and_invalid_options():
    w = P.world(n=20, logm_err=0., noise=0., sigma_v=0.)
    assert np.array_equal(w["p_low"], w["host_true"])
    assert not w["cov"].any() and not w["sigma_mu"].any()
    with pytest.raises(ValueError, match="host"):
        P.world(n=20, host="typo")
    with pytest.raises(ValueError, match="window"):
        P.world(n=2, c_window=(1., -1.))
    with pytest.raises(ValueError, match="passed selection"):
        P.world(n=2, c_window=(50., 51.))

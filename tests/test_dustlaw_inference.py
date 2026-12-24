"""SYNTHETIC passbands, truncated colour samples and multivariate errors."""
import numpy as np
import pytest
from scipy import integrate, stats

from sncandler import dustlaw as D


def test_optimizer_success_with_singular_curvature_is_not_a_measurement(monkeypatch):
    d = D.simulate_core_tail(180, -.04, .04, .05, beta=2., R=3., sigma_y=.1, seed=9)
    monkeypatch.setattr(D, "_hessian", lambda f, p, h: np.zeros((len(p), len(p))))
    for fit in (D.fit_core_tail(d["c"]), D.fit_joint_core_tail(d["c"], d["y"], 0., 0., 0.)):
        assert not fit["converged"] and fit["optimizer_success"]
        assert "Hessian" in fit["reason"]
        assert np.isnan(fit["tau"])


@pytest.mark.parametrize("seed", [0, 4, 6])
def test_tiny_joint_population_cannot_claim_convergence_with_missing_errors(seed):
    d = D.simulate_core_tail(9, -.04, .04, .05, beta=2., R=3., sigma_y=.1, seed=seed)
    f = D.fit_joint_core_tail(d["c"], d["y"], 0., 0., 0.)
    if f["converged"]:  # Different solvers can land on different stationary points.
        assert np.isfinite(list(f["se"].values())).all()
    else:
        assert f["reason"]


def test_photon_integral_uses_filter_nodes_and_declared_frame():
    wave, flux = np.array([3000., 5000., 7000., 9000.]), np.ones(4)
    band = ([6000, 6001, 6009, 6010], [0., 1., 1., 0.])
    for frame, factor in (("rest", 1.1), ("obs", 1.)):
        expected = D.a_lambda(6005 / factor, [.0, .1])[:, 0]
        a = D.band_extinction(wave, flux, band, [.0, .1], z=.1, frame=frame)
        np.testing.assert_allclose(a, expected, atol=1e-6)
    with pytest.raises(ValueError, match="frame"):
        D.band_extinction(wave, flux, band, 0.1, frame="host")
    with pytest.raises(ValueError, match="increasing"):
        D.band_extinction(wave[::-1], flux, band, 0.1)
    with pytest.raises(ValueError, match="flux"):
        D.band_extinction(wave, -flux, band, 0.1)


def test_passband_coverage_integrates_partial_ramps():
    # First 10% of a linear rise accounts for 0.5% of this triangular filter.
    lam = np.arange(5100., 7001.)
    band = ([5000., 6000., 7000.], [0., 1., 0.])
    assert np.isfinite(D.band_extinction(lam, np.ones_like(lam), band, .1))


@pytest.mark.parametrize("window", [(-np.inf, 0.), (-.05, np.inf), (-np.inf, np.inf), (.12, .3)])
def test_joint_density_against_independent_quadrature(window):
    c, y = max(-.01, window[0]), .24
    sc, sy, cov, mc, my, sig, sy0, beta, R, tau = .03, .04, .0007, -.05, .03, .04, .10, 2., 3.5, .08
    C = np.array([[sc**2 + sig**2, cov + beta*sig**2], [cov + beta*sig**2, sy**2 + sy0**2 + (beta*sig)**2]])
    noise = stats.multivariate_normal([mc, my], C)
    law = stats.exponnorm(tau / np.sqrt(C[0, 0]), loc=mc, scale=np.sqrt(C[0, 0]))
    mass = law.cdf(window[1]) - law.cdf(window[0])
    p = integrate.quad(lambda E: noise.pdf([c-E, y-R*E])*np.exp(-E/tau)/tau, 0., 5.)[0]
    got = D.joint_core_tail_loglike(c, y, sc, sy, cov, mc, my, sig, sy0, beta, R, tau, window)
    assert got == pytest.approx(np.log(p / mass), abs=2e-9)


def test_synthetic_draws_keep_the_requested_length_or_fail_explicitly():
    kw = dict(mu=-.05, sigma=.04, tau=.07, err=[.02, .04], beta=1.8, R=3., window=(-.01, .01), seed=17)
    d = D.simulate_core_tail(200, **kw)
    assert d["SYNTHETIC"] and all(len(d[k]) == 200 for k in ("c", "err", "y", "u", "E"))
    assert np.max(np.abs(d["c"])) <= .01
    np.testing.assert_array_equal(d["c"], D.simulate_core_tail(200, **kw)["c"])
    with pytest.raises(ValueError, match="window"):
        D.simulate_core_tail(20, -.01, .04, .05, window=(.1, -.1))
    with pytest.raises(ValueError, match="window"):
        D.simulate_core_tail(10, 0, .01, .01, window=(20., 21.))


def test_fits_do_not_broadcast_rows_or_resurrect_masks():
    c = np.ma.masked_array([0., .1, -.1, .15, .01], mask=[0, 0, 1, 1, 0])
    f = D.fit_core_tail(c)
    assert (f["n"], f["n_dropped"], f["converged"]) == (3, 2, False)
    with pytest.raises(ValueError, match="row"):
        D.fit_core_tail(c, np.ones((5, 1)))
    with pytest.raises(ValueError, match="weight"):
        D.fit_core_tail(c, weights=[-1., 1., 1., 1., 1.])
    assert not D.fit_core_tail(np.arange(10.) / 100, weights=np.zeros(10))["converged"]


def test_error_model_checks_before_inference():
    with pytest.raises(ValueError, match="cov"):
        D.fit_joint_core_tail([.1, .05], [.05, .01], .02, .03, .001)
    with pytest.raises(ValueError, match="cov"):
        D.tripp_errors([[1., 0, .8], [0, 1., .9], [.8, .9, 1.]], .15)
    with pytest.raises(ValueError, match="cov"):
        D.one_law([.1, .2, .3], [[1., .99, 0], [0, 1., 0], [0, 0, 1.]], lambda r: np.arange(3), [3.1])
    with pytest.raises(ValueError, match="grey|identif"):
        D.one_law([.1, .2, .3], np.eye(3), lambda r: np.ones(3), [3.1])


def test_ccm_infrared_cannot_measure_rv_independently_of_amplitude():
    wave = [10000., 11200., 16400., 22000., 28500.]

    def k(rv):
        return rv * D.ccm89(wave, rv)

    data = .2*k(3.1) + .03 + np.array([.01, -.01, .004, -.005, 0.])
    cov = np.eye(5)*.01**2
    for grey in (True, False):
        with pytest.raises(ValueError, match="R_V"):
            D.one_law(data, cov, k, grey=grey)
        fixed = D.one_law(data, cov, k, [3.1], grey=grey)
        assert fixed["dof"] == 4 - grey
    with pytest.raises(ValueError, match="R_V"):
        D.one_law(data, cov, lambda r: np.arange(5) + r)
    assert np.isfinite(D.one_law(data, cov, lambda r: np.arange(5) + r, grey=False)["chi2"])


def test_masked_extinction_inputs_and_ambiguous_joint_errors():
    vals = np.ma.array([.2, .5], mask=[0, 1])
    assert np.isnan(D.a_lambda([5000], vals)[1, 0])
    assert np.isnan(D.a_lambda(np.ma.array([5000., 6000.], mask=[0, 1]), .1)[1])
    with pytest.raises(ValueError, match="transmission"):
        D.band_extinction([4000., 7000.], [1., 1.], ([4200, 5200, 6200], np.ma.array([0., 1., 0.], mask=[0, 1, 0])), .1)
    for param in (dict(alpha=.14), dict(sigma_mu=.05)):
        with pytest.raises(ValueError, match="cov"):
            D.fit_joint_core_tail([.1, .15], [.3, .4], .02, .05, 0., **param)
    with pytest.raises(ValueError, match="row"):
        D.fit_joint_core_tail([.1, .15], .2, .01, .02, 0.)


def test_gaussian_null_and_very_narrow_intrinsic_core():
    c, y, mc, my = .12, .36, -.04, .05
    window = (-.25, .25)
    ref = stats.norm(mc, .05)
    assert D.core_tail_logpdf(c, mc, .04, 0., .03, window) == pytest.approx(
        ref.logpdf(c) - np.log(ref.cdf(window[1]) - ref.cdf(window[0])))
    C = [[.05**2, .04**2*2], [.04**2*2, .04**2*4 + .1**2]]
    expected = stats.multivariate_normal([mc, my], C).logpdf([c, y])
    assert D.joint_core_tail_loglike(c, y, .03, 0., 0., mc, my, .04, .1, 2, 3, 0.) == pytest.approx(expected)
    assert D.core_tail_logpdf(.12, -.09, 1.e-10, .07) == pytest.approx(-np.log(.07) - 3.)
    # y=2u+3E, c=u+E. As the residual noise vanishes the Jacobian is one.
    expected = stats.norm(0., .035).logpdf(0.) + stats.expon(scale=.04).logpdf(.12)
    assert D.joint_core_tail_loglike(c, y, 0., 0., 0., 0., 0., .035, 1.e-10, 2., 3., .04) == pytest.approx(expected)

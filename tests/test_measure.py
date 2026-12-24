"""SYNTHETIC mass probabilities, template support and masked local photometry."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from sncandler import measure as M


@pytest.mark.parametrize("scale", [1.e-18, 1., 1.e16, 1.e20])
def test_ridge_template_solution_does_not_depend_on_flux_units(scale):
    # The K correction fits fluxes scaled to 10 pc. Their numeric size can exceed 1e16.
    y, s = np.array([1., 2., 3.]), np.array([.1, .2, .3])
    L = np.average(y, weights=1. / s**2)
    expected = y / (1. + .01 * (s / L)**2)
    got = M.fit_templates(np.eye(3), y * scale, s * scale)
    np.testing.assert_allclose(got / scale, expected, rtol=1.e-12)
    sub = M.fit_templates(np.eye(3), y * scale, s * scale, subset=[2, 0])
    np.testing.assert_allclose(sub / scale, expected * [1., 0., 1.], rtol=1.e-12)


def test_nonnegative_templates_with_negative_observations_and_masked_errors():
    c = M.fit_templates(np.eye(3), [-1., 0., 1.], [.2] * 3)
    assert c[0] == c[1] == 0. and c[2] > 0
    with pytest.raises(ValueError, match="errors"):
        M.fit_templates(np.eye(3), [1., 2., 3.], np.ma.array([.3]*3, mask=[0, 1, 0]))


@pytest.mark.parametrize("observed,sigma,prior", [(10.8, .08, (9.5, .25)), (9.31, .07, (10.1, .32))])
def test_mass_probability_with_prior_uses_both_likelihood_components(observed, sigma, prior):
    eps, wide = (.05, .8) if observed < 9.5 else (.04, .4)

    def density(true):
        main = norm.pdf(observed, true, sigma)
        tail = norm.pdf(observed, true, np.hypot(sigma, wide))
        return norm.pdf(true, *prior) * ((1 - eps) * main + eps * tail)

    low, high = (quad(density, a, b, epsabs=1.e-13)[0] for a, b in ((5., 10.), (10., 15.)))
    assert M.prob_above(observed, sigma, prior=prior) == pytest.approx(high / (low + high), abs=1.e-9)


def test_invalid_errors_cannot_flip_a_mass_label():
    with np.errstate(all="raise"):
        p = M.prob_above([9., 11., 10., np.nan, 11.], [-.1, -.1, 0., .1, np.inf])
    assert np.isnan(p).all()
    m = np.array([9.3, 10., 10.8])
    exact = (.95, .96, .96) * norm.cdf((m - 10) / .2) + (.05, .04, .04) * norm.cdf((m - 10) / np.hypot(.2, [.8, .4, .4]))
    np.testing.assert_allclose(M.prob_above(m, .2), exact)
    np.testing.assert_allclose(M.prob_above(m, .2, tail=False, prior=(10., .2)), norm.cdf((m - 10.) / (.2 * np.sqrt(2))))


def test_insufficient_photometry_needs_no_templates(monkeypatch):
    monkeypatch.setattr(M, "library", lambda: pytest.fail("an impossible fit must not request templates"))
    for flux, err, z in [({}, {}, .1)] + [(dict(g=1., r=2., i=3.), dict(g=.1, r=.1, i=.1), z) for z in (np.nan, None)]:
        out = M.stellar_mass(flux, err, z, z_cmb=.1)
        assert np.isnan(out["logm"])


def test_fixed_profile_needs_no_sersic_column():
    assert M.sersic_index("DEV", None) == 4.
    assert M.sersic_index("EXP", None) == 1.
    assert M.sersic_index("SER", 2.5) == 2.5


def test_template_extrapolation_is_not_a_k_correction():
    lib = M.SedLibrary.__new__(M.SedLibrary)
    lib.z = np.array([0., .1])
    lib._obs = {"r": {0: np.array([2.]), 1: np.array([1.])}}
    assert lib.observed("r", .05)[0] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="redshift"):
        lib.observed("r", .5)


def test_masked_photometry_and_no_coverage():
    image = np.ma.array(np.full((9, 9), -1.), mask=False)
    image[4, 4] = 1.e6
    image.mask[4, 4] = True
    var = np.ma.array(np.ones((9, 9)), mask=False)
    var.mask[4, 5] = True
    f, v, miss = M.local_flux(image, var, 4, 4, 1., 1., 1., 1.)
    assert f < 0 and v > 0 and 0 < miss < 1
    image.mask = True
    for x in (4, 400):
        f, v, miss = M.local_flux(image, var, x, 4, 1., 1., 1., 1.)
        assert np.isnan(f) and np.isnan(v) and miss == 1.


def test_missing_radius_is_not_a_central_escape_speed():
    v = M.escape_speed(10., [1., 0., 2.], 1., [-9., 1., 0.])
    assert np.isnan(v[:2]).all()
    assert np.isfinite(v[2]) and v[2] > 0


def test_masked_mass_and_error_do_not_select_a_host():
    import pandas as pd
    from astropy.table import MaskedColumn
    m = MaskedColumn([9., 11., 11.], mask=[False, True, False])
    err = pd.Series([.1, .1, pd.NA], dtype="Float64")
    p = M.prob_above(m[:, None], err)
    assert p.shape == (3,) and np.isnan(p[1:]).all()
    assert p[0] == pytest.approx(.95 * norm.cdf(-10.) + .05 * norm.cdf(-1. / np.hypot(.1, .8)))
    assert np.isnan(M.convert_mass(m, "ztf_dr2", "hostsed")[1])
    assert np.isnan(M.prob_above(10., .1, prior=(m, .1))[1])
    assert np.isnan(M.prob_above([10., pd.NA], .1)[1])
    assert np.isnan(M.escape_speed(m, 1., 1., 1.)[1])
    assert np.isnan(M.escape_speed(10., 1., [0., np.inf, 1.], [1., 1., np.inf])).all()
    # An explicitly shaped grid of thresholds is still possible.
    assert M.prob_above(m[:, None], .1, threshold=np.array([[9.7, 10.]])).shape == (3, 2)


def test_missing_single_host_inputs_do_not_launch_a_fit(monkeypatch):
    import pandas as pd
    monkeypatch.setattr(M, "library", lambda: pytest.fail("no templates needed"))
    for missing in (None, np.ma.masked, pd.NA):
        out = M.stellar_mass(dict(g=missing, r=1., z=1.), dict(g=.01, r=.01, z=.01), .1)
        assert out["bands"] == "rz" and np.isnan(out["logm"])
        out = M.stellar_mass(dict(g=1., r=1., z=1.), dict(g=.01, r=.01, z=.01), missing)
        assert np.isnan(out["logm"])

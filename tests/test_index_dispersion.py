"""SYNTHETIC likelihood checks against independent scalar integration."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from sncandler import dossier, hostcard, hostsed as H


@pytest.fixture
def phot():
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z"],
                             flux=[650., 1250., 1730., 2160.], err_total=[33., 63., 87., 108.],
                             fit=True, limit=np.nan, status="ok"))


FAST = dict(systematics=False, prior="flat", ml_check=False, n_sfh=12, n_draws=40, ir="off",
            spec=H.GridSpec(logz=(0.,), av=(0.,), dust="calzetti"))
INDICES = {"Hb": (3.2, .3), "HdA": (4.5, .6)}
COV = pd.DataFrame([[.09, -.09], [-.09, .36]], index=list(INDICES), columns=list(INDICES))
KNOTS = np.arange(0., 301., 75.)


def curves(s):
    t = (s - 150.) / 75.
    return np.array([3. + .33 * t + .09 * t**2, 4. - .45 * t + .2 * abs(t - 1.)])


@pytest.fixture
def fixed(monkeypatch):
    class Fixed:
        sigma = KNOTS

        def composite(self, m, logz, sigma, **kw):
            assert self.sigma.min() <= sigma <= self.sigma.max()
            return {k: np.full(len(m), y) for k, y in zip(INDICES, curves(sigma))}

    monkeypatch.setattr(H, "index_grid", Fixed)


@pytest.mark.parametrize("mu,sd", [(150., 25.), (225., 0.005), (0., 20.), (298., 18.), (78., 100.), (300., 800.)])
def test_marginal_likelihood_and_moments(phot, fixed, mu, sd):
    ref = H.fit(phot, .05, .05, **FAST)
    got = H.fit(phot, .05, .05, indices=INDICES, index_cov=COV, sigma_kms=mu, sigma_kms_err=sd, **FAST)
    obs = np.array([x[0] for x in INDICES.values()])
    cov = COV.to_numpy() + np.diag([H.INDEX_FLOOR[k]**2 for k in INDICES])
    weight = np.linalg.inv(cov)
    support = ndtr((300.-mu) / sd) - ndtr(-mu/sd)
    assert got["index_sigma_support"] == pytest.approx(support)
    assert got["index_sigma_method"] == "truncated_normal"
    assert any(f["code"] == "sigma_grid_edge" for f in got["flags"]) == (support < .975)

    def average(f):
        lo, hi = max(-12., -mu / sd), min(12., (300.-mu)/sd)
        nodes = [(k-mu)/sd for k in KNOTS if lo < (k-mu)/sd < hi]
        v, _ = quad(lambda t: f(curves(mu + sd*t)) * np.exp(-t*t/2), lo, hi, epsabs=1.e-12, points=nodes)
        return v / support / np.sqrt(2*np.pi)

    mean = np.array([average(lambda x: x[i]) for i in range(2)])
    scatter = np.array([[average(lambda x: (x[i]-mean[i])*(x[j]-mean[j])) for i in range(2)] for j in range(2)])
    like = average(lambda x: np.exp(-.5 * (obs - x) @ weight @ (obs - x)))
    assert got["log_evidence"] - ref["log_evidence"] == pytest.approx(np.log(like), abs=1.e-8)
    np.testing.assert_allclose(list(got["index_model_best"].values()), mean, atol=1.e-9, rtol=1.e-9)
    np.testing.assert_allclose(got["index_cov_best"], cov + scatter, atol=1.e-9, rtol=1.e-9)
    assert got["index_chi2_best"] == pytest.approx((obs - mean) @ np.linalg.solve(cov + scatter, obs - mean))
    assert got["index_loglike_best"] == pytest.approx(np.log(like), abs=1.e-8)


def test_zero_error_matches_fixed_and_unknown_error_is_shared(phot, fixed):
    args = dict(indices=INDICES, sigma_kms=150., **FAST)
    exact = H.fit(phot, .05, .05, **args)
    zero = H.fit(phot, .05, .05, sigma_kms_err=0., **args)
    assert exact["index_sigma_method"] == "fixed"
    assert zero["log_evidence"] == exact["log_evidence"]
    unknown = H.fit(phot, .05, .05, indices=INDICES, **FAST)
    assert unknown["index_sigma_method"] == "linear_prior"
    assert unknown["index_cov_best"][0][1] != 0.
    base = H.fit(phot, .05, .05, **FAST)
    for result in (exact, zero, unknown):
        assert result["log_evidence"] - base["log_evidence"] == pytest.approx(result["index_loglike_best"])


def test_known_sigma_above_library_is_not_silent(phot, fixed):
    result = H.fit(phot, .05, .05, indices=INDICES, sigma_kms=450., **FAST)
    assert any(f["code"] == "sigma_grid_edge" for f in result["flags"])
    assert list(result["index_model_best"].values()) == pytest.approx(curves(300.))


@pytest.mark.parametrize("mu,sd", [(120., np.nan), (120., -10.), (120., np.inf), (-1., 10.), (None, 20.), (310., 20.), (np.nan, 5.)])
def test_incoherent_dispersion(phot, fixed, mu, sd):
    with pytest.raises(ValueError, match="sigma_kms"):
        H.fit(phot, .05, .05, indices=INDICES, sigma_kms=mu, sigma_kms_err=sd, **FAST)


def test_common_dispersion_forwarded_in_nested_fits(phot, fixed, monkeypatch):
    monkeypatch.setattr(H, "_red_light", lambda *a: .5)
    original = H.fit
    seen = []

    def record(*args, **kw):
        seen.append((kw.get("sigma_kms"), kw.get("sigma_kms_err")))
        return original(*args, **kw)

    monkeypatch.setattr(H, "fit", record)
    result = original(phot, .05, .05, indices=INDICES, sigma_kms=155., sigma_kms_err=20.,
                      **{**FAST, "prior": "auto", "systematics": True})
    assert len(seen) == 4 and set(seen) == {(155., 20.)}
    assert result["index_sigma_method"] == "truncated_normal"


@pytest.mark.parametrize("value,error,flag,expected", [
    (120., 11., "ok", (120., 11.)), (120., np.nan, "ok", (120., None)),
    (120., -999., "check", (120., None)), (120., 20., "bad", (None, None)),
    (-999., 20., "ok", (None, None)), (np.nan, 11., "ok", (None, None)),
])
def test_card_forwards_measured_uncertainty(phot, monkeypatch, value, error, flag, expected):
    monkeypatch.setattr(H, "fibre_photometry", lambda *args: SimpleNamespace(table=phot))
    seen = []

    def capture(*args, **kw):
        seen.append((kw.get("sigma_kms"), kw.get("sigma_kms_err")))
        return {}

    monkeypatch.setattr(H, "fit", capture)
    r = pd.Series(dict(dn4000_raw=1.5, dn4000_raw_err=.03, hda_raw=4., hda_raw_err=.4,
                       sigma_star=value, sigma_star_err=error, sigma_star_flag=flag))
    hostcard._fibre(dossier.Dossier("SYNTHETIC"), SimpleNamespace(ra=10., dec=20.), r, .05, .05)
    assert seen == [expected]

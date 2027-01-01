"""Synthetic held-out fluxes with shared errors and uncertain fitted amplitudes."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from sncandler import hostsed as H

Z = .05
HELD = ["wise_w1", "wise_w2"]
OPT = dict(n_sfh=1, n_draws=90, systematics=False, ml_check=False, ir="off", prior="flat",
           spec=H.GridSpec(logz=(0.,), av=(.35,), dlog_age=.4, log_tau=(0.,)))


def photometry():
    t = pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z", *HELD], status="ok", fit=True,
                          flux=[650., 1250., 1740., 2160., 1690., 1030.], err_total=[33., 63., 87., 108., 85., 52.], limit=np.nan))
    s = t.err_total.to_numpy()
    u = np.array([.3, -.6, .4, -.3, .7, -.5])
    c = np.outer(s, s) * (np.diag(1. - u**2) + np.outer(u, u))
    return t, pd.DataFrame(c, index=t.band, columns=t.band)


def run(t, c, held=HELD, **options):
    return H.fit(t, Z, Z, flux_cov=c, predict_bands=held, **{**OPT, "predictive_grid": True, **options})


def moments(o, bands=HELD, source="supplied"):
    joint = o["flux_prediction_joint"]
    assert joint["bands"] == bands and joint["conditional_covariance"] == source
    json.dumps(joint, allow_nan=False)
    values = [np.asarray(joint[k]) for k in ("conditional_mean", "conditional_noise_cov", "predictive_cov")]
    rows = [o["flux_prediction"][k] for k in bands]
    np.testing.assert_allclose(values[0], [r["conditional_mean"] for r in rows], rtol=2.e-11, atol=1.e-11)
    for key, matrix in zip(("conditional_noise_sd", "predictive_sd"), values[1:]):
        np.testing.assert_allclose(matrix.diagonal(), [r[key]**2 for r in rows], rtol=2.e-11)
        np.testing.assert_allclose(matrix, matrix.T, rtol=1.e-12, atol=1.e-12)
        assert np.linalg.eigvalsh(matrix).min() > 0.
    return values


@pytest.mark.parametrize("scale", [1., .04])
@pytest.mark.parametrize("held", [HELD, ["decam_z", "decam_r", "wise_w2"]])
def test_grid_covariance_matches_conditioned_gaussian_and_integrated_amplitude(scale, held):
    t, c = photometry()
    t.flux *= scale
    o = run(t, c, held)
    d = o["flux_cov_order"]
    mean, noise, cov = moments(o, held)
    # Compute noise conditioning from the full precision, then integrate
    # the sampler's amplitude, including mass reset to the mode.
    precision = pd.DataFrame(np.linalg.inv(c), index=t.band, columns=t.band)
    residual = np.linalg.inv(precision.loc[held, held].to_numpy())
    response = -residual @ precision.loc[held, d].to_numpy()
    y = t.set_index("band").loc[d, "flux"].to_numpy()
    v = np.array([o["model_flux_best"][k] for k in d])
    f = np.array([o["model_flux_best"][k] for k in held])
    iv = np.linalg.solve(c.loc[d, d], v)
    sn = (y @ iv) / np.sqrt(v @ iv)
    assert sn > 0.
    slope = (f - response @ v) / np.sqrt(v @ iv)

    def moment(power):
        def term(x):
            return (sn + (x if x > -sn else 0.))**power * np.exp(-.5*x**2) / np.sqrt(2*np.pi)
        return sum(quad(term, a, b, epsabs=1.e-12)[0] for a, b in [(-np.inf, -sn), (-sn, 0.), (0., np.inf)])

    centre = moment(1)
    np.testing.assert_allclose(noise, residual, rtol=3.e-12, atol=1.e-9)
    np.testing.assert_allclose(mean, response @ y + centre * slope, rtol=3.e-11, atol=1.e-9)
    np.testing.assert_allclose(cov, residual + np.outer(slope, slope)*(moment(2)-centre**2), rtol=2.e-10, atol=1.e-8)


def test_joint_prediction_preserves_request_order_and_ignores_held_fluxes():
    t, c = photometry()
    a, draws = run(t, c, return_draws=True)
    b, d = run(t, c, return_draws=True, predictive_grid=False)
    assert "flux_prediction_joint" not in b
    pd.testing.assert_frame_equal(draws, d)
    x = moments(a)
    t.loc[t.band.isin(HELD), "flux"] *= -3.
    y = moments(run(t.iloc[::-1], c.iloc[::-1, ::-1], HELD[::-1], seed=76, n_draws=132), HELD[::-1])
    for p, q in zip(x, y):
        np.testing.assert_allclose(p, np.flip(q), rtol=1.e-11, atol=1.e-8)


def test_joint_prediction_is_missing_without_a_complete_covariance():
    t, c = photometry()
    sub = c.drop(index=HELD[:1], columns=HELD[:1])
    o = run(t, sub)
    assert o["flux_prediction_joint"]["conditional_covariance"] == "incomplete"
    assert "predictive_cov" not in o["flux_prediction_joint"]
    assert o["flux_prediction"][HELD[1]]["conditional_covariance"] == "supplied"
    assert "flux_prediction_joint" not in run(t, c, HELD[:1])
    t.loc[t.band == HELD[0], "status"] = "no_data"
    assert "flux_prediction_joint" not in run(t, None)


def test_joint_prediction_mixes_mean_differences_in_priors_and_redshift(monkeypatch):
    t, c = photometry()
    monkeypatch.setattr(H, "_red_light", lambda *x: .42)
    kw = dict(OPT, predictive_grid=True, predict_bands=HELD, flux_cov=c, n_sfh=16, spec=H.GridSpec(logz=(-.3, .1), av=(0., .45)))

    def verify(result, parts, weights):
        means, noises, covs = zip(*(moments(p) for p in parts))
        centre = np.average(means, axis=0, weights=weights)
        total = sum(w*(q+np.outer(m-centre, m-centre)) for w, m, q in zip(weights, means, covs))
        for actual, expected in zip(moments(result), (centre, np.average(noises, axis=0, weights=weights), total)):
            np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-8)

    parts = [H.fit(t, Z, Z, **dict(kw, prior=p)) for p in ("flat", "optical")]
    verify(H.fit(t, Z, Z, **dict(kw, prior="auto")), parts, [.42, .58])
    z = [.043, .059]
    pz = H.fit_pz(t, z, [.25, .75], same_fluxes=True, z_cmb=z, discrete=True, step=0., **kw)
    verify(pz, [H.fit(t, x, x, **kw) for x in z], [.25, .75])

def test_joint_multiple_shapes_and_transferred_colours_match_long_draws():
    anchor = H.Measurement("decam_r", 125., 9., "LS", "total", .88)
    raw = {"modelFlux_"+b: 7. for b in "rug"} | {"modelFluxIvar_"+b: 1. for b in "rug"}
    colours = H.sdss_measurements(raw, anchor, bands="ug")
    other = [H.Measurement(b, f, 5., "LS", "total") for b, f in zip(
        ("decam_g", "decam_z", "wise_w1", "wise_w2"), (85., 185., 110., 75.))]
    t = H.combine([anchor]+colours+other, .035)[0]
    held = ["sdss_g", "wise_w1"]
    o, draws = run(t, None, held, n_sfh=18, spec=H.GridSpec(logz=(-.1, .1), av=(0., .5, 1.)),
                   colour_response=True, n_draws=24000, return_draws=True)
    mean, noise, cov = moments(o, held, "assembled")
    fitted = o["flux_cov_order"]
    n = len(fitted)
    v = t.set_index("band", drop=False).loc[[*fitted, *held]]
    c = H.flux_covariance(v)
    beta = np.linalg.solve(c[:n, :n], c[:n, n:])
    samples = draws[["flux_"+k for k in v.band]].to_numpy()
    centres = samples[:, n:] + (v.flux.to_numpy()[:n] - samples[:, :n]) @ beta
    ref = c[n:, n:] - c[n:, :n] @ beta
    np.testing.assert_allclose(noise, ref, atol=1.e-9)
    sd = np.sqrt(cov.diagonal())
    assert np.max(np.abs(mean - centres.mean(axis=0))/sd) < .04
    assert np.max(np.abs(cov - ref - np.cov(centres.T))/np.outer(sd, sd)) < .035

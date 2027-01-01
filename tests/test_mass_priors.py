"""SYNTHETIC mass-dependent priors integrated over every grid point without rounding."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp, ndtr

from sncandler import hostsed as H, _massgrid


def measurement():
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1"],
                             flux=[300., 620., 1100., 600.], err_total=[65., 138., 207., 147.],
                             status="ok", limit=np.nan, fit=True))


@pytest.mark.parametrize("av", [
    [0.], [.8], [1., 1., 1.], [.5, .8, 1.1], [1.1, .8, .5],
    [.1, .1, .16, .4, 1.], np.arange(51)/20., [.01, .014, .12, .24, .93],
])
def test_normalization_uses_all_nodes_and_multiplicities(av):
    mass = np.array([1., 8.5, 8.901, 9.022, 9.9998, 10.0002, 10.04999, 10.05001, 11.5, 23.])
    n = len(av)
    idx = np.tile(np.arange(n*3), len(mass))
    scale = np.repeat(H.mean_av(mass), 3*n)
    v = H._log_av_prior(np.array(av), idx, scale).reshape(len(mass), 3, n)
    logw = -np.array(av)[None, :]/H.mean_av(mass)[:, None]
    ref = logw + np.log(n) - logsumexp(logw, axis=1, keepdims=True)
    np.testing.assert_allclose(np.exp(v).mean(axis=2), 1., atol=1.e-13, rtol=0.)
    for j in range(3):
        np.testing.assert_allclose(v[:, j], ref, atol=1.e-12, rtol=0.)


def test_irregular_custom_nodes_in_blocks():
    rng = np.random.default_rng(730)
    av = rng.uniform(.01, 2.7, size=63)
    index = rng.integers(0, 3*len(av), size=19481)
    scale = H.mean_av(rng.uniform(6., 12., size=len(index)))
    v = H._log_av_prior(av, index, scale)
    for i in range(0, len(v), 37):
        a = -av/scale[i]
        ref = a[index[i] % len(av)] + np.log(len(av)) - logsumexp(a)
        assert v[i] == pytest.approx(ref, abs=1.e-12)


def test_very_small_fixed_scale_on_positive_dust_nodes():
    t = measurement()
    spec = H.GridSpec(av=(.3, .4, .65), av_scale=1.e-6)
    kw = dict(n_sfh=128, n_draws=200, ml_check=False, systematics=False, prior="flat",
              thresholds=(10.,), threshold_method="grid", ir="off")
    with np.errstate(divide="raise", invalid="raise"):
        o = H.fit(t, .055, .055, spec=spec, **kw)
    assert o["av_p50"] == pytest.approx(.3)
    assert np.isfinite(o["log_evidence"])


@pytest.mark.parametrize("dust", ["calzetti", "kc13"])
@pytest.mark.parametrize("metal,scale", [("gallazzi05", None), ("flat", "mass"), ("gallazzi05", "mass")])
def test_full_prior_against_independent_reweighting(dust, metal, scale, monkeypatch):
    t = measurement()
    spec = H.GridSpec(logz=(-.67, -.25, .08, .33), av=(0., .13, .33, .52, .83, 1.1),
                      delta=(-.4, .1), av_scale=scale, z_prior=metal, dust=dust)
    answer = {}
    add = _massgrid.Grid.add
    def check(self, w, kept, ff, fd, live, parts):
        # Independently evaluate every template before any pruning by the fitter.
        ok = np.flatnonzero((ff > 0.) & (fd > 0.))
        i, j, k = parts(ok)
        m = np.log10(fd.flat[ok]/ff.flat[ok]*live[i, j])
        sn = fd.flat[ok]/np.sqrt(ff.flat[ok])
        f = t.flux.to_numpy()
        q = f@np.linalg.solve(H.flux_covariance(t), f)
        lw = .5*(sn**2-q) - np.log(sn)
        if metal == "gallazzi05":
            mass, med, lo, hi = H.GALLAZZI05
            centre = np.interp(m, mass, med)
            sigma = np.maximum(.1, np.interp(m, mass, .5*(hi-lo)))
            lw += -.5*((np.array(spec.logz)[j]-centre)/sigma)**2 - np.log(sigma)
        if scale is not None:
            nodes = np.array(spec.av)
            a = -nodes[None, :]/H.mean_av(m)[:, None]
            lw += a[np.arange(len(i)), k % len(nodes)] - logsumexp(a, axis=1) + np.log(len(nodes))
        norm = logsumexp(lw)
        p = np.exp(lw-norm)
        answer["evidence"] = norm - np.log(ff.size)
        answer["ess"] = 1./np.sum(p*p)
        answer["p10"] = p@(ndtr(-sn*np.expm1(np.log(10.)*(10.-m))) + ndtr(-sn)*(m>10.))
        return add(self, w, kept, ff, fd, live, parts)
    monkeypatch.setattr(_massgrid.Grid, "add", check)
    o = H.fit(t, .055, .055, spec=spec, n_sfh=128, n_draws=350, ml_check=False, systematics=False,
              ir="off", prior="flat", thresholds=(10.,), threshold_method="grid")
    assert answer["ess"] > H.ESS_MIN
    assert o["log_evidence"] == pytest.approx(answer["evidence"], abs=1.e-9)
    assert o["ess"] == pytest.approx(answer["ess"], rel=5.e-9)
    assert o["p_logm_above"][10.] == pytest.approx(answer["p10"], abs=1.e-9)

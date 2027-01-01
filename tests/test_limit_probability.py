"""SYNTHETIC. Leave-one-limit-out predictive probabilities, including negative draws."""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from sncandler import _massgrid as G, hostsed as H

FAST = dict(systematics=False, ml_check=False, n_sfh=36, n_draws=200, ir="off", prior="flat")


def photo(depth=500., scale=1.):
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1"],
                             flux=np.array([650., 1250., np.nan, 2160., 1690.])*scale, err_total=[33., 63., depth, 108., 85.],
                             status=["ok", "ok", "limit", "ok", "ok"], fit=True,
                             limit=[np.nan, np.nan, depth, np.nan, np.nan]))


def ref(t, rate, threshold):
    # Integrate over the flux-normalization noise directly. Split at sharp transitions.
    lo = max(-14., -t)
    points = [(threshold-s)/rate - t for s in [-9., -3., 0., 3., 9.]] if rate else []
    mass = ndtr(-t) * ndtr(threshold - rate*t)
    v, _ = quad(lambda x: np.exp(-.5*x*x) * ndtr(threshold - rate*(t+x)), lo, 14.,
                points=[x for x in points if lo < x < 14.], epsabs=2.e-14, epsrel=1.e-12)
    return mass + v / np.sqrt(2. * np.pi)


@pytest.mark.parametrize("threshold", [.01, .8, 3., 5., 10.])
def test_against_independent_integrals(threshold):
    pairs = [(t, q) for t in [1.e-7, .4, 1., 4., 9., 15., 40.]
             for q in [-2., -1.e-6, 0., 1.e-7, .5, 6., 70., 1.e4, 1.e6, threshold/t]]
    t, q = np.array(pairs).T
    p = G.nondetection(t, q, threshold)
    want = [ref(a, b, threshold) for a, b in pairs]
    assert np.all((p>=0.) & (p<=1.))
    np.testing.assert_allclose(p, want, rtol=2.e-12, atol=2.e-14)


def test_extreme_rates_and_negative_normalization_atom():
    t = np.array([.2, .2, .2, 100.])
    r = np.array([np.inf, -np.inf, 20., .1])
    p = G.nondetection(t, r, 3.)
    assert p[0] == 0. and p[1] == 1.
    assert p[2] == pytest.approx(ref(.2, 20., 3.))
    assert abs(p[2]-ndtr((3.-20.*.2)/np.hypot(1., 20.))) > .25
    assert p[3] == pytest.approx(ndtr(-7./np.hypot(1., .1)), abs=1.e-20)


def test_held_out_limit_never_changes_the_input_fit_or_its_draws():
    kw = dict(return_draws=True, predict_bands=["decam_i"], **FAST)
    deep, d = H.fit(photo(100.), .05, .05, **kw)
    shallow, s = H.fit(photo(900.), .05, .05, **kw)
    pd.testing.assert_frame_equal(d, s)
    assert shallow["log_evidence"] == deep["log_evidence"]
    assert deep["p_nondetection"]["decam_i"] < 1.e-4
    assert shallow["p_nondetection"]["decam_i"] > .75
    nom = H.fit(photo(500.), .05, .05, **{**kw, "return_draws": False, "seed": 9})
    again = H.fit(photo(500.), .05, .05, **{**kw, "return_draws": False, "n_draws": 57})
    assert nom["p_nondetection"] == again["p_nondetection"]


def test_prediction_on_a_single_template(monkeypatch):
    g = H.grid()
    m = np.zeros((1, len(g.age)))
    m[0, 10] = 1.
    monkeypatch.setattr(H, "continuity_draws", lambda *a, **kw: (m, m[:, 0], m @ g.age / 1.e9, None))
    kw = dict(predict_bands="decam_i", n_sigma_limit=2.5,
              spec=H.GridSpec(logz=(0.,), av=(0.,), z_prior="flat"), **FAST)
    o = H.fit(photo(33., .02), .05, .05, **kw)
    flux = o["model_flux_best"]["decam_i"]
    assert o["snr"] < 1.
    assert o["p_nondetection"]["decam_i"] == pytest.approx(ref(o["snr"], flux/33./o["snr"], 2.5), abs=1.e-12)


def test_prior_and_redshift_weighting(monkeypatch):
    t = photo()
    kw = dict(predict_bands=["decam_i"], **FAST)

    def calc(z, prior):
        return H.fit(t, z, z, **{**kw, "prior": prior})["p_nondetection"]["decam_i"]

    monkeypatch.setattr(H, "_red_light", lambda *a: .34)
    assert calc(.05, "auto") == pytest.approx(.34*calc(.05,"flat")+.66*calc(.05,"optical"))
    z = [.045,.058]
    pz = H.fit_pz(t, z, [.4, .6], same_fluxes=True, z_cmb=z, discrete=True, **kw)
    assert pz["p_nondetection"]["decam_i"] == pytest.approx(.4*calc(z[0],"flat")+.6*calc(z[1],"flat"))


def test_check_each_limit_separately_and_keep_reasons():
    other = pd.DataFrame([dict(band="galex_nuv", flux=np.nan, err_total=50., status="limit", fit=True, limit=50.)])
    t = pd.concat([photo(35.), other], ignore_index=True)
    diag = H.check_limits(t, .05, .05, **FAST)
    assert list(diag.band) == ["decam_i", "galex_nuv"]
    assert list(diag.n_other_limits) == [1, 1]
    a, b = diag.itertuples()
    assert a.status == "ok" and a.suspect and a.p_nondetection < .001
    assert a.threshold == 105. and a.predicted > 105.
    assert b.status == "bad_refit" and not b.suspect and np.isnan(b.p_nondetection)
    assert "limits_inconsistent" in b.flags


def test_unsupported_and_unusable_limits_never_look_like_detections():
    t = photo(0.)
    o = H.check_limits(t, .05, .05, **FAST)
    assert o.status.tolist() == ["invalid_depth"] and o.p_nondetection.isna().all()
    t = photo()
    t.loc[t.band=="decam_i","band"] = "galex_fuv"
    o = H.check_limits(t, .9, .9, **FAST)
    assert o.status.tolist() == ["outside_grid"] and not o.suspect.any()
    t = photo().iloc[:3]
    assert H.check_limits(t, .05, .05, **FAST).status.tolist() == ["bad_refit"]
    t = photo(500., scale=.01)
    assert H.check_limits(t, .05, .05, **FAST).status.tolist() == ["limit_only"]
    q = H.check_limits(t[t.status=="ok"], .05, .05, **FAST)
    assert q.empty and "band" in q


@pytest.mark.parametrize("kw", [{"predict_bands":"decam_r"}, {"return_draws":True}, {"prob_min":0.}, {"prob_min":np.nan}])
def test_invalid_requests(kw):
    with pytest.raises(ValueError):
        H.check_limits(photo(), .05, .05, **kw)

@pytest.mark.parametrize("z", [np.nan, None, "bad", -1., 25.])
def test_invalid_wavelength_redshift_cannot_be_misdiagnosed_as_a_band_failure(z):
    row = H.check_limits(photo(35.), z, .05, **FAST).iloc[0]
    assert row.status == "bad_refit" and "no_redshift" in row["flags"]
    assert not row.suspect and np.isnan(row.p_nondetection)


def test_read_back_redshift_and_ignore_an_unselected_alternative():
    t = photo(35.)
    duplicate = t[t.band.eq("decam_i")].assign(fit=False, limit=1.e6, err_total=1.e6)
    other = pd.concat([t, duplicate])
    a = H.check_limits(t, .05, .05, **FAST)
    b = H.check_limits(other, "0.05", .05, **FAST)
    pd.testing.assert_frame_equal(a, b)

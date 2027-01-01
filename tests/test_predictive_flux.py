"""Synthetic checks for a held-out noisy flux given the retained measurements."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from sncandler import _photometry as P, hostsed as H

FAST = dict(n_sfh=8, n_draws=250, systematics=False, ml_check=False, ir="off", prior="flat",
            spec=H.GridSpec(logz=(0.,), av=(0.,.45)))


def test_posterior_predictive_mixture_handles_a_shared_error():
    # Correlation .8, measured errors 2 and 5. The held-out noise given
    # the retained noise has mean twice the retained residual and SD 3.
    f = np.array([2., -1.])
    cov = np.array([[4., 8.], [8., 25.]])
    models = np.array([[1., 0.], [2., .5], [3., 3.]])
    m = np.array([2., .5, 1.])
    r = P.conditional_flux(f,cov,models)
    assert r["conditional_mean"] == pytest.approx(m.mean())
    assert r["conditional_noise_sd"] == pytest.approx(3.)
    assert r["predictive_sd"] == pytest.approx(np.sqrt(9.+m.var()))
    assert r["conditional_pull"] == pytest.approx((-1.-m.mean())/np.sqrt(9.+m.var()))
    p = ndtr((-1.-m)/3.).mean()
    assert r["predictive_cdf"] == pytest.approx(p)
    assert r["predictive_p"] == pytest.approx(2.*p)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_rare_held_flux_retains_small_tail_probability(sign):
    f = np.array([.1, sign*12.])
    r = P.conditional_flux(f,np.eye(2),np.zeros((3,2)))
    assert r["predictive_p"] == pytest.approx(2.*ndtr(-12.), rel=1.e-12,abs=0.)
    assert r["log_predictive_p"] == pytest.approx(np.log(2.*ndtr(-12.)))
    f[1] *= 100.
    r = P.conditional_flux(f,np.eye(2),np.zeros((3,2)))
    assert r["predictive_p"] == 0. and np.isfinite(r["log_predictive_p"])


def phot():
    t = pd.DataFrame(dict(band=["decam_g","decam_r","decam_i","decam_z","wise_w1"],
                      status="ok",fit=True,flux=[650.,1250.,1740.,2160.,1690.],
                      err_total=[33.,63.,87.,108.,85.],limit=np.nan))
    u = t.err_total.to_numpy()
    c = np.outer(u,u)*(.7*np.eye(len(t))+.3)
    return t,pd.DataFrame(c,index=t.band,columns=t.band)


def test_check_bands_matches_gaussian_block_solution_without_changing_simple_output():
    t,c = phot()
    t.loc[5] = ["wise_w2","limit",True,np.nan,310.,310.]
    args = dict(FAST,flux_cov=c.iloc[::-1],pull_max=np.inf)
    plain = H.check_bands(t,.05,.05,**args)
    detailed = H.check_bands(t,.05,.05,detailed=True,**args)
    pd.testing.assert_frame_equal(plain,detailed[list(plain)])
    assert detailed.conditional_covariance.eq("supplied").all()
    for x in detailed.itertuples():
        r,d = H.fit(t,.05,.05,return_draws=True,predict_bands=x.band,flux_cov=c,**FAST)
        used = r["flux_cov_order"]
        y = t.set_index("band").loc[used,"flux"].to_numpy()
        m = d[["flux_"+b for b in used]].to_numpy()
        u = np.linalg.solve(c.loc[used,used], c.loc[used,x.band])
        predicted = d["flux_"+x.band].to_numpy()+(y-m)@u
        sigma = np.sqrt(c.loc[x.band,x.band]-c.loc[x.band,used].to_numpy()@u)
        assert x.conditional_mean == pytest.approx(predicted.mean())
        assert x.conditional_noise_sd == pytest.approx(sigma)
        assert x.predictive_cdf == pytest.approx(ndtr((x.flux-predicted)/sigma).mean())


def test_incomplete_covariance_for_an_extra_band_is_not_assumed_independent():
    t,c = phot()
    t.loc[5] = ["ps1_r","ok",False,1650.,12.,np.nan]
    s = H.check_bands(t,.05,.05,detailed=True,pull_max=np.inf,flux_cov=c,**FAST)
    r = s.set_index("band").loc["ps1_r"]
    assert r.conditional_covariance=="incomplete" and np.isnan(r.predictive_p)
    assert np.isfinite(r.pull)
    a = H.check_bands(t,.05,.05,detailed=True,pull_max=np.inf,**FAST)
    np.testing.assert_allclose(a.conditional_noise_sd,a.err_total)
    assert a.conditional_covariance.eq("assembled").all()


def test_transfer_uses_the_joint_covariance_and_excludes_dependents():
    a = H.Measurement("decam_r", 125., 9., "LS", "total", .88)
    raw = {"modelFlux_"+b:7. for b in "rug"} | {"modelFluxIvar_"+b:1. for b in "rug"}
    ms = H.sdss_measurements(raw,a,bands="ug")
    other = [H.Measurement(b,f,5.,"LS","total") for b,f in zip(("decam_g","decam_z","wise_w1"),(85.,185.,110.))]
    t = H.combine([a]+ms+other,.035)[0]
    table = H.check_bands(t,.05,.05,detailed=True,pull_max=np.inf,colour_response=True,**FAST).set_index("band")
    assert table.conditional_covariance.eq("assembled").all()
    assert table.at["sdss_g","conditional_noise_sd"] < table.at["sdss_g","err_total"]
    assert table.at["decam_r","conditional_noise_sd"] == pytest.approx(table.at["decam_r","err_total"])
    assert set(table.at["decam_r","dependents"].split(","))=={"sdss_u","sdss_g"}


def test_failed_refits_and_clipping():
    t,c = phot()
    a = H.check_bands(t.iloc[:3],.05,.05,detailed=True,**FAST)
    assert a.conditional_covariance.eq("no_model").all()
    assert a.predictive_p.isna().all()
    t.loc[4,"flux"] *= 10.
    a = H.check_bands(t,.05,.05,detailed=True,pull_max=2.,flux_cov=c,**FAST)
    assert a.iteration.max()>1 and a.conditional_covariance.eq("supplied").all()
    assert np.isfinite(a.log_predictive_p).all()


@pytest.mark.parametrize("target", ["observed", "model", "covariance"])
def test_missing_values_never_look_like_a_perfect_tail(target):
    f = np.array([1., 2.])
    c = np.eye(2)
    m = np.zeros((3,2))
    {"observed":f,"model":m,"covariance":c}[target].flat[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        P.conditional_flux(f,c,m)

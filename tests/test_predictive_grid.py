"""Analytical and synthetic checks for measured-band grid predictions."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from sncandler import hostsed as H

FAST = dict(n_sfh=1, n_draws=90, systematics=False, ml_check=False, ir="off", prior="flat",
            spec=H.GridSpec(logz=(0.,), av=(.35,), dlog_age=.4, log_tau=(0.,)))
Z = .05


def case():
    t = pd.DataFrame(dict(band=["decam_g","decam_r","decam_i","decam_z","wise_w1"],
                          status="ok", fit=True, flux=[650.,1250.,1740.,2160.,1690.],
                          err_total=[33.,63.,87.,108.,85.], limit=np.nan))
    err = t.err_total.to_numpy()
    c = np.outer(err,err)*(.7*np.eye(len(t))+.3)
    return t,pd.DataFrame(c,index=t.band,columns=t.band)


def run(t,c,held="decam_i",**options):
    return H.fit(t,Z,Z,predict_bands=held,predictive_grid=True,flux_cov=c,**dict(FAST,**options))


def test_matches_independent_residual_precision_at_high_signal():
    t,c = case()
    f = H.fit(t,Z,Z,flux_cov=c,**FAST)
    v = np.array([f["model_flux_best"][b] for b in t.band])
    p = np.linalg.inv(c)
    u = p@v
    q = p-np.outer(u,u)/(v@u)
    z = q@t.flux/np.sqrt(q.diagonal())
    got = H.check_bands(t,Z,Z,flux_cov=c,pull_max=np.inf,detailed=True,predictive_grid=True,**FAST)
    assert got.predictive_method.eq("grid").all()
    assert got.conditional_covariance.eq("supplied").all()
    np.testing.assert_allclose(got.conditional_pull,z,rtol=1.e-10,atol=1.e-10)
    np.testing.assert_allclose(got.predictive_p,2*ndtr(-abs(z)),atol=1.e-10)


def test_no_effect_on_draws_and_invariance_to_draw_count():
    t,c = case()
    ref,x = H.fit(t,Z,Z,predict_bands="decam_i",return_draws=True,flux_cov=c,**FAST)
    o,y = run(t,c,return_draws=True)
    pd.testing.assert_frame_equal(x,y)
    assert "flux_prediction" not in ref
    assert o["flux_prediction"] == run(t,c,n_draws=15,seed=8777)["flux_prediction"]
    row = o["flux_prediction"]["decam_i"]
    assert row["conditional_covariance"]=="supplied"
    assert o["logm_p50"]==ref["logm_p50"]


def test_weak_shape_reset_probability_mass_and_multiple_held_out_bands():
    t,c = case()
    t.flux *= .04
    o = run(t,None,held=["decam_i","wise_w1"])
    sn = o["snr"]
    assert 0. < sn < 2.
    for b in ("decam_i","wise_w1"):
        row = o["flux_prediction"][b]
        sigma = float(t.loc[t.band==b,"err_total"].iloc[0])
        amp = o["model_flux_best"][b]/sn
        psi = np.exp(-.5*sn**2)/np.sqrt(2*np.pi)
        assert row["conditional_mean"] == pytest.approx(amp*(sn+psi))
        assert row["predictive_sd"]**2 == pytest.approx(sigma**2+amp**2*(ndtr(sn)-sn*psi-psi**2))


def test_prior_and_redshift_mixtures_include_between_component_variance(monkeypatch):
    t,c = case()
    monkeypatch.setattr(H, "_red_light", lambda *args: .42)
    b = "decam_i"
    def verify(target,parts,weights):
        r = target["flux_prediction"][b]
        mean = sum(w*p["conditional_mean"] for p,w in zip(parts,weights))
        assert r["conditional_mean"]==pytest.approx(mean)
        var = sum(w*(p["predictive_sd"]**2+(p["conditional_mean"]-mean)**2) for p,w in zip(parts,weights))
        assert r["predictive_sd"]**2==pytest.approx(var)
        cdf = sum(w*p["predictive_cdf"] for p,w in zip(parts,weights))
        assert r["predictive_cdf"]==pytest.approx(cdf)
        assert r["predictive_p"]==pytest.approx(2.*min(cdf,1.-cdf),abs=1.e-12)
    parts = [run(t,c,b,prior=prior)["flux_prediction"][b] for prior in ["flat","optical"]]
    verify(run(t,c,b,prior="auto"),parts,[.42,.58])
    opts = dict(FAST,flux_cov=c,predict_bands=[b],predictive_grid=True)
    z = [.044,.061]
    o = H.fit_pz(t,z,[.25,.75],z_cmb=z,same_fluxes=True,step=0.,discrete=True,**opts)
    verify(o,[H.fit(t,a,a,**opts)["flux_prediction"][b] for a in z],[.25,.75])


def test_nonfinite_or_unobserved_holdout_does_not_create_a_measurement():
    t,c = case()
    t.loc[2,"flux"] = np.nan
    t.loc[3,["status","limit"]] = ["limit",700.]
    o = run(t,None,["decam_i","decam_z","ps1_r"])
    assert "decam_z" in o["p_nondetection"]
    assert not o.get("flux_prediction")
    with pytest.raises(ValueError,match="predictive_grid"):
        H.fit(t,Z,Z,predictive_grid="yes",**FAST)


def test_colour_transfer_correlation_and_grid_matches_long_draws():
    a = H.Measurement("decam_r", 125., 9., "LS", "total", .88)
    raw = {"modelFlux_"+b:7. for b in "rug"} | {"modelFluxIvar_"+b:1. for b in "rug"}
    ms = H.sdss_measurements(raw, a, bands="ug")
    other = [H.Measurement(b,f,5.,"LS","total") for b,f in zip(("decam_g","decam_z","wise_w1"),(85.,185.,110.))]
    t = H.combine([a]+ms+other,.035)[0]
    from sncandler import _photometry as P
    b = "sdss_g"
    o,d = run(t,None,b,n_sfh=18,spec=H.GridSpec(logz=(-.1,.1),av=(0.,.5,1.)),
              colour_response=True,n_draws=24000,return_draws=True)
    names = [*o["flux_cov_order"],b]
    v = t.set_index("band",drop=False).loc[names]
    ref = P.conditional_flux(v.flux.to_numpy(),H.flux_covariance(v),d[["flux_"+k for k in names]].to_numpy())
    r = o["flux_prediction"][b]
    assert r["conditional_covariance"]=="assembled"
    assert abs(r["conditional_mean"]-ref["conditional_mean"])<.04*r["predictive_sd"]
    assert abs(r["predictive_sd"]/ref["predictive_sd"]-1.)<.025
    assert abs(r["predictive_cdf"]-ref["predictive_cdf"])<.015


def test_multiple_shapes_recover_both_tails_and_preserve_clipping():
    t,c = case()
    t.loc[4,"flux"] *= 8.
    kw = dict(FAST,flux_cov=c,n_sfh=5,spec=H.GridSpec(logz=(0.,.25),av=(.1,.5)),detailed=True)
    a = H.check_bands(t,Z,Z,**kw)
    b = H.check_bands(t,Z,Z,predictive_grid=True,**kw)
    names = ["band","removed","fitted","suspect","pull","predicted","pred_sd","grade_logm","logm_shift"]
    pd.testing.assert_frame_equal(a[names],b[names])
    assert b.iteration.max()>=2 and np.isfinite(b.log_predictive_p).all()
    assert (b.predictive_p<=1.).all()


def test_incomplete_extra_cannot_obtain_joint_prediction():
    t,c = case()
    t.loc[5]=["ps1_g","ok",False,200.,25.,np.nan]
    a = run(t,c,"ps1_g")["flux_prediction"]["ps1_g"]
    assert a=={"conditional_covariance":"incomplete"}

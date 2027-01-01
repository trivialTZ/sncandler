"""Fixed Gaussian template integrals and full SED grid probabilities at a strict cut."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from sncandler import hostsed as H, bigphot as B

SETTINGS = dict(n_sfh=96, n_draws=480, systematics="table", ml_check=False, seed=8, ir="off")
CUTS = (8., 9.6, 10., 10.5, 11.)


def table(mixed=False):
    x = pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1"], flux=[300., 620., 1100., 600.],
                          err_total=[18., 35., 66., 30.], status="ok", limit=np.nan, fit=True))
    if mixed:
        return pd.concat([x[:2], x[:1].assign(band="sdss_u", flux=150.)], ignore_index=True)
    return x


def reference(d, t, sd):
    # Independent adaptive integral in log amplitude with the exact Jacobian.
    if sd == 0.:
        return ndtr(-t * np.expm1(np.log(10.)*d)) + ndtr(-t)*(d<0.)

    def density(y):
        z = t * np.expm1(y)
        return t * np.exp(-.5*z*z+y) * ndtr((y/np.log(10.)-d)/sd) / np.sqrt(2.*np.pi)
    a = np.log1p(-10./t) if t>10. else -48.
    b = np.log1p(10./t)
    edges = [0.]
    for u in (-8., -4., -1., 0., 1., 4., 8.):
        v = (d+sd*u)*np.log(10.)
        if a < v < b:
            edges.append(v)
        if u > -t:
            edges.append(np.log1p(u/t))
    return ndtr(-t)*ndtr(-d/sd) + quad(density, a, b, points=sorted(set(edges)),
                                        epsabs=2.e-11, epsrel=2.e-11, limit=120)[0]


@pytest.mark.parametrize("sd", [0., .0001, .01, .04, .041, .1, .25, .7, 3., 10.])
def test_projected_probability_matches_independent_integral(sd):
    from sncandler import _massgrid as G
    t = np.repeat([1.e-6, .17, .9, 1.2, 3., 5., 7.9999, 8., 8.6858896, 26., 1800.], 5)
    d = np.tile([-2., -.3, 0., .4, 2.], len(t)//5) * np.hypot(sd, np.log10(1.+1./t))
    o = G._conditional(d,t,sd)
    m = [reference(x,r,sd) for x,r in zip(d,t)]
    np.testing.assert_allclose(o, m, atol=2.e-9, rtol=0.)
    assert ((o>=0.) & (o<=1.)).all()


def test_replacement_at_mode_strict_cut_and_unrepresentable_masses():
    from sncandler import _massgrid as G
    t = np.full(5,.2)
    d = np.array([-1.e300,-1.e-14,0.,1.e-14,1.e300])
    f = G._conditional(d,t,0.)
    np.testing.assert_allclose(f,[1.,.5+ndtr(-.2),.5,.5,0.],atol=1.e-13)
    p = G._conditional(d,t,.2)
    assert p[0] == pytest.approx(1.) and p[-1] == pytest.approx(0.)
    assert np.all(np.diff(p) <= 1.e-14)


@pytest.mark.parametrize("method",["mean","GRID","",True,1,None,[]])
def test_invalid_threshold_method(method):
    with pytest.raises(ValueError,match="threshold_method"):
        H.fit(table(),.03,.03,threshold_method=method,**SETTINGS)
    with pytest.raises(ValueError,match="threshold_method"):
        H.fit_pz(table(),[.02,.03],[.5,.5],same_fluxes=True,discrete=True,threshold_method=method,**SETTINGS)


@pytest.mark.parametrize("norm",[0.,.12])
@pytest.mark.parametrize("mixed",[False,True])
def test_grid_probability_uses_all_prior_weight_and_is_independent_of_draws(norm,mixed):
    t=table(mixed)
    a=dict(SETTINGS,mass_norm_logsd=norm)
    o,x=H.fit(t,.055,.055,threshold_method="grid",thresholds=iter(CUTS),return_draws=True,**a)
    b,y=H.fit(t,.055,.055,thresholds=CUTS,return_draws=True,**a)
    assert o["threshold_method"]=="grid" and (o["prior"]=="mixed")==mixed
    pd.testing.assert_frame_equal(x,y,check_exact=True)
    for key in ("logm_p50","logm_sys","log_evidence","chi2_min","grade_logm","ess"):
        assert o[key]==b[key]
    other=H.fit(t,.055,.055,threshold_method="grid",thresholds=CUTS,**dict(a,n_draws=77,seed=114,systematics=False))
    assert other["p_logm_above"]==o["p_logm_above"]
    assert "p_logm_above_sys" not in other
    assert "p_logm_above" not in H.fit(t,.055,.055,threshold_method="grid",**a)
    assert tuple(o["p_logm_above"])==CUTS
    assert np.all(np.diff(list(o["p_logm_above"].values()))<=1.e-13)
    json.dumps(o,default=lambda v:v.item())
    if mixed:
        w=o["flat_share"]
        u,v=[H.fit(t,.055,.055,prior=p,threshold_method="grid",thresholds=CUTS,
                   **dict(a,systematics=False)) for p in ("flat","optical")]
        for cut in CUTS:
            expected=w*u["p_logm_above"][cut]+(1.-w)*v["p_logm_above"][cut]
            assert o["p_logm_above"][cut]==pytest.approx(expected,abs=1.e-12)


def test_distance_and_common_scale_are_folded_in_once():
    t=table()
    dist=dict(kind="ladder",source="SYNTHETIC",mpc=120.,mu_err=.15)
    k=dict(SETTINGS,thresholds=CUTS,threshold_method="grid",mass_norm_logsd=.08)
    o,x=B.fit(t,.03,dist,return_draws=True,**k)
    a,y=B.fit(t,.03,dist,return_draws=True,**dict(k,threshold_method="draws"))
    pd.testing.assert_frame_equal(x,y,check_exact=True)
    assert a["logm_sys"]==o["logm_sys"]
    same=B.fit(t,.03,dist,**k)
    expected=H.fit(t,.03,dl_mpc=120.,**dict(k,mass_norm_logsd=.1))
    control=H.fit(t,.03,dl_mpc=120.,**k)
    widened=H.fit(t,.03,dl_mpc=120.,**dict(k,mass_norm_logsd=np.hypot(.1,o["logm_sys"]),systematics=False))
    for key in ("p_logm_above","p_logm_above_sys"):
        assert control[key]==o[key+"_nodist"]==same[key+"_nodist"]
        assert o[key]==same[key]
    assert o["p_logm_above"]==pytest.approx(expected["p_logm_above"],abs=1.e-11)
    assert o["p_logm_above_sys"]==pytest.approx(widened["p_logm_above"],abs=1.e-11)


@pytest.mark.parametrize("same_fluxes",[True,False])
def test_redshift_probabilities_use_all_fitted_nodes_at_common_scatter(same_fluxes):
    t=table()
    a=dict(SETTINGS,thresholds=CUTS,threshold_method="grid",mass_norm_logsd=.055,prior="flat")
    z=np.array([.015,.045,.06])
    w=np.array([.15,.275,.575])
    out,draws=H.fit_pz(t,z,w,z_cmb=z,same_fluxes=same_fluxes,discrete=True,return_draws=True,step=0.,**a)
    control,base=H.fit_pz(t,z,w,z_cmb=z,same_fluxes=same_fluxes,discrete=True,return_draws=True,step=0.,**dict(a,threshold_method="draws"))
    pd.testing.assert_frame_equal(draws,base,check_exact=True)
    assert out["threshold_method"]=="grid" and out["z_weights"]==control["z_weights"]
    for key,sd in [("p_logm_above",0.),("p_logm_above_sys",out["logm_sys"])]:
        nodes=[H.fit(t,r,r,**dict(a,systematics=False,mass_norm_logsd=np.hypot(.055,sd))) for r in out["z_nodes"]]
        for cut in CUTS:
            value=sum(f["p_logm_above"][cut]*p for p,f in zip(out["z_weights"],nodes))
            assert out[key][cut]==pytest.approx(value,abs=2.e-11)


def test_missing_fits_do_not_create_grid_probabilities():
    t=table()
    t["flux"]=-t["flux"]
    o=H.fit(t,.05,.05,threshold_method="grid",thresholds=(10.,),**SETTINGS)
    assert "error" in o and "p_logm_above" not in o

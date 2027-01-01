"""Bounds on an undetected normalization include models with a negative projection."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from sncandler import hostsed as H


def explicit(FF, Ff, live, frac):
    m, s = 0., 0.
    count=FF.shape[1]//live.shape[1]
    for i,j in np.ndindex(FF.shape):
        limit=max(0.,Ff[i,j]/FF[i,j]+ndtri(.975)/np.sqrt(FF[i,j]))
        m=max(m, limit*live[i,j//count])
        s=max(s, limit*frac[i]*1.e-8)
    return np.log10(m), np.log10(s)


@pytest.mark.parametrize("n", [1,5,144])
def test_signed_and_blocked_normal_equations(n):
    rng=np.random.default_rng(n)
    FF=np.exp(rng.normal(size=(n,15)))
    Ff=-.1*np.sqrt(FF)
    Ff[0,0]=.05*np.sqrt(FF[0,0])
    live=rng.uniform(.1,1.,size=(n,3))
    frac=rng.uniform(.01,.8,size=n)
    # A dim template with a negative projection controls both upper bounds.
    FF[-1,-2]=.000001
    Ff[-1,-2]=-.0002
    m,s=explicit(FF,Ff,live,frac)
    before=deepcopy((FF,Ff,live,frac))
    d=H._grid_limits(FF,Ff,live,frac)
    assert d["logm_grid_upper"]==pytest.approx(m)
    assert d["log_sfr_grid_upper"]==pytest.approx(s)
    assert d["grid_upper_confidence"]==.975
    for a,b in zip((FF,Ff,live,frac),before):
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("ff", [0.,np.nan,np.inf,-.1])
def test_unconstrained_template_cannot_produce_finite_bound(ff):
    d=H._grid_limits(np.array([[1.,ff]]),np.array([[.2,.2]]),np.ones((1,1)),np.ones(1))
    assert not d


def test_nonpositive_bound_cannot_be_logged_or_replaced_by_a_floor():
    assert not H._grid_limits(np.ones((1,2)),np.array([[-2.,-4.]]),np.ones((1,1)),np.ones(1))
    m=H._grid_limits(np.ones((1,1)),np.array([[.9]]),np.ones((1,1)),np.zeros(1))
    assert "logm_grid_upper" in m and "log_sfr_grid_upper" not in m


def table(f=1.):
    return pd.DataFrame(dict(band=["decam_g","decam_r","decam_i","decam_z"], flux=np.array([.25,.4,.5,.58])*f,
                             err_total=1., status="ok", limit=np.nan, fit=True, source="SYNTHETIC"))


@pytest.mark.parametrize("scale", [-.1,.6,3.,20.])
def test_conditional_bound_automatic_at_low_signal_no_posterior_change(scale):
    t=table(scale)
    a=H.fit(t,.06,.06,n_sfh=80,n_draws=200,ml_check=False,prior="flat")
    b=H.fit(t,.06,.06,n_sfh=80,n_draws=200,ml_check=False,prior="flat",grid_limits=True)
    assert np.isfinite(b["logm_grid_upper"]) and np.isfinite(b["log_sfr_grid_upper"])
    if scale<0.:
        assert "error" in a and "error" in b and "logm_p50" not in b
        return
    if scale<20.:
        assert a["logm_grid_upper"]==b["logm_grid_upper"]
    else:
        assert "logm_grid_upper" not in a
    for key in ("logm_p50","logm_p97.5","snr","log_evidence"):
        assert a[key]==b[key]
    assert a["norm_unresolved"]==(scale<1.)
    assert a["unresolved_share"]==float(scale<1.)
    assert any(f["code"]=="unresolved_norm" for f in a["flags"])==(scale<1.)


def mix(snr, bound):
    d=dict(flags=[],snr=snr,grade={q:"weak" for q in H.GRADE_KEYS},**{"grade_"+q:"weak" for q in H.GRADE_KEYS})
    if bound is not None:
        d.update(logm_grid_upper=bound,log_sfr_grid_upper=bound-10.,grid_upper_confidence=.975)
    return d


@pytest.mark.parametrize("prefix",["pz","prior"])
@pytest.mark.parametrize("share",[.01,.025,.25])
@pytest.mark.parametrize("present",[True,False])
def test_mixture_never_inherits_an_inapplicable_single_bound(prefix,share,present):
    a=mix(.1,10.)
    b=mix(3.,11. if present else None)
    d=deepcopy(a)
    H._grade_mixture(d,[(share,a),(1.-share,b)],prefix,"test")
    assert d["unresolved_share"]==pytest.approx(share) and d["norm_unresolved"]==(share>=.025)
    if prefix=="prior" and present:
        assert d["logm_grid_upper"]==11. and d["log_sfr_grid_upper"]==1.
    else:
        assert "logm_grid_upper" not in d and "log_sfr_grid_upper" not in d and "grid_upper_confidence" not in d

def test_no_positive_fit_at_any_redshift_has_no_mixture_upper_limit():
    r=H.fit_pz(table(-.1),[.04,.06],[.5,.5],same_fluxes=True,discrete=True,n_sfh=80,n_draws=200,ml_check=False,prior="flat")
    assert r["n_z"]==0 and "error" in r and "logm_grid_upper" not in r and "grid_upper_confidence" not in r


@pytest.mark.parametrize("bad",["false",1,0,None])
def test_grid_request_must_be_explicitly_boolean(bad):
    with pytest.raises(ValueError,match="grid_limits"):
        H.fit(table(),.06,.06,grid_limits=bad)


def test_no_nonfinite_or_negative_population_can_produce_a_bound():
    for value in (np.nan,-.3,np.inf):
        x=np.ones((3,2))
        x[1,1]=value
        assert not H._grid_limits(np.ones_like(x),np.ones_like(x),x,np.ones(3))


def test_subthreshold_still_has_faint_diagnostic():
    r=H.fit(table(.6),.06,.06,n_sfh=80,n_draws=200,ml_check=False,prior="flat")
    assert {"unresolved_norm","faint"} <= {f["code"] for f in r["flags"]}

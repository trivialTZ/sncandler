"""Stellar populations should be classified from the whole fitted grid."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from sncandler import hostsed as h

FAST=dict(n_draws=220, n_sfh=96, ir="off", systematics="table", ml_check=False, prior="flat")


def bands(mixed=False):
    t=pd.DataFrame(dict(band=["decam_g","decam_r","decam_z","wise_w1"],flux=[300.,620.,1100.,600.],
                        err_total=[30.,45.,66.,35.],status="ok",limit=np.nan,fit=True))
    return pd.concat([t[:2],t[:1].assign(band="sdss_u",flux=150.)],ignore_index=True) if mixed else t


@pytest.mark.parametrize("z",[.025,.1,.45,1.2])
def test_class_probability_is_a_property_of_the_grid_not_seed_or_draw_count(z):
    t=bands()
    a=h.fit(t,z,z,**dict(FAST,seed=3,n_draws=33))
    b=h.fit(t,z,z,**dict(FAST,seed=842,n_draws=1600))
    assert a["p_passive"]==b["p_passive"] and a["p_young_light"]==b["p_young_light"]
    assert a["logm_sys"]==b["logm_sys"] and a["regime"]==b["regime"]
    assert 0.<=a["p_young_light"]<=1. and 0.<=a["p_passive"]<=1.
    assert a["p_young_light"]+a["p_passive"]<=1.+1.e-12
    assert (a["p_young_light"]>.5)==any(f["code"]=="young_light" for f in a["flags"])
    assert (a["p_passive"]>=.5)==("passive" in a["regime"])


@pytest.mark.parametrize("z",[.04,.1,.65,1.6])
def test_exact_probability_matches_weighted_conditional_amplitude(z):
    # Mixed history, metallicity and dust indices. No dependence on the amplitude
    # for the passive decision. The young-light boundary moves with mass at high z.
    weights=np.array([.02,.15,.18,.24,.3,.11])
    kept=np.array([0,1,2,4,6,7])
    live=np.array([[.77,.69],[.91,.79]])
    ssfr=np.array([[-13.,-9.5],[-8.8,-8.19]])
    snr=np.array([[2.,1.3,2.8,.9],[21.,9.1,7.,2.3]])
    expected=np.array([[9.,9.,8.9,9.],[11.,10.,9.7,8.3]])
    formed=10.**expected/np.repeat(live,2,axis=1)
    FF=(snr/formed)**2
    Ff=FF*formed
    def parts(k):
        return k//4,(k//2)%2,k%2
    p,y=h._population_probabilities(weights,kept,parts,FF,Ff,live,ssfr,z)
    passive=young=0.
    for w,k in zip(weights,kept):
        i,j,_=parts(k)
        t=snr.ravel()[k]
        s=ssfr[i,j]
        passive+=w*(s<h.passive_threshold(z))
        level=s-h.YOUNG_LIGHT[0]
        if level<=0.:
            continue
        dt=float(h.age_universe_gyr(z)-h.age_universe_gyr(h.YOUNG_LIGHT_Z))
        if dt==0.:
            young+=w
            continue
        ycut=(.11-level/dt)/.026
        m=expected.ravel()[k]
        # Evaluate the Gaussian CDF in linear mass and count the replacement atom separately.
        x=t*(10**(ycut-m)-1.)
        below=ndtr(x)-ndtr(-t)*(m>=ycut)
        above=ndtr(-x)+ndtr(-t)*(m>ycut)
        young+=w*(above if dt>0. else below)
    assert p==pytest.approx(passive,abs=1.e-12)
    assert y==pytest.approx(young,abs=1.e-12)


@pytest.mark.parametrize("mixture",["prior","pz"])
def test_mixed_populations_use_pre_resampling_weights(mixture):
    t=bands(mixture=="prior")
    if mixture=="prior":
        z=.055
        out=h.fit(t,z,z,**dict(FAST,prior="auto"))
        nodes=[h.fit(t,z,z,**dict(FAST,prior=a,seed=6)) for a in ("flat","optical")]
        assert out["prior"]=="mixed"
        w=[out["flat_share"],1.-out["flat_share"]]
    else:
        z=[.02,.06,.1]
        w=[.2,.6,.2]
        out=h.fit_pz(t,z,w,z_cmb=z,same_fluxes=True,discrete=True,step=0.,**FAST)
        nodes=[h.fit(t,x,x,**dict(FAST,seed=35)) for x in z]
    for p in ("p_passive","p_young_light"):
        assert out[p]==pytest.approx(sum(i[p]*u for i,u in zip(nodes,w)),abs=2.e-12)


def test_some_classifications_are_uncertain_across_increasing_draw_count():
    z=.04
    r,d=h.fit(bands(),z,z,return_draws=True,**dict(FAST,seed=113,n_draws=15000))
    for p,realized in (("p_passive", d.log_ssfr<h.passive_threshold(z)),
                       ("p_young_light", d.log_ssfr>h.young_light_limit(d.logm,z))):
        assert abs(r[p]-realized.mean())<.02


def test_mass_normalization_uncertainty_does_not_change_nominal_population_labels():
    a=h.fit(bands(),.7,.7,**FAST)
    b=h.fit(bands(),.7,.7,**dict(FAST,mass_norm_logsd=.5))
    for p in ("p_young_light","p_passive","regime","logm_sys"):
        assert a[p]==b[p]

@pytest.mark.parametrize("z",[.02,.8])
def test_atom_at_the_moving_young_boundary_is_not_counted(z):
    # The old mode-replacement rule creates finite probability exactly at the cut.
    lm=3.9 if z<.1 else 10.
    m=10.**lm
    t=.45
    ff=(t/m)**2
    cross=m*ff
    threshold=h.young_light_limit(np.log10(cross/ff),z)
    def index(k):
        return k,k,k
    _,p=h._population_probabilities(np.ones(1),np.array([0]),index,np.array([[ff]]),np.array([[cross]]),
                                    np.ones((1,1)),np.array([[threshold]]),z)
    assert p==pytest.approx(.5 if z<.1 else .5-ndtr(-t),abs=5.e-13)

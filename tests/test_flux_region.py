"""SYNTHETIC. Invert Gaussian flux tests without population weights or positivity selection."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

from sncandler import _fluxregion as R, hostsed as H


def region(F, y, live, L=(), depth=(), n=3., confidence=.95):
    F, y, live = np.asarray(F, float), np.asarray(y, float), np.asarray(live, float)
    ff = np.sum(F**2, axis=1).reshape(len(live), -1)
    return R.bounds(ff, (F @ y).reshape(ff.shape), float(y @ y), live, L, depth, n, len(y), confidence)


@pytest.mark.parametrize("nlim", [0, 1, 2, 6])
@pytest.mark.parametrize("level", [.68, .95, .999])
def test_matches_scalar_inversion_and_units(nlim, level):
    rng = np.random.default_rng(16262 + nlim)
    F = rng.normal(size=(24, 4))
    y = np.array([-.2, 1., 2., 4.])
    F[0] = y
    live = rng.uniform(.5, .9, (3, 2))
    L = rng.uniform(-1., 8., (nlim, len(F)))
    s = np.linspace(.3, 1.4, nlim)
    if nlim:
        L[:, 0] = 3.1*s
    if nlim >= 2:
        L[-1] = L[0]*s[-1]/s[0]
    n = 2.8
    critical = chi2.ppf(level, 4 + nlim)
    endpoints = []
    for i, v in enumerate(F):
        def f(a):
            return np.sum((y - a*v)**2) + np.sum(np.maximum(0., a*L[:, i]/s - n)**2) - critical
        middle = minimize_scalar(f, method="bounded", bounds=(0., 100.))
        if min(middle.fun, f(0.)) <= 0.:
            x = 0. if f(0.) <= 0. else middle.x
            lo = 0. if x == 0. else brentq(f, 0., x)
            endpoints.append(np.repeat(live, 4)[i] * np.array([lo, brentq(f, x, 100.)]))
    assert endpoints
    low, high = np.min(endpoints, axis=0)[0], np.max(endpoints, axis=0)[1]
    for scale in (1., 1.e-110, 1.e110):
        a = region(F*scale, y, live, L*scale, s, n, level)
        assert a["chi2_max"] == pytest.approx(critical)
        assert a["confidence"] == level and a["dof"] == 4 + nlim
        assert a["n_feasible"] == len(endpoints) and a["n_templates"] == len(F)
        if low == 0.:
            assert a["status"] == "includes_zero" and a["logm_min"] is None
        else:
            assert a["status"] == "finite"
            assert a["logm_min"] == pytest.approx(np.log10(low/scale), abs=2.e-10)
        assert a["logm_max"] == pytest.approx(np.log10(high/scale), abs=2.e-10)
        json.dumps(a, allow_nan=False)


def test_signed_negative_projection_absent_and_blind_template():
    a = region([[1.,0.,0.]], [-1.,0.,0.], [[.4]])
    assert a["status"] == "includes_zero" and a["logm_min"] is None
    assert a["logm_max"] == pytest.approx(np.log10(.4*(np.sqrt(chi2.ppf(.95, 3))-1.)))
    b = region([[1.,0.,0.]], [-10.,0.,0.], [[.5]])
    assert b["status"] == "empty" and b["n_feasible"] == 0
    assert b["logm_min"] is None and b["logm_max"] is None
    c = region([[0.,0.,0.], [1.,0.,0.]], [1.,0.,0.], [[1.]])
    assert c["status"] == "unbounded" and c["logm_max"] is None
    d = region([[0.,0.,0.]], [1.,0.,0.], [[.5]], [[2.]], [4.])
    assert d["status"] == "includes_zero"
    assert d["logm_max"] == pytest.approx(np.log10(3. + np.sqrt(chi2.ppf(.95, 4)-1.)))


@pytest.mark.parametrize("x,s", [(1.e220,1.e-190), (1.e-100,1.e90), (.2,.03)])
def test_large_dynamic_range_and_response_sign(x, s):
    a = region([[1.,0.,0.]], [0.,0.,0.], [[1.]], [[x]], [s])
    b = region([[1.,0.,0.]], [0.,0.,0.], [[1.]], [[-x]], [s])
    q = chi2.ppf(.95, 4)
    assert b["logm_max"] == pytest.approx(np.log10(np.sqrt(q)))
    if x > 1.e100:
        assert a["logm_max"] == pytest.approx(np.log10(3.+np.sqrt(q))+np.log10(s)-np.log10(x))
    elif x < 1.e-50:
        assert a["logm_max"] == pytest.approx(b["logm_max"])
    else:
        high = 10.**a["logm_max"]
        assert high**2 + max(0., high*x/s - 3.)**2 == pytest.approx(q)


def test_unknown_information_prevents_making_an_envelope_too_narrow():
    for args in [([[np.nan,0.,0.]], [1.,0.,0.], [[1.]]),
                 ([[1.,0.,0.]], [1.,0.,0.], [[1.]], [[np.nan]], [1.]),
                 ([[1.,0.,0.]], [1.,0.,0.], [[np.nan]])]:
        a = region(*args)
        assert a["status"] == "unavailable"
        assert a["logm_max"] is None and a["n_feasible"] is None


def test_union_handles_failed_and_empty_grids():
    a = region([[1.,0.,0.]], [8.,0.,0.], [[1.]])
    b = region([[-1.,0.,0.]], [8.,0.,0.], [[1.]])
    c = region([[np.nan,0.,0.]], [8.,0.,0.], [[1.]])
    ab = R.union(a,b)
    assert ab["status"] == "finite" and ab["logm_max"] == a["logm_max"]
    assert ab["n_feasible"] == 1 and ab["n_templates"] == 2
    assert R.union(a,c)["status"] == "unavailable"
    assert R.union(b,b)["status"] == "empty"


FAST = dict(n_sfh=50, n_draws=300, systematics=False, ml_check=False, prior="flat", ir="off")


def phot(lim=800.):
    return pd.DataFrame(dict(band=["decam_g","decam_r","decam_z","wise_w1","decam_i"],
                             status=["ok"]*4+["limit"], fit=True, limit=[np.nan]*4+[lim],
                             flux=[650.,1250.,2160.,1690.,np.nan], err_total=[33.,63.,108.,85.,lim]))


def test_fit_region_is_optional_no_sampler_or_grade_change():
    t = phot()
    a,u = H.fit(t,.05,.05,return_draws=True,**FAST)
    b,v = H.fit(t,.05,.05,return_draws=True,flux_confidence=.95,**FAST)
    assert "mass_region" not in a and a["grade"] == b["grade"]
    pd.testing.assert_frame_equal(u,v)
    r = b["mass_region"]
    assert r["dof"] == 5 and 0 < r["n_feasible"] <= r["n_templates"]
    assert r["status"] == "finite"
    assert r["logm_min"] < r["logm_max"]
    large = H.fit(t,.05,.05,flux_confidence=.999,**FAST)["mass_region"]
    assert large["logm_min"] <= r["logm_min"] and large["logm_max"] >= r["logm_max"]
    bad = H.fit(phot(10.),.05,.05,flux_confidence=.95,**FAST)
    assert bad["mass_region"]["status"] == "empty" and bad["grade_logm"] == "bad"
    only = H.fit(phot(10.),.05,.05,flux_confidence=.95,predict_bands=["decam_i"],**FAST)
    assert only["mass_region"]["dof"] == 4 and only["mass_region"]["status"] == "finite"


def test_no_positive_fit_is_not_an_absence_of_information():
    t = phot()
    t.loc[t.status=="ok", "flux"] = -1.
    result = H.fit(t,.05,.05,flux_confidence=.95,**FAST)
    assert "error" in result and result["grade_logm"] == "bad"
    assert result["mass_region"]["status"] == "includes_zero"
    assert np.isfinite(result["mass_region"]["logm_max"])
    assert H.fit(t.iloc[:2],.05,.05,flux_confidence=.95,**FAST)["mass_region"]["status"] == "unavailable"


def test_prior_mixture_unions_are_independent_of_the_relative_weights(monkeypatch):
    def get(share):
        monkeypatch.setattr(H,"_red_light",lambda *args:share)
        return H.fit(phot(),.05,.05,flux_confidence=.95,**dict(FAST, prior="auto"))
    a, b = get(.48), get(.95)
    assert a["mass_region"] == b["mass_region"]
    parts = [o["mass_region"] for o in a["prior_components"].values()]
    assert a["mass_region"] == R.union(*parts)
    t = phot()
    t.loc[t.status=="ok","flux"] = -2.
    bad = H.fit(t,.05,.05,flux_confidence=.95,**dict(FAST, prior="auto"))
    assert bad["mass_region"]["n_templates"] == a["mass_region"]["n_templates"]
    assert bad["grade_logm"] == "bad"


@pytest.mark.parametrize("value", [0., -1., np.inf, np.nan, 1., True, [.9]])
def test_invalid_confidence(value):
    with pytest.raises(ValueError, match="flux_confidence"):
        H.fit(phot(),.05,.05,flux_confidence=value,**FAST)


def test_uncertain_redshift_never_inherits_a_fixed_distance_region():
    with pytest.raises(ValueError, match="flux_confidence"):
        H.fit_pz(phot(),[.02,.03],[.5,.5],same_fluxes=True,flux_confidence=.95,**FAST)

def test_fit_envelope_rescales_with_distance_without_picking_posterior_modes():
    a, b = (H.fit(phot(),.05,dl_mpc=distance,flux_confidence=.95,**FAST)["mass_region"]
            for distance in (200.,400.))
    assert a["n_feasible"] == b["n_feasible"] > 0
    for key in ("logm_min","logm_max"):
        assert b[key] - a[key] == pytest.approx(2.*np.log10(2.))


def test_zero_only_at_the_boundary_and_multiple_template_blocks():
    q = R.unavailable(.95, 3)["chi2_max"]
    a = R.bounds(np.ones((1,1)), -np.ones((1,1)), q, np.ones((1,1)), [], [], 3., 3, .95)
    assert a["status"] == "zero_only"
    assert a["logm_max"] is None and a["logm_min"] is None
    count = 4100
    ff = np.ones((count,9))
    fy = -np.ones_like(ff)
    fy[-1,4] = 8.
    live = np.full((count,3), .9)
    live[-1,1] = .31
    b = R.bounds(ff,fy,64.,live,[],[],3.,3,.95)
    assert b["n_feasible"] == 1 and b["n_templates"] == ff.size
    for key, sign in (("logm_min",-1), ("logm_max",1)):
        assert b[key] == pytest.approx(np.log10(.31*(8.+sign*np.sqrt(q))))


def test_censoring_a_measured_value_enlarges_the_feasible_set():
    rng = np.random.default_rng(867)
    for _ in range(30):
        y = rng.normal([4., 3., 3., 0., -.1, .1])
        F = rng.normal(size=(20,6))
        F[0] = y*.3
        live = rng.uniform(.4,.95,(5,2))
        hide = (np.arange(6)>=3) & (y<=3.)
        complete = region(F,y,live)
        partial = region(F[:,~hide],y[~hide],live,F[:,hide].T,np.ones(hide.sum()))
        assert partial["n_feasible"] >= complete["n_feasible"]
        assert partial["logm_max"] >= complete["logm_max"] - 1.e-12
        if partial["logm_min"] is not None:
            assert partial["logm_min"] <= complete["logm_min"] + 1.e-12


def test_correlated_measurements_with_a_one_shape_forward_model(monkeypatch):
    z = .06
    bands = ["decam_g","decam_r","decam_z","wise_w1"]
    g = H.grid()
    m = H.continuity_draws(round(float(H.age_universe_gyr(z)),2),1,edges_yr=tuple(g.edges))[0]
    flux, lm = H.model_photometry(bands,z,z,m,-.26,.25,g)
    F = flux[0]*10.**(10.-lm[0])
    C = np.eye(4)*.003 + .002
    C *= F[:,None]*F[None,:]
    t = pd.DataFrame(dict(band=bands,flux=F,err_total=np.sqrt(np.diag(C)),fit=True,status="ok"))
    monkeypatch.setattr(H, "flux_covariance", lambda det:C)
    spec = H.GridSpec(logz=(-.26,), av=(.25,), z_prior="flat")
    o = H.fit(t,z,z,spec=spec,flux_confidence=.95,**dict(FAST,n_sfh=1))
    r = o["mass_region"]
    width = np.sqrt(chi2.ppf(.95,4)/(F @ np.linalg.solve(C,F)))
    assert r["logm_min"] == pytest.approx(10. + np.log10(1.-width), abs=1.e-9)
    assert r["logm_max"] == pytest.approx(10. + np.log10(1.+width), abs=1.e-9)

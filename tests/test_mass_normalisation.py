"""Independent, band-common uncertainty belongs on extensive quantities once, after fitting."""
import numpy as np
import pandas as pd
import pytest
from sncandler import bigphot, hostsed as h

FAST = dict(n_sfh=300, n_draws=1000, systematics=False, ml_check=False, ir="off", seed=31)


def table():
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1"], flux=[300., 620., 1100., 600.],
                             err_total=[18., 35., 66., 30.], status="ok", limit=np.nan, fit=True))


@pytest.mark.parametrize("s", [-.1, np.nan, np.inf, None])
def test_bad_shared_error(s):
    with pytest.raises(ValueError, match="mass_norm_logsd"):
        h.fit(table(), .03, mass_norm_logsd=s, **FAST)


@pytest.mark.parametrize("mixed", [False, True])
def test_blur_once_and_after_model_selection(mixed):
    t = pd.concat([table()[:2], table()[:1].assign(band="sdss_u", flux=150.)], ignore_index=True) if mixed else table()
    arg = dict(FAST, prior="auto" if mixed else "flat", systematics=True)
    a, x = h.fit(t,.055,.055,return_draws=True,**arg)
    b, y = h.fit(t,.055,.055,return_draws=True,mass_norm_logsd=.17,**arg)
    c = h.fit(t,.055,.055,mass_norm_logsd=.17,**arg)
    assert (a["prior"] == "mixed") == mixed
    assert b["mass_norm_logsd"] == .17
    assert a["chi2_min"] == b["chi2_min"] and a["log_evidence"] == b["log_evidence"]
    assert a["p_passive"] == b["p_passive"] and a["logm_sys"] == b["logm_sys"]
    np.testing.assert_array_equal(x.log_ssfr,y.log_ssfr)
    np.testing.assert_array_equal(x.log_age_lw,y.log_age_lw)
    np.testing.assert_array_equal(x.flux_decam_r,y.flux_decam_r)
    assert .155 < y.log_norm_shift.std() < .185
    assert y.log_norm_shift.nunique() == len(y)
    for k in ("logm", "logm_formed", "log_sfr"):
        np.testing.assert_allclose(y[k]-x[k], y.log_norm_shift, atol=5e-14)
        for p in (16,50,84):
            key = f"{k}_p{p}"
            assert b[key] == c[key] == pytest.approx(np.percentile(y[k],p))
    assert b["logm_p84_tot"] == pytest.approx(b["logm_p50"]+np.hypot(b["logm_p84"]-b["logm_p50"], b["logm_sys"]))


def test_broad_normalisation_caps_grade():
    x = h.fit(table(),.03,.03,**FAST)
    y = h.fit(table(),.03,.03,mass_norm_logsd=.32,**FAST)
    assert x["grade_logm"] == "ok" and y["grade_logm"] == y["grade"]["logm"] == "weak"


def test_shared_error_is_independent_of_distance_and_does_not_change_sky_fluxes():
    dist = dict(kind="ladder", source="test", mpc=30., mu_err=.15)
    a, x = bigphot.fit(table(),.007,dist=dist,return_draws=True,**FAST)
    b, y = bigphot.fit(table(),.007,dist=dist,return_draws=True,mass_norm_logsd=.11,**FAST)
    np.testing.assert_array_equal(x.dl_mpc,y.dl_mpc)
    np.testing.assert_allclose(y.logm-x.logm,y.log_norm_shift,atol=1e-14)
    assert abs(y.log_norm_shift.corr(np.log(y.dl_mpc))) < .12
    assert b["mass_norm_logsd"] == .11 and a["dist_dex_in_mass"] == b["dist_dex_in_mass"]


def test_shared_error_marginalised_once_across_redshifts():
    kw = dict(FAST, same_fluxes=True, discrete=True, step=0., return_draws=True)
    a, x = h.fit_pz(table(), [.026,.031], [.4,.6], **kw)
    b, y = h.fit_pz(table(), [.026,.031], [.4,.6], mass_norm_logsd=.15, **kw)
    assert a["z_weights"] == b["z_weights"]
    np.testing.assert_array_equal(x.z,y.z)
    np.testing.assert_allclose(y.logm-x.logm,y.log_norm_shift,atol=1e-14)
    assert .13 < y.log_norm_shift.std() < .17
    assert b["logm_p16"] == pytest.approx(np.percentile(y.logm,16.))
    assert b["p_logm_above"][10.] == pytest.approx(np.mean(y.logm>10.), abs=.03)

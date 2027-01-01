"""Synthetic photometry. Keep observed wavelengths and luminosity distance separate."""
import numpy as np
import pandas as pd
import pytest

from sncandler import bigphot, frames, hostsed as h, sky

FAST = dict(n_sfh=350, n_draws=400, systematics=False, ml_check=False, prior="flat", ir="off")


@pytest.fixture
def table():
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z", "wise_w1"],
                             flux=[300., 620., 920., 1100., 600.], err_total=[18., 35., 46., 66., 30.],
                             status="ok", limit=np.nan, fit=True))


def test_record_explicit_and_positional_distance_and_helio_fallback(table):
    z=.028
    zc=frames.zcmb(z,168.,-7.)
    p=h.Photometry(table, [], {}, {"ra":168.,"dec":-7.})
    for o,method in [(h.fit(p,z,**FAST),"cmb_from_position"),(h.fit(table,z,zc,**FAST),"supplied_z_cmb")]:
        assert o["z_cmb"] == zc and o["z_hel"] == z
        assert o["dl_mpc"] == pytest.approx(sky.COSMO.luminosity_mpc(zc,z))
        assert o["distance_method"] == method
    o=h.fit(table,z,**FAST)
    assert o["distance_method"] == "heliocentric_fallback" and np.isnan(o["z_cmb"])
    assert o["dl_mpc"] == pytest.approx(sky.COSMO.luminosity_mpc(z))
    assert "z_cmb_not_given" in {f["code"] for f in o["flags"]}


def test_angular_diameter_distance_preserves_scale_in_position_draws():
    from sncandler.hostparams import sn_position
    args = (10.001, 15., 10., 15., "EXP", 12., .2, 0., 1., -.001)
    o = sn_position(*args, da_mpc=[8., 16.], n_mc=80, sigma_pos_arcsec=.2)
    np.testing.assert_allclose(o.re_kpc, 12. * np.array([8., 16.]) * 1.e3 * np.radians(1/3600.))
    assert o.sep_kpc[1] == pytest.approx(2 * o.sep_kpc[0])
    assert o.d_dlr[1] == pytest.approx(o.d_dlr[0])
    assert np.all(o.r_sn_kpc_err > 0.)
    for d in (np.nan, -1., 0., np.inf):
        with pytest.raises(ValueError, match="da_mpc"):
            sn_position(*args, da_mpc=d)


def test_distance_squared_at_fixed_wavelength_with_mass_independent_weights(table):
    opts=dict(**FAST,spec=h.GridSpec(z_prior="flat"))
    a,b=[h.fit(table,.029,dl_mpc=d,**opts) for d in (100.,130.)]
    assert a["dl_mpc"]==100. and np.isnan(a["z_cmb"]) and a["distance_method"]=="supplied_dl"
    assert a["z_cmb_equiv"]==pytest.approx(bigphot.z_cmb_for_distance(100.,.029))
    assert a["z_hel"]==b["z_hel"]==.029
    for k in ("logm_p50","logm_formed_p50"):
        assert b[k]-a[k]==pytest.approx(2.*np.log10(1.3),abs=1.e-7)
    assert b["log_age_lw_p50"]==pytest.approx(a["log_age_lw_p50"])
    assert b["chi2_min"]==pytest.approx(a["chi2_min"],abs=1.e-8)


def test_measured_distance_keeps_a_nearby_blueshift(table):
    d=dict(mpc=8.,mu_err=.04,kind="ladder",source="SYNTHETIC")
    for zh in (-.001,0.):
        o,D=bigphot.fit(table,zh,dist=d,return_draws=True,**FAST)
        assert np.isfinite(o["logm_p50"]) and o["z_hel"]==zh
        assert np.isnan(o["z_cmb"]) and o["dl_mpc"]==8.
        assert o["dist_dex_in_mass"]==pytest.approx(.016)
        assert len(D)==400
        raw,draw=h.fit(table,zh,dl_mpc=8.,return_draws=True,**FAST)
        np.testing.assert_allclose(D.logm-draw.logm,2*np.log10(D.dl_mpc/8.),atol=1.e-10)
        assert raw["logm_p50"]==pytest.approx(o["logm_p50"])
        assert h.fit(table,zh,**FAST)["grade_logm"]=="bad"
    for invalid in (None,-99.,np.nan):
        assert h.fit(table,invalid,dl_mpc=8.,**FAST)["grade_logm"]=="bad"


def test_invalid_distance_does_not_make_a_mass(table):
    with pytest.raises(ValueError,match="z_cmb"):
        h.fit(table,.04,.04,dl_mpc=100.,**FAST)
    for bad in (-9.,0.,np.nan,np.inf,1.e10):
        with pytest.raises(ValueError,match="distance|dl_mpc"):
            h.fit(table,.04,dl_mpc=bad,**FAST)
    o=h.fit(table,.04,40.,**FAST)
    assert o["grade_logm"]=="bad" and "logm_p50" not in o


def test_equivalent_distance_redshift_is_not_the_observed_cmb_redshift(table):
    d=bigphot.distance(0.,0.,.031,sources=(),h0=75.,z_hel=.03)
    o=bigphot.fit(table,.03,dist=d,**FAST)
    assert o["z_cmb"]==.031 and o["z_cmb_equiv"]!=.031
    assert o["dl_mpc"]==pytest.approx(d["mpc"])
    assert o["distance_method"]=="hubble"


def test_each_redshift_draw_keeps_its_own_distance(table):
    z=np.array([.02,.04])
    zc=z+.001
    out,d=h.fit_pz(table,z,[1.,1.],z_cmb=zc,same_fluxes=True,step=0.,return_draws=True,**FAST)
    assert out["n_z"]==2 and out["distance_method"]=="redshift_mixture"
    assert np.isnan(out["dl_mpc"]) and np.isnan(out["z_cmb"])
    np.testing.assert_allclose(out["dl_mpc_nodes"],sky.COSMO.luminosity_mpc(zc,z))
    np.testing.assert_allclose(d.z_cmb,d.z+.001)
    np.testing.assert_allclose(d.dl_mpc,sky.COSMO.luminosity_mpc(d.z_cmb,d.z))
    single=h.fit_pz(table,z,[0.,1.],z_cmb=zc,same_fluxes=True,**FAST)
    assert single["dl_mpc"]==pytest.approx(sky.COSMO.luminosity_mpc(zc[-1],z[-1]))


def test_redshift_weight_per_node_is_distinct_from_density(table):
    z = [.02,.022,.04]
    kw = dict(same_fluxes=True,step=0.,**FAST)
    discrete = h.fit_pz(table,z,[1.,1.,2.],discrete=True,**kw)
    density = h.fit_pz(table,z,[1.,1.,2.],**kw)
    np.testing.assert_allclose(discrete["z_weights"],[.25,.25,.5])
    np.testing.assert_allclose(density["z_weights"],np.array([.002,.02,.036])/.058)
    with pytest.raises(ValueError,match="discrete"):
        h.fit_pz(table,z,[1.,1.,2.],discrete="False",**kw)


def test_percentile_nodes_integrate_an_extremely_asymmetric_curve():
    prob = [.025,.16,.5,.84,.975]
    points = [.01,.012,.0120001,.24,.6]
    q,w=h.pz_from_quantiles(prob,points,discrete=True)
    assert (np.diff(q)>0).all() and (q>0).all() and (w>0).all() and np.isclose(w.sum(),1.)
    assert np.diff(q).max()<=.002001
    np.testing.assert_allclose([w[q<v].sum() for v in points],prob,atol=.0003)
    with pytest.raises(ValueError,match="discrete"):
        h.pz_from_quantiles(prob,points,discrete="no")


def test_redshift_density_units_and_unmodelled_probability(table):
    for value in (-1.,np.nan,1.01):
        with pytest.raises(ValueError,match="min_share"):
            h.fit_pz(table,[.02,.04],[1.,1.],same_fluxes=True,min_share=value,**FAST)
    w=h.fit_pz(table,[.02,.04],[1.e-323,1.e-323],same_fluxes=True,step=0.,**FAST)
    np.testing.assert_allclose(w["z_weights"],[.5,.5])
    s=h.fit_pz(table,[.02,.04],[1.,1.],z_cmb=[.02,7.],same_fluxes=True,step=0.,**FAST)
    assert s["pz_unfit"]==pytest.approx(.5) and s["grade_logm"]!="ok"
    assert "pz_incomplete" in {f["code"] for f in s["flags"]}


def test_default_compression_does_not_erase_two_nearby_distances(table):
    z = [.010, .019]
    kw = dict(z_cmb=z, same_fluxes=True, **FAST)
    dense = h.fit_pz(table, z, [1., 1.], step=0., **kw)
    auto = h.fit_pz(table, z, [1., 1.], **kw)
    assert auto["n_z"] == 2
    np.testing.assert_allclose(auto["z_nodes"], z)
    for key in ("logm_p16", "logm_p50", "logm_p84"):
        assert auto[key] == pytest.approx(dense[key])
    assert auto["grade_logm"] == dense["grade_logm"] == "weak"
    # Equal radial distances are a different experiment. The wavelengths can share a cell.
    fixed = h.fit_pz(table, z, [1., 1.], dl_mpc=60., same_fluxes=True, **FAST)
    assert fixed["n_z"] == 1 and fixed["dl_mpc"] == 60.


def test_distance_grid_isolation_and_node_grades(table):
    for bad in (np.nan, -1., 6.):
        o = h.fit_pz(table, [.03,.0301], [1.,1.], z_cmb=[.03,bad], same_fluxes=True, **FAST)
        assert o["n_z"] == 1 and o["z_nodes"] == pytest.approx([.03])
        assert o["pz_unfit"] == pytest.approx(.5)
        assert o["grade_logm"] != "ok"
    o = h.fit_pz(table, [.03,.0301], [1.,1.], z_cmb=[-.4,np.nan], same_fluxes=True, **FAST)
    assert o["n_z"] == 0 and o["pz_unfit"] == pytest.approx(1.) and o["grade_logm"] == "bad"
    # At z=.9 the same synthetic colours are incompatible with any template. The dominant node fits.
    o = h.fit_pz(table, [.04,.9], [.9,.1], z_cmb=[.04,.9], same_fluxes=True, **FAST)
    assert o["pz_bad"]["logm"] == pytest.approx(.10)
    assert o["grade_logm"] == o["grade"]["logm"] == "bad"
    assert any(f["code"] == "pz_bad_logm" for f in o["flags"])


def test_redshift_quantile_tails_are_extrapolated_independently():
    from scipy.special import ndtr
    for raw in ([-4.,0.,1.], [-1.,0.,4.]):
        x,d = h.pz_from_quantiles(ndtr(raw), .7+.05*np.array(raw))
        assert np.trapezoid(d,x) == pytest.approx(1., abs=.002)
        assert x.min() < .54 and x.max() > .86
    for step in (0.,-1.,np.nan,np.inf):
        with pytest.raises(ValueError, match="step"):
            h.pz_from_quantiles([.2,.8], [.3,.5], step=step)
    x,d = h.pz_from_quantiles([.16,.84], [.03111,.03113])
    assert len(x)>1 and np.dot(x,d)/d.sum() == pytest.approx(.03112, abs=.00001)
    with pytest.raises(ValueError, match="positive"):
        h.pz_from_quantiles([.16,.84], [-.53,-.51])

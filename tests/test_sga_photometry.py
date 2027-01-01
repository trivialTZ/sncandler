"""Common aperture measurements. All rows and all positions are synthetic."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as h


def ap(**kw):
    d = dict(FLUX_AP04_R=100., FLUX_ERR_AP04_R=.5, MW_TRANSMISSION_R=.93,
             FLUX_AP04_G=50., FLUX_ERR_AP04_G=.3, MW_TRANSMISSION_G=.9,
             COG_MTOT_R=22.5-2.5*np.log10(120.), COG_MTOT_ERR_R=.10)
    return {**d, **kw}


@pytest.mark.parametrize("kw", [
    {"COG_MTOT_ERR_R": -1.}, {"COG_MTOT_ERR_R": 0}, {"COG_MTOT_ERR_R": pd.NA},
    {"COG_MTOT_R": -1.}, {"COG_MTOT_R": 99.}, {"COG_MTOT_R": 0.},
    {"COG_MTOT_R": 22.5-2.5*np.log10(98.)}, {"COG_MTOT_R": 1.e6},
    {"COG_MTOT_R": -1.e6}, {"COG_MTOT_ERR_R": np.inf}, {"FLUX_ERR_AP04_R": -1.},
])
def test_invalid_cog_or_larger_aperture_never_rescales(kw):
    members, info = h.sga_measurements(ap(**kw), False)
    assert info["norm_mode"] == "aperture_fallback" and info["norm_reason"]
    assert info["norm_scale"] == 1 and info["norm_mag_err"] == .2
    assert all("fallback" in m.aperture for m in members)
    assert members[0].band == "decam_g" and members[0].flux == pytest.approx(50*3.631)


def test_aperture_nulls_and_negative_measurements():
    assert h.sga_measurements(ap(FLUX_AP04_R=pd.NA), False) == ([], {})
    m, i = h.sga_measurements(ap(FLUX_AP04_G=-3., MW_TRANSMISSION_R=None), True)
    assert [x.band for x in m] == ["bass_g", "bass_r"]
    assert m[0].flux < 0 and m[0].err > 0 and i["norm_mode"] == "cog_r"
    table, ledger = h.combine(m, .05)
    assert table.fit.all() and ledger[1]["mw"]["kind"] == "coefficient"
    m, _ = h.sga_measurements(pd.Series(ap(FLUX_ERR_AP04_G=pd.NA)), False)
    assert [x.band for x in m] == ["decam_r"]


@pytest.mark.parametrize("kw", [dict(min_aperture_fraction=1.01), dict(min_aperture_fraction=0.),
                                 dict(min_aperture_fraction=np.nan), dict(max_norm_err=-.3),
                                 dict(fallback_norm_err=0), dict(fallback_norm_err=np.inf),
                                 dict(norm_band="foo"), dict(norm_band="I")])
def test_invalid_aperture_options(kw):
    with pytest.raises(ValueError):
        h.sga_measurements(ap(), True, **kw)


def test_aperture_boundaries():
    for total in (100., 200.):
        m, info = h.sga_measurements(ap(COG_MTOT_R=22.5-2.5*np.log10(total)), False)
        assert info["norm_mode"] == "cog_r" and info["norm_scale"] == pytest.approx(total / 100.)
        assert .5 <= info["aperture_fraction"] <= 1.
        assert m[1].flux == pytest.approx(total*3.631)


def sga():
    ell = dict(SGA_ID=303, RA=359.99999, DEC=1., ELLIPSEBIT=0, D26_REF="SB26")
    tr = dict(SGA_ID=303, RA=.00001, DEC=1., RELEASE=9010, REF_CAT="L3", REF_ID=303)
    for b, mag, t in zip("GRZ", [17.3, 16.5, 16.2], [.8, .9, .95]):
        ell[b+"_MAG_SB26"] = mag
        ell[b+"_MAG_SB26_ERR"] = .03
        ell[b+"_COG_PARAMS_MTOT"] = mag-.12
        ell[b+"_COG_PARAMS_CHI2"] = 1.5
        tr["MW_TRANSMISSION_"+b] = t
    return ell, tr


@pytest.mark.parametrize("north", [True, False])
def test_merged_sga_aperture_colour_and_transmission(north):
    e, t = sga()
    t.update(RELEASE=9011 if north else 9010, FLUX_W1=1.e6)
    m, info = h.sga2020_measurements(e, t)
    assert [v.band for v in m] == (["bass_g","bass_r","mzls_z"] if north else ["decam_"+b for b in "grz"])
    assert info["sga_id"] == 303 and info["sep_arcsec"] < .1 and info["norm_mode"] == "sb26"
    assert not info["is_total"] and info["norm_mag_err"] is None
    table, ledger = h.combine(m, .12)
    np.testing.assert_allclose(table.flux, 3.631*10**(.4*(22.5-np.array([17.3,16.5,16.2])))/np.array([.8,.9,.95]))
    np.testing.assert_allclose(table.err/table.flux, .4*np.log(10)*.03)
    assert all(item["mw"]["kind"]=="released_transmission" for item in ledger)
    assert all(a.flags["sga_id"]==303 for a in m)


def test_sga_total_scales_all_colours_only_once():
    e, t = sga()
    e["Z_COG_PARAMS_MTOT"] = -1.
    a, _ = h.sga2020_measurements(e, t)
    b, k = h.sga2020_measurements(e, t, norm_mag_err=.15)
    factor = 10**(.4*.12)
    assert k["is_total"] and k["norm_mode"] == "cog_r"
    assert k["norm_mag_err"] == .15 and k["norm_scale"] == pytest.approx(factor)
    for i, j in zip(a,b):
        assert j.flux/i.flux == pytest.approx(factor)
        assert j.err/i.err == pytest.approx(factor)
        assert j.flags["norm_mag_err"] == .15


@pytest.mark.parametrize("key,v", [("SGA_ID", 304), ("SGA_ID", 303.1), ("SGA_ID", -1), ("RA", 1.),
                                   ("RA", np.nan), ("DEC", 91.), ("RELEASE", 11010), ("RELEASE", 9010.5),
                                   ("REF_CAT", "G3"), ("REF_CAT", "L4"), ("REF_ID", 314), ("REF_ID", None)])
def test_atlas_row_must_be_identical_object(key,v):
    e,t = sga()
    with pytest.raises(ValueError):
        h.sga2020_measurements(e,{**t,key:v})


@pytest.mark.parametrize("ref", ["LEDA", "SB25", "", None])
def test_no_substitute_diameter_for_sb26(ref):
    e,t = sga()
    m,info=h.sga2020_measurements(dict(e,D26_REF=ref),t)
    assert not m and "D26_REF" in info["why"]


def test_sga_fits_strings():
    e,t=sga()
    assert len(h.sga2020_measurements(dict(e,D26_REF=b"SB26 "),dict(t,REF_CAT=np.bytes_("L3 ")))[0])==3


@pytest.mark.parametrize("bit", [2,4,8,16,32,33,-1,np.nan,0.1])
def test_ellipse_known_bad_never_used(bit):
    e,t = sga()
    bad, info = h.sga2020_measurements(dict(e,ELLIPSEBIT=bit),t)
    assert not bad and "ELLIPSEBIT" in info["why"]
    assert len(h.sga2020_measurements(dict(e,ELLIPSEBIT=1),t)[0]) == 3


@pytest.mark.parametrize("key,v", [("G_MAG_SB26", -1.), ("R_MAG_SB26", 99.), ("Z_MAG_SB26_ERR", 0.),
                                    ("Z_MAG_SB26_ERR", -1.), ("R_MAG_SB26_ERR", np.nan), ("G_MAG_SB26", pd.NA)])
def test_incomplete_sga_optical_photometry(key,v):
    e,t = sga()
    m, info = h.sga2020_measurements({**e,key:v},t)
    assert not m and key in info["why"]


def test_sga_cannot_silently_assume_no_dust():
    e,t = sga()
    del t["MW_TRANSMISSION_R"]
    m, info = h.sga2020_measurements(e,t)
    assert not m and "MW_TRANSMISSION_R" in info["why"]
    m, info = h.sga2020_measurements(e,t,ebv_sfd=.1)
    table,_=h.combine(m,None)
    assert table.mw_mag.iloc[1] == pytest.approx(.1*h.mw_coefficient("decam_r"))
    assert m[1].flags["transmission_source"] == "coefficient"
    with pytest.raises(ValueError):
        h.sga2020_measurements(e,t,ebv_sfd=-.01)


@pytest.mark.parametrize("key,val", [("R_COG_PARAMS_CHI2", -1), ("R_COG_PARAMS_MTOT", -1.),
                                      ("R_COG_PARAMS_MTOT", 16.52), ("R_COG_PARAMS_MTOT", 15.5)])
def test_requesting_total_with_no_credible_growth_curve(key,val):
    e,t = sga()
    e[key] = val
    m, info = h.sga2020_measurements(e,t,norm_mag_err=.1)
    assert not m and not info["is_total"] and "COG" in info["why"]
    assert len(h.sga2020_measurements(e,t)[0]) == 3
    with pytest.raises(ValueError):
        h.sga2020_measurements(e,t,norm_mag_err=0.)

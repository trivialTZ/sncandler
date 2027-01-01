"""SYNTHETIC. Comparing reductions never feeds either one back into the votes."""
from io import StringIO
import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H, query as Q


OLD = str((10000 << 40) | (713 << 20) | 987)
NEW = str((11010 << 42) | (713 << 22) | 285)


def row(name="A", **kw):
    return dict(dict(name=name, ra=30., dec=20., z=.05, z_err=.0001, status="ok", host_class="firm", p_host=.99, down="",
                     host_ra=30., host_dec=20., host_catalog="LS", host_source_id=OLD, host_r_proxy="",
                     host_flux_g=1., host_flux_r=2., host_zspec=.0502, host_zspec_review="", ls_layer="ls-dr10"), **kw)


def alt(*a, **kw):
    return row(*a, **{"host_source_id": NEW, "ls_layer": "ls-dr11", **kw})


def review(a,b,**kw):
    return H.compare_reductions(pd.DataFrame([a]), pd.DataFrame([b]), **kw).iloc[0]


def test_photometry_comparison_matches_names_and_never_reweights():
    a=pd.DataFrame([row(),row("B")],index=[8,7])
    b=pd.DataFrame([alt("B",host_class="fair",host_flux_g=2.,host_flux_r=2.),alt(host_flux_g=3.,host_flux_r=6.)])
    before=a.copy()
    q=H.compare_reductions(a,b)
    assert q.name.tolist()==["A","B"]
    assert q.primary_source_id.iat[0]==OLD and q.alternate_source_id.iat[0]==NEW
    assert q.primary_layer.iat[0]=="ls-dr10" and q.alternate_layer.iat[0]=="ls-dr11"
    assert q.centre.tolist()==["close","close"] and q.both_credible.all()
    np.testing.assert_allclose(q.delta_r_mag,[2.5*np.log10(3.),0.])
    np.testing.assert_allclose(q.delta_gr_mag,[0.,2.5*np.log10(2.)],atol=1.e-12)
    assert q.factor_three.tolist()==[True, False]
    assert q.comparison_flags.tolist()==["r_difference","colour_difference"]
    assert "p_host" not in q and "host_class" not in q
    pd.testing.assert_frame_equal(a,before)
    assert b.host_source_id.tolist()==[NEW,NEW]


def test_a_close_pair_can_disagree_in_spectra_even_without_a_flux_comparison():
    t=review(row(host_catalog="PS1"),alt(host_zspec=.06,host_zspec_review="ambiguous"))
    assert pd.isna(t.delta_r_mag) and pd.isna(t.delta_gr_mag)
    assert t.delta_zspec==pytest.approx(-.0098)
    assert "spectrum_difference" in t.comparison_flags and "spectrum_review" in t.comparison_flags
    assert not t.both_ls


def test_displacement_is_a_review_reason_and_not_a_same_galaxy_comparison():
    t=review(row(),alt(host_ra=30.+2./3600,host_flux_r=10.,host_zspec=.4))
    assert t.centre=="separated" and t.separation_arcsec>1.5
    assert t.comparison_flags=="centre_difference"
    assert pd.isna(t.delta_r_mag) and pd.isna(t.delta_zspec) and not t.factor_three
    q=review(row(),alt(host_ra=30.+2./3600),match_arcsec=2.)
    assert q.centre=="close" and not q.comparison_flags


def test_wraparound_and_colours_with_signed_magnitudes():
    x=review(row(host_ra=359.9999,host_dec=0.,host_flux_r=6.,host_flux_g=3.),
             alt(host_ra=.0001,host_dec=0.))
    assert x.separation_arcsec==pytest.approx(.72) and x.delta_r_mag<0 and x.factor_three
    assert x.delta_gr_mag==pytest.approx(0.,abs=1.e-10)


@pytest.mark.parametrize("invalid",[dict(host_r_proxy="iz"),dict(host_flux_r=-1.), dict(host_flux_r=np.inf),
                                    dict(host_flux_r=0.),dict(host_flux_r=None),dict(host_flux_r="broken")])
def test_r_proxy_and_bad_fluxes_never_trigger_photometry(invalid):
    x=review(row(**invalid),alt(host_flux_r=100.))
    assert not x.factor_three and pd.isna(x.delta_r_mag) and pd.isna(x.delta_gr_mag)
    assert "r_difference" not in x.comparison_flags


def test_proxy_metadata_and_exact_ids_after_csv():
    a=pd.DataFrame([row()])
    b=pd.DataFrame([alt(host_flux_r=9.)])
    old=a.drop(columns="host_r_proxy")
    assert H.compare_reductions(old,b).delta_r_mag.isna().all()
    csv=lambda x: pd.read_csv(StringIO(x.to_csv(index=False)),dtype={"host_source_id":"string"})
    x=H.compare_reductions(csv(a),csv(b)).iloc[0]
    assert x.factor_three and x.primary_source_id==OLD and x.alternate_source_id==NEW
    with pytest.raises(ValueError,match="source_id"):
        H.compare_reductions(a.assign(host_source_id=float(OLD)),b)


def test_same_profile_is_visible_and_not_an_independent_comparison():
    q=review(row(),alt(host_source_id=OLD,host_flux_r=10.))
    assert q.same_profile and "same_profile" in q.comparison_flags and pd.isna(q.delta_r_mag)
    q=review(row(),alt(host_source_id=None,host_class="doubtful"))
    assert not q.same_profile and not q.both_credible


def test_missing_search_is_not_a_hostless_verdict_or_automatic_rescue():
    failed=dict(name="B",ra=30.,dec=20.,z=.05,z_err=.0001,status="error",down="error")
    other=dict(failed,status="incomplete",down="ls|ps1")
    no=dict(failed,status="no_host",down="")
    x=review(failed,alt("B"))
    assert x.primary_status=="error" and x.centre=="alternate_only" and "coverage" in x.comparison_flags
    assert pd.isna(x.delta_r_mag) and pd.isna(x.separation_arcsec)
    assert review(row("B"),other).centre=="primary_only"
    assert review(no,no).centre=="neither"
    assert review(no,no).comparison_flags==""
    assert "coverage" in review(row(down="ls_centre"),alt()).comparison_flags
    assert review(row(down="ps1|photo_z|glade"),alt()).comparison_flags==""


def test_identity_and_input_checks():
    a,b=pd.DataFrame([row(),row("B")]),pd.DataFrame([alt(),alt("B")])
    for bad in (b.assign(name="B"),b.assign(name=["A","C"]),b.iloc[:1],b.assign(name=["",None])):
        with pytest.raises(ValueError,match="key"):
            H.compare_reductions(a,bad)
    for bad in (b.assign(ra=33.),b.assign(z=.075),b.assign(z_err=.1),b.assign(dec=np.nan)):
        with pytest.raises(ValueError,match="transient"):
            H.compare_reductions(a,bad)
    # A unique user-supplied ID can identify repeated names.
    a=a.assign(name="same",uid=["01","11"])
    b=b.assign(name="same",uid=["01","11"])
    assert H.compare_reductions(a,b.iloc[::-1],key="uid").uid.tolist()==["01","11"]
    with pytest.raises(ValueError,match="position"):
        H.compare_reductions(a,b.assign(host_dec=112.),key="uid")
    with pytest.raises(ValueError,match="status"):
        H.compare_reductions(a,b.assign(status="missing"),key="uid")


@pytest.mark.parametrize("kw",[dict(match_arcsec=-.01),dict(mag_limit=0),dict(z_limit=np.nan),dict(z_limit=np.inf)])
def test_bad_threshold(kw):
    with pytest.raises(ValueError):
        review(row(),alt(),**kw)


def test_find_hosts_records_the_actual_layer_and_handles_metadata_collision(monkeypatch,tmp_path):
    ls=pd.DataFrame([dict(ra=30.,dec=20.,type="SER",shape_r=2.,shape_e1=0.,shape_e2=0.,flux_r=10.,ls_id=int(NEW))])
    d=Q.decide_tables(30.,20.,.05,dict(ls=ls))
    monkeypatch.setattr(Q,"find_host",lambda *a,**kw:(d,{},{"ls_layer":"ls-dr11"}))
    a=Q.find_hosts(pd.DataFrame([dict(name="A",ra=30.,dec=20.,z=.05,ls_layer="user")]),tmp_path/"test.csv",verbose=False)
    assert a.ls_layer.iat[0]=="ls-dr11" and a.in_ls_layer.iat[0]=="user"

def test_diagnostic_boundaries_are_stable_at_decimal_equality():
    a=row(host_zspec=.049,host_flux_r=1.,host_flux_g=1.)
    b=alt(host_zspec=.050,host_flux_r=10**.2,host_flux_g=10**.2)
    assert review(a,b).comparison_flags=="r_difference"
    assert review(b,a).comparison_flags=="r_difference"
    assert not review(a,dict(b,host_flux_r=1.,host_flux_g=1.,host_zspec=99.)).comparison_flags


def test_nearly_equal_redshifts_with_errors_and_bad_sky_inputs():
    a=pd.DataFrame([row()])
    b=pd.DataFrame([alt()])
    assert len(H.compare_reductions(a.assign(ra=360.),b.assign(ra=0.)))==1
    with pytest.raises(ValueError,match="transient"):
        H.compare_reductions(a.assign(z="unknown"),b.assign(z=np.nan))
    assert H.compare_reductions(a.iloc[:0],b.iloc[:0]).empty


def test_float32_profile_ids_cannot_hide_data_loss():
    a=pd.DataFrame([row()]).assign(host_source_id=np.array([16777217],dtype=np.float32))
    b=pd.DataFrame([alt()])
    with pytest.raises(ValueError,match="source_id"):
        H.compare_reductions(a,b)

def selected(**kw):
    t = dict(ra=30., dec=20., type="EXP", ls_id=int(OLD), shape_r=3., shape_e1=0., shape_e2=0., flux_r=40.,
             flux_w1=-.4, flux_ivar_w1=4., mw_transmission_w1=.8, nobs_w1=2, fracflux_w1=.7,
             flux_w2=2., flux_ivar_w2=16., mw_transmission_w2=1., nobs_w2=1)
    t.update(kw)
    # A preceding DUP is not a second profile at the same centre.
    raw = pd.DataFrame([dict(t, type="DUP", flux_w1=1000.), t])
    before = raw.copy(deep=True)
    d = Q.decide_tables(30., 20., .05, dict(ls=raw), nearby=False)
    pd.testing.assert_frame_equal(raw, before)
    return d.row()


def test_signed_wise_light_is_for_review_only():
    a = selected()
    b = selected(flux_w1=8., flux_w2=-10., fracflux_w1=.1)
    for k in ("host_source_id", "host_class", "score", "p_host", "host_flux_r", "host_voters"):
        assert a[k] == b[k]
    assert a["host_flux_w1"] == pytest.approx(-.5)
    assert a["host_flux_w1_err"] == pytest.approx(.625)
    assert a["host_fracflux_w1"] == pytest.approx(.7)
    assert b["host_flux_w2"] == pytest.approx(-10.)
    assert b["host_flux_w2_err"] == pytest.approx(.25)


@pytest.mark.parametrize("kw", [dict(flux_w1=np.inf), dict(flux_ivar_w1=np.nan), dict(flux_ivar_w1=0.),
                                 dict(mw_transmission_w1=0.), dict(mw_transmission_w1=1.2),
                                 dict(mw_transmission_w1=np.nan), dict(nobs_w1=0), dict(nobs_w1=np.nan),
                                 dict(ls_id=None)])
def test_missing_wise_measurement_is_not_a_zero(kw):
    a = selected(**kw)
    assert pd.isna(a.get("host_flux_w1")) and pd.isna(a.get("host_flux_w1_err"))
    if "ls_id" not in kw:
        assert a.get("host_flux_w2") == pytest.approx(2.)


def test_different_ir_fluxes_flag_a_close_pair_with_the_same_optical_light():
    a = row(host_flux_w1=-1., host_flux_w1_err=.4, host_fracflux_w1=.51,
            host_flux_w2=4., host_flux_w2_err=.1)
    b = alt(host_flux_w1=9., host_flux_w1_err=1., host_fracflux_w1=.1,
            host_flux_w2=4., host_flux_w2_err=.3)
    d = review(a, b)
    assert d.wise_bands == 2
    assert d.w1_pull == pytest.approx(-10. / np.sqrt(.4**2 + 1. + .05**2 + (.05*9)**2))
    assert d.w2_pull == 0. and d.wise_overlap
    assert d.comparison_flags == "wise_difference"
    assert review(a, b, wise_limit=10.).comparison_flags == ""
    assert review(b, a).w1_pull == pytest.approx(-d.w1_pull)
    with pytest.raises(ValueError, match="wise_limit"):
        review(a, b, wise_limit=False)


def test_wise_comparison_requires_two_measured_fluxes_and_identified_profiles():
    fields = dict(host_flux_w1=10., host_flux_w1_err=.1)
    a = row(**fields)
    d = review(a, alt(host_flux_w1=0., host_flux_w1_err=1.))
    assert d.wise_bands == 1 and "wise_difference" in d.comparison_flags
    for b in [row(host_flux_w1=11., host_flux_w1_err=1.), alt(host_ra=30.1, **fields),
              alt(host_catalog="PS1", **fields), alt(host_source_id="", **fields), alt(host_source_id="missing", **fields), alt(),
              alt(host_flux_w1=2., host_flux_w1_err=np.inf), alt(host_flux_w1=3., host_flux_w1_err=-1.)]:
        z = review(a,b)
        assert z.wise_bands == 0 and np.isnan(z.w1_pull) and np.isnan(z.w2_pull)
        assert "wise_difference" not in z.comparison_flags


def test_comparison_can_use_wise_when_r_is_only_a_proxy():
    a = row(host_r_proxy="g", host_flux_w1=1., host_flux_w1_err=.1)
    b = alt(host_flux_w1=8., host_flux_w1_err=.2)
    result = review(a,b)
    assert np.isnan(result.delta_r_mag) and result.wise_bands == 1
    assert result.comparison_flags == "wise_difference"


def test_mixed_integer_key_comparison_rejects_a_near_match():
    i = 2**60 + 7
    a = pd.DataFrame([row()]).assign(name=pd.Series([i], dtype="int64"))
    b = pd.DataFrame([alt()]).assign(name=pd.Series([i + 1], dtype="uint64"))
    with pytest.raises(ValueError, match="keys"):
        H.compare_reductions(a, b)


def test_distinct_large_keys_reorder_despite_signedness():
    x = 2**60 + 7
    a = pd.DataFrame([row(), row()]).assign(name=pd.Series([x, x+1], dtype="Int64"))
    b = pd.DataFrame([alt(host_flux_r=9.), alt(host_flux_r=2.)]).assign(name=pd.Series([x+1, x], dtype="UInt64"))
    out = H.compare_reductions(a,b)
    assert out.name.tolist() == [x, x+1]
    np.testing.assert_allclose(out.delta_r_mag, [0., 2.5*np.log10(9./2.)])

def test_shape_change_is_independent_of_aperture_light_and_r_proxy():
    a = row(host_type="EXP", host_r_half=1.5, host_r_proxy="g")
    b = alt(host_type="SER", host_r_half=4.5)
    x, y = review(a, b), review(b, a)
    assert x.primary_r_half == y.alternate_r_half == 1.5
    assert x.alternate_r_half == y.primary_r_half == 4.5
    assert x.r_half_ratio == pytest.approx(1. / 3.)
    assert y.r_half_ratio == pytest.approx(3.)
    assert not x.resolution_changed and not y.resolution_changed
    assert x.comparison_flags == y.comparison_flags == "size_difference"
    assert pd.isna(x.delta_r_mag)
    assert not review(a, b, size_limit=3.).comparison_flags
    assert not review(b, a, size_limit=3.).comparison_flags
    assert review(a, b, size_limit=2.99).comparison_flags == "size_difference"


def test_point_extended_change_ignores_any_saved_point_radius():
    a = row(host_type=" PSF ", host_r_half=1.)
    b = alt(host_type="REX", host_r_half=4.)
    for p, q in ((a, b), (b, a)):
        t = review(p, q)
        assert t.resolution_changed and pd.isna(t.r_half_ratio)
        assert t.comparison_flags == "resolution_change"
    both = review(a, dict(b, host_type="PSF"))
    assert pd.isna(both.primary_r_half) and pd.isna(both.alternate_r_half)
    assert not both.resolution_changed and not both.comparison_flags


@pytest.mark.parametrize("bad", [0., -99., np.nan, np.inf, None, "missing"])
def test_missing_radius_is_not_a_size_change(bad):
    t = review(row(host_type="EXP", host_r_half=bad), alt(host_type="DEV", host_r_half=3.))
    assert pd.isna(t.primary_r_half) and pd.isna(t.r_half_ratio)
    assert t.alternate_r_half == 3. and not t.resolution_changed
    assert not t.comparison_flags


@pytest.mark.parametrize("kw", [dict(host_source_id=None), dict(host_source_id=OLD), dict(host_source_id="opaque"),
                                dict(host_ra=30.001), dict(host_type="DUP"), dict(host_type=None),
                                dict(host_catalog="XSC"), dict(status="incomplete")])
def test_no_shape_comparison_without_distinct_identified_ls_profiles(kw):
    x = row(host_type="EXP", host_r_half=6.)
    y = {**alt(host_type="REX", host_r_half=1.5), **kw}
    q = review(x, y)
    assert pd.isna(q.resolution_changed) and pd.isna(q.r_half_ratio)
    assert "size_difference" not in q.comparison_flags
    p = review(dict(x, host_type="PSF"), y)
    assert pd.isna(p.resolution_changed) and "resolution_change" not in p.comparison_flags


@pytest.mark.parametrize("limit", [True, np.bool_(True), 1., .1, np.inf, np.nan, "2", None, np.timedelta64(2, "s")])
def test_reduction_size_limit_is_a_finite_factor_above_one(limit):
    with pytest.raises(ValueError, match="size_limit"):
        review(row(), alt(), size_limit=limit)


def test_measured_tractor_size_comparison_survives_host_rows_and_csv():
    a = pd.DataFrame([dict(name="A", **selected(shape_r=1.2))])
    b = pd.DataFrame([dict(name="A", **selected(ls_id=int(NEW), shape_r=3.6))])
    a, b = (pd.read_csv(StringIO(v.to_csv(index=False)), dtype={"host_source_id": "string"}) for v in (a, b))
    out = H.compare_reductions(a, b)
    assert out.r_half_ratio.iat[0] == pytest.approx(1. / 3.)
    assert out.resolution_changed.dtype == pd.BooleanDtype()
    assert "size_difference" in out.comparison_flags.iat[0]

def test_zero_padded_ls_alias_cannot_count_as_an_independent_profile():
    a = row(host_type="EXP", host_r_half=2., host_flux_w1=10., host_flux_w1_err=.1)
    b = alt(host_type="DEV", host_r_half=9., host_flux_r=18., host_flux_w1=2.,
            host_flux_w1_err=.1, host_source_id="00" + OLD)
    t = review(a, b)
    assert t.primary_source_id == OLD and t.alternate_source_id == "00" + OLD
    assert t.same_profile and t.comparison_flags == "same_profile"
    assert pd.isna(t.r_half_ratio) and pd.isna(t.delta_r_mag) and t.wise_bands == 0
    u = review(a, dict(b, host_source_id="00" + str(int(OLD) + 1)))
    assert not u.same_profile and u.factor_three and u.wise_bands == 1


def test_padded_number_does_not_alias_other_labels_or_a_missing_key():
    for text in (None, "", "Data", "0Data", "0"):
        a = row(host_source_id="000" + OLD)
        b = alt(host_source_id=text)
        assert not review(a, b).same_profile
    assert not review(row(host_source_id="000Data"), alt(host_source_id="Data")).same_profile

"""Faint galaxy photometry constrains an upper mass, never an ordinary point estimate."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier as D, hostcard as C, hostsed as H, bigphot as B


def table():
    t = pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_i", "decam_z"], flux=[.50, .90, 1., 1.4],
                          err_total=1., fit=True, status="ok", source="SYNTHETIC", limit=np.nan))
    return H.Photometry(t, [], dict(warnings=[]), {})


def result(faint=True, bad="", flags=True, fraction=None):
    grades = {k: ("bad" if k == bad else "weak" if faint else "ok") for k in H.GRADE_KEYS}
    f = [dict(level="check", code="faint", text="upper limit")] if faint and flags else []
    o = dict(n_bands=4, n_z=3, flags=f, grade=grades, snr=3. if faint else 8.,
             p_logm_above={10.: .48}, p_logm_above_sys={10.: .49}, p_passive=.25)
    if fraction is not None:
        o["faint_share"] = fraction
        o["limit_only"] = fraction >= .025
    for k, x in zip(H.GRADE_KEYS, [9.85, -.55, .45]):
        o.update({k+"_p50": x, k+"_p16": x-.3, k+"_p84": x+.3, k+"_p97.5": x+.5, k+"_p97.5_tot": x+.7,
                  "grade_"+k: grades[k]})
    return o


def card(monkeypatch, fit, photo_z=False):
    p = table()
    d = D.Dossier("SYNTHETIC")
    if photo_z:
        d.extra["host_phot"] = p
        d.put("host_bands", list(p.table.band))
        monkeypatch.setattr(H, "fit_pz", lambda *a, **kw: fit)
        C.mass_photoz(d, .035, .02, .05)
    else:
        monkeypatch.setattr(H, "assemble", lambda *a, **kw: p)
        monkeypatch.setattr(B, "fit", lambda *a, **kw: fit)
        C.body(d, C.given_host(20., 10.), None, None, .035, .035, None)
    return d


@pytest.mark.parametrize("photo_z", [False, True])
@pytest.mark.parametrize("flags", [False, True])
def test_upper_mass_and_rate_from_the_fit(monkeypatch, photo_z, flags):
    fit = result(flags=flags)
    d = card(monkeypatch, fit, photo_z)
    tag = "_pz" if photo_z else ""
    r = d.row()
    for name in ("logm", "log_sfr"):
        key = "host_" + name + tag
        assert key not in r and key+"_err" not in r
        assert r[key+"_grade"] == "weak" and r[key+"_limit_only"]
        assert r[key+"_upper"] == fit[name+"_p97.5"]
        assert r[key+"_upper_tot"] == fit[name+"_p97.5_tot"]
    assert "host_logm"+tag+"_photometry_hash" in r
    assert all(not key.startswith("host_p_logm_above_") for key in r)
    assert "host_log_ssfr" not in r and "host_p_passive" not in r
    for lang, text in [("en", "upper"), ("zh", "上限")]:
        shown = d.card(lang)
        assert text in shown.lower() and "10.35" in shown


@pytest.mark.parametrize("photo_z", [True, False])
@pytest.mark.parametrize("quantity", ["logm", "log_sfr"])
def test_bad_value_does_not_become_an_upper_limit(monkeypatch, photo_z, quantity):
    v = card(monkeypatch, result(bad=quantity), photo_z).row()
    k = "host_"+quantity+("_pz" if photo_z else "")
    assert v[k+"_grade"] == "bad" and k not in v and k+"_upper" not in v
    if quantity == "logm":
        assert k+"_photometry_hash" not in v and not any(x.startswith("host_p_logm_above_") for x in v)


def test_incomplete_limit_has_no_colour_or_z_fallback(monkeypatch):
    o = result()
    del o["logm_p97.5"], o["logm_p97.5_tot"]
    v = card(monkeypatch, o).row()
    assert "host_logm" not in v and "host_logm_upper" not in v
    assert v["host_logm_limit_only"] and v["host_logm_grade"] == "weak"


def test_real_faint_fit_keeps_the_posterior_available_for_diagnostics():
    p = table()
    r, d = H.fit(p, .06, .06, n_sfh=120, n_draws=200, thresholds=(10.,), return_draws=True, ml_check=False)
    assert r["snr"] < H.FAINT_SNR and any(x["code"] == "faint" for x in r["flags"])
    assert r["faint_share"] == 1. and r["limit_only"] is True
    assert r["grade_logm"] == "weak" and r["grade_log_sfr"] != "ok"
    assert len(d.logm) == 200 and np.isfinite(r["logm_p97.5"])
    p.table["flux"] *= 10.
    bright = H.fit(p, .06, .06, n_sfh=120, n_draws=200, ml_check=False)
    assert bright["snr"] > H.FAINT_SNR and not bright["limit_only"] and bright["faint_share"] == 0.


@pytest.mark.parametrize("prefix", ["prior", "pz"])
@pytest.mark.parametrize("fraction", [.001, .0249, .025, .15, .999])
def test_limit_weight_before_resampling(monkeypatch, prefix, fraction):
    bright = result(False)
    faint = result()
    # The chosen component or the presence of a warning text alone cannot decide the upper bound.
    out = deepcopy(bright)
    out["flags"] += faint["flags"]
    H._grade_mixture(out, [(fraction, faint), (1.-fraction, bright)], prefix, "test")
    assert out["faint_share"] == pytest.approx(fraction)
    assert out["limit_only"] == (fraction >= .025)
    assert out["grade_logm"] == ("weak" if fraction >= .025 else "ok")
    v = card(monkeypatch, out, prefix=="pz").row()
    k = "host_logm" + ("_pz" if prefix == "pz" else "")
    assert (k in v) == (fraction < .025) and (k+"_upper" in v) == (fraction >= .025)


def test_nested_prior_and_redshift_mixture():
    a = result(False, fraction=.10)
    b = result(False, fraction=.00)
    for p in [.2, .3]:
        d = deepcopy(b)
        H._grade_mixture(d, [(p, a), (1.-p, b)], "pz", "redshift")
        assert d["faint_share"] == pytest.approx(.1*p) and d["limit_only"] == (p>.2)


@pytest.mark.parametrize("pz", [True, False])
@pytest.mark.parametrize("also_point", [True, False])
def test_summaries_and_candidates_never_turn_a_limit_into_a_mass(monkeypatch, tmp_path, pz, also_point):
    k = "host_logm_pz" if pz else "host_logm"
    m = dict(z_phot=.04, host_ls_id="10000000000000023") if pz else dict(z=.04, host_ls_id="10000000000000023")
    m.update({k+"_upper": 9.7, k+"_upper_tot": 9.9, k+"_grade": "weak", k+"_limit_only": True,
              k+"_photometry_hash": "ph1:"+"b"*64, "host_p_logm_above_10_pz": .2, "host_p_logm_above_10_sed": .3})
    if also_point:
        m.update({k:9., k+"_err":.2})
    if not pz:
        m.update(host_logm_scale="hostsed", host_logm_pz=9.4, host_logm_pz_err=.3)
    a = pd.DataFrame([dict(name="host", kind="named", catalog="LS", source_id=m["host_ls_id"], ra=17., dec=-.3,
                           z=np.nan if pz else .04, z_source="" if pz else "transient")])
    monkeypatch.setattr(D, "run_list", lambda *a, **k: (1, 1, pd.DataFrame([m])))
    b = C.candidate_masses(a, tmp_path).iloc[0]
    assert np.isnan(b.logm) and np.isnan(b.logm_err) and np.isnan(b.p_logm_above_10_sed)
    assert b.logm_limit_only and b.logm_upper == 9.7 and b.logm_upper_tot == 9.9
    assert b.logm_from == ("upper: photo-z" if pz else "upper: z")
    assert b.logm_ls_id == m["host_ls_id"] and b.logm_photometry_hash == m[k+"_photometry_hash"]


@pytest.mark.parametrize("v", ["bad", " BAD ", "Bad"])
def test_a_rejected_bound_never_appears_in_candidates(monkeypatch, tmp_path, v):
    m = dict(host_logm=9., host_logm_upper=9.7, host_logm_grade=v, host_logm_limit_only=True, z=.04)
    a = pd.DataFrame([dict(name="host", kind="named", ra=17., dec=-.3, z=.04)])
    monkeypatch.setattr(D, "run_list", lambda *a, **k: (1, 1, pd.DataFrame([m])))
    b = C.candidate_masses(a, tmp_path).iloc[0]
    assert np.isnan(b.logm) and not b.logm_limit_only and np.isnan(b.logm_upper)

@pytest.mark.parametrize("extra", [{}, {"host_logm": 9.}, {"host_logm":9., "host_logm_limit_only":False}])
def test_changed_input_with_limit_only_is_not_a_stale_mass(extra):
    from sncandler._hostcompare import compare_mass_tables
    key = dict(name="host", host_dec=2.)
    a = pd.DataFrame([{**key, "host_ra":10., "host_logm": 9.}])
    b = pd.DataFrame([{**key, "host_ra":12., "host_logm_upper":9.6, **extra}])
    x = compare_mass_tables(a, b).iloc[0]
    assert np.isnan(x.new_logm) and x.new_logm_limit_only and x.new_logm_upper == 9.6
    assert not x.same_mass and not x.possible_stale
    assert "upper_limit" in x.comparison_flags and "missing_mass" not in x.comparison_flags
    y = compare_mass_tables(b, a).iloc[0]
    assert not y.new_logm_limit_only and y.old_logm_limit_only and not y.possible_stale


def test_only_limit_flag_when_no_finite_bound():
    from sncandler._hostcompare import compare_mass_tables
    key = dict(name="host", host_dec=2., host_ra=10.)
    a = pd.DataFrame([dict(key, host_logm=9.)])
    b = pd.DataFrame([dict(key, host_logm_limit_only="true")])
    x = compare_mass_tables(a, b).iloc[0]
    assert x.new_logm_limit_only and np.isnan(x.new_logm) and np.isnan(x.new_logm_upper)
    assert "upper_limit" in x.comparison_flags and "missing_mass" in x.comparison_flags


def test_censored_and_regular_rows_can_share_one_summary(monkeypatch, tmp_path):
    m = pd.DataFrame(dict(host_logm=[8.7, None, 9.], host_logm_grade=["ok", "weak", "weak"],
                          host_logm_limit_only=[False, True, None], host_logm_upper=[None, 9.7, None],
                          host_p_logm_above_10_sed=[.01, .2, .04])).convert_dtypes()
    a = pd.DataFrame([dict(name=x, kind="named", ra=17., dec=-.3, z=.04) for x in ["a","b","c"]])
    monkeypatch.setattr(D, "run_list", lambda *a, **k: (3, 3, m))
    x = C.candidate_masses(a, tmp_path)
    assert x.logm_from.tolist() == ["z", "upper: z", "z"]
    np.testing.assert_allclose(x.logm, [8.7, np.nan, 9.])
    np.testing.assert_allclose(x.p_logm_above_10_sed, [.01, np.nan, .04])

@pytest.mark.parametrize("pz",[False,True])
@pytest.mark.parametrize("with_grid",[False,True])
def test_near_zero_fit_withholds_posterior_upper(monkeypatch,pz,with_grid):
    o=result()
    o["snr"]=.15
    if with_grid:
        o.update(logm_grid_upper=11.6,log_sfr_grid_upper=1.45,grid_upper_confidence=.975)
    d=card(monkeypatch,o,pz)
    x=d.row()
    for k,v in (("logm",11.6),("log_sfr",1.45)):
        key="host_"+k+("_pz" if pz else "")
        assert key not in x and key+"_upper" not in x and key+"_upper_tot" not in x
        assert x[key+"_limit_only"] and x[key+"_norm_unresolved"]
        if with_grid and not pz:
            assert x[key+"_grid_upper"]==v
            assert "11.6" in d.card("zh") and "11.6" in d.card("en")
        else:
            assert key+"_grid_upper" not in x

@pytest.mark.parametrize("unresolved",[True, False])
def test_grid_bounds_are_not_posterior_quantiles_or_detections(monkeypatch,tmp_path,unresolved):
    from sncandler._hostcompare import compare_mass_tables

    m = dict(name="host", host_ra=17., host_dec=-.3, host_logm=8.9, z=.04, host_logm_grade="weak",
             host_logm_grid_upper=10.9, host_logm_norm_unresolved=unresolved, host_logm_upper=9.7,
             host_logm_upper_tot=9.9, host_logm_limit_only=True, host_p_logm_above_10_sed=.54)
    d = pd.DataFrame([m])
    a = pd.DataFrame([dict(name="host", kind="named", ra=17., dec=-.3, z=.04)])
    monkeypatch.setattr(D, "run_list", lambda *a, **k: (1, 1, d))
    x=C.candidate_masses(a,tmp_path).iloc[0]
    assert x.logm_limit_only and np.isnan(x.logm) and np.isnan(x.p_logm_above_10_sed)
    assert x.logm_grid_upper==10.9 and x.logm_norm_unresolved==unresolved
    b=compare_mass_tables(d,d).iloc[0]
    for name in ("logm_upper","logm_upper_tot"):
        assert np.isnan(x[name])==unresolved and np.isnan(b["new_"+name])==unresolved
    assert b.new_logm_limit_only and b.old_logm_grid_upper==10.9
    assert not b.same_mass and "upper_limit" in b.comparison_flags and "missing_mass" not in b.comparison_flags

@pytest.mark.parametrize("bad", ["","logm","log_sfr"])
@pytest.mark.parametrize("level", ["weak","ok","faint"])
def test_young_light_probability_only_for_a_usable_mass_and_rate(monkeypatch,bad,level):
    o=result(faint=level=="faint",bad=bad)
    if level=="weak":
        for key in ("logm","log_sfr"):
            if key!=bad:
                o["grade"][key]=o["grade_"+key]="weak"
    o["p_young_light"]=.47
    d=card(monkeypatch,o)
    reported="host_p_young_light" in d.row()
    assert reported==(not bad and level!="faint")
    if reported:
        assert d.row()["host_p_young_light"]==.47
        assert "0.47" in d.card("en") and "0.47" in d.card("zh")

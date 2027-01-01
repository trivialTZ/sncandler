"""Local GALEX GCAT primary catalogues, in the native MAST units and band conventions."""
import json

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from sncandler import hostsed as h, query


def row(i=1, dx=.2, tag="asc", t=110., tile=123, **overrides):
    prefix = (1 << 61) | (tile << 45) | (1 << 41) | (1 << 20)
    d = dict(GGOID=f"{prefix + i:020d}", TILENUM=tile, TILE=f"field_{tile}", NAME=f"GALEX{tag.upper()}J123",
             RA=(359.9999 + dx / 3600.) % 360., DEC=0., FOV_RADIUS=.4, EXTENDED=0,
             FLUX_NUV=26., FLUXERR_NUV=1., FLUX_FUV=-1.25, FLUXERR_FUV=.9,
             EFF_EXPTIME_NUV=t, EFF_EXPTIME_FUV=t-20., ARTIFACT_NUV=0, ARTIFACT_FUV=0,
             FLAGS_NUV=0, FLAGS_FUV=0, FLUX_3UL_FUV=2.7)
    return {**d, **overrides}


def uv(*rows, **kw):
    f, n = h.gcat_measurements(pd.DataFrame(rows), 359.9999, 0., **kw)
    assert (f.band, n.band) == ("galex_fuv", "galex_nuv")
    return f, n


def test_one_aperture_for_both_bands():
    shallow = row(1, .2, FLUX_FUV=23., EFF_EXPTIME_FUV=3000.)
    deep = row(4, 1., "msc", 1800., 501)
    other = row(3, 2., "msc", 1800., 501, FLUX_NUV=123.)
    for rows in ([shallow, deep, other], [other, deep, shallow]):
        f, n = uv(*rows)
        assert f.flux == -1.25 and f.err == .9 and n.flux == 26.
        assert f.source == n.source == "GALEX_GCAT_GMSC"
        assert f.aperture == n.aperture == "nuv_auto"
        assert n.flags["n_profiles"] == 3
        assert f.flags["exptime"] == 1780. and n.flags["exptime"] == 1800.
        assert f.flags["sep"] == pytest.approx(1.)
        assert f.flags["ggoid"] == n.flags["ggoid"] == deep["GGOID"]
        assert f.flags["tilenum"] == 501 and f.flags["tile"] == "field_501"
        assert np.isnan(f.limit) and f.flags["flux_3ul"] == 2.7
        assert n.flags["pieces_flux_frac"] == pytest.approx(123./26.)
        tab, ledger = h.combine([f, n], ebv_sfd=0.)
        assert tab.fit.all() and tab.flux.iat[0] == -1.25 and tab.limit.isna().all()
        assert ledger[0]["flux_in"] == -1.25


@pytest.mark.parametrize("val", [-98., -.01, 0., 1.e-4, 2.])
def test_keep_forced_fuv_flux_and_error(val):
    f, n = uv(row(FLUX_FUV=val))
    assert f.status == n.status == "ok" and f.flux == val and f.err == .9


@pytest.mark.parametrize("changes,status", [
    (dict(FLUX_FUV=-99.), "no_data"), (dict(FLUX_FUV=-999.), "no_data"),
    (dict(FLUXERR_FUV=np.inf), "no_data"), (dict(FLUXERR_FUV=0.), "no_data"),
    (dict(EFF_EXPTIME_FUV=-99., ARTIFACT_FUV=-99), "not_covered"),
    (dict(EFF_EXPTIME_FUV=-5.), "no_data"), (dict(EFF_EXPTIME_FUV=np.inf), "no_data"),
    (dict(ARTIFACT_FUV=2), "rejected"), (dict(ARTIFACT_FUV=-1), "rejected"),
    (dict(ARTIFACT_FUV=.5), "rejected"), (dict(FLAGS_FUV=1), "rejected")])
def test_fuv_failure_cannot_borrow_a_different_profile_or_make_a_limit(changes, status):
    deep = row(4, 1., "msc", 1800., 897, **changes)
    f, n = uv(deep, row())
    assert n.status == "ok" and f.status == status and "why" in f.flags
    assert f.flags["ggoid"] == n.flags["ggoid"] == deep["GGOID"]
    assert np.isnan(f.flux) and np.isnan(f.limit)


@pytest.mark.parametrize("change", [dict(ARTIFACT_NUV=2), dict(ARTIFACT_NUV=.1), dict(FLAGS_NUV=1),
                                     dict(FLAGS_NUV=2), dict(FLAGS_NUV=12), dict(EXTENDED=1),
                                     dict(EFF_EXPTIME_NUV=-99.), dict(EFF_EXPTIME_NUV=np.inf),
                                     dict(FOV_RADIUS=.56), dict(FOV_RADIUS=-.1), dict(FLUXERR_NUV=np.nan),
                                     dict(FLUX_NUV=-99.), dict(FLUX_NUV=0.), dict(FLUX_NUV=np.inf),
                                     dict(DEC=-91.), dict(RA=360.), dict(RA=np.nan)])
def test_bad_deep_profile_falls_back_to_clean_nuv(change):
    f, n = uv(row(), row(4, .1, "msc", 1800., 501, **change))
    assert n.flags["ggoid"] == f.flags["ggoid"] == row()["GGOID"]


def test_no_detection_never_implies_coverage_or_a_limit():
    for rows in ([], [row(dx=15.)], [row(RA=-1.)]):
        f, n = uv(*rows)
        assert f.status == n.status == "no_match"
        assert np.isnan(f.limit) and np.isnan(n.limit)
    f, n = uv(row(ARTIFACT_NUV=4))
    assert f.status == n.status == "rejected"


def test_opt_in_diagnostic_keeps_issues_visible():
    bad = row(EXTENDED=1, FLAGS_NUV=2, FLAGS_FUV=1)
    f, n = uv(bad, strict=False)
    assert f.status == n.status == "ok"
    assert n.flags["extraction_flags"] == 2 and f.flags["extraction_flags"] == 1
    assert n.flags["extended"] == 1 and n.flags["strict"] is False
    assert uv(row(ARTIFACT_NUV=4), strict=False)[1].status == "rejected"


def test_size_fallback_does_not_displace_a_close_source():
    far = row(2, 4., "msc", 1800., 20)
    assert uv(far)[1].status == "no_match"
    assert uv(far, size_arcsec=10.)[1].flags["size_fallback"]
    assert uv(far, row(), size_arcsec=10.)[1].flags["ggoid"] == row()["GGOID"]


def test_local_native_fits_bytes_mask_and_header_names():
    t = Table(rows=[row()], masked=True)
    t["FLUX_FUV"].mask[0] = True
    f, n = h.gcat_measurements(t, 359.9999, 0.)
    assert f.status == "no_data" and n.status == "ok"
    for k in ("GGOID", "NAME", "TILE"):
        t[k] = t[k].astype("S24")
    rec = t.filled().as_array()
    rec["FLUX_FUV"] = -1.25
    f, n = h.gcat_measurements(rec.astype(rec.dtype.newbyteorder(">")), 359.9999, 0.)
    assert f.flux == -1.25 and f.flags["ggoid"] == row()["GGOID"]
    local = pd.DataFrame([row()]).drop(columns=["NAME", "TILE", "FLUX_3UL_FUV"])
    local["survey"] = "GASC"
    local.columns = local.columns.str.lower()
    assert h.gcat_measurements(local, 359.9999, 0.)[1].source.endswith("GASC")


def test_survey_and_id_must_be_exact_and_unambiguous():
    a = row()
    for p, msg in [([a, a], "duplicate"), ([row(GGOID=float(a["GGOID"]))], "text"),
                   ([row(GGOID="")], "GGOID"), ([row(TILENUM=999)], "TILENUM"),
                   ([row(survey="msc")], "survey"), ([row(NAME="unknown")], "survey"),
                   ([row(ra=1.)], "ambiguous")]:
        with pytest.raises(ValueError, match=msg):
            uv(*p)


@pytest.mark.parametrize("k,x", [("size_arcsec", -1.), ("size_arcsec", np.inf), ("max_fov", np.nan),
                                 ("match_arcsec", 0.), ("max_artifact", .5), ("strict", "False")])
def test_cuts(k, x):
    with pytest.raises(ValueError, match=k):
        uv(row(), **{k: x})


def test_offline_even_without_tractor_and_when_dust_is_missing(monkeypatch):
    def fail(*a, **kw):
        pytest.fail("no network when using local data")
    monkeypatch.setattr(h, "galex_catalog", fail)
    monkeypatch.setattr(query, "fetch", fail)
    monkeypatch.setattr(query, "irsa_ebv", fail)
    t = pd.DataFrame([row()])
    a = h.assemble(359.9999, 0., gcat=t, ebv_sfd=.03)
    assert a.checks["offline"] and a.table.fit.all()
    assert json.loads(a.table["flags"].iat[0])["ggoid"] == row()["GGOID"]
    b = h.assemble(359.9999, 0., gcat=t)
    assert not b.table.fit.any() and b.table.status.eq("rejected").all()
    e = h.assemble(359.9999, 0., gcat=pd.DataFrame())
    assert e.checks["offline"] and e.table.status.eq("no_match").all()
    for kw in [dict(gcat=t, sources=["ls", "galex"]), dict(gcat=None), dict(gcat=t, large="always"),
               dict(gcat=t, ps1_id=123), dict(gcat=t, sources="ls")]:
        with pytest.raises(ValueError):
            h.assemble(359.9999, 0., **kw)


def test_gcat_matches_the_tractor_centre_and_propagates_its_reddening(monkeypatch):
    def fail(*a, **kw):
        pytest.fail("unexpected network request")
    monkeypatch.setattr(query, "fetch", fail)
    tr = pd.DataFrame([dict(ra=359.9999, dec=0., type="EXP", shape_r=1., shape_e1=.1, shape_e2=0.,
                            sersic=1., flux_g=10., flux_ivar_g=25., mw_transmission_g=.8,
                            flux_r=5., flux_ivar_r=20., ebv=.012, release=9010, ls_id=9907736875173635)])
    a = h.assemble(359.9999 - 1.8 / 3600, 0., .08, gcat=pd.DataFrame([row(dx=2.)]), tractor=tr)
    tab = a.table.set_index("band")
    assert a.checks["offline"] and tab.loc["galex_nuv", "fit"]
    assert tab.loc["galex_nuv", "flux"] > 26. and tab.loc["galex_fuv", "flux"] < 0.
    assert json.loads(tab.loc["galex_nuv", "flags"])["sep"] == pytest.approx(2.)

def test_effective_exposure_gradient_within_the_same_image():
    close = row(1, .03, t=101.)
    other = row(2, 2.7, t=102.)
    for pair in ([close, other], [other, close]):
        f, n = uv(*pair)
        assert n.flags["ggoid"] == close["GGOID"] == f.flags["ggoid"]
        assert n.flags["n_profiles"] == 2 and n.flags["n_images"] == 1
        assert n.flags["pieces_flux_frac"] == 1.


def test_rank_distinct_images_after_resolving_sources_within_each():
    a = row(1, .05, t=101.)
    neighbour = row(2, 2.9, t=103.)
    b = row(3, 1.5, "msc", 102., 100)
    f, n = uv(a, neighbour, b)
    assert n.flags["n_images"] == 2 and n.flags["ggoid"] == b["GGOID"]
    assert n.flags["pieces_flux_frac"] == 0. and f.flags["forced"] and not n.flags["forced"]


@pytest.mark.parametrize("fuv,dust", [(-1., "calzetti"), (.01, "calzetti"), (2.75, "calzetti"), (6., "kc13")])
def test_withheld_nuv_cannot_let_positive_fuv_noise_choose_the_dust_law(fuv, dust):
    g = [h.Measurement("decam_"+k, f, f*.04, "LS", "tractor") for k, f in zip("griz", (650., 1250., 1730., 2160.))]
    t = h.combine(g + list(uv(row(FLUX_FUV=fuv))), ebv_sfd=0.)[0]
    result, draws = h.fit(t, .05, .05, predict_bands="galex_nuv", systematics=False, ml_check=False, n_sfh=80,
                          n_draws=100, return_draws=True)
    assert result["dust"] == dust and "flux_galex_fuv" in draws
    assert "galex_fuv" in result["flux_cov_order"] and "galex_nuv" not in result["flux_cov_order"]

def test_band_bits_are_not_a_separate_galex_visit():
    one = row()
    two = row(2, dx=2.7, t=111.)
    two["GGOID"] = str(int(two["GGOID"]) + (2 << 20))
    f, n = uv(one, two)
    assert n.flags["ggoid"] == one["GGOID"] and n.flags["n_images"] == 1
    assert n.flags["pieces_flux_frac"] == 1.

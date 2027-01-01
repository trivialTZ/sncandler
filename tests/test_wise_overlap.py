"""SYNTHETIC WISE status. Overlap is a review marker, never a correction or switch."""

import io
import json
import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as h, query as q

FAST = dict(n_sfh=320, n_draws=400, ir="off", prior="flat", systematics=False, ml_check=False)
TARGET = 39627946583081361
LSID = (9010 << 40) | (1428 << 16) | 323


def tractor(**kw):
    r = dict(release=9010, brickid=1428, objid=323)
    for b, f in zip(("g", "r", "i", "z", "w1", "w2"), (60.0, 115.0, 151.0, 174.0, 120.0, 73.0)):
        r.update({"flux_" + b: f, "flux_ivar_" + b: 2.0, "nobs_" + b: 3, "mw_transmission_" + b: 0.93, "fracflux_" + b: 0.01})
    return {**r, **kw}


def photo(**kw):
    return h.combine(h.tractor_measurements(tractor(**kw)), 0.0)[0]


def flags(o):
    return {f["code"]: f["level"] for f in o["flags"]}


def test_fetch_keeps_infrared_overlaps():
    assert {"fracflux_w1", "fracflux_w2"} <= set(q.TRACTOR)


@pytest.mark.parametrize("kind", ["direct", "csv", "dict"])
def test_flag_only_no_mass_or_grade_change(kind):
    old = photo()
    new = photo(fracflux_w1=0.99, fracflux_w2=2.7)
    if kind == "csv":
        numeric = {key: (lambda value: float(value) if value else np.nan) for key in ("flux", "err", "err_total")}
        new = pd.read_csv(io.StringIO(new.to_csv(index=False)), converters=numeric)
    if kind == "dict":
        new["flags"] = new["flags"].map(json.loads)
    a = h.fit(old, 0.03, 0.03, **FAST)
    b = h.fit(new, 0.03, 0.03, **FAST)
    assert b["wise_overlap"] == {"wise_w1": 0.99, "wise_w2": 2.7} and flags(b)["wise_overlap"] == "check"
    assert not a.get("wise_overlap") and "wise_overlap" not in flags(a)
    for k in ("logm_p50", "logm_p16", "logm_p84", "chi2_min", "grade", "model_flux_best"):
        assert a[k] == b[k]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -99.0, 0.5, 0.0])
def test_missing_or_small_overlap_is_not_positive_evidence(bad):
    o = h.fit(photo(fracflux_w1=bad, fracflux_w2=0.5), 0.03, 0.03, **FAST)
    assert "wise_overlap" not in flags(o) and not o.get("wise_overlap")


def test_only_measured_and_used_bands_can_warn():
    t = photo(fracflux_w1=0.9, fracflux_w2=9.0, nobs_w2=0)
    allfit = h.fit(t, 0.03, 0.03, **FAST)
    assert allfit["wise_overlap"] == {"wise_w1": 0.9}
    for kw in [dict(predict_bands=["wise_w1"]), dict(bands=["decam_g", "decam_r", "decam_z"])]:
        o = h.fit(t, 0.03, 0.03, **kw, **FAST)
        assert not o.get("wise_overlap") and "wise_overlap" not in flags(o)
    x = h.check_bands(t, 0.03, 0.03, extra=(), pull_max=np.inf, detailed=True, **FAST)
    y = x[x.band.eq("wise_w1")].iloc[0]
    assert y.fracflux == 0.9 and "wise_overlap" in y.baseline_flags and "wise_overlap" not in y["flags"]
    assert x.loc[x.band.eq("decam_r"), "fracflux"].iloc[0] == 0.01


def test_an_unrelated_aperture_cannot_inherit_tractor_flags():
    t = photo(fracflux_w1=9.0)
    t.loc[t.band.eq("wise_w1"), ["aperture", "source"]] = ["ellipse", "another_catalogue"]
    assert "wise_overlap" not in flags(h.fit(t, 0.03, 0.03, **FAST))


def metadata():
    d = dict(TARGETID=TARGET, LS_ID=LSID, PHOTSYS="S")
    for b in ("G", "R", "Z", "W1", "W2"):
        d.update({"FLUX_" + b: tractor()["flux_" + b.lower()] / 0.93, "FLUX_IVAR_" + b: 2.0 * 0.93**2, "MW_TRANSMISSION_" + b: 0.93})
    return d


def context(**kwargs):
    return {
        **dict(TARGETID=TARGET, LS_ID=LSID, RELEASE=9010, BRICKID=1428, OBJID=323, FRACFLUX_W2=0.95, FLUX_W2=999.0, FLUX_IVAR_W2=0.001),
        **kwargs,
    }


def test_matched_tractor_qa_does_not_replace_derived_flux_or_error():
    a = h.fastspecfit_measurements(metadata())
    b = h.fastspecfit_measurements(metadata(), tractor=context())
    assert b[4].flags["fracflux"] == 0.95 and b[4].flags["ls_id"] == str(LSID)
    for i in range(5):
        assert (a[i].flux, a[i].err, a[i].mw_transmission) == (b[i].flux, b[i].err, b[i].mw_transmission)
    o = h.fit(h.combine(b, np.nan)[0], 0.03, 0.03, **FAST)
    assert flags(o)["wise_overlap"] == "check" and o["wise_overlap"] == {"wise_w2": 0.95}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(LS_ID=LSID + 1),
        dict(LS_ID=float(LSID)),
        dict(TARGETID=TARGET + 1),
        dict(TARGETID=None),
        dict(OBJID=324),
        dict(BRICKID=99),
        dict(RELEASE=9011),
    ],
)
def test_no_qa_from_mismatched_imaging(kwargs):
    with pytest.raises(ValueError, match="Tractor"):
        h.fastspecfit_measurements(metadata(), tractor=context(**kwargs))


@pytest.mark.parametrize("value", ["{", "null", "[]", '{"fracflux":true}', '{"fracflux":[0.9]}', '{"fracflux":null}'])
def test_corrupt_or_invalid_diagnostic_cannot_trigger_warning(value):
    t = photo()
    t.loc[t.band.eq("wise_w1"), "flags"] = value
    assert "wise_overlap" not in flags(h.fit(t, 0.03, 0.03, **FAST))


def test_unrecognised_fast_version_does_not_supply_qa():
    r = photo(fracflux_w1=1.0).iloc[4].copy()
    r["source"] = "DESI_DR1_Iron_FastSpecFit_v3.01"
    assert np.isnan(h._tractor_fracflux(r))


def test_matched_optional_components_are_exact_integers():
    r = context()
    del r["BRICKID"], r["OBJID"]
    r.update(TARGETID=str(TARGET), LS_ID=np.int64(LSID), FRACFLUX_W1=np.ma.masked)
    m = h.fastspecfit_measurements(metadata(), tractor=r)
    assert "fracflux" not in m[3].flags and m[4].flags["fracflux"] == 0.95

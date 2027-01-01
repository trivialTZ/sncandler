"""SYNTHETIC MER profile quality, signed identifiers and measured uncertainties."""
import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from sncandler import hostsed as h, query as q

ID = -530992479280996108
SPACE = ("vis", "y", "j", "h")
GROUND = tuple(f"{b}_ext_decam" for b in "griz")


def mer(**updates):
    t = dict(ra=53., dec=-28., object_id=ID, spurious_flag=0)
    for k, b in enumerate(SPACE + GROUND):
        t.update({"flux_"+b+"_sersic":float(5 + k), "fluxerr_"+b+"_sersic":.13 + k/100., "flag_"+b:0})
    return {**t, **updates}


@pytest.mark.parametrize("ground", [None,"decam"])
def test_return_total_flux_errors_and_measurement_flags(monkeypatch, ground):
    requested = []

    def tap(service, adql, need, **kw):
        requested.append(adql)
        return pd.DataFrame([{k:v for k,v in mer().items() if "m."+k in adql}])

    monkeypatch.setattr(q, "tap", tap)
    t = q.euclid(53., -28., photo_z=False, ground=ground)
    assert len(requested)==1
    for b in SPACE + GROUND:
        for name in ("flux_"+b+"_sersic", "fluxerr_"+b+"_sersic", "flag_"+b):
            assert (("m."+name) in requested[0]) == (b in SPACE or ground=="decam")
    a = h.euclid_measurements(t.iloc[0],ground=ground)
    assert len(a) == (4 if ground is None else 8)
    assert all(m.status=="ok" and m.flags["object_id"]==str(ID) for m in a)
    assert a[0].flux == 5. and a[0].err == .13
    assert a[-1].err == pytest.approx(.13+(len(a)-1)/100.)


def test_unsupported_ground_filter_must_not_query(monkeypatch):
    monkeypatch.setattr(q,"tap",lambda *a,**kw:pytest.fail("unexpected lookup"))
    with pytest.raises(ValueError,match="ground"):
        q.euclid(53., -28., ground="unknown")


@pytest.mark.parametrize("kind", ["dict","astropy","structured","fits"])
def test_native_uppercase_mer_rows(kind):
    from astropy.io import fits
    d = {k.upper():v for k,v in mer(flux_h_sersic=-.3,flag_vis=3,flag_g_ext_decam=4).items()}
    t = Table(rows=[d])
    row = {"dict":d, "astropy":t[0], "structured":t.as_array()[0], "fits":fits.BinTableHDU(t).data[0]}[kind]
    x = {v.band:v for v in h.euclid_measurements(row,ground="decam")}
    assert x["euclid_vis"].flags["neighbours"] == 3
    assert x["euclid_j"].flags["object_id"] == str(ID)
    assert x["euclid_h"].status=="ok" and x["euclid_h"].flux==-.3
    assert x["decam_g"].status=="rejected" and x["decam_g"].flags["object_id"]==str(ID)
    assert x["decam_i"].status=="ok"


@pytest.mark.parametrize("flag", [-1, np.nan, .5, np.inf])
def test_explicit_corrupt_flag_is_not_a_clean_detection(flag):
    x = h.euclid_measurements(mer(flag_vis=flag))
    assert x[0].status=="rejected" and "flag" in x[0].flags["why"]
    assert all(y.status=="ok" for y in x[1:])


def test_keep_missing_flag_provenance_for_minimal_tables():
    x = h.euclid_measurements(dict(flux_vis_sersic=3., fluxerr_vis_sersic=.4))
    assert x[0].status=="ok" and x[0].flags["band_flag_missing"]
    assert all(m.status=="no_data" for m in x[1:])


@pytest.mark.parametrize("update", [dict(spurious_flag=1),dict(spurious_flag="True"),dict(sersic_visnir_flags=1),
                                    dict(sersic_visnir_flags=4),dict(sersic_visnir_flags=8),dict(sersic_visnir_flags=16),
                                    dict(sersic_visnir_flags=512),dict(sersic_visnir_flags=4096)])
def test_failed_joint_profile_is_not_a_valid_anchor_for_ground_light(update):
    x = h.euclid_measurements(mer(**update),ground="decam")
    assert len(x)==8 and all(m.status=="rejected" for m in x)
    assert all(m.flags["why"] for m in x)


def test_failed_external_sersic_does_not_invalidate_space_fluxes():
    x = h.euclid_measurements(mer(sersic_visnir_flags=64+32, sersic_ext_flags=1+128),ground="decam")
    assert all(a.status=="ok" and a.flags["sersic_visnir_flags"]==96 for a in x[:4])
    assert all(a.status=="rejected" and a.flags["sersic_ext_flags"]==129 for a in x[4:])


def test_no_float_rounding_or_batch_or_alias_collision():
    with pytest.raises(ValueError, match="floating"):
        h.euclid_measurements(mer(object_id=float(ID)))
    with pytest.raises(ValueError, match="duplicate"):
        h.euclid_measurements(mer(FLUX_VIS_SERSIC=3.))
    with pytest.raises(ValueError, match="one"):
        h.euclid_measurements(pd.DataFrame([mer()]))
    with pytest.raises(ValueError, match="one"):
        h.euclid_measurements(Table(rows=[mer()]))

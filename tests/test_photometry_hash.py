"""Record photometric inputs independently of redshift, distance and the fitted mass."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from sncandler import hostcard as c, hostsed as h, measure as m


def bands():
    data = [
        h.Measurement("decam_g", -5., .8, "LS", "model", .9),
        h.Measurement("decam_r", 12., .7, "LS", "model", .96),
        h.Measurement("galex_nuv", np.nan, np.nan, "GALEX", "limit", status="limit", limit=4.),
        h.Measurement("wise_w4", 15., 1., "LS", "model", 1.),
    ]
    t, ledger = h.combine(data, .014)
    return h.Photometry(t, ledger, {"seconds": 3., "z": .3}, {"ra": 350., "dec": .1})


def tractor(**kw):
    t = dict(release=9010, ls_id=9907736875173641, ra=359.999, dec=12.3)
    for key in ("g", "r", "i", "z", "w1"):
        t.update({"flux_"+key: 10., "flux_ivar_"+key: 4., "nobs_"+key: 1, "mw_transmission_"+key: .9})
    return dict(t, **kw)


def test_photometry_hash_orders_by_band_and_ignores_job_details():
    p = bands()
    ref = h.photometry_hash(p)
    assert re.fullmatch("ph1:[a-f0-9]{64}", ref)
    assert h.photometry_hash(p.table) == ref
    assert h.photometry_hash(h.Photometry.from_json(p.to_json())) == ref
    p.table = p.table.iloc[::-1].copy()
    p.table.index = [4, 2, 4, 1]
    p.checks.update(z=.4, seconds=20., warnings=["SYNTHETIC"])
    p.host.update(ra=1., name="other")
    p.table["comment"] = "ignore"
    p.table["flags"] = '{"why":"irrelevant note"}'
    assert h.photometry_hash(p) == ref


@pytest.mark.parametrize("i,col,value", [(0, "flux", 1.), (0, "flux", -7.), (0, "err_total", .99),
                                         (0, "err", .87), (0, "mw_mag", .1), (0, "floor", .09),
                                         (0, "source", "PS1"), (1, "fit", False), (0, "aperture", "circle"),
                                         (1, "band", "bass_r"), (1, "status", "no_data"),
                                         (2, "limit", 5.), (3, "flux", 16.), (3, "flags", '{"objid":"008"}')])
def test_a_photometric_change_is_not_only_a_new_run(i, col, value):
    p = bands()
    ref = h.photometry_hash(p)
    p.table.at[i, col] = value
    assert h.photometry_hash(p) != ref


def test_anchor_covariance_and_threshold_flags_are_part_of_the_measurement():
    t = bands().table
    orig = h.photometry_hash(t)
    t["detected"] = [False, True, False, False]
    assert h.photometry_hash(t) != orig
    t.at[1, "flags"] = json.dumps({"anchor": "decam_g", "model_r_err_frac": .019})
    a = h.photometry_hash(t)
    t.at[1, "flags"] = json.dumps({"model_r_err_frac": .019, "anchor": "decam_g"})
    assert h.photometry_hash(t) == a
    t.at[1, "flags"] = json.dumps({"anchor": "decam_g", "model_r_err_frac": .02})
    assert h.photometry_hash(t) != a


def test_no_false_input_claim_on_empty_or_duplicate_rows():
    assert h.photometry_hash(pd.DataFrame()) is None
    t = bands().table
    with pytest.raises(ValueError, match="duplicate"):
        h.photometry_hash(pd.concat([t, t]))


@pytest.mark.parametrize("k,x", [("flux_r", 9.), ("flux_g", -5.), ("flux_ivar_g", .01), ("nobs_z", 0),
                                 ("mw_transmission_i", .6), ("release", 9011)])
def test_quick_mass_signature_tracks_the_optical_inputs(k, x):
    row = tractor()
    ref = m.tractor_photometry_hash(row)
    assert re.fullmatch("ph1:[a-f0-9]{64}", ref)
    assert m.tractor_photometry_hash(pd.Series(row)) == ref
    assert m.tractor_photometry_hash(tractor(**{k: x})) != ref


def test_quick_mass_does_not_use_w1_or_northern_i_or_missing_measurements():
    key = m.tractor_photometry_hash
    assert key(tractor()) == key(tractor(flux_w1=1500., ra=.1, ls_id=1, nobs_z=4))
    assert key(tractor(release=9011)) == key(tractor(release=9011, flux_i=10000.))
    assert key(tractor(nobs_i=0)) == key(tractor(flux_ivar_i=-1.))
    assert key(tractor(nobs_g=0)) is None
    assert key(tractor(nobs_r=0, nobs_z=0)) is None


def compare(left, right, delta=0.):
    base = dict(name="demo", host_ra=10., host_dec=20., z=.08, host_logm=10.3,
                host_logm_photometry="catalogues", host_ls_id="9907736875173641")
    a = pd.DataFrame([dict(base, host_logm_photometry_hash=left)])
    b = pd.DataFrame([dict(base, host_logm_photometry_hash=right, host_logm=10.3+delta)])
    return c.compare_mass_tables(a, b).iloc[0]


def test_a_changed_flux_at_the_same_position_and_id_is_visible():
    p = bands()
    before = h.photometry_hash(p)
    p.table.loc[0, "flux"] += .05
    after = h.photometry_hash(p)
    a = compare(before, before)
    assert a.photometry_hash_status == "same" and not a.needs_review
    b = compare(before, after)
    assert b.photometry_hash_status == "changed" and b.same_mass and b.inputs_changed and b.possible_stale
    assert "photometry_changed" in b.comparison_flags
    d = compare(before, after, delta=.4)
    assert not d.possible_stale and d.inputs_changed and d.needs_review


@pytest.mark.parametrize("v,status,flag", [(None, "missing", False), ("", "missing", False),
                                          ("ph2:"+"b"*64, "incompatible", True), ("ph1:short", "invalid", True)])
def test_uncomparable_photometry_cannot_prove_a_change(v, status, flag):
    t = compare("ph1:"+"a"*64, v)
    assert t.photometry_hash_status == status and not t.inputs_changed and not t.possible_stale
    assert bool(t.needs_review) == flag

def test_table_column_named_table_does_not_hide_photometry():
    t = bands().table
    assert h.photometry_hash(t) == h.photometry_hash(t.assign(table="custom target"))


def test_no_digest_for_unmeasured_optical_input():
    p = bands()
    p.table["status"] = "source_down"
    assert h.photometry_hash(p) is None


def test_exclusion_of_volatile_warnings_and_timing_is_not_exclusion_of_color_calibration():
    p = bands()
    p.table.loc[0, "flags"] = '{"transfer_factor":0.921,"why":"old description"}'
    a = h.photometry_hash(p)
    p.table.loc[0, "flags"] = '{"transfer_factor":0.921,"why":"new description"}'
    assert h.photometry_hash(p) == a
    p.table.loc[0, "flags"] = '{"transfer_factor":0.922}'
    assert h.photometry_hash(p) != a


def test_hash_is_exact_across_tabular_text_serialization():
    from io import StringIO
    t = bands().table
    t.loc[0, "flux"] = np.nextafter(-5., -6.)
    s = t.to_csv(index=False)
    u = pd.read_csv(StringIO(s), float_precision="round_trip", keep_default_na=False, na_values=[""])
    assert h.photometry_hash(u) == h.photometry_hash(t)
    u.loc[0, "flux"] = np.nextafter(u.loc[0, "flux"], 0.)
    assert h.photometry_hash(u) != h.photometry_hash(t)

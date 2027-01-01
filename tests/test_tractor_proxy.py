"""SYNTHETIC Tractor apertures. Missing r may affect a relative image vote but cannot measure g-r."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import dossier, hosts, hostsed, query

ID = 48422495593693187


def row(**changes):
    t = dict(ra=147., dec=2., type="EXP", ref_cat="", shape_r=1.5, shape_e1=0., shape_e2=0., ls_id=ID, release=11010)
    for b, flux in zip("griz", (8., 0., 15., 18.)):
        t.update({"flux_" + b: flux, "flux_ivar_" + b: 0. if b == "r" else 1.,
                  "nobs_" + b: 0 if b == "r" else 2, "mw_transmission_" + b: .8})
    t.update(changes)
    return t


def converted(**changes):
    return hosts.candidates_from_tractor(pd.DataFrame([row(**changes)])).iloc[0]


@pytest.mark.parametrize("missing", [
    {"flux_ivar_r": -1.}, {"flux_ivar_r": np.nan}, {"flux_r": np.nan, "flux_ivar_r": 4.},
    {"flux_r": 999., "flux_ivar_r": 0.}, {"flux_ivar_r": np.inf}, {"flux_r": None},
])
def test_relative_brightness_uses_available_g_i(missing):
    m = converted(**missing)
    assert m.r_proxy == "gi"
    assert m.flux_r == pytest.approx(10. ** .32 * (15. / .8) ** .68)


@pytest.mark.parametrize("f", [-3., 0., 5.])
@pytest.mark.parametrize("n", [0, 2])
def test_signed_measured_flux_survives_even_with_no_central_exposures(f, n):
    m = converted(flux_r=f, flux_ivar_r=.1, nobs_r=n)
    assert m.flux_r == pytest.approx(f / .8) and m.r_proxy == ""


@pytest.mark.parametrize("unavailable", [
    {"mw_transmission_i": 0.}, {"mw_transmission_i": 2.}, {"mw_transmission_i": np.nan},
    {"flux_i": np.inf}, {"flux_i": -3.}, {"flux_ivar_i": np.inf}, {"flux_ivar_i": 0.},
    {"flux_ivar_i": np.nan}, {"nobs_i": 0}, {"flux_i": 1., "flux_ivar_i": 1.},
])
def test_bad_or_noisy_i_does_not_displace_higher_quality_g_z(unavailable):
    m = converted(**unavailable)
    assert m.r_proxy == "gz"
    assert m.flux_r == pytest.approx(10. ** .45 * (18. / .8) ** .55 * 10 ** .016)


@pytest.mark.parametrize("band,scale", [("g", 1.6), ("i", .8), ("z", .5)])
def test_one_good_band_only(band, scale):
    t = row()
    missing = {f"flux_ivar_{b}": 0. for b in "giz" if b != band}
    m = converted(**missing)
    assert m.r_proxy == band
    assert m.flux_r == pytest.approx(t["flux_" + band] * scale / .8)


def test_ivar_without_flux_is_not_a_measurement():
    t = row()
    for b in "iz":
        del t["flux_" + b]
    out = hosts.candidates_from_tractor(pd.DataFrame([t])).iloc[0]
    assert out.r_proxy == "g" and out.flux_r == pytest.approx(16.)


def test_no_valid_proxy_or_inverse_variance():
    t = row(flux_i=-10., flux_z=0., flux_g=np.nan)
    m = converted(**t)
    assert not np.isfinite(m.flux_r) and m.r_proxy == ""
    t = {k: v for k, v in row().items() if "ivar" not in k}
    m = hosts.candidates_from_tractor(pd.DataFrame([t])).iloc[0]
    assert m.flux_r == 0. and m.r_proxy == ""


def test_a_low_signal_fluctuation_alone_does_not_make_a_bright_proxy():
    c = converted(flux_g=2., flux_ivar_g=1., nobs_i=0, flux_z=100., flux_ivar_z=.0001)
    assert np.isnan(c.flux_r) and c.r_proxy == ""


def test_sparse_inputs_are_explicit_and_unchanged():
    t = pd.DataFrame([row(type="DUP"), row(), row(flux_r=-9., flux_ivar_r=1., ls_id=ID + 1)], index=[3, 5, 8])
    t["flux_ivar_r"] = pd.array([1., pd.NA, 1.], dtype="Float64")
    t["nobs_i"] = pd.array([2, 1, pd.NA], dtype="Int64")
    before = t.copy(deep=True)
    with np.errstate(all="raise"):
        c = hosts.candidates_from_tractor(t)
    pd.testing.assert_frame_equal(t, before)
    assert c.source_id.tolist() == [ID, ID + 1]
    assert c.r_proxy.tolist() == ["gi", ""]
    assert hosts.candidates_from_tractor(t.iloc[:1]).empty


def test_no_inferred_colour_or_released_flux_in_decision_or_dossier(monkeypatch):
    t = pd.DataFrame([row()])
    d = query.decide_tables(147., 2., .06, {"ls": t})
    assert d.host is not None and np.isnan(d.logm_proxy)
    assert d.host.r_proxy == d.row()["host_r_proxy"] == "gi"
    assert hosts.candidate_table(d).iloc[0].r_proxy == "gi"
    assert d.host.flux_r > 0 and t.flux_r.iloc[0] == 0.
    m = hostsed.tractor_measurements(t.iloc[0], bands=["r"])
    assert len(m) == 1 and m[0].status == "no_data"
    monkeypatch.setattr(query, "find_host", lambda *a, **k: (d, {}, {"ls": t}))
    info = dossier.Dossier("SYNTHETIC")
    dossier._host(info, 147., 2., .06, .001, None, False)
    assert info.get("host_r_proxy") == "gi" and info.get("host_p_chance", None) is None


def test_flag_on_alternative_does_not_invalidate_a_measured_primary():
    t = pd.DataFrame([row(flux_r=30., nobs_r=2, flux_ivar_r=4.), row(ra=147. + 2. / 3600., ls_id=ID + 1)])
    d = query.decide_tables(147., 2., .06, {"ls": t})
    assert np.isfinite(d.logm_proxy) and d.row()["host_r_proxy"] == ""
    assert d.row()["alt_r_proxy"] == json.loads(d.row()["others"])[0]["r_proxy"] == "gi"
    x = hosts.candidate_table(pd.DataFrame([d.row()]))
    assert x[x.kind.eq("other")].r_proxy.to_list() == ["gi"]
    assert x.iloc[0].r_proxy == ""


def test_proxy_column_roundtrips_empty_and_mixed_csv():
    rows = [query.decide_tables(147., 2., .06, {"ls": pd.DataFrame([r])}).row()
            for r in (row(flux_r=9., nobs_r=2, flux_ivar_r=1.), row())]
    for subset in [rows[:1], rows]:
        raw = pd.DataFrame(subset)
        parsed = pd.read_csv(io.StringIO(raw.to_csv(index=False)), dtype={"host_source_id": "string"})
        output = hosts.candidate_table(parsed)
        pd.testing.assert_frame_equal(hosts.candidate_table(raw), output, check_dtype=False)
        assert output[output.kind.eq("named")].r_proxy.to_list() == ["", "gi"][:len(subset)]
        assert output[output.kind.eq("unseen")].r_proxy.isna().all()

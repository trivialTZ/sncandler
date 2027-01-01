"""Native 2MASS XSC classification, fallback geometry and photometry."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H, hostsed as S, query as Q


def entry(**values):
    x = dict(ra=42., dec=0., designation="02480000+0000000", k_m_k20fe=12.,
             j_m_k20fe=13., j_r_eff=3., r_k20fe=12., sup_ba=.4, sup_phi=60., cc_flg="0", vc=-1)
    x.update(values)
    return x


def total(cc="0", vc=-1):
    return {"cc": cc, "vc": vc, "J.ext": 12., "H.ext": 11.2, "K.ext": 11.,
            "e_J.ext": .2, "e_H.ext": .1, "e_K.ext": .1}


@pytest.mark.parametrize(("cc", "vc"), [("z", 1), (" z ", -2), ("a", -1), ("a", 2), ("0", 2),
                                        ("0", " 2 "), (b"z", -2)])
def test_fragment_or_nonextended_never_votes_or_contributes_mass(cc, vc):
    a = pd.DataFrame([entry(cc_flg=cc, vc=vc)])
    assert H.candidates_from_xsc(a).empty
    m = S.twomass_measurements(total(cc, vc))
    assert len(m) == 3 and all(v.status == "rejected" and v.flags["why"] for v in m)


@pytest.mark.parametrize(("cc", "vc"), [("Z", 1), (" Z ", -2), (0, -1), ("0", 1), (b"Z", "1"),
                                        (pd.NA, pd.NA), ("0", -2)])
def test_large_galaxies_are_not_fragments(cc, vc):
    a = H.candidates_from_xsc(pd.DataFrame([entry(cc_flg=cc, vc=vc)]))
    assert len(a) == 1
    assert a.flux_r.iat[0] == pytest.approx(10.**(.4 * (22.5 - 14.7)))
    assert a.r_proxy.iat[0] == "2mass_ks"
    assert all(v.status == "ok" for v in S.twomass_measurements(total(cc, vc)))


def test_old_cutout_without_flags_retains_the_valid_galaxy():
    x = pd.DataFrame([entry(k_m_k20fe=0., j_r_eff=0., r_k20fe=0., sup_ba=0., sup_phi=0.),
                      entry(ra=41., k_m_k20fe=13.)]).drop(columns=["vc", "cc_flg"])
    x.index = [7, 7]
    y = H.candidates_from_xsc(x)
    assert y.ra.to_list() == [41.]
    assert y.index.tolist() == [0]
    assert y.r_proxy.iat[0] == "2mass_ks"
    assert "r_proxy" not in x


@pytest.mark.parametrize("q,pa", [(0., 0.), (0., 30.), (.5, np.nan), (.2, np.inf), (1.5, 23.), (pd.NA, -40.)])
def test_incomplete_xsc_ellipses_are_circular(q, pa):
    a = H.candidates_from_xsc(pd.DataFrame([entry(sup_ba=q, sup_phi=pa)]))
    assert a.q.iat[0] == 1. and np.isfinite(a.pa.iat[0])


@pytest.mark.parametrize("pa", [-89, 90, 117])
def test_xsc_preserves_real_nonround_angles(pa):
    a = H.candidates_from_xsc(pd.DataFrame([entry(sup_ba=.55, sup_phi=pa, cc_flg="Z")]))
    assert a.q.iat[0] == .55 and np.degrees(a.pa.iat[0]) == pytest.approx(pa)


@pytest.mark.parametrize("mag", [0., -99., 99., 999., np.inf, -np.inf, np.nan, pd.NA])
def test_xsc_unmeasured_k_is_not_a_bright_optical_source(mag):
    x = pd.DataFrame([entry(k_m_k20fe=mag)])
    with np.errstate(all="raise"):
        y = H.candidates_from_xsc(x)
    assert len(y) == 1 and pd.isna(y.flux_r.iat[0]) and y.r_proxy.iat[0] == ""
    m = S.twomass_measurements(dict(total(), **{"J.ext": mag}))
    assert m[0].status == "no_data" and all(v.status == "ok" for v in m[1:])


def test_nullable_sizes_and_swapped_fallbacks():
    x = pd.DataFrame([entry(j_r_eff=np.inf, r_k20fe=8.), entry(j_r_eff=np.nan, r_k20fe=-99.),
                      entry(j_r_eff=-99., r_k20fe=0.), entry(j_r_eff=pd.NA, r_k20fe=pd.NA)])
    c = H.candidates_from_xsc(x)
    assert c.a.tolist() == [4., 2., 2., 2.]
    assert c.a.equals(c.r_half)


def solve(t, down=()):
    return Q.decide_tables(42., 0., .1, dict(ls=None, ps1=None, xsc=t, down=down))


def test_only_rejected_never_becomes_a_host_or_an_empty_catalogue_crash():
    t = pd.DataFrame([entry(cc_flg="z")])
    d = solve(t, ("ls",))
    assert d.host is None and d.status == "incomplete"
    assert not np.isfinite(d.p_none)
    assert solve(t).host is None


def test_rejected_nearest_leaves_large_galaxy_and_proxy():
    d = solve(pd.DataFrame([entry(cc_flg="z"), entry(cc_flg="Z", ra=42.0001)]))
    assert d.host is not None and d.host.ra == pytest.approx(42.0001, abs=1e-9)
    assert d.host.r_proxy == d.row()["host_r_proxy"] == "2mass_ks"


def test_archive_keeps_native_case_and_both_quality_flags(monkeypatch):
    def fetch(url, params, check, **kw):
        sql = params["QUERY"].lower()
        top = sql.split("select", 1)[1].split("from", 1)[0]
        assert "cc_flg" in top and "vc" in top
        a = pd.DataFrame([entry(cc_flg="z"), entry(cc_flg="Z", ra=42.0001, designation="02480002+0000000")])
        body = a.to_csv(index=False).encode()
        assert not check(body)
        return body
    monkeypatch.setattr(Q, "fetch", fetch)
    raw = Q.twomass_xsc(42., 0.)
    assert list(raw.cc_flg) == ["z", "Z"]
    assert list(H.candidates_from_xsc(raw).ra) == [42.0001]


def test_wide_cutout_reprojects_xsc_to_its_original_floor(monkeypatch):
    z = .2
    assert Q.radii(z)["images"] < 120.
    raw = pd.DataFrame([entry(ra=42. + i / 3600.) for i in (80., 120., 125.)])
    counts = []
    original = H.candidates_from_xsc
    def spy(t):
        counts.append(len(t))
        return original(t)
    monkeypatch.setattr(H, "candidates_from_xsc", spy)
    Q.decide_tables(42., 0., z, dict(ls=None, ps1=None, xsc=raw, radii=Q.radii(.001)))
    assert counts == [2]
    assert len(raw) == 3

def disable_tap(*args, **kwargs):
    raise Q.SourceDown("no XSC TAP response")


def standby():
    return pd.DataFrame(dict(ra=[359.999, .001, .003, .2], dec=4*[0.],
                             **{"2MASX": ["23595976+0000000", "00000024+0000000", "00000072+0000000", "00004800+0000000"],
                                "r.K20e": 4*[12.], "Sb/a": 4*[.4], "Spa": [60., 90., 117., 0.],
                                "Jr.eff": 4*[3.], "K.K20e": 4*[12.], "J.K20e": 4*[13.],
                                "cc": ["z", "Z", "0", "0"], "vc": [1, 1, 2, -1]}))


def test_independent_xsc_archive_and_wrap(monkeypatch):
    monkeypatch.setattr(Q, "tap", disable_tap)
    def viz(table, ra, dec, radius, columns, **kw):
        assert table == "VII/233/xsc" and (ra, dec, radius) == (0., 0., 30.)
        assert {"2MASX", "cc"} <= set(kw["id_columns"])
        assert {"cc", "vc", "Sb/a", "Jr.eff"} <= set(columns)
        return standby()
    monkeypatch.setattr(Q, "vizier", viz)
    t = Q.twomass_xsc(0., 0., 30.)
    assert len(t) == 3
    assert set(t.columns) == set(entry()) | {"sep"}
    assert set(t.cc_flg) == {"Z", "z", "0"}
    assert t.sep.is_monotonic_increasing
    y = H.candidates_from_xsc(t)
    assert len(y) == 1 and y.ra.iat[0] == .001 and np.degrees(y.pa.iat[0]) == pytest.approx(90.)


@pytest.mark.parametrize("omit", ["cc", "vc", "2MASX", "Sb/a", "Jr.eff"])
def test_no_incomplete_fallback_table(monkeypatch, omit):
    monkeypatch.setattr(Q, "tap", disable_tap)
    monkeypatch.setattr(Q, "vizier", lambda *args, **kw: standby().drop(columns=[omit]))
    with pytest.raises(Q.SourceDown, match="VizieR"):
        Q.twomass_xsc(0., 0.)


@pytest.mark.parametrize("invalid", ["repeated", "blank", "invalid_ra", "cut"])
def test_never_use_ambiguous_or_truncated_fallback(monkeypatch, invalid):
    monkeypatch.setattr(Q, "tap", disable_tap)
    def viz(*args, **kw):
        v = standby()
        if invalid == "cut":
            return pd.concat([v] * 500, ignore_index=True)
        if invalid == "blank":
            v.loc[0, "2MASX"] = "  "
        if invalid == "repeated":
            v.loc[1, "2MASX"] = v.loc[0, "2MASX"]
        if invalid == "invalid_ra":
            v.loc[0, "ra"] = np.nan
        return v
    monkeypatch.setattr(Q, "vizier", viz)
    with pytest.raises(Q.SourceDown, match="VizieR"):
        Q.twomass_xsc(0., 0.)


def test_unavailable_and_empty_cannot_be_confused(monkeypatch):
    monkeypatch.setattr(Q, "tap", disable_tap)
    monkeypatch.setattr(Q, "vizier", lambda *args, **kw: pd.DataFrame())
    t = Q.twomass_xsc(42., 0.)
    assert t.empty and set(t) == set(entry()) | {"sep"}
    monkeypatch.setattr(Q, "vizier", disable_tap)
    with pytest.raises(Q.SourceDown):
        Q.twomass_xsc(42., 0.)


def test_xsc_structured_sed_input():
    row = np.array([(12., .2)], dtype=[("J.ext", "f8"), ("e_J.ext", "f8")])[0]
    assert S.twomass_measurements(row)[0].status == "ok"

def test_native_fits_totals_match_vizier_extrapolation_and_official_flags():
    v = total("Z", 1)
    x = {"CC_FLG": b"Z", "VC": 1, "K_M_K20FE": 15.5}
    for band in "JHK":
        x[band + "_M_EXT"] = v[band + ".ext"]
        x[band + "_MSIG_EXT"] = v["e_" + band + ".ext"]
    for raw, cat in zip(S.twomass_measurements(x), S.twomass_measurements(v)):
        assert raw.status == cat.status == "ok"
        assert raw.flux == cat.flux and raw.err == cat.err
        assert raw.ab_offset == cat.ab_offset
    x["CC_FLG"] = b"z"
    assert all(m.status == "rejected" for m in S.twomass_measurements(x))


def test_mixed_xsc_keys_never_splice_measurements():
    v = {"J.ext": 12., "J_MSIG_EXT": .3, "H_M_EXT": 4.5, "e_H.ext": .2, "K_M_K20FE": 13., "K_MSIG_K20FE": .1}
    assert all(m.status == "no_data" for m in S.twomass_measurements(v))

def test_fits_frame_keeps_exact_text_designations_after_filtering():
    x = pd.DataFrame([entry(cc_flg=b"z"), entry(cc_flg=b"Z", designation=b"00000024+0000000 ")])
    x = x.rename(columns={"dec": "decl"}).rename(columns=str.upper)
    c = H.candidates_from_xsc(x)
    assert len(c) == 1 and c.designation.iat[0] == "00000024+0000000"
    assert c.source_id.isna().all()
    assert c.dec.iat[0] == 0.
    assert "DECL" in x and len(x) == 2


def test_folded_duplicate_xsc_columns_fail_instead_of_picking_one():
    x = pd.DataFrame([entry(), entry(ra=43.)])
    with pytest.raises(ValueError, match="2MASS"):
        H.candidates_from_xsc(x.assign(CC_FLG=["z", "Z"]))

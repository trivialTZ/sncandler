"""Was the sky at the transient really searched?  Archive failures, cut lists, gaps and search circles.  All archives and scenes are SYNTHETIC."""
import io

import numpy as np
import pandas as pd
import pytest

from sncandler import bigphot, hosts as H, hostsed, query as Q, sky

A, RA, DEC = 1 / 3600.0, 150.0, 0.0
SPEC = pd.DataFrame(columns=["ra", "dec", "z", "z_err"])


def src(x, y, flux, size, k, kind="EXP", **kw):
    """One Legacy Surveys row x, y arcsec from the transient."""
    return dict(dict(ra=RA + x * A, dec=DEC + y * A, type=kind, ref_cat="", shape_r=size, shape_e1=0.0, shape_e2=0.0, sersic=1.0, flux_g=.6 * flux,
                     flux_r=flux, flux_z=1.5 * flux, mw_transmission_g=1.0, mw_transmission_r=1.0, mw_transmission_z=1.0, galdepth_r=900.0,
                     release=9010, brickid=1, objid=k, ls_id=k), **kw)


def ls_table(*rows):
    return pd.DataFrame(rows).astype({"ls_id": "Int64"})


def ps1(x, y, mag, kron=6.0):
    return dict(ra=RA + x * A, dec=DEC + y * A, KronMag=mag, KronRad=kron, is_star=False)


@pytest.fixture
def archives(monkeypatch):
    """archives(sky_table, sga=, leda=, ps1=, fail=): every client answers from these tables; `fail` holds the (rounded) offsets in arcsec
    around which the Legacy Surveys do not answer.  Returns the list of (offset, radius) asked of them."""
    def use(table, sga=None, leda=None, ps=None, fail=()):
        asked = []

        def legacy(ra, dec, radius=60.0, layers=(), photo_z=False):
            asked.append((round((ra - RA) / A), radius))
            if asked[-1][0] in fail:
                raise Q.SourceDown("www.legacysurvey.org: timed out")
            return Q._cone(table, ra, dec, radius)
        monkeypatch.setattr(Q, "legacy_surveys", legacy)
        monkeypatch.setattr(Q, "panstarrs", lambda *a: pd.DataFrame() if ps is None else ps)
        monkeypatch.setattr(Q, "galaxy_atlas", lambda *a: sga)
        monkeypatch.setattr(Q, "nearby_galaxies", lambda *a: pd.DataFrame() if leda is None else leda)
        for f in ("sdss_redshifts", "desi_redshifts", "ned_redshifts", "vizier_redshifts"):
            monkeypatch.setattr(Q, f, lambda *a: SPEC)
        for f in ("gaia", "nsc", "twomass_xsc"):
            monkeypatch.setattr(Q, f, lambda *a, f=f: asked.append(f) or pd.DataFrame())
        return asked
    return use


def big(name, x, a, z):
    return dict(name=name, galaxy=name, ra=RA + x * A, dec=DEC, a_arcsec=a, q=1.0, pa_deg=0.0, z=z, z_kind="spec", z_src="GLADE+")


# ---- a request that failed is not an empty sky
def test_a_failed_fetch_of_a_big_galaxys_centre_is_reported_and_not_trusted(archives, tmp_path):
    # a spiral of 80" radius with its centre 70" away, outside the 60" circle; one of its knots lies 3" from the transient
    field = ls_table(src(3, 0, 150, 1.5, 1), src(-40, 30, 20, 1, 3), src(70, 0, 2e4, 36, 2))
    atlas = pd.DataFrame([big("BIG", 70, 80.0, .035)])
    t = pd.DataFrame(dict(name=["SYN"], ra=[RA], dec=[DEC], z=[.035]))
    archives(field, atlas)
    good = Q.find_hosts(t, tmp_path / "a.csv", verbose=False).iloc[0]
    assert abs(good.sep_arcsec - 70) < 1 and good.down == ""
    archives(field, atlas, fail=(70,))
    lost = Q.find_hosts(t, tmp_path / "b.csv", verbose=False).iloc[0]
    assert lost.down == "ls_centre" and "timed out" in lost.problems
    assert lost.host_class == "doubtful" and "centre_not_fetched" in lost.review_flags and pd.isna(lost.p_host)
    archives(field, atlas)
    again = Q.find_hosts(t, tmp_path / "b.csv", verbose=False).iloc[0]                 # the archive is back: asked again
    assert abs(again.sep_arcsec - 70) < 1 and again.host_class == good.host_class


def test_a_failed_main_cone_also_leaves_the_big_galaxy_centre_unchecked(archives):
    field = ls_table(src(70, 0, 2e4, 36, 2))
    atlas = pd.DataFrame([big("BIG", 70, 80.0, .035)])
    archives(field, atlas, ps=pd.DataFrame([ps1(0, 0, 18.)]), fail=(0,))
    d, bad, _ = Q.find_host(RA, DEC, .035)
    assert "ls" in bad and "centre_not_fetched" in d.review_flags
    assert d.klass == "doubtful" and np.isnan(d.p_host)


def test_the_centre_of_a_second_big_galaxy_is_fetched_too(archives):
    # EAST is nearer in its own radii and comes first; its rows at 300" say nothing about the sky 240" to the west
    field = ls_table(src(8, 5, 20, 2, 1), src(300, 0, 2e5, 60, 2, "SER"), src(-240, 0, 1.5e5, 50, 3, "SER"))
    asked = archives(field, leda=pd.DataFrame([big("EAST", 300, 250.0, .005), big("WEST", -240, 170.0, .005)]))
    T, bad = Q.gather(RA, DEC, .005)
    assert [x for x, _ in asked] == [0, 300, -240] and not bad
    assert set(T["ls"].ls_id) == {1, 2, 3}
    d = Q.decide_tables(RA, DEC, .005, T)
    assert d.runner_up.name == "WEST" and d.runner_up.flux_r == 1.5e5 and np.isfinite(d.runner_up_light_share)


def test_a_centre_inside_the_wider_circle_of_another_redshift_is_kept(archives):
    # at z .015 the images reach 120" and hold the centre at 80"; at z .05 they reach 60", and a search there would fetch the centre
    field = ls_table(src(3, 0, 150, 1.5, 1), src(80, 0, 2e4, 36, 2))
    archives(field, pd.DataFrame([big("BIG", 80, 90.0, .05)]))
    both, _ = Q.gather(RA, DEC, .05, z_also=(.015,))
    alone, _ = Q.gather(RA, DEC, .05)
    d, e = Q.decide_tables(RA, DEC, .05, both), Q.decide_tables(RA, DEC, .05, alone)
    assert e.host.flux_r == 2e4
    assert (d.host.flux_r, d.klass) == (e.host.flux_r, e.klass)


def test_noirlab_release_keys_are_distinct_and_exact():
    # Scalar checks against NOIRLab TAP ls_dr{9,10,11}.photo_z. No external queries in tests.
    t = pd.DataFrame([(9011, 639242, 23), (10000, 318856, 55), (11010, 318856, 53)],
                     columns=["release","brickid","objid"])
    assert H._tractor_ids(t).tolist() == [9907741171253271, 10995450622509111, 48423829466251317]
    for release,bits in ((9011,16),(10000,20),(10002,20),(11010,22)):
        row = t.iloc[:1].assign(release=release, objid=(1 << bits) - 1)
        assert H._tractor_ids(row)[0] % (1 << bits) == (1 << bits) - 1
        with pytest.raises(ValueError):
            H._tractor_ids(row.assign(objid=1 << bits))


def test_ls_reference_redshift_can_be_photometric():
    # COSMOS2015 (Laigle+16) is a photo-z catalogue. DESI-COSMOS is spectroscopy.
    t = pd.DataFrame([src(i,0,10,1,i,z_spec=.25,survey=survey,z_phot_l95=.1,z_phot_u95=.4,z_phot_median=.26)
                      for i,survey in enumerate(["COSMOS2015"," cosmos2015 ",b"COSMOS2015 ", "DESI-COSMOS","SDSS"])])
    g = H.candidates_from_tractor(t)
    assert g.zspec.isna().tolist() == [True,True,True,False,False]
    assert g.zspec_src.iloc[3] == "LS:DESI-COSMOS" and g.zspec.iloc[4] == .25
    assert g.zphot.eq(.26).all()


def test_dr11_uses_the_catalogue_ids_in_host_decisions():
    """SYNTHETIC rows include adjacent identifiers above the precision of a double."""
    t = pd.DataFrame([src(1, 0, 30, 1., k, release=release, brickid=345678)
                      for k,release in ((1, 10000), (1, 11010), (2, 11010), (80000, 11011))]).drop(columns="ls_id")
    ids = [(10000 << 40) | (345678 << 20) | 1] + [(rel << 42) | (345678 << 22) | n for rel,n in [(11010,1),(11010,2),(11011,80000)]]
    for table in (t, t.assign(ls_id_dr11=pd.array([pd.NA, *ids[1:]], dtype="Int64"))):
        cand = H.candidates_from_tractor(table)
        assert cand.source_id.tolist() == ids and str(cand.source_id.dtype) == "Int64"
    bad = t.iloc[1:2].assign(ls_id_dr11=ids[2])
    with pytest.raises(ValueError, match="ls_id_dr11"):
        H.candidates_from_tractor(bad)


def test_dr11_photo_z_uses_the_right_release_per_row(monkeypatch):
    from astropy.table import Table
    rows = ls_table(src(1, 0, 100, 2.5, 1, release=11010),
                    src(2, 0, 70, 1., 2, release=10000), src(3, 0, 80, 1.5, 3, release=9011)).drop(columns="ls_id")
    buf = io.BytesIO()
    Table.from_pandas(rows).write(buf, format="fits")
    monkeypatch.setattr(Q, "fetch", lambda *a, **kw: buf.getvalue())
    ids = [(11010 << 42) | (1 << 22) | 1, (10000 << 40) | (1 << 20) | 2, (9011 << 40) | (1 << 16) | 3]
    def redshifts(service, statement, have, **kw):
        i = next(i for i,v in enumerate(("ls_dr11", "ls_dr10", "ls_dr9")) if v + ".photo_z" in statement)
        key = "ls_id_dr11" if i==0 else "ls_id"
        assert f"WHERE {key} IN ({ids[i]})" in statement
        assert have[0] == key
        if i==1:
            raise Q.SourceDown("SYNTHETIC DR10 outage")
        return pd.DataFrame({key: [ids[i]], "release": [rows.release[i]], "brickid": [1], "objid": [i+1],
                             "z_phot_median": [.2+i*.1], "z_spec": [-99.0], "survey": ["SYNTHETIC"]})
    monkeypatch.setattr(Q, "tap", redshifts)
    with pytest.warns(UserWarning, match="no photo-z"):
        out = Q.legacy_surveys(RA, DEC, photo_z=True, layers=("ls-dr11",))
    assert out.ls_id.tolist() == ids
    np.testing.assert_allclose(out.z_phot_median, [.2,np.nan,.4], equal_nan=True)
    assert len(out.attrs["down"]) == 1


def test_photo_z_does_not_duplicate_or_round_profiles(monkeypatch):
    from astropy.table import Table
    rows = ls_table(src(1, 0, 100, 2.5, 1, release=10000)).drop(columns="ls_id")
    buf = io.BytesIO()
    Table.from_pandas(rows).write(buf, format="fits")
    monkeypatch.setattr(Q, "fetch", lambda *a, **kw: buf.getvalue())
    key = (10000 << 40) | (1 << 20) | 1
    for ids in ([key, key], [float(key)]):
        monkeypatch.setattr(Q, "tap", lambda *args, **kw: pd.DataFrame(dict(ls_id=ids, z_phot_median=.3)))
        with pytest.warns(UserWarning, match="no photo-z"):
            out = Q.legacy_surveys(RA, DEC, photo_z=True)
        assert out.ls_id.tolist() == [key] and out.attrs["down"]
        assert "z_phot_median" not in out or out.z_phot_median.isna().all()


def test_reject_a_photo_z_with_the_requested_id_but_a_different_profile(monkeypatch):
    t = pd.DataFrame([src(1,0,100,2.,7,release=10000)]).drop(columns="ls_id")
    t["ls_id"] = H._tractor_ids(t)
    answer = t[["ls_id","release","brickid","objid"]].assign(objid=8,z_phot_median=.1)
    monkeypatch.setattr(Q, "tap", lambda *args, **kw: answer)
    with pytest.warns(UserWarning,match="no photo-z"):
        out = Q._legacy_photo_z(t)
    assert "z_phot_median" not in out and out.attrs["down"]


def test_a_failed_photo_z_is_an_outage_of_the_row(monkeypatch, tmp_path):
    from astropy.table import Table
    rows = ls_table(src(5, 0, 100, 2.5, 1), src(-6, 0, 80, 2.8, 2)).drop(columns="ls_id").assign(brick_primary=True)
    buf = io.BytesIO()
    Table.from_pandas(rows).write(buf, format="fits")
    ids = [(9010 << 40) | (1 << 16) | k for k in (1, 2)]
    photo = pd.DataFrame(dict(ls_id=ids, release=9010, brickid=1, objid=[1,2], z_phot_l95=[.35, .01],
                              z_phot_median=[.45, .06], z_phot_u95=[.55, .12], z_spec=-99.0, survey=""))
    up = []

    def fetch(url, params=None, check=None, **kw):
        if "legacysurvey" in url:
            return buf.getvalue()
        if up:
            return photo.to_csv(index=False).encode()
        raise Q.SourceDown("datalab.noirlab.edu: timed out")
    monkeypatch.setattr(Q, "fetch", fetch)
    for f in ("panstarrs", "galaxy_atlas", "sdss_redshifts", "desi_redshifts", "ned_redshifts", "vizier_redshifts"):
        monkeypatch.setattr(Q, f, lambda *a: SPEC)
    t = pd.DataFrame(dict(name=["SYN"], ra=[RA], dec=[DEC], z=[.05]))
    with pytest.warns(UserWarning, match="no photo-z"):
        r = Q.find_hosts(t, tmp_path / "h.csv", verbose=False).iloc[0]
    assert r.down == "photo_z" and r.host_ra > RA
    up.append(True)
    r = Q.find_hosts(t, tmp_path / "h.csv", verbose=False).iloc[0]                    # asked again: the background galaxy is excluded
    assert r.down == "" and r.host_ra < RA


@pytest.mark.parametrize("text", ["operation timed out", "Service temporarily unavailable", "Rate limit exceeded, retry later",
                                  "ERROR: current transaction is aborted\nra", "too many parallel requests, wait"])
def test_an_error_text_is_not_a_table(monkeypatch, tmp_path, text):
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda h: None)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    monkeypatch.setattr(Q, "_down", {})
    monkeypatch.setattr(Q, "_read", lambda url, timeout: text.encode())
    for f in (Q.desi_redshifts, Q.nsc):
        with pytest.raises(Q.SourceDown):
            f(RA, DEC, 60.0)
    assert not list(tmp_path.glob("*/*.csv"))


def test_csv_check_takes_real_headers():
    check = Q._csv_check("ra")
    assert check(b"ra,dec,z\n1,2,3\n") == "" and check(b'\n"RA","DEC"\n') == ""
    assert check(b"mean_fiber_ra,dec\n") != "" and check(b"") != ""


def test_an_sdss_error_table_is_neither_cached_nor_reported_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda h: None)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    monkeypatch.setattr(Q, "_down", {})
    monkeypatch.setattr(Q, "_read", lambda *args: b"#Table1\nError\nSYNTHETIC service failure\n")
    with pytest.raises(Q.SourceDown):
        Q.sdss_redshifts(RA, DEC)
    assert not list(tmp_path.glob("*/*.csv"))
    monkeypatch.setattr(Q, "_read", lambda *args: b"#Table1\nra,dec,z,z_err,class\n")
    assert Q.sdss_redshifts(RA, DEC).empty


def test_vizier_error_inside_a_table_block_is_an_outage(monkeypatch, tmp_path):
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda h: None)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    monkeypatch.setattr(Q, "_down", {})
    failed = b"# VizieR\n#Table SYNTHETIC\n#ERROR: database not currently reachable\n"
    monkeypatch.setattr(Q, "_read", lambda *args: failed)
    with pytest.raises(Q.SourceDown):
        Q.vizier("SYNTHETIC", RA, DEC, 60.)
    assert not list(tmp_path.glob("*/*.tsv"))


def test_a_redshift_table_without_redshifts_is_an_outage(monkeypatch, tmp_path):
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda h: None)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    monkeypatch.setattr(Q, "_down", {})
    monkeypatch.setattr(Q, "_read", lambda *args: b"ra,dec\n150,0\n")
    with pytest.raises(Q.SourceDown):
        Q.desi_redshifts(RA, DEC)
    assert not list(tmp_path.glob("*/*.csv"))


def test_replaying_an_archive_outage_never_creates_an_empty_sky(archives):
    archives(ls_table(src(80, 0, 1., 1., 1)), fail=(0,))
    t, bad = Q.gather(RA, DEC, .05)
    assert "ls" in bad
    for d in (Q.decide_tables(RA, DEC, .05, t, z_err=.001), Q.decide_tables(RA, DEC, .05, t, bad)):
        assert d.status == d.klass == "incomplete" and np.isnan(d.p_none)
        assert "ls" in d.row()["reasons"]


def test_replay_preserves_the_transients_redshift_precision(archives, monkeypatch):
    archives(ls_table(src(0, 0, 100., 2., 1)))
    monkeypatch.setattr(Q, "desi_redshifts", lambda *a: pd.DataFrame([dict(ra=RA, dec=DEC, z=.064)]))
    d, bad, t = Q.find_host(RA, DEC, .054, z_err=.0001)
    assert not bad and d.host.zspec_state == "inconsistent"
    for replay in (Q.decide_tables(RA, DEC, .054, t), Q.decide_tables(RA, DEC, .054, t, bad)):
        assert replay.host.zspec_state == d.host.zspec_state and replay.klass == d.klass
    assert Q.decide_tables(RA, DEC, .054, t, z_err=.005).host.zspec_state == "consistent"


def test_ps1_object_identifiers_remain_exact_with_missing_rows(monkeypatch):
    raw = (b"objID,raStack,decStack,primaryDetection,rKronMag,rKronRad,rPSFMag\n"
           b"101234567890123457,150,0,1,18,4,19\n,150.001,0,1,20,4,21\n")
    monkeypatch.setattr(Q, "fetch", lambda *a, **kw: raw)
    t = Q.panstarrs(150., 0.)
    d = Q.decide_tables(150., 0., .04, {"ps1": t})
    assert str(d.row()["host_source_id"]) == "101234567890123457"
    with pytest.raises(ValueError, match="objID"):
        H.candidates_from_ps1(t.assign(objID=t.objID.astype(float)))


def test_invalid_position_does_not_query_or_claim_a_missing_host(archives, tmp_path):
    asked = archives(ls_table(src(4, 0, 100., 2., 1)))
    table = [dict(name="SYNTHETIC", ra=RA, dec=91., z=.05)]
    t = Q.find_hosts(table, tmp_path / "bad.csv", verbose=False)
    assert t.status.iat[0] == "error" and "dec" in t.problems.iat[0] and not asked
    with pytest.raises(ValueError, match="dec"):
        Q.decide_tables(RA, 91., .05, {})
    with pytest.raises(ValueError, match="ra"):
        H.decide(np.nan, 0., .05, [])


# ---- nothing is cut off without a word
def test_box_across_ra_zero_and_at_the_pole():
    def inside(ra, dec, radius, x, y):
        w = Q._where(ra, dec, radius).replace("ra BETWEEN", "x BETWEEN").replace("dec BETWEEN", "y BETWEEN").replace("ra ", "x ")
        import re
        w = re.sub(r"(\w) BETWEEN (\S+) AND ([^\s)]+)", r"((\1 >= \2) & (\1 <= \3))", w).replace(" AND ", " & ").replace(" OR ", ") | (")
        return eval(w, dict(x=x, y=y))                  # the text comes from _where above
    rng = np.random.default_rng(1)
    for ra, dec, radius in ((.0005, .5, 60.0), (-.5, .5, 60.0), (359.9995, -40.0, 60.0), (150.0, 20.0, 60.0), (10.0, 89.9, 60.0), (10.0, 89.995, 60.0), (200.0, -88.0, 1800.0)):
        v = sky.unit_vectors(ra, dec)[0]
        e = np.cross([0, 0, 1], v) / np.linalg.norm(np.cross([0, 0, 1], v))
        n, r, t = np.cross(v, e), .999 * radius * np.sqrt(rng.random(500)), 2 * np.pi * rng.random(500)
        p = v + np.radians(r * A)[:, None] * (np.cos(t)[:, None] * e + np.sin(t)[:, None] * n)
        p /= np.linalg.norm(p, axis=1)[:, None]
        x, y = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360, np.degrees(np.arcsin(p[:, 2]))
        assert inside(ra, dec, radius, x, y).all(), (ra, dec)
        assert abs(dec) > 89.9 or not inside(ra, dec, radius, np.array([(ra + 90) % 360]), np.array([dec])).any()
    assert Q._where(150.0, 60.0, 36.0) == "ra BETWEEN 149.980000 AND 150.020000 AND dec BETWEEN 59.990000 AND 60.010000"     # names of cached replies


def test_every_box_query_wraps(monkeypatch):
    seen = []

    def fetch(url, params=None, check=None, **kw):
        q = str(params.get("QUERY", params.get("cmd")) if isinstance(params, dict) else "")
        if q:
            seen.append(q)
        raise Q.SourceDown("SYNTHETIC")
    monkeypatch.setattr(Q, "fetch", fetch)
    for f in (Q.sdss_redshifts, Q.desi_redshifts, Q.gaia, Q.nsc, Q.twomass_xsc, Q.galaxy_atlas):
        with pytest.raises(Q.SourceDown):
            f(.001, 10.0, 60.0)
    assert len({q.split("FROM")[1].split()[0] for q in seen}) == 6
    assert all(" OR " in q and "BETWEEN -" not in q for q in seen)


def test_requests_carry_an_ra_between_0_and_360(monkeypatch):
    # Pan-STARRS answers an empty table to ra = -0.002, as if nothing were there
    def fetch(url, params=None, check=None, **kw):
        d = dict(params)
        seen.append(d.get("ra") or d.get("-c", "").split(" ")[0] or d.get("locstr", "").split(" ")[0] or d["QUERY"].split("CIRCLE('ICRS', ")[1].split(",")[0])
        raise Q.SourceDown("SYNTHETIC")
    monkeypatch.setattr(Q, "fetch", fetch)
    for ra, want in ((-.002, 359.998), (360.002, .002), (359.99999999, 0.0), (150.0000005, float(f"{150.0000005:.6f}"))):
        seen = []
        for f in (Q.panstarrs, Q.vizier_redshifts, Q.ned_redshifts, Q.irsa_ebv, Q.cutout, hostsed.ps1_kron, bigphot.s4g, bigphot.z0mgs):
            with pytest.raises(Q.SourceDown):
                f(ra, .5)
        assert len(seen) >= 8 and all(abs(float(x) - want) < 1e-5 and 0 <= float(x) < 360 for x in seen), (ra, seen)


def test_a_full_pan_starrs_page_is_asked_again(monkeypatch):
    pages = []

    def fetch(url, params=None, check=None, **kw):
        pages.append(params["pagesize"])
        n = min(params["pagesize"], 6000)
        t = pd.DataFrame(dict(objID=np.arange(n), raStack=RA + np.linspace(-50, 50, 6000)[:n] * A, decStack=DEC, primaryDetection=1, rKronMag=20.0,
                              rPSFMag=20.5, rKronRad=3.0))
        return t.to_csv(index=False).encode()
    monkeypatch.setattr(Q, "fetch", fetch)
    t = Q.panstarrs(RA, DEC, 60.0)
    assert len(t) == 6000 and pages == [5000, 50000]            # the rest of the field lay to the east
    monkeypatch.setattr(Q, "PS1_PAGES", (1000, 5000))
    with pytest.warns(UserWarning, match="list is cut"):
        Q.panstarrs(RA, DEC, 60.0)


def test_atlas_redshift_is_read_from_vizier(monkeypatch):
    raw = pd.DataFrame({"Name": ["A", "B"], "ra": [RA, RA + A], "dec": [DEC, DEC], "D26": [1.0, np.nan], "D25-LEDA": [.8, .5], "b/a": [.5, .6], "PA": [10.0, 20.0],
                        "z-LEDA": [.0373, np.nan]})
    monkeypatch.setattr(Q, "vizier", lambda *a, **k: raw)
    t = Q.galaxy_atlas(RA, DEC, 60.0)
    assert t.z.iat[0] == .0373 and np.isnan(t.z.iat[1])
    assert t.a_arcsec.tolist() == [30.0, 15.0]


def test_negative_isophotal_sizes_cannot_create_a_host(monkeypatch):
    raw = pd.DataFrame(dict(ra=[RA, RA+A], dec=DEC, D26=-1., D25=[-1., .5]))
    monkeypatch.setattr(Q, "vizier", lambda *a, **k: raw)
    t = Q.galaxy_atlas(RA, DEC, 60.)
    assert np.isnan(t.a_arcsec.iat[0]) and t.a_arcsec.iat[1] == 15.
    table = pd.DataFrame([big("SYNTHETIC", 1, -30., .01)])
    assert H.isophote_vote(RA, DEC, table) is None
    assert H.decide_nearby(RA, DEC, .01, [], big=table).host is None


# ---- gaps of the Legacy Surveys
def test_a_gap_hands_the_image_vote_to_pan_starrs(archives):
    host, edge = pd.DataFrame([ps1(0, 3, 16.0)]), src(55, 0, 10, 1, 1)
    alone = Q.decide_tables(RA, DEC, .05, dict(ps1=host))
    for row in (edge, src(20, 0, 10, 6, 1)):                     # one unrelated row at the edge of the footprint, near or far
        d = Q.decide_tables(RA, DEC, .05, dict(ls=ls_table(row), ps1=host))
        assert d.host is not None and d.host.catalog == "PS1" and abs(d.sep_arcsec - 3) < .01
        assert (d.klass, round(d.p_host, 6)) == (alone.klass, round(alone.p_host, 6))
        assert d.row()["image_catalog"] == "PS1:ls_gap" and "gap" in d.row()["reasons"]
    asked = archives(ls_table(edge), ps=host)
    Q.gather(RA, DEC, .05)
    assert "gaia" in asked and "nsc" not in asked                # stars must be marked where Pan-STARRS votes
    asked = archives(ls_table(edge))
    Q.gather(RA, DEC, .05)
    assert "nsc" in asked                                        # no Pan-STARRS either: the next catalogue is asked


def test_no_gap_where_the_survey_did_look(archives):
    def votes(ls, *ps):
        d = Q.decide_tables(RA, DEC, .05, dict(ls=ls_table(*ls), ps1=pd.DataFrame(ps)))
        return d.image_catalog
    assert votes([src(0, 3, 300, 2, 1)], ps1(0, 3, 16.3)) == "LS"
    assert votes([src(0, 3, 300, 0, 1, "PSF", ref_cat="T2"), src(30, 0, 10, 1, 2)], ps1(0, 3, 16.3)) == "LS"        # it is there: a star
    assert votes([src(30, 0, 2e4, 9, 1)], ps1(0, 3, 17.0)) == "LS"                                                 # a piece of the big galaxy
    assert votes([src(30, 0, 10, 1, 1)], ps1(0, 3, 21.5)) == "LS"                                                  # too faint to prove a gap
    assert votes([src(4, 3, 3e4, 0, 1, "PSF", ref_cat="T2"), src(30, 0, 10, 1, 2)], ps1(0, 3, 14.4, 15.0)) == "LS"    # glare of a bright star
    asked = archives(ls_table(src(0, 3, 300, 2, 1)), ps=pd.DataFrame([ps1(0, 3, 16.3)]))
    Q.gather(RA, DEC, .05)
    assert "gaia" not in asked


def test_a_sentinel_is_not_a_redshift(archives):
    T = dict(ls=ls_table(src(3, 0, 150, 1.5, 1)), sdss=pd.DataFrame(dict(ra=[RA + 3 * A], dec=[DEC], z=[.05])))
    want = Q.decide_tables(RA, DEC, np.nan, T)
    for z in (-9, -99.0, None):
        d = Q.decide_tables(RA, DEC, z, T)
        assert (d.klass, d.p_host, d.host.zspec_state, d.review_flags) == (want.klass, want.p_host, "no_transient_z", [])
    asked = archives(T["ls"], leda=pd.DataFrame([big("X", 10, 60.0, 0.0)]))
    Q.gather(RA, DEC, -9)
    assert asked == [(0, Q.radii(np.nan)["images"])]


# ---- how far a host may lie
def elliptical(d, extra=()):
    rows = [src(d, 0, 10 ** (.4 * 8), 15.0, 1, "DEV"), *extra]
    spec = pd.DataFrame(dict(ra=[RA + d * A], dec=[DEC], z=[.05], z_err=[1e-5]))
    return dict(ls=ls_table(*rows), sdss=spec)


def test_a_galaxy_that_reaches_the_transient_is_named_beyond_30_kpc():
    kpc = sky.COSMO.kpc_per_arcsec(.05)
    for d in (25, 32, 45, 55):                       # 24 to 54 kpc, 1.7 to 3.7 light radii; its spectrum has the transient's redshift
        h = Q.decide_tables(RA, DEC, .05, elliptical(d))
        assert h.klass == "firm" and abs(h.sep_kpc - d * kpc) < .01, d
    faint = src(-8, 0, 4, 1.5, 2)                    # and not a faint source nearer on the sky
    assert abs(Q.decide_tables(RA, DEC, .05, elliptical(45, [faint])).sep_arcsec - 45) < .01


def test_the_wide_circle_has_limits():
    def named(z, x, size, rules=H.NEARBY):
        c = H.candidates_from_tractor(ls_table(src(x, 0, 500, size, 1)))
        return H.dlr_vote(RA, DEC, c, z, rules=rules)[0] is not None
    assert named(.05, 45, 10) and not named(.05, 45, 8)          # 4.5 and 5.6 light radii
    assert not named(.05, 65, 20)                                # outside the images asked
    assert named(.3, 20, 6) and not named(.3, 25, 6)             # 89 and 111 kpc: rules.max_kpc
    assert not named(.05, 45, 10, H.RULES)                       # the original rule keeps its circle
    assert H.in_circle(np.array([5.0]), np.array([9.0]), .05, H.NEARBY).all()


def test_truncated_ps1_cannot_prove_no_host_and_fallback_survives_empty_profiles(archives):
    cut = pd.DataFrame([dict(ps1(0, 0, 18.), ps1_truncated=True)])
    asked = archives(pd.DataFrame(), ps=cut)
    d, bad, tables = Q.find_host(RA, DEC, .06)
    assert "ps1" in bad and "ps1" in tables["down"]
    assert d.host and "ps1_truncated" in d.review_flags and "gaia" in asked
    cut["KronRad"] = -999.
    asked = archives(pd.DataFrame(), ps=cut)
    d, bad, tables = Q.find_host(RA, DEC, .06)
    assert {"nsc", "twomass_xsc"} <= set(s for s in asked if isinstance(s, str))
    assert "ps1" in bad and d.status == "incomplete" and np.isnan(d.p_none)


def test_ls_duplicate_and_missing_ps1_size_do_not_suppress_online_fallback(archives):
    ls = ls_table(src(.5,0,30.,2.,1,kind="DUP"))
    ps = pd.DataFrame([ps1(.1,0,19.,kron=-999.)])
    asked = archives(ls, ps=ps)
    d, bad, _ = Q.find_host(RA, DEC, .06)
    assert not bad and {"gaia","nsc","twomass_xsc"} <= {s for s in asked if isinstance(s,str)}
    assert d.status == "incomplete" and any("ps1_geometry" in why for why,_ in d.reasons)

def test_only_a_retained_gaia_position_triggers_fallback_and_remains_in_raw_tables(archives):
    t = ls_table(src(.1, 0, 15., 0., 1, kind="PSF", ref_cat="GE", flux_ivar_g=0., flux_ivar_r=0., flux_ivar_z=0.))
    asked = archives(t)
    d, bad, tables = Q.find_host(RA, DEC, .06)
    assert not bad and {"gaia","nsc","twomass_xsc"} <= {s for s in asked if isinstance(s,str)}
    assert d.status == "incomplete" and "unfitted_gaia" in d.review_flags
    assert tables["ls"].ls_id.tolist() == [1] and len(tables["ls"]) == 1

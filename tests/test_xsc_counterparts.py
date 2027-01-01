"""A 2MASS extrapolated total must belong to the selected centre."""
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import bigphot, hostsed as h, query

ARC = 1. / 3600.


def source(offset=.3, j=12., key="00000002+0000000", **kw):
    return {**{"ra": (offset * ARC) % 360., "dec": 0., "_r": abs(offset), "2MASX": key,
               "cc": "0", "vc": 1, "J.ext": j, "H.ext": 11.2, "K.ext": 11.,
               "e_J.ext": .08, "e_H.ext": .1, "e_K.ext": .1}, **kw}


def native():
    s = source()
    v = dict(RA=s["ra"], DECL=s["dec"], DESIGNATION=b"00000002+0000000 ", CC_FLG=b"0", VC=-1)
    for b in "JHK":
        v[b + "_M_EXT"] = s[b + ".ext"]
        v[b + "_MSIG_EXT"] = s["e_" + b + ".ext"]
    return v


def online(monkeypatch, rows, **kw):
    def fetch(table, ra, dec, radius, cols, **options):
        assert table == "VII/233/xsc" and cols == ("**",)
        return pd.DataFrame(rows)
    monkeypatch.setattr(query, "vizier", fetch)
    return h.assemble(0., 0., .07, sources="2mass", large="never", use_2mass=True, ebv_sfd=0., **kw)


@pytest.mark.parametrize("offset", [-.3, 1.7, -4.5])
@pytest.mark.parametrize("flag", ["0", "a", "z"])
def test_neighbours_are_not_resolved_by_row_order_brightness_or_flags(monkeypatch, offset, flag):
    rows = [source(), source(offset, 14., "23595998+0000000", cc=flag)]
    for t in (rows, rows[::-1]):
        ph = online(monkeypatch, t)
        assert ph.table.status.eq("rejected").all() and not ph.table.fit.any()
        assert ph.checks["xsc_nearby"] == 2 and "xsc_designation" not in ph.host
        assert json.loads(ph.table["flags"].iat[0])["why"] == "xsc_ambiguous"
        assert ph.checks["warnings"]


def test_match_uses_degrees_and_the_requested_radius(monkeypatch):
    far = source(4., _r=.01)
    p = online(monkeypatch, [far])
    assert p.table.status.eq("rejected").all() and not p.table.fit.any()
    assert json.loads(p.table["flags"].iat[0])["why"] == "xsc_offset"
    q = online(monkeypatch, [far], match_arcsec=4.01)
    assert q.table.status.eq("ok").all() and q.table.fit.all()
    assert q.checks["xsc_sep_arcsec"] == pytest.approx(4.)
    assert online(monkeypatch, [source(7.)]).table.status.eq("no_match").all()


def test_catalogue_coordinates_do_not_need_a_precomputed_separation(monkeypatch):
    src = source(-.3, key="23595998+0000000")
    del src["_r"]
    r = online(monkeypatch, [src])
    assert r.checks["xsc_nearby"] == 1 and r.checks["xsc_sep_arcsec"] == pytest.approx(.3)
    assert r.host["xsc_designation"] == "23595998+0000000"
    assert r.table.fit.all()


def test_bad_or_truncated_remote_cone_cannot_create_a_unique_match(monkeypatch):
    for bad in ([source(ra=np.nan)], [source(key="")], [source()]*2000):
        r = online(monkeypatch, bad)
        assert r.table.status.eq("source_down").all() and not r.table.fit.any()
    assert online(monkeypatch, []).table.status.eq("no_match").all()


def test_local_native_and_archive_use_same_total_and_preserve_identity(monkeypatch):
    p = online(monkeypatch, [source()])
    def fail(*a, **k):
        pytest.fail("offline XSC requested an archive")
    for module, name in ((bigphot, "galaxy"), (query, "vizier"), (query, "irsa_ebv"), (query, "fetch")):
        monkeypatch.setattr(module, name, fail)
    t = pd.DataFrame([native()])
    before = t.copy(deep=True)
    q = h.assemble(0., 0., .04, xsc=t, ebv_sfd=0.)
    pd.testing.assert_frame_equal(t, before)
    assert q.checks["offline"] and q.table.status.eq("ok").all() and not q.table.fit.any()
    assert q.host["xsc_designation"] == "00000002+0000000"
    for key in ("flux", "err", "err_total", "ab_offset"):
        np.testing.assert_array_equal(q.table[key], p.table[key])
    assert all(json.loads(x)["objid"] == "00000002+0000000" for x in q.table["flags"])
    q = h.assemble(0., 0., .04, xsc=t, ebv_sfd=0., use_2mass=True)
    assert h.photometry_hash(q) == h.photometry_hash(p)
    other = t.assign(DESIGNATION="00000003+0000000")
    r = h.assemble(0., 0., .04, xsc=other, ebv_sfd=0., use_2mass=True)
    assert h.photometry_hash(r) != h.photometry_hash(q)
    assert h.assemble(0., 0., xsc=t).table.status.eq("rejected").all()


@pytest.mark.parametrize(("cc", "vc", "ok"), [(b"Z", -2, True), ("z", -2, False), ("0", 2, False), ("a", 1, False)])
def test_quality_and_explicit_fit_override(cc, vc, ok):
    t = pd.DataFrame([{**native(), "CC_FLG": cc, "VC": vc}])
    p = h.assemble(0., 0., .07, xsc=t, use_2mass=True, ebv_sfd=.01, fit={"2mass_h": False})
    assert p.table.status.eq("ok" if ok else "rejected").all()
    assert p.table.fit.tolist() == [ok, False, ok]
    assert ("xsc_designation" in p.host) == ok


def test_offline_cone_cannot_be_confused_with_unsupported_or_invalid_input():
    t = pd.DataFrame([native()])
    for bad in [None, [], t.assign(dec=1.), t.drop(columns=["VC"]), t.drop(columns=["CC_FLG"]),
                t.assign(RA=np.nan), t.assign(DECL=91.), t.assign(DESIGNATION="")]:
        with pytest.raises(ValueError, match="XSC|xsc"):
            h.assemble(0., 0., xsc=bad, ebv_sfd=0.)
    for kw in (dict(large="always"), dict(ps1_id=123), dict(sources="ls"), dict(sources=["2mass", "ps1"])):
        with pytest.raises(ValueError):
            h.assemble(0., 0., xsc=t, **kw)
    empty = h.assemble(0., 0., xsc=pd.DataFrame())
    assert empty.checks["offline"] and empty.table.status.eq("no_match").all()


def test_xsc_uses_selected_tractor_centre_for_ambiguity_and_distance():
    base = dict(ra=1.8*ARC, dec=0., type="EXP", shape_r=16., brick_primary=True, release=11010,
                brickid=636, objid=3, flux_g=12., flux_ivar_g=10., mw_transmission_g=.95, ebv=.02)
    ls = pd.DataFrame([base])
    t = pd.DataFrame([source(2.5), source(9., key="00000060+0000000")])
    a = h.assemble(0., 0., .05, tractor=ls, xsc=t, use_2mass=True)
    assert a.checks["xsc_nearby"] == 2 and not a.table[a.table.source.eq("2MASS_XSC")].fit.any()
    b = h.assemble(0., 0., .05, tractor=ls, xsc=t.head(1), use_2mass=True)
    assert b.checks["xsc_sep_arcsec"] == pytest.approx(.7)
    assert b.table[b.table.source.eq("2MASS_XSC")].fit.all()
    assert b.host["ra"] == pytest.approx(base["ra"])

@pytest.mark.parametrize("invalid", [123, "000000020000000", "00000002+000000", np.nan])
def test_bad_identifier_does_not_gain_false_provenance(invalid):
    with pytest.raises(ValueError, match="XSC designation"):
        h.assemble(0., 0., xsc=pd.DataFrame([source(key=invalid)]), ebv_sfd=0.)


def test_designation_suffix_is_preserved():
    key = "00000002-0000000A"
    p = h.assemble(0., 0., xsc=pd.DataFrame([source(key=key)]), ebv_sfd=0.)
    assert p.host["xsc_designation"] == key


@pytest.mark.parametrize("labels", [dict(cc=np.nan), dict(vc=None), dict(vc="2.5"), dict(cc="invalid")])
def test_invalid_flags_require_review(labels):
    p = h.assemble(0., 0., xsc=pd.DataFrame([source(**labels)]), ebv_sfd=0., use_2mass=True)
    assert p.table.status.eq("rejected").all() and not p.table.fit.any()
    assert json.loads(p.table["flags"].iat[0])["why"] == "xsc_quality_unknown"

"""NSC optical fallback. No live requests."""

import numpy as np
import pandas as pd
import pytest
from sncandler import hosts as H, query as Q


def source(**kw):
    return dict(
        dict(
            ra=150.0,
            dec=2.0,
            rmag=19.2,
            imag=18.9,
            gmag=20.1,
            zmag=18.8,
            asemi=2.0,
            bsemi=1.0,
            theta=32.0,
            class_star=0.1,
            ndet=3,
        ),
        **kw,
    )


def test_native_proxy_and_absent_light_stay_distinct():
    t = pd.DataFrame(
        [source(), source(rmag=99.99), source(rmag=99.99, imag=99.99), source(rmag=99.99, imag=99.99, gmag=99.99)]
    )
    old = t.copy()
    c = H.candidates_from_nsc(t)
    assert c.r_proxy.tolist() == ["", "i", "g", ""]
    np.testing.assert_allclose(c.flux_r, 10 ** (-0.4 * (np.array([19.2, 19.2, 19.6, np.nan]) - 22.5)))
    assert np.allclose(c.q, 0.5) and np.allclose(c.a, 2.4)
    pd.testing.assert_frame_equal(t, old)


@pytest.mark.parametrize("bad", [-99.0, -9999.0, 0.0, np.inf, -np.inf, np.nan])
def test_missing_magnitude_never_supplies_extreme_brightness(bad):
    t = pd.DataFrame([source(rmag=bad), source(rmag=bad, imag=bad, gmag=bad)])
    with np.errstate(all="raise"):
        c = H.candidates_from_nsc(t)
    assert c.flux_r.iat[0] == pytest.approx(10 ** (-0.4 * (19.2 - 22.5)))
    assert np.isnan(c.flux_r.iat[1])
    assert c.r_proxy.tolist() == ["i", ""]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("asemi", np.inf),
        ("asemi", -1.0),
        ("bsemi", -1.0),
        ("bsemi", 0.0),
        ("bsemi", np.inf),
        ("theta", np.nan),
        ("theta", np.inf),
    ],
)
def test_missing_shape_cannot_invent_an_axis(field, bad):
    c = H.candidates_from_nsc(pd.DataFrame([source(**{field: bad})]))
    assert c.a.iat[0] == pytest.approx(0.5 if field == "asemi" else 2.4)
    assert c.q.iat[0] == 1.0 and c.pa.iat[0] == 0.0


def test_real_angle_and_probability_have_separate_units():
    c = H.candidates_from_nsc(
        pd.DataFrame([source(theta=99.99, class_star=v) for v in [0.0, 0.95, 1.0, 99.0, np.inf, np.nan]])
    )
    np.testing.assert_allclose(np.degrees(c.pa), 99.99)
    assert c.is_star.tolist() == [False, True, True, False, False, False]


def test_nullable_photometry_and_optional_bands():
    raw = pd.DataFrame([source(rmag=pd.NA)]).drop(columns=["class_star", "imag"])
    raw["rmag"] = raw.rmag.astype("Float64")
    c = H.candidates_from_nsc(raw)
    assert c.r_proxy.iat[0] == "g" and not c.is_star.iat[0]
    assert np.isclose(c.flux_r.iat[0], 10 ** (-0.4 * (20.1 - 0.5 - 22.5)))


def test_candidate_provenance_in_an_nsc_only_search():
    t = pd.DataFrame([source(rmag=99.99)])
    d = Q.decide_tables(150.0, 2.0, 0.08, dict(nsc=t))
    assert d.host.catalog == "NSC" and d.host.r_proxy == "i"
    assert d.row()["host_r_proxy"] == "i"
    assert np.isnan(d.logm_proxy)
    assert np.isfinite(d.host.flux_r)
    c = H.candidate_table(pd.DataFrame([dict(d.row(), name="test", ra=150.0, dec=2.0, z=0.08)]))
    assert "i" in c.r_proxy.dropna().tolist()


HEADER = "RA,DEC,GMAG,RMAG,IMAG,ZMAG,ASEMI,BSEMI,THETA,FWHM,CLASS_STAR,NDET\n"


def reply(monkeypatch, tmp_path, body):
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda h: None)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    monkeypatch.setattr(Q, "_down", {})
    monkeypatch.setattr(Q, "_read", lambda url, timeout: body.encode("ascii"))


@pytest.mark.parametrize("row", ["", "150,2,18,17,16,15,2,1,30,1,.1,3\n"])
def test_uppercase_tap_header_and_empty_reply(monkeypatch, tmp_path, row):
    reply(monkeypatch, tmp_path, HEADER + row)
    t = Q.nsc(150.0, 2.0)
    assert len(t) == int(bool(row))
    assert set(HEADER.lower().strip().split(",")) <= set(t)
    if row:
        assert H.candidates_from_nsc(t).flux_r.iat[0] > 0


@pytest.mark.parametrize("body", ["ra,dec,rmag\n", "ra,dec,rmag\n150,2,17\n"])
def test_incomplete_tap_projection_is_not_cached_as_coverage(monkeypatch, tmp_path, body):
    reply(monkeypatch, tmp_path, body)
    with pytest.raises(Q.SourceDown):
        Q.nsc(150.0, 2.0)
    assert not list(tmp_path.glob("*/*.csv"))

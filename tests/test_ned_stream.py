"""Disjoint NED recovery is all-or-nothing and requires evidence of a partial stream."""
from urllib.parse import parse_qs, urlparse

import pytest

from sncandler import query as Q

HEADER = b"prefname,prefphytype,ra,dec,z,zunc,zflag,z_bibcode\n"
BAD = b'<?xml version="1.0"?>\n<VOTABLE><INFO name="QUERY_STATUS" value="ERROR"/></VOTABLE>'
ROW = b"partial,G,150,2,0.01,,SLS,paper\n"


def archive(monkeypatch, tmp_path, *, initial=HEADER + ROW + BAD, count=4, fault="", ra=150.):
    monkeypatch.setattr(Q, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(Q, "_turn", lambda host: None)
    monkeypatch.setattr(Q.time, "sleep", lambda x: None)
    monkeypatch.setattr(Q, "_down", {})
    calls = []

    def read(url, timeout):
        sql = parse_qs(urlparse(url).query)["QUERY"][0]
        calls.append(sql)
        if "prefphytype IN" not in sql:
            return initial
        assert "CONTAINS(" in sql and "z IS NOT NULL" in sql
        if "COUNT(*)" in sql:
            return f"n\n{count}\n".encode()
        assert (" AND ra < " in sql) != (" AND ra >= " in sql)
        assert (" AND dec < " in sql) != (" AND dec >= " in sql)
        i = int(" AND ra >= " in sql)
        j = int(" AND dec >= " in sql)
        if (i, j) == (1, 1):
            if fault == "stream":
                return HEADER + ROW + BAD
            if fault == "outage":
                return BAD
            if fault == "empty":
                return HEADER
        label = "duplicate" if fault == "duplicate" else f"g{i}{j}"
        x = (ra + .01*(2*i-1)) % 360.
        y = 2. + .01*(2*j-1)
        if fault == "misplaced":
            y = 1.99
        return HEADER + f"{label},G,{x},{y},0.03,0.0001,SLS,original\n".encode()

    monkeypatch.setattr(Q, "_read", read)
    return calls


def test_ned_quadrants_discard_partial_stream_and_recover_every_source(monkeypatch, tmp_path):
    calls = archive(monkeypatch, tmp_path)
    t = Q.ned_redshifts(150., 2., 300.)
    assert len(calls) == 6
    assert set(t.name) == {"g00", "g01", "g10", "g11"}
    assert t.sep.is_monotonic_increasing and t.is_spec.all()
    assert t.z_err.eq(.0001).all() and t.bibcode.eq("original").all()
    assert all(BAD not in f.read_bytes() for f in tmp_path.glob("*/*.csv"))


@pytest.mark.parametrize("fault", ["stream", "outage", "duplicate", "empty", "wrongcount", "misplaced"])
def test_ned_invalid_partition_never_returned(monkeypatch, tmp_path, fault):
    calls = archive(monkeypatch, tmp_path, fault=fault, count=5 if fault == "wrongcount" else 4)
    with pytest.raises(Q.SourceDown):
        Q.ned_redshifts(150., 2., 300.)
    assert any("COUNT(*)" in c for c in calls)
    assert len(calls) <= 6


@pytest.mark.parametrize("initial", [HEADER, HEADER + ROW, BAD])
def test_no_subdivision_of_normal_empty_valid_or_unavailable_archive(monkeypatch, tmp_path, initial):
    calls = archive(monkeypatch, tmp_path, initial=initial)
    if initial == BAD:
        with pytest.raises(Q.SourceDown):
            Q.ned_redshifts(150., 2.)
    else:
        assert len(Q.ned_redshifts(150., 2.)) == int(initial != HEADER)
    assert all("prefphytype IN" not in k for k in calls)


def test_legacy_bad_cache_uses_clean_partitions_offline(monkeypatch, tmp_path):
    calls = archive(monkeypatch, tmp_path, fault="empty", count=3)
    real = Q._csv_check
    monkeypatch.setattr(Q, "_csv_check", lambda *a, **kw: lambda b: "")
    Q.ned_redshifts(150., 2., 300.)
    monkeypatch.setattr(Q, "_csv_check", real)
    t = Q.ned_redshifts(150., 2., 300.)
    assert len(t) == 3 and len(calls) == 6
    monkeypatch.setattr(Q._LOCAL, "cache_only", True, raising=False)
    assert t.equals(Q.ned_redshifts(150., 2., 300.))
    assert len(calls) == 6

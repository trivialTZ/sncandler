"""Offline tests of two rules of query: a busy archive is asked again, and every row's sep is from the supernova.  SYNTHETIC replies."""
import numpy as np
import pandas as pd
import pytest

from sncandler import query


def test_a_busy_archive_is_asked_again(monkeypatch):
    calls, waits = [], []

    def fetch(url, params=None, check=None, **kw):
        calls.append(url)
        if len(calls) < 3:
            raise query.SourceDown("www.example.org: HTTP Error 429: Too Many Requests")
        return b"\xff\xd8" + b"x" * 5000
    monkeypatch.setattr(query, "fetch", fetch)
    monkeypatch.setattr(query.time, "sleep", waits.append)
    assert query.cutout(10.0, 20.0)[:2] == b"\xff\xd8"
    assert len(calls) == 3 and waits == [20, 60]


def test_another_failure_is_reported_at_once(monkeypatch):
    calls = []

    def fetch(url, params=None, check=None, **kw):
        calls.append(url)
        raise query.SourceDown("www.example.org: HTTP Error 500")
    monkeypatch.setattr(query, "fetch", fetch)
    with pytest.raises(query.SourceDown):
        query.cutout(10.0, 20.0)
    assert len(calls) == 1


def test_sep_is_from_the_supernova_also_for_rows_around_the_galaxy(monkeypatch):
    def survey(ra, dec, radius, *a, **kw):
        x = np.array([ra, ra + 3 / 3600])
        return query._cone(pd.DataFrame(dict(ls_id=[f"{v:.6f}" for v in x], ra=x, dec=dec)), ra, dec, radius)
    atlas = pd.DataFrame(dict(name=["BIG"], ra=[10.05], dec=[0.0], a_arcsec=[300.0], q=[1.0], pa_deg=[0.0], sep=[180.0]))
    monkeypatch.setattr(query, "legacy_surveys", survey)
    monkeypatch.setattr(query, "surroundings", lambda *a, **kw: (dict(ls=survey(10.0, 0.0, 60.0), sga=atlas), {}))
    T, _ = query.gather(10.0, 0.0, 0.05, nearby=False, extras=False)
    ls = T["ls"]
    assert len(ls) == 4 and set(ls.fetched) == {"cone", "atlas"}
    assert np.allclose(ls.sep, (ls.ra - 10.0) * 3600, atol=0.01)

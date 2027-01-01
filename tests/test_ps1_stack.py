"""SYNTHETIC PS1 DR2 Stack. Separate catalogue IDs, positional matches and usable bands."""
import io

import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H, hostsed as S, query as Q

ID = 101234567890123457
RA = 151.
A = 1. / 3600.


def row(dx=0., oid=ID, **update):
    x = dict(objID=str(oid), raStack=RA + dx * A, decStack=0., primaryDetection=1, bestDetection=0, rKronRad=4.)
    for i, b in enumerate("grizy"):
        x.update({b+"KronMag": 19. - i, b+"PSFMag": 20. - i, b+"KronMagErr": .04})
    x.update(update)
    return x


def stack(*rows):
    return pd.DataFrame(list(rows))


def at(*sources, **tables):
    return Q.decide_tables(RA, 0., .06, dict(ps1=stack(*sources), **tables))


def test_primary_is_geometric_and_stack_fields_are_authoritative():
    x = row(1., primaryDetection="1.0", ra=999., dec=91.)
    t = stack(x, row(3., ID+1, primaryDetection="0", bestDetection=1), row(5., ID+2, primaryDetection="True"))
    before = t.copy(deep=True)
    c = H.candidates_from_ps1(t)
    assert c.source_id.tolist() == [ID, ID+2]
    assert c.ra.tolist() == [RA+A, RA+5*A] and c.dec.eq(0.).all()
    assert c.a.eq(2.).all() and not c.is_star.any()
    pd.testing.assert_frame_equal(before, t)
    d = at(x, radii={})
    assert d.host.catalog == "PS1" and d.host.source_id == ID


@pytest.mark.parametrize("bad", [dict(raStack=-999.), dict(raStack=np.inf), dict(raStack=360.),
                                 dict(decStack=-999.), dict(decStack=90.1), dict(rKronMag=-999.),
                                 dict(rKronMag=99.), dict(rKronMag=np.nan), dict(rKronRad=0.),
                                 dict(rKronRad=-999.), dict(rKronRad=np.inf), dict(rKronRad=np.nan)])
def test_invalid_profile_cannot_become_a_luminous_or_compact_candidate(bad):
    t = stack(row(**bad), row(2., ID+1))
    with np.errstate(all="raise"):
        c = H.candidates_from_ps1(t)
    assert c.source_id.tolist() == [ID+1]
    assert not at(row(**bad)).image_catalog


@pytest.mark.parametrize("bad", [dict(KronMag=-999.), dict(KronMag=99.), dict(KronRad=-999.), dict(KronRad=np.nan)])
def test_preprocessed_profile_needs_a_finite_positive_size_and_magnitude(bad):
    t = pd.DataFrame([dict(dict(ra=RA, dec=0., KronMag=19., KronRad=4.), **bad)])
    with np.errstate(all="raise"):
        assert H.candidates_from_ps1(t).empty
        d = Q.decide_tables(RA, 0., .06, {"ps1": t})
    assert d.host is None and d.image_catalog == ""


def test_nonfinite_psf_cannot_make_a_star():
    v = H.candidates_from_ps1(stack(row(rPSFMag=-999.), row(5., ID+1, rPSFMag=18.01), row(10., ID+2, rPSFMag=99.)))
    assert v.is_star.tolist() == [False, True, False]


def test_nullable_ids_keep_all_valid_unlabelled_sources_separate():
    t = stack(row(), row(5., ID+1), row(10., ID+2))
    t["objID"] = pd.array([ID, pd.NA, pd.NA], dtype="Int64")
    c = H.candidates_from_ps1(t)
    assert len(c) == 3 and c.source_id.iloc[0] == ID and c.source_id.isna().sum() == 2
    for obj in (float(ID), "1.01234567890123457e17", str(ID)+".0", True, str(2**63)):
        with pytest.raises(ValueError, match="objID"):
            H.candidates_from_ps1(stack(row(objID=obj)))


def test_extra_bookkeeping_columns_do_not_turn_a_repeat_into_a_second_candidate():
    t = stack(row(), row(bestDetection=1), row(1., ID+1))
    t["idx"] = [1,2,3]
    c = H.candidates_from_ps1(t)
    assert c.source_id.tolist() == [ID, ID+1]
    d = at(row(), row(bestDetection=1))
    assert d.host.source_id == ID and d.runner_up is None


@pytest.mark.parametrize("diff", [dict(rKronMag=12.), dict(gKronMag=22.), dict(raStack=RA+2*A),
                                  dict(yKronMagErr=.8), dict(rKronRad=3.), dict(rKronMag=-999.)])
def test_inconsistent_primary_rows_do_not_vote_or_assert_an_empty_field(diff):
    a, b = row(), row(**diff)
    assert H.candidates_from_ps1(stack(a,b)).empty
    for t in [(a,b),(b,a)]:
        d = at(*t)
        assert d.host is None and d.status == "incomplete" and np.isnan(d.p_none)
        assert any("ps1" in reason.lower() for reason,_ in d.reasons)


def test_conflicts_survive_replay_and_do_not_affect_an_unrelated_decision(monkeypatch):
    t = stack(row(.5), row(.5, rKronMag=14.), row(1., ID+1))
    monkeypatch.setattr(Q, "fetch", lambda *a, **kw: t.to_csv(index=False).encode())
    field = Q.panstarrs(RA, 0.)
    csv = pd.read_csv(io.StringIO(field.to_csv(index=False)), dtype={"objID":"string"})
    assert csv.ps1_conflict.sum() == 2
    for tab in (field, csv, csv.iloc[1:]):
        d = Q.decide_tables(RA, 0., .06, {"ps1": tab})
        assert d.host.source_id == ID+1 and d.klass == "doubtful"
        assert "ps1_conflict" in d.review_flags and np.isnan(d.p_host)
    far = at(row(34.),row(34., rKronMag=13.),row(.3,ID+1))
    assert far.host.source_id == ID+1 and "ps1_conflict" not in far.review_flags
    ls = pd.DataFrame([dict(ra=RA,dec=0.,type="EXP",shape_r=2.,shape_e1=0.,shape_e2=0.,flux_r=20.,flux_g=12.,flux_z=25.)])
    good = at(row(.5), row(.5,rKronMag=12.), ls=ls)
    assert good.host.catalog == "LS" and good.image_catalog == "LS" and not good.review_flags


def test_duplicate_position_across_ids_stays_two_objects():
    c = H.candidates_from_ps1(stack(row(),row(oid=ID+1)))
    assert c.source_id.tolist() == [ID,ID+1]


def test_conflicted_ps1_leaves_the_fallback_available():
    x = pd.DataFrame([dict(ra=RA+A,dec=0.,rmag=16.,asemi=2.,bsemi=2.,theta=0.,class_star=0.)])
    d = at(row(),row(rKronMag=13.),nsc=x)
    assert d.host.catalog == "NSC" and d.image_catalog == "NSC"
    assert "ps1_conflict" in d.review_flags


@pytest.mark.parametrize("field,bad", [("rKronMag",99.),("rKronMag",-999.),("rKronMagErr",999.),("rKronMagErr",0.),
                                       ("rKronMagErr",np.nan),("primaryDetection",0)])
def test_missing_magnitudes_errors_and_nonprimaries_cannot_be_fitted(field, bad):
    x = row(**{field:bad})
    m = S.ps1_measurements(x, bands="r")[0]
    assert m.status != "ok"


def test_stack_requests_use_exact_ids_and_enough_pages_for_both_routes(monkeypatch):
    calls = []
    def fake(url, params, check, **kw):
        size = params["pagesize"]
        calls.append(size)
        assert "rKronMagErr" in params["columns"] and "rKronRad" in params["columns"]
        src = stack(row(-1.), row(1.,ID+1), row(.2,ID+2, rPSFMag=-999.))
        return src.iloc[:size].to_csv(index=False).encode()
    monkeypatch.setattr(Q, "PS1_PAGES", (2,4))
    monkeypatch.setattr(Q, "fetch", fake)
    a = Q.panstarrs(RA, 0.)
    b = S.ps1_kron(RA, 0.)
    assert calls == [2,4,2,4]
    for t in (a,b):
        assert len(t)==3 and int(t.objID.iloc[0]) == ID+2 and pd.isna(t.rPSFMag.iloc[0])
    monkeypatch.setattr(Q,"PS1_PAGES",(1,2))
    with pytest.warns(UserWarning,match="list is cut"):
        cut = Q.panstarrs(RA,0.)
    assert cut.ps1_truncated.all()
    d = Q.decide_tables(RA, 0., .06, {"ps1": cut})
    assert d.host and "ps1_truncated" in d.review_flags and np.isnan(d.p_host)
    with pytest.warns(UserWarning,match="list is cut"), pytest.raises(Q.SourceDown,match="truncated"):
        S.ps1_kron(RA, 0.)


def test_invalid_response_never_looks_like_a_missing_galaxy(monkeypatch):
    for raw in [b"objID,raStack,decStack\n1,150.,0.\n",b"objID,raStack,decStack,primaryDetection,rKronMag,rKronRad,rPSFMag\nabc,151,0,1,14,1,17\n"]:
        monkeypatch.setattr(Q, "fetch", lambda *a, **kw: raw)
        with pytest.raises(Q.SourceDown, match="PS1"):
            Q.panstarrs(RA,0.)


def test_unsigned_out_of_range_ids_never_wrap_or_disappear():
    t = stack(row())
    t["objID"] = np.array([2**63+1], dtype="uint64")
    with pytest.raises(ValueError, match="objID"):
        H.candidates_from_ps1(t)


def test_missing_size_near_an_otherwise_named_galaxy_needs_review():
    d = at(row(.1,rKronRad=-999.),row(.9,ID+1))
    assert d.host.source_id == ID+1 and "ps1_geometry" in d.review_flags and np.isnan(d.p_host)


def test_empty_table_has_candidate_schema():
    c = H.candidates_from_ps1(pd.DataFrame())
    assert c.empty and {"catalog","flux_r","a","q","pa","is_star","source_id"} <= set(c)

"""Synthetic cross-catalogue rivals and weights in population tables."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H

ID = 2**55 + 10
LIGHT = [.200003, .199997, .1, .05, 2.]


def decision():
    gs = [H.Galaxy(20. + i / 100., 2., source_id=ID + i, catalog="LS" if i < 5 else "PS1") for i in range(6)]
    return H.HostDecision("ok", "doubtful", 5., gs[0], gs[-1], p_host=.6, p_none=.01, others=list(zip(LIGHT, gs[1:])))


def test_bright_runner_up_survives_the_four_galaxy_limit_without_changing_evidence():
    d = decision()
    row = d.row()
    saved = json.loads(row["others"])
    assert [o["source_id"] for o in saved] == [str(ID + i) for i in [5, 1, 2, 3]]
    assert [o["light"] for o in saved] == [2., .200003, .199997, .1]
    assert row["other_light_tail"] == .05
    assert [w for w, _ in d.others] == LIGHT
    assert d.p_host == .6 and d.p_none == .01 and row["alt_source_id"] == ID + 5


def test_legacy_selected_and_full_normalisation_keep_the_same_rank_and_exact_ids():
    d = decision()
    raw = d.row()
    text = pd.DataFrame([raw]).to_csv(index=False)
    data = pd.read_csv(io.StringIO(text), dtype={"host_source_id": "string"})
    for arg in (data, d, [d]):
        a = H.candidate_table(arg, n_other=2)
        b = H.candidate_table(arg, n_other=2, allocation="all")
        assert list(a.source_id[:3]) == list(b.source_id[:3]) == [str(ID + i) for i in [0, 5, 1]]
        chosen = np.array([2., .200003])
        expected = .39 * (sum(LIGHT) - chosen.sum()) / sum(LIGHT)
        np.testing.assert_allclose(a.p, [.6, *(.39 * chosen / chosen.sum()), .01])
        np.testing.assert_allclose(b.p, [.6, *(.39 * chosen / sum(LIGHT)), .01])
        np.testing.assert_allclose(a.p_not_listed, expected)
        np.testing.assert_allclose(b.p_not_listed, expected)
        assert b.p.sum() + expected == pytest.approx(1)
        assert b.p.sum() < .98
        with pytest.warns(UserWarning, match="no usable weight"):
            w = H.alternatives(b, unseen=(9., .5), least=.98)["weight"]
        assert np.isnan(w).all()


def test_review_and_empty_cases_do_not_invent_probabilities():
    d = decision()
    d.require_review("conflict", "SYNTHETIC")
    t = H.candidate_table(d, allocation="all")
    assert t.p.isna().all() and t.p_not_listed.isna().all()
    t = H.candidate_table(d, n_other=0, allocation="all", p_review=.7)
    np.testing.assert_allclose(t.p, [.7, 0])
    np.testing.assert_allclose(t.p_not_listed, .3)
    d.others = []
    t = H.candidate_table(d, p_review=.7)
    np.testing.assert_allclose(t.p_not_listed, .3)
    missing = H.HostDecision("no_host", "no_host", 0., p_host=0., p_none=.4)
    t = H.candidate_table(missing, allocation="all")
    assert t.kind.tolist() == ["unseen"] and t.p_not_listed.item() == pytest.approx(.6)
    assert H.candidate_table([], allocation="all").empty


def test_old_four_entry_file_cannot_certify_the_missing_fifth():
    d = decision()
    raw = d.row()
    raw.pop("other_light_tail", None)
    rows = json.loads(raw["others"])
    raw["others"] = json.dumps(rows[::-1])
    t = pd.DataFrame([raw])
    x = H.candidate_table(t)
    assert x.p_not_listed.isna().all()
    assert x.source_id.iat[1] == str(ID + 5)
    with pytest.raises(ValueError, match="other_light_tail"):
        H.candidate_table(t, allocation="all")
    t["others"] = json.dumps(rows[:3])
    assert H.candidate_table(t, allocation="all").p_not_listed.gt(0.).all()


@pytest.mark.parametrize("kw", [{"n_other": -1}, {"n_other": True}, {"n_other": 1.5}, {"p_review": -.1},
                                 {"p_review": 1.1}, {"p_review": np.nan}, {"allocation": "invalid"}])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        H.candidate_table(decision(), **kw)


@pytest.mark.parametrize("changes", [{"p_host": -.1}, {"p_none": .8}, {"p_none": np.inf}, {"other_light_tail": -.01},
                                      {"others": '[{"light":-1.0}]'}, {"others": '[{"light":1e400}]'},
                                      {"others": '[{}]'}, {"others": '{}'}])
def test_corrupt_decision(changes):
    raw = {**decision().row(), **changes}
    with pytest.raises(ValueError, match="p_host|p_none|light|others"):
        H.candidate_table(pd.DataFrame([raw]))


@pytest.mark.parametrize("k,v", [("sn", -1), ("slot", -1), ("slot", .1), ("sn", 1.5), ("slot", np.nan),
                                 ("p", -.1), ("p", 1.1), ("p", .995), ("p", np.inf), ("kind", "unseem")])
def test_invalid_slots_or_weights_do_not_overwrite_other_candidates(k, v):
    t = H.candidate_table([decision(), decision()])
    # Pandas can reject a fractional number on assignment to an integer column.
    t[k] = t[k].astype(object)
    t.loc[0, k] = v
    with pytest.raises(ValueError, match="sn|slot|probabil|kind"):
        H.alternatives(t, unseen=None)


@pytest.mark.parametrize("least", [-.5, np.nan, 1.01])
def test_invalid_minimum_coverage(least):
    with pytest.raises(ValueError, match="least"):
        H.alternatives(decision(), unseen=None, least=least)

def test_full_coverage_does_not_depend_on_roundoff_in_unit_sum():
    rng = np.random.default_rng(8723)
    decisions = []
    for a, b, _ in rng.dirichlet([3, 1, 1], 100):
        d = decision()
        d.p_host, d.p_none = a, b
        d.others = [(float(w), g) for w, (_, g) in zip(rng.uniform(size=3), d.others)]
        decisions.append(d)
    for n, mode in [(2, "selected"), (4, "all")]:
        t = H.candidate_table(decisions, n_other=n, allocation=mode)
        w = H.alternatives(t, unseen=(9., .5), least=1.)["weight"]
        np.testing.assert_allclose(np.nansum(w, axis=1), 1., rtol=0., atol=1.e-15)
        t.loc[t.sn.eq(1) & t.kind.eq("named"), "p"] -= 1.e-10
        with pytest.warns(UserWarning, match="1 of 100"):
            w = H.alternatives(t, unseen=(9., .5), least=1.)["weight"]
        assert np.isnan(w[1]).all()

"""SYNTHETIC checks for the mass threshold and rest-wavelength diagnostic."""
import numpy as np
import pandas as pd
import pytest
from sncandler import hostsed as H


def row(mass=10., z=.1, **kw):
    return dict(z_hel=z, logm_p50=mass, rest_red_um=.9, **kw)


def report(rows, **kw):
    return H.same_footing(rows, edges=[0., .2, .4], **kw)


def test_coverage_probability_and_point_classes_have_separate_denominators():
    records = []
    for z in [.1, .3]:
        records.extend([
            row(9., z, grade_logm="ok", rest_blue_um=.2, p_logm_above={10.: .15}, p_logm_above_sys={"10.0": .3}),
            row(10., z, grade_logm="ok"),
            row(11., z, grade_logm="ok", rest_blue_um=.4, p_logm_above={10.: .90}),
            row(11., z, grade_logm="weak", p_logm_above={10.: .65}, p_logm_above_sys={10: .6}),
            row(11., z, grade_logm="bad", p_logm_above={10.: .8}),
            row(11., z, grade_logm="weak", limit_only=True, p_logm_above={10.: .4}),
            row(11., z, grade_logm="ok", n_z=4, p_logm_above={10.: .5}),
        ])
    t = pd.DataFrame(records, index=np.arange(50, 50 + len(records))*7)
    a, b = report(records), report(t)
    pd.testing.assert_frame_equal(a["table"], b["table"])
    assert a["ok"] is True
    r = a["table"]
    assert r.n.tolist() == [4, 4]
    assert (r.n_weak == 1).all() and (r.n_split == 3).all()
    assert (r.n_blue == 2).all() and (r.share_uv == .5).all()
    np.testing.assert_allclose(r.share_above, 1./3.)
    np.testing.assert_allclose(r.share_above_expected, 1./3.)
    assert (r.n_prob == 3).all() and (r.n_prob_sys == 2).all()
    np.testing.assert_allclose(r.share_prob, (.15+.90+.65)/3.)
    np.testing.assert_allclose(r.share_prob_sys, (.3+.6)/2.)
    np.testing.assert_array_equal(np.isnan(a["shift"]), [False]*4+[True]*3+[False]*4+[True]*3)
    assert any("weak" in note for note in a["notes"])
    assert any("redshift" in note for note in a["notes"])


@pytest.mark.parametrize("fields", [
    {"grade": {"logm": "bad"}}, {"grade": {"logm": "bad"}, "grade_logm": "ok"},
    {"grade_logm": "unknown"}, {"limit_only": True}, {"norm_unresolved": True},
    {"limit_only": "True"}, {"n_z": 2}, {"distance_method": "redshift_mixture"},
    {"prior": "mixed"}, {"prior": "mixed", "flat_share": 1.4},
    {"prior": "population"}, {"prior": "not_calibrated"},
    {"prior": "optical", "flat_share": 1.},
])
def test_invalid_or_uncalibrated_rows_are_never_silently_counted(fields):
    q = [row(9., grade_logm="ok"), row(11., .3, grade_logm="ok"), row(11., **fields)]
    out = report(q)
    assert out["table"].n.sum() == 2
    assert np.isnan(out["shift"][-1]) and out["notes"]


@pytest.mark.parametrize("key,value", [("rest_red_um", -99.), ("rest_red_um", 0.), ("logm_p50", -99.),
                                       ("logm_p50", 99.), ("z_hel", -99.)])
def test_no_finite_missing_data_codes(key, value):
    o = report([row(9.), row(11., .3), {**row(), key: value}])
    assert o["table"].n.tolist() == [1, 1] and np.isnan(o["shift"][-1])


def test_weak_only_retains_coverage_without_hard_shares_or_surrogate_probs():
    x = report([row(11., grade={"logm": "weak"}), row(9., .3, grade={"logm": "weak"})])
    assert x["table"].n.tolist() == [1, 1]
    assert x["table"].n_split.eq(0).all() and x["table"].n_prob.eq(0).all()
    assert x["table"][["share_above", "share_above_expected", "share_prob", "step_kept"]].isna().all().all()
    assert np.isnan(x["share_range"]) and np.isnan(x["step_kept_min"])


def test_probabilities_are_specific_to_the_requested_cut_and_grade():
    x = report([row(10., p_logm_above={10.: .9, "10.5": .25}), row(11., .3, p_logm_above={10.: .15})], threshold=10.5)
    assert x["table"].n_prob.tolist() == [1, 0]
    assert x["table"].share_prob.iloc[0] == .25 and np.isnan(x["table"].share_prob.iloc[1])
    assert x["table"].share_above.tolist() == [0., 1.]


@pytest.mark.parametrize("cut", [np.nan, np.inf, True, "10", [10.]])
def test_invalid_cut(cut):
    with pytest.raises(ValueError, match="threshold"):
        report([row(), row(z=.3)], threshold=cut)


@pytest.mark.parametrize("values", [{10.: 1.4}, {10.: -.01}, {10.: .5, "10": .6}, {10.: True}])
def test_reject_invalid_probability(values):
    with pytest.raises(ValueError, match="probability"):
        report([row(p_logm_above=values), row(z=.3)])


@pytest.mark.parametrize("counts", [(60,), (70, 30), (40, 20, 40), (10, 20, 50, 20), (46, 73, 41), (28, 10, 22)])
def test_group_redshift_ties_without_merging_distinct_feasible_bins(counts):
    z = np.repeat(np.arange(1, len(counts)+1, dtype=float)*.05, counts)
    t = pd.DataFrame(dict(z_hel=z, rest_red_um=.8, logm_p50=9.))
    x = H.same_footing(t)
    if counts in [(60,), (28, 10, 22)]:
        assert x["ok"] is None and x["notes"]
        return
    a = x["table"]
    assert len(a) == (3 if counts == (46, 73, 41) else 2)
    assert a.n.min() >= H.FOOTING_MIN and a.n.sum() == len(z)
    pd.testing.assert_frame_equal(a, H.same_footing(t.iloc[::-1])["table"])


def test_missing_threshold_support_not_inferred_as_stability():
    q = report([row(11., grade_logm="weak"), row(11., .3, grade_logm="ok")])
    assert q["table"].n_split.tolist() == [0, 1]
    assert np.isnan(q["share_range"])

def test_missing_bins_report_only_measured_differences():
    raw = [row(10., z=.1), {**row(10.25, z=.3), "rest_red_um": .35}, {**row(10.2, z=.5), "rest_red_um": .25}]
    for record, grade in zip(raw, ["ok", "ok", "weak"]):
        record["grade_logm"] = grade
    x = H.same_footing(raw, edges=[0., .2, .4, .6])
    assert x["share_range"] == pytest.approx(1.)
    assert x["ok"] is False
    messages = " ".join(x["notes"]).lower()
    assert "nan" not in messages and "a step is diluted" not in messages


def test_unavailable_weak_steps_cannot_be_reported_as_measured():
    raw = [row(10., grade_logm="weak"), {**row(10.5, z=.3, grade_logm="weak"), "rest_red_um": .28}]
    x = report(raw)
    assert x["ok"] is False
    assert np.isnan(x["share_range"]) and np.isnan(x["step_kept_min"])
    assert not any("nan" in s or "a step is diluted" in s for s in x["notes"])


def test_upper_edge_can_be_one_machine_step_above_the_last_cut():
    low = .125
    high = np.nextafter(low, np.inf)
    x = H.same_footing([row(z=low)]*30 + [row(z=high)]*30)
    assert x["table"].n.tolist() == [30, 30]


def test_probability_support_not_imputed_from_a_different_bin():
    x = report([row(9., p_logm_above={10.: .2}), row(10., .3, p_logm_above_sys={10.: .5})])
    assert np.isnan(x["table"].share_prob_sys.iloc[0])
    assert np.isnan(x["table"].share_prob.iloc[1])
    assert x["table"].n_ungraded.tolist() == [1, 1]


def test_mixed_legacy_and_graded_rows_do_not_impute_grade():
    x = report([row(9., grade_logm="ok"), row(9.), row(11., .3, grade_logm="weak")])
    assert x["table"].n.tolist() == [1, 1]
    assert x["table"].n_split.tolist() == [1, 0]


def test_missing_blue_does_not_count_as_no_uv_coverage():
    x = report([row(9., rest_blue_um=.2), row(9., rest_blue_um=np.nan),
                row(11., .3, rest_blue_um=.7), row(11., .3, rest_blue_um=-99.)])
    assert x["table"].share_uv.tolist() == [1., 0.]
    assert x["table"].n_blue.tolist() == [1, 1]

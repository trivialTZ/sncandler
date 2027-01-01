"""Synthetic, host-only checks. A comparison must not overwrite either fit."""

import numpy as np
import pandas as pd
import pytest

from sncandler import hostcard as C


def row(name="A", **extra):
    return dict(dict(name=name, host_ra=12.0, host_dec=-10.0, z=0.08, host_logm=10.42), **extra)


def compare(a, b, **kw):
    return C.compare_mass_tables(pd.DataFrame(a), pd.DataFrame(b), **kw).set_index(kw.get("key", "name"))


def test_outer_join_has_no_dependence_on_row_order_or_index():
    a = pd.DataFrame([row("A"), row("B"), row("lost")], index=[9, 9, 4])
    b = pd.DataFrame([row("B", z=0.085), row("new"), row("A", host_ra=12.01)], index=[1, 0, 1])
    before = (a.copy(), b.copy())
    out = C.compare_mass_tables(a, b)
    assert out.name.tolist() == ["B", "new", "A", "lost"]
    assert out.row_status.tolist() == ["paired", "added", "paired", "removed"]
    assert out.possible_stale.tolist() == [True, False, True, False]
    assert out.delta_z.iat[0] == pytest.approx(0.005)
    assert out.shift_arcsec.iat[2] == pytest.approx(35.453, abs=0.002)
    assert not out.same_mass.iat[1] and np.isnan(out.delta_logm.iat[3])
    pd.testing.assert_frame_equal(before[0], a)
    pd.testing.assert_frame_equal(before[1], b)


@pytest.mark.parametrize(
    "name,delta,reason",
    [
        ("shift", {"host_dec": -10.003}, "centre_changed"),
        ("photo", {"host_phot_ra": 12.02, "host_phot_dec": -10.0}, "photometry_changed"),
        ("z", {"z": 0.082}, "redshift_changed"),
        ("dist", {"host_logm_dl_mpc": 55.0}, "distance_changed"),
        ("layer", {"host_ls_layer": "ls-dr11"}, "layer_changed"),
        ("scale", {"host_logm_scale": "taylor11"}, "scale_changed"),
        ("method", {"host_logm_photometry": "images"}, "photometry_changed"),
        ("distance_kind", {"host_logm_distance_kind": "ladder"}, "distance_changed"),
    ],
)
def test_change_with_equal_printed_mass_is_a_review_signal(name, delta, reason):
    a = row(
        name,
        host_phot_ra=12.0,
        host_phot_dec=-10.0,
        host_logm_dl_mpc=50.0,
        host_logm_distance_kind="hubble",
        host_ls_layer="ls-dr10",
        host_logm_scale="hostsed",
        host_logm_photometry="catalogues",
    )
    r = compare([a], [dict(a, host_logm=10.421, **delta)]).iloc[0]
    assert r.possible_stale and r.needs_review and r.same_mass and r.inputs_changed
    assert reason in r.comparison_flags.split("|")
    assert r.delta_logm == pytest.approx(0.001)


def test_refit_and_position_wrap_are_not_unchanged_mass_warnings():
    a = [row(host_ra=359.9999), row("B")]
    b = [row(host_ra=0.0001), row("B", host_dec=-10.1, host_logm=9.6)]
    t = compare(a, b)
    assert t.loc["A", "shift_arcsec"] < 1.0
    assert not t.loc["A", "needs_review"] and not t.loc["A", "inputs_changed"]
    assert t.loc["B", "inputs_changed"] and not t.loc["B", "same_mass"]
    assert not t.possible_stale.any()


def test_mass_specific_metadata_can_detect_a_conflict_on_one_row():
    a = row()
    b = dict(
        a,
        host_logm=9.7,
        host_logm_z_hel=0.04,
        host_phot_ra=12.01,
        host_phot_dec=-10.0,
        host_ls_id="1234",
        host_requested_ls_id="1235",
    )
    t = compare([a], [b]).iloc[0]
    assert t.needs_review and not t.possible_stale
    assert {"fit_redshift_mismatch", "photometry_offset", "profile_mismatch"} <= set(t.comparison_flags.split("|"))
    assert t.fit_delta_z == pytest.approx(-0.04) and t.phot_offset_arcsec > 35.0


def test_incomplete_coordinates_are_not_a_zero_displacement():
    a = row()
    for v in (None, 91.0, -999.0, np.inf):
        r = compare([a], [dict(a, host_dec=v)]).iloc[0]
        assert np.isnan(r.shift_arcsec) and r.needs_review and not r.possible_stale
        assert "invalid_position" in r.comparison_flags


@pytest.mark.parametrize("bad", [-99.0, 0.0, 99.0, np.inf, None])
def test_empty_or_invalid_mass_is_not_evidence_for_a_carried_value(bad):
    t = compare([row(host_logm=bad)], [row(z=0.12, host_logm=bad)])
    assert not t.same_mass.any() and not t.possible_stale.any()
    assert t.delta_logm.isna().all()


@pytest.mark.parametrize("column", ["host_ls_id", "host_ps1_id"])
def test_exact_profiles_are_compared_before_an_outer_join(column):
    i = 2**56 + 1
    a = row(**{column: i})
    b = row(**{column: str(i + 1)})
    t = compare([a], [b, row("extra", **{column: ""})])
    assert t.loc["A", "possible_stale"] and "profile_changed" in t.loc["A", "comparison_flags"]
    assert not compare([a], [row(**{column: str(i)})]).needs_review.any()
    for bad in [float(i), "7.205759403792794e16"]:
        with pytest.raises(ValueError, match="id|ID|float"):
            compare([a], [row(**{column: bad})])


def test_declared_tolerances_and_missing_metadata():
    a = row(host_logm_dl_mpc=100.0)
    b = row(z=0.081, host_logm_dl_mpc=101.0)
    assert not compare([a], [b]).inputs_changed.any()
    assert compare([a], [b], z_limit=0.0005).possible_stale.all()
    assert compare([a], [b], distance_rtol=0.009).possible_stale.all()
    assert not compare([a], [dict(b, z=0.08, host_logm_dl_mpc=np.nan)]).inputs_changed.any()
    assert compare([a], [dict(b, z=0.14, host_logm=10.421)], mass_atol=0).same_mass.eq(False).all()
    assert not compare([row(z=-99.0)], [row(z=0.021)]).possible_stale.any()
    assert compare([row(host_logm_grade="bad")], [row(host_logm_grade="bad")]).needs_review.all()


def test_only_the_selected_mass_and_redshift_are_compared():
    a = row(event="0007", host_logm_pz=11.1, host_zspec=0.07)
    b = dict(a, host_logm_pz=9.0, host_zspec=0.09)
    t = compare([a], [b], key="event")
    assert list(t.index) == ["0007"] and not t.needs_review.any()


def test_inputs_need_an_unambiguous_key_and_known_units():
    a = row()
    for r in ([a, a], [row("")], [row(1.5)]):
        with pytest.raises(ValueError):
            compare(r, [a])
    for k in ("host_ra", "host_dec", "host_logm"):
        with pytest.raises(ValueError, match=k):
            compare([a], [{p: v for p, v in a.items() if p != k}])
    for k, v in [("match_arcsec", 0), ("z_limit", np.nan), ("mass_atol", -1.0), ("distance_rtol", True)]:
        with pytest.raises(ValueError, match=k):
            compare([a], [a], **{k: v})


def test_distance_claims_are_compared_only_when_for_the_same_mass():
    a = row(host_distance_mpc=112.0, host_logm_dl_mpc=116.0, host_logm_photometry="catalogues")
    r = compare([a], [a]).iloc[0]
    assert r.needs_review and "fit_distance_mismatch" in r.comparison_flags
    # A Taylor colour fallback can retain the SED attempt's independent distance in the card.
    b = dict(a, host_logm_photometry="colour")
    assert not compare([b], [b]).needs_review.any()


def test_requested_profile_without_measurement_is_visible_for_catalogue_masses():
    a = row(host_requested_ls_id="1234", host_logm_photometry="catalogues")
    r = compare([a], [a]).iloc[0]
    assert r.needs_review and "unverified_profile" in r.comparison_flags
    # Direct image photometry uses an aperture and can retain just the requested LS ID.
    b = dict(a, host_logm_photometry="images", host_phot_ra=12.0, host_phot_dec=-10.0)
    assert not compare([b], [b]).needs_review.any()


def test_empty_frames_and_numeric_key_preserve_exact_order():
    s = pd.DataFrame([row(2**57 + 7)], index=[5])
    out = C.compare_mass_tables(s.iloc[:0], s)
    assert out.name.iat[0] == 2**57 + 7 and out.row_status.iat[0] == "added"
    assert C.compare_mass_tables(s.iloc[:0], s.iloc[:0]).empty


def test_explicit_ra_and_redshift_bounds_are_not_wrapped_sentinels():
    a = row()
    t = compare([a], [dict(a, host_ra=-999.0, z=99.0)])
    assert not t.possible_stale.any()
    assert t.shift_arcsec.isna().all() and t.delta_z.isna().all()
    assert "invalid_position" in t.comparison_flags.iat[0]


@pytest.mark.parametrize("left,right", [("int64", "uint64"), ("Int64", "UInt64"), ("object", "object")])
def test_distinct_large_integer_keys_survive_mass_outer_join(left, right):
    i, j, high = 2**60 + 1, 2**60 + 2, 2**63 + 13
    a = pd.DataFrame([row(host_logm=8.1), row(host_logm=9.3), row(host_logm=11.2)])
    b = pd.DataFrame([row(host_logm=9.4), row(host_logm=10.9)])
    a["name"] = pd.Series([i, j, -1], dtype=left)
    b["name"] = pd.Series([j, high], dtype=right)
    out = C.compare_mass_tables(a, b)
    assert out.row_status.tolist() == ["paired", "added", "removed", "removed"]
    assert [int(k) for k in out.name] == [j, high, i, -1]
    assert all(isinstance(k, (int, np.integer)) for k in out.name)
    np.testing.assert_allclose(out.old_logm, [9.3, np.nan, 8.1, 11.2])
    np.testing.assert_allclose(out.new_logm, [9.4, 10.9, np.nan, np.nan])


def test_keys_keep_leading_zeroes_and_text_separate_from_integers():
    a = pd.DataFrame([row("040"), row("40"), row(40)])
    b = pd.DataFrame([row(40), row("040")])
    out = C.compare_mass_tables(a, b)
    assert out.name.tolist() == [40, "040", "40"]
    assert out.row_status.tolist() == ["paired", "paired", "removed"]


@pytest.mark.parametrize("invalid", [True, np.bool_(False), pd.Timestamp("2024-02-02"), b"1"])
def test_mass_comparison_refuses_keys_outside_text_or_integer(invalid):
    with pytest.raises(ValueError, match="key"):
        compare([row(invalid)], [row(1)])


def test_threshold_is_optional_and_separate_from_the_stale_mass_tolerance():
    a = [row("A", host_logm=10.), row("B", host_logm=9.9997), row("C", host_logm=10.0001)]
    b = [row("A", host_logm=10.0001), row("B", host_logm=10.), row("C", host_logm=9.9999)]
    assert "crosses_threshold" not in compare(a, b)
    t = compare(a, b, mass_threshold=10., export_digits=4)
    assert t.same_mass.all() and not t.possible_stale.any()
    assert t.mass_threshold.eq(10.).all()
    assert t.old_logm_above.tolist() == [False, False, True]
    assert t.new_logm_above.tolist() == [True, False, False]
    assert t.old_logm_at_threshold.tolist() == [True, False, False]
    assert t.new_logm_at_threshold.tolist() == [False, True, False]
    assert t.crosses_threshold.tolist() == [True, False, True]
    assert t.crosses_inclusive.tolist() == [False, True, True]
    assert t.crosses_after_rounding.tolist() == [False, False, False]
    assert t.comparison_flags.str.contains("mass_rounding").tolist() == [True, False, True]
    assert t.comparison_flags.str.contains("mass_at_threshold").tolist() == [True, True, False]
    assert not t.inputs_changed.any() and t.needs_review.all()


def test_threshold_rounding_counts_hidden_and_spurious_crossings():
    a = [row("lost", host_logm=9.809), row("new", host_logm=10.001),
         row("both", host_logm=10.002), row("far", host_logm=10.51)]
    b = [row("lost", host_logm=10.0031), row("new", host_logm=10.0095),
         row("both", host_logm=10.004), row("far", host_logm=10.54)]
    t = compare(a, b, mass_threshold=10, export_digits=4)
    assert t.crosses_threshold.tolist() == [True, False, False, False]
    assert t.crosses_after_rounding.tolist() == [False, True, False, False]
    assert t.old_rounding_flip.tolist() == [False, True, True, False]
    assert t.new_rounding_flip.tolist() == [True, False, True, False]
    assert t.needs_review.tolist() == [True, True, True, False]
    assert t.old_logm.tolist() == [9.809, 10.001, 10.002, 10.51]


def test_threshold_preserves_a_single_ulp_and_float_round_trip():
    cut = 9.7
    a = [row(host_logm=np.nextafter(cut, -np.inf))]
    b = [row(host_logm=np.nextafter(cut, np.inf))]
    v = compare(a, b, mass_threshold=cut, export_digits=np.int64(17))
    assert v.crosses_threshold.iat[0] and v.crosses_after_rounding.iat[0]
    assert not v.new_rounding_flip.iat[0] and not v.old_rounding_flip.iat[0]


def test_comparison_does_not_classify_limits_missing_bad_or_unaligned_scales():
    a = [row("old"), row("bad", host_logm_grade=" BAD "), row("weak", host_logm_grade="weak"),
         row("limit", host_logm_grid_upper=10.6), row("missing", host_logm=None),
         row("scale", host_logm_scale="scale a"), row("uncertain", host_logm_grade="pending")]
    b = [row(k, host_logm=9.4) for k in ("bad", "weak", "limit", "missing", "added", "uncertain")]
    b += [row("scale", host_logm=9.3, host_logm_scale="scale b")]
    v = compare(a, b, mass_threshold=10., export_digits=4)
    absent = ["old", "bad", "limit", "missing", "added", "scale", "uncertain"]
    assert v.loc[absent, ["crosses_threshold", "crosses_inclusive", "crosses_after_rounding"]].isna().all().all()
    assert v.loc[["bad", "limit", "missing", "uncertain", "added"], "old_logm_above"].isna().all()
    assert pd.isna(v.at["old", "new_logm_above"])
    assert v.at["weak", "crosses_threshold"] and "weak_mass" in v.at["weak", "comparison_flags"]
    assert v.at["weak", "old_logm_grade"] == "weak" and v.at["uncertain", "needs_review"]
    assert v.at["scale", "needs_review"] and "scale_changed" in v.at["scale", "comparison_flags"]
    assert v.crosses_threshold.dtype == pd.BooleanDtype()


@pytest.mark.parametrize("cut", [True, False, np.nan, np.inf, 0., 20., "10", [10.]])
def test_threshold_requires_a_finite_mass(cut):
    with pytest.raises(ValueError, match="mass_threshold"):
        compare([row()], [row()], mass_threshold=cut)


@pytest.mark.parametrize("digits", [True, 0, -1, 18, 1.5, "4"])
def test_export_digits_are_significant_digits(digits):
    with pytest.raises(ValueError, match="export_digits"):
        compare([row()], [row()], mass_threshold=10., export_digits=digits)


def test_rounding_requires_an_explicit_threshold():
    with pytest.raises(ValueError, match="mass_threshold"):
        compare([row()], [row()], export_digits=4)


def test_empty_comparison_with_cut():
    a = pd.DataFrame([row()]).iloc[:0]
    t = C.compare_mass_tables(a, a, mass_threshold=10., export_digits=4)
    assert t.empty and "crosses_after_rounding" in t

@pytest.mark.parametrize("value", [True, np.bool_(False), pd.Timestamp(5), np.timedelta64(7, "ns"), 8+2j])
def test_threshold_does_not_silently_read_wrong_mass_type(value):
    with pytest.raises(ValueError, match="host_logm"):
        compare([row(host_logm=value)], [row()], mass_threshold=10)


def test_threshold_does_not_accept_timedelta_as_count_or_key():
    with pytest.raises(ValueError, match="export_digits"):
        compare([row()], [row()], mass_threshold=10, export_digits=np.timedelta64(2, "ns"))
    frame = pd.DataFrame([row()])
    frame["name"] = pd.array([np.timedelta64(1, "s")], dtype=object)
    with pytest.raises(ValueError, match="key"):
        C.compare_mass_tables(frame, frame)


def test_threshold_refuses_key_shadowing_output_column():
    frame = pd.DataFrame([row()]).rename(columns={"name": "mass_threshold"})
    with pytest.raises(ValueError, match="key"):
        C.compare_mass_tables(frame, frame, key="mass_threshold", mass_threshold=10)

@pytest.mark.parametrize("cut", [9.3, 9.7, 10., 10.9])
def test_round_trip_text_masses_preserve_sides_and_ties(cut):
    lo, hi = np.nextafter(cut, -np.inf), np.nextafter(cut, np.inf)
    a = [row(host_logm=format(lo, ".17g")), row("na", host_logm="...")]
    b = [row(host_logm=format(hi, ".17g")), row("na", host_logm="")]
    t = compare(a, b, mass_threshold=cut, export_digits=17)
    assert t.at["A", "crosses_threshold"] and t.at["A", "crosses_inclusive"]
    assert t.at["A", "old_logm"] == lo and t.at["A", "new_logm"] == hi
    assert pd.isna(t.at["na", "crosses_threshold"])

@pytest.mark.parametrize("given", [.08, np.nan])
def test_redshift_used_for_the_mass_changes_with_the_same_or_missing_catalogue_z(given):
    a = row(z=given, host_logm_z_hel=.065)
    b = dict(a, host_logm_z_hel=.08)
    t = compare([a], [b]).iloc[0]
    assert t.inputs_changed and t.possible_stale and t.needs_review
    assert t.delta_z_used == pytest.approx(.015)
    assert "fit_redshift_changed" in t.comparison_flags.split("|")
    assert "fit_redshift_mismatch" not in t.comparison_flags
    if np.isfinite(given):
        assert t.old_fit_delta_z == pytest.approx(-.015) and t.fit_delta_z == 0. and t.delta_z == 0.
    else:
        assert np.isnan(t.old_fit_delta_z) and np.isnan(t.fit_delta_z) and np.isnan(t.delta_z)
    changed = compare([a], [dict(b, host_logm=10.30)]).iloc[0]
    assert changed.inputs_changed and not changed.possible_stale


def test_redshift_comparison_obeys_threshold_and_never_uses_unreported_fields():
    a = row(z=np.nan, host_logm_z_hel=.002, host_zspec=.03)
    b = dict(a, host_logm_z_hel=.003, host_zspec=.08)
    assert not compare([a], [b]).needs_review.any()
    assert compare([a], [b], z_limit=.0009).possible_stale.all()
    assert compare([a], [dict(b, host_logm_z_hel=-.002)]).possible_stale.all()
    for v in (np.nan, np.inf, -99., 99., None, ""):
        r = compare([a], [dict(b, host_logm_z_hel=v)]).iloc[0]
        assert not r.needs_review and np.isnan(r.delta_z_used)
    r = compare([a], [row(z=.09)]).iloc[0]
    assert not r.possible_stale and np.isnan(r.delta_z_used)


def test_distance_term_is_geometric_and_never_edits_masses_or_crossings():
    a = row(host_logm=9.95, host_logm_dl_mpc=50., host_logm_z_hel=.08)
    b = dict(a, host_logm_dl_mpc=100.)
    out = compare([a], [b], mass_threshold=10.).iloc[0]
    assert out.distance_term_dex == pytest.approx(np.log10(4.))
    assert out.delta_logm == 0. and out.possible_stale and not out.crosses_threshold
    assert out.delta_z_used == 0.
    assert compare([b], [a]).distance_term_dex.iloc[0] == pytest.approx(-np.log10(4.))
    changed = compare([a], [dict(b, host_logm=9.98, host_logm_z_hel=.06)]).iloc[0]
    assert changed.distance_term_dex == pytest.approx(np.log10(4.))
    assert changed.delta_z_used == pytest.approx(-.02) and changed.delta_logm == pytest.approx(.03)


def test_distance_term_requires_two_valid_recorded_fit_distances():
    a = row(host_logm_dl_mpc="80", host_distance_mpc=91.)
    for v in ("", np.inf, 0., -9., np.nan, None):
        b = row(host_logm_dl_mpc=v, host_distance_mpc=80.)
        t = compare([a], [b]).iloc[0]
        assert np.isnan(t.distance_term_dex) and not t.inputs_changed
    t = compare([a], [dict(a, host_logm_dl_mpc=81.), row("extra", host_logm_dl_mpc=90.)])
    assert t.loc["A", "distance_term_dex"] == pytest.approx(2*np.log10(81./80.))
    assert np.isnan(t.loc["extra", "distance_term_dex"])

@pytest.mark.parametrize("value", [True, np.bool_(True), pd.Timestamp("2024-01-01"), pd.Timedelta(seconds=2), 1.+2.j])
def test_non_measurement_metadata_cannot_invent_a_distance_or_a_redshift(value):
    a = row(z=.04, host_logm_z_hel=.04, host_logm_dl_mpc=55., host_logm_photometry="catalogues")
    b = row(z=value, host_logm_z_hel=value, host_logm_dl_mpc=value, host_logm_photometry="catalogues")
    r = compare([a], [b]).iloc[0]
    assert np.isnan(r.delta_z_used) and np.isnan(r.delta_z) and np.isnan(r.fit_delta_z)
    assert np.isnan(r.delta_dl_fraction) and np.isnan(r.distance_term_dex) and not r.possible_stale
    c = compare([a], [dict(a, host_distance_mpc=value)]).iloc[0]
    assert "fit_distance_mismatch" not in c.comparison_flags


def test_mixed_metadata_does_not_hide_real_measurements():
    x = pd.DataFrame([row(k, host_logm_z_hel=.04, host_logm_dl_mpc=50.) for k in ("A", "B", "C")])
    y = x.copy()
    y["host_logm_z_hel"] = pd.Series([False, ".07", .04], dtype="object")
    y["host_logm_dl_mpc"] = pd.Series([True, "55.", 50.], dtype="object")
    t = C.compare_mass_tables(x, y)
    assert t.possible_stale.tolist() == [False, True, False]
    assert t.delta_z_used.isna().tolist() == t.distance_term_dex.isna().tolist() == [True, False, False]

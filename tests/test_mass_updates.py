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

"""Unmeasured profile light must not win a tied group or supply a parent."""

import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H


def profiles(left=np.nan, right=50.0, z=(0.08, 0.08)):
    ra = [42.0, 42.0 + 3.0 / 3600.0]
    return pd.DataFrame(
        dict(ra=ra, dec=0.0, a_arcsec=1.0, q=0.65, pa_deg=12.0, flux=[left, right], zspec=z, source_id=[11, 22])
    )


def solve(t, *, tractor=False, reverse=False, extra=False, rule=H.NEARBY):
    if tractor:
        raw = t.assign(
            type="EXP",
            shape_e1=0.2,
            shape_e2=0.1,
            shape_r=t.a_arcsec,
            flux_r=t.flux,
            flux_ivar_r=[0.0, 1.0],
            z_spec=t.zspec,
            ls_id=t.source_id,
        )
        c = H.candidates_from_tractor(raw)
    else:
        c = H.candidates_from_profiles(t, 22.5, catalog="deep")
    votes = [H.Vote("cat", t.ra.iat[0], 0.0), H.Vote("image", t.ra.iat[1], 0.0)]
    if extra:
        votes.append(H.Vote("additional", t.ra.iat[0], 0.0))
    return H.decide(t.ra.iat[1], 0.0, 0.08, votes[::-1] if reverse else votes, [c], rules=rule)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rule", [H.RULES, H.NEARBY])
@pytest.mark.parametrize("left", [np.nan, np.inf, -np.inf])
def test_missing_flux_cannot_break_equal_support_in_its_favour(reverse, rule, left):
    d = solve(profiles(left), reverse=reverse, rule=rule)
    assert d.host.source_id == 22
    assert d.host.flux_r == 50.0


@pytest.mark.parametrize("right", [-0.01, 0.0, 50.0])
def test_zero_weight_tractor_flux_is_not_a_measurement(right):
    assert solve(profiles(400.0, right), tractor=True).host.source_id == 22


def test_same_information_still_uses_trust_order():
    for f in [np.nan, 30.0, -0.1]:
        assert solve(profiles(f, f)).host.source_id == 11
        assert solve(profiles(f, f), reverse=True).host.source_id == 22


def test_redshift_and_support_still_take_precedence():
    assert solve(profiles(z=(0.08, 0.3))).host.source_id == 11
    assert solve(profiles(), extra=True).host.source_id == 11


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_invalid_profile_measurements_are_missing(value):
    raw = profiles(value).assign(a_arcsec=[value, 1.0], sersic=[value, 1.5], flux_g=[-1.0, value], flux_z=[value, 1.0])
    c = H.candidates_from_profiles(raw, 22.5, catalog="deep")
    assert c.a.iat[0] == 0.5 and c.q.iat[0] == 1.0 and c.pa.iat[0] == 0.0
    assert c.type.iat[0] == "EXP"
    assert np.isnan(c.loc[0, ["r_half", "sersic", "flux_r", "flux_z"]].to_numpy(float)).all()
    assert c.flux_g.iat[0] == -1.0 and np.isnan(c.flux_g.iat[1])
    assert raw.flux.iat[0] == value and c.sersic.iat[1] == 1.5
    tractor = H.candidates_from_tractor(
        raw.assign(type="SER", shape_e1=0.25, shape_e2=0.15, shape_r=raw.a_arcsec, flux_r=raw.flux, galdepth_r=[value, 1.0])
    )
    assert np.isnan(tractor.loc[0, ["r_half", "sersic", "flux_r", "depth_r"]].to_numpy(float)).all()
    assert tractor.a.iat[0] == 0.5 and tractor.q.iat[0] == 1.0


def test_infinite_brightness_cannot_swallow_the_image_winner():
    t = profiles(np.inf).assign(a_arcsec=[10.0, 1.0])
    c = H.candidates_from_profiles(t, 22.5, catalog="deep")
    d = H.decide(t.ra.iat[1], 0.0, 0.08, [H.Vote("DLR", t.ra.iat[1], 0.0)], [c], rules=H.NEARBY)
    assert d.host.source_id == 22 and not d.host.promoted


def test_invalid_neighbour_cannot_trigger_the_blend_cut_or_parent_promotion():
    t = profiles(np.nan, 15.0)
    c = H.candidates_from_profiles(t, 22.5, catalog="deep")
    c.loc[0, "flux_r"] = np.inf  # third-party table in the common schema
    c.loc[0, "a"] = 8.0
    c.loc[1, "blend"] = 1.4
    v, _ = H.dlr_vote(t.ra.iat[1], 0.0, c, 0.08, rules=H.NEARBY, max_blend=1.0)
    assert v.ra == t.ra.iat[1]
    d = H.decide(t.ra.iat[1], 0.0, 0.08, [v], [c], rules=H.NEARBY)
    assert d.host.source_id == 22
    assert not d.host.promoted

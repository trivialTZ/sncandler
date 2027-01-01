"""A partial catalogue ellipse must not privilege a guessed direction on the sky."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H


def row(q, angle):
    return pd.DataFrame(dict(ra=[50.], dec=[0.], a_arcsec=[10.], q=[q], pa_deg=[angle]))


@pytest.mark.parametrize("angle", [np.nan, -np.inf, np.inf, None, pd.NA])
def test_missing_pa_is_round_in_all_large_galaxy_paths(angle):
    t = row(.1, angle)
    g = H.Galaxy(50., 0., isophote=(10., .1, angle))
    for a, b in ((50. + 8./3600, 0.), (50., 8./3600)):
        v = H.isophote_vote(a, b, t, reach=1.)
        assert v.ellipse == (10., 1., 0.)
        assert g.in_isophote(a, b)
        u = H.catalogued(a, b, .02, t).iloc[0]
        assert u.x == pytest.approx(.8)
        assert u.q == 1. and u.pa_deg == 0.


@pytest.mark.parametrize("ratio", [1.8, 0., -1., np.nan, np.inf, pd.NA])
def test_bad_axis_ratio_cannot_stretch_or_remove_a_catalogue_radius(ratio):
    t = row(ratio, 0.)
    g = H.Galaxy(50., 0., isophote=(10., ratio, 0.))
    for offset, hit in ((9., True), (14., False)):
        a = 50. + offset/3600
        assert (H.isophote_vote(a, 0., t, reach=1.) is not None) == hit
        assert g.in_isophote(a, 0.) == hit
        p = H.catalogued(a, 0., .01, t).iloc[0]
        assert p.q == 1.
        assert p.x == pytest.approx(offset/10.)


def test_atlas_omitted_and_masked_shape_columns():
    t = row(.1, 45.)
    a = 50. + 8./3600
    for cols in (["q"], ["pa_deg"], ["q", "pa_deg"]):
        assert H.isophote_vote(a, 0., t.drop(columns=cols), reach=1.).ellipse[1] == 1.
    for c in ("pa_deg", "q"):
        u = t.copy()
        u[c] = pd.array([pd.NA], dtype="Float64")
        assert H.isophote_vote(a, 0., u, reach=1.).ellipse[1] == 1.


@pytest.mark.parametrize("angle", [90., -90., 270.])
def test_valid_angle_keeps_catalogue_axes_and_units(angle):
    t = row(.1, angle)
    a = 50. + 8./3600
    assert H.isophote_vote(a, 0., t, reach=1.).ellipse == (10., .1, angle)
    assert H.isophote_vote(50., 8./3600, t, reach=1.) is None
    g = H.Galaxy(50., 0., isophote=(10., .1, angle))
    assert g.in_isophote(a, 0.) and not g.in_isophote(50., 8./3600)
    assert H.catalogued(50., 8./3600, .02, t).x.iat[0] == pytest.approx(8.)


def test_partial_geometry_does_not_change_valid_siblings_or_table():
    t = pd.concat([row(.3, pd.NA).astype({"pa_deg": "Float64"}), row(.5, 0.).assign(ra=50.01)], ignore_index=True)
    before = t.copy()
    assert H.isophote_vote(50.01, 5./3600, t).ellipse == (10., .5, 0.)
    assert H.isophote_vote(50., 5./3600, t).ellipse == (10., 1., 0.)
    pd.testing.assert_frame_equal(t, before)

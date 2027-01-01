"""Synthetic redshift windows and missing codes at the catalogue boundaries."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from sncandler import hosts as H, query as Q


def objects(z, error):
    return pd.DataFrame(dict(ra=150. + np.array([2., 5.]) / 3600., dec=0., z=[z, .02], z_err=[error, .0001], is_spec=True))


@pytest.mark.parametrize("error", [99., 999., "9999", np.inf, -99., None, "missing"])
def test_unknown_catalogue_error_cannot_admit_a_distant_redshift(error):
    t = objects(.25, error)
    vote = H.redshift_vote(150., 0., .02, t)
    assert vote.ra == t.ra.iat[1] and vote.zspec == .02
    assert H.redshift_vote(150., 0., .02, t.iloc[:1]) is None
    # No quoted error is required for a redshift consistent at the ordinary tolerance.
    assert H.redshift_vote(150., 0., .02, t.iloc[:1].assign(z=.019)).zspec == .019


@pytest.mark.parametrize("z", [99., 999., -9., -99., 20., -.005])
def test_missing_redshift_never_breaks_a_tie_or_excludes_a_galaxy(z):
    # The wider window is genuine at z=19.99, but z=20 is outside the supported range.
    transient = 19.99 if z == 20. else .02
    t = objects(z, .1).iloc[:1].assign(ra=150.)
    assert H.redshift_vote(150., 0., transient, t) is None
    assert H.redshift_state(z, .02) == "none"
    assert H.redshift_state(.02, z) == "no_transient_z"
    for source in ("spec", "distance"):
        big = t.assign(a_arcsec=8., z_kind=source)
        checked = H.catalogued(150., 0., .02, big)
        assert len(checked) == 1 and checked.zstate.iat[0] == "none"
        assert np.isnan(checked.z.iat[0]) and np.isnan(checked.zspec.iat[0])


def test_valid_broad_and_blueshifted_votes_are_not_lost():
    assert H.redshift_vote(150., 0., .02, objects(.08, .021)).zspec == .08
    assert H.redshift_vote(150., 0., .02, objects(.08, .002), z_err=.03).zspec == .08
    assert H.redshift_vote(150., 0., .001, objects(-.002, np.nan)).zspec == -.002
    assert H.redshift_state(-.002, .001) == "consistent"
    assert H.redshift_state(None, .02) == "none"
    assert H.redshift_state(.02, pd.NA) == "no_transient_z"


def test_redshift_window_still_permits_the_positional_exception():
    t = objects(99., 999.).iloc[:1].assign(ra=150., zflag="SSN")
    v = H.redshift_vote(150., 0., .02, t)
    assert v.ra == 150. and np.isnan(v.zspec)
    assert H.redshift_vote(150., 0., .02, t.assign(ra=150. + 5./3600)) is None


def test_masked_position_does_not_remove_a_good_catalogue_vote():
    t = objects(.02, .001).astype({"ra": "Float64", "dec": "Float64"})
    t.loc[0, "ra"] = pd.NA
    assert H.redshift_vote(150., 0., .02, t).ra == t.ra.iat[1]


def test_missing_glade_z_does_not_supersede_a_valid_local_match():
    pos = dict(ra=[150.], dec=[0.])
    leda = pd.DataFrame(dict(**pos, PGC=[1], OType="G", logD25=1., logR25=.3, PA=42., ANames="A"))
    glade = pd.DataFrame(dict(**pos, PGC=[1], HyperLEDA="A", zhelio=99., f_dL=3))
    mrs = pd.DataFrame(dict(**pos, cz=2100., n_cz="C", e_cz=25., r_cz=""))
    with patch.object(Q, "vizier", side_effect=[leda, glade, mrs]):
        out = Q.nearby_galaxies(150., 0., 900.)
    assert out.z_src.iat[0] == "2MRS"
    assert np.isclose(out.z.iat[0], 2100. / H.sky.C_KMS)

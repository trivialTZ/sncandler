"""SYNTHETIC. VizieR VII/237 gives PAs relative to B1950 north, with J2000 centres."""
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import FK4NoETerms, FK5, SkyCoord

from sncandler import hosts, query, sky


def projected(ra, dec, angle):
    """Transform a short segment along the actual axis, separately for each centre."""
    here = SkyCoord(ra, dec, unit="deg", frame=FK5(equinox="J2000"))
    old = here.transform_to(FK4NoETerms(equinox="B1950"))
    tip = old.directional_offset_by(np.asarray(angle) * u.deg, 3 * u.arcsec)
    return here.position_angle(tip.transform_to(here.frame)).deg % 180


def one(monkeypatch, ra, dec, pa):
    positions = pd.DataFrame(dict(PGC=[7011], OType="G", ra=ra, dec=dec, logD25=1., logR25=1., PA=pa, ANames="G"))
    monkeypatch.setattr(query, "vizier", lambda table, *a, **kw: positions if table=="VII/237" else pd.DataFrame())
    return query.nearby_galaxies(ra, dec).iloc[0]


@pytest.mark.parametrize("ra, dec, old", [(80., 55., 15.), (130., 75., 180.), (300., -60., 0.), (90., 89.9, 90.),
                                        (270., -89.7, 180.), (359.999, -.22, 125.), (.001, 75., 40.)])
def test_pgc_axis_at_a_j2000_centre(monkeypatch, ra, dec, old):
    g = one(monkeypatch, ra, dec, old)
    assert g.pa_deg == pytest.approx(projected(ra, dec, old), rel=0., abs=1e-6)
    assert g.ra == ra and g.dec == dec and g.pa_b1950_deg == old
    assert g.q == pytest.approx(.1) and g.a_arcsec == 30.


@pytest.mark.parametrize("bad", [np.nan, pd.NA, None, -99., 999., "bad"])
def test_missing_and_invalid_pgc_axes_remain_unknown(monkeypatch, bad):
    g = one(monkeypatch, 15., -45., bad)
    assert pd.isna(g.pa_deg)
    assert pd.isna(g.pa_b1950_deg)


def test_pgc_projection_is_applied_once_and_data_are_not_mutated(monkeypatch):
    ra, dec, old = 90., 89.9, 14.
    g = one(monkeypatch, ra, dec, old)
    # An object exactly one semimajor axis away along the J2000 major axis.
    sn = SkyCoord(ra, dec, unit="deg", frame="fk5").directional_offset_by(
        projected(ra, dec, old)*u.deg, 30*u.arcsec)
    t = pd.DataFrame([g])
    before = t.copy()
    c = hosts.catalogued(sn.ra.deg, sn.dec.deg, .01, t)
    assert c.x.iat[0] == pytest.approx(1., abs=1.e-8)
    pd.testing.assert_frame_equal(before, t)
    # Leaving the raw angle in the sky-plane calculation would place it outside the ellipse.
    x, y = sky.offsets(sn.ra.deg, sn.dec.deg, ra, dec)
    assert sky.ellipse_radius(x, y, 30., .1, np.radians(old)) > 9.


def test_cached_sky_table_already_in_j2000_is_consumed_as_is():
    g = pd.DataFrame([dict(ra=90., dec=89.9, name="G", q=.1, pa_deg=0., a_arcsec=30.)])
    c = hosts.catalogued(90., 89.9+30/3600, .01, g)
    assert c.x.iat[0] == pytest.approx(1.)

def test_b1950_axis_vectorization_masks_and_both_pairs_of_poles():
    from sncandler import frames

    ra_pole, dec_pole = frames._b1950_pole()
    ra = [80., 135., ra_pole, (ra_pole + 180.)%360., 14., 8., 12., 42.]
    dec = [-54., 38., dec_pole, -dec_pole, 90., -90., 12., np.nan]
    angle = np.ma.array([145., 35., 20., 100., 50., 41., 7., 10.], mask=[0, 0, 0, 0, 0, 0, 1, 0])
    pa = frames.b1950_axis(ra, dec, angle)
    np.testing.assert_allclose(pa[:2], projected(ra[:2], dec[:2], angle.data[:2]), atol=1.e-6, rtol=0.)
    assert np.isnan(pa[2:]).all()
    assert frames.b1950_axis(ra[0], dec[0], 145.+180) == pytest.approx(pa[0])
    assert frames.b1950_axis([], [], []).shape == (0,)

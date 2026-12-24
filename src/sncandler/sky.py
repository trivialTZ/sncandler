"""Sky geometry, cosmology and galaxy-ellipse helpers.  Pure functions, numpy only.

Units: degrees for positions, arcsec for separations and sizes, kpc for projected
lengths, Mpc for distances.  Position angles run from north through east.
"""
from __future__ import annotations

import numpy as np

from ._arrays import floats, strings

C_KMS = 299792.458
# Legacy Surveys RELEASE values observed by BASS / MzLS; all others (5000, 7000, 8000, 9010, 9012, 10000, 10002, 11010) are DECam
LS_NORTH_RELEASES = (4000, 6000, 8001, 9011, 11011)       # www.legacysurvey.org/release


# ------------------------------------------------------------------ positions
def unit_vectors(ra, dec):
    """Unit vectors (..., 3) for broadcast positions in degrees. One position returns (1, 3)."""
    r, d = np.broadcast_arrays(np.atleast_1d(floats(ra)), np.atleast_1d(floats(dec)))
    r = np.radians(np.where(np.isfinite(r), r, np.nan) % 360.)
    d = np.radians(np.where(np.abs(d) <= 90., d, np.nan))
    cd = np.where(np.abs(d) == np.pi / 2, 0., np.cos(d))
    return np.stack((cd * np.cos(r), cd * np.sin(r), np.sin(d)), axis=-1)


def chord(arcsec):
    """Chord length on the unit sphere for an angle in arcsec (for cKDTree queries)."""
    return 2 * np.sin(np.radians(np.asarray(arcsec, float) / 3600.0) / 2)


def chord_to_arcsec(d):
    return np.degrees(2 * np.arcsin(np.clip(np.asarray(d, float) / 2, 0, 1))) * 3600.0


def _arc(ra, dec, ra_c, dec_c):
    """Great-circle distance and tangent direction at the centre, including near the poles."""
    ra, d, ra_c, d0 = map(floats, (ra, dec, ra_c, dec_c))
    d = np.radians(np.where(np.abs(d) <= 90., d, np.nan))
    d0 = np.radians(np.where(np.abs(d0) <= 90., d0, np.nan))
    dr = np.radians((ra - ra_c + 180.) % 360. - 180.)
    cd = np.where(np.abs(d) == np.pi / 2, 0., np.cos(d))
    east = cd * np.sin(dr)
    # Use 1 - cos(dr) = 2 sin^2(dr/2) so sub-arcsec offsets keep their precision.
    h = 2 * cd * np.sin(dr / 2)**2
    north = np.sin(d - d0) + np.sin(d0) * h
    norm = np.hypot(east, north)
    dot = np.cos(d - d0) - np.cos(d0) * h
    return np.degrees(np.arctan2(norm, dot)) * 3600., norm, east, north


def offsets(ra, dec, ra_c, dec_c):
    """East and north in arcsec at the centre, with length equal to the great-circle distance."""
    sep, norm, east, north = _arc(ra, dec, ra_c, dec_c)
    scale = sep / np.where(norm > 0., norm, 1.)
    return scale * east, scale * north


def separation(ra, dec, ra_c, dec_c):
    """Great-circle separation in arcsec for positions in degrees."""
    return _arc(ra, dec, ra_c, dec_c)[0]


# ------------------------------------------------------------------ cosmology
class Cosmology:
    """Flat LCDM from a pre-computed table; avoids an astropy dependency in hot loops."""

    def __init__(self, H0=70.0, Om0=0.3, z_max=5.0, n=200001):
        if not (np.isfinite(H0) and H0 > 0 and np.isfinite(Om0) and Om0 >= 0 and np.isfinite(z_max) and z_max > 0):
            raise ValueError("give positive H0 and z_max, and a non-negative matter density")
        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("give at least two grid points")
        self.H0, self.Om0 = H0, Om0
        self._z = np.linspace(0.0, z_max, n)
        e = 1 / np.sqrt(Om0 * (1 + self._z) ** 3 + 1 - Om0)
        self._dm = np.concatenate([[0.0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(self._z))]) * C_KMS / H0

    def comoving_mpc(self, z):
        """Comoving distance in Mpc, nan outside the tabulated range [0, z_max]."""
        return np.interp(floats(z), self._z, self._dm, left=np.nan, right=np.nan)

    def luminosity_mpc(self, z_cmb, z_hel=None):
        """D_L = (1 + z_hel) D_M(z_cmb).  With one redshift given, it is used for both."""
        zh = floats(z_cmb if z_hel is None else z_hel)
        return (1 + np.where((zh > -1) & np.isfinite(zh), zh, np.nan)) * self.comoving_mpc(z_cmb)

    def mu(self, z_cmb, z_hel=None):
        """Distance modulus.  Keep the two redshifts apart: z_cmb sets the distance, z_hel the (1+z)."""
        dl = self.luminosity_mpc(z_cmb, z_hel)
        return 5 * np.log10(np.where(dl > 0., dl, np.nan)) + 25

    def kpc_per_arcsec(self, z):
        """Proper kpc per arcsec; nan where z <= 0 (a missing-value code, or a galaxy whose redshift is no distance)."""
        z = floats(z)
        z = np.where(z > 0, z, np.nan)
        return self.comoving_mpc(z) / (1 + z) * 1e3 * np.radians(1 / 3600.0)


COSMO = Cosmology()


# ------------------------------------------------------------------ galaxy ellipses
def tractor_ellipse(type_, shape_r, e1, e2, floor=0.5):
    """(a, q, pa_rad, measured) from Tractor shapes.

    a is the half-light semi-major axis in arcsec with a floor; q the axis ratio; pa_rad the
    position angle north through east, 0.5 * atan2(e2, e1).  Round where no shape was fitted.
    """
    t = strings(type_)
    r, e1, e2 = map(floats, (shape_r, e1, e2))
    r = np.where(np.isfinite(r), r, 0.)
    # A missing component does not constrain the position angle to an axis.
    known = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = np.where(known, e1, 0.), np.where(known, e2, 0.)
    e = np.minimum(np.hypot(e1, e2), 0.999)
    meas = np.isin(t, ["EXP", "DEV", "SER"]) & (r > 0) & (e > 0)
    q = np.where(meas, (1 - e) / (1 + e), 1.0)
    return np.maximum(r, floor), q, 0.5 * np.arctan2(e2, e1), meas


def ellipse_radius(dx_east, dy_north, a, q, pa_rad):
    """Elliptical radius in units of a (directional light radius, d_DLR, if a is a half-light radius).

    Getting the angle convention wrong is silent: round galaxies hide it.  This one
    (major axis = (sin pa, cos pa) in east, north) was checked against host shapes.
    """
    dx_east, dy_north, a, q, pa_rad = map(floats, (dx_east, dy_north, a, q, pa_rad))
    a = np.where((a > 0) & np.isfinite(a), a, np.nan)
    q = np.where((q > 0) & np.isfinite(q), q, np.nan)
    ux, uy = np.sin(pa_rad), np.cos(pa_rad)
    u = dx_east * ux + dy_north * uy
    v = -dx_east * uy + dy_north * ux
    return np.hypot(u / a, v / (a * q))


def sersic_light(flux, a, q, n, x):
    """Surface brightness (flux per arcsec^2) of a Sersic profile at elliptical radius x (half-light units)."""
    from scipy.special import gamma
    n = np.clip(n, 0.5, 6.0)
    b = 2 * n - 1 / 3 + 4 / (405 * n)
    x = np.maximum(x, 0.05)
    ie = flux / (2 * np.pi * a * a * q * n * np.exp(b) * b ** (-2 * n) * gamma(2 * n))
    return ie * np.exp(-b * (x ** (1 / n) - 1))

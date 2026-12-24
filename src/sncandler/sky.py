"""Sky geometry, cosmology and galaxy-ellipse helpers.  Pure functions, numpy only.

Units: degrees for positions, arcsec for separations and sizes, kpc for projected
lengths, Mpc for distances.  Position angles run from north through east.
"""
from __future__ import annotations

import numpy as np

C_KMS = 299792.458
# Legacy Surveys RELEASE values observed by BASS / MzLS; all others (5000, 7000, 8000, 9010, 9012, 10000, 10002, 11010) are DECam
LS_NORTH_RELEASES = (4000, 6000, 8001, 9011, 11011)       # www.legacysurvey.org/release


# ------------------------------------------------------------------ positions
def unit_vectors(ra, dec):
    """Unit vectors (n, 3) for positions in degrees; one of the two may be a single value."""
    r, d = np.broadcast_arrays(np.radians(np.atleast_1d(np.asarray(ra, float))), np.radians(np.atleast_1d(np.asarray(dec, float))))
    return np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]


def chord(arcsec):
    """Chord length on the unit sphere for an angle in arcsec (for cKDTree queries)."""
    return 2 * np.sin(np.radians(np.asarray(arcsec, float) / 3600.0) / 2)


def chord_to_arcsec(d):
    return np.degrees(2 * np.arcsin(np.clip(np.asarray(d, float) / 2, 0, 1))) * 3600.0


def offsets(ra, dec, ra_c, dec_c):
    """(east, north) offsets in arcsec of the point (ra, dec) from the centres (ra_c, dec_c)."""
    ra_c, dec_c = np.asarray(ra_c, float), np.asarray(dec_c, float)
    cosd = np.cos(np.radians(0.5 * (dec + dec_c)))
    dx = ((ra - ra_c + 180.0) % 360.0 - 180.0) * cosd * 3600.0
    return dx, (dec - dec_c) * 3600.0


def separation(ra, dec, ra_c, dec_c):
    """Small-angle separation in arcsec (good to better than 1e-4 within a degree, away from the poles)."""
    return np.hypot(*offsets(ra, dec, ra_c, dec_c))


# ------------------------------------------------------------------ cosmology
class Cosmology:
    """Flat LCDM from a pre-computed table; avoids an astropy dependency in hot loops."""

    def __init__(self, H0=70.0, Om0=0.3, z_max=5.0, n=200001):
        self.H0, self.Om0 = H0, Om0
        self._z = np.linspace(0.0, z_max, n)
        e = 1 / np.sqrt(Om0 * (1 + self._z) ** 3 + 1 - Om0)
        self._dm = np.concatenate([[0.0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(self._z))]) * C_KMS / H0

    def comoving_mpc(self, z):
        return np.interp(np.asarray(z, float), self._z, self._dm, right=np.nan)

    def luminosity_mpc(self, z_cmb, z_hel=None):
        """D_L = (1 + z_hel) D_M(z_cmb).  With one redshift given, it is used for both."""
        z_hel = z_cmb if z_hel is None else z_hel
        return (1 + np.asarray(z_hel, float)) * self.comoving_mpc(z_cmb)

    def mu(self, z_cmb, z_hel=None):
        """Distance modulus.  Keep the two redshifts apart: z_cmb sets the distance, z_hel the (1+z)."""
        return 5 * np.log10(self.luminosity_mpc(z_cmb, z_hel)) + 25

    def kpc_per_arcsec(self, z):
        """Proper kpc per arcsec; nan where z <= 0 (a missing-value code, or a galaxy whose redshift is no distance)."""
        z = np.asarray(z, float)
        z = np.where(z > 0, z, np.nan)
        return self.comoving_mpc(z) / (1 + z) * 1e3 * np.radians(1 / 3600.0)


COSMO = Cosmology()


# ------------------------------------------------------------------ galaxy ellipses
def tractor_ellipse(type_, shape_r, e1, e2, floor=0.5):
    """(a, q, pa_rad, measured) from Tractor shapes.

    a is the half-light semi-major axis in arcsec with a floor; q the axis ratio; pa_rad the
    position angle north through east, 0.5 * atan2(e2, e1).  Round where no shape was fitted.
    """
    t = np.char.strip(np.asarray(type_).astype(str))
    r = np.nan_to_num(np.asarray(shape_r, float))
    e1, e2 = np.nan_to_num(np.asarray(e1, float)), np.nan_to_num(np.asarray(e2, float))
    e = np.minimum(np.hypot(e1, e2), 0.999)
    meas = np.isin(t, ["EXP", "DEV", "SER"]) & (r > 0) & (e > 0)
    q = np.where(meas, (1 - e) / (1 + e), 1.0)
    return np.maximum(r, floor), q, 0.5 * np.arctan2(e2, e1), meas


def ellipse_radius(dx_east, dy_north, a, q, pa_rad):
    """Elliptical radius in units of a (directional light radius, d_DLR, if a is a half-light radius).

    Getting the angle convention wrong is silent: round galaxies hide it.  This one
    (major axis = (sin pa, cos pa) in east, north) was checked against host shapes.
    """
    ux, uy = np.sin(pa_rad), np.cos(pa_rad)
    u = dx_east * ux + dy_north * uy
    v = -dx_east * uy + dy_north * ux
    return np.sqrt((u / a) ** 2 + (v / (np.asarray(a) * q)) ** 2)


def sersic_light(flux, a, q, n, x):
    """Surface brightness (flux per arcsec^2) of a Sersic profile at elliptical radius x (half-light units)."""
    from scipy.special import gamma
    n = np.clip(n, 0.5, 6.0)
    b = 2 * n - 1 / 3 + 4 / (405 * n)
    x = np.maximum(x, 0.05)
    ie = flux / (2 * np.pi * a * a * q * n * np.exp(b) * b ** (-2 * n) * gamma(2 * n))
    return ie * np.exp(-b * (x ** (1 / n) - 1))

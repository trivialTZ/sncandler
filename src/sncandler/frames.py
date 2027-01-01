"""Redshift frames, distances and Milky Way dust: the small conversions that are easy to get silently wrong.

Conventions
    z_hel   as measured; use it for rest wavelengths, time dilation and the (1 + z) in D_L
    z_cmb   CMB frame; use it, or z_cosmo after a flow correction, for the distance
    E(B-V)  say which scale: 'sfd' is the SFD98 map value, 'sf11' is 0.86 times it
Never swap the two redshifts, and apply a dust correction once.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from ._arrays import floats
from .sky import C_KMS, _arc, unit_vectors

V_SUN, L_APEX, B_APEX = 369.82, 264.021, 48.253      # Planck 2018 solar dipole
SF11_SCALE = 0.86
_R_GAL = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                   [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
                   [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])


@lru_cache(maxsize=1)
def _b1950_pole():
    """B1950 north in J2000. Only the rotation of the axes is relevant here."""
    from astropy.coordinates import FK4NoETerms, FK5, SkyCoord

    north = SkyCoord(0., 90., unit="deg", frame=FK4NoETerms(equinox="B1950"))
    pole = north.transform_to(FK5(equinox="J2000"))
    return float(pole.ra.deg), float(pole.dec.deg)


def b1950_axis(ra, dec, pa_b1950):
    """Galaxy major axis in J2000, given its J2000 centre and B1950 angle in degrees.

    Angles run north through east modulo 180. Add the local bearing of the old
    pole in the new frame. A position angle at either frame's poles is undefined.
    No precession of the centre or elliptic aberration of the axes is needed.
    """
    _, norm, east, north = _arc(*_b1950_pole(), ra, dec)
    pa = floats(pa_b1950)
    defined = (norm > 1.e-12) & (np.abs(floats(dec)) < 90.) & np.isfinite(pa)
    return (np.where(defined, pa, np.nan) + np.degrees(np.arctan2(east, north))) % 180.


def galactic(ra, dec):
    """(l, b) in degrees from ICRS."""
    v = unit_vectors(ra, dec) @ _R_GAL.T
    return np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360, np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))


def _beta_apex(ra, dec):
    l, b = np.radians(L_APEX), np.radians(B_APEX)
    apex = np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
    return V_SUN / C_KMS * (unit_vectors(ra, dec) @ _R_GAL.T @ apex)


def zcmb(z_hel, ra, dec):
    """Heliocentric to CMB frame.  Toward the apex (ra 168, dec -7) z_cmb is LARGER than z_hel by 0.00123.

    Check that sign in any other code you use: reversed, it shifts every distance and host mass.
    The three arguments broadcast: one redshift with many positions gives one value per position.
    """
    zh = floats(z_hel)
    r = (1 + np.where(zh > -1, zh, np.nan)) / (1 - _beta_apex(ra, dec)) - 1
    return r if np.ndim(z_hel) or np.ndim(ra) or np.ndim(dec) else float(r[0])


def zhel(z_cmb, ra, dec):
    """Inverse of zcmb."""
    zc = floats(z_cmb)
    r = (1 + np.where(zc > -1, zc, np.nan)) * (1 - _beta_apex(ra, dec)) - 1
    return r if np.ndim(z_cmb) or np.ndim(ra) or np.ndim(dec) else float(r[0])


def zcosmo(z_cmb, v_pec_kms):
    """Remove a line-of-sight peculiar velocity (positive = receding), multiplicatively."""
    zc, v = floats(z_cmb), floats(v_pec_kms)
    return (1 + np.where(zc > -1, zc, np.nan)) / (1 + np.where(np.abs(v) < C_KMS, v, np.nan) / C_KMS) - 1


def sigma_mu_from_velocity(z, sigma_v_kms=250.0):
    """Distance-modulus scatter from peculiar velocities (low-z form). Requires a positive distance redshift."""
    z, sigma = floats(z), floats(sigma_v_kms)
    if np.any(sigma < 0):
        raise ValueError("give a non-negative velocity dispersion in km/s")
    return 5 / np.log(10) * sigma / (C_KMS * np.where((z > 0) & np.isfinite(z), z, np.nan))


def sigma_mu(z, sigma_v_kms=250.0, lensing=0.055):
    """Distance-modulus scatter (mag) that is not in a light-curve fit: peculiar velocities and gravitational lensing, in quadrature.

    lensing: mag per unit redshift.  0.055 is the scatter lensing x z of Jonsson et al. 2010 (MNRAS 405, 535; +0.039 -0.041; 175 supernovae
    below z 1).  Beyond z 1 the straight line is an extrapolation.  Velocities rule below z 0.18, lensing above: 0.036, 0.014 and
    0.055 mag at z 0.05, 0.2 and 1.  Lensing is skewed (most supernovae a little too faint, few much too bright); this is its width only.
    Neither term holds the error of a photometric redshift, which moves the fitted colour and width as well."""
    lens = floats(lensing)
    if np.any(lens < 0):
        raise ValueError("give a non-negative lensing scatter in mag per unit redshift")
    return np.hypot(sigma_mu_from_velocity(z, sigma_v_kms), lens * floats(z))


# ------------------------------------------------------------------ SFD98 maps
@lru_cache(maxsize=4)
def _sfd(hemi, d):
    from astropy.io import fits
    with fits.open(os.path.join(d, f"SFD_dust_4096_{hemi}.fits"), memmap=False) as h:
        hd = h[0].header
        return np.asarray(h[0].data, float), float(hd.get("LAM_SCAL", 2048)), float(hd.get("CRPIX1", 2048.5)), float(hd.get("CRPIX2", 2048.5))


def lambert_pixel(l_deg, b_deg, north, scale=2048.0, crpix1=2048.5, crpix2=2048.5):
    """0-based (x, y) pixel of galactic (l, b) in an SFD polar map (SFD98 Appendix C)."""
    n = 1.0 if north else -1.0
    l, b = np.radians(floats(l_deg)), np.radians(floats(b_deg))
    r = np.sqrt(1.0 - n * np.sin(b))
    return crpix1 - 1 + scale * r * np.cos(l), crpix2 - 1 - n * scale * r * np.sin(l)


def ebv(ra, dec, scale="sf11", sfd_dir=None):
    """Milky Way E(B-V) from the two 4096-pixel SFD98 maps, bilinear.

    Uses the direct Lambert formula.  Do NOT read these files through astropy WCS: their LAMBERT--X header is
    misread and every position returns a near-polar value of .01 to .04, which looks plausible and is wrong.
    Maps: sfd_dir or $SNCANDLER_SFD (legacy $SNIAKIT_SFD).  Without maps use query.irsa_ebv.
    """
    from . import _env
    d = sfd_dir or _env("SFD")
    if not d:
        raise FileNotFoundError("set SNCANDLER_SFD to the folder with SFD_dust_4096_{ngp,sgp}.fits, or use query.irsa_ebv")
    l, b = galactic(ra, dec)
    out = np.full_like(l, np.nan)
    for hemi, sel in (("ngp", b >= 0), ("sgp", b < 0)):
        if sel.any():
            img, s, c1, c2 = _sfd(hemi, str(d))
            x, y = lambert_pixel(l[sel], b[sel], hemi == "ngp", s, c1, c2)
            x, y = np.clip(x, 0, img.shape[1] - 1.000001), np.clip(y, 0, img.shape[0] - 1.000001)
            i, j = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy = x - i, y - j
            out[sel] = img[j, i] * (1 - fx) * (1 - fy) + img[j, i + 1] * fx * (1 - fy) + img[j + 1, i] * (1 - fx) * fy + img[j + 1, i + 1] * fx * fy
    out *= {"sfd": 1.0, "sf11": SF11_SCALE}[scale]
    return out if np.ndim(ra) or np.ndim(dec) else float(out[0])


# A_b / E(B-V)_SFD98 for R_V = 3.1, Fitzpatrick 1999 (Schlafly & Finkbeiner 2011, Table 6; Legacy Surveys DR9/DR10 for decam and WISE).
# They already contain the 0.86: multiply by the 'sfd' value, not the 'sf11' one.
# Roman and Euclid are not in that table: the same law through the curves of hostsed for a galaxy spectrum at z 0, times 1.032 to stand on
# the table's scale (the same computation then meets its six LSST values to 0.6 %).  The source matters in the two very broad bands
# only: a 7000 K star gives 9 % more in F146 and 2 % more in Euclid VIS.
A_PER_EBV_SFD = {"sdss_u": 4.239, "sdss_g": 3.303, "sdss_r": 2.285, "sdss_i": 1.698, "sdss_z": 1.263,
                 "ps1_g": 3.172, "ps1_r": 2.271, "ps1_i": 1.682, "ps1_z": 1.322, "ps1_y": 1.087,
                 "decam_g": 3.214, "decam_r": 2.165, "decam_i": 1.592, "decam_z": 1.211, "decam_y": 1.064,
                 "lsst_u": 4.145, "lsst_g": 3.237, "lsst_r": 2.273, "lsst_i": 1.684, "lsst_z": 1.323, "lsst_y": 1.088,
                 "roman_f062": 2.253, "roman_f087": 1.330, "roman_f106": 0.957, "roman_f129": 0.681, "roman_f146": 0.643,
                 "roman_f158": 0.492, "roman_f184": 0.390, "roman_f213": 0.319,
                 "euclid_vis": 1.846, "euclid_y": 0.922, "euclid_j": 0.624, "euclid_h": 0.419,
                 "wise_w1": 0.184, "wise_w2": 0.113, "wise_w3": 0.0241, "wise_w4": 0.00910,
                 "2mass_j": 0.723, "2mass_h": 0.460, "2mass_k": 0.310}


def mw_extinction(band, ebv_sfd):
    """A_band in magnitudes from the SFD98-scale E(B-V).  Galaxy-like spectra only; a supernova needs its own spectrum folded in.
    Bands: SDSS, Pan-STARRS, DECam, LSST, Roman, Euclid, 2MASS and WISE (the keys of A_PER_EBV_SFD, such as lsst_g, roman_f106, euclid_vis)."""
    return A_PER_EBV_SFD[band] * floats(ebv_sfd)


# ------------------------------------------------------------------ air and vacuum wavelengths
def refractive_index(lam_A):
    """Air index (Edlen 1966 / Morton 1991 form used by SDSS); good for either frame to 1e-8 above
    3300 A and to 4e-8 (1e-4 A) at 2100 A."""
    lam = floats(lam_A)
    s2 = (1e4 / np.where(lam > 0, lam, np.nan)) ** 2
    return 1 + 1e-8 * (8342.13 + 2406030 / (130 - s2) + 15997 / (38.9 - s2))


def air_to_vac(lam_air):
    """Angstrom in, Angstrom out, valid above 2000 A."""
    return floats(lam_air) * refractive_index(lam_air)


def vac_to_air(lam_vac):
    """Inverse of air_to_vac (better than 1e-6 A)."""
    vac = floats(lam_vac)
    air = vac / 1.00028
    for _ in range(4):
        air = vac / refractive_index(air)
    return air

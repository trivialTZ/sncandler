"""Signed parallax and two-sided proper motion for catalogue matches and image masks.

These are screening statistics. The two proper motion components are combined in quadrature
without a covariance term. When only one is available its absolute significance is a lower bound.
"""

import numpy as np

from ._arrays import floats, strings


def finite(values):
    x = floats(values)
    return np.where(np.isfinite(x), x, np.nan)


def significance(value, error):
    """Signed value/error. Unavailable measurements must not trigger the stellar cut."""
    x, e = finite(value), finite(error)
    with np.errstate(over="ignore", under="ignore"):
        return finite(np.divide(x, e, out=np.full_like(x, np.nan), where=e > 0))


def motion(x, y):
    """Proper motion S/N from the available signed component significances."""
    x, y = finite(x), finite(y)
    with np.errstate(over="ignore"):
        length = np.hypot(np.nan_to_num(x), np.nan_to_num(y))
    return np.where(np.isfinite(x) | np.isfinite(y), finite(length), np.nan)


def tractor_significance(table):
    """pmra, pmdec and parallax S/N in a possibly sparse Legacy Surveys table."""
    def snr(key):
        weight = key + "_ivar"
        if key not in table or weight not in table:
            return np.full(len(table), np.nan)
        x, iv = finite(table[key]), finite(table[weight])
        with np.errstate(over="ignore", under="ignore"):
            return finite(x * np.sqrt(np.where(iv > 0, iv, np.nan)))
    return snr("pmra"), snr("pmdec"), snr("parallax")


def unfitted_gaia(table):
    """Gaia PSFs retained without an optical model in a Legacy Surveys cone.

    The released optical fluxes can be positive stellar colour transformations even with
    NOBS > 0. Require explicit zero weights in every expected band. FITBITS.FROZEN
    alone is neither necessary nor sufficient. This says nothing about stellar motion.
    https://www.legacysurvey.org/dr10/description/ (retained Gaia sources).
    """
    required = ("type", "ref_cat", "flux_ivar_g", "flux_ivar_r", "flux_ivar_z")
    if not len(table) or any(k not in table for k in required):
        return np.zeros(len(table), bool)
    mask = (strings(table["type"]) == "PSF") & np.isin(strings(table["ref_cat"]), ["G2", "GE", "G3"])
    if not mask.any():
        return mask
    for b in "grz":
        mask &= floats(table["flux_ivar_" + b]) == 0
    if not mask.any():
        return mask
    release = floats(table["release"]) if "release" in table else np.full(len(table), np.nan)
    # DR9 (both hemispheres) and DR11 north have no i. In a stacked table the
    # column may be present but empty. Do not ignore a positive weight.
    no_i = np.isin(release, [9010, 9011, 9012, 11011])
    i = floats(table["flux_ivar_i"]) if "flux_ivar_i" in table else np.full(len(table), np.nan)
    return mask & ((i == 0) | (no_i & np.isnan(i))) & (np.isnan(release) | ((release >= 9000) & (release < 12000)))

"""Spatial covariance for MaNGA DRP LOGCUBE aperture spectra.

See the SDSS DR17 'Working with MaNGA Data' guide. The FITS table
coordinates are (x, y). Astropy cube axes are (wavelength, y, x).
"""
import re

import numpy as np
from scipy.sparse import csr_matrix


def _index(table, field, size, name):
    v = np.asarray(table[field])
    if v.ndim != 1 or v.dtype.kind not in "iu" or np.any(v < 0) or np.any(v >= size):
        raise ValueError(f"{name} invalid pixel index in {field}")
    return v.astype(np.int64)


def _matrix(hdu, index, count, name):
    """Select the aperture's principal submatrix, expanding either triangle once."""
    h, data = hdu.header, hdu.data
    if str(h.get("COVTYPE", "")).strip().lower() not in ("correlation", "correlation matrix", "corr"):
        raise ValueError(f"{name} must contain correlation coefficients")
    shape = re.fullmatch(r"\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*", str(h.get("COVSHAPE", "")))
    if not shape or tuple(map(int, shape.groups())) != (index.size, index.size):
        raise ValueError(f"{name} COVSHAPE does not match the cube")
    ny, nx = index.shape
    try:
        i = index[_index(data, "INDXI_C2", ny, name), _index(data, "INDXI_C1", nx, name)]
        j = index[_index(data, "INDXJ_C2", ny, name), _index(data, "INDXJ_C1", nx, name)]
        rho = np.asarray(data["RHOIJ"], float)
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"{name} requires DRP spatial correlation columns") from e
    if rho.shape != i.shape or not np.isfinite(rho).all() or np.any(np.abs(rho) > 1.+1.e-6):
        raise ValueError(f"{name} invalid correlation coefficients")
    keep = (i >= 0) & (j >= 0)
    i, j, rho = i[keep], j[keep], np.clip(rho[keep], -1., 1.)
    if np.any(abs(rho[i == j]-1.) > 1.e-6):
        raise ValueError(f"{name} diagonal must be unity")
    rho[i == j] = 1.
    keys = np.minimum(i, j)*count+np.maximum(i, j)
    order = np.argsort(keys)
    same = np.diff(keys[order]) == 0
    if np.any(same):
        p, q = order[:-1][same], order[1:][same]
        if np.any(i[p] == i[q]) or np.any(same[:-1] & same[1:]):
            raise ValueError(f"{name} duplicate entries")
        if np.any(abs(rho[p]-rho[q]) > 1.e-6):
            raise ValueError(f"{name} asymmetric entries")
        order = order[np.r_[True, ~same]]
    i, j, rho = i[order], j[order], rho[order]
    off = i != j
    a, b = np.r_[i, j[off]], np.r_[j, i[off]]
    return csr_matrix((np.r_[rho, rho[off]], (a, b)), shape=(count, count))


def project(cube, ys, xs, weighted_sigma):
    """Variance of a weighted sum at each wavelength, with support and edge masks.

    Linear interpolation is on correlations, with variances measured
    separately at each wavelength. A missing diagonal means no support
    for a contributing spaxel. Never replace it with independence.
    """
    hdul = cube.get("hdul")
    if cube["instrument"] != "MaNGA" or hdul is None:
        raise ValueError("drp covariance requires an open MaNGA LOGCUBE")
    wave = np.asarray(cube["wave_vac"], float)
    index = np.full(cube["data"].shape[1:], -1, dtype=np.int64)
    index[ys, xs] = np.arange(len(ys))
    blocks = []
    for band in "GRIZ":
        name = band+"CORREL"
        try:
            hdu = hdul[name]
            ref = float(hdu.header["BBWAVE"])
        except (KeyError, TypeError, IndexError, ValueError) as e:
            raise ValueError(f"MaNGA covariance requires {name} with BBWAVE") from e
        blocks.append((name, ref, hdu))
    knots = np.array([ref for name, ref, hdu in blocks])
    if not np.isfinite(knots).all() or knots[0] <= 0. or np.any(np.diff(knots) <= 0.):
        raise ValueError("invalid MaNGA covariance wavelengths")
    edge = (wave < knots[0]) | (wave > knots[-1])
    variance = np.zeros_like(wave)
    supported = np.isfinite(wave) & (weighted_sigma > 0.).any(axis=1)
    chunk = max(1, 262144//len(ys))
    # The quadratic form is linear in the matrix. Project one sparse
    # matrix at a time so no wavelength-by-pixel-by-pixel cube is needed.
    for k, (name, _, hdu) in enumerate(blocks):
        matrix = _matrix(hdu, index, len(ys), name)
        mix = np.interp(wave, knots, np.eye(len(knots))[k])
        missing = matrix.diagonal() == 0.
        rows = np.flatnonzero(mix > 0.)
        for start in range(0, len(rows), chunk):
            sel = rows[start:start+chunk]
            vec = weighted_sigma[sel]
            if missing.any():
                supported[sel] &= ~(vec[:, missing] > 0.).any(axis=1)
            quadratic = np.einsum("ij,ji->i", vec, matrix @ vec.T)
            if np.any(supported[sel] & (quadratic < 0.)):
                raise ValueError(f"{name} gives negative aperture variance")
            variance[sel] += mix[sel]*quadratic
    supported &= np.isfinite(variance) & (variance > 0.)
    return np.where(supported, variance, np.nan), supported, edge, knots.tolist()

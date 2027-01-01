"""Host-galaxy spectra: read them into one table, measure emission lines and absorption indices, derive dust,
metallicity, star-formation rate and class, and handle fibre and IFU apertures.

Frames and units.  Reader tables hold OBSERVED VACUUM wavelengths (A), flux density in the release's unit
(attrs['flux_unit'] in erg/s/cm2/A: SDSS, DESI, MaNGA 1e-17; MUSE 1e-20; CALIFA 1e-16; OzDES and many slit spectra
relative, None), ivar (0 = do not use) and the instrumental FWHM (A, observed; nan where not released); attrs['frame_in']
says whether the file was air or vacuum.  Measurement runs in the REST AIR frame (every line and band here is defined in
air) at the HELIOCENTRIC redshift; distances use z_cmb.  Line fluxes equal observed line fluxes; EWs are rest-frame A,
emission positive (MPA-JHU EQW has the opposite sign).

Choices.  Lines: linear continuum x fixed Balmer troughs + Gaussians with one velocity and width per complex, (dv, sigma) grid then
least squares, errors = Jacobian covariance x max(1, chi2_nu), negative fluxes kept; weak
complexes (combined S/N < 5) get fixed kinematics; [S II] is a third complex.  Indices: written as a linear operator, so
errors are exact.  Stellar continuum (optional): a two-step pPXF fit.  Dust: Case B 2.86 with CCM89 R_V 3.1.

Checked (docs/VALIDATION.md, same photons as the released values): 40 SDSS DR17 spectra against MPA-JHU DR8:
Dn4000 -0.002 (NMAD 0.0015), Lick indices within 0.002 A; with the pPXF continuum log Ha/Hb +0.008 (NMAD 0.021),
[N II]/Ha +0.010, [N II]/[S II] -0.002, EW(Ha) +0.07 A.  164 DESI DR1 hosts against the DR1 emfit VAC (pPXF continuum):
Ha -0.002 dex, Hb -0.013 dex, log Ha/Hb +0.003 (NMAD 0.034).
SYNTHETIC: flux pull SD 0.95-0.98, no false 3-sigma detection in 900 empty lines.

Lessons
  * A fibre spectrum is not the supernova site: the 3" SDSS fibre holds about a fifth of a typical host's r light,
    the smaller BOSS and DESI fibres a tenth or less.
  * The local continuum under-corrects Hbeta absorption: log Ha/Hb +0.145 above MPA-JHU.  Use stellar_continuum before a
    Balmer decrement or SFR; the local fit is fine for [N II]/[S II] (+0.02) and detections.
  * Quantities that share a line share its noise: N2 metallicity and Balmer E(B-V) anti-correlate through Halpha; a
    dust-corrected SFR scales as Ha^3.36 Hb^-2.36 (CCM89).  Propagate with log_combo and the line covariance.
  * SDSS DR17 spectra are 0.105-0.125 dex brighter than the spectra MPA-JHU DR8 measured (two random sets of 40 and 70
    galaxies): compare ratios and EWs, not fluxes.
  * Raw HdeltaA holds Hdelta emission (-0.73 A in star-forming hosts): add hdelta_infill.  Free line kinematics on noise
    chase noise peaks (pulls 1.6 on empty spectra): hence the S/N rule.  An additive "+2 A x continuum" absorption
    correction over-corrects narrow lines; detections are decided without the assumed trough.
  * SPARCL moved to https://astrosparcl.datalab.noirlab.edu/api and its DESI-DR1 records now carry wave_sigma (per-pixel
    LSF sigma, A): read_desi uses it.  On one real target it is 3.7 % sharper than the coadd's resolution matrix (median;
    1.6 vs 1.7 A FWHM near 4000 A), flux and ivar identical.  The older lesson "SPARCL has no LSF, nominal R 3000 is
    1.15-1.26 x too sharp" holds for records without wave_sigma only.  OzDES DR2 combined spectra are relative flux
    without variance; MUSE archive WCS was off by 0.4-2.9": register a cube before choosing a site.
  * The pPXF data repository's FSPS npz is in VACUUM wavelengths (E-MILES and GALAXEV in air).  Read as air it shifts
    the stellar velocity by -83 km/s and leaves Balmer residuals; template_air_lam detects the frame from the Balmer
    minima and stellar_continuum / starpop.Templates / ssp_continuum convert (fixed 2026-12-17).
  * LAMOST DR10 FITS come gzipped from its server; Data Central (6dFGS, OzDES, GAMA) datalink FITS URLs hold a session id
    that expires: refetch the datalink, not the stale URL.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from ._arrays import floats, median_nearest, unsafe_float_id
from scipy.optimize import least_squares, lsq_linear
from scipy.sparse import csr_matrix
from scipy.special import erf, ndtri
from scipy.stats import ncx2

from . import _aperture, dustlaw
from .frames import air_to_vac, refractive_index, vac_to_air
from .sky import C_KMS, COSMO

FWHM = 2.3548200450309493
MPC_CM = 3.0856775814913673e24
LAM = dict(Hdelta=4101.73, Hgamma=4340.46, Hbeta=4861.33, OIII4959=4958.91, OIII5007=5006.84, NII6548=6548.05,
           Halpha=6562.80, NII6584=6583.45, SII6716=6716.44, SII6731=6730.82)          # rest AIR, A
R_NII, R_OIII = 2.96, 2.98                                                            # 6584/6548, 5007/4959
CASE_B = dict(Halpha=2.86, Hgamma=0.468, Hdelta=0.259)                                # relative to Hbeta
COMPLEXES = {"red": ((6490.0, 6640.0), {"Halpha": [("Halpha", 1.0)], "NII6584": [("NII6584", 1.0), ("NII6548", 1 / R_NII)]}),
             "blue": ((4810.0, 5040.0), {"Hbeta": [("Hbeta", 1.0)], "OIII5007": [("OIII5007", 1.0), ("OIII4959", 1 / R_OIII)]}),
             "sii": ((6680.0, 6770.0), {"SII6716": [("SII6716", 1.0)], "SII6731": [("SII6731", 1.0)]})}
EW_SIDEBANDS = {"Halpha": ((6480.0, 6510.0), (6620.0, 6650.0)), "NII6584": ((6480.0, 6510.0), (6620.0, 6650.0)),
                "Hbeta": ((4801.33, 4831.33), (4891.33, 4921.33)), "OIII5007": ((4970.0, 4990.0), (5025.0, 5045.0)),
                "SII6716": ((6680.0, 6700.0), (6750.0, 6770.0)), "SII6731": ((6680.0, 6700.0), (6750.0, 6770.0))}
GAS_MASK_AIR = (3726.03, 3728.82, 3797.90, 3835.38, 3868.76, 3889.05, 3967.47, 4068.60, 4076.35, 4101.73, 4340.46,
                4363.21, 4471.50, 4685.68, 4861.32, 4958.91, 5006.84, 5875.62, 6300.30, 6363.80, 6548.05, 6562.80,
                6583.45, 6678.15, 6716.44, 6730.82)                                  # masked in stellar fits
FIBRE_RADIUS = {"sdss": 1.5, "boss": 1.0, "desi": 0.75, "ozdes": 1.05}               # arcsec
BRIGHTSKY = 1 << 23
MIN_COMPLETENESS = 0.95                                 # fraction of aperture weight with usable spaxels per wavelength


# ------------------------------------------------------------------ wavelength frames
def rest_frame(table, z, *extra):
    """(lam_rest_air, flux, var, good, *extra) for z_hel; densities per rest-air A, var nan where not good."""
    w = table["wave_vac"].to_numpy(float)
    lam = vac_to_air(w / (1 + z))
    jac = np.gradient(w) / np.gradient(lam)
    f, iv = table["flux"].to_numpy(float), table["ivar"].to_numpy(float)
    good = np.isfinite(f) & np.isfinite(iv) & (iv > 0)
    var = np.where(good, jac ** 2 / np.where(good, iv, 1.0), np.nan)
    return (lam, f * jac, var, good) + tuple(np.asarray(e, float) * jac for e in extra)


# ------------------------------------------------------------------ readers -> one table
def _table(wave_vac, flux, ivar, fwhm, **attrs):
    flux, ivar = floats(flux), floats(ivar)
    good = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    t = pd.DataFrame(dict(wave_vac=wave_vac, flux=flux, ivar=np.where(good, ivar, 0.0), fwhm=fwhm))
    t.attrs.update(attrs)
    return t


def read_sdss(path):
    """SDSS / BOSS spec(-lite) file.  ivar is set to 0 where ivar <= 0 or BRIGHTSKY (and_mask bit 23) is set: the
    SDSS rule.  FWHM = 2.3548 wdisp lambda ln10 1e-4 (wdisp in 1e-4 dex pixels); lambda/2000 where wdisp is missing."""
    from astropy.io import fits
    with fits.open(path) as h:
        d, s = h[1].data, (h[2].data if len(h) > 2 else None)
        w = 10 ** d["loglam"].astype(float)
        iv = np.where((d["and_mask"].astype(np.int64) & BRIGHTSKY) == 0, d["ivar"].astype(float), 0.0)
        fw = FWHM * d["wdisp"].astype(float) * w * np.log(10) * 1e-4
        fw = np.where(np.isfinite(fw) & (fw > 0), fw, w / 2000.0)
        meta = {k: s[k][0] for k in ("Z", "PLUG_RA", "PLUG_DEC", "RUN2D") if s is not None and k in s.names}
    boss = str(meta.get("RUN2D", "26")).startswith("v")
    return _table(w, d["flux"].astype(float), iv, fw, frame_in="vacuum", flux_unit=1e-17, source="BOSS" if boss else "SDSS",
                  fibre_radius=FIBRE_RADIUS["boss" if boss else "sdss"], **{k.lower(): v for k, v in meta.items()})


def _desi_targetid(value):
    """Check at the original precision, before int() can truncate or hide lost bits."""
    if isinstance(value, str):
        s = value.strip()
        ok = s.isascii() and (s[1:] if s[:1] in ("+", "-") else s).isdecimal()
    elif isinstance(value, (float, np.floating)):
        ok = np.isfinite(value) and not unsafe_float_id(value) and value == np.trunc(value)
    else:
        ok = isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
    if ok and -(2**63) <= int(value) < 2**63:
        return int(value)
    raise ValueError("targetid must be an exact signed 64-bit integer. Use integer or decimal text for large IDs.")


def _desi_wave(values):
    w = floats(values)
    if w.ndim != 1 or len(w) < 2 or not (np.isfinite(w) & (w > 0)).all() or not (np.diff(w) > 0).all():
        raise ValueError("DESI wavelength must be a finite, positive, strictly increasing vector")
    return w


def _desi_pixels(values, key, w):
    a = floats(values)
    if a.shape != w.shape:
        raise ValueError(f"DESI {key} must have one value per wavelength")
    return a


def read_desi(path, targetid=None, resolution=None):
    """DESI public (EDR / DR1) spectrum. For a healpix coadd FITS give the exact targetid. B, R and Z arms
    are merged by inverse variance on their common grid, FWHM from the second moment of the resolution kernel.
    For a SPARCL record (JSON file or dict) provide wavelength, flux, ivar, mask and optional wave_sigma.
    If targetid is requested the record must have that targetid. The separate specid identifies a spectrum.
    FWHM = 2.3548 wave_sigma (Gaussian sigma in A), else from resolution R (lambda / R), else nan.
    Masked or invalid flux and non-positive or non-finite inverse variance carry zero weight."""
    p = path if isinstance(path, dict) else Path(path)
    if isinstance(p, dict) or p.suffix == ".json":
        d = p if isinstance(p, dict) else json.loads(p.read_text())
        tid = _desi_targetid(d["targetid"]) if d.get("targetid") is not None else None
        if targetid is not None:
            if tid is None:
                raise ValueError("Cannot confirm targetid in a SPARCL record without targetid")
            if tid != _desi_targetid(targetid):
                raise KeyError(f"targetid {targetid} requested, found {tid}")
        w = _desi_wave(d["wavelength"])
        f, iv, mask = (_desi_pixels(d[k], k, w) for k in ("flux", "ivar", "mask"))
        iv = np.where(mask == 0, iv, 0.0)
        if d.get("wave_sigma") is not None:
            sigma = _desi_pixels(d["wave_sigma"], "wave_sigma", w)
            fw = FWHM * np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)
        elif resolution is not None:
            if not np.isscalar(resolution) or not np.isfinite(resolution) or resolution <= 0:
                raise ValueError("DESI resolution must be a positive finite resolving power")
            fw = w / resolution
        else:
            fw = np.full(w.size, np.nan)
        return _table(w, f, iv, fw, frame_in="vacuum", flux_unit=1e-17, source="DESI",
                      fibre_radius=FIBRE_RADIUS["desi"], targetid=tid, specid=d.get("specid"), z=d.get("redshift"),
                      lsf="wave_sigma" if d.get("wave_sigma") is not None else ("nominal R" if resolution is not None else "none"))
    from astropy.io import fits
    tid = _desi_targetid(targetid)
    with fits.open(p, memmap=True) as h:
        ids = np.asarray(h["FIBERMAP"].data["TARGETID"])
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids.dtype.kind == "u" and np.any(ids > np.iinfo(np.int64).max)):
            raise ValueError("FIBERMAP targetid must be a vector of exact 64-bit integers")
        r = np.flatnonzero(ids.astype(np.int64, copy=False) == tid)
        if r.size != 1:
            raise KeyError(f"targetid {tid} found {r.size} times")
        arms = []
        for cam in "BRZ":
            w = _desi_wave(h[f"{cam}_WAVELENGTH"].data)
            if np.any(np.diff(np.round(w, 3)) <= 0):
                raise ValueError(f"DESI {cam} wavelength grid has duplicates within 0.001 A precision")
            arrays = []
            for col in ("FLUX", "IVAR", "MASK"):
                key = f"{cam}_{col}"
                a = h[key].data
                if a.shape != (len(ids), len(w)):
                    raise ValueError(f"DESI {key} must match FIBERMAP and wavelength dimensions")
                arrays.append(np.asarray(a[r[0]], float))
            f, iv, mask = arrays
            data = h[f"{cam}_RESOLUTION"].data
            if data.ndim != 3 or data.shape[0] != len(ids) or data.shape[2] != len(w) or data.shape[1] % 2 == 0:
                raise ValueError(f"DESI {cam}_RESOLUTION must match FIBERMAP and wavelength with an odd number of diagonals")
            R = np.clip(np.asarray(data[r[0]], float), 0, None)
            off = np.arange(R.shape[0] // 2, -(R.shape[0] // 2) - 1, -1.0)[:, None]
            s0 = R.sum(0)
            m1, m2 = (R * off).sum(0) / np.where(s0 > 0, s0, np.nan), (R * off ** 2).sum(0) / np.where(s0 > 0, s0, np.nan)
            arms.append((w, f, np.where(mask == 0, iv, 0.), np.sqrt(np.clip(m2 - m1 ** 2, 0, None)) * np.median(np.diff(w))))
    grid = np.unique(np.round(np.concatenate([a[0] for a in arms]), 3))
    num, den, sg = np.zeros(grid.size), np.zeros(grid.size), np.zeros(grid.size)
    for w, f, iv, s in arms:
        j = np.searchsorted(grid, np.round(w, 3))
        ok = np.isfinite(f) & np.isfinite(iv) & (iv > 0)
        np.add.at(num, j[ok], f[ok] * iv[ok]), np.add.at(den, j[ok], iv[ok]), np.add.at(sg, j[ok], s[ok] * iv[ok])
    v = den > 0
    return _table(grid, np.where(v, num / np.where(v, den, 1), np.nan), den, np.where(v, FWHM * sg / np.where(v, den, 1), np.nan),
                  frame_in="vacuum", flux_unit=1e-17, source="DESI", fibre_radius=FIBRE_RADIUS["desi"], targetid=tid)


def read_lamost(path):
    """LAMOST low-resolution spectrum (DR5 and later, 'v2.0' layout: binary table with FLUX, IVAR, WAVELENGTH, ANDMASK; or the
    older 1-D image with rows flux, ivar, wavelength, andmask, ormask).  Vacuum wavelengths; flux is RELATIVE (the
    pipeline's calibration fixes the shape, not the scale: flux_unit None).  ivar = 0 where ANDMASK != 0.  FWHM from R 1800."""
    from astropy.io import fits
    with fits.open(path) as h:
        hd = h[0].header
        if len(h) > 1 and isinstance(h[1], fits.BinTableHDU):
            d = h[1].data
            w, f, iv, am = (np.asarray(d[k][0], float) for k in ("WAVELENGTH", "FLUX", "IVAR", "ANDMASK"))
        else:
            a = np.asarray(h[0].data, float)
            f, iv, w, am = a[0], a[1], a[2], a[3]
        meta = {k.lower(): hd[k] for k in ("OBSID", "RA", "DEC", "Z", "Z_ERR", "CLASS", "SNRG", "SNRR") if k in hd}
    return _table(w, f, np.where(am == 0, iv, 0.0), w / 1800.0, frame_in="vacuum", flux_unit=None, source="LAMOST", **meta)


def noise_from_scatter(flux, half=100, rho=(0.318, -0.064, -0.035, -0.021, -0.029)):
    """Per-pixel sigma for a spectrum without variance: 1.4826 MAD of (flux - 41-pixel running median) in +-half pixels,
    times sqrt(1 + 2 sum rho) for correlated noise (rho = OzDES DR2 epoch-pair differences).
    Conservative at high S/N, where spectral structure leaks into the residual."""
    f = floats(flux)
    ok = np.isfinite(f)
    if f.ndim != 1 or not isinstance(half, (int, np.integer)) or half < 0:
        raise ValueError("give a one-dimensional spectrum and a non-negative integer half-width")
    if not ok.any():
        return np.full_like(f, np.nan)
    res = np.where(ok, f - median_nearest(np.interp(np.arange(f.size), np.flatnonzero(ok), f[ok]), 41), np.nan)
    cen = np.arange(0, f.size, 10)
    s = np.full(cen.size, np.nan)
    for j, i in enumerate(cen):
        x = res[max(0, i - half):i + half + 1]
        x = x[np.isfinite(x)]
        if x.size:
            s[j] = 1.4826 * np.median(np.abs(x - np.median(x)))
    if not np.isfinite(s).any():
        return np.full_like(f, np.nan)
    return np.where(ok, np.interp(np.arange(f.size), cen[np.isfinite(s)], s[np.isfinite(s)]) * np.sqrt(max(1.0, 1 + 2 * sum(rho))), np.nan)


def read_slit(path, frame, error="unknown", wave_unit=None, fwhm=np.nan, flux_unit=None):
    """1-D slit / fibre spectrum: ASCII (2 or 3 numeric columns, '#' comments, wavelength strictly increasing) or FITS
    (1-D primary with CRVAL1, CDELT1 or CD1_1, CRPIX1; optional VARIANCE / ERROR HDU; OzDES DR2 files read this way).
    wave_unit: multiplier converting wavelength to A, overriding CUNIT1 (otherwise A if not specified). Give fwhm in A
    and flux_unit per A. Linear, log10 and WAVE-LOG axes are read as in snspec.read_spectrum.
    frame ('air' | 'vacuum') must be stated: no default.  error: meaning of the third column or the error HDU
    ('sigma' | 'variance' | 'unknown'); with 'unknown' or none, ivar comes from noise_from_scatter (attrs['noise'])."""
    if frame not in ("air", "vacuum") or error not in ("sigma", "variance", "unknown"):
        raise ValueError("state frame = 'air' | 'vacuum' and error = 'sigma' | 'variance' | 'unknown'")
    p, e = Path(path), None
    if p.suffix.lower() in (".fits", ".fit", ".fz") or p.name.endswith(".fits.gz"):
        from astropy.io import fits
        from .snspec import _fits_axis
        with fits.open(p) as h:
            hd, f = h[0].header, np.asarray(h[0].data, float).squeeze()
            if f.ndim != 1:
                raise ValueError("expected a 1-D slit spectrum")
            w, _ = _fits_axis(hd, f.size, wave_unit)
            for name in ("VARIANCE", "ERROR", "SIGMA"):
                if name in h and error != "unknown":
                    e = np.asarray(h[name].data, float).ravel()
        if np.all(np.diff(w) < 0):
            w, f = w[::-1], f[::-1]
            fwhm = np.broadcast_to(fwhm, w.shape)[::-1]
            e = None if e is None else e[::-1]
    else:
        a = np.loadtxt(p, comments="#", ndmin=2)
        if a.shape[1] not in (2, 3) or np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError("need 2 or 3 columns with strictly increasing wavelength")
        w, f, e = a[:, 0], a[:, 1], (a[:, 2] if a.shape[1] == 3 and error != "unknown" else None)
        if wave_unit is not None:
            w = w * wave_unit
    if w.size < 2 or not np.all(np.isfinite(w) & (w > 0)) or not np.all(np.diff(w) > 0):
        raise ValueError("need strictly increasing, positive wavelengths")
    noise = "file" if e is not None else "noise_from_scatter"
    if e is None:
        e = noise_from_scatter(f)
    # Mask non-positive uncertainties before squaring. A negative sentinel is not a measured sigma.
    e = np.where(np.isfinite(e) & (e > 0), e, np.inf)
    iv = 1 / e if noise == "file" and error == "variance" else 1 / e ** 2
    if frame == "air":
        wv = air_to_vac(w)
        jac = np.gradient(wv) / np.gradient(w)
        w, f, iv = wv, f / jac, iv * jac ** 2
    return _table(w, f, np.where(np.isfinite(iv) & (iv > 0), iv, 0.0), np.broadcast_to(fwhm, w.shape).astype(float),
                  frame_in=frame, flux_unit=flux_unit, source=p.name, noise=noise)


def deredden_mw(table, ebv, rv=3.1):
    """Remove Milky Way dust with CCM89 (R_V 3.1) at the observed wavelength.  Pass E(B-V) on the scale your law
    assumes (SF11 = 0.86 SFD).  MPA-JHU used O'Donnell (1994), which differs from CCM89 by < 1 % for line ratios.
    The ultraviolet and infrared parts of the law apply below 3030 A and above 9090 A.  Outside 1000 A to 3.3 micron,
    where the law is not defined, its value at the nearest end is used."""
    t = table.copy()
    fac = 10 ** (0.4 * k_lambda(np.clip(vac_to_air(t["wave_vac"].to_numpy(float)), 1000.0, 33000.0), "ccm89", rv) * ebv)
    t["flux"], t["ivar"] = t["flux"] * fac, t["ivar"] / fac ** 2
    return t


# ------------------------------------------------------------------ emission lines
def _edges(lam):
    """Pixel edges, extrapolating half a local pixel on either side of a gap in the file."""
    mid = 0.5 * (lam[1:] + lam[:-1])
    lo, hi = np.r_[0., mid], np.r_[mid, 0.]
    for i in np.flatnonzero(_gaps(lam)):
        # At an endpoint only the other side has a channel spacing estimate.
        a = i - 1 if i else i + 1
        b = i + 1 if i + 2 < len(lam) else i - 1
        hi[i] = lam[i] + 0.5 * (lam[a + 1] - lam[a])
        lo[i + 1] = lam[i + 1] - 0.5 * (lam[b + 1] - lam[b])
    lo[0], hi[-1] = 2 * lam[0] - hi[0], 2 * lam[-1] - lo[-1]
    return lo, hi


def _gauss_pix(lo, hi, mu, sig):
    s = np.sqrt(2.0) * sig
    return 0.5 * (erf((hi - mu) / s) - erf((lo - mu) / s)) / (hi - lo)


def _columns(lo, hi, lines, dv, sig_kms):
    return np.array([sum(wt * _gauss_pix(lo, hi, LAM[n] * (1 + dv / C_KMS), LAM[n] * (1 + dv / C_KMS) * sig_kms / C_KMS)
                         for n, wt in comps) for comps in lines])


def fit_complex(lam, flux, var, lines, window, dv=(-600.0, 600.0), sig=(30.0, 600.0), troughs=(), n_sig=24, min_cov=0.7):
    """Linear continuum x fixed absorption troughs [(lambda0, EW, sigma_A)] + Gaussian lines with one velocity offset dv
    (km/s, about the given z) and one TOTAL width sigma (km/s, instrument included) inside `window` (rest A).
    lines: list of free lines, each [(name, weight), ...] with tied companions.  Returns a dict: flux, cov (flux covariance),
    cont / econt (unabsorbed continuum at each line), cov_cont (its covariance with that line's flux), dv, sig, chi2nu,
    flags; ok False with a reason otherwise.  A few masked pixels on a line only raise its error; with no good pixel within 3 A (two
    pixels, if that is more) of a line's centre the complex is not covered."""
    out = dict(ok=False, flags=[])
    m = (lam >= window[0]) & (lam <= window[1]) & np.isfinite(flux) & np.isfinite(var) & (var > 0)
    if m.sum() < 10:
        return out | dict(flags=["no_coverage"])
    x0, f, v = lam[m], flux[m], var[m]
    lo, hi = (e[m] for e in _edges(lam))
    dl = np.median(hi - lo)                           # a masked neighbour does not make a pixel wider
    cen = [LAM[c[0][0]] for c in lines]
    covered = np.minimum(hi, window[1]) - np.maximum(lo, window[0])
    out["coverage"] = float(covered.sum() / (window[1] - window[0]))
    if out["coverage"] < min_cov or any(not (x0[0] + 5 * dl < c < x0[-1] - 5 * dl) or not (np.abs(x0 - c) < max(3.0, 2 * dl)).any() for c in cen):
        return out | dict(flags=["no_coverage"])
    x, sw, nl = (x0 - np.mean(window)) / 100.0, 1 / np.sqrt(v), len(lines)

    def trough(d):
        return 1 - sum(ew * _gauss_pix(lo, hi, l0 * (1 + d / C_KMS), s) for l0, ew, s in troughs) if troughs else np.ones_like(x)

    dvs, best = np.linspace(dv[0], dv[1], max(3, int(round((dv[1] - dv[0]) / 10)) + 1)), (np.inf, None)
    for sg in np.geomspace(sig[0], sig[1], n_sig):
        A = np.array([np.vstack([trough(d), x * trough(d), _columns(lo, hi, lines, d, sg)]) for d in dvs]) * sw
        try:
            beta = np.linalg.solve(np.einsum("gpn,gqn->gpq", A, A), np.einsum("gpn,n->gp", A, f * sw)[..., None])[..., 0]
        except np.linalg.LinAlgError:
            continue
        chi = np.sum((f * sw - np.einsum("gpn,gp->gn", A, beta)) ** 2, axis=1)
        if chi.min() < best[0]:
            best = (chi.min(), np.r_[beta[chi.argmin()], dvs[chi.argmin()], sg])
    if best[1] is None:
        return out | dict(flags=["fit_failed"])
    g = np.array([[1.0, (c * (1 + best[1][-2] / C_KMS) - np.mean(window)) / 100.0] for c in cen])
    if dv[0] == dv[1] and sig[0] == sig[1]:            # fixed kinematics: a linear fit, exact errors
        A = np.vstack([trough(dv[0]), x * trough(dv[0]), _columns(lo, hi, lines, dv[0], sig[0])]) * sw
        chi2nu = float(best[0] / max(1, x.size - 2 - nl))
        cov = np.linalg.inv(A @ A.T) * max(1.0, chi2nu)
        return out | dict(ok=True, flux=best[1][2:2 + nl], cov=cov[2:, 2:], cont=g @ best[1][:2], econt=np.sqrt(np.einsum("ij,jk,ik->i", g, cov[:2, :2], g)),
                          cov_cont=np.einsum("ij,ji->i", g, cov[:2, 2:]), dv=float(dv[0]), sig=float(sig[0]), chi2nu=chi2nu, npix=int(x.size),
                          flags=["fixed_kinematics"])
    lb, ub = np.r_[[-np.inf] * (2 + nl), dv[0], sig[0]], np.r_[[np.inf] * (2 + nl), dv[1], sig[1]]
    p0, eps = best[1].copy(), 1e-6 * (ub[-2:] - lb[-2:])
    p0[-2:] = np.clip(p0[-2:], lb[-2:] + eps, ub[-2:] - eps)

    def res(p):
        return (f - (p[0] + p[1] * x) * trough(p[-2]) - p[2:2 + nl] @ _columns(lo, hi, lines, p[-2], p[-1])) * sw
    # Near zero velocity a two-point step shifts a line by only ~3e-10 A. Rounding the
    # different line centres then biases their shared velocity derivative and flux covariance.
    r = least_squares(res, p0, jac="3-point", bounds=(lb, ub), x_scale="jac", method="trf", max_nfev=400)
    p, chi2nu = r.x, float(np.sum(r.fun ** 2) / max(1, x.size - r.x.size))
    # light the model leaves over, beyond the noise, as a share of the light in the lines
    left = float((np.sum(np.abs(r.fun) / sw * (hi - lo)) - np.sqrt(2 / np.pi) * np.sum((hi - lo) / sw)) / max(np.sum(np.abs(p[2:2 + nl])), 1e-300))
    free = np.ones(p.size, bool)
    for k in (-2, -1):                                  # a kinematic parameter at its bound is held fixed for the errors
        if min(abs(p[k] - lb[k]), abs(p[k] - ub[k])) < 1e-6 * max(1.0, abs(lb[k]), abs(ub[k])):
            free[k], out["flags"] = False, out["flags"] + [["dv", "sig"][k] + "_at_bound"]
    cov = np.full((p.size, p.size), np.nan)
    try:
        cov[np.ix_(free, free)] = np.linalg.inv(r.jac[:, free].T @ r.jac[:, free]) * max(1.0, chi2nu)
    except np.linalg.LinAlgError:
        out["flags"].append("singular_covariance")
    g = np.array([[1.0, (c * (1 + p[-2] / C_KMS) - np.mean(window)) / 100.0] for c in cen])
    return out | dict(ok=True, flux=p[2:2 + nl], cov=cov[2:2 + nl, 2:2 + nl], cont=g @ p[:2], econt=np.sqrt(np.einsum("ij,jk,ik->i", g, cov[:2, :2], g)),
                      cov_cont=np.einsum("ij,ji->i", g, cov[:2, 2:2 + nl]), dv=float(p[-2]), sig=float(p[-1]), chi2nu=chi2nu, left_over=left, npix=int(x.size))


def fit_lines(table, z, complexes=("red", "blue", "sii"), trough_ew=2.0, trough_sigma=10.0, continuum=None, snr=3.0,
              det_free=5.0, sig_default=60.0, limit_conf=0.95):
    """Emission lines of one spectrum at heliocentric z.  Returns (lines, cov): one row per line with flux (table flux unit x A),
    err, snr, snr_raw (without assumed troughs), det, ew, ew_err (rest A, emission positive), cont, upper, dv,
    sigma_kms, chi2nu, left_over (light the narrow profile leaves over, as a share of the lines), flags; and the flux
    covariance (block diagonal over complexes).  A line outside the data has flux nan, det False and the flag no_coverage.

    Kinematics are free only where a complex's combined S/N (hypot over its lines) reaches det_free; otherwise they are
    fixed: at the red complex's values, or at dv = 0 and sigma_default (km/s) with the table's FWHM added.
    Free kinematics on noise chase noise peaks and give pulls of 1.6 on empty spectra (SYNTHETIC test).
    Hbeta and [S II] take their velocity within +-100 km/s and width within x1.5 of a free red complex.  The red width is
    carried over as an INTRINSIC width: its instrumental part (the table's fwhm) is replaced by that at the other lines,
    1.35 times larger in km/s at Hbeta where the FWHM is constant in A (MUSE, CALIFA, slits); carried over unchanged it cost a
    weak Hbeta 10-16 % of its flux there.
    The total width may reach 600 km/s, or 1.5 times the instrument's where the table's fwhm makes that larger (R below about 320:
    prisms, SEDm).  Below R of about 160 such a wide line also follows the stellar spectrum: give continuum, else Halpha of weak lines comes
    out up to 2.2 times too high (flag needs_continuum).  A fwhm column that is nan keeps the limit at 600: a line of such a spectrum then loses flux (flag sig_at_bound).
    trough_ew: fixed stellar Balmer absorption (rest A EW, Gaussian sigma trough_sigma A) under Halpha and Hbeta; the
      emission fluxes are corrected for it.  det is decided on the fit WITHOUT troughs, so the assumption cannot create a
      line.  Use 0 when `continuum` (a stellar model on the table grid, e.g. stellar_continuum) is subtracted first.
    upper = max(flux, 0) + z err at one-sided confidence limit_conf (floored at zero flux).
    EW: flux over the unabsorbed local continuum, or with `continuum` over the model's side-band pseudo-continuum; nan where
      that is not positive.  ew_err holds the errors of the flux and of the fitted continuum with their covariance (SYNTHETIC
      pull SD 0.96-1.01 for EW 6 to 280 A; 7.8 at 280 A without the continuum term), not the error of a stellar model.
    err is the photon error.  Two pipelines' continuum models on the SAME spectra differ by 0.03-0.05 dex (NMAD) in
    strong lines, 2-3 x the photon error of high-S/N DESI hosts: add a continuum-model term for bright galaxies."""
    lam, f, var, good, *c = rest_frame(table, z, *([continuum] if continuum is not None else []))
    complexes = sorted(complexes, key=lambda k: k != "red")          # the red complex sets the kinematic tie
    if continuum is not None:
        f, trough_ew = f - c[0], 0.0
        var = np.where(np.isfinite(c[0]), var, np.nan)

    fw = table["fwhm"].to_numpy(float)

    def inst(name):                                      # instrumental sigma (km/s) at a complex; 0 where the table has no fwhm
        l0 = LAM[next(iter(COMPLEXES[name][1]))]
        return float(np.interp(l0, lam, np.where(np.isfinite(fw), fw, 0.0)) / (1 + z) / FWHM * C_KMS / l0)

    def sig_tied(s_red, name):                           # the red complex's total width moved to another complex
        a, b = inst("red"), inst(name)
        if not (a > 0 and b > 0):                        # one of them unknown: the width in km/s is all there is
            return s_red
        # a line narrower than the quoted resolution: the quoted one is wrong, and only its ratio is used, within x1.5
        return max(float(np.hypot(np.sqrt(s_red ** 2 - a ** 2), b) if s_red > a else s_red * np.clip(b / a, 1 / 1.5, 1.5)), 30.0)

    def run(tr):
        fits, red = {}, None
        for name in complexes:
            win, lines = COMPLEXES[name]
            ab = tuple((LAM[n], tr, trough_sigma) for n in lines if n in ("Halpha", "Hbeta")) if tr > 0 else ()
            d, s = 0.0, float(np.hypot(sig_default, inst(name)))       # sig_default with the instrument in quadrature
            top = max(600.0, 1.5 * inst(name))                  # below R of about 320 the instrument alone comes near 600 km/s
            kin = dict(sig=(30.0, top)) if top > 600 else {}
            if red is not None:
                d, s = red[0], sig_tied(red[1], name)
                kin = dict(dv=(max(-600, d - 100), min(600, d + 100)), sig=(min(max(30, s / 1.5), top / 1.5), min(top, s * 1.5)))
            r = fit_complex(lam, f, var, list(lines.values()), win, troughs=ab, **kin)
            if continuum is None and top > 1200:
                r["flags"].append("needs_continuum")
            if r.get("ok") and not np.hypot.reduce(r["flux"] / np.sqrt(np.diag(r["cov"]))) >= det_free:
                # weak complexes get fixed kinematics
                r = fit_complex(lam, f, var, list(lines.values()), win, dv=(d, d), sig=(s, s), troughs=ab, n_sig=1)
            fits[name] = r
            if name == "red" and r.get("ok") and "fixed_kinematics" not in r["flags"]:
                red = (r["dv"], r["sig"])
        return fits
    raw = run(0.0)
    fits = run(trough_ew) if trough_ew > 0 else raw
    rows, blocks, z1 = [], [], ndtri(limit_conf)
    for name in complexes:
        r, r0, names = fits[name], raw[name], list(COMPLEXES[name][1])
        for i, n in enumerate(names):
            if not r.get("ok"):
                rows.append(dict(line=n, complex=name, det=False, flags=";".join(r["flags"])))
                continue
            F, e = r["flux"][i], np.sqrt(r["cov"][i, i])
            s0 = r0["flux"][i] / np.sqrt(r0["cov"][i, i]) if r0.get("ok") else np.nan
            C = r["cont"][i]
            if continuum is not None:                     # stellar model: side-band pseudo-continuum, not the model's own trough
                sb = [np.nanmean(c[0][(lam >= a) & (lam <= b)]) for a, b in EW_SIDEBANDS[n]]
                C = C + np.interp(LAM[n], [np.mean(EW_SIDEBANDS[n][0]), np.mean(EW_SIDEBANDS[n][1])], sb)
            C = C if C > 0 else np.nan                    # no equivalent width against a continuum lost in noise or sky
            ew_err = np.sqrt(e ** 2 + (F / C * r["econt"][i]) ** 2 - 2 * F / C * r["cov_cont"][i]) / C
            rows.append(dict(line=n, complex=name, flux=F, err=e, snr=F / e, snr_raw=s0, det=bool(s0 >= snr), ew=F / C, ew_err=ew_err, cont=C,
                             upper=max(F, 0.0) + z1 * e, dv=r["dv"], sigma_kms=r["sig"], chi2nu=r["chi2nu"], left_over=r.get("left_over", np.nan), flags=";".join(r["flags"])))
        blocks.append(fits[name]["cov"] if r.get("ok") else np.full((len(names), len(names)), np.nan))
    L = pd.DataFrame(rows, columns=["line", "complex", "flux", "err", "snr", "snr_raw", "det", "ew", "ew_err", "cont", "upper", "dv", "sigma_kms",
                                    "chi2nu", "left_over", "flags"]).set_index("line")       # every column, also when nothing is covered
    n = [len(b) for b in blocks]
    cov = np.full((sum(n), sum(n)), 0.0)
    for k, b in enumerate(blocks):
        cov[sum(n[:k]):sum(n[:k + 1]), sum(n[:k]):sum(n[:k + 1])] = b
    return L, pd.DataFrame(cov, index=L.index, columns=L.index)


def _gaps(lam):
    """Steps across missing pixels, including gaps omitted entirely rather than stored with zero weight."""
    dl = np.diff(lam)
    if len(dl) < 2:
        return np.zeros(dl.size, bool)
    nearby = np.maximum(np.r_[dl[1], dl[:-1]], np.r_[dl[1:], dl[-2]])
    return dl > 1.5 * nearby


def _log_valid(lam, good, ln_lam):
    """Pixels on the pPXF log grid supported by the observed wavelengths and validity mask."""
    x = np.log(lam)
    j = np.clip(np.searchsorted(x, ln_lam) - 1, 0, len(lam) - 2)
    return (np.interp(ln_lam, x, good.astype(float)) > 0.999) & ~_gaps(lam)[j]


def stellar_continuum(table, z, templates_npz, rest_range=(3700.0, 7150.0), mask_kms=700.0, mdeg_per_A=300.0, regul=100.0):
    """Optional stellar continuum by pPXF (Cappellari 2017), emission lines masked +-mask_kms (GAS_MASK_AIR), Na I D +-600
    km/s, O2 A/B bands and sky lines 5577/6300/6364 in the observed frame.  Checked on
    SYNTHETIC spectra (Halpha bias +0.006, pull SD 0.98).  Needs `ppxf` importable and an SPS npz from the pPXF data repository
    (keys lam, templates, ages, metals).  Returns (continuum on the table grid in table units, nan outside; info)."""
    from ppxf.ppxf import ppxf
    from ppxf.ppxf_util import log_rebin
    lam, f, var, good = rest_frame(table, z)
    lo, hi = max(rest_range[0], lam[good].min() + 5), min(rest_range[1], lam[good].max() - 5)
    s = (lam >= lo) & (lam <= hi)
    ok = good[s]
    lr, fs, vs = lam[s], np.interp(lam[s], lam[s][ok], f[s][ok]), np.interp(lam[s], lam[s][ok], var[s][ok])
    gal, ln_lam, velscale = log_rebin(lr, fs, velscale=float(C_KMS * np.median(np.diff(np.log(lr)))))
    vr = log_rebin(lr, vs, velscale=velscale)[0]
    lg = np.exp(ln_lam)
    use = _log_valid(lr, ok, ln_lam)
    for c in GAS_MASK_AIR:
        use &= np.abs(lg - c) > c * mask_kms / C_KMS + 3.0
    for c in (5889.95, 5895.92):
        use &= np.abs(lg - c) > c * 600.0 / C_KMS
    lo_obs = air_to_vac(lg) * (1 + z)
    use &= ~(((lo_obs > 6865) & (lo_obs < 6935)) | ((lo_obs > 7590) & (lo_obs < 7700)))
    for c in (5577.34, 6300.30, 6363.78):
        use &= np.abs(lo_obs - c) > 4.0
    a = np.load(templates_npz, allow_pickle=False)
    tl = template_air_lam(a["lam"], a["templates"], a["ages"])[0]
    k = (tl >= lo / 1.03 - 50) & (tl <= hi * 1.03 + 50)
    T = np.column_stack([log_rebin(tl[k], t, velscale=velscale)[0] for t in a["templates"][k].reshape(k.sum(), -1).T])
    ln_t = log_rebin(tl[k], a["templates"][k].reshape(k.sum(), -1)[:, 0], velscale=velscale)[1]
    T /= np.median(T, axis=0)
    scale = float(np.median(np.abs(gal[use])))
    noise = np.sqrt(np.clip(vr, 0, None)) / scale
    noise[~(noise > 0)] = np.nanmedian(noise[noise > 0])
    pp = ppxf(T, gal / scale, noise, velscale, [0.0, 150.0], moments=2, degree=-1, mdegree=int(max(2, round((hi - lo) / mdeg_per_A))),
              lam=lg, lam_temp=np.exp(ln_t), goodpixels=np.flatnonzero(use), quiet=True, regul=regul,
              reg_dim=a["templates"].shape[1:], bounds=[[-800.0, 800.0], [5.0, 1000.0]])
    out = np.full(len(table), np.nan)
    jac = np.gradient(table["wave_vac"].to_numpy(float)) / np.gradient(lam)
    out[s] = np.interp(lr, lg, pp.bestfit * scale) / jac[s]
    return out, dict(v_star_kms=float(pp.sol[0]), sigma_star_kms=float(pp.sol[1]), chi2=float(pp.chi2), rest_range=(lo, hi), method="ppxf")


def template_air_lam(lam, templates, ages):
    """(air wavelengths, frame) of an SSP grid.  The pPXF data repository's E-MILES and GALAXEV sets are in air, its FSPS set
    in VACUUM (Balmer and Ca K minima 1.3-1.8 A redder): taken as air it shifts every stellar velocity by about -83 km/s.
    Decided from the Hgamma, Hbeta and Halpha minima of the template nearest 0.5 Gyr, solar."""
    lam, T = np.asarray(lam, float), np.asarray(templates)
    t = T.reshape(T.shape[0], -1)[:, int(np.argmin(np.abs(np.asarray(ages) - 0.5))) * (T.shape[2] if T.ndim == 3 else 1) + (T.shape[2] // 2 if T.ndim == 3 else 0)]
    d = []
    for c in (LAM["Hgamma"], LAM["Hbeta"], LAM["Halpha"]):
        m = (lam > c - 6) & (lam < c + 6)
        if m.sum() > 5:
            d.append(lam[m][np.argmin(t[m])] - c)
    vac = len(d) >= 2 and np.median(d) > 0.9
    return (vac_to_air(lam) if vac else lam), ("vacuum" if vac else "air")


SSP_MINI_NAME = "fsps_mini.npz"
SSP_MINI_AGES = (0.003, 0.006, 0.0126, 0.025, 0.05, 0.1, 0.2, 0.398, 0.794, 1.585, 3.162, 6.31, 12.589)     # Gyr
SSP_MINI_METALS = (-1.25, -0.5, 0.0, 0.25)                                                                   # [M/H]
_BASIS = {}


def ssp_mini(download=True):
    """Path of the built-in fit's SSP grid: 13 ages x 4 [M/H] of the pPXF data repository's FSPS set (FSPS, MIST, MILES stars,
    2.51 A FWHM), converted to air, 3300-7600 A, 0.8 MB.  It is NOT shipped with sncandler: that repository distributes the
    templates with their authors' permission and names no licence for passing them on.  Looked for as $SNCANDLER_SSP_MINI (a
    file), sncandler/data/ssp/fsps_mini.npz (if you put one there) and <cache>/templates/fsps_mini.npz; else it is built once
    into the cache from spectra_fsps_9.0.npz (hostspectra.templates('fsps'): $SNCANDLER_TEMPLATES or the cache, fetched once,
    15 MB, when download is True).  Raises FileNotFoundError (or query.SourceDown) saying what is missing."""
    from . import _env, query
    env = _env("SSP_MINI")
    if env:
        if Path(env).is_file():
            return Path(env)
        raise FileNotFoundError(f"$SNCANDLER_SSP_MINI = {env} is not a file")
    out = query.cache_dir() / "templates" / SSP_MINI_NAME
    for q in (Path(__file__).parent / "data" / "ssp" / SSP_MINI_NAME, out):
        if q.is_file():
            return q
    from . import hostspectra
    a = np.load(hostspectra.templates("fsps", download=download), allow_pickle=False)
    lam = vac_to_air(np.asarray(a["lam"], float))                    # this file is in vacuum (template_air_lam says so too)
    m = (lam >= 3300) & (lam <= 7600)
    ia = [int(np.argmin(np.abs(a["ages"] - x))) for x in SSP_MINI_AGES]
    im = [int(np.argmin(np.abs(a["metals"] - x))) for x in SSP_MINI_METALS]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, lam=lam[m], templates=a["templates"][m][:, ia][:, :, im].astype(np.float32), ages=a["ages"][ia], metals=a["metals"][im],
                        masses=a["masses"][ia][:, im], fwhm=np.full(int(m.sum()), 2.51, np.float32),
                        source=np.array("pPXF data repository spectra_fsps_9.0.npz (FSPS, Conroy+09/10; MIST isochrones; MILES stars; Salpeter IMF); "
                                        "vacuum converted to air; 13 ages x 4 [M/H]; 3300-7600 A air"))
    tmp.replace(out)
    return out


def _basis(path=None):
    """SSP grid for ssp_continuum: (lam_air, T (npix, n), ages, metals, masses, fwhm, name).  Default: ssp_mini() (13 ages x 4
    [M/H] of the pPXF data repository's FSPS set, MILES stars, 2.51 A FWHM, 3300-7600 A air; built in the cache on first use)."""
    p = str(path or ssp_mini())
    if p not in _BASIS:
        a = np.load(p, allow_pickle=False)
        lam, _ = template_air_lam(a["lam"], a["templates"], a["ages"])
        m = (lam >= 3200) & (lam <= 7800)
        T = np.asarray(a["templates"], float)[m]
        fw = np.broadcast_to(np.asarray(a["fwhm"], float), a["lam"].shape)[m] if "fwhm" in a.files else np.full(m.sum(), 2.51)
        A, M = np.meshgrid(np.log10(np.asarray(a["ages"], float) * 1e9), np.asarray(a["metals"], float), indexing="ij")
        _BASIS[p] = (lam[m], T.reshape(T.shape[0], -1), A.ravel(), M.ravel(), np.asarray(a["masses"], float).reshape(-1),
                     float(np.median(fw[(lam[m] > 4000) & (lam[m] < 7000)])), Path(p).stem)
    return _BASIS[p]


def _legendre(x, deg):
    return np.polynomial.legendre.legvander(x, deg)


def ssp_continuum(table, z, basis=None, rest_range=(3600.0, 7200.0), mask_kms=700.0, mdeg_per_A=300.0, v_range=(-600.0, 600.0),
                  sigma_range=(20.0, 450.0), n_draws=0, seed=0, n_iter=3, kinematics=None):
    """Built-in stellar continuum without pPXF: non-negative least squares on an SSP grid (default ssp_mini()'s 52-template
    FSPS set), Gaussian line-of-sight velocity distribution, multiplicative Legendre polynomial of degree range / mdeg_per_A,
    emission lines masked +-mask_kms (GAS_MASK_AIR), Na I D +-600 km/s, telluric bands and strong sky lines.  The templates are
    first broadened to the data's median instrumental FWHM over the range (where the data are sharper than 2.51 A the
    dispersion is biased high: info['lsf_note']).  Velocity: coarse scan then refinement; dispersion: grid then parabola.

    Returns (continuum on the table grid in table units, nan outside the fitted range; info: method, v_star, sigma_star
    (km/s), chi2nu, weights (light fractions over the fitted range), zh_lw, lage_lw, zh_mw, lage_mw, rest_range, mdegree,
    snr_per_A; with n_draws > 0 err_* from refits of noise draws at fixed kinematics).  A coarse grid: use it to subtract
    starlight and to rank populations, not for precise ages; prefer pPXF (stellar_continuum, starpop.population)."""
    from scipy.optimize import nnls
    lamT, T0, lage, zh, mass, fwT, name = _basis(basis)
    lam, f, var, good = rest_frame(table, z)
    info = dict(method="nnls", basis=name, ok=False)
    if good.sum() < 200:
        return np.full(len(table), np.nan), info | dict(reason="fewer than 200 valid pixels")
    lo, hi = max(rest_range[0], lam[good].min() + 5, lamT[0] * (1 + v_range[1] / C_KMS) + 30), min(rest_range[1], lam[good].max() - 5, lamT[-1] * (1 + v_range[0] / C_KMS) - 30)
    s = (lam >= lo) & (lam <= hi)
    if hi - lo < 600 or (good & s).sum() < 200:
        return np.full(len(table), np.nan), info | dict(reason=f"fitted range too short ({lo:.0f}-{hi:.0f} A rest)")
    x, fs, vs, ok = lam[s], f[s], var[s], good[s]
    use = ok.copy()
    for c in GAS_MASK_AIR:
        use &= np.abs(x - c) > c * mask_kms / C_KMS + 3.0
    for c in (5889.95, 5895.92):
        use &= np.abs(x - c) > c * 600.0 / C_KMS
    xo = air_to_vac(x) * (1 + z)
    use &= ~(((xo > 6865) & (xo < 6935)) | ((xo > 7590) & (xo < 7700)))
    for c in (5577.34, 6300.30, 6363.78):
        use &= np.abs(xo - c) > 4.0
    if use.sum() < 150:
        return np.full(len(table), np.nan), info | dict(reason="too few continuum pixels after masking")
    sd = np.sqrt(np.where(ok, vs, np.inf))
    fw = table["fwhm"].to_numpy(float)[s] / (1 + z)
    fwd = float(np.nanmedian(fw)) if np.isfinite(fw).any() else np.nan
    sig_inst = np.sqrt(max(fwd ** 2 - fwT ** 2, 0.0)) / FWHM / np.median(x) * C_KMS if np.isfinite(fwd) else 0.0
    # templates on a log grid (dv km/s per pixel) over the fitted range plus room for the velocity, normalised over the range
    from scipy.ndimage import gaussian_filter1d
    dv = 25.0
    pad = 1 + (max(abs(v_range[0]), abs(v_range[1])) + 5 * sigma_range[1]) / C_KMS
    lnT = np.arange(np.log(max(lamT[0], lo / pad)), np.log(min(lamT[-1], hi * pad)), dv / C_KMS)
    Tl = np.column_stack([np.interp(lnT, np.log(lamT), t) for t in T0.T])
    norm = np.median(Tl[(lnT > np.log(lo)) & (lnT < np.log(hi))], axis=0)
    Tl /= norm
    mdeg = int(max(2, round((hi - lo) / mdeg_per_A)))
    L = _legendre(2 * (x - lo) / (hi - lo) - 1, mdeg)
    thin = np.flatnonzero(use)[::2]                                  # every second usable pixel while searching
    cache = {}

    def broadened(sig):
        key = round(sig, 1)
        if key not in cache:
            cache[key] = gaussian_filter1d(Tl, np.hypot(sig, sig_inst) / dv, axis=0, mode="nearest", truncate=4.0)
        return cache[key]

    def solve(v, sig, data=None, poly=None, rows=None, n_it=3, polish=False):
        B = broadened(sig)
        u = (np.log(x / (1 + v / C_KMS)) - lnT[0]) / (dv / C_KMS)
        j = np.clip(u.astype(int), 0, lnT.size - 2)
        fr = np.clip(u - j, 0.0, 1.0)[:, None]
        Tm = B[j] * (1 - fr) + B[j + 1] * fr
        y = (fs if data is None else data)
        r = np.flatnonzero(use) if rows is None else rows
        wr = 1 / sd[r]
        P = np.ones(x.size) if poly is None else poly
        for _ in range(n_it if poly is None else 0):
            wt, _ = nnls(Tm[r] * (P[r] * wr)[:, None], y[r] * wr)
            C = Tm @ wt
            if not np.any(C > 0):
                return np.inf, None, None, None
            P = L @ np.linalg.lstsq(L[r] * (C[r] * wr)[:, None], y[r] * wr, rcond=None)[0]
        wt, _ = nnls(Tm[r] * (P[r] * wr)[:, None], y[r] * wr)
        if polish and poly is None and wt.any():                     # alternating converges slowly: Gauss-Newton steps on (w >= 0, P) jointly
            A, Lr, yr = Tm[r] * wr[:, None], L[r], y[r] * wr
            c = np.linalg.lstsq(Lr, P[r], rcond=None)[0]
            wt, c = wt * c[0], c / c[0]
            lb = np.r_[np.zeros(wt.size), np.full(L.shape[1] - 1, -np.inf)]
            last = np.inf
            for _ in range(25):
                Pr, Cr = Lr @ c, A @ wt
                J = np.hstack([A * Pr[:, None], Lr[:, 1:] * Cr[:, None]])
                q = lsq_linear(J, yr + Lr[:, 1:] @ c[1:] * Cr, bounds=(lb, np.inf), method="bvls").x
                wt, c = q[:wt.size], np.r_[1.0, q[wt.size:]]
                chi_ = float(np.sum((A @ wt * (Lr @ c) - yr) ** 2))
                if last - chi_ < 1e-6 * last:
                    break
                last = chi_
            P = L @ c
        M = P * (Tm @ wt)
        return float(np.sum(((y - M)[r] * wr) ** 2)), wt, P, M

    def best(grid, f):
        c2 = np.array([f(g) for g in grid])
        i = int(np.argmin(c2))
        if 0 < i < len(grid) - 1:
            a, b, _c = np.polyfit(grid[i - 1:i + 2], c2[i - 1:i + 2], 2)
            if a > 0:
                return float(np.clip(-b / (2 * a), grid[i - 1], grid[i + 1]))
        return float(grid[i])
    if kinematics is not None:                                       # (v, sigma) km/s held fixed
        v0, s0 = (float(k) for k in kinematics)
    else:
        v0 = best(np.arange(v_range[0], v_range[1] + 1, 60.0), lambda v: solve(v, 150.0, rows=thin, n_it=2)[0])
        s0 = float(np.exp(best(np.log(np.geomspace(sigma_range[0], sigma_range[1], 9)), lambda g: solve(v0, np.exp(g), rows=thin, n_it=2)[0])))
        v0 = best(np.arange(v0 - 40, v0 + 41, 10.0), lambda v: solve(v, s0, rows=thin)[0])
        s0 = float(np.exp(best(np.log(np.geomspace(max(sigma_range[0], s0 / 1.5), min(sigma_range[1], s0 * 1.5), 7)), lambda g: solve(v0, np.exp(g), rows=thin)[0])))
    chi, wt, P, M = solve(v0, s0, n_it=n_iter, polish=True)
    if wt is None:
        return np.full(len(table), np.nan), info | dict(reason="no positive model")
    dof = max(1, use.sum() - wt.size - mdeg - 3)

    def summary(w):
        w = np.clip(w, 0, None)
        if not w.sum() > 0:
            return dict(zh_lw=np.nan, lage_lw=np.nan, zh_mw=np.nan, lage_mw=np.nan)
        wl, ms = w / w.sum(), w / norm * mass
        ms = ms / ms.sum()
        return dict(zh_lw=float(wl @ zh), lage_lw=float(wl @ lage), zh_mw=float(ms @ zh), lage_mw=float(ms @ lage))
    s_lsf = np.sqrt(max(fwT ** 2 - fwd ** 2, 0.0)) / FWHM / np.median(x) * C_KMS if np.isfinite(fwd) else 0.0
    info.update(ok=True, v_star=v0, sigma_star=float(np.hypot(s0, s_lsf)), sigma_star_fit=s0, sigma_lsf_kms=s_lsf, chi2nu=float(chi / dof), mdegree=mdeg, rest_range=(float(lo), float(hi)),
                weights=np.clip(wt, 0, None) / max(wt.sum(), 1e-300), n_templates=int(wt.size), n_used=int(use.sum()),
                snr_per_A=float(np.nanmedian((fs / sd / np.sqrt(np.gradient(x)))[use & (x > 5400) & (x < 5800)])) if (use & (x > 5400) & (x < 5800)).sum() > 10 else np.nan,
                lsf_note="" if not np.isfinite(fwd) or fwd >= fwT else
                f"data FWHM {fwd:.2f} A sharper than the templates' {fwT:.2f} A: sigma_star corrected in quadrature by {s_lsf:.0f} km/s",
                **summary(wt))
    if n_draws:
        rng, D = np.random.default_rng(seed), []
        eta = max(1.0, np.sqrt(chi / dof))
        for _ in range(int(n_draws)):
            r = solve(v0, s0, data=M + eta * sd * rng.standard_normal(x.size), poly=P)
            if r[1] is not None:
                q = summary(r[1])
                D.append([q["zh_lw"], q["lage_lw"], q["zh_mw"], q["lage_mw"]])
        D = np.asarray(D, float).reshape(-1, 4)
        for j, kq in enumerate(("zh_lw", "lage_lw", "zh_mw", "lage_mw")):
            info[f"err_{kq}"] = float(np.std(D[:, j], ddof=1)) if len(D) > 2 else np.nan
    out = np.full(len(table), np.nan)
    jac = np.gradient(table["wave_vac"].to_numpy(float)) / np.gradient(lam)
    out[s] = M / jac[s]
    return out, info


# ------------------------------------------------------------------ derived quantities
def log_combo(lines, cov, coef, const=0.0):
    """const + sum_k coef[k] log10 F_k with its 1-sigma from the full line covariance.  'SII' = SII6716 + SII6731.
    Returns (value, err, grad): grad is d value / d flux per line, so several derived quantities have joint covariance
    G cov G^T (e.g. N2 metallicity against Balmer E(B-V), which share Halpha noise).  nan if a flux used is not > 0."""
    F, C = lines["flux"].reindex(cov.index).to_numpy(float), cov.loc[:, cov.index].to_numpy(float)
    val, grad = float(const), np.zeros(F.size)
    for key, c in coef.items():
        names = ["SII6716", "SII6731"] if key == "SII" else [key]
        e = cov.index.isin(names)
        fk = F[e].sum()                                # 0 * nan from an unrelated missing complex would poison every ratio
        if not (np.isfinite(fk) and fk > 0) or e.sum() != len(names):
            return np.nan, np.nan, pd.Series(np.nan, cov.index)
        val, grad = val + c * np.log10(fk), grad + c / (fk * np.log(10)) * e
    u = grad != 0                                    # failed complexes hold nan covariance; they must not leak in
    return val, float(np.sqrt(grad[u] @ C[np.ix_(u, u)] @ grad[u])), pd.Series(grad, cov.index)


def _detected(lines, keys, snr, cov=None):
    """Apply the significance cut also before the assumed Balmer troughs, as in fit_lines."""
    for k in keys:
        if k == "SII":
            ii = ["SII6716", "SII6731"]
            s = lines.reindex(ii)
            v = cov.loc[ii, ii].to_numpy(float).sum() if cov is not None else (s["err"].to_numpy(float) ** 2).sum()
            if not (v > 0 and s["flux"].to_numpy(float).sum() / np.sqrt(v) >= snr):
                return False
        elif not (k in lines.index and lines.at[k, "err"] > 0 and lines.at[k, "flux"] / lines.at[k, "err"] >= snr):
            return False
        elif "snr_raw" in lines and not lines.at[k, "snr_raw"] >= snr:
            return False
    return True


def _missing(lines, keys, snr=3.0, cov=None):
    """'' or why a quantity made of these lines cannot be given: 'X not covered' (no flux) or 'X below S/N 3'."""
    gone = [k for k in keys if not all(k_ in lines.index and np.isfinite(lines.at[k_, "flux"]) for k_ in (("SII6716", "SII6731") if k == "SII" else (k,)))]
    weak = [k for k in keys if k not in gone and not _detected(lines, (k,), snr, cov)]
    return "; ".join([f"{' and '.join(gone)} not covered"] * bool(gone) + [f"{' and '.join(weak)} below S/N {snr:g}"] * bool(weak))


def k_lambda(lam_A, law="ccm89", rv=None):
    """A_lambda / E(B-V) of a law in dustlaw.LAWS.  R_V is 3.1 by default, 4.05 for calzetti00 (a starburst attenuation law)."""
    rv = (4.05 if law == "calzetti00" else 3.1) if rv is None else rv
    return np.reshape(dustlaw.LAWS[law](lam_A, rv) * rv, np.shape(lam_A))[()]


def balmer_ebv(lines, cov, law="ccm89", rv=None, intrinsic=CASE_B["Halpha"], snr=3.0):
    """Gas E(B-V) from Halpha/Hbeta: 2.5 / (k_Hb - k_Ha) log10(ratio / intrinsic).  Not clipped: a value below 0 is
    returned and flagged (noise or a wrong absorption correction, not negative dust).  Case B 2.86 assumes T_e = 1e4 K,
    n_e = 1e2 cm^-3; 3.1 is the usual choice for AGN-like gas.  Returns dict(ebv, err, grad, reason)."""
    if why := _missing(lines, ("Halpha", "Hbeta"), snr):
        return dict(ebv=np.nan, err=np.nan, grad=None, reason=why)
    a = 2.5 / (k_lambda(LAM["Hbeta"], law, rv) - k_lambda(LAM["Halpha"], law, rv))
    v, e, g = log_combo(lines, cov, {"Halpha": a, "Hbeta": -a}, -a * np.log10(intrinsic))
    return dict(ebv=v, err=e, grad=g, reason="negative: Halpha/Hbeta below Case B" if v < 0 else "")


# (index coefficients on log10 flux, polynomial a + b x or 'd16', calibrated index range, scatter dex, reference).  D16's range is
# that of its models, 0.1 to 3 times 12 + log(O/H) = 8.77 (7.77 to 9.25), put through its eq. 3.
CALIB = {"PP04_N2": ({"NII6584": 1, "Halpha": -1}, (8.90, 0.57), (-2.5, -0.3), 0.18, "Pettini & Pagel 2004 eq. 1; 68 % scatter"),
         "PP04_O3N2": ({"OIII5007": 1, "Hbeta": -1, "NII6584": -1, "Halpha": 1}, (8.73, -0.32), (-1.0, 1.9), 0.14, "Pettini & Pagel 2004 eq. 3"),
         "M13_N2": ({"NII6584": 1, "Halpha": -1}, (8.743, 0.462), (-1.6, -0.2), 0.16, "Marino et al. 2013, T_e based"),
         "M13_O3N2": ({"OIII5007": 1, "Hbeta": -1, "NII6584": -1, "Halpha": 1}, (8.533, -0.214), (-1.1, 1.7), 0.18, "Marino et al. 2013, T_e based"),
         "D16": ({"NII6584": 1.264, "SII": -1, "Halpha": -0.264}, "d16", (-0.95, 0.40), None,
                 "Dopita et al. 2016: y = log [N II]/[S II] + 0.264 log [N II]/Ha; 8.77 + y + 0.45 (y + 0.3)^5")}


def metallicity(lines, cov, name="PP04_O3N2", snr=3.0, star_forming=True):
    """12 + log(O/H) by a named strong-line calibration (CALIB) with its error from the full line covariance (for D16 this
    includes the [N II] shared by both ratios).  Each calibration is
    only for star-forming gas: pass star_forming = (classify(...)['bpt'] == 'SF').  Published calibrations disagree by up
    to 0.7 dex (Kewley & Ellison 2008): compare galaxies on one calibration only.  err excludes the calibration's own
    scatter (returned separately).  An index outside the calibrated range gives a value and says so in reason; for D16 the
    value is nan where its fifth-order term passes 0.15 dex (y < -1.1 or > 0.5), because it then runs away (12 + log(O/H) =
    6.0 at y = -1.53).  Returns dict(oh, err, index, grad, scatter, reason)."""
    c, poly, rng, scatter, ref = CALIB[name]
    nan = dict(oh=np.nan, err=np.nan, index=np.nan, grad=None, scatter=scatter, ref=ref)
    if not star_forming:
        return nan | dict(reason="not star-forming gas")
    if why := _missing(lines, c, snr, cov):
        return nan | dict(reason=why)
    x, ex, g = log_combo(lines, cov, c)
    if poly == "d16" and abs(x + 0.3) > 0.8:
        return nan | dict(index=x, reason=f"index {x:.2f} far outside the calibrated range")
    oh, d = (8.77 + x + 0.45 * (x + 0.3) ** 5, 1 + 2.25 * (x + 0.3) ** 4) if poly == "d16" else (poly[0] + poly[1] * x, poly[1])
    return dict(oh=oh, err=abs(d) * ex, index=x, grad=d * g, scatter=scatter, ref=ref,
                reason="" if rng[0] < x < rng[1] else "index outside the calibrated range")


def _sfr_conversion(z_cmb, z_hel, flux_unit, log_c=41.27):
    """Add to log10(Halpha flux) in the table units to obtain the uncorrected log SFR in the aperture."""
    return np.log10(4 * np.pi * (COSMO.luminosity_mpc(z_cmb, z_hel) * MPC_CM) ** 2 * flux_unit) - log_c


def sfr_halpha(lines, cov, z_cmb, z_hel=None, dust=True, law="ccm89", rv=None, flux_unit=1e-17, log_c=41.27):
    """log10 SFR (Msun/yr, Kroupa IMF) = log10 L(Halpha) - 41.27 (Kennicutt & Evans 2012, Table 1; the
    constant 5.45e-42 of Calzetti 2013 is 1.5 % higher).  dust=True corrects with this spectrum's Balmer decrement and
    propagates both lines (with CCM89 log L = 3.36 log Ha - 2.36 log Hb + const: the Hbeta error usually dominates); a
    ratio below Case B gets no correction (E(B-V) clipped at 0), but keeps the error and gradient of the corrected value: the
    dust is no better known on that side of zero.  log_sfr_unclipped follows the measured ratio through zero: use it in the
    mean of many galaxies, where clipping biases high (SYNTHETIC, no dust: +0.02 to +0.05 dex).  Neither is good for that with
    Hbeta below S/N 6: weights 1 / err^2 then pull the unclipped mean 0.04 to 0.12 dex low.  It is the SFR INSIDE the fibre or
    aperture.  Distance: flat LCDM H0 70, Om 0.3 (sky.COSMO); nan where z_cmb <= 0, which is no distance.  Returns dict(log_sfr,
    err, grad, reason, log_sfr_unclipped)."""
    if why := _missing(lines, ("Halpha",) + (("Hbeta",) if dust else ())):
        return dict(log_sfr=np.nan, err=np.nan, grad=None, reason=why, log_sfr_unclipped=np.nan)
    if not z_cmb > 0:
        return dict(log_sfr=np.nan, err=np.nan, grad=None, reason=f"z_cmb = {z_cmb:g} is no distance", log_sfr_unclipped=np.nan)
    const = _sfr_conversion(z_cmb, z_hel, flux_unit, log_c)
    v, e, g = log_combo(lines, cov, {"Halpha": 1.0}, const)
    if not dust:
        return dict(log_sfr=v, err=e, grad=g, reason="", log_sfr_unclipped=v)
    a = k_lambda(LAM["Halpha"], law, rv) / (k_lambda(LAM["Hbeta"], law, rv) - k_lambda(LAM["Halpha"], law, rv))
    u, e, g = log_combo(lines, cov, {"Halpha": 1 + a, "Hbeta": -a}, const - a * np.log10(CASE_B["Halpha"]))
    return dict(log_sfr=max(u, v), err=e, grad=g, reason="" if u > v else "Halpha/Hbeta below Case B: no dust correction", log_sfr_unclipped=u)


def bpt_class(n2ha, o3hb, four_lines_ok, ha_sn):
    """BPT: SF / COMP / SEY / LINER where all four lines have S/N >= 3 (Kauffmann+03, Kewley+01, Schawinski+07);
    WEAK (Ha only), NOEM (Ha S/N < 3), UNK (no data)."""
    x, y, s = np.asarray(n2ha, float), np.asarray(o3hb, float), np.asarray(ha_sn, float)
    c = np.full(x.shape, "UNK", dtype=object)
    c[np.isfinite(s)] = "NOEM"
    c[np.isfinite(s) & (s >= 3)] = "WEAK"
    m = np.asarray(four_lines_ok, bool) & np.isfinite(x) & np.isfinite(y)
    sf = m & (x < 0.05) & (y < 0.61 / (np.where(x < 0.05, x, 0.0) - 0.05) + 1.30)
    agn = m & ((x >= 0.47) | (y > 0.61 / (np.where(x < 0.47, x, 0.0) - 0.47) + 1.19))
    c[m], c[sf], c[agn] = "COMP", "SF", "LINER"
    c[agn & (y > 1.05 * x + 0.45)] = "SEY"
    return c


def whan_class(ha_ew, n2ha):
    """WHAN (Cid Fernandes+11): emission EW(Ha) in A (positive), log [N II]/Ha.  RETIRED_OR_PASSIVE means EW < 3 A; at larger
    EW a ratio that is nan ([N II] lost in the noise) gives UNK."""
    e, x = np.asarray(ha_ew, float), np.asarray(n2ha, float)
    c = np.full(e.shape, "UNK", dtype=object)
    c[np.isfinite(e) & (e < 3)] = "RETIRED_OR_PASSIVE"
    c[np.isfinite(e) & (e >= 3) & np.isfinite(x) & (x < -0.4)] = "SF"
    c[np.isfinite(e) & (e >= 3) & (e < 6) & np.isfinite(x) & (x >= -0.4)] = "WAGN"
    c[np.isfinite(e) & (e >= 6) & np.isfinite(x) & (x >= -0.4)] = "SAGN"
    return c


def fibre_passive(whan, ha_ew, d4000):
    """Does a central spectrum support a passive label?  +1 supported, -1 contradicted, 0 neither, -9 no spectrum.
    Supported: EW(Ha) < 3 (WHAN retired where no EW is given), unless Dn4000 < 1.5.  Contradicted: WHAN SF, EW >= 6 (not AGN), or Dn4000 < 1.3.
    Spectra are a check, not a truth label."""
    w = np.char.lower(np.asarray(whan, dtype=str))
    e, d = np.asarray(ha_ew, float), np.asarray(d4000, float)
    pas = np.isin(w, ["retired", "passive", "retired_or_passive"])
    has = np.isfinite(e) | np.isfinite(d) | np.isin(w, ["sf", "wagn", "sagn"]) | pas
    sup = np.where(np.isfinite(e), e < 3, pas) & ~(np.isfinite(d) & (d < 1.5))
    con = (w == "sf") | (np.isfinite(e) & (e >= 6) & ~np.isin(w, ["wagn", "sagn"])) | (np.isfinite(d) & (d < 1.3))
    return np.where(~has, -9, np.where(con, -1, np.where(sup, 1, 0)))


def classify(lines, snr=3.0):
    """BPT ([N II]) and WHAN class.  BPT with all four lines at S/N >= snr: SF below Kauffmann+03, AGN above Kewley+01
    split SEY / LINER by Schawinski+07 (y = 1.05 x + 0.45), COMP between; N2SF / N2UNK with only Halpha and [N II]
    (x < -0.4, Brinchmann+04); WEAK (Halpha only) / NOEM (Halpha observed, below S/N snr) / UNK (Halpha not observed).
    WHAN (Cid Fernandes+11): SF, SAGN, WAGN, RETIRED_OR_PASSIVE (EW < 3 A), UNK.  At EW >= 3 A with [N II] below S/N snr the
    ratio is noise: SF when the 95 % upper limit of [N II] already puts it below -0.4 (metal-poor gas), else UNK."""
    d = {k: _detected(lines, (k,), snr) for k in ("Halpha", "NII6584", "Hbeta", "OIII5007")}
    pos = lines["flux"].reindex(list(d)).fillna(-1) > 0
    x = np.log10(lines.at["NII6584", "flux"] / lines.at["Halpha", "flux"]) if pos[["Halpha", "NII6584"]].all() else np.nan
    y = np.log10(lines.at["OIII5007", "flux"] / lines.at["Hbeta", "flux"]) if pos[["Hbeta", "OIII5007"]].all() else np.nan
    bpt = "N2SF" if x < -0.4 else "N2UNK"
    if all(d.values()) or not (d["Halpha"] and d["NII6584"]):
        seen = "Halpha" in lines.index and np.isfinite(lines.at["Halpha", "flux"])
        bpt = str(bpt_class([x], [y], [all(d.values())], [9.0 if d["Halpha"] else 0.0 if seen else np.nan])[0])
    ew, xw = lines.at["Halpha", "ew"] if "Halpha" in lines.index else np.nan, x
    if not (d["Halpha"] and d["NII6584"]):
        n2, e2 = (lines.at["NII6584", k] if "NII6584" in lines.index else np.nan for k in ("flux", "err"))
        xw = np.log10((max(n2, 0.0) + ndtri(0.95) * e2) / lines.at["Halpha", "flux"]) if d["Halpha"] else np.nan
        xw = xw if xw < -0.4 else np.nan
    whan = str(whan_class([ew], [xw])[0])
    return dict(bpt=bpt, whan=whan, log_n2ha=x, log_o3hb=y)


# ------------------------------------------------------------------ absorption indices
DN4000 = ((3850.0, 3950.0), (4000.0, 4100.0))                    # Balogh+99, F_nu, rest air
INDEX = {"HdA": ((4083.500, 4122.250), (4041.600, 4079.750), (4128.500, 4161.000)),    # Worthey & Ottaviani 1997
         "HgA": ((4319.750, 4363.500), (4283.500, 4319.750), (4367.250, 4419.750)),    # (feature, blue, red)
         "Hb": ((4847.875, 4876.625), (4827.875, 4847.875), (4876.625, 4891.625)),     # Worthey+94 / Trager+98
         "Mgb": ((5160.125, 5192.625), (5142.625, 5161.375), (5191.375, 5206.375)),
         "Fe5270": ((5245.650, 5285.650), (5233.150, 5248.150), (5285.650, 5318.150)),
         "Fe5335": ((5312.125, 5352.125), (5304.625, 5315.875), (5353.375, 5363.375))}
SIGMA_RESPONSE = {"HdA": (-0.12753796368401438, 0.020975428093019777), "Dn4000": (-0.004557595980746966, 0.004212522149884772)}


def _band(lam, good, lo, hi, npts=101):
    """Band rule: (grid, pixel j0, j1, weight t) for 101-point linear interpolation over good pixels; None when an edge
    is not bracketed or two good pixels inside the band are > 1.5 nominal steps apart."""
    w, idx = lam[good], np.flatnonzero(good)
    i0, i1 = np.searchsorted(w, lo, "right") - 1, np.searchsorted(w, hi, "left")
    if w.size < 3 or i0 < 0 or i1 >= w.size:
        return None
    if np.any(np.diff(idx[i0:i1 + 1]) > 1) or _gaps(lam)[idx[i0]:idx[i1]].any():
        return None
    g = np.linspace(lo, hi, npts)
    j = np.clip(np.searchsorted(w, g, "right") - 1, 0, w.size - 2)
    return g, idx[j], idx[j + 1], (g - w[j]) / (w[j + 1] - w[j])


def _mean_op(lam, good, lo, hi, fnu=False):
    b = _band(lam, good, lo, hi)
    if b is None:
        return None
    g, j0, j1, t = b
    q = np.full(g.size, 1.0 / (g.size - 1))
    q[[0, -1]] *= 0.5
    q = q * g ** 2 if fnu else q
    a = np.zeros(lam.size)
    np.add.at(a, j0, q * (1 - t)), np.add.at(a, j1, q * t)
    return a


def smoothing_operator(lam, fwhm_in, fwhm_out):
    """Sparse matrix S taking a spectrum from FWHM fwhm_in (A, per pixel, same frame as lam) to fwhm_out with a Gaussian
    truncated at 4 sigma.  Give S as `op` to the index functions so errors stay exact; rows where fwhm_in > fwhm_out
    are dropped (identity row, marked False in the returned ok)."""
    delta = np.asarray(fwhm_out, float) ** 2 - np.broadcast_to(fwhm_in, lam.shape) ** 2
    s = np.sqrt(np.clip(delta, 0, None)) / FWHM
    ok, rows, cols, vals = np.isfinite(delta) & (delta >= 0), [], [], []
    for i in range(lam.size):
        broaden = ok[i] and s[i] > 0                   # same resolution: a valid identity row
        j = np.flatnonzero(np.abs(lam - lam[i]) <= 4 * s[i]) if broaden else np.array([i])
        w = np.exp(-0.5 * ((lam[j] - lam[i]) / s[i]) ** 2) if broaden else np.ones(1)
        rows += [i] * j.size
        cols += list(j)
        vals += list(w / w.sum())
    return csr_matrix((vals, (rows, cols)), shape=(lam.size, lam.size)), ok


def _prep(flux, var, good, op):
    if op is None:
        return np.where(good, np.asarray(flux, float), 0.0), good, (lambda g: g)            # NaN flux in empty pixels must not enter the band means
    S, ok = op
    f = S @ np.where(good, flux, 0.0)
    return f, ok & (S @ (~good).astype(float) == 0), (lambda g: S.T @ g)


def dn4000(lam, flux, var, good=None, op=None, *, return_gradient=False):
    """Balogh+99 narrow 4000 A break <F_nu>(4000-4100) / <F_nu>(3850-3950) on rest-air arrays (rest_frame output).
    F_nu is essential (F_lambda lowers it by about 0.09).  Returns dict(value, err, reason).
    With return_gradient=True a successful result includes grad with respect to the original input fluxes."""
    good = np.isfinite(flux) & np.isfinite(var) & (var > 0) & (True if good is None else good)
    f, gd, back = _prep(flux, var, good, op)
    ab, ar = _mean_op(lam, gd, *DN4000[0], fnu=True), _mean_op(lam, gd, *DN4000[1], fnu=True)
    if ab is None or ar is None:
        return dict(value=np.nan, err=np.nan, reason="band gap or edge")
    B, R = ab @ f, ar @ f
    if not (B > 0 and R > 0):
        return dict(value=np.nan, err=np.nan, reason="non-positive band mean")
    g = back(ar / B - R * ab / B ** 2)
    out = dict(value=R / B, err=float(np.sqrt(np.nansum(g ** 2 * np.where(good, var, 0)))), reason="")
    if return_gradient:
        out["grad"] = g
    return out


def lick(lam, flux, var, name="HdA", good=None, op=None, *, return_gradient=False):
    """Atomic index (A, absorption positive) at the spectrum's own resolution, as MPA-JHU measures them (no broadening to
    Lick/IDS): integral of 1 - F/C over the feature, C a straight line through the side-band means at their midpoints.
    Error by first-order propagation of the pixel variance.  Returns dict(value, err, cont (C at the feature centre), reason).
    With return_gradient=True a successful measurement includes grad and cont_grad, the derivatives
    of the index and its central pseudo-continuum with respect to the original fluxes."""
    good = np.isfinite(flux) & np.isfinite(var) & (var > 0) & (True if good is None else good)
    f, gd, back = _prep(flux, var, good, op)
    feat, blue, red = INDEX[name]
    ab, ar, fb = _mean_op(lam, gd, *blue), _mean_op(lam, gd, *red), _band(lam, gd, *feat)
    if ab is None or ar is None or fb is None:
        return dict(value=np.nan, err=np.nan, cont=np.nan, reason="band gap or edge")
    g, j0, j1, t = fb
    mb, mr, tt = ab @ f, ar @ f, (g - np.mean(blue)) / (np.mean(red) - np.mean(blue))
    C, F = mb * (1 - tt) + mr * tt, f[j0] * (1 - t) + f[j1] * t
    if not np.all(C > 0):
        return dict(value=np.nan, err=np.nan, cont=np.nan, reason="non-positive pseudo-continuum")
    h = np.full(g.size, (feat[1] - feat[0]) / (g.size - 1))
    h[[0, -1]] *= 0.5
    grad = (np.sum(h * F * (1 - tt) / C ** 2)) * ab + (np.sum(h * F * tt / C ** 2)) * ar
    np.add.at(grad, j0, -h * (1 - t) / C), np.add.at(grad, j1, -h * t / C)
    gn = back(grad)
    out = dict(value=float(np.sum(h * (1 - F / C))), err=float(np.sqrt(np.nansum(gn ** 2 * np.where(good, var, 0)))),
               cont=float(np.interp(np.mean(feat), g, C)), reason="")
    if return_gradient:
        out["grad"] = gn
        t0 = float(np.interp(np.mean(feat), g, tt))
        out["cont_grad"] = back((1 - t0) * ab + t0 * ar)
    return out


def mgfe_from_indices(r, var, *, return_gradient=False):
    """[MgFe]' and error in A from Mgb, Fe5270 and Fe5335 lick(..., return_gradient=True) results.
    Combine derivatives before propagating the input pixel variances: the two iron sidebands overlap.
    A non-positive Mg b or weighted Fe absorption gives no index. With return_gradient=True
    append the derivative with respect to the original fluxes, or None for a missing index."""
    mg, a, b = (r[k] for k in ("Mgb", "Fe5270", "Fe5335"))
    fe = 0.72 * a["value"] + 0.28 * b["value"]
    if not (mg["value"] > 0 and fe > 0):
        return (np.nan, np.nan, None) if return_gradient else (np.nan, np.nan)
    v = np.sqrt(mg["value"] * fe)
    grad = (fe * mg["grad"] + mg["value"] * (0.72 * a["grad"] + 0.28 * b["grad"])) / (2 * v)
    used = grad != 0
    result = float(v), float(np.sqrt(grad[used] ** 2 @ np.asarray(var, float)[used]))
    return (*result, grad) if return_gradient else result


def _metal_projection(a, b, sx, sy, rho, confidence):
    """Extrema of sqrt(A B) on the joint ellipse intersected with nonnegative A and B."""
    # A = a + x cos(t), B = b + y cos(t) + z sin(t). This also covers a
    # singular covariance (a line segment). A constant coordinate is allowed.
    radius = np.sqrt(-2. * np.log1p(-confidence))
    x, w = radius * sx, radius * sy
    y, z = w * rho, w * np.sqrt(max(0., 1. - rho**2))
    # d(A B)/dt = -p sin(t) + q cos(t) - r sin(2t) + s cos(2t).
    # Use the polynomial in tan(t/2) and explicitly include the missing pi.
    p, q, r, s = a * y + b * x, a * z, x * y, x * z
    roots = np.roots([s - q, 4*r - 2*p, -6*s, -4*r - 2*p, s + q])
    angles = [0., .5*np.pi, np.pi, 1.5*np.pi]
    angles.extend(2. * np.arctan(roots.real[np.abs(roots.imag) < 1.e-7]))
    # Include crossings of the axes. A tangent can be the only allowed point.
    for c, width, phi in ((a, x, 0.), (b, w, np.arctan2(z, y))):
        if width > 0 and abs(c) <= width * (1. + 1.e-14):
            dt = np.arccos(np.clip(-c / width, -1., 1.))
            angles.extend((phi - dt, phi + dt))
    cs = np.cos(angles)
    u, v = a + x * cs, b + y * cs + z * np.sin(angles)
    u[np.abs(u) <= 1.e-13 * max(abs(a), x)] = 0.
    v[np.abs(v) <= 1.e-13 * max(abs(b), w)] = 0.
    ok = (u >= 0.) & (v >= 0.)
    if not ok.any():
        return np.nan, np.nan, "incompatible"
    values = np.sqrt(u[ok] * v[ok])
    lo, hi = float(values.min()), float(values.max())
    return lo, hi, "upper_limit" if lo == 0. else "two_sided"


def mgfe_interval(r, var, *, confidence=.95):
    """Signed Mg b, weighted Fe and an interval for [MgFe]' from native pixel derivatives.

    Supply Mgb, Fe5270 and Fe5335 from lick(..., return_gradient=True). The
    weighted iron line is 0.72 Fe5270 + 0.28 Fe5335 (Thomas et al. 2003, eq. 12).
    The projected joint ellipse has at least nominal coverage for nonnegative
    true absorption with jointly Gaussian index errors of known covariance.
    Real pixel propagation is first order, especially uncertain at low continuum S/N.
    value and err retain the conventional positive-only measurement. product_debiased
    is the signed product less the cross covariance (A^2). It can be negative.
    status distinguishes two_sided, upper_limit, incompatible and missing.
    """
    if not 0. < confidence < 1.:
        raise ValueError("confidence must be strictly between zero and one")
    mg, f1, f2 = (r[k] for k in ("Mgb", "Fe5270", "Fe5335"))
    a = float(mg["value"])
    b = float(.72 * f1["value"] + .28 * f2["value"])
    out = dict(mgb=a, fe=b, confidence=float(confidence), status="missing", lower=np.nan, upper=np.nan,
               value=np.nan, err=np.nan, mgb_err=np.nan, fe_err=np.nan, cov=np.nan, product_debiased=np.nan)
    if not np.isfinite([a, b]).all():
        return out
    var = np.asarray(var, float)
    if var.ndim != 1 or any("grad" not in k or np.shape(k["grad"]) != var.shape for k in (mg, f1, f2)):
        raise ValueError("need a pixel gradient for each line, use return_gradient=True")
    g = np.stack([mg["grad"], .72 * f1["grad"] + .28 * f2["grad"]])
    if not np.isfinite(g).all():
        raise ValueError("nonfinite line gradient")
    used = np.any(g != 0, axis=0)
    if not np.all(np.isfinite(var[used]) & (var[used] >= 0)):
        raise ValueError("invalid pixel variance in a measured line")
    m = (g[:, used] * var[used]) @ g[:, used].T
    sx, sy = np.sqrt(np.diag(m))
    cross = float(m[0, 1])
    rho = float(np.clip(cross / (sx * sy), -1., 1.)) if sx and sy else 0.
    lo, hi, status = _metal_projection(a, b, sx, sy, rho, confidence)
    value, err = mgfe_from_indices(r, var)
    out.update(value=value, err=err, mgb_err=float(sx), fe_err=float(sy), cov=cross, product_debiased=a*b - cross,
               lower=lo, upper=hi, status=status)
    return out


def hdelta_infill(f_hbeta, ebv, cont_hdelta, law="ccm89"):
    """Amount (A) to ADD to a raw HdeltaA for Hdelta emission predicted from Hbeta (flux, same unit as cont x A) by Case B
    0.259 reddened by gas E(B-V) (clipped at 0).  cont_hdelta = lick(...)['cont'] for HdA."""
    r = CASE_B["Hdelta"] * 10 ** (-0.4 * max(ebv, 0.0) * (k_lambda(LAM["Hdelta"], law) - k_lambda(LAM["Hbeta"], law)))
    return r * f_hbeta / cont_hdelta


def sigma_correct(value, sigma_kms, name="HdA"):
    """Index at zero stellar dispersion for an index measured at 6 A rest FWHM (smooth with smoothing_operator first):
    I0 = (I + w A) / (1 - w B), w = (sigma/200)^2, sigma clipped to 0-350 km/s.  A, B fitted on 40 BC03-MILES templates
    (HdA residual rms 0.036 A).  Not for indices at native resolution."""
    A, B = SIGMA_RESPONSE[name]
    w = (np.clip(sigma_kms, 0, 350) / 200.0) ** 2
    return (np.asarray(value, float) + w * A) / (1 - w * B)


def sigma_aperture(sigma, r_ap, r_e, to="re"):
    """Velocity dispersion from a circular aperture of radius r_ap to R_e (Cappellari+06, sigma ~ R^-0.066 +- 0.035) or to
    R_e/8 (to='re8', Jorgensen+95 exponent -0.04 as quoted by Cappellari+06).  r_ap, r_e in the same unit."""
    s, r = (0.066, r_e) if to == "re" else (0.04, np.asarray(r_e, float) / 8)
    return np.asarray(sigma, float) * (np.asarray(r_ap, float) / r) ** s


def sigma_intrinsic(sigma_obs_kms, fwhm_inst_A, lam_A):
    """Remove the instrument in quadrature: sqrt(sigma_obs^2 - (c FWHM / 2.3548 lambda)^2); nan where it would be imaginary."""
    s2 = np.asarray(sigma_obs_kms, float) ** 2 - (C_KMS * np.asarray(fwhm_inst_A, float) / (FWHM * np.asarray(lam_A, float))) ** 2
    return np.sqrt(np.where(s2 >= 0, s2, np.nan))


# ------------------------------------------------------------------ fibre apertures
def fibre_capture(r_arcsec, a=1.5, fwhm=1.5):
    """Fraction of a point source's light, r arcsec from the fibre centre, that a fibre of radius a collects after a
    Gaussian PSF (Rice CDF).  With r = the supernova's offset from the fibre this says how
    much the fibre sees of the site itself, which is usually little: a fibre spectrum describes the host's centre."""
    s = fwhm / FWHM
    return ncx2.cdf((a / s) ** 2, 2, (np.asarray(r_arcsec, float) / s) ** 2)


def fibre_fraction(r_e, n=1.0, a=1.5, fwhm=1.5, ngrid=4000):
    """Fraction of a circular Sersic galaxy's light (half-light radius r_e arcsec, index n) in a centred fibre of radius a
    after a Gaussian PSF.  b_n as in measure.escape_speed.  Elliptical or off-centre hosts need an image instead."""
    b = 2 * n - 1 / 3 + 0.009876 / n
    r = np.linspace(0.0, max(30 * r_e, a + 6 * fwhm), ngrid)
    w = np.exp(-b * (r / r_e) ** (1 / n)) * r
    return float(np.sum(w * fibre_capture(r, a, fwhm)) / np.sum(w))


def fibre_fraction_mag(fibre_mag, total_mag):
    """From catalogue magnitudes, e.g. SDSS fiberMag (or fiber2Mag for BOSS) against cModelMag; DESI uses
    FIBERFLUX_R / FLUX_R directly.  Never 1 / APERCORR from FastSpecFit: it also holds fibre losses (0.29 dex off)."""
    return 10 ** (-0.4 * (np.asarray(fibre_mag, float) - np.asarray(total_mag, float)))


def fibre_fraction_apflux(apflux, flux, r_fib, aprad=(0.5, 0.75, 1.0, 1.5, 2.0, 3.5, 5.0, 7.0)):
    """Legacy Surveys APFLUX at the 8 aperture radii, log-radius interpolated to r_fib, over the total FLUX.
    Values above 1.25 x FLUX at 7" mark a shredded total; below 0.2, little coverage."""
    ap = np.asarray(apflux, float)
    ok = np.isfinite(ap) & (ap > 0)
    return float(np.exp(np.interp(np.log(r_fib), np.log(np.asarray(aprad)[ok]), np.log(ap[ok]))) / flux) if ok.sum() >= 2 else np.nan


def aperture_scale(fraction):
    """Hopkins+03-style factor from a fibre quantity to the whole galaxy: 1 / fraction.  It assumes the fibre's
    SFR-to-light (or line-to-light) ratio holds everywhere, which radial gradients break; treat as an order of magnitude."""
    return 1.0 / np.asarray(fraction, float)


# ------------------------------------------------------------------ IFU cubes
def read_cube(path, instrument):
    """MUSE (ESO Phase 3 DATA / STAT, air, 1e-20), MaNGA LOGCUBE (FLUX / IVAR / MASK bit 10 DONOTUSE, vacuum, 1e-17 per
    spaxel, LSF from SPECRES) or CALIFA (primary, ERROR, BADPIX, air, 1e-16, FWHM 6 A for V500).
    Returns dict(wave_vac, data, var (nl, ny, nx, memory-mapped), unit, fwhm, wcs, instrument, frame_in, header)."""
    import re
    import astropy.units as u
    from astropy.io import fits
    from astropy.wcs import WCS
    h = fits.open(path, memmap=True)
    if instrument == "MUSE":
        hd, data, var, frame, unit = h["DATA"].header, h["DATA"].data, h["STAT"].data, "air", 1e-20
        lam = (np.arange(hd["NAXIS3"]) + 1 - hd["CRPIX3"]) * hd.get("CD3_3", hd.get("CDELT3")) + hd["CRVAL3"]
        lam = lam * u.Unit(str(hd.get("CUNIT3", "Angstrom")).strip() or "Angstrom").to(u.AA)
        fw = 5.835e-8 * lam ** 2 - 9.080e-4 * lam + 5.983                          # Bacon+17 eq. 8
    elif instrument == "MaNGA":
        hd, data, frame, unit, lam = h["FLUX"].header, h["FLUX"].data, "vacuum", 1e-17, np.asarray(h["WAVE"].data, float)
        iv = h["IVAR"].data
        var = np.where((iv > 0) & ((h["MASK"].data & (1 << 10)) == 0), 1 / np.where(iv > 0, iv, 1), np.nan)
        fw = lam / (np.asarray(h["SPECRES"].data, float) if "SPECRES" in h else 2000.0)
    elif instrument == "CALIFA":
        hd, data, frame, unit = h[0].header, h[0].data, "air", 1e-16
        lam = (np.arange(hd["NAXIS3"]) + 1 - hd["CRPIX3"]) * hd["CDELT3"] + hd["CRVAL3"]
        var = h["ERROR"].data.astype(float) ** 2
        var = np.where(h["BADPIX"].data == 0, var, np.nan) if "BADPIX" in h else var
        fw = np.full(lam.size, 6.0)
    else:
        raise ValueError("instrument must be MUSE, MaNGA or CALIFA")
    m = re.search(r"10\*\*\(?\s*(-?\d+)", str(hd.get("BUNIT", ""))) or re.search(r"1[eE]\s*(-?\d+)", str(hd.get("BUNIT", "")))
    n = refractive_index(lam) if frame == "air" else 1.0
    return dict(wave_vac=lam * n, data=data, var=var, unit=10.0 ** int(m.group(1)) if m else unit,
                fwhm=fw * n, wcs=WCS(hd).celestial, instrument=instrument, frame_in=frame, header=hd, hdul=h)


def circle_weights(ny, nx, xc, yc, r_pix, ss=None):
    """Fractional-area weights of a circle (0-based pixel centre xc, yc, pixel i spans i-0.5..i+0.5).
    Returns (W, geometric coverage = sum W / pi r^2). The default integrates
    the actual intersection. Specify a positive integer ss to reproduce an
    ss by ss subpixel estimate, which can give coverage greater than one.
    """
    if ss is None:
        w = _aperture.circle((ny, nx), xc, yc, r_pix)
        return w, float(np.clip(w.sum() / (np.pi * r_pix**2), 0., 1.))
    if not isinstance(ss, (int, np.integer)) or isinstance(ss, bool) or ss <= 0:
        raise ValueError("ss must be a positive integer")
    if not 0. < r_pix < np.inf:
        raise ValueError("aperture radius must be finite and positive")
    if not np.isfinite([xc, yc]).all():
        raise ValueError("aperture centre must be finite")
    W = np.zeros((ny, nx))
    x0, x1 = max(int(np.floor(xc - r_pix - 1)), 0), min(int(np.ceil(xc + r_pix + 1)) + 1, nx)
    y0, y1 = max(int(np.floor(yc - r_pix - 1)), 0), min(int(np.ceil(yc + r_pix + 1)) + 1, ny)
    if x1 <= x0 or y1 <= y0:
        return W, 0.0
    o = (np.arange(ss) + 0.5) / ss - 0.5
    X, Y = np.meshgrid((np.arange(x0, x1)[:, None] + o).ravel(), (np.arange(y0, y1)[:, None] + o).ravel())
    W[y0:y1, x0:x1] = (((X - xc) ** 2 + (Y - yc) ** 2) <= r_pix ** 2).reshape(y1 - y0, ss, x1 - x0, ss).mean(axis=(1, 3))
    return W, float(W.sum() / (np.pi * r_pix ** 2))


def extract_aperture(cube, ra, dec, radius_arcsec, psf_sigma_arcsec=0.0, *, covariance="approx"):
    """Spectrum in a circle at a sky position: sum w D, variance sum w^2 V; spaxels with bad data or variance drop out per
    wavelength (no filling).  The completeness column gives the fraction of aperture weight retained.  Below 0.95 the
    partial sum is kept with zero inverse variance to exclude the affected wavelength from fits and indices.
    Use ICRS ra, dec (degrees). The aperture and Gaussian use the local WCS Jacobian,
    allowing unequal scales and tilted axes. Assume constant geometry over the aperture.
    coverage_geometric is the area fraction before the optional Gaussian matching step.
    coverage uses the full aperture after smoothing, including light lost at the edge.
    completeness is conditional on being inside the cube and fraction_retained is the
    product of coverage and completeness. Spatial masks in both input arrays count.
    covariance="drp" uses the sparse MaNGA GRIZ correlations at each wavelength, with linear
    interpolation and constant extension outside the anchors. Unsupported channels have zero
    inverse variance. See cov_factor, covariance_supported and covariance_edge columns.
    The default covariance="approx" raises MaNGA variance by the Law+16 factor
    (1 + 1.62 log10 n_eff)^2, n_eff = (sum w)^2 / sum w^2 capped at 100, for correlated spaxels.  For MUSE / CALIFA
    scale errors by max(1, sqrt(chi2_nu)) of the line fit instead, as fit_complex does.
    Accept a site only with coverage >= 0.99 and completeness >= 0.95 near the lines.  Check the WCS first."""
    from . import _spatial
    if covariance not in ("approx", "drp"):
        raise ValueError("covariance must be approx or drp")
    if not 0. <= psf_sigma_arcsec < np.inf:
        raise ValueError("psf_sigma_arcsec must be finite and nonnegative")
    x, y, j = _spatial.geometry(cube["wcs"], ra, dec)
    W, geometry, cov = _spatial.weights(cube["data"].shape[1:], x, y, j, radius_arcsec, psf_sigma_arcsec)
    ys, xs = np.nonzero(W)
    if ys.size == 0:
        raise ValueError("position outside the cube")
    sel = W[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    w = W[ys.min():ys.max() + 1, xs.min():xs.max() + 1][sel]
    D = floats(cube["data"][:, ys.min():ys.max() + 1, xs.min():xs.max() + 1])[:, sel]
    V = floats(cube["var"][:, ys.min():ys.max() + 1, xs.min():xs.max() + 1])[:, sel]
    ok = np.isfinite(D) & np.isfinite(V) & (V > 0)
    flux, var, comp = np.where(ok, D, 0) @ w, np.where(ok, V, 0) @ w ** 2, ok @ w / w.sum()
    comp = np.clip(comp, 0., 1.)
    n_eff = w.sum() ** 2 / (w ** 2).sum()
    if covariance == "drp":
        from . import _mangacov
        weighted_sigma = np.sqrt(np.where(ok, V, 0.))*w
        total, support, edge, knots = _mangacov.project(cube, ys, xs, weighted_sigma)
        fcov, model = None, "drp"
    else:
        model = "law16" if cube["instrument"] == "MaNGA" else "diagonal"
        fcov = float(1 + 1.62 * np.log10(min(n_eff, 100.0))) if model == "law16" and n_eff > 1 else 1.0
        total = var * fcov**2
    iv = np.divide(1., total, out=np.zeros_like(var), where=(total > 0) & (comp >= MIN_COMPLETENESS))
    t = _table(cube["wave_vac"], flux, iv, cube["fwhm"], frame_in=cube["frame_in"], flux_unit=cube["unit"],
               source=cube["instrument"], ra=ra, dec=dec, radius_arcsec=radius_arcsec,
               x_pix=x, y_pix=y, coverage=cov, coverage_geometric=geometry, psf_sigma_arcsec=float(psf_sigma_arcsec),
               pixel_area_arcsec2=float(abs(np.linalg.det(j))),
               n_eff=float(n_eff), cov_factor=fcov, spatial_covariance=model)
    if model == "drp":
        t.attrs["covariance_anchors"] = knots
        t["cov_factor"] = np.sqrt(np.divide(total, var, out=np.full_like(total, np.nan), where=support))
        t["covariance_supported"] = support
        t["covariance_edge"] = edge
    t["completeness"] = comp
    t["fraction_retained"] = comp * cov
    return t

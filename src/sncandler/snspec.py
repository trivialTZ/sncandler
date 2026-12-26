"""Supernova spectra: read a file into one table, move it to the rest frame, measure broad absorption lines (velocity at
the minimum, pseudo-equivalent width) and narrow interstellar lines (Na I D, the 6283 A band), stack spectra by group
with one vote per supernova, fit a dust law or a blue-only shape to a group difference, and fold synthetic photometry.

Conventions
    wave       Angstrom.  wave_obs as in the file (heliocentric); rest = wave_obs / (1 + z_hel), never a CMB or flow z.
               Line wavelengths are AIR; pass medium='vacuum' for vacuum files and they are converted first.
    flux, err  any F_lambda units; err is 1 sigma, nan when the file documents none.  Negative fluxes are kept.
    velocity   km/s, POSITIVE = blueshifted absorption (relativistic Doppler about lam0).
    pEW, EW    rest-frame Angstrom, absorption positive; negative values are kept.
A measurement that fails returns nan and a reason string; nothing is filled in.

Methods (checks in docs/VALIDATION.md)
    measure_line   velocity: local-quadratic smoother ( FWHM max(3500 km/s, 4 pixels);
                   straight pseudo-continuum between the bounding maxima; parabola-refined minimum; Monte Carlo over noise,
                   smoothing scale 0.7-1.5x and endpoint position.  pEW: anchors on a
                   Gaussian-smoothed curve of FWHM max(1500 km/s, resolution); integral of the UNSMOOTHED flux; H-alpha/[N II]
                   and the O2 B band dropped; the one pEW operator that matched a published table without an offset.
                   Windows: about those of Folatelli+13; Si II 6355 has
                   its own, with a trough-first endpoint search (a fast trough can sit inside the blue window).
    si_doublet     one-doublet Gaussian ('gauss1', Childress/Burgaz/Harvey convention) and its two-doublet HVF test, on pixels
                   clear of Na I D (host and Milky Way): host sodium at 5893 A looks like silicon at 22,600 km/s.
    narrow_line, line_residual, matched_filter_ew, coadd, stack, bootstrap_stack
                   Na I D and 6283 A stacks: windows, observed
                   masks, quadratic sideband continuum, 0.015 noise floor, per-SN coadd, capped weights, SE = 1.10 x
                   max(host-cluster bootstrap, analytic).
    fit_difference weighted least squares of a dust law and the blue-only shape
                   max(F99_2.8 - F99_2.8(5500 A), 0); errors by refitting bootstrap draws.
    synth_mag      photon-counting AB, integrated on filter + spectrum nodes.

Lessons
  * Minimum and doublet-centroid velocities differ by a profile-dependent amount (median -49 km/s); published operators
    differ too (Burgaz+25 - Harvey+25 = +80 km/s on the same files).  Compare groups with both.
  * Quoted errors are noise + method; repeat spectra scatter more (v_err_tot at least).  Same-night ZTF DR2 pairs need floors: Si II 6355
    v ~ 300 km/s (v_err_rec uses 240 / 370), pEW 6355 ~ 12 A, pEW 5972 ~ 5 A (pew_err_rec).
  * Trust Si II 6355 velocities.  Si II 5972 / 4130 and O I minima scatter 300-500 km/s against published values; Ca II
    H&K and IR minima jump between high- and photospheric-velocity parts; the S II W has two troughs: pEW only.
  * Smoothing lowers pEW (an operator at 4300 km/s read 3-8 A low); binned spectra (SUGAR, 1500 km/s) too.
  * Host light dilutes depth and pEW; the velocity barely moves.  Nothing here subtracts a host.
  * SEDm (R ~ 100) cannot resolve Na I D; R ~ 500 blends the doublet.  Na I D through a slit or fibre also holds the host's
    STELLAR Na: subtract the host first.
  * The 6283 A band sits beside host [O I] 6300 and the Si II flank of the supernova, so its strength mixes several sources.
    Neither it nor Na I D is an A_V.
  * ZTF DR2 ascii spectra are often pre-smoothed (pixel scatter understates noise; hence the 0.015 floor), and their third
    column is undocumented, so it is not read as an error.  A bare word 'vacuum' in a FITS header is not evidence of
    vacuum wavelengths (ESO headers name a 'Vacuum' sensor; their air flag is TUCD1 'em.wl;obs.atmos').
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ._arrays import floats, median_nearest
from .dustlaw import LAWS
from .frames import air_to_vac, vac_to_air  # noqa: F401  (both are part of this module)
from .sky import C_KMS

TELLURIC = {"O2_gamma": (6272.0, 6320.0), "O2_B": (6862.0, 6950.0), "O2_A": (7588.0, 7692.0)}     # observed air A
SKY = {"OI_5577": (5570.0, 5584.0), "MW_NaD": (5881.0, 5904.0), "OI_6364": (6358.0, 6370.0)}      # observed; MW at z = 0
HOST_LINES = {"OII": 3727.4, "Hb": 4861.33, "OIII4959": 4958.91, "OIII5007": 5006.84, "NII6548": 6548.05, "Ha": 6562.80,
              "NII6583": 6583.45, "SII6716": 6716.44, "SII6731": 6730.82}                          # rest air A
# broad features: lam0 (air, BSNIP; None = pEW only), blue and red endpoint windows (rest A)
LINES = {"CaHK": (3945.28, (3500, 3800), (3900, 4000)), "Si4130": (4129.73, (3900, 4000), (4000, 4150)),
         "MgII": (None, (4000, 4150), (4450, 4700)), "FeII": (None, (4450, 4700), (5050, 5300)),
         "SIIW": (None, (5050, 5300), (5500, 5700)), "Si5972": (5971.85, (5500, 5700), (5800, 6000)),
         "Si6355": (6355.0, (5800, 6150), (6200, 6600)), "OI7774": (7773.37, (7100, 7450), (7600, 7950)),
         "CaNIR": (8578.75, (7600, 7950), (8200, 8800))}
FLOOR_V = {"lowres": 240.0, "other": 370.0}       # Si II 6355 v_min, same-date repeat floors (136 ZTF DR2 pairs)
CALIB_V = 100.0                                    # km/s between well-calibrated spectra of one SN at one phase (v_err_tot)
PHASES = {"Si6355": (-20.0, 20.0)}                 # rest days from maximum in which the feature is that line (measure_line, phase)
HVF_PHASE, HVF_DV = 5.0, (4000.0, 8000.0)          # no high-velocity test later than this phase; separation taken for silicon, km/s
NA_D = (5889.95, 5895.92)                          # rest air A
FLOOR_PEW = {"Si6355": 12.0, "Si5972": 5.0}       # same-night repeat floors, 162 ZTF DR2 pairs (docs/VALIDATION.md)
NARROW = {"NaID": dict(lam0=5892.94, cont=((5842.0, 5868.0), (5910.0, 5944.0)), box=11.0, fwhm=6.0, doublet=(5889.95, 5895.92)),
          "DIB6283": dict(lam0=6283.84, cont=((6248.0, 6273.0), (6306.0, 6332.0)), box=7.0, fwhm=4.0),
          "DIB5780": dict(lam0=5780.48, cont=((5748.0, 5772.0), (5788.0, 5792.0), (5803.0, 5824.0)), box=4.5, fwhm=2.1)}
# near-maximum slopes: ('ln', d ln v / dt per day, se) from SUGAR (583 spectra, 152 SNe); ('lin', pEW A per day, se) from
# public slit spectra, within-SN pairs at |phase| <= 5 d (171 SNe; Ca NIR 37).  Population means, one slope for all SNe.
PHASE_SLOPES = {("CaHK", "v"): ("ln", -0.0046, 0.0013), ("Si4130", "v"): ("ln", -0.0085, 0.0006), ("Si5972", "v"): ("ln", 0.0047, 0.0013),
                ("Si6355", "v"): ("ln", -0.00559, 0.0004), ("OI7774", "v"): ("ln", -0.0045, 0.0016), ("CaNIR", "v"): ("ln", 0.0008, 0.0013),
                ("CaHK", "pew"): ("lin", -1.89, 0.49), ("Si4130", "pew"): ("lin", 0.61, 0.16), ("MgII", "pew"): ("lin", 0.88, 0.61),
                ("FeII", "pew"): ("lin", 5.48, 0.37), ("SIIW", "pew"): ("lin", 0.54, 0.30), ("Si5972", "pew"): ("lin", 0.37, 0.14),
                ("Si6355", "pew"): ("lin", 1.28, 0.19), ("OI7774", "pew"): ("lin", 6.28, 1.06), ("CaNIR", "pew"): ("lin", 6.42, 1.12)}
_VAC = re.compile(r"(airorvac\s*[=:]\s*'?\s*vac|wavemed\s*[=:]\s*'?\s*vac|\bvacuum\s*[=:]\s*'?\s*(t|true|yes)\b|\bin\s+vacuum\b|vacuum\s+wavelength)", re.I)
_AIR = re.compile(r"(airorvac\s*[=:]\s*'?\s*air|wavemed\s*[=:]\s*'?\s*air|ctype1\s*[=:]\s*'?\s*awav|em\.wl;obs\.atmos|\bin\s+air\b|air\s+wavelength)", re.I)
_ERRN = ("ERR", "ERROR", "SIGMA", "FLUX_ERR", "FLUX_ERROR", "FLUXERR", "FLUX_SIGMA", "IVAR", "FLUX_IVAR", "VAR", "VARIANCE", "FLUX_VAR")
_ERRCOL = re.compile(r"((f\w*?_?)?(ivar|var(iance)?|std(ev|dev)?|sig(ma)?|unc(ert(ainty)?)?|er(r(or)?)?s?)(\W.*|_.*)?|e_?flux)$", re.I)     # a text column's name
_UNIT = {"a": 1., "aa": 1., "angstrom": 1., "angstroms": 1., "nm": 10., "um": 1e4, "micron": 1e4, "microns": 1e4, "m": 1e10}


# ------------------------------------------------------------------ reading
def _flam_per_unit(unit, wave):
    """Factors from a flux density per hertz (Jy, nJy, erg/s/cm2/Hz) to erg/s/cm2/A at `wave` (A), or None for any other unit."""
    import astropy.units as u
    try:
        cgs = u.Unit(str(unit).strip()).to(u.erg / u.s / u.cm ** 2 / u.Hz)
    except (ValueError, TypeError, u.UnitConversionError):
        return None
    return cgs * 2.99792458e18 / np.asarray(wave, float) ** 2


def _as_sigma(name, v):
    """Column `name` as 1 sigma (inverse variance, variance or sigma by its name); nan where it is not positive: no known error."""
    n, v = str(name).upper(), np.where(np.asarray(v, float) > 0, v, np.nan)
    return v ** -0.5 if "IVAR" in n else np.sqrt(v) if "VAR" in n else v


def _ascii(path):
    """(rows x all columns, at least 3; header words; text; column names, [] unless the last line before the data has as many
    words as the data have columns)."""
    hdr, rows, text, names = {}, [], [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        s = line.strip()
        try:
            if not s or s[0] in "#%!":
                raise ValueError
            p = re.split(r"[\s,;]+", s.strip(",; "))
            rows.append([float(x) for x in p[:3]] + [np.nan if _num(x) is None else _num(x) for x in p[3:]])
            if len(rows) == 1:
                names = [x for x in re.split(r"[\s,;]+", next((t for t in reversed(text) if t), "").lstrip("#%!@")) if x]
                names = names if len(names) == len(p) else []
        except ValueError:
            text.append(s)
            m = re.match(r"^[#%!@\s]*([A-Za-z][\w\-\[\]\.]*)\s*[:=]?\s+(.*)$", s)
            if m:
                hdr.setdefault(m.group(1).upper(), m.group(2).strip())
    n = max([3, *map(len, rows)])
    return np.array([r + [np.nan] * (n - len(r)) for r in rows], float).reshape(-1, n), hdr, "\n".join(text), names


def _fits_axis(hd, size, wave_unit=None):
    """Image-axis wavelengths in A and whether the file set the scale. wave_unit overrides CUNIT1."""
    w0, ctype = float(hd["CRVAL1"]), str(hd.get("CTYPE1", "")).strip().upper()
    unit = str(hd.get("CUNIT1", "")).strip().lower()
    w = w0 + float(hd.get("CDELT1", hd.get("CD1_1"))) * (np.arange(size) + 1.0 - float(hd.get("CRPIX1", 1.0)))
    # A WAVE-LOG reference value in metres or microns can be < 5 without being a log10 wavelength.
    log10 = int(hd.get("DC-FLAG", 0) or 0) == 1 or ("LOG" in ctype and w0 < 5 and ctype not in ("WAVE-LOG", "AWAV-LOG"))
    with np.errstate(over="ignore"):
        if log10:                                             # IRAF and SDSS
            w = 10 ** w
        elif "LOG" in ctype:                                  # FITS WAVE-LOG / AWAV-LOG (Greisen+06)
            if w0 <= 0:
                raise ValueError("a logarithmic wavelength axis needs a positive reference wavelength")
            w = w0 * np.exp((w - w0) / w0)
    return w * (_UNIT.get(unit, 1.0) if wave_unit is None else wave_unit), unit in _UNIT or log10


def _fits(path):
    from astropy.io import fits
    with fits.open(path, memmap=False) as hl:
        text = "\n".join(repr(h.header)[:20000] for h in hl)
        for h in hl:
            d, hd = h.data, h.header
            if d is None:
                continue
            if isinstance(h, (fits.BinTableHDU, fits.TableHDU)):
                names = list(d.columns.names)
                cols = {c.upper(): c for c in names}
                wc = next((cols[k] for k in ("WAVE", "WAVELENGTH", "LAMBDA", "LAM", "LOGLAM") if k in cols), None)
                fc = cols.get("FLUX") or next((cols[k] for k in cols if k.startswith("FLUX")), None)
                if not (wc and fc):
                    continue
                w = np.asarray(d[wc], float).ravel()
                unit = str(hd.get(f"TUNIT{names.index(wc) + 1}", "")).strip().lower()
                w = 10 ** w if wc.upper() == "LOGLAM" else w * _UNIT.get(unit, 1.0)
                ec = next((cols[k] for k in _ERRN if k in cols), None)
                e = _as_sigma(ec, np.asarray(d[ec], float).ravel()) if ec else np.full(w.size, np.nan)
                funit = str(hd.get(f"TUNIT{names.index(fc) + 1}", hl[0].header.get("BUNIT", "")))
                return w, np.asarray(d[fc], float).ravel(), e, dict(hd), text, funit, unit in _UNIT or wc.upper() == "LOGLAM"
            if hd.get("CRVAL1") is None or hd.get("CDELT1", hd.get("CD1_1")) is None:
                continue
            f = np.asarray(d, float).reshape(-1, np.shape(d)[-1])[0]          # multispec: first row is the spectrum
            w, unit_known = _fits_axis(hd, f.size)
            ex = [x for x in hl if x.name.upper() in _ERRN and x.data is not None and np.size(x.data) == f.size]
            e = _as_sigma(ex[0].name, np.asarray(ex[0].data, float).ravel()) if ex else np.full(f.size, np.nan)
            return w, f, e, dict(hd), text, str(hd.get("BUNIT", "")), unit_known
    raise ValueError(f"{path}: no 1-D spectrum (a table with WAVE and FLUX columns, or an image with CRVAL1 and CDELT1)")


def read_spectrum(path, medium=None, err_column=None):
    """One spectrum -> DataFrame(wave_obs, flux, err) sorted by wavelength, rows without a finite flux dropped; .attrs
    holds format, medium ('air' | 'vacuum' | 'unknown') and its evidence, flux_unit, frame, z_file, mjd, err_source, notes, header.
    wave_unit_evidence = 'FITS' when a recognised unit or log10-A convention already set the scale, else None.

    FITS: tables (ESO Phase 3 in nm, SDSS loglam + ivar) and 1-D images with a linear, log10 or WAVE-LOG axis (an ERR / SIGMA /
    VARIANCE / IVAR extension is used).  A flux with a unit per hertz (Jy, nJy, erg/s/cm2/Hz: JWST and other space data) is
    turned into erg/s/cm2/A.  Text with 2-3 columns: ZTF DR2 lite, WISeREP, CfA / BSNIP .flm; CSP DR1 (rest-frame wavelengths,
    multiplied back by 1 + header z, kept in attrs['z_file']); SNfactory Twins (rest frame, at maximum, already dereddened by
    RBTL: colour removed); SUGAR (rest frame, absolute AB magnitudes -> F_lambda at 10 pc).
    medium overrides the header ('unknown' or None: the header decides).  A text column is read as an error where the release
    documents it (Twins, SUGAR), where the line above the data names the columns and one is an error by name (variance, ivar, err,
    flux_unc, std, ...; 4 % of 11,400 public files), or where err_column = 'sigma' / 'variance' says what the column so
    named, else the third, holds.  Errors that are not positive become nan.  Runs of exact zeros (chip gaps, padded ends) are
    kept and counted in notes; measure_line, narrow_line and synth_mag take them as missing.
    """
    if err_column not in (None, "sigma", "variance"):
        raise ValueError("err_column must be 'sigma' or 'variance'")
    p, notes, frame, z_file, src = str(path), [], "observed", np.nan, ""
    medium = None if medium is None or str(medium).lower() in ("", "unknown") else str(medium).lower()
    unit_known = False
    if p.lower().endswith((".fits", ".fit", ".fts", ".fits.gz")):
        w, f, e, hdr, text, funit, unit_known = _fits(p)
        fmt, src = "fits", "file" if np.isfinite(e).any() else ""
        if (k := _flam_per_unit(funit, w)) is not None:
            f, e = f * k, e * k
            notes.append(f"flux in {funit} (per hertz) turned into erg/s/cm2/A")
            funit = "erg/s/cm2/A"
    else:
        a, hdr, text, names = _ascii(p)
        w, f, e, fmt, funit = a[:, 0], a[:, 1], np.full(len(a), np.nan), "ascii", ""
        if "JDATE_OF_MAX" in hdr and "REDSHIFT" in hdr:
            z_file, fmt, frame, medium = float(hdr["REDSHIFT"]), "csp_dr1", "rest in file; x (1 + z_file)", medium or "air"
            w = w * (1 + z_file)
        elif "AB MAG" in hdr.get("UNITS", "").upper():
            fmt, frame, funit = "sugar", "rest (z = 0)", "erg/s/cm2/A at 10 pc"
            f = 10 ** (-0.4 * (a[:, 1] + 48.6)) * 2.99792458e18 / w ** 2
            e, src = 0.4 * np.log(10) * f * a[:, 2], "release"
        # The three column names are generic. The Twins Embedding release also has a fixed 288-bin log grid.
        elif (re.search(r"wavelength\s+flux\s+uncertainty", text, re.I) and w.size == 288 and
              np.allclose(w, np.geomspace(3305.496759, 8585.722676, 288), atol=1e-3, rtol=0)):
            fmt, frame, e, src = "snfactory_twins", "rest (z = 0)", a[:, 2], "release"
            notes.append("dereddened by RBTL and moved to maximum light: colour and dust are removed")
        elif np.isfinite(a[:, 2]).any():
            j = next((i for i, x in enumerate(names) if i > 1 and _ERRCOL.match(x)), None)
            if err_column or j is not None:
                e = _as_sigma(err_column or names[j], a[:, 2 if j is None else j])
                src = "err_column" if err_column else f"header: column {j + 1} '{names[j]}'"
            else:
                notes.append("third column ignored: meaning not documented (pass err_column to use it)")
    if not np.isfinite(f).any():
        raise ValueError(f"{p}: no numeric spectrum rows")
    v, a_ = _VAC.search(text), _AIR.search(text)
    med, ev = ("vacuum", "header: " + v.group(0)) if v else (("air", "header: " + a_.group(0)) if a_ else ("unknown", "unstated"))
    if med == "unknown" and fmt == "fits" and str(hdr.get("CTYPE1", "")).strip().upper() in ("WAVE", "WAVE-LOG"):
        med, ev = "vacuum", f"header: CTYPE1={hdr['CTYPE1']}"
    if med == "unknown" and fmt == "fits" and re.search(r"TELESCOP\s*=\s*'JWST", text):
        med, ev = "vacuum", "header: TELESCOP=JWST (its pipeline gives vacuum wavelengths)"
    if medium:
        notes += [f"given as {medium}, but the {ev}"] if med not in ("unknown", medium) else []
        med, ev = medium, "given"
    if n := int(_filled(f).sum()):
        notes.append(f"{n} pixels in runs of 3 or more exact zeros: missing data, not flux")
    t = pd.DataFrame({"wave_obs": w, "flux": f, "err": np.where(np.asarray(e, float) > 0, e, np.nan)}).astype(float)
    n0 = len(t)
    t = t[np.isfinite(t.wave_obs) & np.isfinite(t.flux)].sort_values("wave_obs", kind="stable").drop_duplicates("wave_obs").reset_index(drop=True)
    if not len(t):
        raise ValueError(f"{p}: no finite wavelength")
    mjd = next((x for k in ("MJD", "MJD-OBS", "MJD_OBS", "MJD_MEAN") if k in hdr and (x := _num(hdr[k])) is not None), np.nan)
    if fmt == "csp_dr1" and (jd := _num(hdr.get("JDATE_OF_OBSERVATION", ""))) is not None:
        mjd = jd - 2400000.5
    t.attrs = dict(path=p, format=fmt, medium=med, medium_evidence=ev[:80], wave_unit="Angstrom", wave_unit_evidence="FITS" if unit_known else None,
                   flux_unit=funit or "unknown", frame=frame,
                   z_file=z_file, mjd=mjd, err_source=src, rows_dropped=n0 - len(t), notes=notes, header={k: str(x)[:200] for k, x in list(hdr.items())[:300]})
    return t


def _num(x):
    try:
        v = float(str(x).split()[0].strip("'\""))
        return v if np.isfinite(v) else None
    except (ValueError, IndexError):
        return None


def _filled(f, n=3):
    """True in runs of n or more exact zeros: how archives store chip gaps and padded ends, not a measured flux."""
    d = np.flatnonzero(np.diff(np.r_[False, np.asarray(f, float) == 0, False].astype(int)))
    out = np.zeros(np.size(f), bool)
    for a, b in zip(d[::2], d[1::2]):
        out[a:b] = b - a >= n
    return out


def _medium(medium, wave):
    """The medium given; else the one a table column carries (read_spectrum's attrs['medium'], which pandas hands on); else air."""
    return str(medium if medium is not None else getattr(wave, "attrs", {}).get("medium", "air")).lower()


# ------------------------------------------------------------------ frames, dust, resampling, smoothing, masks
def rest_wave(wave_obs, z_hel, medium="air"):
    """Rest-frame AIR wavelength.  z_hel is the heliocentric redshift (wavelength and time), never z_cmb."""
    w = vac_to_air(wave_obs) if str(medium).lower().startswith("vac") else np.asarray(wave_obs, float)
    return w / (1 + z_hel)


def dust_curve(wave, law="F99", rv=3.1):
    """A_lambda / A_V for law 'F99' (Fitzpatrick 1999), 'CCM89', 'OD94' or 'G23' (see dustlaw)."""
    return LAWS[law.lower()](np.asarray(wave, float), rv)


def deredden(wave_obs, flux, err, ebv, rv=3.1, law="CCM89"):
    """Remove Milky Way dust in the OBSERVED frame -> (flux, err).  ebv on the law's own scale (F99 R_V 3.1: the SF11 value,
    0.86 x SFD; frames.ebv gives both)."""
    k = 10 ** (0.4 * rv * ebv * dust_curve(wave_obs, law, rv))
    return np.asarray(flux, float) * k, None if err is None else np.asarray(err, float) * k


def _edges(w):
    m = 0.5 * (w[1:] + w[:-1])
    return np.r_[w[0] - (m[0] - w[0]), m], np.r_[m, w[-1] + (w[-1] - m[-1])]


def resample(wave, flux, err, new_wave):
    """Flux-conserving rebinning onto new pixel centres (SpectRes, Carnall 2017) -> (flux, err).  Each new pixel is the
    overlap-weighted mean of the old ones, err propagated as independent; pixels not fully covered by finite flux are nan.
    New pixels finer than the old ones are correlated: their errors are then not independent."""
    w, f = np.asarray(wave, float), np.asarray(flux, float)
    e = np.full(f.size, np.nan) if err is None else np.asarray(err, float)
    (lo, hi), (nlo, nhi) = _edges(w), _edges(np.asarray(new_wave, float))
    i0, i1 = np.searchsorted(hi, nlo, "right"), np.searchsorted(lo, nhi, "left") - 1
    K = np.arange(int(max(1, (i1 - i0).max() + 1)))
    I = np.clip(i0[:, None] + K, 0, w.size - 1)
    ov = np.clip(np.minimum(hi[I], nhi[:, None]) - np.maximum(lo[I], nlo[:, None]), 0, None) * (K <= (i1 - i0)[:, None]) * np.isfinite(f[I])
    s = np.where(ov.sum(1) > 0.999 * (nhi - nlo), ov.sum(1), np.nan)
    return np.sum(ov * np.nan_to_num(f[I]), 1) / s, np.sqrt(np.sum((ov * np.where(ov > 0, e[I], 0)) ** 2, 1)) / s


def _locpoly(x_eval, x_pix, ivar, fwhm_kms, deg=2):
    """Hat matrix of a local quadratic (deg 2) or local constant (deg 0, a Gaussian kernel mean that never overshoots
    across gaps) with Gaussian weights; x in km/s.  Rows without enough pixels are nan."""
    D = (x_pix[None, :] - x_eval[:, None]) / (fwhm_kms / 2.3548200450309493)
    W = np.exp(-0.5 * D ** 2, where=np.abs(D) <= 4, out=np.zeros(D.shape)) * ivar[None, :]
    if deg == 0:
        s0 = W.sum(1)[:, None]
        return np.where(s0 > 0, W / np.where(s0 > 0, s0, 1), np.nan)
    S, P = [W.sum(1)], W
    for _ in range(4):                          # moments of D: a product is much faster than a power
        P = P * D
        S.append(P.sum(1))
    M = np.stack([np.stack(S[i:i + 3], -1) for i in range(3)], -2)
    H, ok = np.full(D.shape, np.nan), (np.sum(W > 0, 1) >= 4) & (S[0] > 0)
    ok[ok] = np.abs(np.linalg.det(M[ok])) / np.maximum(S[0][ok] ** 3, 1e-300) > 1e-10
    if ok.any():
        Mi = np.linalg.inv(M[ok])
        H[ok] = W[ok] * (Mi[:, 0, 0, None] + Mi[:, 0, 1, None] * D[ok] + Mi[:, 0, 2, None] * D[ok] ** 2)
    return H


def smooth(wave, flux, err=None, fwhm_kms=3500.0):
    """Local-quadratic smoothing in ln lambda at the input wavelengths -> (smooth, sigma; sigma nan without err).  Unlike a
    Gaussian convolution it keeps peak heights and has no kinks on coarse (SEDm) pixels; it can overshoot across gaps."""
    x, f = np.log(np.asarray(wave, float)) * C_KMS, np.asarray(flux, float)
    iv = np.isfinite(f) * (1.0 if err is None else np.where(np.asarray(err, float) > 0, np.asarray(err, float) ** -2.0, 0.0))
    H = np.vstack([_locpoly(x[a:a + 1500], x, iv, fwhm_kms) for a in range(0, f.size, 1500)])
    return H @ np.nan_to_num(f), (np.sqrt(H ** 2 @ np.where(iv > 0, 1 / np.where(iv > 0, iv, 1), 0)) if err is not None else np.full(f.size, np.nan))


def mask(wave_obs, z_hel=0.0, telluric=True, sky=True, host=False, half_A=10.0):
    """True = keep.  Telluric and sky bands in the observed frame (the stack masks); host emission lines at
    rest x (1 + z) +- half_A."""
    w = np.asarray(wave_obs, float)
    bands = (list(TELLURIC.values()) if telluric else []) + (list(SKY.values()) if sky else [])
    bands += [(l * (1 + z_hel) - half_A, l * (1 + z_hel) + half_A) for l in HOST_LINES.values()] if host else []
    return ~np.any([(w >= a) & (w <= b) for a, b in bands], axis=0) if bands else np.ones(w.size, bool)


# ------------------------------------------------------------------ broad absorption lines
def _v(lam, lam0):
    q = (np.asarray(lam, float) / lam0) ** 2
    return C_KMS * (1 - q) / (1 + q)


def _lam(v, lam0):
    b = np.asarray(v, float) / C_KMS
    return lam0 * np.sqrt((1 - b) / (1 + b))


def _prep(wave, flux, err, z, medium, lo, hi, bin_kms, res_kms):
    """Rest air pixels in [lo, hi] (km/s coordinate), median-normalised flux, per-pixel sigma, clip mask.  Drops H-alpha /
    [N II] and the O2 B band; averages pixels finer than 0.7 bin_kms; clips narrow outliers at 4 sigma
    and 3 % against a 2.5-pixel local fit, sigma rescaled to the robust residuals."""
    w, f = np.asarray(wave, float), np.asarray(flux, float)
    e = None if err is None or not np.isfinite(err).any() else np.asarray(err, float)
    ok = np.isfinite(w) & np.isfinite(f) & (True if e is None else np.isfinite(e) & (e > 0))
    lr, f, e = rest_wave(w[ok], z, medium), f[ok], None if e is None else e[ok]
    wa, wb = 10 + 0.5 * 6563 * res_kms / C_KMS, 0.5 * 6875 * res_kms / C_KMS
    sel = (lr >= lo) & (lr <= hi) & ~((lr >= 6548.05 - wa) & (lr <= 6583.45 + wa)) & ~((lr * (1 + z) >= 6860 - wb) & (lr * (1 + z) <= 6890 + wb))
    if sel.sum() < 12:
        return None
    norm = np.nanmedian(np.abs(f[sel]))
    x, f, iv = np.log(lr[sel]) * C_KMS, f[sel] / norm, np.ones(sel.sum()) if e is None else (e[sel] / norm) ** -2.0
    if np.median(np.diff(x)) < 0.7 * bin_kms:
        k = ((x - x[0]) // bin_kms).astype(int)
        sw = np.bincount(k, iv)
        g = sw > 0
        x, f, iv = np.bincount(k, iv * x)[g] / sw[g], np.bincount(k, iv * f)[g] / sw[g], sw[g]
    clip, sn = np.zeros(f.size, bool), max(2.5 * float(np.median(np.diff(x))), 300.0)
    for _ in range(3):
        Hn = np.nan_to_num(_locpoly(x, x, np.where(clip, 0.0, iv), sn))
        r, fac = f - Hn @ f, np.sqrt(np.clip(1 - 2 * np.diag(Hn) + np.sum(Hn ** 2, 1), 0.05, None))
        if e is None:                                           # no errors: one sigma for all pixels
            sig = np.full(f.size, max(1.4826 * np.median(np.abs(r[~clip] / fac[~clip])), 1e-5))
        else:
            sig = iv ** -0.5 * max(1.4826 * np.median(np.abs(r[~clip] * np.sqrt(iv[~clip]) / fac[~clip])), 1.0)
        new = (np.abs(r) > 4 * sig * fac) & (np.abs(r) > 0.03)
        new = new | np.r_[False, new[:-1]] | np.r_[new[1:], False]
        if np.array_equal(new, clip):
            break
        clip = new
    return x, f, sig, clip


def measure_line(wave, flux, err=None, z=0.0, line="Si6355", medium=None, res_kms=None, z_err=0.0, n_mc=200, seed=0, doublet=True, phase=None):
    """Velocity at the absorption minimum and pseudo-equivalent width of one broad feature (a key of LINES).

    wave observed A, z heliocentric, res_kms the instrument FWHM (sets the pEW anchor smoothing; default 600, flagged).
    medium None: the one a read_spectrum column carries, else air.  phase: rest-frame days from maximum, if known.
    Returns a dict: v, v_err (Monte Carlo 1.4826 MAD + c z_err / (1 + z)), v_err_tot (+ 100 km/s of calibration), v_err_rec
    (Si II 6355: + repeat floor), pew, pew_err (Monte Carlo SD), pew_err_rec (+ repeat floor, Si II only), pew_ul (max(pew, 0)
    + 3 sigma), depth, lam_min, lam_blue, lam_red (rest), snr (per pixel), v_raw (the minimum found, whatever reason says: to
    look at, not to use), flags, reason.  reason says why v is nan ('' when usable): no_coverage, too_few_pixels,
    endpoint_missing, nonpositive_continuum (pEW nan too), no_feature (depth below 3 sigma: pEW kept with its upper limit),
    min_at_edge (often an HVF blend or a wrong z), gap_at_minimum, and for Si II 6355 unstable_minimum (mc_unstable, and the
    doublet fit fails or differs by > 2000 km/s) and phase_outside_range.  Si II 6355 adds v_gauss1, v_gauss1_err, hvf,
    v_hvf, v_far (flag far_component; see si_doublet), dbic (nan: no high-velocity test was made; with phase given none is made
    after +5 d, where such silicon is gone: without it 7 % of public slit spectra later than +6 d still get a false hvf).
    unstable_minimum is not random in phase: in public slit spectra it takes 9 % of the velocities before -8 d, where the feature
    is often shallow or double, and 2 % from -8 to +10 d.  For a complete early sample look at v_raw and the spectrum.

    v_err is the noise of ONE spectrum (its 68 % coverage was checked on SYNTHETIC noise): never a weight between spectra.
    Two spectra of one SN differ by more: SN 2011fe from five instruments against a sixth, rms 130 km/s, 3.8 x v_err and
    1.2 x v_err_tot.  v_err_tot is the least for well-calibrated slit or IFU spectra, v_err_rec is for a mixed archive.
    Phases: Si II 6355 is a photospheric velocity from about -15 to +20 d.  Later the region is a blend of other lines
    (public slit spectra: median 9,800 km/s at +15 to +25 d, 11,600 at +30 to +45 d, 44 % of them unstable): with phase
    given v is nan outside -20 to +20 d, without it nothing warns.
    Missing data: pixels with nan flux or an error that is not positive, and runs of 3 or more exact zeros.  A step wider than
    3 pixels and 20 A inside the feature gives the flag gap_in_feature; v is nan where the minimum is in it or within 10 A.
    """
    lam0, bwin, rwin = LINES[line]
    vlo, vhi = (6000.0, 21000.0) if line == "Si6355" else (2000.0, 30000.0)
    out = dict(line=line, v=np.nan, v_err=np.nan, v_err_rec=np.nan, pew=np.nan, pew_err=np.nan, pew_err_rec=np.nan, pew_ul=np.nan,
               depth=np.nan, lam_min=np.nan, lam_blue=np.nan, lam_red=np.nan, snr=np.nan, v_err_tot=np.nan, v_raw=np.nan, flags="", reason="")
    medium = _medium(medium, wave)
    flags = ([] if medium[:3] in ("air", "vac") else ["medium_assumed_air"]) + ([] if res_kms else ["res_default"])
    res0 = float(res_kms or 600.0)
    phase = np.nan if phase is None else float(phase)
    wave, flux, err = np.asarray(wave, float), np.asarray(flux, float), None if err is None or not (np.asarray(err, float) > 0).any() else np.asarray(err, float)
    seen = np.isfinite(wave) & np.isfinite(flux) & ~_filled(flux) & (True if err is None else err > 0)
    wave, flux, err = wave[seen], flux[seen], None if err is None else err[seen]
    lr = rest_wave(wave, z, medium)
    p = _prep(wave, flux, err, z, medium, bwin[0] - 60, rwin[1] + 60, 0.7 * max(1500.0, res0) / 8, res0) if (
        lr.size and lr.min() <= bwin[0] and lr.max() >= rwin[1]) else "no_coverage"
    if not isinstance(p, tuple):
        return {**out, "reason": p or "too_few_pixels", "flags": p or "too_few_pixels"}
    x, f, sig, clip = p
    pix = float(np.median(np.diff(x)))
    wn = wave[(lr >= bwin[0]) & (lr <= rwin[1])]
    pix_obs = float(np.median(np.diff(wn))) if wn.size > 2 else np.inf          # native observed-frame A
    res = max(res0, 2 * pix)
    s_v, s_a = max(3500.0, 4 * pix), max(1500.0, res, 2.5 * pix)
    lg = np.exp(np.arange(np.log(bwin[0]), np.log(rwin[1]), 20.0 / C_KMS))
    xg, w_fit, keep = np.log(lg) * C_KMS, np.where(clip, 0.0, sig ** -2.0), ~clip
    mult = np.unique(np.r_[1.0, np.exp(np.linspace(np.log(0.7), np.log(1.5), 7))])
    Hv = {m: _locpoly(xg, x, w_fit, m * s_v) for m in mult}
    Ha = {m: _locpoly(xg, x, w_fit, m * s_a, 0) for m in mult}
    vin = ((_v(lg, lam0) >= vlo) & (_v(lg, lam0) <= vhi)) if lam0 else np.ones(lg.size, bool)

    def one(y, m, rng=None, tol=0.0):
        fv, fa, raw = Hv[m] @ y, Ha[m] @ y, np.interp(xg, x[keep], y[keep])
        s0 = np.flatnonzero(vin & np.isfinite(fv))
        if s0.size < 5:
            return "too_few_pixels"
        t0, e = (lg[s0[np.argmin(fv[s0])]] if line == "Si6355" else None), []
        for a, b, side in ((bwin[0], min(bwin[1], t0 - 40) if t0 else bwin[1], "blue"), (max(rwin[0], t0 + 40) if t0 else rwin[0], rwin[1], "red")):
            s = np.flatnonzero((lg >= a) & (lg <= b) & np.isfinite(fa))
            if s.size < 3:
                return "endpoint_missing"
            i = s[np.argmax(fa[s])]
            if rng is not None:                                     # uniform draw on the flat top, within 40 A
                i = int(rng.choice(s[(fa[s] >= fa[i] - max(tol, 0.005 * fa[i])) & (np.abs(lg[s] - lg[i]) <= 40)]))
            e.append((i, side + "_endpoint_edge" if i in s[[0, 1, -2, -1]] else ""))
        (ib, eb), (ir, er) = e
        if not (fa[ib] > 0 and fa[ir] > 0):
            return "nonpositive_continuum"
        cont = fa[ib] + (fa[ir] - fa[ib]) * (lg - lg[ib]) / (lg[ir] - lg[ib])
        fn, seg = fv / cont, slice(ib, ir + 1)
        s = np.flatnonzero((np.arange(lg.size) > ib) & (np.arange(lg.size) < ir) & vin & np.isfinite(fn))
        if s.size < 5:
            return "too_few_pixels"
        i = s[np.argmin(fn[s])]
        lmin, d = lg[i], (fn[i - 1] - 2 * fn[i] + fn[i + 1]) if 0 < i < lg.size - 1 else np.nan
        if d > 0 and abs(dx := 0.5 * (fn[i - 1] - fn[i + 1]) / d) <= 1:
            lmin = lg[i] * np.exp(dx * 20.0 / C_KMS)
        return dict(ib=ib, ir=ir, lmin=lmin, edge=i in (s[0], s[-1]), depth=1 - fn[i], cont=cont, eflags=[q for q in (eb, er) if q],
                    pew=float(np.trapezoid(1 - raw[seg] / cont[seg], lg[seg])), v=float(_v(lmin, lam0)) if lam0 else np.nan)

    r0 = one(f, 1.0)
    if isinstance(r0, str):
        return {**out, "reason": r0, "flags": ";".join(flags + [r0])}
    flags += r0["eflags"]
    sig_c = float(np.nanmedian(np.sqrt(np.nan_to_num(Hv[1.0]) ** 2 @ sig ** 2)))
    clev = 0.5 * (r0["cont"][r0["ib"]] + r0["cont"][r0["ir"]])
    out.update(pew=r0["pew"], depth=r0["depth"], lam_min=r0["lmin"], lam_blue=lg[r0["ib"]], lam_red=lg[r0["ir"]], snr=clev / float(np.median(sig)))
    rng = np.random.default_rng(seed)
    model = np.nan_to_num(_locpoly(x, x, w_fit, s_a, 0)) @ f
    ok = [d for d in (one(model + rng.normal(0, 1, x.size) * sig, rng.choice(mult), rng, sig_c) for _ in range(n_mc)) if isinstance(d, dict) and not d["edge"]]
    if len(ok) >= max(10, n_mc // 5):
        out["pew_err"] = float(np.std([d["pew"] for d in ok], ddof=1))
        out.update(pew_ul=max(out["pew"], 0.0) + 3 * out["pew_err"], pew_err_rec=float(np.hypot(out["pew_err"], FLOOR_PEW.get(line, np.nan))))
        vv = np.array([d["v"] for d in ok])
        out["v_err"] = float(np.hypot(1.4826 * np.median(np.abs(vv - np.median(vv))), C_KMS * z_err / (1 + z))) if lam0 else np.nan
    unstable = bool(len(ok) < 0.8 * n_mc or (lam0 and np.mean(np.abs(np.array([d["v"] for d in ok]) - r0["v"]) < 1000) < 0.8))
    flags += ["mc_unstable"] if unstable else []
    flags += ["weak"] if out["pew"] < 3 * out["pew_err"] else []
    shallow = r0["depth"] < max(3 * sig_c / clev, 0.03)
    bad = ("no_feature" if shallow else ("min_at_edge" if r0["edge"] else "")) if lam0 else "blend_no_velocity"
    for k, (a, b) in (("B", TELLURIC["O2_B"]), ("A", TELLURIC["O2_A"])):                # O2 gamma is too weak to matter here
        flags += ["telluric_trough_" + k] if lam0 and _lam(r0["v"] + 1500, lam0) * (1 + z) <= b and _lam(r0["v"] - 1500, lam0) * (1 + z) >= a else []
    far = np.diff(lr) > max(3 * float(np.median(np.diff(lr[(lr >= bwin[0]) & (lr <= rwin[1])]))), 20.0)       # steps over missing pixels
    a, b = lr[:-1][far], lr[1:][far]
    flags += ["gap_in_feature"] if np.any((b > out["lam_blue"]) & (a < out["lam_red"])) else []
    if lam0 and not bad and np.any((a - 10 < r0["lmin"]) & (b + 10 > r0["lmin"])):
        bad = "gap_at_minimum"
    if line == "Si6355" and not shallow and (doublet or unstable):
        # the host's and the Milky Way's Na I D sit where a fast component would: 5893 A rest is 22,600 km/s
        lx, na = np.exp(x / C_KMS), 10 + 0.5 * 5893 * res0 / C_KMS
        sel = keep & (x >= xg[r0["ib"]]) & (x <= xg[r0["ir"]]) & ~np.any([(lx > NA_D[0] / q - na) & (lx < NA_D[1] / q + na) for q in (1.0, 1 + z)], axis=0)
        cp = np.interp(x[sel], xg, r0["cont"])
        g1 = si_doublet(lx[sel], f[sel] / cp, cp / sig[sel], res, r0["v"], r0["depth"], two=doublet and pix_obs <= 10 and out["snr"] >= 8 and not phase > HVF_PHASE)
        if doublet:
            out.update(g1)
            flags += ["hvf_detected"] if out["hvf"] else ["far_component"] if np.isfinite(out["v_far"]) else []
        if unstable and not bad and not abs(r0["v"] - g1["v_gauss1"]) <= 2000:
            bad = "unstable_minimum"
    a, b = PHASES.get(line, (-np.inf, np.inf))
    if not bad and (phase < a or phase > b):                                    # nan (unknown) passes
        bad = "phase_outside_range"
    if lam0:
        out.update(v_raw=r0["v"], v_err_tot=float(np.hypot(out["v_err"], CALIB_V)))
    if lam0 and not bad:
        out["v"] = r0["v"]
        if line == "Si6355":
            out["v_err_rec"] = float(np.hypot(out["v_err"], FLOOR_V["lowres" if res >= 2000 or pix_obs > 15 else "other"]))
    return {**out, "flags": ";".join(flags + ([bad] if bad else [])), "reason": bad if lam0 else ""}


def measure_lines(wave, flux, err=None, z=0.0, lines=None, **kw):
    """measure_line for several features -> DataFrame, one row per line."""
    return pd.DataFrame([measure_line(wave, flux, err, z, k, **kw) for k in (lines or LINES)])


def _doublet(lam, v, sv, amp, rs):
    s = np.hypot(sv, rs) / C_KMS
    return amp * sum(np.exp(-0.5 * ((lam - _lam(v, l0)) / (_lam(v, l0) * s)) ** 2) for l0 in (6347.11, 6371.37))


def si_doublet(lam, yn, w, res_kms, v0, depth, two=True):
    """Si II 6347/6371 doublet Gaussians on continuum-normalised pixels (rest air lam, yn, weights 1 / sigma).

    v_gauss1: one doublet (shared velocity, width, depth); error from the Jacobian scaled by reduced chi2 if > 1 (add
    ~170-190 km/s for instrument scatter); nan at a parameter bound.  hvf: a second, faster doublet is kept only if dBIC > 10
    after rescaling the noise to reduced chi2 >= 1, dv 4000 to 8000 km/s, v_pv > 9000 km/s and its depth >= .05 and > 3 sigma
    (close to the rules of Harvey+25).  On 312 of their spectra, all before maximum, this finds 47 of their 81 fast components
    and 4 in the other 231: hvf False is no proof that there is none.  v_far: the velocity of a second component that passes
    everything but lies more than 8000 km/s away; hvf stays False.  Among 262 public slit spectra later than +6 d, where fast
    silicon is gone, 29 have one, so it is most often another line or a bend of the continuum; two weeks before maximum it can be
    real detached silicon: look at the spectrum.  Only tried for pixels <= 10 A and S/N >= 8 (never SEDm)."""
    from scipy.optimize import least_squares
    rs, n, out = res_kms / 2.3548, len(lam), dict(v_gauss1=np.nan, v_gauss1_err=np.nan, hvf=False, v_hvf=np.nan, dbic=np.nan, v_far=np.nan)
    if n < 8:
        return out
    lo, hi = [5000.0, 400.0, 0.0], [25000.0, 9000.0, 1.5]
    f1 = min((least_squares(lambda p: (yn - 1 + _doublet(lam, *p, rs)) * w, [np.clip(v0 + d, 5001, 24999), 2500.0, np.clip(depth / 1.6, .05, 1.4)],
                            bounds=(lo, hi), x_scale=[1000, 1000, .1]) for d in (0.0, -800.0, 800.0)), key=lambda r: r.cost)
    c1, p1 = 2 * f1.cost, f1.x
    try:
        out["v_gauss1_err"] = float(np.sqrt(np.linalg.inv(f1.jac.T @ f1.jac)[0, 0] * max(c1 / max(n - 3, 1), 1)))
    except np.linalg.LinAlgError:
        pass
    at_bound = p1[0] < lo[0] + 100 or p1[0] > hi[0] - 100 or p1[1] < lo[1] + 10 or p1[1] > hi[1] - 10 or p1[2] < .01
    out["v_gauss1"] = np.nan if at_bound else float(p1[0])
    if not two:
        return out
    m2 = lambda p: (yn - 1 + _doublet(lam, *p[:3], rs) + _doublet(lam, p[0] + p[3], p[4], p[5], rs)) * w
    f2 = min((least_squares(m2, [np.clip(vp, 6000.0, 21900.0), 2000.0, max(.05, p1[2] * .8), dv, 1500.0, max(.03, p1[2] * .4)],
                            bounds=([5000, 400, 0, 2000, 400, 0], [22000, 7000, 1.5, 12000, 7000, 1.5]), x_scale=[1000, 1000, .1, 1000, 1000, .1])
              for dv in (4000.0, 5500.0, 7000.0) for vp in (p1[0] - 1000, p1[0] - 2500, p1[0])), key=lambda r: r.cost)
    p, s2 = f2.x, max(1.0, 2 * f2.cost / max(n - 6, 1))
    out["dbic"] = float((c1 - 2 * f2.cost) / s2 - 3 * np.log(n))
    try:
        e_hv = float(np.sqrt(np.linalg.inv(f2.jac.T @ f2.jac)[5, 5] * s2))
    except np.linalg.LinAlgError:
        e_hv = np.nan
    second = bool(out["dbic"] > 10 and p[3] >= HVF_DV[0] and p[0] > 9000 and p[5] >= .05 and p[5] > 3 * e_hv)
    out["hvf"] = second and bool(p[3] <= HVF_DV[1])
    if second:
        out["v_hvf" if out["hvf"] else "v_far"] = float(p[0] + p[3])
    return out


def phase_correct(value, err, phase, line, quantity="v", max_phase=5.0):
    """Move a velocity ('v') or pEW ('pew') from rest-frame `phase` days to maximum with the population slope in PHASE_SLOPES;
    the slope's error is added -> (value, err, reason).  Beyond +-max_phase it returns nan: the slopes are not calibrated
    there.  One slope for every SN: an individual SN can differ."""
    if not np.isfinite(phase):
        return np.nan, np.nan, "no_phase"
    if abs(phase) > max_phase or (line, quantity) not in PHASE_SLOPES:
        return np.nan, np.nan, "outside_calibrated_phase" if abs(phase) > max_phase else "no_slope"
    kind, b, se = PHASE_SLOPES[(line, quantity)]
    if kind == "ln":
        v0 = value * np.exp(-b * phase)
        return v0, float(np.hypot(err * np.exp(-b * phase), v0 * phase * se)), ""
    return value - b * phase, float(np.hypot(err, phase * se)), ""


# ------------------------------------------------------------------ narrow (interstellar) lines
def _narrow(wave, flux, err, z, line, medium, res_kms):
    """Quadratic sideband continuum (one 3 x MAD clip) on unmasked pixels; r = 1 - F/C and sigma_eff = max(quoted,
    max(sideband MAD, 0.015)) per pixel; |r| > 1.2 dropped.  -> dict, or a reason string."""
    L = NARROW[line]
    lo, hi = L["cont"][0][0] - 4, L["cont"][-1][1] + 4
    w, f = np.asarray(wave, float), np.asarray(flux, float)
    f = np.where(_filled(f), np.nan, f)
    e, lr = (np.zeros_like(f) if err is None else np.nan_to_num(np.asarray(err, float))), rest_wave(w, z, medium)
    if lr.min() > lo or lr.max() < hi:
        return "no_coverage"
    win = (lr >= lo) & (lr <= hi)
    good = np.isfinite(f) & mask(vac_to_air(w) if str(medium).startswith("vac") else w) & (lr >= lo - 5) & (lr <= hi + 5)
    R = min(C_KMS / res_kms if res_kms else np.inf, L["lam0"] * (1 + z) / (2 * np.median(np.diff(w[win]))) if win.sum() > 2 else 0.0)
    inbox = np.abs(lr - L["lam0"]) <= L["box"]
    if (inbox & ~good & np.isfinite(f)).any():
        return "masked_in_window"
    a, b = lr[np.isfinite(f) & win][:-1], lr[np.isfinite(f) & win][1:]              # steps between the pixels of this window
    if a.size and np.any((b - a > 3.5 * np.median(b - a)) & (b > L["lam0"] - L["box"]) & (a < L["lam0"] + L["box"])):
        return "missing_in_window"
    sides = [good & (lr >= a) & (lr <= b) for a, b in L["cont"]]
    mc, x = np.any(sides, axis=0), lr - L["lam0"]
    if sides[0].sum() < 3 or sides[-1].sum() < 3 or (inbox & good).sum() < 2:
        return "bad_continuum"
    r = f[mc] - np.polyval(np.polyfit(x[mc], f[mc], 2), x[mc])
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    if mad > 0 and (np.abs(r) <= 3 * mad).sum() >= 6:
        mc[np.flatnonzero(mc)[np.abs(r) > 3 * mad]] = False
    C = np.polyval(np.polyfit(x[mc], f[mc], 2), x)
    if np.nanmin(C[good]) <= 0.15 * np.nanmedian(C[good]):
        return "bad_continuum"
    rr = 1 - f / C
    s_sb = 1.4826 * np.median(np.abs(rr[mc] - np.median(rr[mc])))
    snr = 1 / max(s_sb, float(np.median(e[mc] / C[mc])), 1e-6)
    if not np.isfinite(s_sb) or s_sb > 0.25 or snr < 4:
        return "low_snr"
    good &= np.abs(rr) <= 1.2
    return dict(lr=lr[good], r=rr[good], f=f[good], C=C[good], sig=np.maximum(e[good] / C[good], max(s_sb, 0.015)), mc=mc[good], x=x[good], snr=snr, R=R)


def narrow_line(wave, flux, err=None, z=0.0, line="NaID", medium=None, res_kms=None, n_mc=200, seed=0):
    """Equivalent width of a narrow line at redshift z (a key of NARROW): boxcar +-box A with exact pixel overlaps.

    Returns ew, ew_err (Monte Carlo SD, continuum refitted each draw), ew_lim (3 sigma detection limit), upper (max(ew, 0) +
    3 sigma), detected, snr, R_eff, flags, reason.  Reasons: no_coverage, masked_in_window (sky, Milky Way Na I D at z ~ 0,
    telluric O2 in the box), missing_in_window (3 or more pixels in a row absent, nan or zero-filled in the box), bad_continuum,
    low_snr (sideband S/N < 4), low_res (R_eff < 500).  Kept flags: snr_below_10, res_below_1000, res_from_pixels (no res_kms:
    the pixel step only bounds R, and resampled files look sharper than they are).  The window sits at z: a line-of-sight velocity at the SN site can move the line out of it.
    """
    out = dict(line=line, ew=np.nan, ew_err=np.nan, ew_lim=np.nan, upper=np.nan, detected=False, snr=np.nan, R_eff=np.nan, flags="", reason="")
    d = _narrow(wave, flux, err, z, line, _medium(medium, wave), res_kms)
    if isinstance(d, str):
        return {**out, "reason": d, "flags": d}
    L = NARROW[line]
    lo, hi = _edges(d["lr"])
    wb = np.clip(np.minimum(hi, L["lam0"] + L["box"]) - np.maximum(lo, L["lam0"] - L["box"]), 0, None)
    F = d["f"][None, :] + d["C"] * d["sig"] * np.random.default_rng(seed).normal(size=(n_mc, d["f"].size))
    X = np.vander(d["x"], 3)
    sd = float(np.std(np.sum(wb * (1 - F / (X @ np.linalg.lstsq(X[d["mc"]], F[:, d["mc"]].T, rcond=None)[0]).T), 1), ddof=1))
    ew, bad = float(np.sum(wb * d["r"])), "low_res" if d["R"] < 500 else ""
    flags = ([] if res_kms else ["res_from_pixels"]) + (["snr_below_10"] if d["snr"] < 10 else []) + (["res_below_1000"] if d["R"] < 1000 else [])
    if bad:
        return {**out, "ew_err": sd, "snr": d["snr"], "R_eff": d["R"], "flags": ";".join(flags + [bad]), "reason": bad}
    return {**out, "ew": ew, "ew_err": sd, "ew_lim": 3 * sd, "upper": max(ew, 0) + 3 * sd, "detected": bool(ew >= 3 * sd), "snr": d["snr"],
            "R_eff": d["R"], "flags": ";".join(flags)}


def line_residual(wave, flux, err=None, z=0.0, line="NaID", medium=None, step=0.5):
    """r = 1 - F/C and its inverse variance on a uniform rest grid (step A), for stacking -> (grid, r, ivar, snr).  Grid points
    are filled only between valid pixels <= 6 A apart; ivar is divided by max(native step / step, 1).
    A failed spectrum gives r all nan and snr nan (see narrow_line for the reasons)."""
    L = NARROW[line]
    g = np.arange(L["cont"][0][0] - 4, L["cont"][-1][1] + 4 + 1e-6, step)
    d = _narrow(wave, flux, err, z, line, _medium(medium, wave), None)
    if isinstance(d, str):
        return g, np.full(g.size, np.nan), np.zeros(g.size), np.nan
    k = np.searchsorted(d["lr"], g)
    j = np.clip(k, 1, d["lr"].size - 1)
    ok = (k > 0) & (k < d["lr"].size) & (d["lr"][j] - d["lr"][j - 1] <= 6.0)
    iv = 1 / (np.interp(g, d["lr"], d["sig"] ** 2) * max(float(np.median(np.diff(d["lr"]))) / step, 1.0))
    return g, np.where(ok, np.interp(g, d["lr"], d["r"]), np.nan), np.where(ok, iv, 0.0), d["snr"]


def matched_filter_ew(grid, r, var, line="NaID", fwhm_A=3.0):
    """EW of a stacked residual after removing its sideband baseline: matched filter (Na I D: Gaussians at D2 and D1, 1.4 : 1,
    sigma = max(FWHM / 2.355, 1.2 A); others: one Gaussian of FWHM sqrt(intrinsic^2 + fwhm_A^2)) and a boxcar.
    fwhm_A: the stack's weighted instrumental FWHM (stack returns the weights); too narrow a filter biases the EW.
    se_mf, se_box: analytic, from var through the line window, the side-band baseline and the quadratic side-band continuum
    that _narrow divided by (SYNTHETIC pull SD 1.1-1.2 for pixels of 1 to 4 A).  *_noise: the line window alone, as if the
    continuum were known, 1.6 (filter) and 1.9 (boxcar) times smaller."""
    L, g = NARROW[line], np.asarray(grid, float)
    ok = np.isfinite(r) & np.isfinite(var) & (var > 0)
    s = max(fwhm_A / 2.35482, 1.2) if "doublet" in L else np.hypot(L["fwhm"], fwhm_A) / 2.35482
    prof = sum(a * np.exp(-0.5 * ((g - c) / s) ** 2) for a, c in (zip((1.4, 1.0), L["doublet"]) if "doublet" in L else [(1.0, L["lam0"])]))
    step = g[1] - g[0]
    prof = prof / (prof.sum() * step)
    mc = ok & np.any([(g >= a) & (g <= b) for a, b in L["cont"]], axis=0)
    ra = r - (np.average(r[mc], weights=1 / var[mc]) if mc.sum() >= 6 else 0.0)
    m, b = ok & (np.abs(g - L["lam0"]) <= L["box"] + 3), ok & (np.abs(g - L["lam0"]) <= L["box"])
    den = np.sum(prof[m] ** 2 / var[m])
    X = np.vander((g - L["lam0"]) / 50.0, 3)

    def se(c):                                               # error of sum(c r): c, less what the continuum fitted to mc takes along
        if mc.sum() < 6:
            return np.nan
        c = c.copy()
        c[mc] -= np.sum(c) / np.sum(1 / var[mc]) / var[mc]
        c[mc] -= np.linalg.pinv(X[mc]).T @ (X.T @ c)
        return float(np.sqrt(np.sum(c[ok] ** 2 * var[ok])))
    cm, cb = np.where(m, prof / np.where(ok, var, 1) / (den or 1), 0.0), np.where(b, step, 0.0)
    out = dict(ew_mf=float(cm[m] @ ra[m]), se_mf=se(cm), se_mf_noise=float(den ** -0.5)) if den > 0 else dict.fromkeys(("ew_mf", "se_mf", "se_mf_noise"), np.nan)
    return out | (dict(ew_box=float(np.sum(ra[b]) * step), se_box=se(cb), se_box_noise=float(np.sqrt(np.sum(var[b])) * step)) if b.sum() >= 4
                  else dict.fromkeys(("ew_box", "se_box", "se_box_noise"), np.nan))


# ------------------------------------------------------------------ stacks and group differences
def coadd(R, IV, sn_id):
    """One row per supernova: inverse-variance mean of its spectra (rows on one grid) -> (R_sn, IV_sn, ids).  Stack these,
    not the spectra: an SN observed ten times must not count ten times."""
    ids, inv = np.unique(np.asarray(sn_id), return_inverse=True)
    IV = np.where(np.isfinite(R) & (IV > 0), IV, 0.0)
    W, S = np.zeros((ids.size, R.shape[1])), np.zeros((ids.size, R.shape[1]))
    np.add.at(W, inv, IV)
    np.add.at(S, inv, IV * np.nan_to_num(R))
    return np.where(W > 0, S / np.where(W > 0, W, 1), np.nan), W, ids


def stack(R, IV, weights=None, cap=0.15, clip=4.0, floor=0.03, *, analytic_only=False):
    """Weighted mean over supernovae (rows from coadd) -> (mean, var, w).  Each SN weighs its median ivar, capped at 5 % of
    the total for N >= 25 (cap for 8 <= N < 25); pixels beyond clip x max(MAD, floor) from the mean are dropped; var =
    max(analytic, empirical).  The cap applies to the original sample's median weights; where there are too few valid
    spectra to meet the cap, those get equal weights.  Bootstrap counts multiply these weights; w gives their final shares.
    floor is in the units of R (residual r, or flux normalised to ~1).  analytic_only: propagate pixel errors alone
    when a paired bootstrap handles the object scatter."""
    IV = np.where(np.isfinite(R) & np.isfinite(IV) & (IV > 0), IV, 0.0)
    med = np.array([np.median(v[v > 0]) if (v > 0).any() else 0.0 for v in IV])
    w = med
    if med.size >= 8 and np.any(med > 0):
        c = min(cap, 0.05) if med.size >= 25 else cap
        u = np.sort(med[med > 0])
        # With k weights capped at t, t = c * (sum of uncapped weights + k*t).
        # Take the tightest bound over all feasible k. Summing from the faint end avoids cancellation.
        k = np.arange(u.size - 1, -1, -1)
        free = k * c < 1
        t = np.min(c * np.cumsum(u)[free] / (1 - k[free] * c)) if c * u.size > 1 else u[0]
        w = np.minimum(med, t)
    if weights is not None:
        w = w * np.asarray(weights, float)
    We, Rn = IV * np.where(med > 0, w / np.where(med > 0, med, 1), 0)[:, None], np.nan_to_num(R)
    with np.errstate(all="ignore"):
        m = (We * Rn).sum(0) / We.sum(0)
        mad = 1.4826 * np.nanmedian(np.where(We > 0, np.abs(Rn - m), np.nan), 0)
        We = np.where(np.abs(Rn - m) <= clip * np.maximum(np.nan_to_num(mad, nan=np.inf), floor), We, 0.0)
        s1, s2 = We.sum(0), (We ** 2).sum(0)
        m = (We * Rn).sum(0) / s1
        neff = s1 ** 2 / s2
        emp = np.where(neff > 2, (We * (Rn - m) ** 2).sum(0) / (s1 * np.maximum(neff - 1, 1)), np.nan)
        # After capping, the weights are no longer inverse variances.
        var = np.sum(We ** 2 / np.where(IV > 0, IV, 1.), 0) / s1 ** 2
        return m, var if analytic_only else np.fmax(var, emp), w / w.sum()


def _host_counts(host_id, n_boot, rng):
    h, inv = np.unique(np.asarray(host_id), return_inverse=True)
    if h.size < 5:
        warnings.warn(f"{h.size} distinct host{'s' * (h.size != 1)}: " + ("the scatter between hosts cannot be estimated" if h.size < 2 else
                      "a bootstrap over so few underestimates the error"), stacklevel=3)
    return rng.multinomial(h.size, np.full(h.size, 1 / h.size), size=n_boot)[:, inv].astype(float)


def bootstrap_stack(R, IV, host_id, stat, n_boot=2000, seed=0, **kw):
    """stat(mean, var) -> value or (value, analytic SE), on the stack of SN rows; hosts resampled (two SNe in one host move
    together).  -> (value, se, draws), se = 1.10 x max(bootstrap SD, analytic SE).  Fewer than 5 hosts give a warning; with one
    host there is no bootstrap error: se is 1.10 x the analytic one (noise only), nan if stat returns none."""
    s = stat(*stack(R, IV, **kw)[:2])
    v, a = s if isinstance(s, tuple) else (s, np.nan)
    d = np.array([np.ravel(stat(*stack(R, IV, weights=w, **kw)[:2]))[0] for w in _host_counts(host_id, n_boot, np.random.default_rng(seed))])
    b = np.nanstd(d, ddof=1) if np.unique(np.asarray(host_id)).size > 1 else np.nan
    return v, 1.10 * float(np.fmax(b, a)), d


def group_difference(R, IV, in_a, host_id, n_boot=1000, seed=0, magnitudes=True, **kw):
    """Stack of group A minus stack of group B (SN rows on one grid, normalised alike, e.g. by the mean flux in 4450-7300 A).
    magnitudes: -2.5 log10(A / B) for two positive means, else nan; with magnitudes=False, A - B.
    Hosts are resampled within each group for disjoint samples, jointly if any host is shared.
    -> dict(diff, se, draws, n_a, n_b),
    se = 1.10 x max(bootstrap SD, analytic) per pixel; a group of fewer than 5 hosts gives a warning.  Normalising by a band makes the difference zero there by design."""
    a, host_id = np.asarray(in_a, bool), np.asarray(host_id)
    if not a.any() or a.all():
        raise ValueError("both groups need at least one supernova")

    def f(x, y):
        return -2.5 * np.log10(np.where(x > 0, x, np.nan) / np.where(y > 0, y, np.nan)) if magnitudes else x - y

    rng = np.random.default_rng(seed)
    if np.intersect1d(host_id[a], host_id[~a]).size:
        counts = _host_counts(host_id, n_boot, rng)
        ca, cb = counts[:, a], counts[:, ~a]
        kw["analytic_only"] = True          # applying independent scatter floors here loses cancellation of shared hosts
    else:
        ca, cb = _host_counts(host_id[a], n_boot, rng), _host_counts(host_id[~a], n_boot, rng)
    (ma, va, _), (mb, vb, _) = stack(R[a], IV[a], **kw), stack(R[~a], IV[~a], **kw)
    d = np.array([f(stack(R[a], IV[a], weights=wa, **kw)[0], stack(R[~a], IV[~a], weights=wb, **kw)[0])
                  for wa, wb in zip(ca, cb)])
    ana = np.sqrt(va / ma ** 2 + vb / mb ** 2) * 2.5 / np.log(10) if magnitudes else np.sqrt(va + vb)
    return dict(diff=f(ma, mb), se=1.10 * np.fmax(np.nanstd(d, 0, ddof=1), ana), draws=d, n_a=int(a.sum()), n_b=int((~a).sum()))


def blue_only_shape(wave, rv=2.8):
    """max(F99_rv(lambda) - F99_rv(5500 A), 0) per unit E(4405 - 5495 A): reddening that stops at 5500 A."""
    c = dust_curve(np.r_[np.asarray(wave, float), 4405.0, 5495.0, 5500.0], "F99", rv)
    phi = np.clip(c - c[-1], 0, None)
    return phi[:-3] / (phi[-3] - phi[-2])


def fit_difference(wave, diff, se, draws=None, law="F99", rv=2.8, terms=("dust", "blue", "grey")):
    """Weighted least squares of a magnitude difference on a dust law (A_lambda / E(B-V) of law, rv), the blue-only shape and
    a grey offset (absorbs the normalisation) -> dict of amplitudes, their SEs, cov, chi2, dof.  The dust coefficient is
    E(B-V) on the law's scale. The blue-only amplitude uses monochromatic E(4405 - 5495 A).
    SEs: SD of refits of `draws` (bootstrap rows; they carry the pixel covariance), else analytic.  Dust and blue-only
    cannot be separated with a grey term and only blue pixels for F99. A rank-deficient fit raises ValueError."""
    w, diff, se = np.asarray(wave, float), np.asarray(diff, float), np.asarray(se, float)
    X = np.column_stack([{"dust": lambda: rv * dust_curve(w, law, rv), "blue": lambda: blue_only_shape(w, rv), "grey": lambda: np.ones(w.size)}[t]() for t in terms])
    ok = np.isfinite(diff) & np.isfinite(se) & (se > 0) & np.isfinite(X).all(axis=1)
    h = 1 / se[ok]
    A = X[ok] * h[:, None]
    if len(A) < len(terms) or np.linalg.matrix_rank(A) != len(terms):
        raise ValueError(f"design lacks full rank for {terms}: check wavelength coverage and independent terms")
    fit = lambda y: np.linalg.lstsq(A, y[ok] * h, rcond=None)[0]
    p = fit(diff)
    D = None if draws is None else np.array([fit(d) for d in draws if np.isfinite(d[ok]).all()])
    if D is not None and len(D) < 2:
        raise ValueError("need at least two draws with finite differences over the fitted wavelengths")
    cov = np.atleast_2d(np.cov(D.T)) if D is not None else np.linalg.inv(A.T @ A)
    return dict(zip(terms, p.tolist()), **{t + "_se": float(np.sqrt(cov[i, i])) for i, t in enumerate(terms)}, cov=cov,
                chi2=float(np.sum(((diff[ok] - X[ok] @ p) * h) ** 2)), dof=int(ok.sum() - len(terms)))


# ------------------------------------------------------------------ synthetic photometry
def _band(band):
    if not isinstance(band, str):
        return floats(band[0]), floats(band[1])
    p = Path(__file__).parent / "data" / "sed" / "filters_speclite_0.20" / f"{band}.ecsv"
    if p.exists():
        from .measure import load_filter
        return load_filter(p)
    import sncosmo
    b = sncosmo.get_bandpass(band)
    return floats(b.wave), floats(b.trans)


def synth_mag(wave, flux, band, err=None, max_gap=0.01):
    """Photon-counting AB magnitude -2.5 log10(int F T lam dlam / int (c / lam^2) T lam dlam) - 48.60 -> (mag, err, reason).
    band: (wave, throughput), a filter file of this package (e.g. 'sdss2010-g') or an sncosmo name.  F_lambda in erg/s/cm2/A
    gives AB magnitudes; other units shift every band equally (colours unaffected).  Integrated on filter + spectrum
    nodes; the spectrum must cover the band down to 0.1 % of peak throughput.  Steps more than 5 times wider than those around
    them are missing data: where they hold more than max_gap of the band's photon weight the magnitude is nan ('gap_in_band';
    raise max_gap to accept a straight line across, e.g. over a removed telluric band).  Runs of 3 or more exact zeros are
    missing data too (chip gaps, padded ends), also in a model spectrum.
    err: pixels taken as independent.  Pixels without a positive error take that of their neighbours while they hold no more
    than max_gap of the weight; with more of them the error is nan, never 0."""
    mag, noise, reason = _band_measurement(wave, flux, band, err, max_gap)
    return mag, float(np.linalg.norm(noise)), reason


def _band_measurement(wave, flux, band, err, max_gap):
    """AB magnitude, pixel-wise (dm / dF_i) sigma_i and reason. Keep the pixels for covariance between bands."""
    bw, bt = _band(band)
    w, f = floats(wave), floats(flux)
    if w.ndim != 1 or w.shape != f.shape or (err is not None and np.shape(err) != w.shape):
        raise ValueError("give one flux and, if supplied, one error per spectrum wavelength")
    if not 0. <= max_gap <= 1.:
        raise ValueError("max_gap must be a fraction between 0 and 1")
    k = np.isfinite(w) & np.isfinite(f) & ~_filled(f)
    if bw.ndim != 1 or bw.size < 2 or bt.shape != bw.shape or not np.all(np.isfinite(bw) & np.isfinite(bt) & (bw > 0)) or not (
            np.all(np.diff(bw) > 0) and np.all(bt >= 0.) and bt.max() > 0):
        raise ValueError("need increasing positive filter wavelengths and finite non-negative throughput with a positive peak")
    if np.any(np.diff(w[k]) <= 0):
        raise ValueError("spectrum wavelengths must be strictly increasing")
    # The threshold can fall between filter nodes, especially on a triangular passband.
    threshold = 1.e-3 * bt.max()
    left, right = np.flatnonzero(bt > threshold)[[0, -1]]
    low = np.interp(threshold, bt[left - 1:left + 1], bw[left - 1:left + 1]) if left else bw[0]
    high = np.interp(threshold, bt[right:right + 2][::-1], bw[right:right + 2][::-1]) if right + 1 < len(bt) else bw[-1]
    if k.sum() < 2 or w[k].min() > low or w[k].max() < high:
        return np.nan, np.nan, "band_not_covered"
    g = np.unique(np.r_[bw, w[k][(w[k] >= bw[0]) & (w[k] <= bw[-1])]])
    T = np.interp(g, bw, bt) * g
    d = np.diff(w[k])
    wide = np.flatnonzero(d > 5 * median_nearest(d, 21))
    cum = np.r_[0.0, np.cumsum(0.5 * (T[1:] + T[:-1]) * np.diff(g))]
    if np.sum(np.interp(w[k][wide + 1], g, cum) - np.interp(w[k][wide], g, cum)) > max_gap * cum[-1]:
        return np.nan, np.nan, "gap_in_band"
    num = np.trapezoid(np.interp(g, w[k], f[k]) * T, g)
    if not num > 0:
        return np.nan, np.nan, "nonpositive_flux"
    m = float(-2.5 * np.log10(num / np.trapezoid(2.99792458e18 / g ** 2 * T, g)) - 48.60)
    if err is None:
        return m, np.nan, ""
    # Back-propagate the same trapezoid and linear interpolation as in num to the independent spectrum pixels.
    q = 0.5 * (np.diff(g, prepend=g[0]) + np.diff(g, append=g[-1])) * T
    x = w[k]
    j = np.clip(np.searchsorted(x, g), 1, len(x) - 1)
    t = np.clip((g - x[j - 1]) / (x[j] - x[j - 1]), 0., 1.)
    wt = np.bincount(j, q * t, minlength=len(x)) + np.bincount(j - 1, q * (1 - t), minlength=len(x))
    e = floats(err)[k]
    known = np.isfinite(e) & (e > 0)
    if not known.any() or np.sum(wt[~known]) > max_gap * np.sum(wt):
        return m, np.nan, ""
    e = np.interp(x, x[known], e[known])                 # a stray pixel without an error gets that of its neighbours
    return m, -2.5 / np.log(10) * wt * e / num, ""


def synth_color(wave, flux, band1, band2, err=None, max_gap=0.01):
    """band1 - band2 from one spectrum -> (colour, err, reason). Independent pixels, shared between passbands."""
    a, b = (_band_measurement(wave, flux, band, err, max_gap) for band in (band1, band2))
    return a[0] - b[0], float(np.linalg.norm(a[1] - b[1])), a[2] or b[2]

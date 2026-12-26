"""Read supernova light curves from different releases into one flux table, clean forced photometry, and fit SALT.

Common table: mjd, band, flux, flux_err, zp, with flux = 10^(-0.4 (mag - zp)).  For a non-AB or mixed system give
zpsys per row. Negative fluxes are kept. Bands keep the release's own names until mapped explicitly.
"""
from __future__ import annotations

import copy
import gzip
import io
import json
import re
import tempfile
from collections.abc import MutableMapping
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def _open(path):
    return gzip.open(path, "rt", errors="replace") if str(path).endswith(".gz") else open(path, errors="replace")


def _reply_text(path_or_text):
    if isinstance(path_or_text, str) and "\n" in path_or_text:
        return path_or_text
    with _open(path_or_text) as stream:
        return stream.read()


NOT_USABLE = frozenset({"no image", "off image", "masked", "bad pixel", "noise", "no MAGZP", "no baseline"})       # ztfimg.light_curve's reasons that spoil a flux


def good_rows(t):
    """Rows of a flux table that can be used, with a new index, and {reason: rows dropped}.

    Dropped: missing band, mjd, flux, flux_err or zp not finite; flux_err <= 0 (a sentinel, not an error); a 'usable' column that says False or,
    without one, a 'quality' text with one of NOT_USABLE.  Negative fluxes stay.  A 'flag' column is NOT read: its bits differ by survey."""
    c = ("mjd", "flux", "flux_err", "zp")
    missing = sorted(set((*c, "band")) - set(t))
    if missing:
        raise ValueError(f"light curve missing columns: {', '.join(missing)}")
    x = {k: pd.to_numeric(t[k], errors="coerce").to_numpy(float, na_value=np.nan) for k in c}
    finite = np.all([np.isfinite(v) for v in x.values()], axis=0)
    with np.errstate(invalid="ignore"):
        positive = x["flux_err"] > 0
    if "usable" in t:
        use = t["usable"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).to_numpy(bool)
    elif "quality" in t:
        use = ~t["quality"].map(lambda v: bool(NOT_USABLE & {q.strip() for q in str(v).split(";")})).to_numpy(bool)
    else:
        use = np.ones(len(t), bool)
    band = t.band.astype("string").str.strip().fillna("").ne("").to_numpy(bool)
    why = {"flagged unusable": ~use, "not finite": use & ~finite, "error not positive": use & finite & ~positive,
           "missing band": use & finite & positive & ~band}
    keep = use & finite & positive & band
    return t[keep].assign(**{k: v[keep] for k, v in x.items()}).reset_index(drop=True), {k: int(v.sum()) for k, v in why.items() if v.any()}


def magnitude_systems(t, magsys=None):
    """Return one normalised system name per row. Give zpsys (alias magsys) or one scalar for the whole table.

    If no system is specified AB is assumed for compatibility. A partial or contradictory declaration is an error.
    """
    names = None
    for key in ("zpsys", "magsys"):
        if key in t:
            values = t[key].astype("string").str.strip().str.lower()
            if values.fillna("").eq("").any():
                raise ValueError(f"missing {key} on a light-curve row")
            if names is not None and (values != names).any():
                raise ValueError("zpsys and magsys columns disagree")
            names = values
    system = "ab" if magsys is None else str(magsys).strip().lower()
    if not system or (magsys is not None and names is not None and names.ne(system).any()):
        raise ValueError("magsys is empty or disagrees with the light-curve table")
    return names if names is not None else pd.Series(system, index=t.index)


def _survey_band(band):
    """Fold case for common named survey responses. Keep local labels distinct (e.g. R and r)."""
    text = str(band).strip()
    if re.fullmatch(r"ztf[gri]|des[ugrizy]|sdss[ugriz]|lsst[ugrizy]|ps1::[grizy]|bessell(?:ux|[bvri])", text, re.I):
        return text.lower()
    return text


def ab_flux_scale(t, zp=25.0, magsys=None):
    """Multiply flux and flux_err by this Series for a common AB zero point, e.g. to compare peak times.

    Uses sncosmo's integrated reference fluxes through each actual bandpass for non-AB systems.
    The SALT likelihood itself uses native fluxes and systems.
    """
    systems = magnitude_systems(t, magsys)
    scale = 10 ** (0.4 * (zp - t.zp.astype(float)))
    if systems.ne("ab").any():
        import sncosmo
        ab = sncosmo.get_magsystem("ab")
        for (band, system), rows in t.groupby([t.band, systems], observed=True, sort=False).indices.items():
            if system == "ab":
                continue
            try:
                scale.iloc[rows] *= sncosmo.get_magsystem(system).zpbandflux(band) / ab.zpbandflux(band)
            except OSError:
                raise
            except Exception as e:
                raise ValueError(f"cannot calibrate band {band} with magnitude system {system}: {e}") from e
    return scale


def without_baseline(t):
    """Leave out epochs used to estimate the baseline. They are not independent measurements of the supernova."""
    if "is_baseline" not in t:
        return t
    flags = t.is_baseline.astype("string").str.strip().str.lower()
    keep = flags.isin(["false", "0", "0.0"])
    if not (keep | flags.isin(["true", "1", "1.0"])).all():
        raise ValueError("is_baseline must be true or false on every light-curve row")
    return t[keep]


def _baseline_keys(t):
    """Columns identifying one common subtracted level in IPAC or ztfimg photometry."""
    if "baseline_err" not in t or not len(t):
        return []
    keys = ["field", "ccdid", "qid", "filtercode"]
    if not set(keys) <= set(t):
        keys = ["group"]
    if not set(keys) <= set(t) or t[keys].isna().any().any():
        raise ValueError("baseline_err requires a group or field, ccdid, qid, filtercode on every row")
    return keys


def _baseline_errors(t):
    e = t.get("flux_err_independent", t.flux_err).to_numpy(float)
    b = t.baseline_err.to_numpy(float)
    if not (np.isfinite(e).all() and np.isfinite(b).all() and (e > 0).all() and (b >= 0).all()):
        raise ValueError("need finite positive independent errors and nonnegative baseline_err")
    return e, b


def flux_covariance(t):
    """Full flux covariance in input row order for baseline-subtracted photometry, or None for independent errors.

    Use on good rows after without_baseline. ztfimg supplies independent flux_err and a common baseline_err per
    field/CCD/quadrant/filter. clean_ztf_forced and nightly store the marginal flux_err, the independent part
    flux_err_independent, and the common baseline_err. Other calibration covariances are not included.
    """
    keys = _baseline_keys(t)
    if not keys:
        return None
    if len(without_baseline(t)) != len(t):
        raise ValueError("remove calibration epochs with without_baseline before building flux covariance")
    e, b = _baseline_errors(t)
    group = t.groupby(keys, observed=True, sort=False).ngroup().to_numpy()
    return np.diag(e ** 2) + np.outer(b, b) * np.equal.outer(group, group)


def _fit_rows(t):
    t, lost = good_rows(t)
    science = without_baseline(t)
    if len(science) < len(t):
        lost["baseline"] = len(t) - len(science)
        t = science.reset_index(drop=True)
    keys = _baseline_keys(t)
    if keys:
        e, b = _baseline_errors(t)
        t = t.assign(flux_err_independent=e, baseline_err=b, flux_err=np.hypot(e, b))
    return t, lost, keys


# ------------------------------------------------------------------ SNANA
def _snana_systems(table, *sources):
    """Carry optional system declarations from SNANA extensions, rejecting contradictions."""
    for src in sources:
        for key in ("ZPSYS", "MAGSYS"):
            if key not in src:
                continue
            declared = pd.Series(src[key], index=table.index, dtype="string").str.strip().str.lower()
            if declared.fillna("").eq("").any():
                raise ValueError(f"missing {key} on a SNANA row")
            if "zpsys" in table and table["zpsys"].ne(declared).any():
                raise ValueError("SNANA magnitude system declarations disagree")
            table["zpsys"] = declared
    return table


def read_snana(path):
    """SNANA text light curve.  Returns (header dict, flux table).

    zp is the header's ZP_FLUXCAL when present, else 27.5. Releases differ (some use 31.4).
    Optional ZPSYS or MAGSYS in the header or VARLIST identifies the FLUXCAL magnitude system.
    Without either, check the survey documentation and supply the system before fitting.
    """
    hdr, cols, rows = {}, None, []
    with _open(path) as f:
        for line in f:
            s = line.partition("#")[0].strip()
            if not s:
                continue
            if s.startswith("VARLIST:"):
                new = s.split()[1:]
                if cols is not None and new != cols:
                    raise ValueError(f"{path}: inconsistent VARLIST")
                cols = new
            elif s.startswith("OBS:"):
                rows.append(s.split()[1:])
            elif s.startswith("END"):
                break
            elif ":" in s and cols is None:
                k, v = s.split(":", 1)
                hdr[k.strip()] = v.strip()
    if cols is None:
        raise ValueError(f"{path}: no VARLIST")
    short = sum(len(r) < len(cols) for r in rows)
    t = pd.DataFrame([r[:len(cols)] for r in rows if len(r) >= len(cols)], columns=cols)
    b = next((c for c in ("BAND", "FLT", "FILTER") if c in t), None)
    if b is None or not {"MJD", "FLUXCAL", "FLUXCALERR"} <= set(t) or not t.columns.is_unique:
        raise ValueError(f"{path}: VARLIST needs unique columns including MJD, BAND/FLT/FILTER, FLUXCAL and FLUXCALERR")
    zp = header_float(hdr, "ZP_FLUXCAL") if "ZP_FLUXCAL" in hdr else 27.5
    if not np.isfinite(zp):
        raise ValueError(f"{path}: invalid ZP_FLUXCAL")
    o = pd.DataFrame({"mjd": t.MJD.astype(float), "band": t[b], "flux": t.FLUXCAL.astype(float), "flux_err": t.FLUXCALERR.astype(float), "zp": zp})
    if "PHOTFLAG" in t:
        o["flag"] = pd.to_numeric(t.PHOTFLAG, errors="coerce")
    hdr["_rows_too_short"] = short
    return hdr, _snana_systems(o, hdr, t)


def header_float(hdr, key):
    """'0.0234 +- 0.001 (CMB)' -> 0.0234; nan if absent."""
    try:
        return float(str(hdr[key]).split()[0])
    except (KeyError, ValueError, IndexError):
        return np.nan


def _native(v):
    """A FITS column as text without padding or as numbers in the byte order of this machine."""
    return np.char.strip(np.asarray(v).astype(str)) if v.dtype.kind in "SU" else np.asarray(v).astype(v.dtype.newbyteorder("="))


def _raw_columns(data):
    """{name: column} of a FITS table, as it lies in the file where nothing has to be scaled."""
    rows = data.view(np.ndarray)
    plain = lambda c: c.bscale in ("", None, 1) and c.bzero in ("", None, 0) and "L" not in str(c.format) and rows.dtype[c.name].subdtype is None         # noqa: E731
    return {c.name: rows[c.name] if plain(c) else data[c.name] for c in data.columns}


class _Columns(MutableMapping, dict):
    """Columns of a FITS table, converted when asked for: a photometry file of a Rubin survey has 10 million rows, and text takes four bytes per letter.
    A dict by name, because pandas makes a table of its keys from any other mapping; its own storage stays empty."""

    def __init__(self, raw, made=()):
        self._raw, self._made = dict(raw), dict(made)

    def __reduce__(self):
        return _Columns, (self._raw, self._made)

    def copy(self):
        return dict(self)

    def __or__(self, other):
        return dict(self) | dict(other)

    def __ror__(self, other):
        return dict(other) | dict(self)

    def __repr__(self):
        return f"{len(self)} columns: {', '.join(self)}"

    def __getitem__(self, k):
        if k not in self._made:
            self._made[k] = _native(self._raw[k])
        return self._made[k]

    def part(self, k, a, b):
        """Rows a to b of column k, without converting the others."""
        return self._made[k][a:b] if k in self._made else _native(self._raw[k][a:b])

    def __setitem__(self, k, v):
        self._raw[k] = self._made[k] = v

    def __delitem__(self, k):
        del self._raw[k]
        self._made.pop(k, None)

    def __contains__(self, k):                              # the inherited one would convert the column
        return k in self._raw

    def __iter__(self):
        return iter(self._raw)

    def __len__(self):
        return len(self._raw)


class SnanaFits:
    """SNANA FITS pair (X_HEAD.FITS, X_PHOT.FITS): len(), header(i), lightcurve(i), index(snid).

    REDSHIFT_HELIO of a header can be photometric: look at REDSHIFT_HELIO_ERR and HOSTGAL_SPECZ (below 0: no spectrum) before fit_salt."""

    def __init__(self, head, phot=None):
        from astropy.io import fits
        head = str(head)
        phot = phot or head.replace("_HEAD.FITS", "_PHOT.FITS")

        self.zp = {}
        self._systems = []

        def cols(p):
            with fits.open(p, memmap=False) as h:
                self.zp |= {"file": float(x.header["ZP_FLUXCAL"]) for x in h if "ZP_FLUXCAL" in x.header}
                self._systems.extend({k: x.header[k] for k in ("ZPSYS", "MAGSYS") if k in x.header} for x in h)
                return _Columns(_raw_columns(h[1].data))
        self.head, self.phot = dict(cols(head)), cols(phot)

    def __len__(self):
        return len(self.head["SNID"])

    def index(self, snid):
        rows = np.flatnonzero(self.head["SNID"].astype(str) == str(snid))
        if not len(rows):
            raise KeyError(f"SNID {snid} not found")
        if len(rows) > 1:
            raise ValueError(f"SNID {snid} occurs in rows {rows.tolist()}. Choose the row explicitly")
        return int(rows[0])

    def header(self, i):
        return {k: v[i] for k, v in self.head.items()}

    def lightcurve(self, i, zp=None):
        """Flux table of row i.  zp: yours, else ZP_FLUXCAL of the head table or of a file header, else 27.5 (as read_snana)."""
        if zp is None:
            v = pd.to_numeric(self.head["ZP_FLUXCAL"][i], errors="coerce") if "ZP_FLUXCAL" in self.head else np.nan
            zp = float(v) if np.isfinite(v) and v > 0 else self.zp.get("file", 27.5)
        a, b = int(self.head["PTROBS_MIN"][i]) - 1, int(self.head["PTROBS_MAX"][i])
        p = self.phot
        if not {"FLUXCAL", "FLUXCALERR"} <= set(p):
            raise ValueError("no measured fluxes (FLUXCAL, FLUXCALERR) in this file" + (": it holds true magnitudes (SIM_MAGOBS) only" if "SIM_MAGOBS" in p else ""))
        rows = len(p._raw["MJD"])
        if a < 0 and b <= 0:                                 # a supernova without photometry: pointers of -9 or 0
            a = b = 0
        if not 0 <= a <= b <= rows:
            raise ValueError(f"row {i}: invalid PTROBS_MIN/MAX {a + 1}/{b} for {rows} photometry rows")
        band = next(c for c in ("BAND", "FLT", "FILTER") if c in p)
        t = pd.DataFrame({"mjd": p.part("MJD", a, b).astype(float), "band": p.part(band, a, b), "flux": p.part("FLUXCAL", a, b).astype(float), "flux_err": p.part("FLUXCALERR", a, b).astype(float), "zp": zp})
        if "PHOTFLAG" in p:
            t["flag"] = p.part("PHOTFLAG", a, b)
        t = t[(t.band != "-") & (t.mjd > 0)]
        systems = {key: p.part(key, a, b)[t.index] for key in ("ZPSYS", "MAGSYS") if key in p}
        head = {key: self.head[key][i] for key in ("ZPSYS", "MAGSYS") if key in self.head}
        return _snana_systems(t.reset_index(drop=True), *self._systems, head, systems)


def read_fitres(path, columns=None):
    """SNANA / SALT2mu table (VARNAMES: header, SN: rows).  Numbers parsed ('nan', 'NULL', 'NONE' are missing); CID, SNID and the
    like kept as text. Integers at and above 2^53 (HOST_OBJID) stay exact. A column with a missing entry comes as pandas
    Int64 when possible. The table attrs rows_read and rows_too_short count input records and rejected short records."""
    names, rows = None, []
    with _open(path) as f:
        for line in f:
            line = line.partition("#")[0].lstrip()
            if line.startswith("VARNAMES:"):
                new = line.split()[1:]
                if names is not None and new != names:
                    raise ValueError(f"{path}: inconsistent VARNAMES")
                names = new
            elif line.startswith(("SN:", "ROW:", "GAL:")):
                rows.append(line.split()[1:])
    if names is None:
        raise ValueError(f"{path}: no VARNAMES")
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{path}: missing or repeated columns in VARNAMES")
    t = pd.DataFrame([r[:len(names)] for r in rows if len(r) >= len(names)], columns=names)
    t.attrs.update(rows_read=len(rows), rows_too_short=len(rows) - len(t))
    for c in t:
        if c.upper() not in ("CID", "SNID", "FIELD", "STRING_NUMTYPE", "CIDINT", "IAUC"):
            v, lost = pd.to_numeric(t[c], errors="coerce"), t[c].str.lower().isin(["nan", "null", "none", "na"])
            if c.upper().endswith("ID") and (v[~lost].isna().any() or t[c][~lost].str.fullmatch(r"0\d+").any()):
                t[c] = t[c].mask(lost)
                continue
            if lost.all() or v[~lost].notna().mean() > 0.5:
                if v.dtype.kind == "f" and (v.abs() >= 2 ** 53).any() and t[c][~lost].str.fullmatch(r"[-+]?\d+").any():      # float64 would merge neighbouring ids
                    try:
                        v = pd.array([None if x else int(k) for k, x in zip(t[c], lost)], dtype="Int64")
                    except (ValueError, OverflowError):
                        t[c] = t[c].mask(lost)       # keep IDs outside the signed range as text
                        continue
                t[c] = v
    return t[list(columns)] if columns else t


def salt_covariance(t):
    """(n, 3, 3) covariance of (mB, x1, c) from FITRES columns x0, mBERR, x1ERR, cERR, COV_x1_c, COV_x1_x0, COV_c_x0.

    Warns when the x0 terms are all zero: the public DES-SN5YR Hubble table rounds them away, and fits then dilute.
    Nonpositive x0, negative errors, missing inputs and impossible joint covariances get NaN and a warning.
    Row alignment is preserved. Inspect the release precision before excluding or replacing any row.
    """
    import warnings
    from ._covariance import check_covariance
    x0 = t.x0.to_numpy(float, na_value=np.nan)
    good = np.isfinite(x0) & (x0 > 0)
    f = -2.5 / (np.log(10) * np.where(good, x0, np.nan))
    C = np.zeros((len(t), 3, 3))
    for i, c in enumerate(("mBERR", "x1ERR", "cERR")):
        e = t[c].to_numpy(float, na_value=np.nan)
        good &= e >= 0
        C[:, i, i] = e ** 2
    C[:, 0, 1] = C[:, 1, 0] = f * t.COV_x1_x0.to_numpy(float, na_value=np.nan)
    C[:, 0, 2] = C[:, 2, 0] = f * t.COV_c_x0.to_numpy(float, na_value=np.nan)
    C[:, 1, 2] = C[:, 2, 1] = t.COV_x1_c.to_numpy(float, na_value=np.nan)
    good &= check_covariance(C, return_mask=True)
    if not good.all():
        C[~good] = np.nan
        indices = ", ".join(map(str, np.flatnonzero(~good)[:8]))
        warnings.warn(f"{int((~good).sum())} rows with invalid x0, errors or covariances set to NaN (positions {indices})", stacklevel=2)
    if good.any() and (not np.any(C[good, 0, 1]) or not np.any(C[good, 0, 2])):
        warnings.warn("An x0 covariance column is all zero. Check whether the table rounded it away", stacklevel=2)
    return C


# ------------------------------------------------------------------ ZTF
ZTF_DR2_FLOOR = {"ztfg": .025, "ztfr": .035, "ztfi": .060}


def read_ztf_dr2(path, good_only=True, *, error_floor=None):
    """ZTF SN Ia DR2 light curve (<name>_lc.csv: '#' header, then whitespace columns although it is called csv).

    good_only keeps (flag & 31) == 0, the cut the DR2 fits used.
    The default keeps the released flux_err. For the difference-photometry error model in Rigault et al.
    (2025, Sect. 3, https://arxiv.org/html/2406.02073v2#S3), error_floor="rigault25" adds 2.5%, 3.5%, 6%
    of the observed g, r, i flux in quadrature and keeps flux_err_released. Use once on the original DR2
    forced-photometry files. This additional diagonal scatter is separate from SALT model covariance.
    """
    if error_floor not in (None, "rigault25"):
        raise ValueError("error_floor must be None or 'rigault25'")
    hdr = {}
    with _open(path) as f:
        for line in f:
            if line[0] != "#":
                break
            if ":" in line:
                k, v = line[1:].split(":", 1)
                hdr[k.strip()] = v.strip()
    t = pd.read_csv(path, sep=r"\s+", comment="#")
    flag = pd.to_numeric(t["flag"], errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(flag) & (flag >= 0) & (flag < 2**53) & (flag == np.floor(flag))):
        raise ValueError("ZTF DR2 flag must be a non-negative, exactly representable integer bitmask")
    o = pd.DataFrame({"mjd": t.mjd.astype(float), "band": t["filter"], "flux": t.flux.astype(float), "flux_err": t.flux_err.astype(float), "zp": t.ZP.astype(float), "flag": flag.astype(np.int64)})
    if good_only:
        o = o[(o.flag & 31) == 0].reset_index(drop=True)
    o.attrs.update(rows_read=len(t), rows_kept=len(o))
    if error_floor is not None:
        frac = o.band.astype("string").str.strip().str.lower().map(ZTF_DR2_FLOOR)
        if frac.isna().any():
            raise ValueError(f"unknown ZTF DR2 filter for error_floor: {o.loc[frac.isna(), 'band'].unique().tolist()}")
        o["flux_err_released"] = o.flux_err
        good = (o.flux_err > 0) & np.isfinite(o.flux_err) & np.isfinite(o.flux)
        o.loc[good, "flux_err"] = np.hypot(o.flux_err[good], o.flux[good] * frac[good])
        o.attrs.update(error_floor=error_floor, error_floor_fraction=dict(ZTF_DR2_FLOOR))
    return hdr, o


# 62 is not here: it says that the requested start date was before the survey and was reset, nothing about the epoch (guide, Sect. 9).
# 52, 54 and 55 are not in the guide; an unknown warning is treated as bad.
ZTF_BAD_PROCSTATUS = frozenset({52, 54, 55, 56, 58, 61, 63, 64, 65, 255})
_IPAC_WARNINGS_KEPT = frozenset({57, 59, 60, 62})
_IPAC_CODES = ZTF_BAD_PROCSTATUS | _IPAC_WARNINGS_KEPT | {0}


def _ipac_header(line):
    """The service uses sindex. The example in the IPAC guide starts with index."""
    name, sep, rest = line.partition(",")
    return bool(sep and (name.strip() == "sindex" or
                         (name.strip() == "index" and {"filter", "forcediffimflux"} <= {x.strip() for x in rest.split(",")})))


def read_ztf_forced(path_or_text):
    """IPAC ZTF forced-photometry reply. Returns (requested ra, dec, raw table).

    A short row has ambiguous column alignment. Report its line number before applying any cuts.
    """
    s = _reply_text(path_or_text)
    pos = [float(m.group(1)) if (m := re.search(rf"#\s*Requested input {k}\s*=\s*([-+0-9.eE]+)", s)) else np.nan for k in (r"R\.A\.", r"Dec\.")]
    cols, rows = None, []
    for number, line in enumerate(s.splitlines(), 1):
        line = line.strip()
        if not line or line[0] == "#":
            continue
        if cols is None:
            if _ipac_header(line):
                cols = [c.strip() for c in line.split(",")]
                if not all(cols) or len(set(cols)) != len(cols):
                    raise ValueError(f"empty or duplicate IPAC column on line {number}")
            continue
        r = line.split(None, len(cols) - 1) if cols[-1] == "procstatus" else line.split()
        if len(r) != len(cols):
            raise ValueError(f"IPAC line {number} has {len(r)} fields, expected {len(cols)}")
        rows.append(r)
    if cols is None:
        raise ValueError("no 'sindex' or 'index' header: not an IPAC forced-photometry table")
    t = pd.DataFrame(rows, columns=cols)
    for c in cols:
        if c not in ("filter", "procstatus"):
            t[c] = pd.to_numeric(t[c], errors="coerce")
    return pos[0], pos[1], t


TRUST_BASE = 100          # baseline epochs above which a measured scatter below 1 is believed (its own error is then about 10 %)


def clean_ztf_forced(raw, t_discovery, zp=27.5, base_days=20.0, min_base=10):
    """Quality cuts, baseline subtraction and error rescaling, by field, chip, quadrant and band.

    Follows the ZTF forced-photometry guide: drop bad procstatus codes and poor images, take the median-clipped baseline
    from epochs more than base_days before discovery, scale errors by the PSF-fit chi2 and then by the baseline scatter.
    Groups with fewer than min_base baseline epochs are dropped, not guessed.  Returns (flux table, report).

    Two steps differ from the guide.  Fluxes are brought to one zero point BEFORE the baseline is taken: light in the
    reference image is constant in physical flux, not in detector units (SYNTHETIC, 19 mag in the reference, 17.5 mag peak:
    0.03 % bias against 5 % when the supernova's epochs have zero points .2 mag lower than the baseline's).  And the scatter
    factor may lower the errors only with TRUST_BASE or more baseline epochs, since from ten epochs it is .25-1.2 for perfect errors.
    flux_err includes the error of the subtracted baseline. That part is common to all epochs of a group (baseline_err,
    report: base_err, in flux at zp). Keep group, baseline_err and flux_err_independent for fit_salt and nightly.
    SYNTHETIC curves with perfect errors: rms pull .97-1.03 for 10 to 300 baseline epochs.
    report['groups']: n, n_base (before clipping), n_base_used (after clipping), used, few_baseline (fewer than 30), k_chi2, k_scatter (applied),
    k_measured, base_err, baseline_over_err; report['lost_codes']: rows lost by procstatus code.
    lost_invalid includes lost_invalid_status (missing, unknown or malformed status).
    unknown_codes counts unrecognised codes. kept_warnings counts the retained warnings (57, 59,
    60, 62) on output epochs. Inspect 59 and 60 in particular before using the quoted errors.
    assumed_exptime counts otherwise acceptable rows where a missing exposure time is taken as 30 s."""
    if min_base < 1:
        raise ValueError("min_base must be at least one for baseline subtraction")
    if not np.isfinite([t_discovery, zp, base_days]).all() or base_days < 0:
        raise ValueError("need finite t_discovery, zp and non-negative base_days")
    d = raw.copy()
    d["band"] = d["filter"].map({"ZTF_g": "ztfg", "ZTF_r": "ztfr", "ZTF_i": "ztfi"})

    def codes(value):
        parts = [part.strip() for part in str(value).split(",")]
        if not all(re.fullmatch(r"\d+(?:\.0+)?", part) for part in parts):
            return set()
        return {int(part.split(".")[0]) for part in parts}

    code = d.procstatus.map(codes)
    present = set().union(*code)
    known = code.map(lambda s: bool(s) and s <= _IPAC_CODES).astype(bool)
    bad = code.map(lambda s: bool(s & ZTF_BAD_PROCSTATUS)).astype(bool)
    ids = d[["field", "ccdid", "qid"]].to_numpy(float, na_value=np.nan)
    exposure = d.exptime.fillna(30.0)
    # A sentinel zero point can overflow the conversion even for finite fluxes and errors.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        scale = 10 ** (-0.4 * (d.zpdiff.to_numpy(float, na_value=np.nan) - zp))
        scaled_flux = scale * d.forcediffimflux.to_numpy(float, na_value=np.nan)
        weight = 1 / (scale * d.forcediffimfluxunc.to_numpy(float, na_value=np.nan)) ** 2
    valid = (known & d.band.notna() & np.isfinite(ids).all(axis=1) & (ids == np.floor(ids)).all(axis=1)
             & np.isfinite(d.forcediffimflux) & np.isfinite(d.forcediffimfluxunc) & (d.forcediffimflux > -99998)
             & (d.forcediffimfluxunc > 0) & np.isfinite(scaled_flux) & np.isfinite(weight) & (weight > 0)
             & np.isfinite(d.jd) & (d.jd > 0) & np.isfinite(exposure) & (exposure > 0)).fillna(False)
    qual = (d.infobitssci.between(0, 33554432, inclusive="left") & d.scisigpix.between(0, 25)
            & d.sciinpseeing.between(0, 4.0)).fillna(False)
    rep = dict(rows=len(d), lost_procstatus=int(bad.sum()), lost_invalid=int((~bad & ~valid).sum()), lost_quality=int((~bad & valid & ~qual).sum()),
               lost_invalid_status=int((~known & ~bad).sum()), assumed_exptime=int((~bad & valid & qual & d.exptime.isna()).sum()),
               unknown_codes={k: int(code.map(lambda s: k in s).sum()) for k in sorted(present - _IPAC_CODES)},
               lost_codes={k: int(code.map(lambda s: k in s).sum()) for k in sorted(present & ZTF_BAD_PROCSTATUS)}, groups=[])
    d["_zp_scale"] = scale
    d["_codes"] = code
    d = d[~bad & valid & qual].copy()
    d["mjd"] = d.jd - 2400000.5 + d.exptime.fillna(30.0) / 2 / 86400.0
    d["group"] = [f"{int(a)}_{int(b)}_{int(c)}_{e}" for a, b, c, e in zip(d.field, d.ccdid, d.qid, d.band)]
    out = []
    for g, x in d.groupby("group"):
        isb = (x.mjd < t_discovery - base_days).to_numpy()
        r = dict(group=g, n=len(x), n_base=int(isb.sum()), n_base_used=0, used=bool(isb.sum() >= min_base), few_baseline=bool(isb.sum() < 30))
        rep["groups"].append(r)
        if not r["used"]:
            continue
        s = x["_zp_scale"].to_numpy(float)
        f, e, chi = (x[c].to_numpy(float) for c in ("forcediffimflux", "forcediffimfluxunc", "forcediffimchisq"))
        m = float(np.median(chi[np.isfinite(chi)])) if np.isfinite(chi).any() else 1.0
        k1 = np.sqrt(m) if m > 0 else 1.0
        f, e = f * s, e * k1 * s
        fb, eb, keep = f[isb], e[isb], np.ones(int(isb.sum()), bool)
        for _ in range(10):
            med = np.median(fb[keep])
            sd = 1.4826 * np.median(np.abs(fb[keep] - med)) or np.median(eb)
            new = np.abs(fb - med) <= 3 * sd
            if new.sum() < max(5, len(fb) // 2) or np.array_equal(new, keep):
                break
            keep = new
        r["n_base_used"] = int(keep.sum())
        w = 1 / eb[keep] ** 2
        base = (w * fb[keep]).sum() / w.sum()
        lo, hi = np.percentile((fb[keep] - base) / eb[keep], [16, 84])
        k = 0.5 * (hi - lo) if hi > lo else 1.0
        k2 = k if k > 1 or keep.sum() >= TRUST_BASE else 1.0
        eb0 = k2 / np.sqrt(w.sum())
        out.append(pd.DataFrame({"mjd": x.mjd, "band": x.band, "flux": f - base, "flux_err": np.hypot(e * k2, eb0), "zp": zp,
                                 "group": g, "is_baseline": isb, "flux_err_independent": e * k2, "baseline_err": eb0}))
        r.update(k_chi2=float(k1), k_scatter=float(k2), k_measured=float(k), base_err=float(eb0), baseline_over_err=float(base / np.median(e)))
    if out:
        t = pd.concat(out).sort_values("mjd", kind="stable").reset_index(drop=True)
    else:
        columns = ["mjd", "band", "flux", "flux_err", "zp", "group", "is_baseline", "flux_err_independent", "baseline_err"]
        t = pd.DataFrame(columns=columns).astype({"is_baseline": bool})
    rep["kept"] = len(t)
    used = d.loc[d.group.isin({g["group"] for g in rep["groups"] if g["used"]}), "_codes"]
    rep["kept_warnings"] = {k: int(used.map(lambda s: k in s).sum()) for k in sorted(set().union(*used) & _IPAC_WARNINGS_KEPT)}
    return t, rep


# ------------------------------------------------------------------ ATLAS
def read_atlas_forced(path_or_text, good_only=True):
    """ATLAS forced-photometry server reply (uJy) to the common table, zp 23.9 (so flux is in uJy).

    good_only applies these cuts: err = 0, PSF axes 0-5 pixels, 5-sigma limit and sky at least 17, flux not exactly 0.
    Zero-level steps at the template changes (MJD 58417 and 58882) are NOT removed here: subtract a baseline on each side.
    """
    s = _reply_text(path_or_text)
    t = pd.read_csv(io.StringIO(s.replace("###", "", 1)), sep=r"\s+")
    n = len(t)
    if good_only:
        finite = np.isfinite(t[["MJD", "uJy", "duJy"]]).all(axis=1)
        t = t[finite & t.F.isin(["c", "o"]) & (t.duJy > 0) & (t.uJy != 0) & t["maj"].between(0, 5)
              & t["min"].between(0, 5) & (t.mag5sig >= 17) & (t.Sky >= 17) & (t.err == 0)]
    o = pd.DataFrame({"mjd": t.MJD.astype(float), "band": "atlas" + t.F.astype(str), "flux": t.uJy.astype(float), "flux_err": t.duJy.astype(float), "zp": 23.9}).reset_index(drop=True)
    o.attrs["rows_read"], o.attrs["rows_kept"] = n, len(o)
    return o


# ------------------------------------------------------------------ Rubin
NJY_ZP = 31.4             # AB zero point of fluxes in nJy
_LSST_FLAGS = ("centroid_flag", "isDipole", *(f"pixelFlags_{k}" for k in ("bad", "edge", "offimage", "crCenter", "saturatedCenter", "nodataCenter", "suspectCenter")))
_LSST_TEMPLATE = {"templatemjdmin": "template_mjd_min", "templatemjdmean": "template_mjd_mean", "templatemjdmax": "template_mjd_max"}
# dp2.lsst.io, known issues, 'Absolute calibration: AB offsets' (read 2026-12-24): m_obs - m_AB from one standard star, C26202
DP2_AB_OFFSET = {"lsstu": 0.071, "lsstg": 0.023, "lsstr": 0.001, "lssti": -0.011, "lsstz": -0.001, "lssty": -0.002}


def _exact_ids(v, what):
    """Ids as text.  Rubin's have 18 digits; a float holds 15 to 17 of them, so a rounded column is refused."""
    v = pd.Series(v)
    if v.dtype.kind == "f" or v.map(lambda x: isinstance(x, (float, np.floating))).any():
        x = pd.to_numeric(v, errors="coerce")
        if (x.abs() >= 2 ** 53).any():
            raise ValueError(f"{what} was read as a float and its last digits are lost: read it as text or integer")
        return x.map(lambda q: "" if not np.isfinite(q) else str(int(q)))
    return v.map(lambda q: "" if q is None or q is pd.NA else re.sub(r"\.0$", "", str(q).strip()))


def _lsst_table(rows):
    """A table with the official column names in lower case: Fink's 'r:' is taken off and its own 'f:' columns are left out."""
    t = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, dtype=object)       # object: a missing entry must not turn ids into floats
    names = {c: re.sub(r"^r:", "", str(c)).strip().lower() for c in t if not str(c).startswith(("f:", "b:"))}
    return t[list(names)].rename(columns=names).reset_index(drop=True)


def _lsst_open(path):
    name = str(path).lower().removesuffix(".gz")
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith((".json", ".avro")):
        if name.endswith(".avro"):
            raise ValueError("decode the alert packets first, e.g. list(fastavro.reader(open(path, 'rb'))), and pass the list")
        with _open(path) as f:
            return json.load(f)
    head = pd.read_csv(path, nrows=0, comment="#").columns
    return pd.read_csv(path, comment="#", dtype={c: str for c in head if re.search(r"(id|^visit|:visit|\bband)$", str(c), re.I)})


def _lsst_split(source):
    """(detections, forced photometry, alerts) as tables with lower-case names, None where the source has none.  alerts: the source is a packet or a
    broker's reply, so its psfFlux is a difference; a table alone has to show that by its columns."""
    if isinstance(source, dict) and "diaSource" in source:
        source = [source]
    if isinstance(source, dict):
        got = [source.get(k) for k in ("detections", "forced_photometry")]
        if all(g is None for g in got) and source:
            raise ValueError("not a Rubin light curve: expected an alert packet, or a reply with detections and forced_photometry")
        return *(None if g is None else _lsst_table(g) for g in got), True
    if not isinstance(source, pd.DataFrame):
        source = list(source)
        if source and all(isinstance(a, dict) and "diaSource" in a for a in source):            # packets repeat the history of the object
            det = {r["diaSourceId"]: r for a in source for r in [*(a.get("prvDiaSources") or []), a["diaSource"]]}
            forced = {r["diaForcedSourceId"]: r for a in source for r in a.get("prvDiaForcedSources") or []}
            return _lsst_table(list(det.values())), _lsst_table(list(forced.values())), True
    t = _lsst_table(source)
    if "psfdiffflux" in t or not {"diasourceid", "reliability", "isdipole", "psfflux_flag"} & set(t):
        return None, t, False
    return t, None, False


def read_lsst(source, visits=None, *, obj=None, min_reliability=0.3):
    """Rubin photometry of one supernova -> (flux table: mjd, band 'lsstg' ..., flux and flux_err in nJy, zp 31.4 AB, visit, kind; report).

    source: a decoded alert packet or a list of them (schema 11: diaSource, prvDiaSources, prvDiaForcedSources); a broker reply, either a
    dict with detections and forced_photometry (ALeRCE; two Fink tables can be put into the same dict) or a list of rows (Fink, with or
    without 'r:'); a DataFrame; or a csv, json or parquet file (parquet needs pyarrow).  Tables may be DiaSource, DiaForcedSource,
    ForcedSource or ForcedSourceOnDiaObject of the alert database, DP1 or DP2.
    visits: the Visit table (visit and expMidptMJD), or its file: the forced tables of DP1 and DP2 carry no time.
    obj: the object id, or several when Rubin split one supernova, if the table holds more than these.

    The flux is always that on the DIFFERENCE image.  The same name means two things: psfFlux is the difference in alerts and in DiaSource,
    and the flux on the image itself, host galaxy included, in ForcedSource, where the difference is psfDiffFlux.  A table that shows only
    the flux on the image is refused: a SALT fit of it can look sound while mB is wrong by 0.1 mag.
    mjd is TAI, as Rubin gives it, 37 s later than UTC (Time(mjd, format='mjd', scale='tai') in astropy).  No correction for the Milky
    Way or for the zero point is applied (dp2_ab for DP2).  Ids stay exact, as text.
    One row per visit and band: the forced flux where there is one, because it does not depend on a detection, else the detection (the first
    visits have no forced flux).  Dates of the reference image (template_mjd_min, _mean, _max) come from the detection of the visit.
    Dropped, and counted in the report under the word in brackets:
      visits whose detection has a bad flag (no usable PSF flux, or a bad, saturated, cosmic-ray, edge or empty centre pixel), is a dipole or was
        withdrawn [flag], or has a reliability below min_reliability [reliability]; forced fluxes with a bad flag of their own [flag];
      forced fluxes of exactly zero [no_difference]: Rubin sends 0 with a normal error where it has no difference image in that band yet, while
        the flux on the image itself is bright.  Read as a measurement, they push the colour of a SALT fit to its limit;
      forced fluxes without a detection in their visit that lie below -5 sigma, when detections are given and none is negative (the pipeline
        finds sources of either sign at 5 sigma), or more than 10 sigma and 30 % from the other visits of the same night and band [failed];
      rows without a flux, a positive error, a band ugrizy or a time [invalid], and visits missing in the Visit table [no_time].
    merged counts the rows that repeat a visit another row stands for; mixed_instruments (kept) those whose reference image is another camera's.
    In 81 light curves of public supernovae (2026-12-24, 5,988 forced fluxes) 29 were zero, in 5 objects, and some read zero or minus the flux
    of the visit half a minute earlier."""
    if isinstance(source, (str, Path)):
        source = _lsst_open(source)
    det, forced, alerts = _lsst_split(source)
    rep = dict(detections=0 if det is None else len(det), forced=0 if forced is None else len(forced), dropped_flag=0, dropped_reliability=0,
               dropped_no_difference=0, dropped_failed=0, dropped_invalid=0, dropped_no_time=0, merged=0, mixed_instruments=0, kept=0, flux_column="", time_column="", time_scale="tai")
    if visits is not None:
        visits = _lsst_table(_lsst_open(visits) if isinstance(visits, (str, Path)) else visits)
        i = next((c for c in ("visit", "visitid") if c in visits), None)
        if i is None or "expmidptmjd" not in visits:
            raise ValueError("the Visit table needs the columns visit and expMidptMJD")
        visits = pd.Series(pd.to_numeric(visits.expmidptmjd, errors="coerce").to_numpy(float), index=_exact_ids(visits[i], "visit").to_numpy())
        visits = visits[~visits.index.duplicated()]
    want = None if obj is None else {str(o) for o in np.atleast_1d(np.asarray(obj, object))}
    parts, columns, times = {}, set(), set()
    for kind, t in (("detection", det), ("forced", forced)):
        if t is None or not len(t):
            continue
        flux = "psfdiffflux" if "psfdiffflux" in t else "psfflux"
        if not {flux, flux + "err", "band"} <= set(t):
            raise ValueError("not a Rubin light curve: it needs band and psfDiffFlux with psfDiffFluxErr, or psfFlux with psfFluxErr of a difference image"
                             + (". scienceFlux is the flux on the image itself, with the host galaxy in it" if "scienceflux" in t else ""))
        if flux == "psfflux" and not alerts and not {"scienceflux", "diasourceid", "diaforcedsourceid", "midpointmjdtai"} & set(t):
            raise ValueError("Rubin table with psfFlux only: in ForcedSource that is the flux on the image itself, with the host's light in it. "
                             "Give psfDiffFlux and psfDiffFluxErr, or rename the columns to flux and flux_err if it is a difference")
        ids = next((c for c in ("diaobjectid", "objectid", "oid") if c in t), None)
        if ids:
            name = _exact_ids(t[ids], ids)
            if want is not None:
                t, name = t[name.isin(want)], name[name.isin(want)]
            if want is None and name.nunique() > 1:
                raise ValueError(f"Rubin table with {name.nunique()} objects: give one supernova's rows, or its id as obj")
        elif want is not None:
            raise ValueError("obj is given but the table has no object id")
        band = t.band.astype(str).str.strip()
        if "band_map" in t and len(t):                         # ALeRCE numbers the bands
            band = band.map(lambda b, names={str(k): v for k, v in (t.band_map.iloc[0] or {}).items()}: names.get(b, b))
        band = band.str.lower().str.removeprefix("lsst")
        x = pd.DataFrame(dict(band=band, flux=pd.to_numeric(t[flux], errors="coerce").astype(float), flux_err=pd.to_numeric(t[flux + "err"], errors="coerce").astype(float), kind=kind))
        x["visit"] = _exact_ids(t["visit"], "visit") if "visit" in t else ""
        clock = next((c for c in ("midpointmjdtai", "expmidptmjd", "mjd", "obsstartmjd") if c in t), None)
        if clock:
            x["mjd"] = pd.to_numeric(t[clock], errors="coerce").astype(float)
            if clock == "obsstartmjd":
                x["mjd"] += (pd.to_numeric(t["exptime"], errors="coerce").astype(float) if "exptime" in t else 30.0) / 2 / 86400
        elif visits is not None and "visit" in t:
            clock, x["mjd"] = "expmidptmjd of visits", x.visit.map(visits).astype(float)
            rep["dropped_no_time"] += int(x.mjd.isna().sum())
            t, x = t[x.mjd.notna()], x[x.mjd.notna()]
        else:
            raise ValueError("Rubin table without a time: give the Visit table as visits=, or join its expMidptMJD, or midpointMjdTai")
        columns.add(flux)
        times.add(clock)

        def true(*names, t=t):
            y = np.zeros(len(t), bool)
            for c in map(str.lower, names):
                if c in t:
                    y |= t[c].map(lambda v: str(v).strip().lower() in ("1", "1.0", "true", "t")).to_numpy(bool)
            return y
        own = ("psfDiffFlux_flag", "invalidPsfFlag", "diff_PixelFlags_nodataCenter") if flux == "psfdiffflux" else ("psfFlux_flag", "psfFlux_flag_edge", "psfFlux_flag_noGoodPixels")
        x["flagged"] = true(*own, *_LSST_FLAGS)
        rep["mixed_instruments"] += int(true("mixedInstruments").sum())
        if "timewithdrawnmjdtai" in t:
            x["flagged"] |= pd.to_numeric(t.timewithdrawnmjdtai, errors="coerce").notna().to_numpy(bool)
        r = pd.to_numeric(t["reliability"], errors="coerce").astype(float) if "reliability" in t else pd.Series(np.nan, index=t.index)
        x["unreliable"] = (r < min_reliability).to_numpy(bool)
        for a, c in _LSST_TEMPLATE.items():
            if a in t:
                x[c] = pd.to_numeric(t[a], errors="coerce").astype(float)
        parts[kind] = x
    out = ["mjd", "band", "flux", "flux_err", "zp", "visit", "kind"]
    if want is not None and not any(len(x) for x in parts.values()):
        raise ValueError(f"object {', '.join(sorted(want))} is not in the table")
    if not parts:
        return pd.DataFrame(columns=out), rep
    rep.update(flux_column=" and ".join({"psfflux": "psfFlux", "psfdiffflux": "psfDiffFlux"}[c] for c in sorted(columns)), time_column=" and ".join(sorted(times)))
    by_visit = all((x.visit != "").all() for x in parts.values())
    for x in parts.values():                                   # Fink's detections do not name the visit: its time does
        x["key"] = (x.visit if by_visit else x.mjd.round(6).astype(str)) + x.band
    det, forced = parts.get("detection"), parts.get("forced")
    bad, seen, negative = set(), set(), True
    if det is not None:
        rep.update(dropped_flag=int(det.flagged.sum()), dropped_reliability=int((det.unreliable & ~det.flagged).sum()))
        spoilt = det.flagged | det.unreliable
        bad, seen, negative = set(det.key[spoilt]), set(det.key), bool((det.flux[~spoilt] < 0).any())
    t = pd.concat([x for x in (forced, det) if x is not None], ignore_index=True)
    t = t[~t.key.isin(bad)]
    invalid = ~(np.isfinite(t[["flux", "flux_err", "mjd"]]).all(axis=1) & (t.flux_err > 0) & t.band.isin(list("ugrizy")))
    rep["dropped_invalid"] = int(invalid.sum())
    t = t[~invalid]
    rep["merged"] = int(t.key.duplicated().sum())
    t = t[~t.key.duplicated()].copy()                          # forced fluxes come first
    if det is not None:
        for c in [c for c in _LSST_TEMPLATE.values() if c in det]:
            t[c] = t.key.map(det.drop_duplicates("key").set_index("key")[c])
    is_forced, unseen = t.kind == "forced", ~t.key.isin(seen)
    why = pd.Series("", index=t.index)
    why[is_forced & unseen & (t.flux < -5 * t.flux_err) & (not negative)] = "failed"
    why[is_forced & (t.flux == 0)] = "no_difference"
    why[is_forced & t.flagged] = "flag"
    for k in ("failed", "no_difference", "flag"):
        rep["dropped_" + k] += int((why == k).sum())
    t, unseen = t[why == ""].reset_index(drop=True), unseen[why == ""].to_numpy(bool)
    keep = np.ones(len(t), bool)
    for x in t.groupby([t.band, np.floor(t.mjd - 0.7)]).indices.values():        # a night in Chile runs from about .95 to .45 of the UTC day: break at .7
        new = unseen[x]
        if len(x) < 2 or not new.any():
            continue
        f, e = t.flux.to_numpy(float)[x], t.flux_err.to_numpy(float)[x]
        ref = np.median(f) if len(x) > 2 else f[~new][0] if new.sum() == 1 else None
        if ref is not None:                                    # of two visits without any detection nobody can say which one failed
            keep[x[new & (np.abs(f - ref) > 10 * np.hypot(e, np.median(e))) & (np.abs(f - ref) > 0.3 * abs(ref))]] = False
    rep.update(dropped_failed=rep["dropped_failed"] + int((~keep).sum()), kept=int(keep.sum()))
    t = t[keep].assign(zp=NJY_ZP, band=lambda q: "lsst" + q.band).sort_values("mjd", kind="stable").reset_index(drop=True)
    return t[out + [c for c in _LSST_TEMPLATE.values() if c in t]], rep


def dp2_ab(t):
    """DP2 photometry (nJy, zp 31.4) on the AB system: a copy of the flux table with the zero point of each band lowered by DP2_AB_OFFSET.

    The magnitudes of DP2 differ from AB by .071 (u), .023 (g) and up to .011 mag (rizy).  Left in, they make a false distance trend of
    0.035 mag between z = 0.05 and 0.8 in SYNTHETIC griz fits.  They hold for DP2 only: DP1 was corrected and DR1 will be, and for
    alerts nothing is stated.  A table whose zero points are not 31.4 is refused, so the offsets cannot be applied twice."""
    off = t.band.astype(str).str.lower().map(DP2_AB_OFFSET)
    if off.isna().any():
        raise ValueError(f"no DP2 offset for {sorted(t.band[off.isna()].astype(str).unique())}")
    if (t.zp.astype(float) != NJY_ZP).any() or magnitude_systems(t).ne("ab").any():
        raise ValueError("dp2_ab needs DP2 fluxes in nJy (zp 31.4, AB). Were the offsets applied before?")
    return t.assign(zp=t.zp.astype(float) - off)


def night_labels(mjd, gap=0.5):
    """One integer per epoch: visits up to gap days after the first visit of a night share its label.  Counted from the FIRST visit, so an
    unbroken series (four ATLAS sites, a space telescope) is cut into pieces of gap days and not taken for one long night."""
    x = np.asarray(mjd, float)
    out, k, first = np.zeros(len(x), int), -1, -np.inf
    for i in np.argsort(x, kind="stable"):
        if not x[i] - first <= gap:
            k, first = k + 1, x[i]
        out[i] = k
    return out


def _night_groups(t, gap, keys, *, for_fit):
    """One night clock per filter, shared by all its detectors, calibrations and baseline groups."""
    time, label = t.mjd.to_numpy(float), np.empty(len(t), int)
    for rows in t.groupby(t.band.map(_filter_of), observed=True, sort=False).indices.values():
        i = rows[np.argsort(time[rows], kind="stable")] if for_fit else rows
        dates = time[i]
        night = night_labels(dates, gap)
        if for_fit:
            # SALT assigns model errors from the dates it receives. If the last visit of a night is close
            # to the next night, keep its first visit separate so the weighted date cannot join the nights.
            starts = np.r_[0, np.flatnonzero(np.diff(night)) + 1]
            close = dates[starts[1:]] - dates[starts[1:] - 1] <= gap
            first = starts[:-1][close]
            night[first] = -1 - night[first]
        label[i] = night
    return t.groupby(["band", "zp", "zpsys", *keys, label], observed=True).ngroup().to_numpy(int)


def _night_weights(t, keys):
    """Use independent errors for averaging and scatter. A common baseline error does not average down."""
    error = t.get("flux_err_independent", t.flux_err) if keys else t.flux_err
    return 1 / error.to_numpy(float) ** 2


def _night_means(t, group, keys, scatter):
    """Reduce visits in batches. Compute scatter about the mean to avoid cancellation."""
    _, first = np.unique(group, return_index=True)
    w = _night_weights(t, keys)
    n, weight = np.bincount(group), np.bincount(group, w)

    def mean(x):
        return np.bincount(group, w * x) / weight

    flux, time = t.flux.to_numpy(float), t.mjd.to_numpy(float)
    m = mean(flux)
    chi = np.bincount(group, w * (flux - m[group]) ** 2) / np.maximum(n - 1, 1) if scatter else 1.
    e = np.sqrt(np.maximum(chi, 1.) / weight)
    base = mean(t.baseline_err.to_numpy(float)) if keys else 0.
    date = time[first] + mean(time - time[first[group]])
    out = pd.DataFrame(dict(mjd=date, band=t.band.to_numpy()[first], flux=m, flux_err=np.hypot(e, base),
                            zp=t.zp.to_numpy()[first], n=n, zpsys=t.zpsys.to_numpy()[first]))
    if keys:
        for key in keys:
            out[key] = t[key].to_numpy()[first]
        out["flux_err_independent"], out["baseline_err"] = e, base
    return out.sort_values("mjd").reset_index(drop=True)


def nightly(t, gap=0.5, scatter=True):
    """Inverse-variance means of visits. Define nights (night_labels) per filter, then keep each detector, zero point and magnitude
    system separate. The error is the larger of formal and scatter-based, even for pairs. Where the errors of the visits are
    right that is 1.2 times too large (rms) for 2 or 3 visits.
    scatter=False gives the formal error.
    Baseline epochs and rows good_rows drops are counted in .attrs['rows_dropped']. When a shared baseline error is
    given, keep groups separate, weight by independent errors and propagate the common term once per group."""
    t, lost, keys = _fit_rows(t)
    has_system = "zpsys" in t or "magsys" in t
    t["zpsys"] = magnitude_systems(t)
    o = _night_means(t, _night_groups(t, gap, keys, for_fit=False), keys, scatter)
    if not has_system:
        del o["zpsys"]
    o.attrs["rows_dropped"] = lost
    return o


# ------------------------------------------------------------------ passbands
# effective wavelength (A) of sncosmo's lsstu ... lssty: the curves changed under the same names in sncosmo 2.13.2
_LSST_WAVE = {"LSST v1.1 (2016)": (3670.7, 4826.9, 6223.2, 7546.0, 8690.9, 9710.3), "LSST v1.9": (3710.1, 4805.8, 6221.5, 7559.2, 8680.6, 9756.5)}
_LSST_URL = "https://raw.githubusercontent.com/lsst/throughputs/v1.9.2/baseline/total_{}.dat"
_ROMAN_URL = ("https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/v1.6/roman_technical_information/data/"
              "WideFieldInstrument/Imaging/EffectiveAreas/Roman_effarea_v8_SCA{:02d}_20240301.ecsv")


def passband_versions(bands):
    """{band: which curve sncosmo holds under that name} for LSST and Roman bands; other names are left out.  LSST curves are told by their
    effective wavelength, not by the version of sncosmo, because a user can register his own under the same name."""
    import sncosmo
    out = {}
    for b in map(str, bands):
        low = b.lower()
        if m := re.fullmatch(r"lsst([ugrizy])", low):
            w = sncosmo.get_bandpass(b).wave_eff
            out[b] = next((k for k, v in _LSST_WAVE.items() if abs(v["ugrizy".index(m[1])] - w) < 0.5), f"LSST, unknown curve ({w:.0f} A)")
        elif low.startswith("lsst1.9.2::"):
            out[b] = "LSST v1.9.2"
        elif re.fullmatch(r"f(062|087|106|129|158|184|213|146)", low):
            out[b] = "Roman, sncosmo's one curve for all detectors (2020)"
        elif low.startswith("roman::f"):
            out[b] = "Roman, effective area v8 (2024-03-01) of the detector"
    return out


@lru_cache(maxsize=None)
def _warn_once(text):
    """One warning per process and text: a run of 100,000 fits should not repeat it."""
    import warnings
    warnings.warn(text, stacklevel=3)


def _curve(url, head):
    """A public passband file through the cache of query, as text."""
    from . import query
    return query.fetch(url, None, lambda b: "" if head in b[:3000] and len(b) > 50_000 else "not a passband table", timeout=60, suffix="dat").decode()


def lsst_bands():
    """Register the official LSST curves v1.9.2 with sncosmo as 'lsst1.9.2::u' ... and return {'lsstu': 'lsst1.9.2::u', ...} for band_map.

    Total throughput at airmass 1.2 (github.com/lsst/throughputs, baseline), cut below 0.1 % of the peak as sncosmo 2.13.2 does, which holds
    the same curves.  They are downloaded once and kept in the cache; they are not part of this package because they carry no licence."""
    import sncosmo
    out = {}
    for b in "ugrizy":
        w, y = np.loadtxt(io.StringIO(_curve(_LSST_URL.format(b), b"Throughput")), unpack=True)
        out["lsst" + b] = name = f"lsst1.9.2::{b}"
        sncosmo.register(sncosmo.Bandpass(w * 10, y, name=name, trim_level=0.001), name=name, force=True)
    return out


def roman_bands(detectors=range(1, 19)):
    """Register one Roman curve per filter and detector with sncosmo and return {('f158', 9): 'roman::f158::sca09', ...}.

    sncosmo's f062 ... f213 are one curve per filter from 2020.  The detectors differ by up to 80 A, and one curve for all moves distances by
    up to 0.03 mag.  For a flux table with a column detector: t["band"] = [names[b, s] for b, s in zip(t.band, t.detector)].  In fit_salt the
    detectors of one filter count as one band and share its model error.
    Source: effective areas v8 of 2024-03-01, roman-technical-information v1.6 (CC0 1.0), 0.3 MB per detector, downloaded once and cached."""
    import sncosmo
    out = {}
    for s in detectors:
        t = pd.read_csv(io.StringIO(_curve(_ROMAN_URL.format(int(s)), b"Effective area")), comment="#", skipinitialspace=True)      # astropy cannot parse the header
        for f in ("F062", "F087", "F106", "F129", "F158", "F184", "F213", "F146"):
            out[f.lower(), int(s)] = name = f"roman::{f.lower()}::sca{int(s):02d}"
            sncosmo.register(sncosmo.Bandpass(t.Wave.to_numpy(float) * 1e4, t[f].to_numpy(float), name=name, trim_level=0.001), name=name, force=True)
    return out


# ------------------------------------------------------------------ SALT
SALT_BOUNDS = {"x1": (-5.0, 5.0), "c": (-1.0, 2.0)}
SALT_STEPS = (2.0, np.inf, 1.0, 0.2)     # longest step in t0, x0, x1, c within a fit: with (5, 3, 0.5) curves of the rise alone jumped past the nearest solution
T0_REACH = 5.0            # days the maximum may move in one pass of the fit: with 15 some fits ran off to phases where the model is vague
USUAL = {"x1": 3.0, "c": 0.3}         # nearly every SN Ia is inside; the first points of a late curve, taken for the maximum, give a red or odd one
POOR_FIT = (-7.0, 3.0)    # log10 of the chi2 probability (ZTF DR2's cut) and chi2 per degree of freedom: with 150 points, errors 30 % too small alone fail the first


@lru_cache(maxsize=None)
def _repaired_salt3(base):
    """sncosmo's SALT3 class with its model error repaired where the interpolated variance of the surface is negative.

    The variance tables are positive, but their bicubic interpolation undershoots zero beside a jump. sncosmo (2.12 and 2.13) then
    writes 1e-4, a relative variance, into a number in squared flux units (1e-29): the point gets an error 1e12 times its flux, and
    the inverse covariance loses every other point (chi2 = 0, any parameters). Here such a point takes the variance linearly
    interpolated between the two neighbouring days of the table, and at least 1 per cent of the flux. All others are unchanged.
    The flux is integrated here, so the result does not depend on what sncosmo itself writes at such a point, today or once repaired."""
    from sncosmo.models import MODEL_BANDFLUX_SPACING, integration_grid

    class SALT3Source(base):
        def _bandflux_rvar_single(self, band, phase):
            relative = np.array(super()._bandflux_rvar_single(band, phase), float)
            x1, phase = self._parameters[1], np.asarray(phase, float)

            def variance(p):
                v00, v11, v01 = (self._model[k](p, band.wave_eff)[:, 0] for k in ("LCRV00", "LCRV11", "LCRV01"))
                return v00 + 2 * x1 * v01 + x1 * x1 * v11
            bad = variance(phase) < 0
            if bad.any():
                wave = integration_grid(band.minwave(), band.maxwave(), MODEL_BANDFLUX_SPACING)[0]
                weight = band(wave) * wave
                flux = (self._model["M0"](phase, wave) + x1 * self._model["M1"](phase, wave)) @ weight / weight.sum()
                bad &= flux > 0                                            # sncosmo marks the others with 10000
                day = np.floor(phase[bad])
                w = phase[bad] - day
                v = (1 - w) * np.clip(variance(day), 0, None) + w * np.clip(variance(np.minimum(day + 1, self.maxphase())), 0, None)
                relative[bad] = np.maximum(v / flux[bad] ** 2, 1e-4)
            return relative
    return SALT3Source


@lru_cache(maxsize=None)
def _salt3_folder(folder, stamp):
    """The SALT3 surface in a folder as SALTShaker and SNANA write it, plain or .gz.  stamp: names and dates of its files, so that a changed surface is read again."""
    import sncosmo
    folder = Path(folder)
    names = [f"salt3_{k}.dat" for k in ("template_0", "template_1", "color_correction", "color_dispersion", "lc_variance_0", "lc_variance_1", "lc_covariance_01")]
    lost = [n for n in names if not ((folder / n).is_file() or (folder / f"{n}.gz").is_file())]
    if lost:
        raise ValueError(f"no complete SALT3 surface in {folder}: {', '.join(lost)} not found")
    with tempfile.TemporaryDirectory() as plain:
        for n in names:
            data = (folder / n).read_bytes() if (folder / n).is_file() else gzip.decompress((folder / f"{n}.gz").read_bytes())
            (Path(plain) / n).write_bytes(data)
        return sncosmo.SALT3Source(modeldir=plain, name=str(folder), version="folder")


def _salt_source(model, version=None):
    """sncosmo source of a SALT model or of a folder with a SALT3 surface; SALT3 surfaces get the repaired model error."""
    import sncosmo
    if isinstance(model, Path) or isinstance(model, str) and "/" in model:          # a folder called salt3 never hides the model of that name
        folder = Path(model).expanduser().resolve()
        model = _salt3_folder(str(folder), tuple(sorted((f.name, f.stat().st_mtime_ns) for f in folder.glob("salt3_*"))))
    s = sncosmo.get_source(model, version=version)
    if type(s) is getattr(sncosmo.models, "SALT3Source", None):
        s = copy.copy(s)
        s.__class__ = _repaired_salt3(type(s))
    return s


@lru_cache(maxsize=4096)
def _filter_of(band):
    """'roman::f158::sca01' and 'roman::f158::sca09' are one filter seen by two detectors."""
    return re.sub(r"::sca\d+$", "", str(getattr(band, "name", band)))


_SURFACES = {}


def _surface(source):
    """The tables of a sncosmo SALT source for _saltcore, made once per surface."""
    from . import _saltcore
    model = source._model
    if id(model) not in _SURFACES:
        if len(_SURFACES) > 7:
            _SURFACES.clear()
        table = {k: v.__getnewargs__() for k, v in model.items()}
        _SURFACES[id(model)] = model, _saltcore.Surface(*(table[k] for k in ("M0", "M1", "LCRV00", "LCRV11", "LCRV01")), table.get("errscale"), source._colorlaw, source._colordisp)
    return _SURFACES[id(model)][1]


@lru_cache(maxsize=None)
def _salt_model_class():
    """sncosmo.Model of a SALT surface whose band fluxes come from _saltcore, with the same numbers in less time, and whose model error belongs to a
    filter and a night, not to a visit.

    The error says how far a real supernova strays from the model at one phase and wavelength.  sncosmo draws it anew for every row, so
    twenty visits within half an hour beat it down by the square root of twenty although all see the same supernova.  Here the
    phase-dependent part is fully shared by the visits of a filter within one night (night_labels), and the part constant in phase by all
    detectors of a filter.  A row that is alone in its filter and night has the same error as in sncosmo."""
    import sncosmo
    from . import _saltcore

    class SaltModel(sncosmo.Model):
        night = 0.5

        def __copy__(self):
            new = super().__copy__()
            new.__class__, new.night = type(self), self.night
            return new

        def light(self, band, time, zp=None, zpsys=None):
            """_saltcore.Light of these points at the redshift and Milky Way dust of the model."""
            time = np.asarray(time, float)
            band = np.broadcast_to(np.asarray(band), time.shape).tolist()
            number, dust = {}, self._effects[0]
            i = np.array([number.setdefault(b, len(number)) for b in band], int)
            curves = tuple(sncosmo.get_bandpass(b) for b in number)
            rv = float(getattr(dust, "_r_v", self._parameters[-1]))

            def extinction(wave):
                one = copy.copy(dust)
                one._parameters = np.array([1.0, rv])[:len(dust._parameters)]
                return -2.5 * np.log10(one.propagate(wave, np.ones((1, len(wave))))[0])
            scale = np.ones(len(time))
            if zp is not None:
                system, pair = np.broadcast_to(np.asarray(zpsys), time.shape).tolist(), {}
                k = np.array([pair.setdefault(q, len(pair)) for q in zip(i.tolist(), system)], int)
                scale = 10 ** (0.4 * np.broadcast_to(np.asarray(zp, float), time.shape)) / np.array([sncosmo.get_magsystem(q).zpbandflux(curves[j]) for j, q in pair])[k]
            name, nights = {}, np.arange(len(time))
            filters = np.array([name.setdefault(_filter_of(b), len(name)) for b in number], int)[i]
            if self.night > 0:
                for f in range(len(name)):
                    k = np.flatnonzero(filters == f)
                    nights[k] = night_labels(time[k], self.night)
            setting = _surface(self._source).at(curves, self._parameters[0], self._parameters[self.param_names.index("mwebv")], ((type(dust).__name__, rv), extinction))
            return _saltcore.Light(setting, i, time, scale, filters, nights)

        def bandflux(self, band, time, zp=None, zpsys=None):
            if zp is not None and zpsys is None:
                raise ValueError("zpsys must be given if zp is not None")
            band, zpsys = (np.asarray(v, object) if v is not None and not isinstance(v, str) else v for v in (band, zpsys))
            shape = np.broadcast_shapes(*(np.shape(v) for v in (band, time, zp, zpsys) if v is not None))
            if 0 in shape:
                return np.zeros(shape)
            f = self.light(*(None if v is None else np.broadcast_to(v, shape).ravel() for v in (band, time, zp, zpsys))).flux(self._parameters[1:5])
            return f.reshape(shape) if shape else float(f[0])

        def _bandflux_rcov(self, band, time):
            shape = np.broadcast_shapes(np.shape(band), np.shape(time))
            if 0 in shape:
                return np.zeros(2 * shape)
            R = self.light(*(np.broadcast_to(np.asarray(v, t), shape).ravel() for v, t in ((band, object), (time, float)))).relative(self._parameters[1:5])
            return R if shape else float(R[0, 0])
    return SaltModel


def _band_nights(k, night):
    """Number of (filter, night) pairs in the flux table k: visits of one night in one filter count once."""
    return int(sum(len(np.unique(night_labels(x.mjd, night))) if night > 0 else len(x) for _, x in k.groupby(k.band.map(_filter_of), observed=True)))


def _salt_from(d, m, z, t0, phase, min_points, amplitude=None):
    """One SALT solution: fit, move the phase window to the new maximum, repeat until t0 stays.  Returns dict(reason) or the solution.
    Points at the edge of the window that come and go can move t0 to and fro for ever (ZTF20abglyot: 6 d, when three points on the
    rise fall outside).  So once t0 moves little (or after ten passes) points enter and stay, those less than 2 d from the end of the
    model's own range leave for good (its flux drops to zero there, and the step pins t0), and of two solutions for the same points
    the smaller chi2 stays."""
    from scipy.stats import chi2
    from . import _saltcore
    from ._covariance import check_covariance
    keep, gone, last, move = True, False, None, np.inf
    for i in range(20):
        p = (d.mjd - t0) / (1 + z)
        travels = i < 3 or (i < 10 and abs(move) > 2)
        gone = not travels and gone | ~p.between(m.source.minphase() + 2, m.source.maxphase() - 2)
        now = p.between(*phase) if travels else (keep | p.between(*phase)) & ~gone
        same, keep = not travels and now.equals(keep), now
        k = d[keep]
        bands = sorted(k.band.unique())
        nights = _band_nights(k, m.night)
        if nights < min_points:
            return dict(reason=f"{len(k)} points in the phase window" + (f" on {nights} nights and bands" if nights < len(k) else ""), n=len(k), n_nights=nights, bands=bands)
        if k.band.map(_filter_of).nunique() < 2:
            return dict(reason=f"one band ({bands[0]}): colour, and with it mB, cannot be measured", n=len(k), n_nights=nights, bands=bands)
        x = _by_night(k, m.night) if nights < len(k) else k
        noise = flux_covariance(x)
        noise = np.diag(x.flux_err.to_numpy(float) ** 2) if noise is None else noise
        y, light = x.flux.to_numpy(float), m.light(*_columns(x))
        if last is None:
            if not amplitude and not (x.flux > 5 * x.flux_err).any():
                return dict(reason="no point above 5 sigma in the phase window", n=len(k), n_nights=nights, bands=bands)
            f, w = light.flux((t0, 1.0, 0.0, 0.0)), 1 / x.flux_err.to_numpy(float) ** 2
            x0 = amplitude or float((w * y) @ f / ((w * f) @ f)) if f.any() else 0.0
            start = np.array([t0, x0 if x0 > 0 else max(y.max(), 0.0) / f.max() if f.any() else 0.0, 0.0, 0.0])
        try:
            r = _saltcore.fit(light.slopes, light.covariance, y, noise, start, *np.transpose([(t0 - T0_REACH, t0 + T0_REACH), (-np.inf, np.inf), SALT_BOUNDS["x1"], SALT_BOUNDS["c"]]),
                              SALT_STEPS, bare=last is None)
        except np.linalg.LinAlgError as e:
            return dict(reason=f"{type(e).__name__}: {e}", n=len(k), n_nights=nights, bands=bands)
        if not np.isfinite(r.p).all():
            return dict(reason="invalid fit parameters", n=len(k), n_nights=nights, bands=bands)
        move, t0, start = float(r.p[0]) - t0, float(r.p[0]), r.p
        if same and abs(move) < T0_REACH - 0.3:
            if last.chi2 < r.chi2:
                r, t0 = last, float(last.p[0])
            move = 0.0
        last = r
        if abs(move) < 0.02:
            break
    v, C, ndof = dict(zip(("t0", "x0", "x1", "c"), map(float, r.p))), r.cov, len(x) - 4
    if not r.ok or C is None:
        return dict(reason=r.message, n=len(k), n_nights=nights, bands=bands)
    if not np.isfinite(r.chi2) or ndof <= 0:
        return dict(reason="invalid chi2 or degrees of freedom", n=len(k), n_nights=nights, bands=bands)
    try:
        C = check_covariance(C, "SALT fit covariance")
    except ValueError as e:
        return dict(reason=str(e), n=len(k), n_nights=nights, bands=bands)
    if not v["x0"] > 0:
        return dict(reason="the best amplitude is not positive: no supernova at that date", n=len(k), n_nights=nights, bands=bands)
    s = d["_ab_scale"]
    p, every, bright, seen = (k.mjd - t0) / (1 + z), (d.mjd - t0) / (1 + z), d.flux * s, d.flux > 5 * d.flux_err
    # a SN Ia is dark 20 d before maximum, and not brighter after the window than in it (one such night is a spike; years away they mean nothing)
    top = bright[keep & seen].max()
    wrong = seen & ((every.between(-80, -20) & (bright > 0.1 * top)) | (every.between(phase[1], phase[1] + 60) & (bright > top)))
    # the rise: the points more than 5 d before maximum, taken together, are below .8 of their band's peak, known to .2 of it
    peak = bright.where(keep & seen).groupby(d.band).transform("max")
    early = keep & (every < -5) & peak.notna()
    w = (peak / (d.flux_err * s))[early] ** 2
    rise = bool(w.sum() > 25 and (w * (bright / peak)[early]).sum() < 0.8 * w.sum())
    inside = every.between(*phase)
    missing = int((inside & ~keep).sum())
    settled = abs(move) < 0.5 and missing <= max(2, 0.1 * len(k))          # and the fit has the points of its own window
    m.set(**v)
    inner, more = _within_nights(k, m, m.night) if nights < len(k) else (0.0, 0)
    chisq, ndof = r.chi2 + inner, ndof + more
    logp = float(chi2.logsf(chisq, ndof) / np.log(10))
    bound = [x for x, (lo, hi) in SALT_BOUNDS.items() if min(v[x] - lo, hi - v[x]) < 0.01 * (hi - lo)] + (["t0"] if abs(move) > 0.99 * T0_REACH or not C[0, 0] > 1e-4 else [])
    return dict(reason="", n=len(k), n_seen=int((keep & seen).sum()), n_nights=nights, visit_scatter=float(np.sqrt(inner / more)) if more >= 5 else np.nan, bands=bands, v=v, cov=C, chi2=chisq, ndof=ndof, bound=bound, settled=settled,
                rows_used=k["_sncandler_row"].astype(int).tolist(), last=float(p.max()),
                n_outside_phase=int((keep & ~inside).sum()), n_missing_phase=missing,
                logp=logp, poor=logp < POOR_FIT[0] and chisq > POOR_FIT[1] * ndof, first=float(p.min()), rise=rise, near=bool(p.between(-10, 5).any()),
                possible=bool(settled and not (wrong.any() and np.ptp(d.mjd[wrong]) > 0.5)))


def _columns(k):
    return k.band.to_numpy(str), k.mjd.to_numpy(float), k.zp.to_numpy(float), k.zpsys.to_numpy(str)


def _by_night(k, night):
    """Combine like visits of a night for the fit, keeping nearby nights distinct for the model covariance."""
    if not night:
        return k
    keys = _baseline_keys(k)
    group = _night_groups(k, night, keys, for_fit=True)
    return k if len(np.unique(group)) == len(k) else _night_means(k, group, keys, scatter=False)


def _within_nights(k, model, night):
    """(chi2, degrees of freedom) of the visits about their night's mean, after taking off the fitted light curve: the part that _by_night leaves out.
    The model error is the same for all visits of a night and drops out."""
    if not night:
        return 0.0, 0
    keys = _baseline_keys(k)
    group = _night_groups(k, night, keys, for_fit=True)
    w = _night_weights(k, keys)
    r = k.flux.to_numpy(float) - model.bandflux(k.band.to_numpy(str), k.mjd.to_numpy(float), k.zp.to_numpy(float), k.zpsys.to_numpy(str))
    mean = np.bincount(group, w * r) / np.bincount(group, w)
    return float((w * (r - mean[group]) ** 2).sum()), len(k) - len(mean)


def _salt_rows(t, band_map, magsys):
    """Usable epochs with their row number in t, bands renamed, one magnitude system per row; and {reason: rows dropped}."""
    d, lost, _ = _fit_rows(t.assign(_sncandler_row=np.arange(len(t))))
    if band_map:
        d["band"] = d.band.map(lambda b: band_map.get(b, b))
        if d.band.isna().any():
            lost["excluded by band_map"] = int(d.band.isna().sum())
            d = d[d.band.notna()].copy()
    d["zpsys"] = magnitude_systems(d, magsys)
    return d, lost


def _salt_model(model, version, z, ebv, mw_law, mw_rv, night=0.5):
    import sncosmo
    dust = sncosmo.F99Dust(r_v=mw_rv) if mw_law == "f99" else sncosmo.CCM89Dust()
    m = _salt_model_class()(_salt_source(model, version), effects=[dust], effect_names=["mw"], effect_frames=["obs"])
    m.night = float(night)
    m.set(z=z, mwebv=ebv)
    if mw_law == "ccm89":
        m.set(mwr_v=mw_rv)
    return m


def _matched_starts(d, m, z, t0=None):
    """({date: x0}, signal to noise): dates of maximum where the points of d together show most of a supernova with x1 = c = 0; the best first,
    then up to two others at least 15 rest days away whose signal is within 3 sigma of it.  With t0 only that date."""
    p = np.arange(m.source.minphase(), m.source.maxphase() + 0.5, 0.5)
    m.set(t0=0.0, x0=1.0, x1=0.0, c=0.0)
    y, w, t = d.flux.to_numpy(float), 1 / d.flux_err.to_numpy(float) ** 2, d.mjd.to_numpy(float)
    parts = [(x, p * (1 + z), m.bandflux(b, p * (1 + z), zp, system)) for (b, zp, system), x in d.groupby(["band", "zp", "zpsys"], observed=True).indices.items()]
    dates = np.arange(t.min() - 15 * (1 + z), t.max() + 15 * (1 + z), 2 * (1 + z)) if t0 is None else np.array([t0])
    a, b = np.zeros(len(dates)), np.zeros(len(dates))
    for x, time, flux in parts:
        f = np.interp(np.subtract.outer(t[x], dates), time, flux, left=0, right=0)
        a, b = a + (w[x] * y[x]) @ f, b + w[x] @ f ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        x0, snr = np.where(b > 0, a / b, np.nan), np.where((b > 0) & (a > 0), a / np.sqrt(b), 0.0)
    best = float(snr.max())
    out = {}
    for i in np.argsort(-snr, kind="stable"):
        if snr[i] <= 0 or snr[i] ** 2 < best ** 2 - 9 or len(out) == 3:
            break
        if all(abs(dates[i] - q) >= 15 * (1 + z) for q in out):
            out[float(dates[i])] = float(x0[i])
    return out, best


def _odd(r, times=1.0):
    """True for a solution that is no usual SN Ia (USUAL, colour limit times `times`): without a rise its date of maximum may be wrong."""
    return bool(r["bound"] or abs(r["v"]["x1"]) > USUAL["x1"] or abs(r["v"]["c"]) > times * USUAL["c"])


LATE_DECLINE = 0.02       # mag per rest day after the last day of SALT: B and V fall by .015 to .025, r and i by up to .035


def _late_flux(m, b, p, zp, system):
    """Flux of the model m in band b at rest phases p: nothing before its first day, an exponential fall (LATE_DECLINE) after its last."""
    first, last = m.source.minphase(), m.source.maxphase() - 5
    f = m.bandflux(b, m.get("t0") + np.clip(p, first, last) * (1 + m.get("z")), zp, system)
    return np.where(p < first, 0.0, f * 10 ** (-0.4 * LATE_DECLINE * np.clip(p - last, 0, None)))


def _template_groups(d):
    """[(row positions, band, zp, zpsys, dates, weights)] of the reference images named in d (template_mjd_min, _max and, if given, _mean).
    The visits behind an image are taken as spread evenly between its first and mean date and between the mean and the last."""
    lo, hi = d.template_mjd_min.to_numpy(float), d.template_mjd_max.to_numpy(float)
    mid = d.template_mjd_mean.to_numpy(float) if "template_mjd_mean" in d else np.full(len(d), np.nan)
    mid = np.where((mid >= lo) & (mid <= hi), mid, 0.5 * (lo + hi))
    out = []
    for (b, zp, system, first, mean, last), x in d.assign(_a=lo, _m=mid, _b=hi).groupby(["band", "zp", "zpsys", "_a", "_m", "_b"], observed=True).indices.items():
        w = (last - mean) / (last - first) if last > first else 0.5
        out.append((x, b, zp, system, np.r_[np.linspace(first, mean, 50), np.linspace(mean, last, 50)], np.r_[np.full(50, w), np.full(50, 1 - w)] / 50))
    return out


def _template_shares(d, m):
    """Table of the reference images in d: the model's mean flux over each of them and its share of the peak."""
    z, out = m.get("z"), []
    for x, b, zp, system, dates, w in _template_groups(d):
        p = (dates - m.get("t0")) / (1 + z)
        f, peak = _late_flux(m, b, p, zp, system), _late_flux(m, b, np.arange(-15.0, 31.0), zp, system).max()
        out.append(dict(band=b, mjd_min=dates[0], mjd_max=dates[-1], phase_min=p[0], phase_max=p[-1], n=len(x), flux=float(w @ f), zp=zp, share=float(w @ f / peak), share_max=float(f.max() / peak)))
    return pd.DataFrame(out, columns=["band", "mjd_min", "mjd_max", "phase_min", "phase_max", "n", "flux", "zp", "share", "share_max"])


def _first_and_top(s, z):
    """Dates of the first and of the brightest detection, passing over spikes: one night, one band, and nothing else near it a third as bright."""
    x, f, band = s.mjd.to_numpy(float), (s.flux * s["_ab_scale"]).to_numpy(float), s.band.to_numpy(str)
    kind, seen = np.unique(band, return_inverse=True)[1], np.empty(len(x), bool)
    for k in range(0, len(x), 500):
        part = slice(k, k + 500)
        apart = np.abs(np.subtract.outer(x[part], x))
        seen[part] = (((apart > 0.5) | np.not_equal.outer(kind[part], kind)) & (apart < 15 * (1 + z)) & (f > f[part, None] / 3)).any(1)
    x, f = (x[seen], f[seen]) if seen.any() else (x, f)
    return float(x.min()), float(x[np.argmax(f)])


def fit_salt(t, z_hel, ebv_sf11, model="salt3", version=None, phase=(-15.0, 45.0), band_map=None, t0=None, min_points=5, magsys=None,
             *, mw_law="f99", mw_rv=3.1, rest_wave=None, night=0.5, faint=False):
    """SALT fit at fixed heliocentric redshift.

    The surface, the passbands and the zero points come from sncosmo.  Fluxes, model errors and the least squares are computed here (_saltcore), with
    the same fluxes as sncosmo to round-off.  The model errors are those of the solution itself: sncosmo.fit_lc stops after 22 passes also when the two
    still change in turns (8 of 1,598 REAL DES curves; one was off by 2.6 of its errors in c).

    The model applies ebv_sf11 once as supplied, in the observer frame. Use uncorrected fluxes.
    mw_law is 'f99' (Fitzpatrick 1999, default) or 'ccm89' (Cardelli, Clayton & Mathis 1989).
    mw_rv defaults to 3.1. Match the survey convention before comparing fits.
    rest_wave=(lo, hi) in A keeps only bands whose effective wavelength over 1 + z_hel lies inside, as RESTLAMBDA_FITRANGE does in
    SNANA, e.g. (2800, 8700). None, the default, uses every band inside the model: for salt3 that is 2000 to 11000 A, so LSST u is
    fitted up to z = 0.55, at 2400 A at rest, where few supernovae trained the model. bands_dropped names what was left out.

    model is a name of sncosmo ('salt3', 'salt3-nir', 'salt2') or the path of a folder with a SALT3 surface as SALTShaker and SNANA
    write it, such as './SALT3.DOVEKIE' (a text needs a '/').  A surface belongs to a calibration: use the passbands and zero points it was trained with, and compare only
    parameters of one surface.

    Give the HOST redshift where one exists: a redshift from the supernova's spectrum follows its line velocity and moves
    x1 and c with it.  Returns t0, x0, x1, c, mB and cov, the (mB, x1, c) covariance that fit_tripp needs; also t0_err and
    cov_fit, the full covariance of (t0, x0, x1, c).
    mB follows SNANA: 10.635 - 2.5 log10(x0) - 0.27.  Other codes omit one of the constants; compare codes by differences.
    Give zpsys (or magsys) per row, or a single magsys argument. AB is assumed only if neither is supplied. Check the
    survey's system before fitting SNANA FLUXCAL. band_map renames the listed bands only. Map a band to None to exclude it.
    The result records the model, versions, magnitude systems, phase limits and Milky Way correction.
    n_eligible counts usable rows in supported bands before the phase cut. On convergence,
    t.iloc[result["rows_used"]] gives the actual epochs, with first_phase and last_phase in rest days.
    Iteration can retain edge points to avoid oscillation. At the final t0, n_outside_phase counts
    included rows outside the requested window and n_missing_phase counts eligible rows omitted inside.
    min_points must exceed the four fitted parameters. Inspect chi2_prob and phase coverage even for quality='ok'.
    Baseline epochs are excluded. For IPAC and ztfimg photometry keep the group and error columns to propagate
    the shared baseline term through sncosmo's fluxcov. Other epochs are assumed independent given the model.

    Visits of one night (night, in days; night_labels) in one filter share one SALT model error, because they all see the same supernova.
    n counts visits, n_nights the nights summed over the filters: min_points and few_points count these.  800 SYNTHETIC curves of an LSST deep
    field (z .1 to .9, every 3 d, 5 visits a night, scatter drawn from the model's own errors): the results scatter by 0.97 (mB), 0.97 (x1) and
    0.99 (c) of their errors, against 1.14, 1.67 and 1.11 with the errors of all visits independent (x1: 2.4 at z = .1; 2.6 with 20 visits a
    night, against 0.84).  150 REAL ZTF DR2 curves: the errors of x1 grow by 5 % (median; 30 % in one of ten), x1 moves by .08 (rms).  One visit per night: nothing changes.
    night=0 takes the model errors of all rows as independent, as sncosmo and SNANA do.  visit_scatter is the scatter among the visits
    of a night in units of their errors (nan with fewer than five repeated visits): well above 1 the stated errors are too small, and
    nightly(t) should be fitted instead.  REAL Rubin alerts of a deep field gave 2.2.
    passbands names the curves behind the LSST and Roman bands (passband_versions).  sncosmo before 2.13.2 holds the LSST curves of 2016,
    which move distances by up to 0.04 mag with redshift, and a warning says so: lsst_bands() gives the present ones.
    faint=True starts a curve without any point above 5 sigma at the date where the model with x1 = c = 0 has the largest combined
    signal (start_snr, at least 5).  SYNTHETIC curves at z = .7 without such a point: at a combined signal of 8, 101 of 138 give
    a usable date and none of these is off by 5 rest days; at 6 it is 65 of 147, and two are off.  Noise alone (150): none is taken for a supernova.
    With the dates of the reference image in t (read_lsst keeps them), template_share is the supernova's share in it, see template_light.

    converged is False, with a reason, when nothing was measured: too few points, or ONE band (chi2 is the same from c = -.5 to 2
    while mB moves by up to 3.7 mag).  Otherwise read quality: 'ok', or the reasons joined by ';':
      at_bound:x1,c,t0   a parameter on its fit limit: |x1| 5, c -1 or 2, t0 still running or pinned where a point leaves the model.
                         It has no error (nan in cov), and the errors of the others hold it fixed.  NOT a measurement
      t0_ambiguous       the date of maximum is not known.  A SN Ia at another date (t0_other) fits as well; or the supernova was
                         already a tenth as bright 20-80 d before it, or brighter 45-105 d after it; or no rise was seen and the fit
                         is no usual SN Ia (|x1| above 3 or |c| above .6), as when the first points come weeks after maximum.  A rise
                         was seen when the points more than 5 d before maximum, taken together, are below .8 of the peak.  NOT a measurement
      poor_fit           chi2 probability below 1e-7 (chi2_prob) and chi2 above 3 per degree of freedom.  Good photometry alone does
                         not cause it, because the model's own errors are in the chi2: none of 142 REAL nearby supernovae has it with
                         salt3 (median error 3 %, three in ten below 2 %; most were used to train the model), and 11 of 1118 of
                         Foundation, PS1, DES, SDSS, SNLS, YSE and ZTF
      few_points         fewer than 7 nights (summed over the filters) for 4 parameters
      template_light     the reference image was taken while the supernova shone: over 1 % of its peak was subtracted (template_light)
      no_point_near_maximum   nothing observed at -10..+5 rest days.  Doubtful, and its error of t0 is 1.8 times too small: 418 such
                         fits of REAL curves without their first days are off by 4.4 d in t0, .31 mag in mB, .13 in c and 1.0 in x1 (rms)
    at_bound (True or False) and bound_params repeat the first.

    Without t0 the fit starts at the brightest point above 5 sigma, passing over a spike (one night, one band) and over detections that
    stand more than 100 rest days from all others and are fewer than a fifth of the largest group.  Only if that solution is
    impossible, or is no usual SN Ia (|x1| 3, |c| .3) and shows no rise or fits poorly, other dates are tried: 15 and 30 rest days
    earlier, and from the first detection.  An earlier date leaves points out, and fewer points are easier to fit, so it is not tried
    for the others.  With t0 only that start is used.  Rows that good_rows drops are counted in rows_dropped (n_bad_rows).

    Checked with salt3 on 300 REAL supernovae of DES, PS1, SDSS, YSE and ZTF (one of them led to the rule on spikes, no other rule was made
    on them), cut to a first point at -5, 0, +10 and +20 rest days.  Wrong, by more than 5 d or .3 mag from the whole curve, among the
    fits not called at_bound or t0_ambiguous: 5 of 290, 19 of 292, 74 of 249 and 59 of 147; wrong and still 'ok': 3, 7, 16 and 5.  Beyond
    3 of their own errors: 1, 8, 16 and 23.  Right ones called t0_ambiguous: 6, 3, 6 and 18.  Whole curves: none of 1118 wrong, one
    called t0_ambiguous.  So the first points must come before or near maximum: ask for that too (first_phase, dossier.coverage).
    A dusty supernova without a seen rise looks like one first seen weeks late: of 104 with c above .3, cut to a first point at -4 d, 37
    are right and kept and 32 right and called t0_ambiguous.  Give t0 where a spectrum dates it: known to 4 d, 83 to 96 of them are right,
    but 58 when it is 8 d too early.
    """
    import sncosmo
    if z_hel is None or not np.isfinite(z_hel) or z_hel <= -1:
        raise ValueError("need a finite z_hel above -1 for wavelength and phase mapping")
    if ebv_sf11 is None or not np.isfinite(ebv_sf11):
        raise ValueError("need finite ebv_sf11, the Milky Way colour excess")
    if t0 is not None and not np.isfinite(t0):
        raise ValueError("t0 must be a finite MJD or None")
    if mw_law not in ("f99", "ccm89"):
        raise ValueError("mw_law must be 'f99' or 'ccm89'")
    if mw_rv is None or not np.isfinite(mw_rv) or mw_rv <= 0:
        raise ValueError("mw_rv must be finite and positive")
    if rest_wave is not None and not (np.shape(rest_wave) == (2,) and np.isfinite(rest_wave).all() and 0 < rest_wave[0] < rest_wave[1]):
        raise ValueError("rest_wave must give two increasing positive wavelengths in A or None")
    phase = np.asarray(phase, float)
    if phase.shape != (2,) or not np.all(np.isfinite(phase)) or phase[0] >= phase[1]:
        raise ValueError("phase must give two increasing finite limits in rest-frame days")
    if not isinstance(min_points, (int, np.integer)) or min_points < 5:
        raise ValueError("min_points must be an integer of at least 5 for four fitted parameters")
    if not np.isfinite(night) or not 0 <= night < 1:
        raise ValueError("night must be 0 or a length below one day")
    d, lost = _salt_rows(t, band_map, magsys)
    m = _salt_model(model, version, z_hel, ebv_sf11, mw_law, mw_rv, night)
    sup, unknown, names, canonical = {}, [], {}, {}
    for b in d.band.unique():
        try:
            q = sncosmo.get_bandpass(b)
            sup[b] = bool(m.bandoverlap(q))         # same support used by sncosmo.fit_lc, including dust
            if rest_wave is not None:
                sup[b] &= bool(rest_wave[0] <= q.wave_eff / (1 + z_hel) <= rest_wave[1])
            canonical[b] = names.setdefault(q, b)   # aliases of the same response measure only one band
        except OSError:                       # the filter curve could not be fetched: not a wrong name
            raise
        except Exception:
            unknown.append(str(b))
    if unknown:
        raise ValueError(f"bands sncosmo does not know: {', '.join(unknown)}; give their sncosmo names with band_map (--band-map g=ztfg,r=ztfr)")
    d = d[d.band.map(sup).astype(bool)].reset_index(drop=True)
    d["band"] = d.band.map(canonical)
    out = dict(converged=False, quality="no_fit", bands_dropped=[b for b, k in sup.items() if not k], n=0, n_eligible=len(d),
               rows_dropped=lost, n_bad_rows=sum(lost.values()), model=m.source.name or model, model_version=m.source.version,
               sncosmo_version=sncosmo.__version__, magsystems=sorted(d.zpsys.unique()),
               z_hel=float(z_hel), phase=tuple(map(float, phase)), rest_wave=None if rest_wave is None else tuple(map(float, rest_wave)), mw_law=mw_law, mw_rv=float(mw_rv), ebv_sf11=float(ebv_sf11),
               cov_order=("mB", "x1", "c"), cov_fit_order=("t0", "x0", "x1", "c"), night=float(night), passbands=passband_versions(d.band.unique()))
    if any("2016" in v for v in out["passbands"].values()):
        _warn_once(f"sncosmo {sncosmo.__version__} holds the LSST passbands of 2016. Use sncosmo 2.13.2 or newer, or band_map=lsst_bands()")
    if getattr(t, "attrs", {}).get("error_floor"):
        out["error_floor"] = t.attrs["error_floor"]
    if not len(d):
        return out | {"reason": "no usable point" + (f": {model} does not cover {', '.join(out['bands_dropped'])} at this redshift" if out["bands_dropped"] else "")}
    d["_ab_scale"] = ab_flux_scale(d)
    starts, lone, amplitude, s = [t0], None, {}, d[d.flux > 5 * d.flux_err]
    if faint and not len(s):
        amplitude, out["start_snr"] = _matched_starts(d, m, z_hel, t0)
        if not out["start_snr"] >= 5:
            return out | {"reason": f"no supernova: the points together reach {out['start_snr']:.1f} sigma"}
        starts = list(amplitude)
    elif t0 is None:
        if not len(s):
            low = int((d.flux < -5 * d.flux_err).sum())
            return out | {"reason": "no point above 5 sigma to start from" + (f", and {low} below -5 sigma: the reference image holds the supernova, or the host varies" if low > 2 else "")}
        s = s.sort_values("mjd", kind="stable")            # detections in groups with 100 rest days of nothing between them
        group = (s.mjd.diff() > 100 * (1 + z_hel)).cumsum().to_numpy()
        size = np.bincount(group)[group]
        small = size < 0.2 * size.max()                    # two bad images in ten years of forced photometry are not the supernova
        first, top = _first_and_top(s[~small], z_hel)
        starts = [top] + [x - k * (1 + z_hel) for x in (top, first) for k in (0, 15, 30)]
        if small.any():                                    # but a season of host variability can hold more detections than the supernova: tried last
            lone = _first_and_top(s[small], z_hel)[1]
            starts.append(lone)
    best, sol = None, []
    for i, x in enumerate(starts):
        if any(abs(x - y) < 5 for y in starts[:i]):
            continue
        r = _salt_from(d, m, z_hel, x, phase, min_points, amplitude.get(x))
        best = best or r
        if "v" in r and (x != lone or not (r["bound"] or r["poor"] or _odd(r)) and r["rise"] and r["possible"]):     # a small group counts only as a flawless SN Ia
            sol.append(r)
        if i == 0 and "v" in r and r["possible"] and not (_odd(r) and (r["poor"] or not r["rise"])):
            break                             # other dates leave points out, and fewer points are always easier to fit: ask them only when this one looks wrong
    if not sol:
        return out | best
    size = "n_seen" if any(r["n_seen"] for r in sol) else "n"
    most = max((r[size] for r in sol if r["possible"]), default=0)
    sol = [r for r in sol if r[size] >= 0.3 * most]           # a date that leaves out most of the detections explains nothing, however well it fits the rest; empty nights years before do not count
    pool = [r for r in sol if r["rise"] and not r["poor"]] or sol              # a rise that was seen and fits goes before every date without one
    fits = [r for r in pool if r["possible"] and not r["bound"]] or [r for r in pool if r["possible"]] or pool
    good = [r for r in fits if not r["poor"]]                 # among fits that all fail the probability would prefer the one with few points
    best = max(good, key=lambda r: r["logp"]) if good else max(fits, key=lambda r: (r["n"], -r["chi2"]))
    v, full, bound = best["v"], best["cov"].copy(), best["bound"]
    i = [("t0", "x0", "x1", "c").index(q) for q in {*bound, *([] if best["settled"] else ["t0"])}]
    full[i], full[:, i] = np.nan, np.nan
    e = float(np.sqrt(best["cov"][0, 0]))
    share = np.nan
    if {"template_mjd_min", "template_mjd_max"} <= set(d) and d[["template_mjd_min", "template_mjd_max"]].notna().all(axis=1).any():
        seen = d[d[["template_mjd_min", "template_mjd_max"]].notna().all(axis=1)]
        share = 0.0
        for x1 in (v["x1"], 0.0):                            # light taken from the wings makes a fit too narrow, and then its own share too small
            m.set(t0=v["t0"], x0=v["x0"], x1=x1, c=v["c"])
            share = max(share, float(_template_shares(seen, m)["share"].max()))
    other = sorted({round(r["v"]["t0"], 1) for r in sol if r["possible"] and not _odd(r, 2) and (r["rise"] or not best["rise"]) and abs(r["v"]["t0"] - v["t0"]) > max(3.0, 3 * e) and not r["poor"] and (r["logp"] > best["logp"] - 3 or r["n"] > best["n"])})
    why = [w for w, k in ((f"at_bound:{','.join(bound)}", bound), ("t0_ambiguous", bool(other) or not best["possible"] or (t0 is None and not best["rise"] and _odd(best, 2))), ("poor_fit", best["poor"]), ("few_points", best["n_nights"] < 7),
                          ("no_point_near_maximum", not best["near"]), ("template_light", share > 0.01)) if k]
    J = np.diag([-2.5 / np.log(10) / v["x0"], 1.0, 1.0])
    C = np.array([[J[a, a] * full[a + 1, b + 1] * J[b, b] for b in range(3)] for a in range(3)])       # element by element: a nan stays in its own row
    return out | dict(converged=True, reason="", quality=";".join(why) or "ok", t0=v["t0"], t0_err=float(np.sqrt(full[0, 0])), cov_fit=full, x0=v["x0"], x1=v["x1"], c=v["c"],
                      mB=10.635 - 2.5 * np.log10(v["x0"]) - 0.27, cov=C, chi2=best["chi2"], ndof=best["ndof"], chi2_prob=10 ** best["logp"], n=best["n"], n_nights=best["n_nights"],
                      visit_scatter=best["visit_scatter"], template_share=share,
                      bands=best["bands"], first_phase=best["first"], last_phase=best["last"], rows_used=best["rows_used"],
                      n_outside_phase=best["n_outside_phase"], n_missing_phase=best["n_missing_phase"],
                      t0_other=other, at_bound=bool(bound), bound_params=bound)


def _salt_z_prior(d, m, start, z0, sz, zlim):
    """Minimum of chi2(z, t0, x0, x1, c) + ((z - z0) / sz)^2 over one set of points, with the covariance (photometry and model) taken again until the
    solution stays.  The prior is one more point.  Returns (values, covariance, chi2 of the photometry, -2 ln likelihood with the prior, converged).
    The likelihood holds ln det of the covariance: the model's errors differ between two redshifts, and chi2 alone prefers the one where they are large."""
    from . import _saltcore
    d = _by_night(d, m.night)
    cols, noise, n = _columns(d), flux_covariance(d), len(d)
    noise = np.diag(d.flux_err.to_numpy(float) ** 2) if noise is None else noise
    full, start = np.zeros((n + 1, n + 1)), np.array(start, float)
    full[:n, :n], full[n, n] = noise, sz ** 2
    h = 5e-4 * (1 + z0)

    def light(z):
        m.set(z=z)
        return m.light(*cols)

    def slopes(q):
        f, J = light(q[0]).slopes(q[1:])
        ends = []
        for z in (q[0] + h, q[0] - h, q[0]):                  # a band at the edge of the model allows a step to one side only
            try:
                ends.append((light(z).flux(q[1:]), z))
            except ValueError:
                pass
            if len(ends) == 2:
                break
        dz = (ends[0][0] - ends[1][0]) / (ends[0][1] - ends[1][1])
        return np.r_[f, q[0]], np.block([[dz[:, None], J], [np.eye(1, 5)]])

    def covariance(q):
        C = np.zeros((n + 1, n + 1))
        C[:n, :n] = light(q[0]).covariance(q[1:])
        return C
    limits = [zlim, (start[1] - 15, start[1] + 15), (1e-6 * start[2], np.inf), SALT_BOUNDS["x1"], SALT_BOUNDS["c"]]
    r = _saltcore.fit(slopes, covariance, np.r_[d.flux.to_numpy(float), z0], full, start, *np.transpose(limits), (0.05, *SALT_STEPS), bare=False)
    if r.ok and not r.cov[0, 0] > 0:                            # on the limit of this set of points, not of the redshift: its error is that of a free one
        k = np.flatnonzero((np.diag(r.cov) > 0) | (np.arange(5) == 0))
        u = np.sqrt(np.diag(r.info)[k])
        r.cov[np.ix_(k, k)] = np.linalg.pinv(r.info[np.ix_(k, k)] / np.outer(u, u), hermitian=True) / np.outer(u, u)
    total = r.chi2 + np.linalg.slogdet(full + covariance(r.p))[1] if r.ok else np.nan
    return r.p, r.cov, r.chi2 - ((r.p[0] - z0) / sz) ** 2, total, r.ok


def fit_salt_photoz(t, z_phot, z_phot_err, ebv_sf11, model="salt3", version=None, phase=(-15.0, 45.0), band_map=None, t0=None, magsys=None,
                    *, mw_law="f99", mw_rv=3.1, rest_wave=None, night=0.5, faint=False):
    """SALT fit with the redshift free, held by a Gaussian prior z_phot +- z_phot_err (heliocentric, e.g. the photometric redshift of the host).

    A fit at a fixed photometric redshift turns its error into colour, and nothing in that fit shows it.  Checked with salt3 on 5400
    SYNTHETIC curves (LSST at z .1-.4, 12 d per band, and z .2-.8, 5 d; Roman at z .6-1.7, 5 d).  Redshift error 0.02 (1 + z): fixed, the
    colour scatters by 1.9 to 2.3 times its quoted error, with quality 'ok' in 97 to 99 %; free, by 0.94 to 1.03, and z by 0.94 to 1.02.
    The redshift error itself falls to 0.2 to 0.55 of the prior's.  With 0.05 (1 + z) the free fit still holds (colour 0.99 to 1.14, with
    tails in z), and 3 to 6 % are z_ambiguous.  270 REAL DES curves with a made-up error of 0.05 (1 + z): the colour differs from that at
    the spectroscopic redshift by .028 (median / .674; .058 rms), against .085 (.091) with the redshift fixed; 60 are
    z_ambiguous.  It takes about ten times as long as fit_salt.
    Here cov_z is the covariance of (z, mB, x1, c) and cov its (mB, x1, c) part with the redshift marginalised.  In a Hubble
    residual the redshift enters twice: with mu(z) use the row vector v = (-dmu/dz, 1, alpha, -beta) and the variance v cov_z v.

    Arguments and other results as fit_salt, whose fit at the final redshift gives quality, reason, the epochs and the start.  Bands
    that leave the model within 4 posterior errors of the final redshift are not used (bands_dropped).  Added: z, z_err, z_phot,
    z_phot_err, z_pull = (z - z_phot) / z_phot_err, z_other (other minima within 6 in -2 ln likelihood and more than 3 errors away), and quality words
      z_prior_tension    |z_pull| above 3: a wrong host, a wrong photometric redshift, or no SN Ia
      z_ambiguous        z_other is not empty: the errors describe one minimum only
    ndof counts the prior as a measurement.  The prior is Gaussian: for a photometric redshift with several peaks fit each of them.
    Only supernovae of type Ia: another type is fitted too, at a wrong redshift.
    LSST wide-survey curves above z = 0.4 with an error of 0.04 (1 + z): z scatters by 1.9 times its error, one in twenty beyond 4 errors, because the
    curve fits at two redshifts.  They are compared by their likelihood, with ln det of the covariance: by chi2 alone, which prefers the redshift where
    the model's errors are large, it was 2.9 times and one in ten (349 SYNTHETIC curves).  For a population fit salt_redshift_scan keeps both.
    REAL DES supernovae with real photometric redshifts (1,378): z scatters by 1.27 of its error and 7 % lie beyond 3 errors; the scan has 1.01 and 2.5 %.
    For large samples with z_phot_err up to about 0.02 (1 + z), salt_z_response(..., z_err=z_phot_err) gives the same numbers in a third of the time."""
    if z_phot is None or z_phot_err is None or not np.isfinite([z_phot, z_phot_err]).all() or z_phot <= 0 or z_phot_err <= 0:
        raise ValueError("need a positive finite z_phot and z_phot_err")
    from scipy.stats import chi2 as chi2_law
    import sncosmo
    kw = dict(model=model, version=version, phase=phase, band_map=band_map, magsys=magsys, mw_law=mw_law, mw_rv=mw_rv, rest_wave=rest_wave, night=night, faint=faint)
    lim = (max(0.2 * z_phot, z_phot - 5 * z_phot_err), z_phot + 5 * z_phot_err)
    rows, _ = _salt_rows(t, band_map, magsys)

    def supported(r, lo, hi):
        """Epochs of the fit r whose bands stay inside the model from redshift lo to hi."""
        d = rows[rows["_sncandler_row"].isin(r["rows_used"])]
        ends = [_salt_model(model, version, z, ebv_sf11, mw_law, mw_rv) for z in (lo, hi)]
        ok = {b: all(bool(x.bandoverlap(sncosmo.get_bandpass(b))) for x in ends) for b in d.band.unique()}
        q = (d.mjd - r["t0"]) / (1 + lo)                    # and whose phases do, with room for the date to move
        return d[d.band.map(ok).astype(bool) & q.between(-19, 47)].reset_index(drop=True)

    out = dict(converged=False, quality="no_fit", z_phot=float(z_phot), z_phot_err=float(z_phot_err), z_other=[])
    sol, last = [], None
    for a in (0.0, -1.5, 1.5):                              # colour and redshift can trade places: look on both sides
        z = float(np.clip(z_phot + a * z_phot_err, lim[0] * 1.001, lim[1] * 0.999))
        r = fit_salt(t, z, ebv_sf11, t0=t0 if last is None else last["t0"], **kw)
        if not r["converged"]:
            if a == 0:
                last = None
                first = r
            continue
        last = last or r
        for reach in (2.5, 1.0, 0.3):                       # the same points for the three starts, inside the model at every redshift allowed
            span = max(lim[0], z_phot - reach * z_phot_err), min(lim[1], z_phot + reach * z_phot_err)
            d = supported(last, *span)
            if d.band.nunique() > 1 and len(d) > 5:
                break
        else:
            continue
        m = _salt_model(model, version, z, ebv_sf11, mw_law, mw_rv, night)
        p, C, c2, total, good = _salt_z_prior(d, m, (np.clip(z, *span), r["t0"], r["x0"], r["x1"], r["c"]), z_phot, z_phot_err, span)
        if good:
            sol.append((total, p, C))
    if not sol:
        return out | {"reason": (last or first)["reason"] or "no solution with the redshift free"}
    best = min(sol, key=lambda q: q[0])
    p, C, good = best[1], best[2], False
    for _ in range(6):                                      # points and bands follow the redshift
        r = fit_salt(t, float(p[0]), ebv_sf11, t0=float(p[1]), **kw)
        if not r["converged"]:
            return out | {"reason": f"at z = {p[0]:.4f}: {r['reason']}"}
        e = float(np.sqrt(C[0, 0]))
        span = max(lim[0], p[0] - 4 * e), min(lim[1], p[0] + 4 * e)
        d = supported(r, *span)
        if d.band.nunique() < 2 or len(d) < 6:
            return out | {"reason": "fewer than 6 points or 2 bands stay inside the model over the range of redshifts"}
        old = p
        m = _salt_model(model, version, float(p[0]), ebv_sf11, mw_law, mw_rv, night)
        p, C, c2, total, good = _salt_z_prior(d, m, p, z_phot, z_phot_err, span)
        if not good:
            return out | {"reason": "no solution with the redshift free"}
        if abs(p[0] - old[0]) < 0.1 * np.sqrt(C[0, 0]):
            break
    x0 = p[2]
    edges = {"z": lim, "x1": SALT_BOUNDS["x1"], "c": SALT_BOUNDS["c"]}
    bound = [q for q, i in (("z", 0), ("x1", 3), ("c", 4)) if min(p[i] - edges[q][0], edges[q][1] - p[i]) < 0.01 * (edges[q][1] - edges[q][0])]
    bound += [q for q in r["bound_params"] if q not in bound]
    lost = [("z", "t0", "x0", "x1", "c").index(q) for q in bound]
    C[lost], C[:, lost] = np.nan, np.nan                    # as in fit_salt: a parameter on its limit has no error
    e = np.sqrt(np.diag(C))
    k, scale = [0, 2, 3, 4], np.array([1, -2.5 / np.log(10) / x0, 1, 1])
    Cz = C[np.ix_(k, k)] * np.outer(scale, scale)
    other = sorted({round(float(q[1][0]), 4) for q in sol if q[0] < best[0] + 6 and abs(q[1][0] - p[0]) > 3 * np.sqrt(q[2][0, 0])})
    m.set(z=p[0], t0=p[1], x0=p[2], x1=p[3], c=p[4])
    pull, ndof, inner = (p[0] - z_phot) / z_phot_err, len(d) - 4, _within_nights(d, m, m.night)[0]
    total = float(c2 + inner + pull ** 2)
    why = [f"at_bound:{','.join(bound)}"] * bool(bound) + [w for w in r["quality"].split(";") if w != "ok" and not w.startswith("at_bound")]
    why += [w for w, q in (("z_prior_tension", abs(pull) > 3), ("z_ambiguous", bool(other))) if q]
    used = sorted(d.band.unique())
    return r | out | dict(converged=True, reason="", quality=";".join(why) or "ok", z=float(p[0]), z_err=float(e[0]), z_pull=float(pull), z_other=other,
                          z_hel=float(p[0]), t0=float(p[1]), t0_err=float(e[1]), x0=float(x0), x1=float(p[3]), c=float(p[4]),
                          mB=10.635 - 2.5 * np.log10(x0) - 0.27, cov=Cz[1:, 1:], cov_z=Cz, cov_z_order=("z", "mB", "x1", "c"),
                          cov_fit=C, cov_fit_order=("z", "t0", "x0", "x1", "c"), chi2=total, ndof=ndof, chi2_prob=float(chi2_law.sf(total, ndof)),
                          at_bound=bool(bound), bound_params=bound, n=len(d), bands=used, bands_dropped=sorted({*r["bands_dropped"], *(set(r["bands"]) - set(used))}),
                          rows_used=d["_sncandler_row"].astype(int).tolist())


def template_light(t, fit, *, band_map=None, magsys=None):
    """How much of the supernova is in the reference image, from the dates of that image, and what this does to a SALT fit.

    t: flux table with template_mjd_min and template_mjd_max (template_mjd_mean if known), as read_lsst returns for Rubin detections.
    fit: the fit_salt result of t; band_map and magsys as they were given to it.  An image taken while the supernova shone removes a constant
    from every flux of its band: the mean of the supernova's own light over the dates of the image.  Here the model minus that mean is
    fitted to the same points, with SALT's errors, so the fluxes are explained as they are.
    Returns share (largest of the bands, as a fraction of its peak), table (per band and image: dates, rest phases, flux, share, and
    share_max if all its visits had been taken at the worst date), corrected (t0, x0, mB, x1, c, cov, chi2, ndof), bias (fit minus corrected in mB,
    x1, c), notes.  400 SYNTHETIC LSST curves at z = .1 (50 of them have no fit): 1 to 5 % of the peak in the image moves mB by .02 and x1 by -.17,
    5 to 15 % by .08 and -1.1, 15 to 40 % by .19 and -3.2, and a third of those with 5 to 15 % show no other fault.  Corrected, mB is right to .01
    and x1 to .1 (rms) up to 40 %; above that 109 of 117 are right and the others are noted as lying on a limit.  Without light nothing moves.
    Rows without dates (forced fluxes without a detection) take those of the nearest dated row of their band.
    Not seen: light of an earlier variable at the position.  A supernova that was wholly in the image has no fit to start from."""
    from scipy.optimize import least_squares
    out, notes = dict(share=np.nan, table=None, bias=None, corrected=None, reason=""), []
    keys = [k for k in ("template_mjd_min", "template_mjd_mean", "template_mjd_max") if k in t]
    if not {"template_mjd_min", "template_mjd_max"} <= set(keys):
        return out | dict(reason="no dates of the reference image: columns template_mjd_min and template_mjd_max", notes=notes)
    if not fit.get("converged"):
        return out | dict(reason="needs a converged fit", notes=notes)
    d, _ = _salt_rows(t, band_map, magsys)
    d = d[d.band.isin(fit["bands"])].sort_values("mjd", kind="stable")
    d[keys] = d[keys].mask(d[keys].isna().any(axis=1)).groupby(d.band, observed=True).transform(lambda v: v.ffill().bfill())
    blank = d[keys].isna().any(axis=1)
    if blank.any():
        notes.append("no reference dates in " + ", ".join(sorted(d.band[blank].astype(str).unique())))
        d = d[~blank]
    several = d.groupby("band", observed=True)[keys[0]].nunique()
    if (several > 1).any():
        notes.append(f"the reference image changes within the light curve in {', '.join(map(str, several.index[several > 1]))}")
    if d.band.nunique() < 2:
        return out | dict(reason="fewer than two bands with reference dates", notes=notes)
    m = _salt_model(fit["model"], fit["model_version"], fit["z_hel"], fit["ebv_sf11"], fit["mw_law"], fit["mw_rv"], fit["night"])
    k, unit = [m.param_names.index(q) for q in ("t0", "x0", "x1", "c")], np.array([1, fit["x0"], 1, 1])

    def solve(p):
        """Least squares from p (x0 in units of the first fit) with the covariance taken again at each solution."""
        for _ in range(8):
            x = d[((d.mjd - p[0]) / (1 + fit["z_hel"])).between(*fit["phase"])]
            if len(x) < 6 or x.band.nunique() < 2:
                return None
            groups, noise = _template_groups(x), flux_covariance(x)
            y, col = x.flux.to_numpy(float), [x[q].to_numpy(v) for q, v in (("band", str), ("mjd", float), ("zp", float), ("zpsys", str))]

            def model(q):
                m.parameters[k] = q * unit
                f = m.bandflux(*col)
                for rows, b, zp, system, dates, w in groups:
                    f[rows] -= w @ _late_flux(m, b, (dates - q[0]) / (1 + fit["z_hel"]), zp, system)
                return f
            m.parameters[k] = p * unit
            C = (np.diag(x.flux_err.to_numpy(float) ** 2) if noise is None else noise) + m.bandfluxcov(*col)[1]
            root = np.linalg.cholesky(np.linalg.inv(C)).T
            r = least_squares(lambda q: root @ (y - model(q)), p, x_scale=[1, 0.1, 0.3, 0.03],
                              bounds=np.transpose([(p[0] - 10, p[0] + 10), (1e-4, np.inf), SALT_BOUNDS["x1"], SALT_BOUNDS["c"]]))
            cov = np.linalg.pinv(r.jac.T @ r.jac)
            step, p = np.abs(r.x - p) / np.sqrt(np.diag(cov)), r.x
            if step.max() < 0.1:
                break
        m.parameters[k] = p * unit
        return 2 * r.cost, p * unit, cov * np.outer(unit, unit), len(x)
    first = np.array([fit["t0"], 1.0, np.clip(fit["x1"], -4.9, 4.9), np.clip(fit["c"], -0.9, 1.9)])
    try:
        tried = [q for q in (solve(p) for p in (first, first * [1, 1, 0, 0], first * [1, 1, 0, 0] + [5, 0, 0, 0])) if q]
    except np.linalg.LinAlgError:
        tried = []
    if not tried:
        return out | dict(reason="no solution with the light of the reference image in the model", notes=notes)
    best = min(tried, key=lambda q: q[0] / max(q[3] - 4, 1))
    v, J = best[1], np.diag([-2.5 / np.log(10) / best[1][1], 1.0, 1.0])
    m.parameters[k] = v
    table = _template_shares(d, m)
    corrected = dict(t0=float(v[0]), x0=float(v[1]), mB=float(10.635 - 2.5 * np.log10(v[1]) - 0.27), x1=float(v[2]), c=float(v[3]), cov=J @ best[2][1:, 1:] @ J, chi2=float(best[0]), ndof=best[3] - 4)
    if min(v[2] + 5, 5 - v[2], v[3] + 1, 2 - v[3]) < 0.02:
        notes.append("the corrected fit lies on a limit of x1 or c")
    return out | dict(share=float(table.share.max()), table=table, corrected=corrected, bias={q: float(fit[q] - corrected[q]) for q in ("mB", "x1", "c")}, notes=notes)


def _expand(d, r, m):
    """Linear response of the fit r to its redshift at fixed photometry d.  Returns (d(t0, mB, x1, c)/dz, information of the light curve on the
    redshift, its gradient there).  A = dmodel/d(t0, x0, x1, c), g = dmodel/dz, W the inverse covariance of the fit: the solution moves by
    -(A'WA)^-1 A'W g, and what is left of g after that is what tells the redshift."""
    best = np.array([r["z_hel"], r["t0"], r["x0"], r["x1"], r["c"]], float)
    k = [m.param_names.index(q) for q in ("z", "t0", "x0", "x1", "c")]
    b, x, zp, ms = d.band.to_numpy(str), d.mjd.to_numpy(float), d.zp.to_numpy(float), d.zpsys.to_numpy(str)

    def flux(p):
        m.parameters[k] = p
        return m.bandflux(b, x, zp, ms)
    D = []
    for i, h in enumerate((5e-4 * (1 + best[0]), 0.05, 0.01 * best[2], 0.05, 0.005)):
        e, ends = np.eye(5)[i] * h, []
        for q in (e, -e, 0 * e):                             # a band at the edge of the model allows a step to one side only
            try:
                ends.append((flux(best + q), q[i]))
            except ValueError:
                pass
        D.append((ends[0][0] - ends[1][0]) / (ends[0][1] - ends[1][1]))
    left = d.flux.to_numpy(float) - flux(best)
    noise = flux_covariance(d)
    W = np.linalg.pinv((np.diag(d.flux_err.to_numpy(float) ** 2) if noise is None else noise) + m.bandfluxcov(b, x, zp, ms)[1], hermitian=True)
    s = np.array([1, best[2], 1, 1])                         # x0 in units of its value keeps the matrix well scaled
    g, A = D[0], np.array(D[1:]).T * s
    move = np.linalg.solve(A.T @ W @ A, A.T @ W @ g)
    rest = g - A @ move
    move = -s * move
    return np.array([move[0], -2.5 / np.log(10) * move[1] / best[2], move[2], move[3]]), float(rest @ W @ rest), float(rest @ W @ left)


def _solve_at(light, y, noise, p):
    """Least squares of (t0, x0, x1, c) at one redshift, from p.  Returns (p, covariance, chi2, ln det of the flux covariance) or None.
    The covariance of the fluxes, with the model's own errors, is taken again at every step, as fit_salt does between its passes."""
    p, last, share = np.array(p, float), None, 1.0
    for i in range(40):
        f, A = light.slopes(p)
        try:
            root = np.linalg.cholesky(noise + light.covariance(p, f))
            s = np.array([1, p[1], 1, 1])
            a, r = np.linalg.solve(root, A * s), np.linalg.solve(root, y - f)
            C = np.linalg.inv(a.T @ a)
        except np.linalg.LinAlgError:
            return None
        if not (np.isfinite(C).all() and (np.diag(C) > 0).all()):
            return None
        step = C @ (a.T @ r)
        size = float(np.abs(step / np.sqrt(np.diag(C))).max())
        if size < 0.03 or (i > 15 and size < 0.3):
            return p, C * np.outer(s, s), float(r @ r), 2 * float(np.log(np.diag(root)).sum())
        step *= min(1.0, 3.0 / abs(step[0]) if step[0] else 1.0, 0.5 / abs(step[1]) if step[1] else 1.0, 2.0 / abs(step[2]) if step[2] else 1.0, 0.3 / abs(step[3]) if step[3] else 1.0)
        if last is not None and i > 3 and float(last @ np.linalg.solve(C, step)) < 0:          # it turns back: the errors of the model change with the solution
            share = max(0.5 * share, 0.05)
        last, p = step, p + s * step * share
        if not (p[1] > 0 and abs(p[2]) < 15 and abs(p[3]) < 4):
            return None
    return None


def _where_two_bands_hold(rows, m, z, lo, hi):
    """The range of redshifts around z, inside (lo, hi), over which two filters and six points stay inside the model m: a faint host with a redshift error
    of 0.9 asks for z = 4, where no band is left."""
    import sncosmo
    source, span = m.source, {}
    for b in rows.band.unique():
        q = sncosmo.get_bandpass(b)
        span[b] = q.maxwave() / source.maxwave() - 1, q.minwave() / source.minwave() - 1
    first, last = (rows.band.map({b: v[k] for b, v in span.items()}).astype(float) for k in (0, 1))
    enough = lambda k: rows.band[k].map(_filter_of).nunique() > 1 and _band_nights(rows[k], m.night) > 5          # noqa: E731
    top = next((min(hi, e) for e in sorted({hi, *last[last < hi]}, reverse=True) if enough((first < z) & (last >= e))), hi)
    low = next((max(lo, e) for e in sorted({lo, *first[first > lo]}) if enough((first <= e) & (last > z))), lo)
    return low + 1e-4 * (low > lo), top - 1e-4 * (top < hi)


def salt_redshift_scan(t, z_phot, z_phot_err, ebv_sf11, *, reach=4.0, step=0.01, t0=None, **options):
    """What the light curve says about every redshift that z_phot +- z_phot_err allows: one SALT fit per redshift, to the same points.

    A single error of the redshift (salt_z_response, fit_salt_photoz) is too small when z_phot_err is large: the light curve often fits at a second
    redshift too, and the fit does not move in proportion to the redshift.  This table leaves nothing out.  Give it to popfit.photoz_alternatives
    or redshift_alternatives as scan=.
    z_phot, z_phot_err  heliocentric.  reach: the scan ends at so many errors; step: distance of the redshifts, times 1 + z
    options   those of fit_salt
    Returns ok, reason and
      z (K,)          the redshifts
      lnl (K,)        ln of the likelihood of the light curve at each, integrated over date, mB, x1 and c.  The photometric redshift is NOT in it
      y (K, 3), cov (K, 3, 3)   mB, x1, c of the fit there, and their covariance
      fit             fit_salt at z_phot: cut the sample on it
      z_best, z_low, z_high     mode and 68 % interval of lnl with the Gaussian z_phot; share_far: probability more than 3 z_phot_err away
      bands, n        bands and points used: those that stay inside the model at every redshift scanned
    """
    if not (np.isfinite([z_phot, z_phot_err]).all() and z_phot > 0 and z_phot_err > 0 and reach > 0 and 0 < step < 0.05):
        raise ValueError("need a positive finite z_phot and z_phot_err, reach above 0, and step below 0.05")
    import sncosmo
    out = dict(ok=False, reason="", z=None, lnl=None, y=None, cov=None, fit=None)
    r = fit_salt(t, z_phot, ebv_sf11, t0=t0, **options)
    out["fit"] = r
    if not r["converged"]:
        return out | dict(reason=r["reason"])
    if not (abs(r["x1"]) < 4.9 and -0.98 < r["c"] < 1.98):
        return out | dict(reason=f"no scan from a fit on its limit: {r['quality']}")
    rows, _ = _salt_rows(t, options.get("band_map"), options.get("magsys"))
    rows = rows[rows["_sncandler_row"].isin(r["rows_used"])]
    model = lambda z: _salt_model(r["model"], r["model_version"], z, ebv_sf11, r["mw_law"], r["mw_rv"], r["night"])          # noqa: E731
    lo, hi = _where_two_bands_hold(rows, model(z_phot), z_phot, max(0.2 * z_phot, z_phot - reach * z_phot_err), z_phot + reach * z_phot_err)
    for turn in range(2):                                   # the second time over the redshifts that are left, with the bands that hold there
        ends = [model(z) for z in (lo, hi)]
        d = rows[rows.band.map({b: all(bool(e.bandoverlap(sncosmo.get_bandpass(b))) for e in ends) for b in rows.band.unique()}).astype(bool)]
        d = d[((d.mjd - r["t0"]) / (1 + lo)).between(-17, 45) & ((d.mjd - r["t0"]) / (1 + hi)).between(-17, 45)]
        if d.band.map(_filter_of).nunique() < 2 or _band_nights(d, r["night"]) < 6:
            return out | dict(reason="fewer than 6 points or 2 bands stay inside the model over the range of redshifts")
        d = _by_night(d, r["night"])
        cols = _columns(d)
        y, noise = d.flux.to_numpy(float), flux_covariance(d)
        noise = np.diag(d.flux_err.to_numpy(float) ** 2) if noise is None else noise
        h = min(step * (1 + z_phot), (hi - lo) / 16)       # a nearby supernova can know its redshift better than one step
        below, above = max(int(np.ceil((z_phot - lo) / h)), 2), max(int(np.ceil((hi - z_phot) / h)), 2)
        z = np.r_[np.linspace(lo, z_phot, below + 1), np.linspace(z_phot, hi, above + 1)[1:]]
        fits = [None] * len(z)
        for way in (range(below, -1, -1), range(below + 1, len(z))):
            back = [] if way.step == -1 else [below]         # solutions behind this one
            back = [i for i in back if fits[i]]
            for i in way:
                light = model(z[i]).light(*cols)
                start = np.array([r["t0"], r["x0"], r["x1"], r["c"]]) if not back else fits[back[-1]][0].copy()
                if len(back) > 1:                          # go on in a straight line
                    a, b = back[-2:]
                    start = start + (fits[b][0] - fits[a][0]) * (z[i] - z[b]) / (z[b] - z[a])
                    start[1] = max(start[1], 0.3 * fits[b][0][1])
                fits[i] = _solve_at(light, y, noise, start) or (_solve_at(light, y, noise, fits[back[-1]][0]) if back else None)
                if fits[i]:
                    back.append(i)
        good = np.array([f is not None for f in fits])
        if good.sum() < 5 or not good[below]:
            return out | dict(reason="no solution at most of the redshifts")
        z, fits = z[good], [f for f in fits if f]
        J = [np.diag([1.0, -2.5 / np.log(10) / f[0][1], 1.0, 1.0]) for f in fits]
        C = np.array([a @ f[1] @ a for a, f in zip(J, fits)])
        lnl = np.array([-0.5 * (f[2] + f[3]) for f in fits]) + 0.5 * np.linalg.slogdet(C)[1]
        lnl -= lnl.max()
        post = lnl - 0.5 * ((z - z_phot) / z_phot_err) ** 2
        near = np.flatnonzero(post > post.max() - 15)
        a, b = z[max(near[0] - 1, 0)], z[min(near[-1] + 1, len(z) - 1)]
        if turn or (a <= z[0] and b >= z[-1]):
            break
        lo, hi = min(a, z_phot - 0.1 * z_phot_err), max(b, z_phot + 0.1 * z_phot_err)                  # z_phot stays inside: the sample is cut there
    q = np.array([f[0] for f in fits])
    values = np.column_stack([10.635 - 2.5 * np.log10(q[:, 1]) - 0.27, q[:, 2], q[:, 3]])
    fine = np.linspace(z[0], z[-1], 2001)
    p = np.exp(_between(z, post, fine) - post.max())
    c = np.cumsum(p) / p.sum()
    low, high = np.interp([0.1587, 0.8413], c, fine)
    return out | dict(ok=True, z=z, lnl=lnl, y=values, cov=C[:, 1:, 1:], t0=q[:, 0], chi2=np.array([f[2] for f in fits]), z_best=float(fine[np.argmax(p)]), z_low=float(low), z_high=float(high),
                      share_far=float(p[np.abs(fine - z_phot) > 3 * z_phot_err].sum() / p.sum()), bands=sorted(d.band.unique()), n=len(d))


def _between(x, y, at):
    from scipy.interpolate import Akima1DInterpolator
    return Akima1DInterpolator(x, y)(np.clip(at, x[0], x[-1]))


def salt_z_response(t, z_hel, ebv_sf11, dz=None, *, z_err=None, **options):
    """How a SALT fit moves when the redshift moves, and what the light curve itself says about the redshift.

    Runs fit_salt (options are passed on) and expands the model about the solution at fixed photometry.  Returns ok, reason and
      z, fit             the redshift of the expansion and fit_salt's result there
      dy_dz (3,)         d(mB, x1, c)/dz, dt0_dz the same for the date.  The fit at another redshift z' is y + dy_dz (z' - z)
      z_lc, z_lc_err     the redshift the light curve alone prefers, with date, brightness, width and colour free and no prior on them
    Without z_err the expansion is at z_hel.  With z_err, the Gaussian error of a photometric z_hel, it moves to the redshift where prior and
    light curve agree best, and photoz holds z, z_err, mB, x1, c and cov_z as fit_salt_photoz gives them, in two or three fits.  It looks for one
    minimum only: fit_salt_photoz also starts from both sides and says when there is another one.
    For candidate redshifts z_k of weight w_k (a redshift PDF, several possible hosts) use y + dy_dz (z_k - z) and the weights
    w_k exp(-0.5 ((z_k - z_lc) / z_lc_err)^2); without the last factor they leave out what the light curve knows.  Use either photoz or
    the weights: both hold the prior.
    Only for redshifts within about 0.02 (1 + z).  Further away z_lc_err is 1.5 to 2.5 times too small and a second minimum is missed: in a population
    fit that moved a step of 0.04 mag by -0.048 +- 0.005 (tests/validate_chain.py).  salt_redshift_scan fits every redshift instead: +0.003 +- 0.002.
    dz: refit at z -+ dz as well (0.01 (1 + z) is a good step); y_minus, y_plus and dy_dz_refit.
    Checked on SYNTHETIC curves (LSST at z .1-.8, Roman at z .6-1.7).  Against refits, the median dy_dz agrees to .04 in mB, .2 in x1 and .03 in c;
    single refits differ by .1, 1 and .1 because points enter and leave.  Typical values are (.2, 2.5, -1.5) for LSST and (.2, .6, -.8) for
    Roman.  z_lc_err is .008 to .010 (1 + z), and z_lc scatters by .8 to 1.06 of it.  photoz with z_err = .02 (1 + z), 599 curves: z, mB, x1 and c scatter
    by .97 to 1.12 of their errors; the same as fit_salt_photoz within half an error in 193 of 198, in a third of the time.  With .05 (1 + z) the light
    curve can fit at a second redshift too: 15 of 182 differ, and z has tails (rms 1.4 to 3.3 errors, 1.0 to 1.8 in fit_salt_photoz): use that."""
    if z_err is not None and not (np.isfinite(z_err) and z_err > 0):
        raise ValueError("z_err must be positive")
    out = dict(ok=False, reason="", z=float(z_hel), fit=None, dy_dz=np.full(3, np.nan), dt0_dz=np.nan, z_lc=np.nan, z_lc_err=np.nan, photoz=None)
    z, kw = float(z_hel), dict(options)
    rows, _ = _salt_rows(t, options.get("band_map"), options.get("magsys"))
    for i in range(10):
        r = fit_salt(t, z, ebv_sf11, **kw)
        out.update(z=z, fit=r)
        if not r["converged"] or r["at_bound"]:
            return out | dict(reason=r["reason"] or f"no response at a limit of the fit: {r['quality']}")
        d = _by_night(rows[rows["_sncandler_row"].isin(r["rows_used"])], r["night"]).sort_values("mjd", kind="stable")
        m = _salt_model(r["model"], r["model_version"], z, ebv_sf11, r["mw_law"], r["mw_rv"], r["night"])
        try:
            J, info, slope = _expand(d, r, m)
        except (ValueError, np.linalg.LinAlgError) as e:     # a band leaves the model within the step
            return out | dict(reason=str(e))
        out.update(dy_dz=J[1:], dt0_dz=float(J[0]))
        if info > 0:
            out.update(z_lc=z + slope / info, z_lc_err=info ** -0.5)
        if z_err is None:
            break
        var = 1 / (z_err ** -2 + max(info, 0))
        step = var * (slope + (z_hel - z) / z_err ** 2)
        if abs(step) < (0.2 if i < 5 else 0.6) * np.sqrt(var):
            j = np.r_[1.0, J[1:]]
            C = var * np.outer(j, j)
            C[1:, 1:] += r["cov"]
            y = np.array([z, r["mB"], r["x1"], r["c"]]) + j * step
            out["photoz"] = dict(zip(("z", "mB", "x1", "c"), map(float, y))) | dict(z_err=float(np.sqrt(var)), z_pull=float((y[0] - z_hel) / z_err), cov_z=C, cov_z_order=("z", "mB", "x1", "c"))
            break
        step *= 1 if i < 3 else 0.5                          # points that enter and leave can make it swing to and fro
        new = float(np.clip(z + step, max(0.2 * z_hel, z_hel - 5 * z_err), z_hel + 5 * z_err))
        z, kw["t0"] = new, r["t0"] + float(J[0]) * (new - z)
    else:
        return out | dict(reason="the redshift did not settle: points or bands enter and leave the fit")
    if dz is not None:
        ends = [fit_salt(t.iloc[r["rows_used"]], z + q * dz, ebv_sf11, **kw | dict(t0=r["t0"] + q * dz * float(J[0]))) for q in (-1, 1)]
        if not all(q["converged"] and not q["at_bound"] for q in ends):
            return out | dict(reason=f"no fit at z -+ {dz:g}: " + "; ".join(q["reason"] or q["quality"] for q in ends))
        if any(q["bands"] != r["bands"] for q in ends):
            return out | dict(reason=f"a band leaves the model within {dz:g} of the redshift: choose rest_wave to keep the bands fixed")
        lo, hi = (np.array([q["mB"], q["x1"], q["c"]]) for q in ends)
        out.update(y_minus=lo, y_plus=hi, dy_dz_refit=(hi - lo) / (2 * dz))
    return out | dict(ok=True)

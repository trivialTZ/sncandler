"""Read supernova light curves from different releases into one flux table, clean forced photometry, and fit SALT.

Common table: mjd, band, flux, flux_err, zp, with flux = 10^(-0.4 (mag - zp)).  For a non-AB or mixed system give
zpsys per row. Negative fluxes are kept. Bands keep the release's own names until mapped explicitly.
"""
from __future__ import annotations

import gzip
import io
import re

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


class SnanaFits:
    """SNANA FITS pair (X_HEAD.FITS, X_PHOT.FITS): len(), header(i), lightcurve(i), index(snid)."""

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
                d = h[1].data
                return {k: (np.char.strip(np.asarray(d[k]).astype(str)) if d[k].dtype.kind in "SU" else np.asarray(d[k]).astype(d[k].dtype.newbyteorder("=")))
                        for k in d.names}
        self.head, self.phot = cols(head), cols(phot)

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
        if not 0 <= a <= b <= len(p["MJD"]):
            raise ValueError(f"row {i}: invalid PTROBS_MIN/MAX {a + 1}/{b} for {len(p['MJD'])} photometry rows")
        band = next(c for c in ("BAND", "FLT", "FILTER") if c in p)
        t = pd.DataFrame({"mjd": p["MJD"][a:b].astype(float), "band": p[band][a:b], "flux": p["FLUXCAL"][a:b].astype(float), "flux_err": p["FLUXCALERR"][a:b].astype(float), "zp": zp})
        if "PHOTFLAG" in p:
            t["flag"] = p["PHOTFLAG"][a:b]
        t = t[(t.band != "-") & (t.mjd > 0)]
        systems = {key: p[key][a:b][t.index] for key in ("ZPSYS", "MAGSYS") if key in p}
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


def nightly(t, gap=0.5):
    """Inverse-variance means of visits closer than gap days, per band, zero point and magnitude system.  The error is the larger of formal and
    scatter-based, for pairs too: where the errors of the visits are right that is 1.2 times too large (rms) for 2 or 3 visits.
    Baseline epochs and rows good_rows drops are counted in .attrs['rows_dropped']. When a shared baseline error is
    given, keep groups separate, weight by independent errors and propagate the common term once per group."""
    t, lost, keys = _fit_rows(t)
    has_system = "zpsys" in t or "magsys" in t
    t["zpsys"] = magnitude_systems(t)
    out = []
    for (b, zp, system, *group), x in t.groupby(["band", "zp", "zpsys", *keys], observed=True):
        x = x.sort_values("mjd")
        k = (x.mjd.diff().fillna(0) > gap).cumsum()
        for _, v in x.groupby(k):
            w = 1 / (v.flux_err_independent if keys else v.flux_err) ** 2
            m = (w * v.flux).sum() / w.sum()
            chi = ((v.flux - m) ** 2 * w).sum() / max(len(v) - 1, 1)
            e = np.sqrt(max(chi, 1.0) / w.sum())
            base = (w * v.baseline_err).sum() / w.sum() if keys else 0.
            out.append(((w * v.mjd).sum() / w.sum(), b, m, np.hypot(e, base), zp, len(v), system, *group, e, base))
    columns = ["mjd", "band", "flux", "flux_err", "zp", "n", "zpsys", *keys, "flux_err_independent", "baseline_err"]
    o = pd.DataFrame(out, columns=columns).sort_values("mjd").reset_index(drop=True)
    if not keys:
        o = o.drop(columns=["flux_err_independent", "baseline_err"])
    if not has_system:
        del o["zpsys"]
    o.attrs["rows_dropped"] = lost
    return o


# ------------------------------------------------------------------ SALT
SALT_BOUNDS = {"x1": (-5.0, 5.0), "c": (-1.0, 2.0)}
T0_REACH = 5.0            # days the maximum may move in one pass of the fit: with 15 some fits ran off to phases where the model is vague
USUAL = {"x1": 3.0, "c": 0.3}         # nearly every SN Ia is inside; the first points of a late curve, taken for the maximum, give a red or odd one
POOR_FIT = (-7.0, 3.0)    # log10 of the chi2 probability (ZTF DR2's cut) and chi2 per degree of freedom: with 150 points, errors 30 % too small alone fail the first


def _salt_from(d, m, z, t0, phase, min_points):
    """One SALT solution: fit, move the phase window to the new maximum, repeat until t0 stays.  Returns dict(reason) or the solution.
    Points at the edge of the window that come and go can move t0 to and fro for ever (ZTF20abglyot: 6 d, when three points on the
    rise fall outside).  So once t0 moves little (or after ten passes) points enter and stay, those less than 2 d from the end of the
    model's own range leave for good (its flux drops to zero there, and the step pins t0), and of two solutions for the same points
    the smaller chi2 stays."""
    import sncosmo
    from astropy.table import Table
    from scipy.stats import chi2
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
        if len(k) < min_points:
            return dict(reason=f"{len(k)} points in the phase window", n=len(k), bands=bands)
        if len(bands) < 2:
            return dict(reason=f"one band ({bands[0]}): colour, and with it mB, cannot be measured", n=len(k), bands=bands)
        tab = Table({"time": k.mjd.to_numpy(float), "band": k.band.to_numpy(str), "flux": k.flux.to_numpy(float), "fluxerr": k.flux_err.to_numpy(float),
                     "zp": k.zp.to_numpy(float), "zpsys": k.zpsys.to_numpy(str)})
        cov = flux_covariance(k)
        if cov is not None:
            tab["fluxcov"] = cov
        m.set(t0=t0)
        try:
            r, f = sncosmo.fit_lc(tab, m, ["t0", "x0", "x1", "c"], bounds=SALT_BOUNDS | {"t0": (t0 - T0_REACH, t0 + T0_REACH)}, modelcov=True, guess_t0=False, guess_amplitude=True)
        except (sncosmo.fitting.DataQualityError, np.linalg.LinAlgError, RuntimeError) as e:
            return dict(reason=f"{type(e).__name__}: {e}", n=len(k), bands=bands)
        move, t0 = float(f.get("t0")) - t0, float(f.get("t0"))
        if same and abs(move) < T0_REACH - 0.3:
            if last.chisq < r.chisq:
                r, t0 = last, float(last.parameters[last.param_names.index("t0")])
            move = 0.0
        last = r
        if abs(move) < 0.02:
            break
    v, C = dict(zip(r.param_names, map(float, r.parameters))), r.covariance
    if not r.success or C is None:
        return dict(reason=r.message, n=len(k), bands=bands)
    if not np.isfinite(r.chisq) or r.ndof <= 0 or not all(np.isfinite(v[x]) for x in ("t0", "x0", "x1", "c")):
        return dict(reason="invalid fit parameters, chi2 or degrees of freedom", n=len(k), bands=bands)
    try:
        C = check_covariance(C, "SALT fit covariance")
    except ValueError as e:
        return dict(reason=str(e), n=len(k), bands=bands)
    if not v["x0"] > 0:
        return dict(reason="the best amplitude is not positive: no supernova at that date", n=len(k), bands=bands)
    q = [r.vparam_names.index(x) for x in ("t0", "x0", "x1", "c")]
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
    logp = float(chi2.logsf(r.chisq, r.ndof) / np.log(10))
    bound = [x for x, (lo, hi) in SALT_BOUNDS.items() if min(v[x] - lo, hi - v[x]) < 0.01 * (hi - lo)] + (["t0"] if abs(move) > 0.99 * T0_REACH or not C[q[0], q[0]] > 1e-4 else [])
    return dict(reason="", n=len(k), bands=bands, v=v, cov=C[np.ix_(q, q)], chi2=float(r.chisq), ndof=int(r.ndof), bound=bound, settled=settled,
                rows_used=k["_sncandler_row"].astype(int).tolist(), last=float(p.max()),
                n_outside_phase=int((keep & ~inside).sum()), n_missing_phase=missing,
                logp=logp, poor=logp < POOR_FIT[0] and r.chisq > POOR_FIT[1] * r.ndof, first=float(p.min()), rise=rise, near=bool(p.between(-10, 5).any()),
                possible=bool(settled and not (wrong.any() and np.ptp(d.mjd[wrong]) > 0.5)))


def _odd(r, times=1.0):
    """True for a solution that is no usual SN Ia (USUAL, colour limit times `times`): without a rise its date of maximum may be wrong."""
    return bool(r["bound"] or abs(r["v"]["x1"]) > USUAL["x1"] or abs(r["v"]["c"]) > times * USUAL["c"])


def fit_salt(t, z_hel, ebv_sf11, model="salt3", version=None, phase=(-15.0, 45.0), band_map=None, t0=None, min_points=5, magsys=None,
             *, mw_law="f99", mw_rv=3.1):
    """SALT fit with sncosmo at fixed heliocentric redshift.

    The model applies ebv_sf11 once as supplied, in the observer frame. Use uncorrected fluxes.
    mw_law is 'f99' (Fitzpatrick 1999, default) or 'ccm89' (Cardelli, Clayton & Mathis 1989).
    mw_rv defaults to 3.1. Match the survey convention before comparing fits.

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
      few_points         fewer than 7 points for 4 parameters
      no_point_near_maximum   nothing observed at -10..+5 rest days.  Doubtful, and its error of t0 is 1.8 times too small: 418 such
                         fits of REAL curves without their first days are off by 4.4 d in t0, .31 mag in mB, .13 in c and 1.0 in x1 (rms)
    at_bound (True or False) and bound_params repeat the first.

    Without t0 the fit starts at the brightest point above 5 sigma, passing over a spike (one night, one band).  Only if that solution is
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
    phase = np.asarray(phase, float)
    if phase.shape != (2,) or not np.all(np.isfinite(phase)) or phase[0] >= phase[1]:
        raise ValueError("phase must give two increasing finite limits in rest-frame days")
    if not isinstance(min_points, (int, np.integer)) or min_points < 5:
        raise ValueError("min_points must be an integer of at least 5 for four fitted parameters")
    d, lost, _ = _fit_rows(t.assign(_sncandler_row=np.arange(len(t))))
    if band_map:
        d["band"] = d.band.map(lambda b: band_map.get(b, b))
        if d.band.isna().any():
            lost["excluded by band_map"] = int(d.band.isna().sum())
            d = d[d.band.notna()].copy()
    d["zpsys"] = magnitude_systems(d, magsys)
    dust = sncosmo.F99Dust(r_v=mw_rv) if mw_law == "f99" else sncosmo.CCM89Dust()
    m = sncosmo.Model(sncosmo.get_source(model, version=version), effects=[dust], effect_names=["mw"], effect_frames=["obs"])
    m.set(z=z_hel, mwebv=ebv_sf11)
    if mw_law == "ccm89":
        m.set(mwr_v=mw_rv)
    sup, unknown, names, canonical = {}, [], {}, {}
    for b in d.band.unique():
        try:
            q = sncosmo.get_bandpass(b)
            sup[b] = bool(m.bandoverlap(q))         # same support used by sncosmo.fit_lc, including dust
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
               z_hel=float(z_hel), phase=tuple(map(float, phase)), mw_law=mw_law, mw_rv=float(mw_rv), ebv_sf11=float(ebv_sf11),
               cov_order=("mB", "x1", "c"), cov_fit_order=("t0", "x0", "x1", "c"))
    if getattr(t, "attrs", {}).get("error_floor"):
        out["error_floor"] = t.attrs["error_floor"]
    if not len(d):
        return out | {"reason": "no usable point" + (f": {model} does not cover {', '.join(out['bands_dropped'])} at this redshift" if out["bands_dropped"] else "")}
    d["_ab_scale"] = ab_flux_scale(d)
    starts = [t0]
    if t0 is None:
        s = d[d.flux > 5 * d.flux_err]
        if not len(s):
            return out | {"reason": "no point above 5 sigma to start from"}
        x, f, band = s.mjd.to_numpy(float), (s.flux * s["_ab_scale"]).to_numpy(float), s.band.to_numpy(str)
        seen = np.array([(((np.abs(x - a) > 0.5) | (band != c)) & (np.abs(x - a) < 15 * (1 + z_hel)) & (f > b / 3)).any() for a, b, c in zip(x, f, band)])
        x, f = (x[seen], f[seen]) if seen.any() else (x, f)                  # a spike: one night, one band, and nothing else near it a third as bright
        top, first = float(x[np.argmax(f)]), float(x.min())
        starts = [top] + [x - k * (1 + z_hel) for x in (top, first) for k in (0, 15, 30)]
    best, sol = None, []
    for i, x in enumerate(starts):
        if any(abs(x - y) < 5 for y in starts[:i]):
            continue
        r = _salt_from(d, m, z_hel, x, phase, min_points)
        best = best or r
        if "v" in r:
            sol.append(r)
        if i == 0 and "v" in r and r["possible"] and not (_odd(r) and (r["poor"] or not r["rise"])):
            break                             # other dates leave points out, and fewer points are always easier to fit: ask them only when this one looks wrong
    if not sol:
        return out | best
    most = max((r["n"] for r in sol if r["possible"]), default=0)
    sol = [r for r in sol if r["n"] >= 0.3 * most]            # a date that leaves out most of the points explains nothing, however well it fits the rest
    pool = [r for r in sol if r["rise"] and not r["poor"]] or sol              # a rise that was seen and fits goes before every date without one
    fits = [r for r in pool if r["possible"] and not r["bound"]] or [r for r in pool if r["possible"]] or pool
    good = [r for r in fits if not r["poor"]]                 # among fits that all fail the probability would prefer the one with few points
    best = max(good, key=lambda r: r["logp"]) if good else max(fits, key=lambda r: (r["n"], -r["chi2"]))
    v, full, bound = best["v"], best["cov"].copy(), best["bound"]
    i = [("t0", "x0", "x1", "c").index(q) for q in {*bound, *([] if best["settled"] else ["t0"])}]
    full[i], full[:, i] = np.nan, np.nan
    e = float(np.sqrt(best["cov"][0, 0]))
    other = sorted({round(r["v"]["t0"], 1) for r in sol if r["possible"] and not _odd(r, 2) and (r["rise"] or not best["rise"]) and abs(r["v"]["t0"] - v["t0"]) > max(3.0, 3 * e) and not r["poor"] and (r["logp"] > best["logp"] - 3 or r["n"] > best["n"])})
    why = [w for w, k in ((f"at_bound:{','.join(bound)}", bound), ("t0_ambiguous", bool(other) or not best["possible"] or (t0 is None and not best["rise"] and _odd(best, 2))), ("poor_fit", best["poor"]), ("few_points", best["n"] < 7),
                          ("no_point_near_maximum", not best["near"])) if k]
    J = np.diag([-2.5 / np.log(10) / v["x0"], 1.0, 1.0])
    C = np.array([[J[a, a] * full[a + 1, b + 1] * J[b, b] for b in range(3)] for a in range(3)])       # element by element: a nan stays in its own row
    return out | dict(converged=True, reason="", quality=";".join(why) or "ok", t0=v["t0"], t0_err=float(np.sqrt(full[0, 0])), cov_fit=full, x0=v["x0"], x1=v["x1"], c=v["c"],
                      mB=10.635 - 2.5 * np.log10(v["x0"]) - 0.27, cov=C, chi2=best["chi2"], ndof=best["ndof"], chi2_prob=10 ** best["logp"], n=best["n"],
                      bands=best["bands"], first_phase=best["first"], last_phase=best["last"], rows_used=best["rows_used"],
                      n_outside_phase=best["n_outside_phase"], n_missing_phase=best["n_missing_phase"],
                      t0_other=other, at_bound=bool(bound), bound_params=bound)

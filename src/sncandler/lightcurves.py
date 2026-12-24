"""Read supernova light curves from different releases into one flux table, clean forced photometry, and fit SALT.

Common table: mjd, band, flux, flux_err, zp, with flux = 10^(-0.4 (mag - zp)).  Negative fluxes are kept: dropping
them biases faint epochs.  Bands keep the release's own names; translate them with a map you write down.
"""
from __future__ import annotations

import gzip
import io
import re

import numpy as np
import pandas as pd


def _open(path):
    return gzip.open(path, "rt", errors="replace") if str(path).endswith(".gz") else open(path, errors="replace")


NOT_USABLE = frozenset({"no image", "off image", "masked", "bad pixel", "noise", "no MAGZP", "no baseline"})       # ztfimg.light_curve's reasons that spoil a flux


def good_rows(t):
    """Rows of a flux table that can be used, with a new index, and {reason: rows dropped}.

    Dropped: mjd, flux, flux_err or zp not finite; flux_err <= 0 (a sentinel, not an error); a 'usable' column that says False or,
    without one, a 'quality' text with one of NOT_USABLE.  Negative fluxes stay.  A 'flag' column is NOT read: its bits differ by survey."""
    c = [k for k in ("mjd", "flux", "flux_err", "zp") if k in t]
    x = {k: pd.to_numeric(t[k], errors="coerce").to_numpy(float) for k in c}
    finite = np.all([np.isfinite(v) for v in x.values()], axis=0)
    with np.errstate(invalid="ignore"):
        positive = x["flux_err"] > 0
    if "usable" in t:
        use = t["usable"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).to_numpy(bool)
    elif "quality" in t:
        use = ~t["quality"].map(lambda v: bool(NOT_USABLE & {q.strip() for q in str(v).split(";")})).to_numpy(bool)
    else:
        use = np.ones(len(t), bool)
    why = {"flagged unusable": ~use, "not finite": use & ~finite, "error not positive": use & finite & ~positive}
    return t[use & finite & positive].assign(**{k: v[use & finite & positive] for k, v in x.items()}).reset_index(drop=True), {k: int(v.sum()) for k, v in why.items() if v.any()}


# ------------------------------------------------------------------ SNANA
def read_snana(path):
    """SNANA text light curve.  Returns (header dict, flux table).

    zp is the header's ZP_FLUXCAL when present, else 27.5.  Releases differ (some use 31.4): never assume it.
    """
    hdr, cols, rows = {}, None, []
    with _open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s[0] == "#":
                continue
            if s.startswith("VARLIST:"):
                cols = s.split()[1:]
            elif s.startswith("OBS:"):
                rows.append(s.split()[1:])
            elif s.startswith("END"):
                break
            elif ":" in s and cols is None:
                k, v = s.split(":", 1)
                hdr[k.strip()] = v.split("#")[0].strip()
    if cols is None:
        raise ValueError(f"{path}: no VARLIST")
    short = sum(len(r) < len(cols) for r in rows)
    t = pd.DataFrame([r[:len(cols)] for r in rows if len(r) >= len(cols)], columns=cols)
    b = next(c for c in ("BAND", "FLT", "FILTER") if c in t)
    try:
        zp = float(str(hdr.get("ZP_FLUXCAL", 27.5)).split()[0])
    except ValueError:
        zp = 27.5
    o = pd.DataFrame({"mjd": t.MJD.astype(float), "band": t[b], "flux": t.FLUXCAL.astype(float), "flux_err": t.FLUXCALERR.astype(float), "zp": zp})
    if "PHOTFLAG" in t:
        o["flag"] = pd.to_numeric(t.PHOTFLAG, errors="coerce")
    hdr["_rows_too_short"] = short
    return hdr, o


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

        def cols(p):
            with fits.open(p, memmap=False) as h:
                self.zp |= {"file": float(x.header["ZP_FLUXCAL"]) for x in h if "ZP_FLUXCAL" in x.header}
                d = h[1].data
                return {k: (np.char.strip(np.asarray(d[k]).astype(str)) if d[k].dtype.kind in "SU" else np.asarray(d[k]).astype(d[k].dtype.newbyteorder("=")))
                        for k in d.names}
        self.head, self.phot = cols(head), cols(phot)

    def __len__(self):
        return len(self.head["SNID"])

    def index(self, snid):
        return int(np.flatnonzero(self.head["SNID"] == str(snid))[0])

    def header(self, i):
        return {k: v[i] for k, v in self.head.items()}

    def lightcurve(self, i, zp=None):
        """Flux table of row i.  zp: yours, else ZP_FLUXCAL of the head table or of a file header, else 27.5 (as read_snana)."""
        if zp is None:
            v = pd.to_numeric(self.head["ZP_FLUXCAL"][i], errors="coerce") if "ZP_FLUXCAL" in self.head else np.nan
            zp = float(v) if np.isfinite(v) and v > 0 else self.zp.get("file", 27.5)
        a, b = int(self.head["PTROBS_MIN"][i]) - 1, int(self.head["PTROBS_MAX"][i])
        p = self.phot
        band = next(c for c in ("BAND", "FLT") if c in p)
        t = pd.DataFrame({"mjd": p["MJD"][a:b].astype(float), "band": p[band][a:b], "flux": p["FLUXCAL"][a:b].astype(float), "flux_err": p["FLUXCALERR"][a:b].astype(float), "zp": zp})
        if "PHOTFLAG" in p:
            t["flag"] = p["PHOTFLAG"][a:b]
        return t[(t.band != "-") & (t.mjd > 0)].reset_index(drop=True)


def read_fitres(path, columns=None):
    """SNANA / SALT2mu table (VARNAMES: header, SN: rows).  Numbers parsed ('nan', 'NULL', 'NONE' are missing); CID, SNID and the
    like kept as text.  Integers above 2^53 (HOST_OBJID) stay exact: a column that also has a missing entry comes as pandas Int64."""
    names, rows = None, []
    with _open(path) as f:
        for line in f:
            if line.startswith("VARNAMES:"):
                names = line.split()[1:]
            elif line.startswith(("SN:", "ROW:", "GAL:")):
                rows.append(line.split()[1:])
    if names is None:
        raise ValueError(f"{path}: no VARNAMES")
    t = pd.DataFrame([r[:len(names)] for r in rows if len(r) >= len(names)], columns=names)
    for c in t:
        if c not in ("CID", "SNID", "FIELD", "STRING_NUMTYPE", "CIDint", "IAUC"):
            v, lost = pd.to_numeric(t[c], errors="coerce"), t[c].str.lower().isin(["nan", "null", "none", "na"])
            if lost.all() or v[~lost].notna().mean() > 0.5:
                if v.dtype.kind == "f" and (v.abs() > 2 ** 53).any() and t[c][~lost].str.fullmatch(r"[-+]?\d+").any():      # float64 would merge neighbouring ids
                    try:
                        v = pd.array([None if x else int(k) for k, x in zip(t[c], lost)], dtype="Int64")
                    except (ValueError, OverflowError):
                        continue                      # ids mixed with other text, or beyond 64 bits: left as text
                t[c] = v
    return t[list(columns)] if columns else t


def salt_covariance(t):
    """(n, 3, 3) covariance of (mB, x1, c) from FITRES columns x0, mBERR, x1ERR, cERR, COV_x1_c, COV_x1_x0, COV_c_x0.

    Warns when the x0 terms are all zero: the public DES-SN5YR Hubble table rounds them away, and fits then dilute.
    """
    import warnings
    f = -2.5 / (np.log(10) * t.x0.to_numpy(float))
    C = np.zeros((len(t), 3, 3))
    for i, c in enumerate(("mBERR", "x1ERR", "cERR")):
        C[:, i, i] = t[c].to_numpy(float) ** 2
    C[:, 0, 1] = C[:, 1, 0] = f * t.COV_x1_x0.to_numpy(float)
    C[:, 0, 2] = C[:, 2, 0] = f * t.COV_c_x0.to_numpy(float)
    C[:, 1, 2] = C[:, 2, 1] = t.COV_x1_c.to_numpy(float)
    if not np.any(C[:, 0, 1]) or not np.any(C[:, 0, 2]):
        warnings.warn("x0 covariances are all zero: this table has lost them to rounding; find a full-precision copy")
    return C


# ------------------------------------------------------------------ ZTF
def read_ztf_dr2(path, good_only=True):
    """ZTF SN Ia DR2 light curve (<name>_lc.csv: '#' header, then whitespace columns although it is called csv).

    good_only keeps (flag & 31) == 0, the cut the DR2 fits used.
    """
    hdr = {}
    with _open(path) as f:
        for line in f:
            if line[0] != "#":
                break
            if ":" in line:
                k, v = line[1:].split(":", 1)
                hdr[k.strip()] = v.strip()
    t = pd.read_csv(path, sep=r"\s+", comment="#")
    o = pd.DataFrame({"mjd": t.mjd.astype(float), "band": t["filter"], "flux": t.flux.astype(float), "flux_err": t.flux_err.astype(float), "zp": t.ZP.astype(float), "flag": t.flag.astype(int)})
    return hdr, (o[(o.flag & 31) == 0].reset_index(drop=True) if good_only else o)


# 62 is not here: it says that the requested start date was before the survey and was reset, nothing about the epoch (guide, Sect. 9).
# 52, 54 and 55 are not in the guide; an unknown warning is treated as bad.
ZTF_BAD_PROCSTATUS = frozenset({52, 54, 55, 56, 58, 61, 63, 64, 65, 255})


def read_ztf_forced(path_or_text):
    """IPAC ZTF forced-photometry reply.  Returns (requested ra, dec, raw table)."""
    s = path_or_text if "\n" in str(path_or_text) else open(path_or_text, errors="replace").read()
    pos = [float(m.group(1)) if (m := re.search(rf"#\s*Requested input {k}\s*=\s*([-+0-9.eE]+)", s)) else np.nan for k in (r"R\.A\.", r"Dec\.")]
    cols, rows = None, []
    for line in s.splitlines():
        line = line.strip()
        if not line or line[0] == "#":
            continue
        if cols is None:
            if line.startswith("sindex"):
                cols = [c.strip() for c in line.split(",")]
            continue
        r = line.split()
        if len(r) == len(cols):
            rows.append(r)
    if cols is None:
        raise ValueError("no 'sindex' header: not an IPAC forced-photometry table")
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
    flux_err holds the error of the subtracted baseline; that part is common to all epochs of a group (report: base_err, in
    flux at zp).  SYNTHETIC curves with perfect errors: rms pull .97-1.03 for 10 to 300 baseline epochs.
    report['groups']: n, n_base, used, few_baseline (fewer than the 30 epochs the guide asks for), k_chi2, k_scatter (applied),
    k_measured, base_err, baseline_over_err; report['lost_codes']: rows lost by procstatus code."""
    d = raw.copy()
    d["band"] = d["filter"].map({"ZTF_g": "ztfg", "ZTF_r": "ztfr", "ZTF_i": "ztfi"})
    code = d.procstatus.map(lambda s: {int(x) for x in str(s).split(",") if x.strip().lstrip("-").isdigit()})
    bad = code.map(lambda s: bool(s & ZTF_BAD_PROCSTATUS))
    valid = (d.band.notna() & (d.forcediffimflux > -99998) & (d.forcediffimfluxunc > 0) & np.isfinite(d.zpdiff) & np.isfinite(d.jd))
    qual = (d.infobitssci < 33554432) & (d.scisigpix <= 25) & (d.sciinpseeing <= 4.0)
    rep = dict(rows=len(d), lost_procstatus=int(bad.sum()), lost_invalid=int((~bad & ~valid).sum()), lost_quality=int((~bad & valid & ~qual).sum()),
               lost_codes={k: int(code.map(lambda s: k in s).sum()) for k in sorted(set().union(*code) & ZTF_BAD_PROCSTATUS)}, groups=[])
    d = d[~bad & valid & qual].copy()
    d["mjd"] = d.jd - 2400000.5 + d.exptime.fillna(30.0) / 2 / 86400.0
    d["group"] = [f"{int(a)}_{int(b)}_{int(c)}_{e}" for a, b, c, e in zip(d.field, d.ccdid, d.qid, d.band)]
    out = []
    for g, x in d.groupby("group"):
        isb = (x.mjd < t_discovery - base_days).to_numpy()
        r = dict(group=g, n=len(x), n_base=int(isb.sum()), used=isb.sum() >= min_base, few_baseline=bool(isb.sum() < 30))
        rep["groups"].append(r)
        if not r["used"]:
            continue
        s = 10 ** (-0.4 * (x.zpdiff.to_numpy(float) - zp))
        f, e, chi = (x[c].to_numpy(float) for c in ("forcediffimflux", "forcediffimfluxunc", "forcediffimchisq"))
        m = float(np.nanmedian(chi)) if np.isfinite(chi).any() else 1.0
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
        w = 1 / eb[keep] ** 2
        base = (w * fb[keep]).sum() / w.sum()
        lo, hi = np.percentile((fb[keep] - base) / eb[keep], [16, 84])
        k = 0.5 * (hi - lo) if hi > lo else 1.0
        k2 = k if k > 1 or keep.sum() >= TRUST_BASE else 1.0
        eb0 = k2 / np.sqrt(w.sum())
        out.append(pd.DataFrame({"mjd": x.mjd, "band": x.band, "flux": f - base, "flux_err": np.hypot(e * k2, eb0), "zp": zp, "group": g, "is_baseline": isb}))
        r.update(k_chi2=float(k1), k_scatter=float(k2), k_measured=float(k), base_err=float(eb0), baseline_over_err=float(base / np.median(e)))
    t = pd.concat(out).sort_values("mjd", kind="stable").reset_index(drop=True) if out else pd.DataFrame(columns=["mjd", "band", "flux", "flux_err", "zp"])
    rep["kept"] = len(t)
    return t, rep


# ------------------------------------------------------------------ ATLAS
def read_atlas_forced(path_or_text, good_only=True):
    """ATLAS forced-photometry server reply (uJy) to the common table, zp 23.9 (so flux is in uJy).

    good_only applies these cuts: err = 0, PSF axes 0-5 pixels, 5-sigma limit and sky at least 17, flux not exactly 0.
    Zero-level steps at the template changes (MJD 58417 and 58882) are NOT removed here: subtract a baseline on each side.
    """
    s = path_or_text if "\n" in str(path_or_text) else open(path_or_text, errors="replace").read()
    t = pd.read_csv(io.StringIO(s.replace("###", "", 1)), sep=r"\s+")
    n = len(t)
    if good_only:
        t = t[t.F.isin(["c", "o"]) & (t.duJy > 0) & (t.uJy != 0) & t["maj"].between(0, 5) & t["min"].between(0, 5) & (t.mag5sig >= 17) & (t.Sky >= 17) & (t.err == 0)]
    o = pd.DataFrame({"mjd": t.MJD.astype(float), "band": "atlas" + t.F.astype(str), "flux": t.uJy.astype(float), "flux_err": t.duJy.astype(float), "zp": 23.9}).reset_index(drop=True)
    o.attrs["rows_read"], o.attrs["rows_kept"] = n, len(o)
    return o


def nightly(t, gap=0.5):
    """Inverse-variance means of visits closer than gap days, per band and zero point.  The error is the larger of formal and
    scatter-based, for pairs too: where the errors of the visits are right that is 1.2 times too large (rms) for 2 or 3 visits.
    Rows good_rows drops are not averaged; their numbers are in .attrs['rows_dropped']."""
    t, lost = good_rows(t)
    out = []
    for (b, zp), x in t.groupby(["band", "zp"]):
        x = x.sort_values("mjd")
        k = (x.mjd.diff().fillna(0) > gap).cumsum()
        for _, v in x.groupby(k):
            w = 1 / v.flux_err ** 2
            m = (w * v.flux).sum() / w.sum()
            chi = ((v.flux - m) ** 2 * w).sum() / max(len(v) - 1, 1)
            out.append(((w * v.mjd).sum() / w.sum(), b, m, np.sqrt(max(chi, 1.0) / w.sum()), zp, len(v)))
    o = pd.DataFrame(out, columns=["mjd", "band", "flux", "flux_err", "zp", "n"]).sort_values("mjd").reset_index(drop=True)
    o.attrs["rows_dropped"] = lost
    return o


# ------------------------------------------------------------------ SALT
SALT_BOUNDS = {"x1": (-5.0, 5.0), "c": (-1.0, 2.0)}
T0_REACH = 5.0            # days the maximum may move in one pass of the fit: with 15 some fits ran off to phases where the model is vague
USUAL = {"x1": 3.0, "c": 0.3}         # nearly every SN Ia is inside; the first points of a late curve, taken for the maximum, give a red or odd one
POOR_FIT = (-7.0, 3.0)    # log10 of the chi2 probability (ZTF DR2's cut) and chi2 per degree of freedom: with 150 points, errors 30 % too small alone fail the first


def _salt_from(d, m, z, t0, phase, min_points, magsys):
    """One SALT solution: fit, move the phase window to the new maximum, repeat until t0 stays.  Returns dict(reason) or the solution.
    Points at the edge of the window that come and go can move t0 to and fro for ever (ZTF20abglyot: 6 d, when three points on the
    rise fall outside).  So once t0 moves little (or after ten passes) points enter and stay, those less than 2 d from the end of the
    model's own range leave for good (its flux drops to zero there, and the step pins t0), and of two solutions for the same points
    the smaller chi2 stays."""
    import sncosmo
    from astropy.table import Table
    from scipy.stats import chi2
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
                     "zp": k.zp.to_numpy(float), "zpsys": np.full(len(k), magsys)})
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
    if not v["x0"] > 0:
        return dict(reason="the best amplitude is not positive: no supernova at that date", n=len(k), bands=bands)
    q = [r.vparam_names.index(x) for x in ("t0", "x0", "x1", "c")]
    s = 10 ** (-0.4 * (d.zp - 25))
    p, every, bright, seen = (k.mjd - t0) / (1 + z), (d.mjd - t0) / (1 + z), d.flux * s, d.flux > 5 * d.flux_err
    # a SN Ia is dark 20 d before maximum, and not brighter after the window than in it (one such night is a spike; years away they mean nothing)
    top = bright[keep & seen].max()
    wrong = seen & ((every.between(-80, -20) & (bright > 0.1 * top)) | (every.between(phase[1], phase[1] + 60) & (bright > top)))
    # the rise: the points more than 5 d before maximum, taken together, are below .8 of their band's peak, known to .2 of it
    peak = bright.where(keep & seen).groupby(d.band).transform("max")
    early = keep & (every < -5) & peak.notna()
    w = (peak / (d.flux_err * s))[early] ** 2
    rise = bool(w.sum() > 25 and (w * (bright / peak)[early]).sum() < 0.8 * w.sum())
    settled = abs(move) < 0.5 and (every.between(*phase) & ~keep).sum() <= max(2, 0.1 * len(k))          # and the fit has the points of its own window
    logp = float(chi2.logsf(r.chisq, max(r.ndof, 1)) / np.log(10))
    bound = [x for x, (lo, hi) in SALT_BOUNDS.items() if min(v[x] - lo, hi - v[x]) < 0.01 * (hi - lo)] + (["t0"] if abs(move) > 0.99 * T0_REACH or not C[q[0], q[0]] > 1e-4 else [])
    return dict(reason="", n=len(k), bands=bands, v=v, cov=C[np.ix_(q, q)], chi2=float(r.chisq), ndof=int(r.ndof), bound=bound, settled=settled,
                logp=logp, poor=logp < POOR_FIT[0] and r.chisq > POOR_FIT[1] * r.ndof, first=float(p.min()), rise=rise, near=bool(p.between(-10, 5).any()),
                possible=bool(settled and not (wrong.any() and np.ptp(d.mjd[wrong]) > 0.5)))


def _odd(r, times=1.0):
    """True for a solution that is no usual SN Ia (USUAL, colour limit times `times`): without a rise its date of maximum may be wrong."""
    return bool(r["bound"] or abs(r["v"]["x1"]) > USUAL["x1"] or abs(r["v"]["c"]) > times * USUAL["c"])


def fit_salt(t, z_hel, ebv_sf11, model="salt3", version=None, phase=(-15.0, 45.0), band_map=None, t0=None, min_points=5, magsys="ab"):
    """SALT fit with sncosmo.  Dust is Fitzpatrick 1999, R_V = 3.1, in the observer frame; redshift is heliocentric and fixed.

    Give the HOST redshift where one exists: a redshift from the supernova's spectrum follows its line velocity and moves
    x1 and c with it.  Returns t0, x0, x1, c, mB and cov, the (mB, x1, c) covariance that fit_tripp needs; also t0_err and
    cov_fit, the full covariance of (t0, x0, x1, c).
    mB follows SNANA: 10.635 - 2.5 log10(x0) - 0.27.  Other codes omit one of the constants; compare codes by differences.
    magsys is applied to every band: SNANA's FLUXCAL is in each survey's own system, so give zp and magsys that fit your table.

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
    d, lost = good_rows(t)
    if band_map:
        d["band"] = d.band.map(band_map)
        d = d[d.band.notna()]
    m = sncosmo.Model(sncosmo.get_source(model, version=version), effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
    m.set(z=z_hel, mwebv=ebv_sf11)
    lo, hi = m.source.minwave() * (1 + z_hel), m.source.maxwave() * (1 + z_hel)
    sup, unknown = {}, []
    for b in d.band.unique():
        try:
            q = sncosmo.get_bandpass(b)
            sup[b] = q.minwave() >= lo and q.maxwave() <= hi
        except OSError:                       # the filter curve could not be fetched: not a wrong name
            raise
        except Exception:
            unknown.append(str(b))
    if unknown:
        raise ValueError(f"bands sncosmo does not know: {', '.join(unknown)}; give their sncosmo names with band_map (--band-map g=ztfg,r=ztfr)")
    d = d[d.band.map(sup).astype(bool)].reset_index(drop=True)
    out = dict(converged=False, quality="no_fit", bands_dropped=[b for b, k in sup.items() if not k], n=0, rows_dropped=lost, n_bad_rows=sum(lost.values()))
    if not len(d):
        return out | {"reason": "no usable point" + (f": {model} does not cover {', '.join(out['bands_dropped'])} at this redshift" if out["bands_dropped"] else "")}
    starts = [t0]
    if t0 is None:
        s = d[d.flux > 5 * d.flux_err]
        if not len(s):
            return out | {"reason": "no point above 5 sigma to start from"}
        x, f, band = s.mjd.to_numpy(float), (s.flux * 10 ** (-0.4 * (s.zp - 25))).to_numpy(float), s.band.to_numpy(str)
        seen = np.array([(((np.abs(x - a) > 0.5) | (band != c)) & (np.abs(x - a) < 15 * (1 + z_hel)) & (f > b / 3)).any() for a, b, c in zip(x, f, band)])
        x, f = (x[seen], f[seen]) if seen.any() else (x, f)                  # a spike: one night, one band, and nothing else near it a third as bright
        top, first = float(x[np.argmax(f)]), float(x.min())
        starts = [top] + [x - k * (1 + z_hel) for x in (top, first) for k in (0, 15, 30)]
    best, sol = None, []
    for i, x in enumerate(starts):
        if any(abs(x - y) < 5 for y in starts[:i]):
            continue
        r = _salt_from(d, m, z_hel, x, phase, min_points, magsys)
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
                      bands=best["bands"], first_phase=best["first"], t0_other=other, at_bound=bool(bound), bound_params=bound)

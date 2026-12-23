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

        def cols(p):
            with fits.open(p, memmap=False) as h:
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

    def lightcurve(self, i, zp=27.5):
        a, b = int(self.head["PTROBS_MIN"][i]) - 1, int(self.head["PTROBS_MAX"][i])
        p = self.phot
        band = next(c for c in ("BAND", "FLT") if c in p)
        t = pd.DataFrame({"mjd": p["MJD"][a:b].astype(float), "band": p[band][a:b], "flux": p["FLUXCAL"][a:b].astype(float), "flux_err": p["FLUXCALERR"][a:b].astype(float), "zp": zp})
        return t[(t.band != "-") & (t.mjd > 0)].reset_index(drop=True)


def read_fitres(path, columns=None):
    """SNANA / SALT2mu table (VARNAMES: header, SN: rows).  Numbers parsed; CID and other ids kept as text."""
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
            v = pd.to_numeric(t[c], errors="coerce")
            if v.notna().mean() > 0.5:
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
    with open(path) as f:
        for line in f:
            if line[0] != "#":
                break
            if ":" in line:
                k, v = line[1:].split(":", 1)
                hdr[k.strip()] = v.strip()
    t = pd.read_csv(path, sep=r"\s+", comment="#")
    o = pd.DataFrame({"mjd": t.mjd.astype(float), "band": t["filter"], "flux": t.flux.astype(float), "flux_err": t.flux_err.astype(float), "zp": t.ZP.astype(float), "flag": t.flag.astype(int)})
    return hdr, (o[(o.flag & 31) == 0].reset_index(drop=True) if good_only else o)


ZTF_BAD_PROCSTATUS = frozenset({52, 54, 55, 56, 58, 61, 62, 63, 64, 65, 255})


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


def clean_ztf_forced(raw, t_discovery, zp=27.5, base_days=20.0, min_base=10):
    """Quality cuts, baseline subtraction and error rescaling, by field, chip, quadrant and band.

    Follows the ZTF forced-photometry guide: drop bad procstatus codes and poor images, take the median-clipped baseline
    from epochs more than base_days before discovery, scale errors by the PSF-fit chi2 and then by the baseline scatter.
    Groups with fewer than min_base baseline epochs are dropped, not guessed.  Returns (flux table, report).
    """
    d = raw.copy()
    d["band"] = d["filter"].map({"ZTF_g": "ztfg", "ZTF_r": "ztfr", "ZTF_i": "ztfi"})
    code = d.procstatus.map(lambda s: {int(x) for x in str(s).split(",") if x.strip().lstrip("-").isdigit()})
    bad = code.map(lambda s: bool(s & ZTF_BAD_PROCSTATUS))
    valid = (d.band.notna() & (d.forcediffimflux > -99998) & (d.forcediffimfluxunc > 0) & np.isfinite(d.zpdiff) & np.isfinite(d.jd))
    qual = (d.infobitssci < 33554432) & (d.scisigpix <= 25) & (d.sciinpseeing <= 4.0)
    rep = dict(rows=len(d), lost_procstatus=int(bad.sum()), lost_invalid=int((~bad & ~valid).sum()), lost_quality=int((~bad & valid & ~qual).sum()), groups=[])
    d = d[~bad & valid & qual].copy()
    d["mjd"] = d.jd - 2400000.5 + d.exptime.fillna(30.0) / 2 / 86400.0
    d["group"] = [f"{int(a)}_{int(b)}_{int(c)}_{e}" for a, b, c, e in zip(d.field, d.ccdid, d.qid, d.band)]
    out = []
    for g, x in d.groupby("group"):
        isb = (x.mjd < t_discovery - base_days).to_numpy()
        r = dict(group=g, n=len(x), n_base=int(isb.sum()), used=isb.sum() >= min_base)
        rep["groups"].append(r)
        if not r["used"]:
            continue
        f, e, chi = (x[c].to_numpy(float) for c in ("forcediffimflux", "forcediffimfluxunc", "forcediffimchisq"))
        m = float(np.nanmedian(chi)) if np.isfinite(chi).any() else 1.0
        k1 = np.sqrt(m) if m > 0 else 1.0
        e = e * k1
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
        k2 = 0.5 * (hi - lo) if hi > lo else 1.0
        s = 10 ** (-0.4 * (x.zpdiff.to_numpy(float) - zp))
        out.append(pd.DataFrame({"mjd": x.mjd, "band": x.band, "flux": (f - base) * s, "flux_err": e * k2 * s, "zp": zp, "group": g, "is_baseline": isb}))
        r.update(k_chi2=float(k1), k_scatter=float(k2), baseline_over_err=float(base / np.median(e)))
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
    """Inverse-variance means of visits closer than gap days, per band.  The error is the larger of formal and scatter-based."""
    out = []
    for (b, zp), x in t.groupby(["band", "zp"]):
        x = x.sort_values("mjd")
        k = (x.mjd.diff().fillna(0) > gap).cumsum()
        for _, v in x.groupby(k):
            w = 1 / v.flux_err ** 2
            m = (w * v.flux).sum() / w.sum()
            chi = ((v.flux - m) ** 2 * w).sum() / max(len(v) - 1, 1)
            out.append(((w * v.mjd).sum() / w.sum(), b, m, np.sqrt(max(chi, 1.0) / w.sum()) if len(v) > 2 else np.sqrt(1 / w.sum()), zp, len(v)))
    return pd.DataFrame(out, columns=["mjd", "band", "flux", "flux_err", "zp", "n"]).sort_values("mjd").reset_index(drop=True)


# ------------------------------------------------------------------ SALT
def fit_salt(t, z_hel, ebv_sf11, model="salt3", version=None, phase=(-15.0, 45.0), band_map=None, t0=None, min_points=5, magsys="ab"):
    """SALT fit with sncosmo.  Dust is Fitzpatrick 1999, R_V = 3.1, in the observer frame; redshift is heliocentric and fixed.

    Give the HOST redshift where one exists: a redshift from the supernova's spectrum follows its line velocity and moves
    x1 and c with it.  Returns t0, x0, x1, c, mB and cov, the (mB, x1, c) covariance that fit_tripp needs; also t0_err and
    cov_fit, the full covariance of (t0, x0, x1, c).
    mB follows SNANA: 10.635 - 2.5 log10(x0) - 0.27.  Other codes omit one of the constants; compare codes by differences.
    """
    import sncosmo
    from astropy.table import Table
    d = t.copy()
    if band_map:
        d["band"] = d.band.map(band_map)
        d = d[d.band.notna()]
    m = sncosmo.Model(sncosmo.get_source(model, version=version), effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
    m.set(z=z_hel, mwebv=ebv_sf11)
    lo, hi = m.source.minwave() * (1 + z_hel), m.source.maxwave() * (1 + z_hel)
    sup = {b: sncosmo.get_bandpass(b).minwave() >= lo and sncosmo.get_bandpass(b).maxwave() <= hi for b in d.band.unique()}
    d = d[d.band.map(sup).astype(bool)]
    out = dict(converged=False, bands_dropped=[b for b, k in sup.items() if not k], n=0)
    if t0 is None and len(d):
        s = d[(d.flux / d.flux_err > 5)]
        t0 = float(s.mjd[(s.flux * 10 ** (-0.4 * (s.zp - 25))).idxmax()]) if len(s) else np.nan
    if not np.isfinite(t0 if t0 is not None else np.nan):
        return out | {"reason": "no point above 5 sigma to start from"}
    r, n_fixed = None, 0
    for _ in range(8):
        p = (d.mjd - t0) / (1 + z_hel)
        k = d[(p >= phase[0]) & (p <= phase[1])]
        if len(k) < min_points:
            return out | {"reason": f"{len(k)} points in the phase window", "n": len(k)}
        tab = Table({"time": k.mjd.to_numpy(float), "band": k.band.to_numpy(str), "flux": k.flux.to_numpy(float), "fluxerr": k.flux_err.to_numpy(float), "zp": k.zp.to_numpy(float), "zpsys": np.full(len(k), magsys)})
        r, f = sncosmo.fit_lc(tab, m, ["t0", "x0", "x1", "c"], bounds={"x1": (-5, 5), "c": (-1, 2), "t0": (t0 - 15, t0 + 15)}, modelcov=True, guess_t0=False, guess_amplitude=True)
        new = float(f.get("t0"))
        n_fixed = len(k)
        if abs(new - t0) < 0.02:
            break
        t0 = new
        m.set(t0=t0)
    v, C = dict(zip(r.param_names, r.parameters)), r.covariance
    if not r.success or C is None:
        return out | {"reason": r.message, "n": n_fixed}
    i = [r.vparam_names.index(q) for q in ("x0", "x1", "c")]
    J = np.diag([-2.5 / np.log(10) / v["x0"], 1.0, 1.0])
    j = [r.vparam_names.index(q) for q in ("t0", "x0", "x1", "c")]
    full = C[np.ix_(j, j)]
    return dict(converged=True, t0=v["t0"], t0_err=float(np.sqrt(full[0, 0])), cov_fit=full, x0=v["x0"], x1=v["x1"], c=v["c"], mB=10.635 - 2.5 * np.log10(v["x0"]) - 0.27, cov=J @ C[np.ix_(i, i)] @ J.T,
                chi2=float(r.chisq), ndof=int(r.ndof), n=n_fixed, bands_dropped=out["bands_dropped"], at_bound=bool(min(abs(v["x1"] - 5), abs(v["x1"] + 5)) < 0.01))

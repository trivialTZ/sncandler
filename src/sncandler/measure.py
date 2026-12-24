"""Measure a host galaxy: stellar mass with a K correction, the chance it is above a threshold, stellar escape speed,
and light at the transient's own position.

Units: fluxes in nanomaggies (AB, zero point 22.5), masses in log10 solar, sizes in kpc or arcsec as named.
Give dereddened fluxes; each function says so where it matters.  Nothing here reads a supernova quantity.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
from scipy.special import expit, gamma, gammainc, gammaincc, ndtr

from ._arrays import column, floats
from .sky import C_KMS, COSMO, LS_NORTH_RELEASES

DATA = Path(__file__).parent / "data" / "sed"
FLOOR_MAG = {"g": 0.02, "r": 0.02, "i": 0.02, "z": 0.02, "w1": 0.03, "w2": 0.03}
VEGA_TO_AB = {"w1": 2.699, "w2": 3.339}
SIGMA_ML = {"taylor": 0.10, "bell": 0.10, "w1": 0.15}          # scatter of the mass-to-light recipe itself, dex
BANDS = {"south": {"g": "decamDR1-g", "r": "decamDR1-r", "i": "decamDR1-i", "z": "decamDR1-z", "w1": "wise2010-W1", "w2": "wise2010-W2"},
         "north": {"g": "BASS-g", "r": "BASS-r", "z": "MzLS-z", "w1": "wise2010-W1", "w2": "wise2010-W2"}}
REST = ("sdss2010-g", "sdss2010-r", "sdss2010-i", "wise2010-W1", "wise2010-W2")


# ------------------------------------------------------------------ templates and band averages
def load_filter(path):
    unit, rows = 1.0, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            if "name: wavelength" in line and "micron" in line:
                unit = 1e4
            continue
        p = line.split()
        if len(p) == 2 and p[0] != "wavelength":
            rows.append((float(p[0]), float(p[1])))
    a = np.array(rows)
    r = np.clip(a[:, 1], 0, None)
    k = np.flatnonzero(r > 1e-6 * r.max())
    return a[k[0]:k[-1] + 1, 0] * unit, r[k[0]:k[-1] + 1]


def band_average(filt, lam, tnu, shift=1.0):
    """Photon-weighted band average of f_nu on the union of template and filter nodes.

    Sampling a template only at the filter's nodes aliases narrow emission lines; this does not.
    """
    fl, fr = filt
    lo = lam * shift
    grid = np.unique(np.concatenate([fl, lo[(lo >= fl[0]) & (lo <= fl[-1])]]))
    w = np.interp(grid, fl, fr) / grid
    t = np.atleast_2d(tnu)
    return np.array([np.trapezoid(w * np.interp(grid, lo, x, left=0, right=0), grid) for x in t]) / np.trapezoid(w, grid)


class SedLibrary:
    """Twelve EAZY fsps_QSF_12_v3 templates (fetched once by sedgrids) through the Legacy Surveys and rest-frame SDSS / WISE bands."""

    def __init__(self, z_max=2.4, dz=0.005):
        from . import sedgrids
        folder = sedgrids.path("eazy")
        T, lam = [], None
        for i in range(1, 13):
            d = np.loadtxt(folder / sedgrids.eazy_name(i))
            lam = d[:, 0]
            T.append(d[:, 1] * d[:, 0] ** 2 / 2.99792458e18)
        names = {n for s in BANDS.values() for n in s.values()} | set(REST)
        self.filters = {n: load_filter(DATA / "filters_speclite_0.20" / f"{n}.ecsv") for n in names}
        T = np.array(T)
        self.T, self.lam = T / band_average(self.filters["sdss2010-r"], lam, T)[:, None], lam
        self.z = np.arange(0.0, z_max + 1e-9, dz)
        self.rest = {n: band_average(self.filters[n], lam, self.T) for n in REST}
        self._obs = {}

    def observed(self, name, z):
        if not self.z[0] <= z <= self.z[-1]:
            raise ValueError(f"redshift {z} is outside the template grid [{self.z[0]}, {self.z[-1]}]")
        if name not in self._obs:
            self._obs[name] = {}
        i = int(np.clip(np.searchsorted(self.z, z) - 1, 0, len(self.z) - 2))
        for k in (i, i + 1):
            if k not in self._obs[name]:
                self._obs[name][k] = (1 + self.z[k]) * band_average(self.filters[name], self.lam, self.T, 1 + self.z[k])
        f = (z - self.z[i]) / (self.z[i + 1] - self.z[i])
        return (1 - f) * self._obs[name][i] + f * self._obs[name][i + 1]


@lru_cache(maxsize=1)
def _library(folder):
    return SedLibrary()


def library():
    """Reuse the validated EAZY library for the currently selected template directory."""
    from . import sedgrids
    return _library(sedgrids.path("eazy").resolve())


def fit_templates(A, y, sig, subset=None, alpha=1e-2):
    """Non-negative template weights with a small ridge, so that 3 or 4 bands against 12 templates have one answer."""
    A, y, sig = floats(A), column(y), column(sig)
    if A.ndim != 2 or not A.size or y.shape != (A.shape[0],) or sig.shape != y.shape:
        raise ValueError("give a band-by-template matrix, one flux and one error per band")
    if not (np.isfinite(A).all() and np.isfinite(y).all() and (np.isfinite(sig) & (sig > 0)).all()):
        raise ValueError("need finite templates and fluxes with positive finite errors")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("template ridge alpha must be finite and nonnegative")
    k = np.arange(A.shape[1]) if subset is None else np.asarray(subset)
    if k.ndim != 1 or not k.size or k.dtype.kind not in "iu" or k.min() < 0 or k.max() >= A.shape[1] or np.unique(k).size != k.size:
        raise ValueError("give distinct valid template indices")
    w = (sig.min() / sig) ** 2
    L = float(np.average(y, weights=w))
    if not (np.isfinite(L) and L > 0):
        L = float(np.abs(y).max()) or 1.0
    # Solve for c/L. Physical fluxes scaled to 10 pc can make both the design and the ridge
    # smaller than an NNLS solver's absolute stopping tolerance, causing an all-zero solution.
    design = np.vstack([A[:, k] * (L / sig)[:, None], np.sqrt(alpha) * np.eye(len(k))])
    rhs = np.concatenate([y / sig, np.zeros(len(k))])
    c = np.zeros(A.shape[1])
    c[k] = L * nnls(design, rhs, maxiter=100 * A.shape[1])[0]
    return c


def abs_mag(f10):
    return 22.5 - 2.5 * np.log10(f10)


def taylor11(g_i, M_i):
    """Taylor+2011 eq. 7 with the solar constant written out (it is easy to drop): Chabrier IMF."""
    return -0.68 + 0.70 * g_i - 0.4 * (M_i - 4.58)


def bell03(g_r, M_r):
    """Bell+2003 (g - r, r), moved 0.15 dex down from diet Salpeter to a Kroupa / Chabrier IMF."""
    return -0.306 + 1.097 * g_r - 0.15 - 0.4 * (M_r - 4.67)


def stellar_mass(flux, flux_err, z_hel, z_cmb=None, z_err=0.0, system="south", n_mc=200, seed=0, lib=None):
    """Stellar mass from Legacy Surveys fluxes.

    flux, flux_err   dicts keyed g, r, i, z, w1 (nanomaggies, ALREADY corrected for Milky Way dust)
    system           'north' (BASS / MzLS) for a release in sky.LS_NORTH_RELEASES (9011 in DR9 and DR10), else 'south' (DECam;
                     9010 too)
    Returns rest colours, absolute magnitudes, logm (Taylor+11), logm_bell, logm_w1 and an error budget in dex:
    sig_phot (noise + 0.02 mag floor), sig_templ (template choice), sig_dist (redshift and 300 km/s), sig_ml, sig_total.
    Needs g and at least three optical bands, a positive distance and a heliocentric redshift
    within the template grid (default 0 to 2.4). Otherwise logm is nan.

    Scale: compare masses only after putting them on one system, see MASS_SCALES.
    When to use (own check on 1,158 REAL COSMOS galaxies, i < 22.5, zCOSMOS redshifts): below z 0.5
    it agrees with hostsed.fit on the same Legacy Surveys bands to 0.05-0.08 dex NMAD (0.1 dex lower below z 0.3, flat in
    colour and mass); above z 0.5 rest i lies beyond the z band and it scatters 0.2-0.26 dex, reading red galaxies up to
    0.4 dex heavier: use hostsed.fit (W1, W2 reach rest near-infrared) there.
    """
    z_cmb = z_hel if z_cmb is None else z_cmb
    z_hel, z_cmb, z_err = (floats(v).item() for v in (z_hel, z_cmb, z_err))
    flux = {b: floats(flux[b]).item() for b in ("g", "r", "i", "z", "w1") if b in flux}
    flux_err = {b: floats(flux_err[b]).item() for b in "griz" if b in flux_err}
    out = dict.fromkeys(("logm", "logm_bell", "logm_w1", "rest_g_i", "M_i", "rest_g_r", "M_r", "sig_phot", "sig_templ", "sig_dist", "sig_total"), np.nan)
    use = [b for b in "griz" if b in BANDS[system] and np.isfinite(flux.get(b, np.nan)) and np.isfinite(flux_err.get(b, np.nan)) and flux_err[b] > 0]
    out["bands"] = "".join(use)
    if "g" not in use or len(use) < 3 or not (np.isfinite(z_hel) and np.isfinite(z_cmb) and z_cmb > 0):
        return out
    S = lib or library()
    if hasattr(S, "z") and not S.z[0] <= z_hel <= S.z[-1]:
        return out
    scale = 10 ** (0.4 * COSMO.mu(z_cmb, z_hel))
    if not np.isfinite(scale):
        return out
    y = np.array([flux[b] for b in use]) * scale
    s = np.array([np.hypot(flux_err[b], 0.4 * np.log(10) * FLOOR_MAG[b] * abs(flux[b])) for b in use]) * scale
    A = np.array([S.observed(BANDS[system][b], z_hel) for b in use])
    w1_obs = S.observed("wise2010-W1", z_hel)

    def rest(c):
        g, r, i = (abs_mag(S.rest[n] @ c) for n in REST[:3])
        return g, r, i, (S.rest["wise2010-W1"] @ c) / (w1_obs @ c)
    c = fit_templates(A, y, s)
    if not (c > 0).any():
        return out
    g, r, i, kw = rest(c)
    out.update(rest_g_i=g - i, M_i=i, rest_g_r=g - r, M_r=r, logm=taylor11(g - i, i), logm_bell=bell03(g - r, r))
    rng = np.random.default_rng(seed)
    m = []
    for _ in range(n_mc):
        k = fit_templates(A, y + rng.normal(0, s), s)
        if (k > 0).any():
            a, _, b, _ = rest(k)
            m.append(taylor11(a - b, b))
    out["sig_phot"] = float(np.std(m)) if len(m) >= 20 else np.nan
    t = []
    n_templates = A.shape[1]
    for _ in range(8 if n_templates > 1 else 0):
        k = fit_templates(A, y, s, subset=np.sort(rng.choice(n_templates, 2 * n_templates // 3, replace=False)))
        if (k > 0).any():
            a, _, b, _ = rest(k)
            t.append(taylor11(a - b, b))
    out["sig_templ"] = float(np.std(t)) if len(t) >= 4 else np.nan
    dz = np.hypot(z_err if np.isfinite(z_err) else 0.0, 300.0 / C_KMS)
    out["sig_dist"] = float(0.2 * (COSMO.mu(z_cmb + dz, z_hel) - COSMO.mu(max(z_cmb - dz, 1e-5), z_hel)))
    out["sig_total"] = float(np.sqrt(sum(out[k] ** 2 for k in ("sig_phot", "sig_templ", "sig_dist")) + SIGMA_ML["taylor"] ** 2))
    if np.isfinite(flux.get("w1", np.nan)) and flux["w1"] > 0:
        out["logm_w1"] = float(np.log10(0.7) - 0.4 * (abs_mag(flux["w1"] * scale * kw) - VEGA_TO_AB["w1"] - 3.24))
    return out


def mass_from_tractor(row, z_hel, z_cmb=None, **kw):
    """stellar_mass for one Tractor row (Series or dict) as released: removes Milky Way dust with mw_transmission, once."""
    f, e = {}, {}
    for b in ("g", "r", "i", "z", "w1"):
        try:
            v, iv, t, n = (floats(row[k]).item() for k in (f"flux_{b}", f"flux_ivar_{b}", f"mw_transmission_{b}", f"nobs_{b}"))
        except (KeyError, TypeError, ValueError):
            continue
        if iv > 0 and t > 0 and n > 0 and np.isfinite([v, iv, t, n]).all():
            f[b], e[b] = v / t, 1 / np.sqrt(iv) / t
    return stellar_mass(f, e, z_hel, z_cmb, system="north" if int(row["release"]) in LS_NORTH_RELEASES else "south", **kw)


# The mass a system calls 10.0, expressed on one Bagpipes scale (continuity history, Kroupa IMF; 'bagpipes').
# Two respected systems differ by 0.28 dex: a "step at 10" is at a different galaxy in each.  Say whose 10 it is.
# Our own: 'hostsed' (hostsed.fit, median -0.004 dex from Bagpipes, 25 galaxies) and 'taylor11' (stellar_mass and mass_from_tractor
# logm, 0.156 +- 0.011 dex below hostsed.fit; 59 REAL galaxies, 0.01 < z < 0.12, log M 9.5-10.5, scatter 0.07; about 0.1 at z 0.1-0.3).
# The table does not close better than 0.06 dex: it puts hostsed.fit 0.12 below GSWLC-X2, a direct comparison 0.05 (114 galaxies).
MASS_SCALES = {"ztf_dr2": 10.167, "des_sn5yr": 10.156, "gswlc_x2_kroupa": 9.887, "bagpipes": 10.0, "hostsed": 10.004, "taylor11": 10.160}


def convert_mass(logm, source, target):
    """Move a mass between systems (MASS_SCALES) by its offset near log M = 10.  Good near the threshold, not over the whole range.

    Own masses at a survey's threshold: prob_above(convert_mass(logm, 'hostsed', 'ztf_dr2'), sigma) is P(ZTF DR2 would say > 10).
    """
    return floats(logm) + MASS_SCALES[source] - MASS_SCALES[target]


def prob_above(logm, sigma, threshold=10.0, tail=True, prior=None):
    """P(true log M > threshold).

    tail     adds the wide component measured on held-out galaxies: 4 % at 0.4 dex, or 5 % at 0.8 dex below measured 9.5.
    prior    (mean, sd) of a Gaussian prior on true log mass. Each error component is updated separately,
             including its probability given the measurement. None uses a flat prior.
    Invalid mass or uncertainty (including sigma <= 0) gives nan. Replace survey missing-mass codes with nan first.
    A single-column table paired with a vector is matched row by row. To evaluate a grid give both axes explicitly,
    for example masses of shape (n, 1) and thresholds of shape (1, k).
    Use this instead of a hard cut: hosts near the threshold otherwise dilute a step.  Values below .05 or above .95
    are not calibrated; do not read them as odds.
    """
    args = [floats(v) for v in (logm, sigma, threshold, *(() if prior is None else prior))]
    if any(a.ndim == 1 for a in args) and all(a.ndim < 2 or (a.ndim == 2 and a.shape[1] == 1) for a in args):
        args = [column(a) for a in args]
    m, s, threshold, *hyper = args
    m = np.where(np.isfinite(m), m, np.nan)
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)

    def component(err):
        if prior is None:
            return ndtr((m - threshold) / err), 0.
        mean, sd = hyper
        mean = np.where(np.isfinite(mean), mean, np.nan)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nan)
        total = np.hypot(sd, err)
        weight = sd / total
        post = mean + weight ** 2 * (m - mean)
        evidence = -np.log(total) - .5 * ((m - mean) / total) ** 2
        return ndtr((post - threshold) / (weight * err)), evidence

    p, score = component(s)
    if not tail:
        return p
    eps, wide = np.where(m < 9.5, 0.05, 0.04), np.where(m < 9.5, 0.8, 0.4)
    p_wide, score_wide = component(np.hypot(s, wide))
    if prior is not None:
        eps = expit(np.log(eps / (1 - eps)) + score_wide - score)
    return (1 - eps) * p + eps * p_wide


# ------------------------------------------------------------------ structure
G_KPC = 4.30091e-6      # kpc (km/s)^2 / Msun


def escape_speed(logm, r_half_kpc, sersic_n, x):
    """Escape speed (km/s) from the STARS alone at x half-light radii: Prugniel-Simien deprojection of a Sersic profile.

    It leaves out dark matter and gas, so it is a label of the stellar potential, not the true escape speed.
    """
    m, n, x, r = map(floats, (logm, sersic_n, x, r_half_kpc))
    m = np.where(np.isfinite(m), m, np.nan)
    n = np.where((n > 0) & np.isfinite(n), np.clip(n, 0.6, 8.0), np.nan)
    x = np.where((x >= 0) & np.isfinite(x), np.maximum(x, 1e-4), np.nan)
    r = np.where((r > 0) & np.isfinite(r), r, np.nan)
    p = 1 - 0.6097 / n + 0.05463 / n ** 2
    b = 2 * n - 1 / 3 + 0.009876 / n
    a3, a2, s = n * (3 - p), n * (2 - p), b * x ** (1 / n)
    phi = G_KPC * 10 ** m / r * (gammainc(a3, s) / x + b ** n * gamma(a2) / gamma(a3) * gammaincc(a2, s))
    return np.sqrt(2 * phi)


def sersic_index(type_, sersic):
    """The index Tractor's model type stands for.  Only SER carries a fitted value."""
    t = str(type_).strip()
    if t in ("DEV", "EXP", "REX", "PSF"):
        return 4.0 if t == "DEV" else 1.0
    s = floats(sersic).item()
    return s if np.isfinite(s) and s > 0 else 1.0


# ------------------------------------------------------------------ light at the transient's position
def aperture_weights(r_pix, sigma_pix, dx=0.0, dy=0.0):
    """Weights equal to 'smooth the image with a Gaussian, then sum inside the circle', without resampling the image."""
    h = int(np.ceil(r_pix + 5 * sigma_pix + 3))
    ss = 10 if r_pix < 20 else 4
    o = (np.arange((2 * h + 1) * ss) + 0.5) / ss - 0.5 - h
    X, Y = np.meshgrid(o, o)
    w = (((X - dx) ** 2 + (Y - dy) ** 2) <= r_pix ** 2).reshape(2 * h + 1, ss, 2 * h + 1, ss).mean(axis=(1, 3))
    return (gaussian_filter(w, sigma_pix, mode="constant", truncate=5.0) if sigma_pix > 0.05 else w), h


def local_flux(image, variance, x, y, radius_arcsec, pixscale, fwhm, fwhm_target):
    """PSF-matched circular aperture flux at (x, y), 0-based pixels.  Returns (flux, variance, missing weight fraction).

    Use the same fwhm_target (the worst band) for every band of a colour.  The variance ignores correlated noise:
    scale it with empty apertures.  If late images still hold the supernova, its light is in this number too.
    Masked pixels in either plane are excluded. With no usable weight the result is (nan, nan, 1).
    """
    if image.ndim != 2 or image.shape != variance.shape:
        raise ValueError("image and variance must be matching 2D arrays")
    if not (radius_arcsec > 0 and pixscale > 0 and fwhm >= 0 and fwhm_target >= 0):
        raise ValueError("use positive radius and pixel scale and nonnegative FWHM")
    s2 = (fwhm_target ** 2 - fwhm ** 2) / 2.354820045 ** 2
    if s2 < -1e-9:
        raise ValueError("fwhm_target must be at least as wide as every band's fwhm")
    ix, iy = int(np.round(x)), int(np.round(y))
    w, h = aperture_weights(radius_arcsec / pixscale, np.sqrt(max(s2, 0)) / pixscale, x - ix, y - iy)
    pad = np.full((2,) + w.shape, np.nan)
    ny, nx = image.shape
    ya, yb, xa, xb = max(iy - h, 0), min(iy + h + 1, ny), max(ix - h, 0), min(ix + h + 1, nx)
    if yb > ya and xb > xa:
        for target, plane in zip(pad, (image, variance)):
            cut = np.ma.asarray(plane[ya:yb, xa:xb], dtype=float)
            target[ya - iy + h:yb - iy + h, xa - ix + h:xb - ix + h] = cut.filled(np.nan)
    ok = np.isfinite(pad).all(axis=0) & (pad[1] > 0)
    if not np.any(ok & (w > 0)):
        return np.nan, np.nan, 1.
    return float((w[ok] * pad[0][ok]).sum()), float((w[ok] ** 2 * pad[1][ok]).sum()), float(w[~ok].sum() / w.sum())


def local_radius(kpc, z, fwhm_target):
    """(aperture radius in arcsec, resolved).  Never smaller than half the PSF; resolved is False where the PSF sets it.
    Without a redshift above 0 the radius is nan."""
    r = kpc / COSMO.kpc_per_arcsec(z)
    return max(float(r), 0.5 * fwhm_target), bool(r >= 0.5 * fwhm_target)

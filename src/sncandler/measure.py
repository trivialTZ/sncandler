"""Measure a host galaxy: stellar mass with a K correction, the chance it is above a threshold, stellar escape speed,
and light at the transient's own position.

Units: fluxes in nanomaggies (AB, zero point 22.5), masses in log10 solar, sizes in kpc or arcsec as named.
Give dereddened fluxes; each function says so where it matters.  Nothing here reads a supernova quantity.
"""
from __future__ import annotations

import re
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
from scipy.special import expit, gamma, gammainc, gammaincc, gammaincinv, ndtr, roots_genlaguerre
from scipy.stats import ncx2

from . import _aperture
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
_TO_ANGSTROM = {"angstrom": 1.0, "nm": 10.0, "nanometer": 10.0, "micron": 1e4, "um": 1e4, "micrometer": 1e4}


def load_filter(path, unit=None):
    """(wavelength in Angstrom, photon response) of a two-column filter file, for example one of speclite's ECSV files.
    The unit is read from an ECSV header (Angstrom, nm or micron); a file without one is taken in Angstrom unless `unit` says otherwise.
    An unknown unit, or a curve that ends below 1000 Angstrom, raises.  A curve in nm that reaches beyond 1000 nm (LSST y, Roman) cannot be
    recognised without a header: give unit="nm"."""
    if unit is not None and unit.lower() not in _TO_ANGSTROM:
        raise ValueError(f"unit {unit}: one of {sorted(_TO_ANGSTROM)}")
    given, rows = unit is not None, []
    unit = _TO_ANGSTROM[unit.lower()] if given else 1.0
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            m = re.search(r"name: wavelength\b.*?\bunit: *([A-Za-z]+)", line)
            if m and not given:
                if m[1].lower() not in _TO_ANGSTROM:
                    raise ValueError(f"{path}: wavelength unit {m[1]}: one of {sorted(_TO_ANGSTROM)}")
                unit = _TO_ANGSTROM[m[1].lower()]
            continue
        p = line.split()
        if len(p) == 2 and p[0] != "wavelength":
            rows.append((float(p[0]), float(p[1])))
    a = np.array(rows)
    r = np.clip(a[:, 1], 0, None)
    k = np.flatnonzero(r > 1e-6 * r.max())
    w = a[k[0]:k[-1] + 1, 0] * unit
    if not w[-1] > 1000.0:
        raise ValueError(f"{path}: the filter ends at {w[-1]:g} Angstrom: is its wavelength column in nm or micron?")
    return w, r[k[0]:k[-1] + 1]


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


def _mass_bands(flux, flux_err, system):
    return [b for b in "griz" if b in BANDS[system] and np.isfinite(flux.get(b, np.nan))
            and np.isfinite(flux_err.get(b, np.nan)) and flux_err[b] > 0]


def stellar_mass(flux, flux_err, z_hel, z_cmb=None, z_err=0.0, system="south", n_mc=200, seed=0, lib=None):
    """Stellar mass from Legacy Surveys fluxes.

    flux, flux_err   dicts keyed g, r, i, z, w1 (nanomaggies, ALREADY corrected for Milky Way dust)
    system           'north' (BASS / MzLS) for a release in sky.LS_NORTH_RELEASES (9011 in DR9 and DR10), else 'south' (DECam;
                     9010 too)
    Returns rest colours, absolute magnitudes, logm (Taylor+11), logm_bell, logm_w1 and an error budget in dex:
    sig_phot (noise + 0.02 mag floor), sig_templ (template choice), sig_dist (redshift and 300 km/s), sig_ml, sig_total.
    z_err is taken through the whole calculation, because it moves the rest-frame colour with the distance: SYNTHETIC hosts with a
    photometric redshift (error 0.05 (1 + z)) at z 0.5 scatter by 0.05 dex (blue) and 0.25 dex (red), where the distance alone says 0.11.
    Needs g and at least three optical bands, a positive distance and a heliocentric redshift
    within the template grid (default 0 to 2.4). Otherwise logm is nan.

    Scale: compare masses only after putting them on one system, see MASS_SCALES.
    logm_w1 is W1 light times 0.7, the mass-to-light ratio of OLD stars, without an error: a ceiling.  SYNTHETIC galaxies: 0.02 dex above
    the living mass for a passive galaxy below z 0.1, 0.25 to 0.5 for star-forming ones; beyond z 0.3 its K correction adds 0.1 to 0.4.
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
    use = _mass_bands(flux, flux_err, system)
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

    def redshift_scatter(dz):
        """SD of logm for a redshift drawn from N(z, dz), from its 10, 30, 50, 70 and 90 % quantiles.  One step to each side is not
        enough: beyond z 0.5 the mass can rise on both, and half the difference is then near 0."""
        q = np.array([-1.2816, -0.5244, 0.5244, 1.2816])
        got = [out["logm"]]
        for shift in np.maximum(q * dz, -0.9 * z_cmb):
            zh = z_hel + shift
            zt = float(np.clip(zh, S.z[0], S.z[-1])) if hasattr(S, "z") else zh
            At, k = np.array([S.observed(BANDS[system][b], zt) for b in use]), 10 ** (0.4 * COSMO.mu(z_cmb + shift, zh)) / scale
            a, _, b, _ = rest(fit_templates(At, y * k, s * k))
            got.append(taylor11(a - b, b))
        return np.std(got) / np.sqrt(np.sum(q ** 2) / 5)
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
    dv = 300.0 / C_KMS                                   # a velocity moves the distance only, an error of the redshift also the rest-frame bands
    v = 0.2 * (COSMO.mu(z_cmb + dv, z_hel) - COSMO.mu(max(z_cmb - dv, 1e-5), z_hel))
    out["sig_dist"] = float(np.hypot(v, redshift_scatter(z_err) if np.isfinite(z_err) and z_err > 0 else 0.0))
    out["sig_total"] = float(np.sqrt(sum(out[k] ** 2 for k in ("sig_phot", "sig_templ", "sig_dist")) + SIGMA_ML["taylor"] ** 2))
    if np.isfinite(flux.get("w1", np.nan)) and flux["w1"] > 0:
        out["logm_w1"] = float(np.log10(0.7) - 0.4 * (abs_mag(flux["w1"] * scale * kw) - VEGA_TO_AB["w1"] - 3.24))
    return out


def _tractor_fluxes(row):
    f, e = {}, {}
    for b in ("g", "r", "i", "z", "w1"):
        try:
            v, iv, t, n = (floats(row[k]).item() for k in (f"flux_{b}", f"flux_ivar_{b}", f"mw_transmission_{b}", f"nobs_{b}"))
        except (KeyError, TypeError, ValueError):
            continue
        if iv > 0 and 0 < t <= 1 and n > 0 and np.isfinite([v, iv, t, n]).all():
            f[b], e[b] = v / t, 1 / np.sqrt(iv) / t
    return f, e, "north" if int(row["release"]) in LS_NORTH_RELEASES else "south"


def tractor_photometry_hash(row):
    """Summarise the optical fluxes and errors used by the quick colour mass.

    The filter system and dereddened nanomaggies matter. Redshift, distance,
    job settings, and the independent W1 cross-check are kept separate.
    Returns None without enough bands for the colour mass.
    """
    from ._photometry import digest
    f, e, system = _tractor_fluxes(row)
    use = _mass_bands(f, e, system)
    if "g" not in use or len(use) < 3:
        return None
    return digest("colour", [system, {b: [(f[b] or 0.).hex(), float(e[b]).hex()] for b in use}])


def mass_from_tractor(row, z_hel, z_cmb=None, **kw):
    """stellar_mass for one Tractor row (Series or dict) as released: removes Milky Way dust with mw_transmission, once."""
    f, e, system = _tractor_fluxes(row)
    return stellar_mass(f, e, z_hel, z_cmb, system=system, **kw)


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


def _thresholds(values):
    """Do not silently turn a missing cut into P=0 or lose repeated dictionary keys."""
    try:
        seq = tuple(values)
        if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in seq):
            raise ValueError
        out = tuple(float(v) for v in seq)
        if len(set(out)) != len(out) or not np.isfinite(out).all():
            raise ValueError
        return out
    except (TypeError, ValueError, OverflowError):
        raise ValueError("thresholds must be an iterable of distinct finite real numbers") from None


def posterior_above(logm, threshold=10., *, weights=None, extra_logsd=0.):
    """P(log M > threshold) from one galaxy's posterior log10 stellar mass draws.

    Use a common mass scale. Pass a vector of finite draws with optional nonnegative
    probability weights (not densities). extra_logsd analytically integrates an
    independent Gaussian scatter in dex. Do not include terms already in the draws.
    This adds no prior or empirical outlier tail. Check grade_logm before use.
    """
    threshold, = _thresholds((threshold,))
    x = column(logm)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("logm needs a nonempty vector of finite log mass draws")
    if not isinstance(extra_logsd, Real) or isinstance(extra_logsd, (bool, np.bool_)) or not 0 <= extra_logsd < np.inf:
        raise ValueError("extra_logsd must be a finite nonnegative scalar")
    with np.errstate(over="ignore"):
        p = ndtr((x - threshold) / extra_logsd) if extra_logsd else x > threshold
    if weights is None:
        return float(np.mean(p))
    w = column(weights)
    if w.shape != x.shape or not np.isfinite(w).all() or w.min() < 0 or w.max() <= 0:
        raise ValueError("weights need one finite nonnegative mass per draw and a positive sum")
    return float(np.average(p, weights=w / w.max()))


def prob_above(logm, sigma, threshold=10.0, tail=True, prior=None):
    """P(true log M > threshold).

    For posterior draws use posterior_above instead.
    tail     adds the wide component measured on held-out galaxies: 4 % at 0.4 dex, or 5 % at 0.8 dex below measured 9.5.
    prior    (mean, sd) of a Gaussian prior on true log mass. Each error component is updated separately,
             including its probability given the measurement. None uses a flat prior.
    Non-finite mass, threshold or uncertainty or sigma <= 0 gives nan. Replace survey missing-mass codes with nan first.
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
    threshold = np.where(np.isfinite(threshold), threshold, np.nan)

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
def _sampled_sigma(sk):
    """Width at which a Gaussian sampled at integer pixels has the variance sk^2.  Below about half a pixel the samples miss most
    of it: sk = 0.3 taken as it stands gives a variance of 0.008 instead of 0.09, a kernel that hardly blurs."""
    if sk >= 1.5:
        return sk                                      # Fourier aliases below double precision here
    from scipy.optimize import brentq
    j2 = np.arange(1, 14) ** 2

    def excess(s):
        g = np.exp(-0.5 * j2 / s ** 2)
        return 2 * np.sum(j2 * g) / (1 + 2 * np.sum(g)) - sk ** 2
    return brentq(excess, 0.03, 2.) if excess(0.03) < 0 else sk


def aperture_weights(r_pix, sigma_pix, dx=0.0, dy=0.0):
    """Weights equal to 'smooth the image with a Gaussian, then sum inside the circle', without resampling the image."""
    if not 0. < r_pix < np.inf:
        raise ValueError("aperture radius must be finite and positive")
    if not 0. <= sigma_pix < np.inf:
        raise ValueError("sigma_pix must be finite and nonnegative")
    if not np.isfinite([dx, dy]).all():
        raise ValueError("aperture centre must be finite")
    sigma = _sampled_sigma(sigma_pix) if sigma_pix > 1.e-3 else 0.
    # Keep the whole kernel even if the disc reaches a fractional edge.
    h = max(int(np.ceil(r_pix + 5 * sigma_pix + 3)), int(np.ceil(r_pix + max(abs(dx), abs(dy)) + .5)) + int(8*sigma+.5))
    w = _aperture.circle((2*h+1, 2*h+1), h+dx, h+dy, r_pix)
    return (gaussian_filter(w, sigma, mode="constant", truncate=8.0) if sigma else w), h


def local_flux(image, variance, x, y, radius_arcsec, pixscale, fwhm, fwhm_target):
    """PSF-matched circular aperture flux at (x, y), 0-based pixels.  Returns (flux, variance, missing weight fraction).

    Use the same fwhm_target (the worst band) for every band of a colour.  The variance ignores correlated noise:
    scale it with empty apertures.  If late images still hold the supernova, its light is in this number too.
    How much of it is local: local_dilution.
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
    Without a redshift above 0 the radius is nan.  A resolved aperture can still be filled with light from elsewhere: see local_dilution."""
    r = kpc / COSMO.kpc_per_arcsec(z)
    return max(float(r), 0.5 * fwhm_target), bool(r >= 0.5 * fwhm_target)


def _share_in_disc(rho, r_disc, fwhm, beta):
    """Share of a point's light that a disc of radius r_disc receives when the point is rho from its centre and blurred by a Gaussian (beta
    None) or a Moffat profile.  A Moffat profile is a sum of Gaussians of variance alpha^2 / (2 t), t following a gamma law of index beta - 1."""
    if fwhm <= 0:
        return (rho <= r_disc).astype(float)
    if beta is None:
        var, w = np.array([(fwhm / 2.354820045) ** 2]), np.ones(1)
    else:
        t, w = roots_genlaguerre(24, beta - 2)
        var, w = (fwhm / 2) ** 2 / (2 ** (1 / beta) - 1) / (2 * t), w / w.sum()
    near = np.abs(rho[:, None] - r_disc) < 9 * np.sqrt(var)              # farther out a Gaussian is wholly in or wholly out
    out = np.where(rho[:, None] < r_disc, 1.0, 0.0) * np.ones_like(var)
    i, k = np.nonzero(near)
    out[i, k] = ncx2.cdf(r_disc ** 2 / var[k], 2, rho[i] ** 2 / var[k])
    return out @ w


def local_dilution(z, kpc, fwhm_target, r_kpc, re_kpc, n=1.0, q=1.0, phi_deg=45.0, beta=3.5):
    """How much of a true local contrast a blurred image still shows at the transient's position.

    A patch of radius kpc around the transient is brighter or bluer than the galaxy's smooth light.  The number is the share of the light in the
    measured aperture (radius local_radius(kpc, z, fwhm_target)) that comes from inside the patch.  To first order the measured contrast
    in surface brightness, and in colour, is the true one times this share; the rest of the aperture's light is the nucleus and the
    neighbouring disc.  So 1 = local, 0 = the number says nothing about the place.  Below about 0.5 do not call a value local.

    fwhm_target   width (arcsec) of stars in the images after matching, pixel included; beta: Moffat index of the blur, None = Gaussian
    r_kpc         projected distance of the transient from the galaxy's centre, at the angle phi_deg from the major axis
    re_kpc, n, q  half-light semi-major axis, Sersic index and axis ratio of the galaxy WITHOUT blur
    Assumes a smooth Sersic galaxy around the patch and the same blur in all bands (local_flux).  Structure larger than the patch survives
    better, smaller structure worse.  No noise: a high share can still have no signal.

    Returns a dict of arrays (or numbers): dilution, r_ap_arcsec, resolved, fwhm_kpc, and patch_kept (the share of the patch's own light
    that stays in the aperture).  Invalid input gives nan.
    Checks: within 0.002 of brute-force images.  SYNTHETIC clumpy discs with an old bulge (clumps of 0.35 and 1 kpc, patch 1.5 kpc): the slope of
    measured against true contrast was 0.2-0.3, 0.35-0.5, 0.6-0.7, 0.8 and 0.9 for shares of 0.15, 0.28, 0.43, 0.61 and 0.76, so the
    share is a lower limit there.
    Example, a disc of re 4 kpc (q 0.7) with the transient at 4 kpc.  Share at z 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, and the redshift where it falls below 0.5:
      patch 1.5 kpc  stars 1.3" (Legacy Surveys g)       0.61 0.37 0.17 0.11 0.08 0.06 0.06   0.07
                     stars 0.8" (LSST)                   0.75 0.56 0.33 0.22 0.14 0.10 0.09   0.12
                     stars 0.5" (Euclid Y J H)           0.83 0.69 0.49 0.38 0.27 0.18 0.17   0.20
                     stars 0.16" (Euclid VIS, Roman)     0.95 0.90 0.82 0.76 0.67 0.58 0.57   never
      patch 1 kpc    the same four: below 0.5 from z 0.05, 0.08, 0.13 and 0.66;  patch 3 kpc: 0.19, 0.37, 0.90 and never."""
    args = np.broadcast_arrays(*(floats(v) for v in (z, kpc, fwhm_target, r_kpc, re_kpc, n, q, phi_deg)))
    shape = np.broadcast_shapes(*(np.shape(v) for v in (z, kpc, fwhm_target, r_kpc, re_kpc, n, q, phi_deg)))
    if beta is not None and not beta > 1:
        raise ValueError("beta must be above 1, or None for a Gaussian")
    u = (np.arange(400) + 0.5) / 400                                    # shells of equal light
    t = (np.arange(240) + 0.5) / 240 * 2 * np.pi
    x, wx = np.polynomial.legendre.leggauss(24)
    s, ws = 0.5 * (x + 1), 0.5 * wx                                     # rings in the patch: radius = kpc s^2, dense at its centre
    rows = []
    for zz, a, fw, r, r_e, nn, qq, phi in zip(*(v.ravel() for v in args)):
        scale = float(COSMO.kpc_per_arcsec(zz)) if zz > 0 else np.nan
        if not (np.isfinite([scale, a, fw, r, r_e, nn, qq, phi]).all() and a > 0 and fw >= 0 and r >= 0 and r_e > 0 and 0.2 <= nn <= 10 and 0 < qq <= 1):
            rows.append((np.nan, np.nan, 0.0, np.nan, np.nan))
            continue
        fk = fw * scale
        ap = max(a, 0.5 * fk)
        x0, y0 = r * np.cos(np.radians(phi)), r * np.sin(np.radians(phi))
        b = gammaincinv(2 * nn, 0.5)
        m = r_e * (gammaincinv(2 * nn, u) / b) ** nn
        far = max(ap, a) + r + m[-1]
        node = np.unique(np.r_[0.0, np.geomspace(1e-3 * min(ap, fk or ap), far, 300), ap + (fk or 1e-6 * ap) * np.linspace(-3, 3, 121)].clip(0))
        share = _share_in_disc(node, ap, fk, beta)
        rho = np.hypot(m[:, None] * np.cos(t) - x0, qq * m[:, None] * np.sin(t) - y0)
        total = np.interp(rho, node, share).mean()
        d = a * s ** 2
        px, py = x0 + d[:, None] * np.cos(t), y0 + d[:, None] * np.sin(t)
        light = np.exp(-b * (np.hypot(px, py / qq) / r_e) ** (1 / nn)).mean(1) * b ** (2 * nn) / (nn * qq * r_e ** 2 * gamma(2 * nn))   # x 2 pi: a ring's mean
        ring = 2 * a * s * ws * d                                        # radius x width of each ring
        inside = np.interp(d, node, share)
        own = np.sum(light * inside * ring)
        rows.append((own / total, ap / scale, float(a >= 0.5 * fk), fk, np.sum(inside * ring) / np.sum(ring)))
    out = dict(zip(("dilution", "r_ap_arcsec", "resolved", "fwhm_kpc", "patch_kept"), (c.reshape(shape) for c in np.array(rows, float).T)))
    out["resolved"] = out["resolved"] > 0
    return out if shape else {k: v.item() for k, v in out.items()}

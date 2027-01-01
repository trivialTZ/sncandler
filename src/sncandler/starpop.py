"""Ages and metallicities of the stars in a host-galaxy spectrum, or in an IFU cube at the supernova's position.

population(table, z, templates) fits one spectrum (a hostspec reader table, or as_table(...)) with pPXF (Cappellari 2017,
2023) and a grid of single stellar populations (SSPs) from the pPXF data repository, emission lines, Na I D, telluric bands
and strong sky lines masked, and a multiplicative Legendre polynomial (flux calibration, dust) of degree range / mdeg_per_A.
It returns
  * light-weighted [Z/H] and log10 age (yr): template weights normalised to each template's median flux over the FITTED
    rest range, i.e. light fractions there (not r-band light as Gallazzi+05, not bolometric as some codes);
  * mass-weighted [Z/H] and log age: weights / median flux (= mass formed) x present mass (living stars + remnants);
  * stellar velocity (km/s about z) and dispersion (km/s; intrinsic where the templates could be broadened to the data's
    resolution: lsf_matched is that fraction of the range; the MILES-based sets are 2.51 A FWHM: where the data are sharper
    (DESI, MUSE red end) the fitted sigma is short and sigma_star adds the median excess in quadrature, sigma_lsf_kms);
  * errors: SD over noise draws (sigma x eta, eta = max(1, sqrt(chi2/dof))); the [Z/H]-age correlation over the same draws
    (corr_lw, corr_mw: the age-metallicity slide, -0.3 to -0.7 on SYNTHETIC spectra) and the draws themselves;
  * status 'ok' / 'flagged' / 'fail' with reasons: S/N per A below snr_min, model mismatch (residual beyond the noise as a
    fraction of the flux; flagged above mismatch_flag, failed above mismatch_max), [Z/H] at the grid floor (not measured) or top (a lower limit), age at a grid
    end, velocity or dispersion at a bound, too few draws; notes on sigma_star (resolution) do not change the status;
  * a floor added separately and named: err_* is the noise part, floor_* the floor, err_*_total = hypot(err, floor).
[Z/H] is the templates' [M/H] (scaled solar).  Grid ends: E-MILES -1.71 / +0.22, FSPS -1.75 / +0.25, GALAXEV -1.74 /
+0.47.  The three npz sets of pPXF 9 all use the MILES stars (FWHM 2.51 A, 3540-7400 A); they differ in isochrones and
synthesis, so their spread is a lower bound on the model systematic.

Defaults were set by choosing on HALF of the repeats (MUSE 14 SNe, SDSS 30 pairs) and reporting on the other half: rest
3700-6800 A cut to the data (SDSS repeat scatter 0.27 -> 0.18 dex against 4800-6800 on the held-out half), one
multiplicative degree per 150 A (MUSE half A -0.016 +- 0.014; SDSS half A preferred 300 by 0.022 +- 0.021: a tie), noise
drawn around the best fit with the kinematics refitted (pull SD on MUSE repeats 2.6 -> 1.5).  Additive polynomials,
stiffer multiplicative ones and red-only ranges all made the MUSE repeats worse.

Checked (docs/VALIDATION.md; numbers for the defaults):
  * SYNTHETIC, E-MILES in and out, MUSE grid: bias <= 0.01 dex, scatter 0.07 / 0.04 dex in [Z/H]_LW at S/N 30 / 60 per A,
    old + young mixtures -0.09 / -0.01; DIFFERENT generators fitted with E-MILES at S/N 60: FSPS -0.04 dex (SD 0.09),
    GALAXEV -0.10 dex (SD 0.13, pull SD 2.5): model-family systematics of 0.05-0.1 dex.  GALAXEV +0.47 comes out +0.21.
  * 60 SDSS DR17 galaxies (S/N ~21 per A): [Z/H]_LW - Gallazzi+05 -0.14 (NMAD 0.21, r 0.46); - Firefly DR16 -0.20 (NMAD
    0.11, r 0.76); Firefly - Gallazzi +0.10 (NMAD 0.18).  log age - Gallazzi -0.03 (NMAD 0.22, r 0.92).  sigma - SDSS
    velDisp +5 km/s (NMAD 10, r 0.98, pull SD 0.93).  The definitions differ (r-band vs fitted-range light; BC03 / M11 /
    E-MILES scales); the offsets are scale differences, not errors of one code.
  * (Numbers with the FSPS set below were made before 2026-12-17, when its vacuum wavelengths were read as air: a -83 km/s
    velocity offset in those fits; not re-run.)
  * Template sets on the same 60 SDSS spectra: FSPS - E-MILES [Z/H] +0.01 (NMAD 0.10), age -0.01; GALAXEV - E-MILES
    [Z/H] +0.13 (NMAD 0.12), age -0.18.  On MUSE sites (4800-6800 A) the same signs, larger: compare one set only.
  * Repeats, held-out halves: SDSS pairs of spectra of one galaxy rms 0.18 dex in [Z/H] against a quoted 0.10 per
    spectrum, pull SD 0.92 (Gallazzi+05 on the same pairs: 0.35; Firefly 0.11).  MUSE repeat cubes of one 1 kpc site: 0.23
    dex rms, quoted 0.06, pull SD 1.5: floor 0.09 +- 0.05 dex (FLOORS['muse_1kpc']).  Half of that variance is ONE young
    site (two cubes 1.05 dex apart); without it 0.16 dex, pull 1.4, floor 0.05.
  * Which sites fail, over all 83 pairs: 0.10 dex where the model mismatch is below 2 % of the flux, 0.39 above 4 % (11
    pairs of 7 SNe; 0.24 without the one site): hence the flag at mismatch_flag = 0.04, set after seeing these repeats.

Lessons
  * Where the MUSE repeat scatter comes from: not S/N (most pairs have S/N > 80 per A) and not the fit settings (no
    unregularised setting reduced it on the held-out half).  In 50 of 83 pairs one cube's site spectrum is not a smooth
    multiple of the other's (an additive part > 3 % of the flux is needed): those pairs carry 0.23 dex, the others 0.07.  The light in the
    aperture differs (sky subtraction, registration); matching the seeing of the cubes removed only 0.007 dex.  So: add the
    floor, separately named, and prefer sites that two cubes agree on.  At one young MUSE site (noise error 0.24) moving
    the aperture by 0.2" moved [Z/H] by up to 0.15 dex: registration errors of a few tenths of an arcsec matter.
  * regul = 100 reduced the MUSE repeat scatter on the held-out half ([Z/H]_LW 0.19 -> 0.12, [Z/H]_MW 0.16 -> 0.11) but
    little on the choosing half (0.079 -> 0.071), and it pulls SYNTHETIC populations toward the grid centre (S/N 60,
    E-MILES: true [M/H] >= 0 recovered 0.06 low, mixtures 0.09 low): an option for mass-weighted values, not the default.
  * The age-metallicity slide is real: report corr_lw and propagate the draws, do not quote [Z/H] alone at young sites.
  * The light-weighted value depends on the fitted range; compare galaxies fitted over one range only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import hostspec as H
from ._arrays import floats
from .frames import air_to_vac
from .sky import C_KMS, separation

TEMPLATE_URL = "https://github.com/micappe/ppxf_data"
TEMPLATE_FILES = {"emiles": "spectra_emiles_9.0.npz", "fsps": "spectra_fsps_9.0.npz", "galaxev": "spectra_galaxev_9.0.npz"}
NA_D = (5889.95, 5895.92)                       # rest air, masked +-600 km/s (interstellar)
N_I = (5197.9, 5200.3)                          # [N I] in the Mg b red side band: replaced by the model for indices
TELLURIC = ((6865.0, 6935.0), (7590.0, 7700.0))  # O2 B and A bands, observed air
SKY = (5577.34, 6300.30, 6363.78)               # strong night-sky lines, observed air, masked +-4 A
M1_LINES = (4861.33, 4958.91, 5006.84, 6300.30, 5875.62, 6548.05, 6562.80, 6583.45, 6716.44, 6730.82)
# Repeatability floors (dex) added in quadrature to the noise-draw errors, each from repeats of one kind of data and one fit:
# f such that mean d^2 / (e1^2 + e2^2 + 2 f^2) = 1 over repeat pairs.
FLOORS = {"muse_1kpc": dict(zh_lw=0.09, lage_lw=0.10, zh_mw=0.03, lage_mw=0.02,
                            note="MUSE 1 kpc site spectra of repeat cubes, held-out half (14 SNe, 41 pairs), default fit; +-0.05"),
          "sdss_fibre": dict(zh_lw=0.0, lage_lw=0.04, zh_mw=0.035, lage_mw=np.nan,
                             note="SDSS 3\" fibres, S/N ~20 per A, held-out 30 pairs, default fit: the noise errors suffice"),
          "muse_1kpc_m1": dict(zh_lw=0.11, zh_mw=0.08, lage_lw=np.nan, lage_mw=np.nan,
                               note="floor of the narrow-range fit (starpop.PORT_M1; 83 pairs / 28 SNe)")}


def template_path(path=None, name="emiles"):
    """The SSP npz: `path` (a file, or a folder holding TEMPLATE_FILES[name]), else $SNCANDLER_TEMPLATES (same rules)."""
    from . import _env
    for p in (path, _env("TEMPLATES") or None):
        if p:
            p = Path(p).expanduser()
            q = p / TEMPLATE_FILES.get(name, name) if p.is_dir() else p
            if q.is_file():
                return q
            raise FileNotFoundError(f"{q} not found")
    raise FileNotFoundError(f"SSP templates: pass the npz path or set $SNCANDLER_TEMPLATES to it (or to its folder); get "
                            f"{TEMPLATE_FILES.get(name, name)} from {TEMPLATE_URL} (raw files under "
                            "https://raw.githubusercontent.com/micappe/ppxf_data/main/)")


class Templates:
    """An SSP grid in pPXF's npz format: templates (npix, n_age, n_met) in L_sun/A per M_sun formed, masses (living stars
    + remnants per M_sun formed), lam (rest A), ages (Gyr), metals ([M/H]), fwhm (A).  Read with allow_pickle=False."""

    def __init__(self, path=None, name="emiles", lam_range=(3400.0, 9600.0)):
        p = template_path(path, name)
        a = np.load(p, allow_pickle=False)
        lam, self.frame_in = H.template_air_lam(a["lam"], a["templates"], a["ages"])   # the FSPS set is in vacuum
        m = (lam >= lam_range[0]) & (lam <= lam_range[1])
        t = np.asarray(a["templates"], float)[m]
        self.path, self.name, self.lam = str(p), p.stem, lam[m]
        self.n_age, self.n_met = t.shape[1], t.shape[2]
        self.T0 = t.reshape(t.shape[0], -1)                       # column j = i_age * n_met + i_met
        self.ages, self.metals = np.asarray(a["ages"], float), np.asarray(a["metals"], float)
        self.masses = np.asarray(a["masses"], float).reshape(-1)
        self.fwhm = np.broadcast_to(np.asarray(a["fwhm"], float), lam.shape)[m] if "fwhm" in a.files else None
        A, M = np.meshgrid(np.log10(self.ages * 1e9), self.metals, indexing="ij")
        self.lage, self.met = A.ravel(), M.ravel()
        self._cache = {}

    def rebinned(self, velscale, lo, hi, fwhm_gal=None):
        """Templates over rest lo-hi A, broadened to fwhm_gal (rest A on self.lam; None = as they are), log-rebinned.
        Returns (T, ln_lam, matched): the fraction of lo-hi where the data are broader than the templates (0 if not matched)."""
        from ppxf.ppxf_util import log_rebin, varsmooth
        m = (self.lam >= lo) & (self.lam <= hi)
        sig = None
        if fwhm_gal is not None and self.fwhm is not None:
            d2 = np.asarray(fwhm_gal, float)[m] ** 2 - self.fwhm[m] ** 2
            sig = np.sqrt(np.clip(d2, 0, None)) / H.FWHM
        # Even a sub-Angstrom range change can move the first log pixel by an entire input pixel.
        key = (velscale, lo, hi, None if sig is None else sig.tobytes())
        if key not in self._cache:
            T = self.T0[m]
            if sig is not None and sig.max() > 0:
                T = varsmooth(self.lam[m], T, sig)
            T, ln_lam = log_rebin(self.lam[m], T, velscale=velscale)[:2]
            if len(self._cache) >= 4:                 # different redshifts and LSFs can otherwise retain a grid per galaxy
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (T, ln_lam, float(np.mean(d2 >= 0)) if sig is not None else 0.0)
        return self._cache[key]


def as_table(wave, flux, var, frame, fwhm=np.nan, flux_unit=None, source="arrays"):
    """A hostspec-style table from arrays (observed wavelength in A, flux density, variance; frame 'air' | 'vacuum';
    fwhm = instrumental FWHM in observed A, scalar, array or callable of wavelength)."""
    if frame not in ("air", "vacuum"):
        raise ValueError("frame must be 'air' or 'vacuum'")
    w = np.asarray(wave, float)
    fw = fwhm(w) if callable(fwhm) else np.broadcast_to(np.asarray(fwhm, float), w.shape)
    wv = air_to_vac(w) if frame == "air" else w
    jac = np.gradient(wv) / np.gradient(w)                       # d lambda_vac / d lambda_in: densities divide by it
    v = np.asarray(var, float) / jac ** 2
    iv = np.where(np.isfinite(v) & (v > 0), 1 / np.where(v > 0, v, 1), 0.0)
    t = pd.DataFrame(dict(wave_vac=wv, flux=np.asarray(flux, float) / jac, ivar=iv, fwhm=fw * wv / w))
    t.attrs.update(frame_in=frame, flux_unit=flux_unit, source=source)
    return t


def continuum_mask(lam_rest, lam_obs_air, lines=H.GAS_MASK_AIR, mask_kms=700.0, pad_A=3.0, sky=True, telluric=True, extra=()):
    """True = usable stellar continuum.  Emission lines (rest air) +-(mask_kms + pad_A; pad_A may be a callable of the
    observed wavelength, e.g. the instrumental FWHM), Na I D +-600 km/s, O2 bands and sky lines in
    the observed (air) frame, and `extra` rest intervals [(lo, hi), ...]."""
    pad = pad_A(lam_obs_air) if callable(pad_A) else pad_A
    ok = np.ones(lam_rest.shape, bool)
    for c in lines:
        ok &= np.abs(lam_rest - c) > c * mask_kms / C_KMS + pad
    for c in NA_D:
        ok &= np.abs(lam_rest - c) > c * 600.0 / C_KMS
    for a, b in (TELLURIC if telluric else ()):
        ok &= ~((lam_obs_air >= a) & (lam_obs_air <= b))
    for c in (SKY if sky else ()):
        ok &= np.abs(lam_obs_air - c) > 4.0
    for a, b in extra:
        ok &= ~((lam_rest >= a) & (lam_rest <= b))
    return ok


def _prepare(table, z, rest_range, mask):
    """Rest-air spectrum in rest_range, gaps filled for rebinning only, log-rebinned; returns dict or a failure text."""
    from ppxf.ppxf_util import log_rebin
    lam, f, var, good = H.rest_frame(table, z)
    if good.sum() < 300:
        return "fewer than 300 valid pixels"
    lo, hi = max(rest_range[0], lam[good].min() + 5.0), min(rest_range[1], lam[good].max() - 5.0)
    s = (lam >= lo) & (lam <= hi)
    if hi - lo < 800.0 or s.sum() < 300:
        return f"fitted range too short ({lo:.0f}-{hi:.0f} A rest)"
    lr, fs, vs, ok = lam[s], f[s], var[s], good[s]
    if ok.mean() < 0.5:
        return "more than half the pixels invalid"
    fs, vs = np.where(ok, fs, np.interp(lr, lr[ok], fs[ok])), np.where(ok, vs, np.interp(lr, lr[ok], vs[ok]))
    gal, ln_lam, velscale = log_rebin(lr, fs, velscale=float(C_KMS * np.median(np.diff(np.log(lr)))))
    vr = log_rebin(lr, vs, velscale=velscale)[0]                 # mean variance per new pixel (~1 native pixel each)
    lg = np.exp(ln_lam)
    use = H._log_valid(lr, ok, ln_lam) & mask(lg, lg * (1 + z))
    scale = float(np.median(np.abs(gal[use]))) if use.sum() else np.nan
    if not (np.isfinite(scale) and scale > 0):
        return "no positive continuum"
    noise = np.sqrt(np.clip(vr, 0, None)) / scale
    noise[~(np.isfinite(noise) & (noise > 0))] = np.nanmedian(noise[noise > 0])
    fw = table["fwhm"].to_numpy(float)
    fwr = np.interp(lg, lam, np.where(np.isfinite(fw), fw, np.nan) / (1 + z)) if np.isfinite(fw).any() else None
    return dict(lam=lg, gal=gal / scale, noise=noise, use=use, velscale=float(velscale), scale=scale, lo=float(lo), hi=float(hi),
                fwhm_rest=None if fwr is None or not np.isfinite(fwr).all() else fwr)


def _summary(w, T, Tnorm):
    """Light-weighted (weights on median-normalised templates) and mass-weighted (present mass) [Z/H] and log age."""
    w = np.clip(np.asarray(w, float), 0, None)
    if not w.sum() > 0:
        return dict(zh_lw=np.nan, lage_lw=np.nan, zh_mw=np.nan, lage_mw=np.nan)
    wl, ms = w / w.sum(), w / Tnorm * T.masses
    ms = ms / ms.sum()
    return dict(zh_lw=float(wl @ T.met), lage_lw=float(wl @ T.lage), zh_mw=float(ms @ T.met), lage_mw=float(ms @ T.lage))


def mgfe(lam, flux, var, good=None):
    """[MgFe]' = sqrt(Mg b (0.72 Fe5270 + 0.28 Fe5335)) (Thomas+03) from hostspec.lick on rest-air arrays, at the
    spectrum's own resolution (not Lick/IDS).  Error by first-order propagation including the shared Fe5270/Fe5335
    pixels.  Returns dict(value, err, Mgb, Fe5270, Fe5335)."""
    r = {k: H.lick(lam, flux, var, k, good, return_gradient=True) for k in ("Mgb", "Fe5270", "Fe5335")}
    v, e = H.mgfe_from_indices(r, var)
    return dict(value=float(v), err=float(e), **{k: r[k]["value"] for k in r})


REST_RANGE = (3700.0, 6800.0)      # cut to the data (MUSE: from ~4600 A rest); chosen on half of the SDSS and MUSE repeats


def population(table, z, templates=None, rest_range=REST_RANGE, mdeg_per_A=150.0, degree=-1, n_draws=100, seed=0,
               v_scan=(-2000.0, 2000.0, 100.0), v_bound=600.0, match_lsf=True, regul=0.0, draws="model", draw_kinematics=True,
               mask_lines=H.GAS_MASK_AIR, mask_kms=700.0, mask_pad_A=3.0, mask_extra=(), sky=True, telluric=True,
               floor=None, snr_min=10.0, mismatch_max=0.08, mismatch_flag=0.04, snr_window=(5400.0, 5800.0), indices=True, scan_subset=True):
    """Stellar population of one spectrum at heliocentric z (see the module text for what is returned).

    table: hostspec reader table (wave_vac, flux, ivar, fwhm) or as_table(...).  templates: a Templates, or a path / None
    (then $SNCANDLER_TEMPLATES).  rest_range: rest-air A, cut to the data.  mdeg_per_A: one multiplicative degree per this
    many A (at least 2); degree: additive Legendre degree (-1 none).  v_scan (lo, hi, step km/s): a coarse velocity scan
    with fixed sigma 120 km/s before the fit (on about 20 templates spanning the grid if scan_subset, 6x faster), then
    velocity free within +-v_bound of the scan's best (None: start at 0).
    match_lsf: broaden the templates to the table's FWHM when both are known.  regul: pPXF regularisation over the grid
    (0 = none; noise is rescaled for fitting only, chi2nu and mismatch refer to the original errors).
    draws: 'model' (noise added to the best fit) or 'data' (to the
    data); draw_kinematics: refit velocity and dispersion in each draw (else held at the best fit, which
    hides the dispersion-metallicity trade and gave pull SD 2.9 instead of 2.0 on MUSE repeats).
    floor: None, a key of FLOORS, or dict(zh_lw=..., zh_mw=..., lage_lw=..., lage_mw=..., note=...) in dex.
    n_draws = 0 skips the errors.  Returns a dict; arrays: weights (n_age, n_met light fractions), draws (n, 4)."""
    from ppxf.ppxf import ppxf
    T = templates if isinstance(templates, Templates) else Templates(templates)
    mask = lambda lr, lo: continuum_mask(lr, lo, mask_lines, mask_kms, mask_pad_A, sky, telluric, mask_extra)  # noqa: E731
    P = _prepare(table, z, rest_range, mask)
    out = dict(templates=T.name, z=float(z), status="fail", reasons=[])
    if isinstance(P, str):
        return out | dict(reasons=[P])
    lg, g, noise, use, velscale = P["lam"], P["gal"], P["noise"], P["use"], P["velscale"]
    fwt = np.interp(T.lam, lg, P["fwhm_rest"]) if match_lsf and P["fwhm_rest"] is not None else None
    Tm, ln_t, matched = T.rebinned(velscale, P["lo"] / 1.03 - 50.0, P["hi"] * 1.03 + 50.0, fwt)
    lam_t = np.exp(ln_t)
    Tnorm = np.median(Tm[(lam_t >= P["lo"]) & (lam_t <= P["hi"])], axis=0)
    Tn = Tm / Tnorm
    good = np.flatnonzero(use)
    mdeg = int(max(2, round((P["hi"] - P["lo"]) / mdeg_per_A)))
    kw = dict(degree=degree, mdegree=mdeg, lam=lg, lam_temp=lam_t, goodpixels=good, quiet=True)
    v0 = 0.0
    if v_scan is not None:
        c0, Ts = np.inf, Tn[:, _scan_columns(T)] if scan_subset else Tn
        for vv in np.arange(v_scan[0], v_scan[1] + 1e-6, v_scan[2]):
            try:
                pq = ppxf(Ts, g, noise, velscale, [vv, 120.0], moments=-2, degree=-1, mdegree=2, lam=lg, lam_temp=lam_t,
                          goodpixels=good, quiet=True)
            except Exception:
                continue
            if pq.chi2 < c0:
                c0, v0 = pq.chi2, float(vv)
    bounds = [[v0 - v_bound, v0 + v_bound], [5.0, 1000.0]]
    pp = ppxf(Tn, g, noise, velscale, [v0, 150.0], moments=2, bounds=bounds, **kw)
    sol = [float(pp.sol[0]), float(pp.sol[1])]
    scale2 = max(pp.chi2, 1e-3) if regul > 0 else 1.0
    nz = noise * np.sqrt(scale2)
    reg = dict(regul=regul, reg_dim=(T.n_age, T.n_met)) if regul > 0 else {}
    if regul > 0:
        pp = ppxf(Tn, g, nz, velscale, sol, moments=-2, **reg, **kw)
    chi2nu = float(pp.chi2 * scale2)    # undo the regularisation noise scale before assessing the fit
    eta = float(max(1.0, np.sqrt(chi2nu)))
    best = pp.bestfit
    m = use & (lg > snr_window[0]) & (lg < snr_window[1])
    m = m if m.sum() > 10 else use
    dl = lg * velscale / C_KMS
    snr = float(np.median(g[m] / noise[m] / np.sqrt(dl[m])))
    s_lsf = 0.0                                         # data sharper than the templates: the fit's sigma is short by this, in quadrature
    if fwt is not None and T.fwhm is not None:
        mt = (T.lam >= P["lo"]) & (T.lam <= P["hi"])
        s_lsf = float(np.sqrt(np.median(np.clip(T.fwhm[mt] ** 2 - fwt[mt] ** 2, 0, None) / T.lam[mt] ** 2)) * C_KMS / H.FWHM)
    out.update(status="ok", rest_range=(P["lo"], P["hi"]), velscale=velscale, mdegree=mdeg, n_good=int(good.size), v_scan=v0,
               v_star=sol[0], sigma_star=float(np.hypot(sol[1], s_lsf)), sigma_star_fit=sol[1], sigma_lsf_kms=s_lsf, lsf_matched=matched, chi2nu=chi2nu, eta=eta,
               snr_per_A=snr, mismatch=float(np.sqrt(max(chi2nu - 1.0, 0.0)) * np.median(noise[use] / np.abs(best[use]))),
               flux_scale=P["scale"])
    out.update(_summary(pp.weights[:Tn.shape[1]], T, Tnorm))
    w = np.clip(pp.weights[:Tn.shape[1]], 0, None)
    out["weights"] = (w / w.sum() if w.sum() > 0 else w).reshape(T.n_age, T.n_met)
    if indices:                                         # on the data with masked pixels replaced by the model, star rest frame
        rest = lg / (1 + sol[0] / C_KMS)
        nmask = np.zeros(lg.size, bool)
        for c in N_I:
            nmask |= np.abs(lg - c) < c * 400.0 / C_KMS
        clean = np.where(use & ~nmask, g, best)
        out["indices"] = _indices(rest, clean, (noise * eta) ** 2)
        out["indices_model"] = _indices(rest, best, (noise * eta) ** 2)
    # noise draws
    rng, D, kin = np.random.default_rng(seed), [], []
    base = g if draws == "data" else best
    for _ in range(int(n_draws)):
        gk = base + eta * noise * rng.standard_normal(g.shape)
        try:
            if draw_kinematics:
                pk = ppxf(Tn, gk, nz, velscale, sol, moments=2, bounds=bounds, **reg, **kw)
            else:
                pk = ppxf(Tn, gk, nz, velscale, sol, moments=-2, **reg, **kw)
        except Exception:
            continue
        s = _summary(pk.weights[:Tn.shape[1]], T, Tnorm)
        if not np.isfinite(list(s.values())).all():
            continue
        if draw_kinematics:
            kin.append(pk.sol[:2])
        D.append([s["zh_lw"], s["lage_lw"], s["zh_mw"], s["lage_mw"]])
    D = np.asarray(D, float).reshape(-1, 4)
    out["draws"], out["n_draws_ok"] = D, int(len(D))
    fl = FLOORS[floor] if isinstance(floor, str) else (floor or {})
    out["floor_name"] = floor if isinstance(floor, str) else fl.get("note", "none" if not fl else "custom")
    for j, k in enumerate(("zh_lw", "lage_lw", "zh_mw", "lage_mw")):
        e = float(np.std(D[:, j], ddof=1)) if len(D) > 2 else np.nan
        f = float(fl.get(k, 0.0)) if np.isfinite(fl.get(k, 0.0)) else 0.0
        out[f"err_{k}"], out[f"floor_{k}"], out[f"err_{k}_total"] = e, f, float(np.hypot(e, f))
    for q, (a, b) in (("lw", (0, 1)), ("mw", (2, 3))):
        ok = np.isfinite(D[:, a]) & np.isfinite(D[:, b])
        out[f"corr_{q}"] = float(np.corrcoef(D[ok, a], D[ok, b])[0, 1]) if ok.sum() > 5 and D[ok, a].std() > 0 and D[ok, b].std() > 0 else np.nan
    if draw_kinematics and len(kin) >= 2:
        out["err_v_star"], out["err_sigma_star"] = (float(x) for x in np.std(np.asarray(kin), axis=0, ddof=1))
        out["err_sigma_star"] *= out["sigma_star_fit"] / max(out["sigma_star"], 1e-9)
    return _verdict(out, T, bounds, snr_min, mismatch_max, n_draws, mismatch_flag)


def _scan_columns(T):
    ia = np.unique([np.argmin(np.abs(T.ages - a)) for a in (0.1, 0.3, 1.0, 3.0, 10.0)])
    im = np.unique([np.argmin(np.abs(T.metals - m)) for m in (-0.7, -0.4, 0.0, 0.2)])
    return (ia[:, None] * T.n_met + im[None, :]).ravel()


def _indices(rest, f, var):
    r = mgfe(rest, f, var)
    return dict(Mgb=r["Mgb"], Fe5270=r["Fe5270"], Fe5335=r["Fe5335"], MgFe_p=r["value"])


def _verdict(o, T, bounds, snr_min, mismatch_max, n_draws, mismatch_flag=0.04):
    fail, flag = [], []
    if not all(np.isfinite(o[k]) for k in ("zh_lw", "lage_lw", "zh_mw", "lage_mw")):
        fail.append("no finite stellar population from the fitted weights")
    if not o["snr_per_A"] >= snr_min:
        fail.append(f"S/N {o['snr_per_A']:.1f} per A below {snr_min:g}")
    if not o["mismatch"] <= mismatch_max:
        fail.append(f"model mismatch {o['mismatch']:.3f} of the flux above {mismatch_max:g}")
    elif o["mismatch"] > mismatch_flag:
        flag.append(f"model mismatch {o['mismatch']:.3f} of the flux above {mismatch_flag:g}: repeats of such sites differ by 0.2-0.4 dex in [Z/H]")
    if o["zh_lw"] <= T.metals.min() + 0.02:
        fail.append(f"[Z/H] at the grid floor {T.metals.min():+.2f}: not measured")
    elif o["zh_lw"] >= T.metals.max() - 0.01:
        flag.append(f"[Z/H] at the grid top {T.metals.max():+.2f}: a lower limit")
    if o["lage_lw"] >= T.lage.max() - 0.02 or o["lage_lw"] <= T.lage.min() + 0.02:
        flag.append("age at a grid end")
    if min(abs(o["v_star"] - bounds[0][0]), abs(o["v_star"] - bounds[0][1])) < 1.0:
        fail.append("velocity at its bound: redshift off?")
    notes = []
    if o["sigma_star"] >= bounds[1][1] - 1.0 or o["sigma_star"] >= 600.0:
        fail.append(f"dispersion {o['sigma_star']:.0f} km/s at or above 600")
    elif o["sigma_star"] <= bounds[1][0] + 1.0:
        notes.append("dispersion at the lower bound (below the resolution)")
    if o.get("sigma_lsf_kms", 0) > 0:
        notes.append(f"data sharper than the templates over {1 - o['lsf_matched']:.0%} of the range: sigma_star corrected in quadrature by "
                     f"{o['sigma_lsf_kms']:.0f} km/s (approximate where the sharpness varies)")
    if n_draws and o["n_draws_ok"] < 0.5 * n_draws:
        fail.append(f"only {o['n_draws_ok']} of {n_draws} draws")
    o["reasons"], o["notes"] = fail + flag, notes                 # notes concern sigma_star only, not the populations
    o["status"] = "fail" if fail else "flagged" if flag else "ok"
    return o


PORT_M1 = dict(rest_range=(4800.0, 6800.0), mdeg_per_A=300.0, match_lsf=False, mask_lines=M1_LINES, draws="data",
               draw_kinematics=False, regul=0.0, scan_subset=False)          # an older, narrower fit; add mask_pad_A = the instrument FWHM (callable)


# ------------------------------------------------------------------ IFU: the spectrum at the supernova
def _broadband(cube, band, chunk=64):
    """Mean over valid, in-band channels. Require at least half at each spaxel."""
    w = floats(cube["wave_vac"])
    idx = np.flatnonzero((w >= band[0]) & (w <= band[1]))
    if idx.size < 10:
        return None
    s, n = 0.0, 0
    for i in range(idx[0], idx[-1] + 1, chunk):
        sl = slice(i, min(i + chunk, idx[-1] + 1))
        a = floats(cube["data"][sl])
        use = (w[sl] >= band[0]) & (w[sl] <= band[1])
        valid = np.isfinite(a) & use[:, None, None]
        if cube.get("var") is not None:
            v = floats(cube["var"][sl])
            valid &= np.isfinite(v) & (v > 0.)
        s, n = s + np.where(valid, a, 0.).sum(0), n + valid.sum(0)
    return np.divide(s, n, out=np.full_like(s, np.nan), where=2*n >= idx.size)


def _reference(reference, plane="r"):
    from astropy.io import fits
    from astropy.wcs import WCS
    if isinstance(reference, (tuple, list)):
        return floats(reference[0]), reference[1]
    with fits.open(reference, memmap=False) as h:
        hd, d = h[0].header, np.asarray(h[0].data, float)
        if d.ndim == 3:
            bands = str(hd.get("BANDS", "")).strip()
            if isinstance(plane, str) and plane not in bands:
                raise ValueError(f"no {plane} plane in the reference (BANDS = {bands!r})")
            d = d[bands.index(plane) if isinstance(plane, str) else int(plane)]
        return d, WCS(hd).celestial


def register_cube(cube, reference, band=(5600.0, 6800.0), max_shift=6.0, smooth_fwhm=1.2, min_rho=0.6, coarse=0.4, fine=0.1,
                  plane="r", min_overlap=.5):
    """Offset of an IFU cube's WCS against a reference image.  The cube's mean image over `band`
    (observed vacuum A; 5600-6800 is r) and the reference (a FITS path: a 2-D image, or a Legacy Surveys cutout whose
    BANDS header names `plane`; or (image, WCS)) resampled onto the cube grid, both smoothed by a smooth_fwhm" Gaussian,
    are cross-correlated over shifts within +-max_shift" (coarse grid, then fine).  Returns dict(status 'ok' | 'rejected'
    | reason, dx_as, dy_as (cube x / y, arcsec), shift_as, rho_peak, rho_zero, pixscale_as): a cube pixel (x, y) shows
    the sky its WCS puts at (x + dx_pix, y + dy_pix). Subtract the pixel offsets to locate a source.
    The search uses arcseconds along each local pixel axis. shift_as is the full angular length, including shear.
    Use only finite, unmasked channels of positive finite variance where supplied, with at least half the band
    per spaxel. A trial must cover min_overlap of these spaxels in the reference and at least 50 in total.
    Accepted when rho_peak >= min_rho and the shift is 0.5" inside the search box. MUSE archive cubes were 0.4-2.9" off."""
    from scipy.ndimage import map_coordinates
    from . import _spatial
    if not (0. < fine < np.inf and 0. < coarse < np.inf and 0. <= max_shift < np.inf
            and 0. <= smooth_fwhm < np.inf and -1. <= min_rho <= 1.):
        raise ValueError("invalid registration step, extent, smoothing width or correlation threshold")
    if not 0. <= min_overlap <= 1.:
        raise ValueError("min_overlap must be between zero and one")
    img = _broadband(cube, band)
    if img is None:
        return dict(status="band not in the cube")
    ref, rw = _reference(reference, plane)
    wcs = cube["wcs"]
    j = _spatial.jacobian(wcs, (img.shape[1]-1.)/2., (img.shape[0]-1.)/2.)
    jr = _spatial.jacobian(rw, (ref.shape[1]-1.)/2., (ref.shape[0]-1.)/2.)
    scales = np.linalg.norm(j, axis=0)
    ps = float(np.sqrt(abs(np.linalg.det(j))))
    good = np.isfinite(img)
    if good.mean() < 0.5:
        return dict(status="cube image mostly blank")

    def smooth(image, metric):
        # Convolve the available pixel weight as well as the signal.
        valid = np.isfinite(image)
        apply, _ = _spatial.smoothing(metric, smooth_fwhm/H.FWHM)
        numerator = apply(np.where(valid, image, 0.))
        denominator = apply(valid.astype(float))
        return np.divide(numerator, denominator, out=np.zeros_like(image), where=valid & (denominator > 0.))

    im, rs = smooth(img, j), smooth(ref, jr)
    project = _spatial.projection(wcs, rw, img.shape, (max_shift+coarse)/scales)
    seen = np.isfinite(ref).astype(float)
    n_cube = int(good.sum())
    yy, xx = np.nonzero(good)

    def rho(dx, dy):
        X, Y = project(xx + dx/scales[0], yy + dy/scales[1])
        # Interpolate footprint as well as intensity at the boundary.
        # A roundoff step just outside a pixel centre still sees that pixel.
        weight = map_coordinates(seen, [Y, X], order=1, mode="grid-constant", cval=0.)
        use = weight >= .5
        n = int(use.sum())
        if n < 50 or n < min_overlap*n_cube:
            return -2., n
        a = im[yy[use], xx[use]]
        b = map_coordinates(rs, [Y[use], X[use]], order=1, mode="grid-constant", cval=0.)/weight[use]
        if np.ptp(a) <= 32*np.finfo(float).eps*np.max(abs(a)) or np.ptp(b) <= 32*np.finfo(float).eps*np.max(abs(b)):
            return -2., n
        return float(np.corrcoef(a, b)[0, 1]), n

    zero, count = rho(0., 0.)
    best = (zero, 0., 0., count)
    grid = np.arange(-max_shift, max_shift + 1e-6, coarse)
    for dx in grid:
        for dy in grid:
            r, n = rho(dx, dy)
            if r > best[0]:
                best = (r, dx, dy, n)
    c = best
    for dx in np.arange(c[1] - coarse, c[1] + coarse + 1e-6, fine):
        for dy in np.arange(c[2] - coarse, c[2] + coarse + 1e-6, fine):
            r, n = rho(dx, dy)
            if r > best[0]:
                best = (r, dx, dy, n)
    ok = best[0] >= min_rho and max(abs(best[1]), abs(best[2])) <= max_shift - 0.5
    pixels = np.array(best[1:3])/scales
    return dict(status="ok" if ok else "rejected", rho_peak=best[0] if best[0] >= -1. else np.nan,
                rho_zero=zero if zero >= -1. else np.nan, dx_as=float(best[1]),
                dy_as=float(best[2]), shift_as=float(np.linalg.norm(j @ pixels)), pixscale_as=ps,
                dx_pix=float(pixels[0]), dy_pix=float(pixels[1]),
                n_cube=n_cube, n_overlap=best[3], frac_overlap=best[3]/n_cube)


def site_spectrum(cube, ra, dec, radius_arcsec, reference=None, registration=None, centre=None, psf_sigma_arcsec=0.0,
                  cov_factor=None, instrument=None, covariance="approx", **reg_kw):
    """Spectrum in a circle of radius_arcsec at the supernova (ra, dec), and optionally at the host centre for comparison.

    cube: hostspec.read_cube output, or a path with `instrument`.  reference: an image for register_cube (or pass a
    previous `registration`); an accepted registration moves both apertures, a rejected one leaves the archive WCS.
    Extraction is hostspec.extract_aperture (fractional-area circle, sum w D, variance sum w^2 V; MaNGA variance raised
    for correlated spaxels by Law+16 unless covariance="drp" requests the MaNGA spatial correlation tables).
    cov_factor: a number, or a callable of n_eff (= (sum w)^2 / sum w^2), multiplying
    the noise for other instruments whose spaxels are correlated; None leaves it (population rescales by sqrt(chi2/dof)).
    Returns dict(site, centre (or None), registration, position_used, ra_used, dec_used, d_centre_arcsec)."""
    if covariance == "drp" and cov_factor is not None:
        raise ValueError("cov_factor cannot be combined with DRP covariance")
    cube = H.read_cube(cube, instrument) if isinstance(cube, (str, Path)) else cube
    reg = registration if registration is not None else (register_cube(cube, reference, **reg_kw) if reference is not None
                                                          else dict(status="not attempted"))
    wcs = cube["wcs"]

    def moved(r, d):
        if reg.get("status") != "ok":
            return float(r), float(d)
        if "dx_pix" in reg and "dy_pix" in reg:
            dx, dy = reg["dx_pix"], reg["dy_pix"]
        else:
            # Old registration records used a single area-equivalent scale.
            ps = reg.get("pixscale_as") or float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600)
            dx, dy = reg["dx_as"]/ps, reg["dy_as"]/ps
        if getattr(wcs, "has_celestial", False):
            from astropy.coordinates import SkyCoord
            x, y = wcs.world_to_pixel(SkyCoord(r, d, unit="deg"))
            pos = wcs.pixel_to_world(x-dx, y-dy).icrs
            return float(pos.ra.deg), float(pos.dec.deg)
        x, y = wcs.all_world2pix(r, d, 0)
        a, b = wcs.all_pix2world(float(x)-dx, float(y)-dy, 0)
        return float(a), float(b)

    def cut(r, d):
        t = H.extract_aperture(cube, r, d, radius_arcsec, psf_sigma_arcsec, covariance=covariance)
        if cov_factor is not None:
            f = float(cov_factor(t.attrs["n_eff"]) if callable(cov_factor) else cov_factor)
            t["ivar"] = t["ivar"] / f ** 2
            t.attrs["cov_factor"] = t.attrs.get("cov_factor", 1.0) * f
        return t
    ru, du = moved(ra, dec)
    out = dict(site=cut(ru, du), centre=None, registration=reg, position_used="registered" if reg.get("status") == "ok" else "archive WCS",
               ra_used=ru, dec_used=du, d_centre_arcsec=np.nan)
    if centre is not None:
        rc, dc = moved(*centre)
        try:
            out["centre"] = cut(rc, dc)
        except ValueError as e:                      # centre outside the cube (cut-outs around the SN)
            out["centre_reason"] = str(e)
        out["d_centre_arcsec"] = float(np.ravel(separation(ra, dec, centre[0], centre[1]))[0])
    return out

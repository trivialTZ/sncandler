"""Host-galaxy parameters beyond stellar mass: star-forming / passive class, star-formation rates, spectral indices,
disc inclination, size and density, and where the supernova sits inside its host.

Units: masses log10 Msun; radii kpc unless named _arcsec; surface densities log10 Msun kpc^-2; angles degrees; fluxes
nanomaggies (AB, zero point 22.5) ALREADY corrected for Milky Way dust; SFR log10 Msun/yr (Kroupa/Chabrier calibrations).
Distances use sky.COSMO (flat LCDM, H0 70, Om 0.3) at the redshift you pass: give the distance (CMB/flow) redshift for
luminosities and sizes, and keep the heliocentric one for wavelengths.

Lessons (read before using a number):
- Tractor sizes hold at z < 0.1: against Euclid VIS the median offset is 0.001 dex, 68 % half-width 0.075 dex, slope 0.89.
  Tractor's formal size errors are ~0.0004 dex against 0.07 dex true scatter: never propagate the ivar error alone.
  REX hosts are round by construction; R_e/PSF < 0.5 reads 0.06 dex small; 31 radii stuck at 13.4-14" were 0.25 dex too large.
- d_DLR divides by R_e, so a size error enters d_DLR and any size term with opposite signs and can fake a relation between the two.
  r_SN, the in-plane radius in kpc, holds no size and does not carry that shared error.
- The d_DLR of the host vote (hosts.dlr_vote) has a floor of 0.5" on R_e.  Do not multiply that one by R_e, or pass it to escape_terms:
  for a host of 0.2" it puts the supernova 2.5 times too close.  sn_position's d_dlr has no floor.
  ZTF DR2's released d_dlr is NOT this one: ours is 0.18 dex larger (0.25 dex below r_half 2", 0.06 above
  8"; NMAD 0.17, 2,459 hosts).  Never mix the two.  Tractor R_e against Simard+11 Sersic: -0.014 dex, NMAD 0.09 (28 hosts).
- The SED p_passive is a ranking, not a calibrated probability below 0.85; without WISE the passive calls collapse.  The
  massive passive label was never absolutely calibrated: the reference rulers (MPA-JHU, FastSpecFit, GSWLC) disagree.
- Sersic n from ground images is not robust (massive passive hosts: Tractor 4.1, space 2.1).  Tractor's own concentration
  class was dropped (AUC .63-.66 against Galaxy Zoo); nothing here measures concentration.
- Nothing here corrects for dust by inclination; tilt and sec i are covariates.
- W3 carries PAH, AGB dust and blends as well as star formation: sfr_w3 is an upper bound.  NUV is inside the SED fit, so
  an NUV - r class is not independent of p_passive.  A UV non-detection is never a passive vote.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, gamma, gammainc, gammaincinv

from ._arrays import column, floats, strings
from ._redshifts import Z_MIN, positive_flag
from .measure import escape_speed
from .sky import COSMO, ellipse_radius, offsets, tractor_ellipse

H0, OM0 = 70.0, 0.3
C_CGS, LSUN_W, JY_CGS = 2.99792458e10, 3.828e26, 1e-23
NMGY_JY = 3.631e-6


# ------------------------------------------------------------------ star-forming or passive
def age_universe_gyr(z):
    """Age of a flat LCDM universe (H0 70, Om 0.3) at z, Gyr."""
    z = floats(z)
    ol, a = 1 - OM0, 1 / np.where((z > -1) & np.isfinite(z), 1 + z, np.nan)
    return 977.792 / H0 * 2 / (3 * np.sqrt(ol)) * np.arcsinh(np.sqrt(ol / OM0) * a ** 1.5)


def passive_threshold(z, frac=0.2):
    """log10 sSFR (1/yr) below which a host counts as passive: frac / t_U(z) (Pacifici+2016)."""
    z = floats(z)
    z = np.where(np.isfinite(z) & (z > Z_MIN), np.maximum(z, 1e-4), np.nan)
    return np.log10(frac / (age_universe_gyr(z) * 1e9))


def _flag(values):
    """Read scalar or array detection flags without interpreting NaN or 'False' as a detection."""
    x = np.where(np.ma.getmask(values), None, np.asarray(values, object))
    return positive_flag(pd.Series(x.ravel())).to_numpy(bool).reshape(x.shape)


def p_passive(lssfr_draws, z, uv_detected=None):
    """P(passive) = share of posterior draws of log sSFR (100 Myr average) below passive_threshold(z).

    lssfr_draws  array (..., n_draws).  uv_detected: FUV or NUV at S/N >= 3; without it p is
    flagged 'prior_limited', because the SED's sSFR floor then comes from the prior (floors -9.83 griz, -10.32 with WISE, -11.5 with UV).
    A draw without star formation (-inf) counts as passive. NaN and +inf draws are left out. A missing
    redshift or no usable draws gives p = nan.
    Returns (p, flag).  Use host_class for the label; p is a ranking (see the module lessons), not odds.
    """
    d = floats(lssfr_draws)
    if d.ndim == 0:
        raise ValueError("lssfr_draws needs a final axis for the posterior draws")

    def per_host(a):
        if a.shape == d.shape[:-1] + (1,):
            a = a[..., 0]
        return np.broadcast_to(a, d.shape[:-1])

    thr = per_host(passive_threshold(z))[..., None]
    ok = (np.isfinite(d) | np.isneginf(d)) & np.isfinite(thr)
    p = np.where(ok.sum(-1) > 0, ((d < thr) & ok).sum(-1) / np.maximum(ok.sum(-1), 1), np.nan)
    flag = None if uv_detected is None else np.where(per_host(_flag(uv_detected)), "ok", "prior_limited")
    return p, flag


def host_class(p, lo=1 / 3, hi=2 / 3):
    """'passive' if p >= 2/3, 'star-forming' if p < 1/3, else 'unclear'. Invalid probabilities give ''."""
    p = floats(p)
    return np.where((p >= 0) & (p <= 1), np.where(p >= hi, "passive", np.where(p < lo, "star-forming", "unclear")), "")


# Logistic colour rule for massive hosts without an SED fit.  Features
# [1, g-r, z, z^2, (g-r) z, north]: observed Tractor g - r (Milky-Way corrected, NO K correction), z = distance redshift,
# north = 1 for BASS/MzLS (DR9 north).  Trained on 211 spectroscopic SDSS-II / PS1-MDS hosts with SED log M >= 10.05,
# labels = SED class (15.5 % passive), median z 0.20 / 0.29; 10-fold CV agreement 0.891, AUC 0.906 (all star-forming:
# 0.844); 84 % agreement with the released SDSS sSFR class.
COLOUR_RULE = np.array([-13.339276757316972, 9.612486444195046, 20.623894184663023, -60.23111893720653, -1.0581187841481878, 0.8228954154934094])
COLOUR_RULE_Z = (0.1, 0.45)                  # beyond these redshifts the rule gives nan


def p_passive_colour(g_r, z, north=False):
    """P(passive) for a MASSIVE host (log M >= 10) from observed g - r and redshift.  Its training redshifts had medians
    0.20 (SDSS) and 0.29 (PS1).  Weak: in cross-validation it agrees with the spectral class for 0.89 of 211 hosts, where
    calling every host star-forming gives 0.84.  Outside z 0.1 to 0.45 (COLOUR_RULE_Z) it gives nan, because it calls every galaxy
    star-forming there.  Below: it called none of 19 massive hosts passive, GSWLC called 53 % passive.  Above: the z^2 term of the
    rule runs away (a SYNTHETIC passive galaxy: 0.93 at z 0.4, 0.23 at 0.5, 0.002 at 0.6)."""
    g, z, north = np.broadcast_arrays(column(g_r), column(z), column(north))
    g = np.where(np.isfinite(g), g, np.nan)
    z = np.where((z >= COLOUR_RULE_Z[0]) & (z <= COLOUR_RULE_Z[1]), z, np.nan)
    F = np.stack([np.ones_like(g), g, z, z ** 2, g * z, north], -1)
    return expit(F @ COLOUR_RULE)


def nuv_r_class(nuv_r, detected, nuv_r_lower=np.nan, covered=True):
    """GALEX NUV - r (observed, AB) categories: < 4 star-forming-like, 4-5 between, > 5 passive-like; an undetected
    host counts as passive-like only if its lower limit exceeds 5.
    Diagnostic only: NUV already enters the SED fit."""
    c, det, lim, cov = np.broadcast_arrays(floats(nuv_r), _flag(detected), floats(nuv_r_lower), _flag(covered))
    # An unknown detection flag supplies no evidence of a non-detection.
    cov = cov & (det | np.isin(np.char.lower(strings(detected)), ["false", "f", "0", "0.0"]))
    out = np.full(c.shape, "nodata", dtype=object)
    out[cov & ~det] = "undecided_limit"
    out[cov & ~det & np.isfinite(lim) & (lim > 5.0)] = "passive_like_limit"
    det = cov & det & np.isfinite(c)
    out[det & (c < 4.0)] = "sf_like"
    out[det & (c >= 4.0) & (c <= 5.0)] = "between"
    out[det & (c > 5.0)] = "passive_like"
    return out


# ------------------------------------------------------------------ star-formation rates
def nu_l_nu(flux_nmgy, z_dist, wavelength_um):
    """nu L_nu (erg/s) at the OBSERVED wavelength: 4 pi D_L^2 (c / lambda) f_nu, no K correction, no dust correction."""
    dl_cm = COSMO.luminosity_mpc(floats(z_dist)) * 3.0857e24
    return 4 * np.pi * dl_cm ** 2 * (C_CGS / (wavelength_um * 1e-4)) * floats(flux_nmgy) * NMGY_JY * JY_CGS


def _log(x):
    x = floats(x)
    return np.log10(np.where((x > 0) & np.isfinite(x), x, np.nan))


def sfr_fuv(flux_nmgy, z_dist, allowance_dex=0.0):
    """log SFR from GALEX FUV: 4.42e-44 nu L_nu (Murphy+2011 = Kennicutt & Evans 2012)."""
    return _log(4.42e-44 * nu_l_nu(flux_nmgy, z_dist, 0.1528)) - allowance_dex


def sfr_nuv(flux_nmgy, z_dist):
    """log SFR from GALEX NUV: log nu L_nu(2271 A) - 43.17 (Kennicutt & Evans 2012), no dust correction: a lower bound
    for dusty hosts, an upper bound where old stars light the NUV."""
    return _log(nu_l_nu(flux_nmgy, z_dist, 0.2271)) - 43.17


VEGA_TO_AB_WISE = {"w1": 2.699, "w2": 3.339, "w3": 5.174, "w4": 6.620}   # WISE docs; Legacy Surveys WISE IMAGES are Vega, its catalogue fluxes AB
OLD_W3_PER_W1 = 0.2213     # median W3/W1 (AB flux ratio) of dust-free massive passive hosts


def sfr_w3(flux_w3, z_dist, flux_w1=None, old_w3_per_w1=OLD_W3_PER_W1):
    """log SFR from WISE W3 (AB nanomaggies): 0.889 log(nu L_nu(12.08 um) / L_sun) - 7.76 (Cluver+2017).

    With flux_w1 the old-star W3 (old_w3_per_w1 x W1) is removed first; it is still an upper bound.
    """
    f = floats(flux_w3)
    if flux_w1 is not None:
        f = np.clip(f - old_w3_per_w1 * floats(flux_w1), 0, None)
    return 0.889 * _log(nu_l_nu(f, z_dist, 12.08) * 1e-7 / LSUN_W) - 7.76


def sfr_halpha(flux_1e17, z_dist, balmer=None):
    """log SFR from H-alpha flux (1e-17 erg/s/cm^2): log L - 41.27 (Kennicutt & Evans 2012).  balmer = Ha/Hb ratio corrects
    with Case B 2.86 and CCM89 k(Ha) 2.535, k(Hb) 3.609, E(B-V) clipped at 0; a missing ratio
    then gives nan.  Only for BPT star-forming spectra.  A fibre sees only the fibre.
    From a fitted spectrum use hostspec.sfr_halpha, which also propagates the error."""
    L = 4 * np.pi * (COSMO.luminosity_mpc(floats(z_dist)) * 3.0857e24) ** 2 * floats(flux_1e17) * 1e-17
    if balmer is not None:
        ebv = 2.5 / (3.609 - 2.535) * _log(floats(balmer) / 2.86)
        L = L * 10 ** (0.4 * 2.535 * np.clip(ebv, 0, None))
    return _log(L) - 41.27


# ------------------------------------------------------------------ discs
def is_disc(type_, sersic, q, shape_r, min_r_arcsec=0.5):
    """Disc host: Tractor EXP, or SER with n < 2.5, and 0.15 <= b/a <= 1; require
    shape_r > 0.5" yourself where the seeing matters."""
    t = strings(type_)
    n, q, r = (floats(v) for v in (sersic, q, shape_r))
    res = np.isfinite(q) & (q >= 0.15) & (q <= 1.0) & np.isfinite(r) & (r > min_r_arcsec)
    return res & ((t == "EXP") | ((t == "SER") & (n > 0) & (n < 2.5)))


def tilt(q):
    """Inclination term ln(0.8 / q) / ln(0.8 / 0.3): 0 at b/a 0.8, 1 at 0.3."""
    q = floats(q)
    return np.log(0.8 / np.where((q > 0) & (q <= 1), q, np.nan)) / np.log(0.8 / 0.3)


def inclination(q, q0=0.2):
    """(i in degrees, sec i) for a thin disc of intrinsic axis ratio q0 (Hubble 1926).  i is 90 for q <= q0; sec i is capped at 5
    (i above 78.5 deg).  Meaningful for discs only: a round elliptical is not face-on."""
    q = floats(q)
    if not 0 <= q0 < 1:
        raise ValueError("intrinsic axis ratio q0 must be in [0, 1)")
    q = np.where((q > 0) & (q <= 1), q, np.nan)
    cosi = np.sqrt((np.maximum(q, q0) ** 2 - q0 ** 2) / (1 - q0 ** 2))
    return np.degrees(np.arccos(cosi)), 1 / np.maximum(cosi, 0.2)


# ------------------------------------------------------------------ size and density
def size_kpc(shape_r_arcsec, z):
    """Tractor half-light semi-major axis in kpc at the redshift you give.  Recompute it whenever the redshift changes:
    a stored kpc column went stale by up to 98 % once."""
    return floats(shape_r_arcsec) * COSMO.kpc_per_arcsec(z)


def density(logm, re_kpc, q=None):
    """Compactness terms: X = log M - log R_e, Xc = log M - log(R_e sqrt q) (circularised),
    logS = log M - log(2 pi q R_e^2) (mean surface density inside the half-light ellipse, Msun/kpc^2).

    re_kpc is the semi-major axis (size_kpc, sn_position) and q the axis ratio b/a.  Without q the galaxy is taken as round, so
    logS then needs the circularised R_e: with the semi-major axis it is too low by -log10(q), 0.3 dex at b/a 0.5."""
    m, lr = floats(logm), _log(re_kpc)
    lq = 0.0 if q is None else _log_q(q)
    out = {"X": m - lr, "logS": m - 2 * lr - lq - np.log10(2 * np.pi)}
    if q is not None:
        out["Xc"] = m - lr - 0.5 * lq
    return out


def _log_q(q):
    """log10 b/a; nan outside (0, 1]."""
    q = floats(q)
    return np.log10(np.where((q > 0) & (q <= 1), q, np.nan))


def _index(n, lo, hi):
    n = floats(n)
    return np.where(np.isfinite(n) & (n > 0), np.clip(n, lo, hi), np.nan)


def sigma1(logm, re_kpc, n, q):
    """log Sigma_1 (Msun/kpc^2): stellar mass inside 1 kpc / (pi kpc^2) for a Sersic profile with constant M/L and the
    circularised R_e; n clipped to [0.3, 6.5], exact b_n."""
    n = _index(n, 0.3, 6.5)
    qq = floats(q)
    re = floats(re_kpc)
    rc = np.where(re > 0, re, np.nan) * np.sqrt(np.where((qq > 0) & (qq <= 1), qq, np.nan))
    f1 = gammainc(2 * n, gammaincinv(2 * n, 0.5) * (1.0 / rc) ** (1.0 / n))
    return floats(logm) + _log(f1) - np.log10(np.pi)


def sersic_density(logm, re_kpc, n, r_kpc, q=1.0):
    """log projected stellar surface density Sigma(r) (Msun/kpc^2) of a Sersic profile at radius r, constant M/L,
    b_n = 2n - 1/3 + 0.009876/n, n in [0.6, 8].  At the supernova's radius (sn_position's r_sn_kpc, with its re_kpc, n and q)
    it measures the stars under the supernova.
    q is the axis ratio b/a of the isophotes, for semi-major radii.  The default 1 is right for a round galaxy, or when R_e and r
    are circularised; with semi-major radii it leaves out -log10(q), 0.5 dex at b/a 0.3."""
    m, Re, r = floats(logm), floats(re_kpc), floats(r_kpc)
    Re = np.where((Re > 0) & np.isfinite(Re), Re, np.nan)
    r = np.where((r >= 0) & np.isfinite(r), r, np.nan)
    n = _index(n, 0.6, 8.0)
    b = 2 * n - 1 / 3 + 0.009876 / n
    return m + np.log10(b ** (2 * n) / (2 * np.pi * n * Re ** 2 * gamma(2 * n))) - b * (r / Re) ** (1 / n) / np.log(10) - _log_q(q)


def mass_trend_residual(y, logm, degree=2, weights=None, pivot=10.0):
    """Residual of y about a polynomial in (log M - pivot): degree 2 and pivot 10 make a quadratic mass control.
    Returns (residual, coef). Only finite positive weights enter the fit. Predict at all finite masses.
    A residual at fixed mass is only as good as the mass: propagate the mass error before reading a slope."""
    y, x = column(y), column(logm) - pivot
    if y.ndim != 1 or y.shape != x.shape:
        raise ValueError("give one measurement and one mass per host")
    ok = np.isfinite(y) & np.isfinite(x)
    w = None
    if weights is not None:
        weights = np.broadcast_to(column(weights), x.shape)
        if np.any(weights < 0):
            raise ValueError("negative mass control weights")
        ok &= np.isfinite(weights) & (weights > 0)
        w = np.sqrt(weights[ok])
    if np.unique(x[ok]).size <= degree:
        raise ValueError("a degree-d mass control needs at least d+1 distinct masses with positive weights")
    c = np.polyfit(x[ok], y[ok], degree, w=w)
    return y - np.polyval(c, x), c


# ------------------------------------------------------------------ the supernova inside its host
def light_fraction(d, n):
    """Share of a Sersic-n profile's projected light inside d half-light radii (elliptical), exact b_n, n in [0.5, 6]."""
    n = _index(n, 0.5, 6.0)
    d = floats(d)
    return gammainc(2 * n, gammaincinv(2 * n, 0.5) * np.where(d >= 0, d, np.nan) ** (1 / n))


def escape_terms(logm, re_kpc, n, d_dlr):
    """(v_SN, v_Re, dv) in km/s: stellar escape speed at the supernova's radius, at R_e, and their difference (a split
    into compactness and position; dv > 0 inside R_e).

    d_dlr is that radius in units of the SAME re_kpc, as in sn_position.  A d_DLR with a floor on the size gives a v_SN that is too
    high (136 instead of 86 km/s for log M 9.5, R_e 0.2", z 0.1, 2" away)."""
    v = escape_speed(logm, re_kpc, n, d_dlr)
    h = escape_speed(logm, re_kpc, n, np.ones_like(floats(d_dlr)))
    return v, h, v - h


def sn_position(sn_ra, sn_dec, host_ra, host_dec, type_, shape_r, e1, e2, sersic, z, logm=None,
                sigma_pos_arcsec=0.0, sigma_logre=0.0, sigma_e=0.0, n_mc=0, seed=0, *, da_mpc=None):
    """Where the supernova sits in its host, from the Tractor ellipse (PA north through east, sky.tractor_ellipse).

    Returns a DataFrame: sep_arcsec, sep_kpc, d_dlr (separation over the fitted half-light ellipse radius toward the SN; no floor
    on the size), re_kpc, r_sn_kpc = d_DLR R_e (semi-major axis of the ellipse through the SN: the radius in the disc plane, no
    3-D deprojection; no size enters it, and it is never below sep_kpc), q, measured (ellipse
    fitted), angle_major (0 = along the major axis, 90 = minor; nan unless measured and off-centre), angle_plane (in the
    disc plane, tan = tan(angle)/q; meaningful for discs), n, light_inside (light_fraction at d_DLR) and, with logm,
    v_sn, v_re, dv.  Everything in kpc or km/s is nan where z <= 0 unless an independent angular-diameter
    distance da_mpc is given (scalar or column, in Mpc). With n_mc > 0 adds *_err columns (SD over draws of SN
    position, log R_e and e1/e2).  The errors are numbers or one value per supernova, zero by default; sigma(log R_e) is 0.075 dex against Euclid at z < 0.1, and Tractor's ivar is
    ~100 times too small.  The same z sets kpc for every row: use the distance redshift.  When the position error is
    comparable to the DLR, d_DLR near the centre is biased high (it is a length) and its SD error under-covers (tests).
    PSF and DUP hosts get nan here; hosts.dlr_vote floors them at 0.5" instead.  A catalogued R_e below 0.5" is itself uncertain:
    r_sn_kpc does not use it and v_sn hardly depends on it well outside the galaxy, but v_re does.
    """
    dx, dy = offsets(*map(column, (sn_ra, sn_dec, host_ra, host_dec)))
    t = np.atleast_1d(strings(type_))
    if t.ndim == 2 and t.shape[1] == 1:
        t = t[:, 0]
    if logm is not None:
        logm = column(logm)
    num = [np.atleast_1d(column(v)) for v in (dx, dy, z, shape_r, e1, e2, sersic)]
    da = None if da_mpc is None else column(da_mpc)
    shape = np.broadcast_shapes(t.shape, *(v.shape for v in num), np.shape(logm), np.shape(da))
    if len(shape) != 1:
        raise ValueError("sn_position needs scalar or single-column inputs")
    dx, dy, z, r, a1, a2, s = (np.array(np.broadcast_to(v, shape), float) for v in num)
    t = np.broadcast_to(t, shape)
    n = np.where(t == "DEV", 4.0, np.where(np.isin(t, ["EXP", "REX", "PSF"]) | ~(s > 0), 1.0, s))     # = measure.sersic_index
    if da is None:
        kpa = COSMO.kpc_per_arcsec(z)
    else:
        if not np.all(np.isfinite(da) & (da > 0)):
            raise ValueError("da_mpc must be finite and positive")
        kpa = np.broadcast_to(da, shape) * 1.e3 * np.radians(1 / 3600.)

    def one(dx, dy, r, a1, a2, t=t):
        q, pa, meas = tractor_ellipse(t, r, a1, a2)[1:]
        good = np.isfinite(r) & (r > 0) & np.isin(t, ["EXP", "DEV", "SER", "REX"])
        arc = np.where(good, ellipse_radius(dx, dy, 1.0, q, pa), np.nan)       # semi-major axis of the ellipse through the SN, arcsec
        ux, uy = np.sin(pa), np.cos(pa)
        u, v = dx * ux + dy * uy, -dx * uy + dy * ux
        ang = np.where(meas & ((dx != 0) | (dy != 0)), np.degrees(np.arctan2(np.abs(v), np.abs(u))), np.nan)
        plane = np.degrees(np.arctan(np.tan(np.radians(ang)) / np.where(meas, q, np.nan)))
        return arc, q, meas, ang, plane
    arc, q, meas, ang, plane = one(dx, dy, r, a1, a2)
    re = np.where(np.isfinite(arc), r * kpa, np.nan)
    with np.errstate(all="ignore"):
        d = arc / r
        out = pd.DataFrame({"sep_arcsec": np.hypot(dx, dy), "sep_kpc": np.hypot(dx, dy) * kpa, "d_dlr": d, "re_kpc": re,
                            "r_sn_kpc": arc * kpa, "q": q, "measured": meas, "angle_major": ang, "angle_plane": plane, "n": n,
                            "light_inside": light_fraction(d, n)})
        if logm is not None:
            out["v_sn"], out["v_re"], out["dv"] = escape_terms(logm, re, n, d)
    if n_mc > 0:
        rng, logm = np.random.default_rng(seed), None if logm is None else np.broadcast_to(logm, shape)
        sp, sr, se = (np.broadcast_to(np.atleast_1d(column(v)), shape) for v in (sigma_pos_arcsec, sigma_logre, sigma_e))
        errors = []
        for k in range(0, max(shape[0], 1), MC_BLOCK):                          # 26 kB per supernova at n_mc 200
            b = slice(k, k + MC_BLOCK)
            errors.append(_mc_errors(out.iloc[b], rng=rng, one=lambda *v, b=b: one(*v, t=t[b]), dx=dx[b], dy=dy[b], r=r[b], a1=a1[b], a2=a2[b],
                                     kpa=kpa[b], n=n[b], logm=None if logm is None else logm[b],
                                     sp=sp[b], sr=sr[b], se=se[b], n_mc=n_mc))
        for k in errors[0]:
            out[k] = np.concatenate([e[k] for e in errors])
    return out


MC_BLOCK = 20_000        # supernovae drawn together in sn_position


def _mc_errors(out, rng, one, dx, dy, r, a1, a2, kpa, n, logm, sp, sr, se, n_mc):
    """dict <column>_err: the SD of each quantity over n_mc draws."""
    result = {}
    with np.errstate(all="ignore"):
        sh = (n_mc,) + dx.shape
        # An ellipse aligned with an axis has a zero *measured* component, not a zero error.
        # tractor_ellipse already keeps REX and other fixed round models round.
        arc, _, _, A, _ = one(dx + rng.normal(0, sp, sh), dy + rng.normal(0, sp, sh), r * 10 ** (dr := rng.normal(0, sr, sh)),
                              a1 + rng.normal(0, se, sh), a2 + rng.normal(0, se, sh))
        D, R = arc / (r * 10 ** dr), r * 10 ** dr * kpa
        cols = [("d_dlr", D), ("r_sn_kpc", arc * kpa), ("angle_major", A), ("light_inside", light_fraction(D, n))]
        if logm is not None:
            V = escape_speed(logm, R, n, D)
            cols += [("v_sn", V), ("dv", V - escape_speed(logm, R, n, np.ones_like(D)))]
        for k, v in cols:
            keep = np.isfinite(out[k].to_numpy()) & np.isfinite(v).any(axis=0)
            err = np.full(len(out), np.nan)
            draws = v[:, keep]
            err[keep] = np.nanstd(np.where(np.isfinite(draws), draws, np.nan), axis=0)
            result[k + "_err"] = err
    return result

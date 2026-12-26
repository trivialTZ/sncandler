"""Light-curve parameters without SALT: peak time and brightness, declines, colour curve, second maximum,
late tail, pseudo-bolometric light and the gamma-ray escape time.

Frames and units
    time   MJD in, rest-frame days inside: phase = (mjd - t_ref) / (1 + z_hel).  z_hel, never z_cmb.
    flux   any linear unit with one zero point per band; negative fluxes are kept (dropping them biases faint epochs)
    bands  observer bands at rest-frame phases, NO K-correction: dm15 of ZTF g at z = .07 is not dm15(B).  kcorr()
           gives a Hsiao-template correction if you need rest-frame B.
    t_max_mjd (time of maximum light) and t_gamma_days (gamma-ray escape time) are different quantities.

Method (each part passed checks against injections or published values)
    one band   zero-mean Matern-3/2 GP in flux, amplitude and length scale by marginal likelihood, length 3-20 d,
               500 joint posterior draws; each draw finds its own maximum.
               CSP-I DR3 B against Krisciunas+17 direct values: dm15 median -.005, NMAD .034, rms .055 (58 SNe); t_max
               NMAD .23 d.
    second max 2-D GP (time x wavelength, constant x RBF + white), first + to - zero of d2F/dt2 at +13..+35 d after
               the peak, F2 = mean normalised flux +15..+40 d (Deckers+25 method).
               79 public DR2 SNe: t2(r) - Deckers +.08 d, NMAD .47 d, Spearman .93; F2 NMAD .007.
    late tail  F = A 10^(-0.4 s (p - 60)) on +40..+90 d, least squares in flux.
    t_gamma    Jeffery deposition from L(+60)/L(peak).  DIFFERENTIAL ONLY: a planted +4 d returns +3.95 d;
               absolute per-SN values are not calibrated.

Lessons
  * the length scale sits at its 20-d bound in most fits at 2-3 d cadence.  The curve is then over-smoothed: t_max
    early by .2-.6 d and dm15 low by .03-.06 mag (SYNTHETIC SALT3 g, z .05, 3-d cadence, 3 % noise); ZTF DR2 g maxima
    fall .3 d before the SALT t0.  The draw errors are conservative (injections: pull NMAD .6) but do not include this.
  * dm15 from one band is noisy (split-half r .60-.67 for ZTF g).  As a width regressor it dilutes the slope.  Use errors in
    variables or instrument it with a second width.  dm15(r) carries almost no width information.
  * a two-dimensional GP across bands biases widths (dm15(g) 28 % low) and jumps colours when i joins; widths here are
    one-band fits.  Only second_maximum uses 2-D, as the published method does.
  * a maximum with no point 1-10 d before it is biased (t_max late .4-.8 d, dm15 scatter 2x): see 'bracketed'.
  * peak S/N below 10 biases dm15 by up to -.09 mag; the peak extraction bias tracks S/N.
  * no s_BV here.  The arg-max of the GP B - V curve against Burns+18 on CSP-I DR3 gave median +.025, NMAD .07 and
    rms .15 (47 SNe; heavy tails to -.27), and on ZTF cadence the same rule had split-half reliability .26.  Use SNooPy for s_BV.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, optimize

from .samples import floats, row_labels

SQRT3 = np.sqrt(3.0)
ELL = (3.0, 20.0)                 # rest days
AMP = (1e-3, 1e2)                 # relative to the band's largest in-window flux
DT = 0.05                         # grid step, d
LN10 = 2.5 / np.log(10)


# ------------------------------------------------------------------ one-band GP
def _m32(a, b, amp, ell):
    r = SQRT3 * np.abs(np.subtract.outer(np.asarray(a, float), np.asarray(b, float))) / ell
    return amp * amp * (1 + r) * np.exp(-r)


def _nlml(th, y, noise, D):
    a2, ell = np.exp(2 * th[0]), np.exp(th[1])
    r = SQRT3 * D / ell
    E = np.exp(-r)
    Kf = a2 * (1 + r) * E
    try:
        L = linalg.cholesky(Kf + noise, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return 1e25, np.zeros(2)
    al = linalg.cho_solve((L, True), y, check_finite=False)
    W = np.outer(al, al) - linalg.cho_solve((L, True), np.eye(len(y)), check_finite=False)
    nl = 0.5 * y @ al + np.log(np.diag(L)).sum() + 0.5 * len(y) * np.log(2 * np.pi)
    return nl, np.array([-0.5 * np.sum(W * 2 * Kf), -0.5 * np.sum(W * a2 * r * r * E)])


def _errors(err, flux_cov):
    e = floats(err)
    if flux_cov is None:
        return e, None
    C = floats(flux_cov)
    if C.shape != (len(e), len(e)) or not np.isfinite(C).all() or np.any(np.diag(C) <= 0):
        raise ValueError("flux_cov must be a finite square covariance in observation order with positive variances")
    return np.sqrt(np.diag(C)), C


def _observations(time, flux, err):
    t, y, e = map(floats, (time, flux, err))
    if t.ndim != 1 or y.shape != t.shape or e.shape != t.shape:
        raise ValueError("need one flux and error per time")
    return t, y, e, np.isfinite(t) & np.isfinite(y) & np.isfinite(e) & (e > 0)


def fit_gp(t, flux, err, ell_bounds=ELL, *, flux_cov=None):
    """Zero-mean Matern-3/2 GP in flux. An optional full noise covariance replaces the diagonal from err."""
    e, C = _errors(err, flux_cov)
    t, y, e, valid = _observations(t, flux, e)
    if len(t) < 2 or not valid.all():
        return None
    s = y.max() if y.max() > 0 else np.abs(y).max()
    if not (np.isfinite(s) and s > 0):
        return None
    yn, D = y / s, np.abs(np.subtract.outer(t, t))
    noise = np.diag((e / s) ** 2) if C is None else C / s ** 2
    if C is not None:
        rho = C / np.outer(e, e)
        if not np.allclose(rho, rho.T, atol=1e-10, rtol=1e-10) or np.linalg.eigvalsh(rho)[0] < -1e-9:
            raise ValueError("flux_cov must be symmetric and positive semidefinite")
    b = [tuple(np.log(AMP)), tuple(np.log(ell_bounds))]
    a0 = float(np.clip(np.log(max(np.std(yn), 0.3)), *b[0]))
    best = None
    for l0 in (4.0, 8.0, 15.0):
        try:
            r = optimize.minimize(_nlml, [a0, np.log(np.clip(l0, *ell_bounds))], args=(yn, noise, D), jac=True, method="L-BFGS-B", bounds=b)
        except (ValueError, FloatingPointError):
            continue
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    if best is None or best.fun >= 1e24:
        return None
    amp, ell = np.exp(best.x)
    try:
        L = linalg.cholesky(_m32(t, t, amp, ell) + noise, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return None
    return dict(t=t, scale=s, amp=amp, ell=ell, L=L, alpha=linalg.cho_solve((L, True), yn, check_finite=False),
                ell_at_bound=bool(min(abs(best.x[1] - b[1][0]), abs(best.x[1] - b[1][1])) < 1e-3))


def gp_mean(gp, tg):
    return _m32(tg, gp["t"], gp["amp"], gp["ell"]) @ gp["alpha"] * gp["scale"]


def gp_draws(gp, tg, n, rng):
    """(len(tg), n) joint posterior draws in flux units, at the fitted hyperparameters."""
    Ks = _m32(gp["t"], tg, gp["amp"], gp["ell"])
    V = linalg.solve_triangular(gp["L"], Ks, lower=True, check_finite=False)
    C = _m32(tg, tg, gp["amp"], gp["ell"]) - V.T @ V
    C, jit = 0.5 * (C + C.T), 1e-10 * gp["amp"] ** 2
    for _ in range(4):
        try:
            Lc = np.linalg.cholesky(C + jit * np.eye(len(tg)))
            break
        except np.linalg.LinAlgError:
            jit *= 10
    else:
        w, U = np.linalg.eigh(C)
        Lc = U * np.sqrt(np.clip(w, 0, None))
    return ((Ks.T @ gp["alpha"])[:, None] + Lc @ rng.standard_normal((len(tg), n))) * gp["scale"]


def _q(x):
    q = np.quantile(x, [0.16, 0.5, 0.84], method="inverted_cdf")      # order statistics: +inf (undefined draws) allowed
    return 0.5 * float(q[2] - q[0]) if np.isfinite(q[[0, 2]]).all() else np.inf


def _draw_grid(tm, phases, radius):
    """Round each requested phase once and include its shift from every candidate maximum.

    Build the union of these windows to avoid a dense GP across unused gaps.
    """
    pad = int(round(radius / DT))
    offsets = np.rint(np.r_[0., phases] / DT).astype(int)
    ticks = offsets[:, None] + np.arange(-pad, pad + 1)
    grid, rows = np.unique(ticks, return_inverse=True)
    return tm + DT * grid, rows.reshape(ticks.shape)


def anchor(mjd, flux, err, snr=5.0):
    """MJD of the brightest point with S/N >= snr (a starting reference, not a maximum); nan if none."""
    t, f, e, valid = _observations(mjd, flux, err)
    k = valid & (f >= snr * e)
    return float(t[k][np.argmax(f[k])]) if k.any() else np.nan


# ------------------------------------------------------------------ peak and declines
def peak(mjd, flux, err, z_hel=0.0, t_ref=None, deltas=(15.0,), window=(-20.0, 50.0), ell_bounds=ELL, zp=None, n_draws=500, seed=0, *, flux_cov=None):
    """Time and flux of maximum and Delta m over rest-frame `deltas` days (15 -> dm15; -10 -> rise) for one band.

    With many visits per night (Rubin's deep fields) give nightly means, lightcurves.nightly: the time grows as the cube of the number of points.
    SYNTHETIC, 40 visits in each of 23 nights: 0.7 s, from the means 0.02 s, and dm15 agrees to 0.0004 mag.
    For correlated noise, flux_cov is the full measurement covariance in the order and squared units of flux. Its
    diagonal replaces err and its submatrix within the rest-frame window is used in the GP.
    Returns a dict: t_max_mjd, t_max_err (observer days), peak_flux, peak_mag (if zp), dm<d> and dm<d>_err, peak_snr,
    bracketed, ok, reason ('' or ';'-joined: lt3_points_in_window, gp_fit_failed, max_at_window_edge,
    no_snr5_within_3d_of_tmax, no_point_in_p10_p20, lt3_points_in_m10_p25, peak_not_constrained (error of the peak above
    0.5 mag), nonpositive_flux_at_<d>,
    nonpositive_draws_at_<d> when the decline has no finite upper 84th percentile). Values are the
    mean-curve ones; errors are half the 16-84 % range of the draws (each draw has its own maximum within +-10 d).
    """
    if z_hel is None or not np.isfinite(z_hel) or z_hel <= -1:
        raise ValueError("need a finite z_hel above -1 for time dilation")
    if n_draws < 2:
        raise ValueError("need at least two draws to estimate peak errors")
    deltas = np.atleast_1d(floats(deltas))
    if deltas.ndim != 1 or not np.isfinite(deltas).all():
        raise ValueError("deltas must be finite rest-frame days")
    err, C = _errors(err, flux_cov)
    mjd, flux, err, valid = _observations(mjd, flux, err)
    t_ref = anchor(mjd, flux, err) if t_ref is None else t_ref
    o = dict(t_max_mjd=np.nan, t_max_err=np.nan, peak_flux=np.nan, peak_mag=np.nan, peak_mag_err=np.nan, peak_snr=np.nan, ell=np.nan,
             ell_at_bound=False, n_fit=0, bracketed=False, ok=False, reason="", **{f"dm{d:g}": np.nan for d in deltas}, **{f"dm{d:g}_err": np.nan for d in deltas})
    p = (mjd - t_ref) / (1 + z_hel)
    w = (p >= window[0]) & (p <= window[1]) & valid
    t, y, e = p[w], flux[w], err[w]
    o["n_fit"] = int(w.sum())
    if not np.isfinite(t_ref):
        return o | dict(reason="no_snr5_point_for_reference")
    if w.sum() < 3:
        return o | dict(reason="lt3_points_in_window")
    gp = fit_gp(t, y, e, ell_bounds, flux_cov=None if C is None else C[np.ix_(w, w)])
    if gp is None:
        return o | dict(reason="gp_fit_failed")
    o.update(ell=gp["ell"], ell_at_bound=gp["ell_at_bound"])
    g = np.arange(window[0], window[1] + DT / 2, DT)
    tm = g[np.argmax(gp_mean(gp, g))]
    if min(tm - window[0], window[1] - tm) < 0.5:
        return o | dict(t_max_mjd=t_ref + tm * (1 + z_hel), reason="max_at_window_edge")
    f = tm + np.arange(-DT, DT + 1e-9, 0.001)
    mf = gp_mean(gp, f)
    tm, fpk = float(f[np.argmax(mf)]), float(mf.max())
    d = t - tm
    why = [r for r, bad in (("no_snr5_within_3d_of_tmax", not np.any((np.abs(d) <= 3) & (y / e >= 5))),
                            ("no_point_in_p10_p20", not np.any((d >= 10) & (d <= 20))),
                            ("lt3_points_in_m10_p25", np.sum((d >= -10) & (d <= 25)) < 3)) if bad]
    fd = gp_mean(gp, tm + np.array(deltas, float))
    for dd, v in zip(deltas, fd):
        if fpk > 0 and v > 0:
            o[f"dm{dd:g}"] = -2.5 * np.log10(v / fpk)
        else:
            why.append(f"nonpositive_flux_at_{dd:g}")
    tg, rows = _draw_grid(tm, deltas, 10.)
    F = gp_draws(gp, tg, n_draws, np.random.default_rng(seed))
    j = np.argmax(F[rows[0]], axis=0)
    c = np.arange(n_draws)
    fp = F[rows[0, j], c]
    for dd, indices in zip(deltas, rows[1:]):
        fx = F[indices[j], c]
        ok = (fp > 0) & (fx > 0)
        x = np.full(n_draws, np.inf)
        x[ok] = -2.5 * np.log10(fx[ok] / fp[ok])
        o[f"dm{dd:g}_err"] = _q(x)
        if np.isfinite(o[f"dm{dd:g}"]) and not np.isfinite(o[f"dm{dd:g}_err"]):
            why.append(f"nonpositive_draws_at_{dd:g}")
    sd = float(np.std(fp))
    if fpk > 0 and LN10 * sd / fpk > 0.5:                    # the curve through a gap can swing magnitudes above the points
        why.append("peak_not_constrained")
    o.update(t_max_mjd=t_ref + tm * (1 + z_hel), t_max_err=_q(tg[rows[0, j]]) * (1 + z_hel), peak_flux=fpk, peak_snr=fpk / sd if sd > 0 else np.inf,
             bracketed=bool(np.any((d >= -10) & (d <= -1)) and np.any((d >= 1) & (d <= 10))), ok=not why, reason=";".join(why))
    if zp is not None and fpk > 0:
        o.update(peak_mag=zp - 2.5 * np.log10(fpk), peak_mag_err=LN10 * sd / fpk)
    return o


# ------------------------------------------------------------------ colours
def colour(blue, red, z_hel=0.0, t_ref=None, phases=(0.0, 5.0, 15.0, 20.0, 30.0), n_draws=500, seed=0, **kw):
    """Colour curve blue - red (mag) at rest phases after the BLUE band's maximum, from two independent one-band GPs.

    blue, red: (mjd, flux, err, zp).  Returns dict(peak=peak(blue), phases, colour, colour_err, cov, ok, reason).
    colour = (zp_b - zp_r) - 2.5 log10(F_b / F_r): AB only if both zero points are AB.  Each blue draw finds its own
    maximum (+-8 d); a phase with fewer than 84 % of draws positive in both bands is nan ('nonpositive_draws').
    Any number of phases, before the maximum too: SYNTHETIC, 40 repeats, the error at -12..+15 d is 1.0-1.7 times the scatter.
    Rows with a flux or error that is not finite, or an error <= 0, are left out. Covariance uses draws jointly defined over
    the retained phases only. With at most 20 such draws the errors are unavailable and ok is False.
    """
    if "flux_cov" in kw:
        raise ValueError("colour assumes independent errors in two bands. A single flux_cov is ambiguous")
    (mb, fb, eb), (mr, fr, er) = ((t[k], f[k], e[k]) for t, f, e, k in (_observations(*blue[:3]), _observations(*red[:3])))
    zb, zr = blue[3], red[3]
    t_ref = anchor(mb, fb, eb) if t_ref is None else t_ref
    pk = peak(mb, fb, eb, z_hel, t_ref, (15.0,), n_draws=n_draws, seed=seed, **kw)
    ph = np.atleast_1d(floats(phases))
    if ph.ndim != 1 or not ph.size or not np.isfinite(ph).all():
        raise ValueError("need one or more finite rest-frame phases")
    o = dict(peak=pk, phases=ph, colour=np.full(len(ph), np.nan), colour_err=np.full(len(ph), np.nan), cov=np.full((len(ph),) * 2, np.nan), ok=False, reason=pk["reason"])
    if not np.isfinite(pk["peak_flux"]):
        return o
    tm = (pk["t_max_mjd"] - t_ref) / (1 + z_hel)
    gps = [fit_gp(p[k], f[k], e[k], kw.get("ell_bounds", ELL)) for p, f, e in (((mb - t_ref) / (1 + z_hel), fb, eb), ((mr - t_ref) / (1 + z_hel), fr, er))
           for k in [np.abs(p - tm - 15) <= 35]]
    pr = (mr - t_ref) / (1 + z_hel) - tm
    if gps[0] is None:
        return o | dict(reason="blue: gp_fit_failed")
    if gps[1] is None or np.sum((pr >= -10) & (pr <= 25)) < 3:
        return o | dict(reason="red: lt3_points_in_m10_p25 or gp_fit_failed")
    rng = np.random.default_rng(seed)
    tg, rows = _draw_grid(tm, ph, 8.)
    Fb, Fr = gp_draws(gps[0], tg, n_draws, rng), gp_draws(gps[1], tg, n_draws, rng)
    j = np.argmax(Fb[rows[0]], axis=0)
    c = np.arange(n_draws)
    D = np.full((len(ph), n_draws), np.nan)
    for i, indices in enumerate(rows[1:]):
        a, b = Fb[indices[j], c], Fr[indices[j], c]
        k = (a > 0) & (b > 0)
        D[i, k] = (zb - zr) - 2.5 * np.log10(a[k] / b[k])
    mb_, mr_ = gp_mean(gps[0], tm + ph), gp_mean(gps[1], tm + ph)
    good = (np.isfinite(D).mean(axis=1) >= 0.84) & (mb_ > 0) & (mr_ > 0)
    o["colour"][good] = (zb - zr) - 2.5 * np.log10(mb_[good] / mr_[good])
    why = [pk["reason"], "" if good.all() else "nonpositive_draws"]
    if good.any():
        full = np.isfinite(D[good]).all(axis=0)
        if full.sum() > 20:
            o["cov"][np.ix_(good, good)] = np.atleast_2d(np.cov(D[np.ix_(good, full)]))
            o["colour_err"] = np.sqrt(np.diag(o["cov"]))
        else:
            why.append("too_few_joint_draws")
    return o | dict(ok=not any(why), reason=";".join(filter(None, why)))


# ------------------------------------------------------------------ second maximum (Deckers+25 method)
def second_maximum(t, lam, flux, err, peak_lam, measure_lam, n_draws=500, seed=0, t2_window=(13.0, 35.0), f2_window=(15.0, 40.0)):
    """Time t2 and strength F2 of the red / near-infrared second maximum from a 2-D GP over all bands.

    t: rest phase (d) relative to an estimate of maximum within 10 days. An optimum at either edge is rejected
    (peak_at_window_edge). lam: band effective wavelength (A) per point. Supply flux and error on a common scale.
    Deckers+25 inputs: nightly means, fractional error floors 2.5 / 3.5 / 6 % in ZTF g / r / i, phases -15..+50.
    Kernel: constant x RBF(time) x RBF(wavelength) + white noise, zero mean, maximum likelihood (3 starts).
    t2 = first + to - zero crossing of d2F/dt2 in `t2_window` after the peak of the band at peak_lam (rest days);
    F2 = mean of F / F_peak over `f2_window`.  Errors: n_draws resamplings of the fluxes at fixed hyperparameters.
    A time scale above 44 d is refused ('time_scale_gt_44d'), as Deckers do.  Returns dict(t2, t2_err, F2, F2_err, ...).
    Smoothing pulls t2 early on sparse or noisy data (SYNTHETIC: -1.4 d at 1.5-d cadence and 3 % noise, ~0 when dense);
    the resampling error (~.3 d) does not include it, and agreement with Deckers (same method) does not test it.
    """
    for window in (t2_window, f2_window):
        if len(window) != 2 or not np.isfinite(window).all() or window[0] >= window[1]:
            raise ValueError("t2_window and f2_window need finite increasing endpoints")
    t, y, e, valid = _observations(t, flux, err)
    lam = floats(lam)
    if lam.shape != t.shape:
        raise ValueError("need one band wavelength per observation")
    valid &= np.isfinite(lam) & (lam > 0)
    t, lam, y, e = (v[valid] for v in (t, lam, y, e))
    s = np.max(y[(lam == peak_lam) & (np.abs(t) <= 15)], initial=0)
    o = dict(t2=np.nan, t2_err=np.nan, F2=np.nan, F2_err=np.nan, t_peak=np.nan, ell_t=np.nan, ok=False, reason="")
    if not s > 0:
        return o | dict(reason="no_flux_near_peak")
    y, e = y / s, e / s
    Dt, Dl = np.subtract.outer(t, t), np.subtract.outer(lam, lam)

    def K(th, dt, dl):
        return np.exp(th[0] - 0.5 * dt ** 2 / np.exp(2 * th[1]) - 0.5 * dl ** 2 / np.exp(2 * th[2]))

    def nll(th):
        try:
            c = linalg.cho_factor(K(th, Dt, Dl) + np.diag(e ** 2 + np.exp(th[3])), lower=True)
        except linalg.LinAlgError:
            return 1e10
        return float(0.5 * y @ linalg.cho_solve(c, y) + np.log(np.diag(c[0])).sum())
    bnd = [(np.log(1e-4), np.log(1e2)), (0.0, np.log(200.0)), (np.log(100.0), np.log(1e5)), (np.log(1e-8), 0.0)]
    th = min((optimize.minimize(nll, [np.log(max(np.var(y), 1e-3)), np.log(a), np.log(b), np.log(1e-4)], method="L-BFGS-B", bounds=bnd)
              for a, b in ((10, 2000), (20, 5000), (40, 1000))), key=lambda r: r.fun).x
    o["ell_t"] = lt = float(np.exp(th[1]))
    if lt > 44:
        return o | dict(reason="time_scale_gt_44d")
    c = linalg.cho_factor(K(th, Dt, Dl) + np.diag(e ** 2 + np.exp(th[3])), lower=True)
    Y = np.column_stack([y, y[:, None] + e[:, None] * np.random.default_rng(seed).standard_normal((len(y), n_draws))])
    A = linalg.cho_solve(c, Y)
    # Cover both windows for every candidate peak, including the integration
    # endpoints. A fixed grid ending at +50 truncated late windows.
    lo, hi = min(-10., t2_window[0], f2_window[0]) - 10., max(10., t2_window[1], f2_window[1]) + 10.
    g = np.round(DT * np.arange(np.floor(lo / DT), np.ceil(hi / DT) + 1), 4)
    Kp = K(th, np.subtract.outer(g, t), np.subtract.outer(np.full(len(g), peak_lam), lam))
    dt = np.subtract.outer(g, t)
    Km = K(th, dt, np.subtract.outer(np.full(len(g), measure_lam), lam))
    m, m2 = Km @ A, (Km * (dt ** 2 / lt ** 4 - 1 / lt ** 2)) @ A
    w = (g >= -10) & (g <= 10)
    tp = g[w][np.argmax((Kp @ A)[w], axis=0)]
    if abs(tp[0]) >= 10:
        return o | dict(reason="peak_at_window_edge", t_peak=float(tp[0]))
    t2, F2 = np.full(n_draws + 1, np.nan), np.full(n_draws + 1, np.nan)
    for j in range(n_draws + 1):
        if abs(tp[j]) >= 10:
            continue
        k = (g >= tp[j] + t2_window[0]) & (g <= tp[j] + t2_window[1])
        sg = np.sign(m2[k, j])
        hit = np.flatnonzero((sg[:-1] > 0) & (sg[1:] <= 0))
        if len(hit):
            i, a, b = hit[0], m2[k, j][hit[0]], m2[k, j][hit[0] + 1]
            t2[j] = g[k][i] + (a / (a - b) if b != a else 0.5) * DT - tp[j]
        pkv = m[(g >= tp[j] - 10) & (g <= tp[j] + 10), j].max()
        if pkv > 0:
            left, right = tp[j] + f2_window[0], tp[j] + f2_window[1]
            nodes = np.r_[left, g[(g > left) & (g < right)], right]
            F2[j] = np.trapezoid(np.interp(nodes, g, m[:, j]) / pkv, nodes) / (right - left)
    sd = lambda x: float(np.nanstd(x[1:], ddof=1)) if np.isfinite(x[1:]).sum() > 2 else np.nan  # noqa: E731
    return o | dict(t2=t2[0], t2_err=sd(t2), F2=F2[0], F2_err=sd(F2), t_peak=float(tp[0]), t2_defined=float(np.isfinite(t2[1:]).mean()),
                    ok=bool(np.isfinite(t2[0])), reason="" if np.isfinite(t2[0]) else "no_inflection_in_window")


def second_max_coverage(t, band, flux, err, measure_band):
    """Deckers+25 Sect. 2.2 rules on nightly points (S/N >= 3 = detection); returns '' or the failed rules."""
    t, flux, err, valid = _observations(t, flux, err)
    band = row_labels(band, len(t), "band").astype(str)
    d = valid & (flux >= 3 * err)
    why = [r for r, bad in (("lt7_detections", d.sum() < 7), ("lt2_bands_detected", len(set(band[d])) < 2),
                            ("no_band_2_before_2_after", not any(np.sum(d & (band == b) & (t < 0)) >= 2 and np.sum(d & (band == b) & (t > 0)) >= 2 for b in set(band))),
                            ("lt4_detections_10_40", np.sum(d & (band == measure_band) & (t >= 10) & (t <= 40)) < 4)) if bad]
    return ";".join(why)


# ------------------------------------------------------------------ late tail, bolometric, gamma-ray escape
def tail_slope(phase, flux, err, window=(40.0, 90.0), pivot=60.0):
    """F = A 10^(-0.4 s (p - pivot)) by least squares in flux (negative fluxes kept), phase in rest days from maximum.

    Returns dict(s [mag/d], s_err, A [flux at pivot], A_err, ok, reason in n_lt6, n70_lt2, not_converged, snr_lt5).
    The slope barely sees trapping (+.0003 mag/d for 3-8 d of t_gamma): use m(+60) - m(peak) for that.
    """
    p, f, e, valid = _observations(phase, flux, err)
    k = (p >= window[0]) & (p <= window[1]) & valid
    o = dict(s=np.nan, s_err=np.nan, A=np.nan, A_err=np.nan, n=int(k.sum()), n70=int(np.sum(k & (p >= 70))), ok=False, reason="")
    if o["n"] < 6 or o["n70"] < 2:
        return o | dict(reason="n_lt6" if o["n"] < 6 else "n70_lt2")
    p, f, e, w = p[k], f[k], e[k], 1 / e[k] ** 2
    S = np.arange(-0.03, 0.15001, 0.002)
    B = 10 ** (-0.4 * S[:, None] * (p - pivot))
    A = (B * w * f).sum(1) / (B * B * w).sum(1)
    i = int(np.argmin((w * (f - A[:, None] * B) ** 2).sum(1)))
    try:
        v, C = optimize.curve_fit(lambda x, a, s: a * 10 ** (-0.4 * s * (x - pivot)), p, f, p0=[A[i], S[i]], sigma=e, absolute_sigma=True, maxfev=4000)
    except (RuntimeError, ValueError):
        return o | dict(reason="not_converged")
    if not (np.all(np.isfinite(C)) and C[0, 0] > 0):
        return o | dict(reason="not_converged")
    o.update(A=v[0], s=v[1], A_err=np.sqrt(C[0, 0]), s_err=np.sqrt(C[1, 1]))
    return o | dict(ok=bool(v[0] / o["A_err"] >= 5), reason="" if v[0] / o["A_err"] >= 5 else "snr_lt5")


def pseudo_bolometric(lam, flam, lam_uv_end=None, ir_tail=True):
    """Integral of f_lambda over band nodes (trapezoid), plus an optional linear UV wedge to lam_uv_end and a
    Rayleigh-Jeans tail f lam / 3 beyond the reddest node.  lam (n,) ascending in A; flam (n, ...) dereddened f_lambda
    at the band effective wavelengths (convert magnitudes with the band's own zero point, not AB by default)."""
    lam, flam = floats(lam), floats(flam)
    if lam.ndim != 1 or len(lam) < 2 or not np.isfinite(lam).all() or lam[0] <= 0 or np.any(np.diff(lam) <= 0):
        raise ValueError("lam must contain at least two finite positive wavelengths in strictly increasing order")
    if flam.ndim == 0 or flam.shape[0] != len(lam):
        raise ValueError("first axis of flam must match lam")
    tot = np.sum(0.5 * (flam[1:] + flam[:-1]) * np.diff(lam).reshape((-1,) + (1,) * (flam.ndim - 1)), axis=0)
    if lam_uv_end is not None:
        tot = tot + 0.5 * flam[0] * max(lam[0] - lam_uv_end, 0.0)
    return tot + (flam[-1] * lam[-1] / 3.0 if ir_tail else 0.0)


def _eps(t):
    """Ni and Co decay power per gram of 56Ni at day t (erg/s/g; Nadyozhin 1994): gamma-ray + positron parts."""
    return 3.9e10 * np.exp(-t / 8.8), 6.78e9 * (np.exp(-t / 111.3) - np.exp(-t / 8.8))


def deposition(t, t_gamma, positron=0.032):
    """Deposited power per gram of initial 56Ni with trapping 1 - exp(-(t_gamma / t)^2) (Jeffery 1999); positrons local."""
    a, b = _eps(np.asarray(t, float))
    g = 1 - np.exp(-(np.asarray(t_gamma, float) / t) ** 2)
    return a * g + b * ((1 - positron) * g + positron)


def arnett_ni(l_peak, t_rise=17.0):
    """56Ni mass (Msun) from peak luminosity (erg/s): Arnett's rule, alpha = 1, full trapping at t_rise, with
    Stritzinger & Leibundgut (2005) coefficients.  With CSP u-H pseudo-bolometric peaks this agreed with Scalzo+19 to
    -.011 Msun (N = 10); it sits 10-15 % above Katz-integral values."""
    t = np.asarray(t_rise, float)
    return np.asarray(l_peak, float) / (6.45e43 * np.exp(-t / 8.8) + 1.45e43 * np.exp(-t / 111.3))


def t_gamma(ratio, days_after_peak=60.0, t_rise=17.0):
    """Gamma-ray escape time t_gamma_days from L(peak + days_after_peak) / L(peak) of the (pseudo-)bolometric curve.

    Assumes Arnett alpha = 1 and a fixed rise.  DIFFERENTIAL USE ONLY (two groups at the same width, same bands and the
    same optical fraction); the rise and alpha errors move absolute values by many days.  nan if outside 5-150 d.
    """
    def one(r):
        f = lambda t0: deposition(days_after_peak + t_rise, t0) / sum(_eps(t_rise)) - r  # noqa: E731
        return optimize.brentq(f, 5.0, 150.0, xtol=1e-4) if np.isfinite(r) and r > 0 and f(5.0) <= 0 <= f(150.0) else np.nan
    return np.vectorize(one, otypes=[float])(ratio)


def kcorr(band, z, phase, rest_band="bessellb", source="hsiao", magsys="ab"):
    """K(p) = m_band(z, p) - m_rest_band(0, p) on a template (sncosmo).  Subtract from observed magnitudes to put a
    light curve in the rest band; the template's colour, not the supernova's, sets it (mangle if colours differ)."""
    import sncosmo
    p = np.asarray(phase, float)
    mz, m0 = sncosmo.Model(source=source), sncosmo.Model(source=source)
    mz.set(z=z, t0=0.0, amplitude=1.0)
    return mz.bandmag(band, magsys, p * (1 + z)) - m0.bandmag(rest_band, magsys, p)

"""Extinction laws and what they mean for supernova colours and brightness.

Units and conventions
    wave        Angstrom.  Laws return A(lambda)/A(V); A_V = R_V E(B-V) with E(B-V) the law's NOMINAL colour excess.
    R_V label   always say which law it belongs to: one SALT colour cost is R_V 3.1 on CCM89, about 3.4 on F99 at low z
                and about 2.5 on F99 for DES bands.  cost_from_rv / rv_from_cost take the scale BY NAME, no default.
    cost        d m_B / d c of dust seen through a SALT fit (the 'beta' of reddening).  It is not R_V + 1: SALT colour per
                unit E(B-V) is about 1.07 at low z and 0.94 / 0.86 / 0.78 for DES at z < .3 / .3-.5 / >= .5.
    host dust   applied at rest wavelengths, before redshifting; Milky Way dust at observed wavelengths.  Never both twice.

Sources: CCM89 / O'Donnell 94 / Fitzpatrick 99 written out here (checked against the `extinction` package); G23 through
`dust_extinction` if installed.  Supernova band ratios use photon-counting synthetic photometry of the Hsiao template; the
cost tables come from SNANA simulations and SALT3 refits, see COST_SCALES.  Core + tail colour model: errors deconvolved;
joint colour and brightness in closed form.

Lessons
  * a SN Ia is not a galaxy: band ratios depend on phase and redshift.  Fold the supernova spectrum (band_extinction).
  * the core + tail fit is a description of a population, not a per-SN split.  Deconvolve
    colour errors and model the colour window, or the tail and width are wrong.  beta_int is degenerate with the colour noise level.
  * the errors of m_B and c from one light-curve fit are strongly correlated.  Called independent, with a true correlation of 0.7, they
    move the intrinsic colour slope of fit_joint_core_tail from 2.0 to 2.75: give it the (mB, x1, c) covariance.
  * a set of band residuals can follow 'a dust law' because intrinsic colour differences or calibration offsets of a
    few hundredths mimic it.  Run one_law on null worlds too.
"""
from __future__ import annotations

import numpy as np
from scipy import interpolate, optimize, special, stats

from ._covariance import check_covariance
from .samples import floats


# ------------------------------------------------------------------ laws, A(lambda)/A(V)
def _x(wave):
    w = np.atleast_1d(floats(wave))
    return 1e4 / np.where(w > 0., w, np.nan)


def _ccm(wave, r_v, opt):
    x = _x(wave)
    a, b = np.full_like(x, np.nan), np.full_like(x, np.nan)
    k = (x >= 0.3) & (x < 1.1)
    a[k], b[k] = 0.574 * x[k] ** 1.61, -0.527 * x[k] ** 1.61
    k = (x >= 1.1) & (x < 3.3)
    y = x[k] - 1.82
    a[k], b[k] = np.polyval(opt[0][::-1], y), np.polyval(opt[1][::-1], y)
    k = (x >= 3.3) & (x < 8)
    f = np.clip(x[k] - 5.9, 0, None)
    a[k] = 1.752 - 0.316 * x[k] - 0.104 / ((x[k] - 4.67) ** 2 + 0.341) - 0.04473 * f ** 2 - 0.009779 * f ** 3
    b[k] = -3.090 + 1.825 * x[k] + 1.206 / ((x[k] - 4.62) ** 2 + 0.263) + 0.2130 * f ** 2 + 0.1207 * f ** 3
    k = (x >= 8) & (x <= 10)
    y = x[k] - 8
    a[k], b[k] = -1.073 - 0.628 * y + 0.137 * y ** 2 - 0.070 * y ** 3, 13.670 + 4.257 * y - 0.420 * y ** 2 + 0.374 * y ** 3
    return a + b / r_v


_CCM_OPT = ([1, 0.17699, -0.50447, -0.02427, 0.72085, 0.01979, -0.77530, 0.32999], [0, 1.41338, 2.28305, 1.07233, -5.38434, -0.62251, 5.30260, -2.09002])
_OD_OPT = ([1, 0.104, -0.609, 0.701, 1.137, -1.718, -0.827, 1.647, -0.505], [0, 1.952, 2.908, -3.989, -7.985, 11.102, 5.491, -10.805, 3.347])


def ccm89(wave, r_v=3.1):
    """Cardelli, Clayton & Mathis 1989, A(lambda)/A(V); valid 1000 A - 3.3 micron (nan outside)."""
    return _ccm(wave, r_v, _CCM_OPT)


def od94(wave, r_v=3.1):
    """CCM89 with O'Donnell 1994 optical coefficients (what most 'Cardelli' codes, sncosmo's OD94Dust and SNANA use)."""
    return _ccm(wave, r_v, _OD_OPT)


def _fm90(x, r_v):
    c2 = -0.824 + 4.717 / r_v
    f = np.clip(x - 5.9, 0, None)
    return 2.030 - 3.007 * c2 + c2 * x + 3.23 * x ** 2 / ((x ** 2 - 4.596 ** 2) ** 2 + (0.99 * x) ** 2) + 0.41 * (0.5392 * f ** 2 + 0.05644 * f ** 3) + r_v


def f99(wave, r_v=3.1):
    """Fitzpatrick 1999, A(lambda)/A(V): FM90 ultraviolet below 2700 A, natural cubic spline through the optical and
    infrared anchors (as fm_unred and the `extinction` package).  Valid 910 A - 6 micron.  A(5495 A)/A_V is .979 at
    R_V 3.1, not 1: F99's R_V is defined by its anchors, so A_V = R_V E is nominal here too."""
    x = _x(wave)
    xa = np.r_[0.0, 1e4 / np.array([26500.0, 12200.0, 6000.0, 5470.0, 4670.0, 4110.0, 2700.0, 2600.0])]
    R = r_v
    ya = np.r_[np.array([0.0, 0.26469, 0.82925]) * R / 3.1,
               -0.422809 + 1.00270 * R + 2.13572e-4 * R ** 2, -5.13540e-2 + 1.00216 * R - 7.35778e-5 * R ** 2,
               0.700127 + 1.00184 * R - 3.32598e-5 * R ** 2,
               1.19456 + 1.01707 * R - 5.46959e-3 * R ** 2 + 7.97809e-4 * R ** 3 - 4.45636e-5 * R ** 4, _fm90(xa[-2:], R)]
    out = np.where(x >= 1e4 / 2700.0, _fm90(x, R), interpolate.CubicSpline(xa, ya, bc_type="natural")(x)) / R
    return np.where((x >= 1e4 / 60000.0) & (x <= 1e4 / 910.0), out, np.nan)


def calzetti00(wave, r_v=4.05):
    """Calzetti et al. 2000 eq. 4, 1200-22000 A (nan outside): attenuation of a whole star-forming galaxy, not of one star or supernova."""
    x = floats(wave) / 1e4
    x = np.where((x >= 0.12) & (x <= 2.2), x, np.nan)
    k = np.where(x < 0.63, 2.659 * (-2.156 + 1.509 / x - 0.198 / x ** 2 + 0.011 / x ** 3), 2.659 * (-1.857 + 1.040 / x)) + r_v
    return k / r_v


def g23(wave, r_v=3.1):
    """Gordon et al. 2023 through `dust_extinction` (optional; 912 A - 32 micron)."""
    try:
        import astropy.units as u
        from dust_extinction.parameter_averages import G23
    except ImportError as e:
        raise ImportError("g23 needs the dust_extinction package (pip install dust_extinction)") from e
    return np.asarray(G23(Rv=r_v)(np.atleast_1d(floats(wave)) * u.AA), float)


LAWS = {"ccm89": ccm89, "od94": od94, "f99": f99, "calzetti00": calzetti00, "g23": g23}


def a_lambda(wave, ebv, r_v=None, law="f99"):
    """A(lambda) in magnitudes for a nominal E(B-V).  Broadcasts ebv (shape s) against wave (n) to (s..., n).
    r_v None is the law's own standard value: 4.05 for calzetti00, 3.1 for the others."""
    r_v = (4.05 if law == "calzetti00" else 3.1) if r_v is None else r_v
    if not np.isscalar(r_v) or not np.isfinite(r_v) or r_v <= 0:
        raise ValueError("give a positive finite scalar R_V")
    if law not in LAWS:
        raise ValueError(f"unknown law {law!r}, choose one of {list(LAWS)}")
    return np.multiply.outer(floats(ebv) * r_v, LAWS[law](wave, r_v))


# ------------------------------------------------------------------ through a supernova spectrum and real bands
def sn_spectrum(phase, wave, source="hsiao"):
    """f_lambda of a template at a rest phase (days from B maximum), via sncosmo (optional)."""
    import sncosmo
    return np.asarray(sncosmo.get_source(source).flux(phase, wave), float)


def _band(band):
    if isinstance(band, str):
        import sncosmo
        b = sncosmo.get_bandpass(band)
        return floats(b.wave), floats(b.trans)
    return floats(band[0]), floats(band[1])


def band_extinction(wave, flam, band, ebv, r_v=None, law="f99", z=0.0, frame="rest", allow_partial=False):
    """A_band (mag) for dust of nominal E(B-V) on a spectrum (wave in A, rest frame), seen through a band at redshift z.

    band: (wave, transmission) in the observer frame, or an sncosmo band name.  Photon-counting (f lambda T).
    frame 'rest': host dust, law at rest wavelengths; 'obs': Milky Way dust, law at observed wavelengths.  r_v as in a_lambda.
    The spectrum must cover the band: with more than 2 % of the transmission outside it this raises ValueError, because the rest
    of the band alone gives another number (SALT2 ends at 9200 A: E(B-V) 0.3 in DES z is 0.437 instead of 0.415 mag).
    allow_partial=True takes the covered part as it is.
    The answer depends on the spectrum's phase and z (for a SN Ia the ratio in B is not R_V + 1).  E(B-V) is the law's
    nominal value; the broadband E(B-V) of a 7000 K source is about 2.5 % smaller under F99, which is why Schlafly &
    Finkbeiner (2011) coefficients sit that much above A_band / E_nominal (ratios between bands agree to 1 %).
    """
    if frame not in ("rest", "obs"):
        raise ValueError("frame must be 'rest' for host dust or 'obs' for Milky Way dust")
    if not np.isfinite(z) or z <= -1:
        raise ValueError("give a finite heliocentric redshift above -1")
    bw, bt = _band(band)
    wo, flux = floats(wave) * (1 + z), floats(flam)
    for w in (bw, wo):
        if w.ndim != 1 or len(w) < 2 or not np.all(np.isfinite(w) & (w > 0)) or not np.all(np.diff(w) > 0):
            raise ValueError("filter and spectrum wavelengths must be positive and strictly increasing")
    if bt.shape != bw.shape or not np.all(np.isfinite(bt) & (bt >= 0)) or not bt.max() > 0:
        raise ValueError("give one non-negative transmission per wavelength and a positive band integral")
    if flux.shape[-1:] != wo.shape:
        raise ValueError("give one flux per spectrum wavelength")

    # The area of a partial filter ramp is quadratic. Integrate the actual overlap, keeping
    # the nodes of both curves so a narrow filter cannot fall between spectrum pixels.
    lo, hi = max(bw[0], wo[0]), min(bw[-1], wo[-1])
    grid = np.union1d(bw, wo)
    grid = grid[(grid >= lo) & (grid <= hi)]
    T = np.interp(grid, bw, bt)
    missing = 1 - np.trapezoid(T, grid) / np.trapezoid(bt, bw)
    if missing > (1 - 1e-9 if allow_partial else 0.02) + 1e-12:
        raise ValueError(f"the spectrum ({wo.min():.0f}-{wo.max():.0f} A observed) leaves out {100 * missing:.0f} % of the band's transmission")
    f = np.interp(grid, wo, flux) if flux.ndim == 1 else interpolate.interp1d(wo, flux, assume_sorted=True)(grid)
    weight = np.where(T > 0, f, 0.) * grid * T
    # The law need only be defined where the filter transmits light.
    active = T > 0
    A = a_lambda(grid[active] / (1 + z) if frame == "rest" else grid[active], ebv, r_v, law)
    if not np.isfinite(A).all():
        raise ValueError(f"{law} is undefined over part of the band at z = {z}")
    # Trapezoid weights include both edges even when the transmission goes to zero.
    width = (np.diff(grid, prepend=grid[0]) + np.diff(grid, append=grid[-1])) / 2
    w = (weight * width)[..., active]
    before, after = w.sum(-1), (w * 10 ** (-0.4 * A)).sum(-1)
    if not (np.all(np.isfinite(before) & (before > 0)) and np.all(np.isfinite(after) & (after > 0))):
        raise ValueError("a magnitude requires positive finite integrated flux before and after extinction")
    return -2.5 * np.log10(after / before)


# ------------------------------------------------------------------ R_V <-> cost (three sets of scales)
_LIN = dict(  # dc = E (k0 + k1 (R_V - 2.5)), dm_B = E (a0 + a1 (R_V - 2.5)) from SNANA simulations with F99 host dust
    snana_f99_lowz=(1.0408, 0.0429, 3.3874, 0.9041, "LOWZ + Foundation simulations"),
    snana_f99_des=(0.8529, 0.01124, 3.3504, 0.9043, "DES simulations, all redshifts"),
    snana_f99_des_z_lt_0p3=(0.9260, 0.0198, 3.2617, 0.9139, "DES simulations, z < 0.3"),
    snana_f99_des_z_0p3_0p5=(0.8575, -0.0008, 3.1843, 0.8770, "DES simulations, 0.3 <= z < 0.5"),
    snana_f99_des_z_ge_0p5=(0.7859, -0.0076, 3.2151, 0.8583, "DES simulations, z >= 0.5"))
_TAB = dict(  # SALT3 refit of reddened noiseless SALT3 light curves (x1 = 0), cost at E(B-V) = .10, mean of c_int 0 and -.05
    salt3_ccm89_ztf_z05=((2.0, 2.5, 3.1), (3.246, 3.623, 4.032)), salt3_ccm89_csp_z02=((2.0, 2.5, 3.1), (3.226, 3.623, 4.062)),
    salt3_f99_ztf_z05=((2.0, 2.5, 2.9, 3.1, 3.4), (2.996, 3.350, 3.612, 3.736, 3.915)),
    salt3_f99_csp_z02=((2.0, 2.5, 2.9, 3.1, 3.4), (3.012, 3.389, 3.671, 3.806, 4.002)))
COST_SCALES = {**{k: dict(law="F99 (SNANA OPT_MWCOLORLAW 99), rest-frame host dust", how="linear map from SALT2/3 fits to SNANA sims", source=v[4]) for k, v in _LIN.items()},
               **{k: dict(law=("CCM89 (sncosmo CCM89Dust)" if "ccm" in k else "F99 (sncosmo F99Dust)"), how="sncosmo SALT3 refit (cost_by_refit)",
                          source="dustlaw.cost_by_refit") for k in _TAB}}


def cost_from_rv(r_v, scale):
    """Cost (d m_B / d c) of dust with this R_V on the named scale (see COST_SCALES).  Never compare costs across scales."""
    if scale in _LIN:
        k0, k1, a0, a1, _ = _LIN[scale]
        d = np.asarray(r_v, float) - 2.5
        return (a0 + a1 * d) / (k0 + k1 * d)
    x, y = _TAB[scale]
    return np.interp(r_v, x, y, left=np.nan, right=np.nan)


def rv_from_cost(cost, scale):
    """Inverse of cost_from_rv on the named scale; nan outside a table's range."""
    if scale in _LIN:
        k0, k1, a0, a1, _ = _LIN[scale]
        return 2.5 + (np.asarray(cost, float) * k0 - a0) / (a1 - np.asarray(cost, float) * k1)
    x, y = _TAB[scale]
    return np.interp(cost, y, x, left=np.nan, right=np.nan)


def cost_by_refit(r_v, law="ccm89", bands=("ztfg", "ztfr", "ztfi"), z=0.05, ebv=0.10, c_int=0.0, x1=0.0, model="salt3", modelcov=False):
    """The recipe behind the salt3_* scales, for your own bands: redden a SALT3 supernova in the rest frame, make noiseless photometry
    every 2 d from -10 to +40 d, refit SALT3 (t0, x0, x1, c), return dict(cost, dc_per_ebv, dmB_per_ebv, chi2) at that E(B-V); chi2 per point of the
    reddened refit with errors of 0.5 % says how well the model can copy the dust.  Reproduces the 16
    tabulated values to 5e-5.  Needs sncosmo.

    modelcov  True weights the fit with the model's own errors, as SNANA and most SALT fits do.  Use it above z about 0.1: without
              it the rest ultraviolet, where the model is least certain, sets the colour.  For DES griz at z = 0.6 with F99 and
              R_V 3.1 the cost is 6.30 without and 4.59 with it; the SNANA scale snana_f99_des_z_ge_0p5 gives 4.77.  At z = 0.2:
              3.92, 4.09 and 4.06.  False, the default, is how the salt3_* tables at z = 0.02 and 0.05 were made; above
              z = 0.1 it warns.
    With model='salt3-nir' and Roman bands the cost is no single number: at z = 1 and R_V 3.1 it runs from 5.0 (x1 = 0) to 8.4 (x1 = -1.5),
    and the reddened refits are poor.  salt3 changes by 2 % over the same range."""
    import warnings

    import sncosmo
    from astropy.table import Table

    from .lightcurves import _salt_source
    if z > 0.1 and not modelcov:
        warnings.warn(f"cost_by_refit at z = {z} without the model's errors: the rest ultraviolet dominates and the cost comes out too high. Use modelcov=True", stacklevel=2)
    dust = {"ccm89": sncosmo.CCM89Dust, "od94": sncosmo.OD94Dust, "f99": lambda: sncosmo.F99Dust(r_v=r_v)}[law]()
    ph, fit = np.arange(-10.0, 40.01, 2.0) * (1 + z), []
    for e in (0.0, ebv):
        m = sncosmo.Model(source=_salt_source(model), effects=[dust], effect_names=["host"], effect_frames=["rest"])
        m.set(z=z, t0=0.0, x0=1e-4, x1=x1, c=c_int, hostebv=e, **({"hostr_v": r_v} if "hostr_v" in m.param_names else {}))
        rows = [(t, b, f, max(abs(f) * 0.005, 1e-3), 27.5, "ab") for b in bands for t, f in zip(ph, m.bandflux(b, ph, zp=27.5, zpsys="ab"))]
        f = sncosmo.Model(source=_salt_source(model))
        f.set(z=z)
        res, f = sncosmo.fit_lc(Table(rows=rows, names=("time", "band", "flux", "fluxerr", "zp", "zpsys")), f, ["t0", "x0", "x1", "c"],
                              bounds={"c": (-0.5, 1.0), "x1": (-4, 4)}, guess_amplitude=True, modelcov=modelcov)
        if not res.success or "successfully" not in res.message:
            raise ValueError(f"the refit at z = {z} with {', '.join(bands)} did not converge ({res.message.split('.')[0]}): leave out bands at the edge of the model")
        fit.append((f["c"], -2.5 * np.log10(f["x0"]), res.chisq / len(rows)))
    dc, dm = fit[1][0] - fit[0][0], fit[1][1] - fit[0][1]
    return dict(cost=dm / dc, dc_per_ebv=dc / ebv, dmB_per_ebv=dm / ebv, chi2=float(fit[1][2]))


# ------------------------------------------------------------------ Gaussian core + exponential dust tail
def _hessian(f, x, h):
    x, n = np.asarray(x, float), len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.eye(n)[i] * h[i], np.eye(n)[j] * h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def _check_window(window):
    if window is not None and (np.shape(window) != (2,) or not window[0] < window[1]):
        raise ValueError("the colour window must contain increasing lower and upper bounds")


def _log_exp_term(z, w):
    """log[Phi(z-w) exp(w^2/2 - z w)], w = Gaussian width / exponential scale.

    On the blue side use erfcx to remove the large exponential. On the red
    side keep z w intact rather than subtracting two large squares.
    """
    x = z - w
    left = np.log(0.5 * special.erfcx(np.maximum(-x, 0.) / np.sqrt(2.))) - .5 * z**2
    return np.where(x < 0., left, special.log_ndtr(np.maximum(x, 0.)) - w * (z - .5 * w))


def _log_density(offset, width, tau):
    z = offset / width
    if tau == 0:
        return -.5 * (np.log(2 * np.pi) + z**2) - np.log(width)
    return _log_exp_term(z, width / tau) - np.log(tau)


def _log_acceptance(window, mu, width, tau):
    """Gaussian plus exponential mass in a colour window, including one-sided cuts."""
    _check_window(window)

    def tails(x):
        if np.isneginf(x):
            return 0., 1.
        if np.isposinf(x):
            return 1., 0.
        z = (x - mu) / width
        a = 0. if tau == 0 else np.exp(_log_exp_term(z, width / tau))
        return special.ndtr(z) - a, special.ndtr(-z) + a

    lo, above_lo = tails(window[0])
    hi, above_hi = tails(window[1])
    # On a red tail the two CDFs can both round to exactly one.
    mass = np.where(lo > .5, above_lo - above_hi, hi - lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(mass > 0., mass, np.nan))


def core_tail_logpdf(c, mu, sigma, tau, err=0.0, window=None):
    """log density of c = N(mu, sigma^2 + err^2) + Exp(mean tau): the BS21-type colour population, per-SN errors
    deconvolved, renormalised to the colour window (lo, hi) the sample was cut on; -inf for a colour outside it.
    tau = 0 gives the Gaussian null model."""
    err = floats(err)
    s = np.hypot(sigma, err)
    if tau < 0 or sigma < 0 or np.any(err < 0) or np.any(s <= 0):
        raise ValueError("need a non-negative dust scale and a positive total colour width")
    lp = _log_density(floats(c) - mu, s, tau)
    if window is not None:
        lp = lp - _log_acceptance(window, mu, s, tau)
        lp = _outside(lp, c, window)
    return lp


def _outside(lp, c, window):
    """A truncated density is zero outside its window: without this, rows there still pull on a fit."""
    c = floats(c)
    return np.where((c < window[0]) | (c > window[1]), -np.inf, lp)[()]


def _rows(window, c, *other):
    """The rows a core + tail likelihood holds for: finite in every input and inside the colour window; the rest counted."""
    _check_window(window)
    c = np.atleast_1d(floats(c))
    other = [floats(v) for v in other]
    if c.ndim != 1 or any(v.shape not in ((), (1,), c.shape) for v in other):
        raise ValueError("give one colour per row and scalars or matching one-dimensional arrays")
    a = np.broadcast_arrays(c, *other)
    fin = np.all(np.isfinite(a), axis=0)
    ins = np.ones(fin.shape, bool) if window is None else (a[0] >= window[0]) & (a[0] <= window[1])
    k = fin & ins
    return [v[k] for v in a], dict(n=int(k.sum()), n_dropped=int((~fin).sum()), n_outside=int((fin & ~ins).sum()))


def _se(H):
    if not np.isfinite(H).all():
        return np.full(len(H), np.nan)
    with np.errstate(invalid="ignore"):
        try:
            np.linalg.cholesky(H)           # an indefinite Hessian does not give meaningful errors
            return np.sqrt(np.diag(np.linalg.inv(H)))
        except np.linalg.LinAlgError:
            return np.full(len(H), np.nan)


def _width_bounds(n, positive):
    # Widths are in magnitudes. At sqrt(eps) or its reciprocal the variance
    # of a unit-scale component is lost in the sum. Report such a boundary.
    lim = -.5 * np.log(np.finfo(float).eps)
    return [(-lim, lim) if i in positive else (None, None) for i in range(n)]


def _width_boundary(p, bounds):
    return any(hi is not None and abs(x) >= hi - 1.e-6 for x, (_, hi) in zip(p, bounds))


def fit_core_tail(c, err=0.0, window=(-0.3, 0.3), weights=None):
    """Maximum likelihood (mu, sigma, tau) of the core + tail colour population.  Returns dict with values, inverse-Hessian
    errors 'se', the log-likelihood gain over a single Gaussian, and n.  Bootstrap by host for a quoted error.

    window is the colour cut of the sample; None if there was none.  Rows with a missing value (n_dropped) or a colour outside the
    window (n_outside) are left out and counted: kept, 0.5 % of such rows raised tau from 0.070 to 0.077.  Without a finite
    likelihood, or with fewer than 4 rows, the values are nan and 'reason' says why. A width at the limit of
    numerical support (sqrt(machine epsilon) to its reciprocal, mag) or unusable curvature gives converged=False.
    optimizer_success reports the numerical solver separately. Check reason before using any fit."""
    (c, e, w), n = _rows(window, c, err, 1.0 if weights is None else weights)
    if np.any(e < 0) or np.any(w < 0):
        raise ValueError("colour errors and weights must be non-negative")
    keep = w > 0
    n["n_zero_weight"], n["n"] = int((~keep).sum()), int(keep.sum())
    c, e, w = c[keep], e[keep], w[keep]
    fail = dict(mu=np.nan, sigma=np.nan, tau=np.nan, se=np.full(3, np.nan), lnL_gain_over_gaussian=np.nan, **n, converged=False, optimizer_success=False)
    if len(c) < 4 or c.std() == 0:
        return fail | dict(reason=f"{len(c)} usable rows: too few, or all of one colour")
    nll = lambda p: -np.sum(w * core_tail_logpdf(c, p[0], np.exp(p[1]), np.exp(p[2]), e, window))  # noqa: E731
    bounds = _width_bounds(3, (1, 2))
    best = min((optimize.minimize(nll, s, method="Nelder-Mead", bounds=bounds, options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
                for s in ((np.median(c) - 0.03, np.log(0.05), np.log(0.06)), (np.median(c) - 0.01, np.log(0.07), np.log(0.03)), (np.median(c) - 0.05, np.log(0.04), np.log(0.10)))),
               key=lambda r: r.fun if np.isfinite(r.fun) else np.inf)
    if not np.isfinite(best.fun):
        return fail | dict(reason="the likelihood is not finite")
    if not best.success:
        return fail | dict(reason="the optimizer did not converge")
    fail["optimizer_success"] = True
    if _width_boundary(best.x, bounds):
        return fail | dict(reason="a width reached the numerical boundary")
    th = np.array([best.x[0], np.exp(best.x[1]), np.exp(best.x[2])])
    # Work in the fitted log coordinates so a finite difference cannot cross zero.
    H = _hessian(nll, best.x, [1e-5, 1e-4, 1e-4])
    se = _se(H) * [1., th[1], th[2]]
    if not np.all(np.isfinite(se) & (se > 0)):
        return fail | dict(reason="no finite positive errors from the likelihood Hessian")
    g = optimize.minimize(lambda p: -np.sum(w * core_tail_logpdf(c, p[0], np.exp(p[1]), 0., e, window)), [c.mean(), np.log(c.std())],
                          bounds=bounds[:2], method="Nelder-Mead")
    gain = g.fun - best.fun if g.success and np.isfinite(g.fun) else np.nan
    return dict(mu=th[0], sigma=th[1], tau=th[2], se=se, lnL_gain_over_gaussian=float(gain), **n, converged=True, optimizer_success=True, reason="")


def simulate_core_tail(n, mu, sigma, tau, err=0.0, window=None, beta=None, R=None, sigma_y=0.0, err_y=0.0, seed=0):
    """SYNTHETIC colours c = mu + u + E + e, u ~ N(0, sigma), E ~ Exp(tau); err a scalar or an array to draw errors from.
    With beta and R also y = beta u + R E + eps (the brightness residual, fainter positive; R is the dust cost in SALT
    colour units, not R_V). Return n accepted rows with their errors. Raise ValueError if a very
    narrow or remote window still leaves too few after at least 1,000 attempts per requested row."""
    _check_window(window)
    if not isinstance(n, (int, np.integer)) or n < 0 or (beta is None) != (R is None):
        raise ValueError("give a non-negative integer n and supply beta and R together")
    err = floats(err)
    if not np.all(np.isfinite([mu, sigma, tau, sigma_y, err_y])) or min(sigma, tau, sigma_y, err_y) < 0:
        raise ValueError("give finite means and finite non-negative dispersions, dust scale and errors")
    if beta is not None and not np.all(np.isfinite([beta, R])):
        raise ValueError("give finite slopes")
    if err.ndim > 1 or not err.size or np.any(~np.isfinite(err) | (err < 0)):
        raise ValueError("give finite non-negative errors")
    r = np.random.default_rng(seed)
    out = {k: np.empty(n) for k in ("c", "err", "u", "E")}
    if beta is not None:
        out["y"] = np.empty(n)
    used, drawn = 0, 0
    while used < n:
        m = 3 * n + 100 if window is not None else n
        if drawn:
            m = min(100000, max(m, int((n - used) * drawn / max(1, used))))
        u, E = r.normal(0, sigma, m), r.exponential(tau, m)
        ec = r.choice(err, m) if err.ndim else np.full(m, float(err))
        c = mu + u + E + r.normal(0, 1, m) * ec
        k = np.arange(n) if window is None else np.flatnonzero((c >= window[0]) & (c <= window[1]))[:n - used]
        target = slice(used, used + len(k))
        for key, x in (("c", c), ("err", ec), ("u", u), ("E", E)):
            out[key][target] = x[k]
        if beta is not None:
            y = beta * u + R * E + r.normal(0, sigma_y, m) + r.normal(0, 1, m) * err_y
            out["y"][target] = y[k]
        used, drawn = used + len(k), drawn + m
        if used < n and drawn >= max(10000, 1000 * n):
            raise ValueError(f"colour window {window} accepted only {used} of {drawn} SYNTHETIC draws, need {n}")
    return dict(y=None, SYNTHETIC=True) | out


def joint_core_tail_loglike(c, y, sc, sy, cov_cy, mc, my, sigma_c, sigma_y, beta, R, tau, window=None):
    """Per-SN log likelihood of (colour c, brightness residual y) with core (c, y) = (u, beta u + eps) and a dust tail
    E ~ Exp(tau) entering along (1, R); measurement errors sc, sy, cov_cy per SN.  Closed form;
    divided by P(c in window), -inf outside it.  Sign: y grows fainter, so R and beta are positive costs.  cov_cy is the
    covariance of the errors of c and y (tripp_errors)."""
    rc, ry = floats(c) - mc, floats(y) - my
    sc, sy, cov_cy = map(floats, (sc, sy, cov_cy))
    _check_errors(sc, sy, cov_cy)
    if sigma_c < 0 or sigma_y < 0 or tau < 0:
        raise ValueError("need non-negative intrinsic widths and dust scale")

    # The dust cancels out of d = ry - R rc. Factor p(c, y) = p(d) p(c|d).
    # Expand the determinant into positive terms to keep a narrow core resolvable.
    def var_diff(k):
        return (sy - abs(k) * sc)**2 + 2 * abs(k) * np.maximum(0., sc * sy - np.sign(k) * cov_cy)

    d = ry - R * rc
    s11 = sigma_c**2 + sc**2
    vd = (beta - R)**2 * sigma_c**2 + sigma_y**2 + var_diff(R)
    cd = (beta - R) * sigma_c**2 + cov_cy - R * sc**2
    det_noise = np.maximum(0., sc * sy - np.abs(cov_cy)) * (sc * sy + np.abs(cov_cy))
    det = det_noise + sigma_c**2 * var_diff(beta) + s11 * sigma_y**2
    if np.any(det <= 0) or np.any(vd <= 0):
        raise ValueError("joint Gaussian covariance must be positive definite")
    ll = -.5 * (np.log(2 * np.pi * vd) + d**2 / vd) + _log_density(rc - d * cd / vd, np.sqrt(det / vd), tau)
    if window is not None:
        ll = _outside(ll - _log_acceptance(window, mc, np.sqrt(s11), tau), c, window)
    return ll


def _check_errors(sc, sy, cov_cy):
    if np.any(sc < 0) or np.any(sy < 0) or np.any(np.abs(cov_cy) > (1 + 1.e-10) * sc * sy):
        raise ValueError("errors must be non-negative and |cov_cy| cannot exceed sc * sy")


def tripp_errors(cov, alpha, sigma_mu=0.0):
    """(sc, sy, cov_cy) for y = mB + alpha x1 - mu, from the (n, 3, 3) covariance of (mB, x1, c) that lightcurves.fit_salt returns:
    sy^2 = var(mB) + 2 alpha cov(mB, x1) + alpha^2 var(x1) + sigma_mu^2 and cov_cy = cov(mB, c) + alpha cov(x1, c).
    sigma_mu is the distance error in mag (frames.sigma_mu_from_velocity)."""
    C, a, sigma_mu = map(floats, (cov, alpha, sigma_mu))
    if C.ndim not in (2, 3) or C.shape[-2:] != (3, 3):
        raise ValueError("cov must be (n, 3, 3), in the order (mB, x1, c)")
    if a.ndim > 1 or sigma_mu.ndim > 1 or np.any(sigma_mu < 0):
        raise ValueError("give alpha and non-negative sigma_mu as scalars or one per row")
    # Count incomplete rows as missing, including when only an unused covariance element is masked.
    good = np.isfinite(C).all(axis=(-1, -2))
    check_covariance(C[good])
    C = np.where(good[..., None, None], C, np.nan)
    vy = C[..., 0, 0] + 2 * a * C[..., 0, 1] + a ** 2 * C[..., 1, 1] + sigma_mu ** 2
    return np.sqrt(C[..., 2, 2]), np.sqrt(vy), C[..., 0, 2] + a * C[..., 1, 2]


def fit_joint_core_tail(c, y, sc=None, sy=None, cov_cy=None, window=(-0.3, 0.3), cov=None, alpha=None, sigma_mu=0.0):
    """Maximum likelihood of joint_core_tail_loglike: returns mc, my, sigma_c, sigma_y, beta, R, tau and inverse-Hessian se.

    Errors, one of two ways: cov = the (n, 3, 3) covariance of (mB, x1, c) with the alpha of y = mB + alpha x1 - mu and the distance
    error sigma_mu (see tripp_errors); or sc, sy and cov_cy.  cov_cy has no default: c and mB of a SALT fit are strongly
    correlated, and beta depends on it.  SYNTHETIC check (20 samples of 1,500, true beta 2, R 4, sigma_y 0.10, error correlation
    0.7): with the covariance beta 2.04 +- .03, R 3.96, sigma_y .102; with cov_cy = 0 beta 2.75, R 3.96, sigma_y .062.
    Rows with a missing value (n_dropped) or outside the window (n_outside) are left out and counted; without a finite
    likelihood, with fewer than 8 rows or at a numerical width boundary (see fit_core_tail), all values
    are nan and 'reason' says why. If the solver stops without a usable Hessian, only the objective nll is retained
    for diagnostics. Check converged before using the fit, even if optimizer_success is True.
    SYNTHETIC check (60 samples of 1,500): R unbiased (+.004 +- .013); beta, the weakest, biased high when sigma_c is
    small against the colour errors (+.15 +- .05 at sigma_c .03, errors .05); the Hessian errors
    cover 55-78 %, sigma_y's least.  Bootstrap by host for quoted errors."""
    if np.ndim(c) != 1 or np.shape(c) != np.shape(y):
        raise ValueError("give one colour c and one brightness y per row")
    if cov is not None:
        if alpha is None or any(v is not None for v in (sc, sy, cov_cy)):
            raise ValueError("with cov give alpha (0 if y holds no alpha x1), and not sc, sy or cov_cy")
        sc, sy, cov_cy = tripp_errors(cov, alpha, sigma_mu)
    elif alpha is not None or np.any(floats(sigma_mu) != 0):
        raise ValueError("alpha and sigma_mu are for use with cov. With sc, sy and cov_cy include all errors in those quantities")
    elif sc is None or sy is None or cov_cy is None:
        raise ValueError("give cov and alpha, or sc, sy and cov_cy (tripp_errors): cov_cy = 0 only if the errors of c and y are independent; "
                         "for SALT parameters they are not")
    (c, y, sc, sy, cov_cy), n = _rows(window, c, y, sc, sy, cov_cy)
    _check_errors(sc, sy, cov_cy)
    names = ("mc", "my", "sigma_c", "sigma_y", "beta", "R", "tau")
    fail = dict.fromkeys(names, np.nan) | dict(se=dict.fromkeys(names, np.nan), nll=np.nan, converged=False, optimizer_success=False, **n)
    if len(c) < 8:
        return fail | dict(reason=f"{len(c)} usable rows for 7 parameters")
    pos = (2, 3, 6)
    unpack = lambda p: [np.exp(v) if i in pos else v for i, v in enumerate(p)]  # noqa: E731
    nll = lambda p: -np.sum(joint_core_tail_loglike(c, y, sc, sy, cov_cy, *unpack(p), window=window))  # noqa: E731
    p0 = [np.median(c) - 0.03, np.median(y), np.log(0.05), np.log(0.1), 2.0, 3.0, np.log(0.06)]
    bounds = _width_bounds(len(p0), pos)
    r = optimize.minimize(nll, p0, method="L-BFGS-B", bounds=bounds)
    r = optimize.minimize(nll, r.x if np.isfinite(r.fun) else p0, method="Nelder-Mead", bounds=bounds,
                          options=dict(maxiter=40000, xatol=1e-7, fatol=1e-9))
    if not np.isfinite(r.fun):
        return fail | dict(reason="the likelihood is not finite")
    if not r.success:
        return fail | dict(reason="the optimizer did not converge", nll=float(r.fun))
    fail["optimizer_success"] = True
    if _width_boundary(r.x, bounds):
        return fail | dict(reason="a width reached the numerical boundary")
    v = np.array(unpack(r.x))
    H = _hessian(nll, r.x, [1.e-5, 1.e-5, 1.e-4, 1.e-4, 1.e-4, 1.e-4, 1.e-4])
    se = _se(H)
    se[list(pos)] *= v[list(pos)]
    if not np.all(np.isfinite(se) & (se > 0)):
        return fail | dict(reason="no finite positive errors from the likelihood Hessian", nll=float(r.fun))
    return dict(zip(names, v)) | dict(se=dict(zip(names, se)), nll=float(r.fun), converged=True, optimizer_success=True, reason="", **n)


# ------------------------------------------------------------------ do band residuals follow one law?
def one_law(resid, cov, k_of_rv, rv_grid=np.arange(1.0, 5.001, 0.05), grey=True):
    """Fit resid = g + E k(R_V) (g a grey offset if grey) and test the fit.

    resid    (n,) magnitude excesses in n bands (same sign as extinction), e.g. one SN against its twin, or a population
             contrast; cov (n, n) their covariance, shared-photon and calibration terms included.
    k_of_rv  R_V -> (n,) A_band / E(B-V) for these bands (from band_extinction on the supernova spectrum).
    Generalised least squares in (g, E) at every R_V from the first to the last value of rv_grid (k_of_rv is called on the grid and
    interpolated by a cubic spline between its points: keep the grid fine).  Returns dict(
      rv, rv_lo, rv_hi         best value and the limits where chi2 rises by 1.  A side that reaches the end of the grid first has no
                               limit: nan, with rv_lo_open / rv_hi_open True.  Best fit on the end of the grid: rv nan, at_grid_edge True
      ebv, ebv_lo, ebv_hi      E(B-V) at the best R_V in the grid, and its delta chi2 = 1 limits over all R_V in the grid
      ebv_err                  half that range.  ebv_err_fixed_rv is the error if R_V were known, 1.5 to 3.7 times smaller
      grey, chi2, dof, p).
    One value in rv_grid means a known R_V. A free R_V requires a change in the shape of the coefficient
    vector after removing any grey term. For instance, CCM89 in the near infrared alone requires a fixed R_V.
    SYNTHETIC check (0.02 mag noise + 0.01 common; B to H and B to i; R_V 2 and 3.1; E 0.3
    and 1): both intervals cover the truth 67-70 % of the time.  Without dust (E = 0) R_V has no value: a side is then open every time.
    A good p is necessary, not sufficient: intrinsic colour or calibration can pass too.
    """
    d, grid = floats(resid), np.unique(floats(rv_grid))
    if not len(grid) or not np.all(np.isfinite(grid) & (grid > 0)):
        raise ValueError("rv_grid must contain positive finite R_V values")
    cov = check_covariance(cov)
    if d.ndim != 1 or cov.shape != (d.size, d.size):
        raise ValueError("give a residual vector and one square covariance covering the same bands")
    K = np.array([floats(k_of_rv(rv)) for rv in grid])
    if K.shape != (len(grid), len(d)):
        raise ValueError("k_of_rv must return one coefficient per band")
    if not (np.isfinite(d).all() and np.isfinite(K).all()):
        raise ValueError("resid, cov and k_of_rv must be finite: leave out bands without a measurement or outside the law's range")
    free = len(grid) > 1
    if len(d) < 1 + bool(grey) + free:
        raise ValueError("too few bands to identify E(B-V), grey and/or R_V")
    try:
        W = np.linalg.inv(np.linalg.cholesky(cov))
    except np.linalg.LinAlgError as exc:
        raise ValueError("one_law needs a positive definite band covariance") from exc
    o, y = W @ np.ones(len(d)), W @ d
    if free:
        vectors = K @ W.T
        if grey:
            vectors -= np.outer(vectors @ o, o) / (o @ o)
        if np.linalg.matrix_rank(vectors) < 2:
            raise ValueError("R_V is not identifiable from these bands. Fix it with a single value of rv_grid")
    kf = interpolate.CubicSpline(grid, K) if free else (lambda rv: np.repeat(K, len(rv), axis=0))

    def scan(rv):
        k, r = kf(rv) @ W.T, y
        norm = (k * k).sum(1)
        if grey:                                                                     # project the grey offset out of both
            k, r = k - np.outer(k @ o, o) / (o @ o), y - (y @ o) / (o @ o) * o
        kk = (k * k).sum(1)
        if np.any(kk <= np.finfo(float).eps**2 * len(d)**2 * norm):
            raise ValueError("dust is not identifiable from a zero or grey coefficient vector")
        E = k @ r / kk
        return ((r - E[:, None] * k) ** 2).sum(1), E, 1 / kk
    x = np.linspace(grid[0], grid[-1], 2001) if free else grid
    if free:                                                                         # a finer mesh around the best value
        i = int(np.argmin(scan(x)[0]))
        x = np.union1d(x, np.linspace(x[max(i - 1, 0)], x[min(i + 1, len(x) - 1)], 201))
    chi, E, V = scan(x)
    i = int(np.argmin(chi))
    up = chi - chi[i] - 1
    ok = np.flatnonzero(up <= 0)
    a, b = ok[0], ok[-1]
    lo = np.nan if a == 0 else np.interp(0, [up[a], up[a - 1]], [x[a], x[a - 1]])
    hi = np.nan if b == len(x) - 1 else np.interp(0, [up[b], up[b + 1]], [x[b], x[b + 1]])
    half = np.sqrt(-up[ok] * V[ok])                                                  # E range left at each R_V inside the interval
    e_lo, e_hi = float((E[ok] - half).min()), float((E[ok] + half).max())
    dof, edge = len(d) - 1 - bool(grey) - free, free and i in (0, len(x) - 1)
    return dict(rv=np.nan if edge else float(x[i]), rv_lo=float(lo), rv_hi=float(hi), ebv=float(E[i]), ebv_err=(e_hi - e_lo) / 2,
                grey=float(o @ (y - E[i] * (W @ kf(x[[i]])[0])) / (o @ o)) if grey else 0.0,
                chi2=float(chi[i]), dof=dof, p=float(stats.chi2.sf(chi[i], dof)) if dof > 0 else np.nan, at_grid_edge=bool(edge),
                rv_lo_open=bool(a == 0), rv_hi_open=bool(b == len(x) - 1), ebv_lo=e_lo, ebv_hi=e_hi, ebv_err_fixed_rv=float(np.sqrt(V[i])))

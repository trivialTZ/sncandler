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
  * a set of band residuals can follow 'a dust law' because intrinsic colour differences or calibration offsets of a
    few hundredths mimic it.  Run one_law on null worlds too.
"""
from __future__ import annotations

import numpy as np
from scipy import interpolate, optimize, stats


# ------------------------------------------------------------------ laws, A(lambda)/A(V)
def _x(wave):
    return 1e4 / np.atleast_1d(np.asarray(wave, float))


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
    """Calzetti et al. 2000 eq. 4, 1200-22000 A: attenuation of a whole star-forming galaxy, not of one star or supernova."""
    x = np.asarray(wave, float) / 1e4
    k = np.where(x < 0.63, 2.659 * (-2.156 + 1.509 / x - 0.198 / x ** 2 + 0.011 / x ** 3), 2.659 * (-1.857 + 1.040 / x)) + r_v
    return k / r_v


def g23(wave, r_v=3.1):
    """Gordon et al. 2023 through `dust_extinction` (optional; 912 A - 32 micron)."""
    try:
        import astropy.units as u
        from dust_extinction.parameter_averages import G23
    except ImportError as e:
        raise ImportError("g23 needs the dust_extinction package (pip install dust_extinction)") from e
    return np.asarray(G23(Rv=r_v)(np.atleast_1d(np.asarray(wave, float)) * u.AA), float)


LAWS = {"ccm89": ccm89, "od94": od94, "f99": f99, "calzetti00": calzetti00, "g23": g23}


def a_lambda(wave, ebv, r_v=3.1, law="f99"):
    """A(lambda) in magnitudes for a nominal E(B-V).  Broadcasts ebv (shape s) against wave (n) to (s..., n)."""
    return np.multiply.outer(np.asarray(ebv, float) * r_v, LAWS[law](wave, r_v))


# ------------------------------------------------------------------ through a supernova spectrum and real bands
def sn_spectrum(phase, wave, source="hsiao"):
    """f_lambda of a template at a rest phase (days from B maximum), via sncosmo (optional)."""
    import sncosmo
    return np.asarray(sncosmo.get_source(source).flux(phase, wave), float)


def _band(band):
    if isinstance(band, str):
        import sncosmo
        b = sncosmo.get_bandpass(band)
        return np.asarray(b.wave, float), np.asarray(b.trans, float)
    return np.asarray(band[0], float), np.asarray(band[1], float)


def band_extinction(wave, flam, band, ebv, r_v=3.1, law="f99", z=0.0, frame="rest"):
    """A_band (mag) for dust of nominal E(B-V) on a spectrum (wave in A, rest frame), seen through a band at redshift z.

    band: (wave, transmission) in the observer frame, or an sncosmo band name.  Photon-counting (f lambda T).
    frame 'rest': host dust, law at rest wavelengths; 'obs': Milky Way dust, law at observed wavelengths.
    The answer depends on the spectrum's phase and z (for a SN Ia the ratio in B is not R_V + 1).  E(B-V) is the law's
    nominal value; the broadband E(B-V) of a 7000 K source is about 2.5 % smaller under F99, which is why Schlafly &
    Finkbeiner (2011) coefficients sit that much above A_band / E_nominal (ratios between bands agree to 1 %).
    """
    bw, bt = _band(band)
    wo = np.asarray(wave, float) * (1 + z)
    T = np.interp(wo, bw, bt, left=0.0, right=0.0)
    A = a_lambda(np.asarray(wave, float) if frame == "rest" else wo, ebv, r_v, law)
    w = np.asarray(flam, float) * wo * T
    if not np.all(np.isfinite(A[..., T > 0])):
        raise ValueError(f"{law} is undefined over part of the band at z = {z}")
    A = np.nan_to_num(A)
    return -2.5 * np.log10(np.trapezoid(w * 10 ** (-0.4 * A), wo, axis=-1) / np.trapezoid(w, wo))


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


def cost_by_refit(r_v, law="ccm89", bands=("ztfg", "ztfr", "ztfi"), z=0.05, ebv=0.10, c_int=0.0, x1=0.0, model="salt3"):
    """The recipe behind the salt3_* scales, for your own bands: redden a SALT3 supernova in the rest frame, make noiseless photometry
    every 2 d from -10 to +40 d, refit SALT3 (t0, x0, x1, c), return dict(cost, dc_per_ebv, dmB_per_ebv) at that E(B-V).  Reproduces the 16
    tabulated values to 5e-5.  Needs sncosmo."""
    import sncosmo
    from astropy.table import Table
    dust = {"ccm89": sncosmo.CCM89Dust, "od94": sncosmo.OD94Dust, "f99": lambda: sncosmo.F99Dust(r_v=r_v)}[law]()
    ph, fit = np.arange(-10.0, 40.01, 2.0) * (1 + z), []
    for e in (0.0, ebv):
        m = sncosmo.Model(source=model, effects=[dust], effect_names=["host"], effect_frames=["rest"])
        m.set(z=z, t0=0.0, x0=1e-4, x1=x1, c=c_int, hostebv=e, **({"hostr_v": r_v} if "hostr_v" in m.param_names else {}))
        rows = [(t, b, f, max(abs(f) * 0.005, 1e-3), 27.5, "ab") for b in bands for t, f in zip(ph, m.bandflux(b, ph, zp=27.5, zpsys="ab"))]
        f = sncosmo.Model(source=model)
        f.set(z=z)
        _, f = sncosmo.fit_lc(Table(rows=rows, names=("time", "band", "flux", "fluxerr", "zp", "zpsys")), f, ["t0", "x0", "x1", "c"],
                              bounds={"c": (-0.5, 1.0), "x1": (-4, 4)}, guess_amplitude=True)
        fit.append((f["c"], -2.5 * np.log10(f["x0"])))
    dc, dm = fit[1][0] - fit[0][0], fit[1][1] - fit[0][1]
    return dict(cost=dm / dc, dc_per_ebv=dc / ebv, dmB_per_ebv=dm / ebv)


# ------------------------------------------------------------------ Gaussian core + exponential dust tail
def _hessian(f, x, h):
    x, n = np.asarray(x, float), len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.eye(n)[i] * h[i], np.eye(n)[j] * h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def core_tail_logpdf(c, mu, sigma, tau, err=0.0, window=None):
    """log density of c = N(mu, sigma^2 + err^2) + Exp(mean tau): the BS21-type colour population, per-SN errors
    deconvolved, renormalised to the colour window (lo, hi) the sample was cut on."""
    s = np.hypot(sigma, np.asarray(err, float))
    K = max(tau, 1e-6) / s
    lp = stats.exponnorm.logpdf(c, K, loc=mu, scale=s)
    if window is not None:
        lp = lp - np.log(np.maximum(stats.exponnorm.cdf(window[1], K, loc=mu, scale=s) - stats.exponnorm.cdf(window[0], K, loc=mu, scale=s), 1e-300))
    return lp


def fit_core_tail(c, err=0.0, window=(-0.3, 0.3), weights=None):
    """Maximum likelihood (mu, sigma, tau) of the core + tail colour population.  Returns dict with values, inverse-Hessian
    errors 'se', the log-likelihood gain over a single Gaussian, and n.  Bootstrap by host for a quoted error."""
    c = np.asarray(c, float)
    e, w = np.broadcast_to(np.asarray(err, float), c.shape), np.ones_like(c) if weights is None else np.asarray(weights, float)
    nll = lambda p: -np.sum(w * core_tail_logpdf(c, p[0], np.exp(p[1]), np.exp(p[2]), e, window))  # noqa: E731
    best = min((optimize.minimize(nll, s, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000))
                for s in ((np.median(c) - 0.03, np.log(0.05), np.log(0.06)), (np.median(c) - 0.01, np.log(0.07), np.log(0.03)), (np.median(c) - 0.05, np.log(0.04), np.log(0.10)))),
               key=lambda r: r.fun)
    th = np.array([best.x[0], np.exp(best.x[1]), np.exp(best.x[2])])
    H = _hessian(lambda v: nll([v[0], np.log(v[1]), np.log(v[2])]), th, 1e-4 * np.maximum(np.abs(th), 0.01))
    g = optimize.minimize(lambda p: -np.sum(w * core_tail_logpdf(c, p[0], np.exp(p[1]), 1e-6, e, window)), [c.mean(), np.log(c.std())], method="Nelder-Mead").fun
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    return dict(mu=th[0], sigma=th[1], tau=th[2], se=se, lnL_gain_over_gaussian=float(g - best.fun), n=int(len(c)), converged=bool(best.success))


def simulate_core_tail(n, mu, sigma, tau, err=0.0, window=None, beta=None, R=None, sigma_y=0.0, err_y=0.0, seed=0):
    """SYNTHETIC colours c = mu + u + E + e, u ~ N(0, sigma), E ~ Exp(tau); err a scalar or an array to draw errors from.
    With beta and R also y = beta u + R E + eps (the brightness residual, fainter positive; R is the dust cost in SALT
    colour units, not R_V).  Rows outside the window are dropped; returns n rows with their errors."""
    r = np.random.default_rng(seed)
    m = int(n * 3 + 100) if window is not None else n
    u, E = r.normal(0, sigma, m), r.exponential(tau, m)
    ec = r.choice(np.atleast_1d(err), m) if np.ndim(err) else np.full(m, float(err))
    c = mu + u + E + r.normal(0, 1, m) * ec
    y = None if beta is None else beta * u + R * E + r.normal(0, sigma_y, m) + r.normal(0, 1, m) * err_y
    k = np.ones(m, bool) if window is None else (c >= window[0]) & (c <= window[1])
    k &= np.cumsum(k) <= n
    return dict(c=c[k], err=ec[k], y=None if y is None else y[k], E=E[k], u=u[k], SYNTHETIC=True)


def joint_core_tail_loglike(c, y, sc, sy, cov_cy, mc, my, sigma_c, sigma_y, beta, R, tau, window=None):
    """Per-SN log likelihood of (colour c, brightness residual y) with core (c, y) = (u, beta u + eps) and a dust tail
    E ~ Exp(tau) entering along (1, R); measurement errors sc, sy, cov_cy per SN.  Closed form;
    divided by P(c in window).  Sign: y grows fainter, so R and beta are positive costs."""
    rc, ry = np.asarray(c, float) - mc, np.asarray(y, float) - my
    S11, S12, S22 = sigma_c ** 2 + np.square(sc), beta * sigma_c ** 2 + np.asarray(cov_cy, float), beta ** 2 * sigma_c ** 2 + sigma_y ** 2 + np.square(sy)
    det = S11 * S22 - S12 ** 2
    P11, P12, P22 = S22 / det, -S12 / det, S11 / det
    A = P11 + 2 * R * P12 + R ** 2 * P22
    B = P11 * rc + P12 * ry + R * (P12 * rc + P22 * ry)
    Q = P11 * rc ** 2 + 2 * P12 * rc * ry + P22 * ry ** 2
    lam = 1.0 / tau
    ll = np.log(lam) - np.log(2 * np.pi) - 0.5 * np.log(det) - 0.5 * Q + 0.5 * (B - lam) ** 2 / A + 0.5 * np.log(2 * np.pi) - 0.5 * np.log(A) + stats.norm.logcdf((B - lam) / np.sqrt(A))
    if window is not None:
        S = np.sqrt(S11)
        cdf = lambda x: stats.norm.cdf((x - mc) / S) - np.exp(-0.5 * (((x - mc) / S) ** 2 - ((x - mc) / S - lam * S) ** 2) + stats.norm.logcdf((x - mc) / S - lam * S))  # noqa: E731
        ll = ll - np.log(np.maximum(cdf(window[1]) - cdf(window[0]), 1e-300))
    return ll


def fit_joint_core_tail(c, y, sc, sy, cov_cy=0.0, window=(-0.3, 0.3)):
    """Maximum likelihood of joint_core_tail_loglike: returns mc, my, sigma_c, sigma_y, beta, R, tau and inverse-Hessian se.
    SYNTHETIC check (60 samples of 1,500): R unbiased (+.004 +- .013); beta, the weakest, biased high when sigma_c is
    small against the colour errors (+.15 +- .05 at sigma_c .03, errors .05); the Hessian errors
    cover 55-78 %, sigma_y's least.  Bootstrap by host for quoted errors."""
    names = ("mc", "my", "sigma_c", "sigma_y", "beta", "R", "tau")
    pos = (2, 3, 6)
    unpack = lambda p: [np.exp(v) if i in pos else v for i, v in enumerate(p)]  # noqa: E731
    nll = lambda p: -np.sum(joint_core_tail_loglike(c, y, sc, sy, cov_cy, *unpack(p), window=window))  # noqa: E731
    p0 = [np.median(c) - 0.03, np.median(y), np.log(0.05), np.log(0.1), 2.0, 3.0, np.log(0.06)]
    r = optimize.minimize(nll, p0, method="L-BFGS-B")
    r = optimize.minimize(nll, r.x, method="Nelder-Mead", options=dict(maxiter=40000, xatol=1e-7, fatol=1e-9))
    v = np.array(unpack(r.x))
    H = _hessian(lambda q: nll([np.log(x) if i in pos else x for i, x in enumerate(q)]), v, 1e-4 * np.maximum(np.abs(v), 0.01))
    with np.errstate(invalid="ignore"):
        try:
            se = np.sqrt(np.diag(np.linalg.inv(H)))
        except np.linalg.LinAlgError:
            se = np.full(7, np.nan)
    return dict(zip(names, v)) | dict(se=dict(zip(names, se)), nll=float(r.fun), converged=bool(r.success), n=int(len(np.atleast_1d(c))))


# ------------------------------------------------------------------ do band residuals follow one law?
def one_law(resid, cov, k_of_rv, rv_grid=np.arange(1.0, 5.001, 0.05), grey=True):
    """Fit resid = g + E k(R_V) (g a grey offset if grey) and test the fit.

    resid    (n,) magnitude excesses in n bands (same sign as extinction), e.g. one SN against its twin, or a population
             contrast; cov (n, n) their covariance, shared-photon and calibration terms included.
    k_of_rv  R_V -> (n,) A_band / E(B-V) for these bands (from band_extinction on the supernova spectrum).
    Profiles (g, E) by generalised least squares on an R_V grid.  Returns dict(rv, rv_lo, rv_hi (delta chi2 = 1), ebv,
    ebv_err, grey, chi2, dof, p).  A good p is necessary, not sufficient: intrinsic colour or calibration can pass too.
    """
    d, Ci = np.asarray(resid, float), np.linalg.inv(np.asarray(cov, float))
    rows = []
    for rv in rv_grid:
        X = np.column_stack(([np.ones(len(d))] if grey else []) + [np.asarray(k_of_rv(rv), float)])
        F = np.linalg.inv(X.T @ Ci @ X)
        b = F @ X.T @ Ci @ d
        r = d - X @ b
        rows.append((float(r @ Ci @ r), b, F))
    chi = np.array([x[0] for x in rows])
    i = int(np.argmin(chi))
    ok = rv_grid[chi <= chi[i] + 1]
    dof = len(d) - (3 if grey else 2)
    b, F = rows[i][1], rows[i][2]
    return dict(rv=float(rv_grid[i]), rv_lo=float(ok.min()), rv_hi=float(ok.max()), ebv=float(b[-1]), ebv_err=float(np.sqrt(F[-1, -1])),
                grey=float(b[0]) if grey else 0.0, chi2=float(chi[i]), dof=dof, p=float(stats.chi2.sf(chi[i], dof)) if dof > 0 else np.nan,
                at_grid_edge=bool(i in (0, len(rv_grid) - 1)))

"""How far does a change in supernova distances move the cosmology?  Exact refit and first-order response side by side.

Give a distance change delta_mu per supernova (or per redshift bin, with edges) in mag, positive = fainter / farther, on
the redshifts and distance covariance of your Hubble diagram.  shift() fits the parameters before and after the change by
full nonlinear minimisation of chi-square and quotes the difference (the reference), beside the linear estimate from the
observed Hessian and the Fisher (Gauss-Newton) one, in absolute numbers and in units of the fitted parameter error.  A
row is flagged when linear and refit differ by more than tol (default 0.1) parameter sigma, or when a fit is no proper minimum
or sits at a bound; the reasons are raised as one UserWarning and listed in df.attrs['warnings'], which a csv file loses.

Models: flat LCDM (Om), flat wCDM (Om, w0), flat w0wa / CPL (Om, w0, wa), with radiation (Chen, Huang & Wang 2019
convention: Omega_r = Omega_m / (1 + z_eq), z_eq = 2.5e4 omega_m (T/2.7 K)^-4, T = 2.7255 K) and massive neutrinos
(sum 0.06 eV) counted as matter at late times.  No Boltzmann code: the CMB enters as a compressed distance prior.
Data blocks:
  SN   mu = 5 log10((1 + z_hel) D_C(z_HD)) + const; the constant (M, H0) is marginalised analytically, so a common shift
       of all distances moves nothing.  z_HD (cosmological frame) is the integration limit, z_hel the (1+z) factor.
  CMB  Gaussian prior on (R, l_A, omega_b): Planck 2018 TT,TE,EE+lowE, LCDM block of Chen, Huang & Wang 2019 (JCAP 02,
       028; arXiv:1808.05724, Table 1; means from its distance.ini listing).  Chen+19 took z* from the Planck chains.  The
       Hu & Sugiyama 1996 fit gives z* about 1.9 too high, which puts l_A 3.6 sigma off at the Planck point;
       here z* = HS96 x a constant that returns z* = 1089.95 at the Planck 2018 TT,TE,EE+lowE mean
       (Planck 2018 VI, Table 2: omega_b 0.02236, omega_c 0.1202, H0 67.27, z* 1089.95).  pull_at_reference() reports
       what is left.  The prior is derived in LCDM; Chen+19 checked it for wCDM and CPL.
  BAO  DESI DR1 (DESI 2024 III/VI, arXiv:2404.03002; CobayaSampler/bao_data commit bb0c1c90) or DR2 (DESI DR2 II,
       arXiv:2503.14738; CobayaSampler/bao_data desi_bao_dr2) DV/rd, DM/rd, DH/rd with covariance, copied below.  With
       the CMB, r_d comes from Aubourg et al. 2015 eq. 16 (h and omega_b free); without it, r_d h is a free parameter.
Parameters free per block: the model's (Om[, w0[, wa]]); + (h, ob) with CMB; + rdh with BAO and no CMB.  SN-only fits fix
h = 0.70 (it only enters through radiation).

Limits: the parameter sigma is Gaussian (inverse observed Hessian at the best fit): SN-only wCDM and w0wa posteriors are
curved bananas, so 'shift / sigma' there is a local measure and best fits differ from published posterior medians.  The
covariance of the Hubble diagram is held fixed; a new correction that changes the covariance is not followed.  Shifts of
more than about 0.3 sigma or 30 mmag are nonlinear for some shapes: use the refit column.

Forecasts: forecast_sample builds a Rubin + Roman Hubble diagram from published numbers, photoz_dmu turns a redshift error into a
distance error, requirement says how small a distance error of a given shape has to be.  hostbias.distance_bias makes such a shape
from a fitted model of hosts and dust.

Large samples: SNSample(err=, modes=) holds independent errors plus one column per shared systematic and never builds an
n x n matrix (10^6 supernovae with 12 systematics: 2.5 GB, under a minute).  read_snana_hd reads that form from SNANA.

Checked (tests/test_cosmoshift.py; tests/validate_cosmoshift.py on the public files, 2026-12-17):
  * distances against quadrature to 1e-9; a constant shift moves nothing; Asimov fits return the fiducial.
  * 16 of 19 published values within the stated tolerance: DES-SN5YR SN LCDM Om 0.3518 (published 0.352 +- 0.017),
    DES-Dovekie 0.3302 (0.330), Pantheon+ 0.3314 (0.334); DESI DR1 BAO Om 0.2936 (0.295 +- 0.015), DR2 0.2971 (0.2975 +-
    0.0086); DESI DR1 + CMB + DES-SN5YR CPL best fit (0.3167, -0.742, -0.968) against the published MAP (0.316, -0.733,
    -1.010), within 0.15 sigma.  FAILED: Delta chi2 (CPL - LCDM) is -15.6 and -18.3 against DESI's -18.1 (DR1) and -21.0
    (DR2); DR2 + CMB + DES-SN5YR wCDM w -0.951 against the MAP -0.971 (0.8 sigma).  DES-SN5YR + CMB wCDM w -0.941
    against -0.955 (full Planck), but DES's own compressed-prior value is -0.942: the compressed CMB prior, not the z*
    calibration (which moves w by 0.0002), costs part of the CMB information.  Use it for shifts, not for tension claims.
  * with z* = 'hs96' an independent code gives the same best fit to 6e-8 and the same shift for 10 mmag below z 0.1
    (w0wa, SN + CMB + DESI DR1: refit +0.0447, -0.1424; observed-Hessian +0.0442, -0.1397).
  * errors from the observed Hessian: within 2.5 % of a fourth-order difference in 1,131 fits of 72 SYNTHETIC samples (100 to 1,200 SNe;
    wCDM and w0wa; SN alone, with CMB, BAO or both), and within 0.02 % on DES-SN5YR.
  * a separate chi-square with its own distances, sound horizon and minimiser: 30 fits of a SYNTHETIC sample (three models, SN, CMB
    and both BAO releases in every combination) agree to 2e-4 sigma in the best fit and in the shift.
  * another compression of the CMB, (theta*, omega_b, omega_bc) as printed in DESI DR2 II appendix A, in place of (R, l_A, omega_b), on
    DES-SN5YR + DESI DR2: w0 and wa move by less than 0.04 sigma, and w of wCDM by 0.0008.
  * linear against refit on DES-SN5YR + CMB + DESI DR2: within 0.04 sigma at 10 mmag for three shapes; at 30 mmag
    SN-only wCDM differs by up to 0.42 sigma (flagged).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares

C_KMS = 299792.458
T_CMB = 2.7255
THETA = T_CMB / 2.7
OMEGA_NU = 0.06 / 93.14
MODELS = {"lcdm": ("Om",), "wcdm": ("Om", "w0"), "w0wa": ("Om", "w0", "wa")}
PLANCK18 = dict(Om=0.3166, w0=-1.0, wa=0.0, h=0.6727, ob=0.02236, rdh=147.05 * 0.6727)   # Planck 2018 VI Table 2, TT,TE,EE+lowE
BOUNDS = dict(Om=(0.01, 0.99), w0=(-4.0, 1.0), wa=(-15.0, 8.0), h=(0.3, 1.2), ob=(0.005, 0.05), rdh=(50.0, 150.0))
STEP = dict(Om=1e-4, w0=1e-4, wa=4e-4, h=1e-4, ob=1e-6, rdh=1e-3)
H_SN_ONLY = 0.70


def _vector(x, name, n=None):
    a = np.asarray(x, float)
    if a.ndim != 1 or not a.size or (n is not None and len(a) != n) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite vector" + (f" of length {n}" if n is not None else ""))
    return a


def _covariance(x, n, name):
    """Check both triangles before a Cholesky factorisation, which would use only one."""
    a = np.asarray(x, float)
    if a.shape != (n, n) or not np.isfinite(a).all() or not np.allclose(a, a.T, rtol=1e-8, atol=1e-10 * np.max(np.abs(a))):
        raise ValueError(f"{name} must be a finite symmetric ({n}, {n}) matrix")
    return a


# ------------------------------------------------------------------ background
def omega_r(Om, h):
    """Physical radiation density Omega_r h^2 (photons + massless-neutrino equivalent, Chen+19 convention)."""
    om = Om * h * h
    return om / (1.0 + 2.5e4 * om * THETA ** -4)


def E2(z, p):
    """(H/H0)^2 for flat CPL with radiation; p dict with Om, w0, wa, h."""
    Om, w0, wa, h = p["Om"], p["w0"], p["wa"], p["h"]
    Or = omega_r(Om, h) / (h * h)
    x = 1.0 + np.asarray(z, float)
    return Om * x ** 3 + Or * x ** 4 + (1.0 - Om - Or) * x ** (3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (x - 1.0) / x)


class Distances:
    """Dimensionless comoving distance D_C(z) = int dz/E (units c/H0) on a grid in ln(1+z); trapezoid with the
    Euler-Maclaurin end correction and cubic Hermite interpolation (relative error < 1e-9 at n = 8000, checked against
    closed forms)."""

    def __init__(self, zmax, n=8000):
        if not np.isfinite(zmax) or zmax <= 0 or n < 2:
            raise ValueError("distance grid needs zmax > 0 and at least two intervals")
        self.u = np.linspace(0.0, np.log1p(zmax), n + 1)
        self.z, self.du = np.expm1(self.u), self.u[1] - self.u[0]

    def grid(self, p):
        f = (1.0 + self.z) / np.sqrt(E2(self.z, p))
        g = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * self.du)])
        fp = np.gradient(f, self.du, edge_order=2)
        return g - self.du ** 2 / 12.0 * (fp - fp[0]), f

    def dc(self, z, p, grid=None):
        z = np.asarray(z, float)
        if not np.isfinite(z).all() or np.any(z < 0):
            raise ValueError("redshift must be finite and nonnegative")
        g, f = self.grid(p) if grid is None else grid
        u = np.log1p(z)
        if np.any(u > self.u[-1] + 1e-12):
            raise ValueError("redshift beyond the distance grid")
        j = np.clip((u / self.du).astype(int), 0, len(self.u) - 2)
        t, h = (u - self.u[j]) / self.du, self.du
        return ((2 * t ** 3 - 3 * t ** 2 + 1) * g[j] + (t ** 3 - 2 * t ** 2 + t) * h * f[j]
                + (-2 * t ** 3 + 3 * t ** 2) * g[j + 1] + (t ** 3 - t ** 2) * h * f[j + 1])


def _simpson(y, dx):
    if len(y) < 3 or len(y) % 2 == 0:
        raise ValueError("Simpson integration needs an even number of intervals")
    return dx / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum())


def dc_single(z, p, n=4000):
    """D_C(z) for one (high) redshift by Simpson in ln(1+z)."""
    u = np.linspace(0.0, np.log1p(z), n + 1)
    x = np.exp(u)
    return _simpson(x / np.sqrt(E2(x - 1.0, p)), u[1] - u[0])


def zstar_hs96(ob, om):
    """Photon decoupling redshift, Hu & Sugiyama 1996 (g1 coefficient 0.0783)."""
    g1 = 0.0783 * ob ** -0.238 / (1.0 + 39.5 * ob ** 0.763)
    g2 = 0.560 / (1.0 + 21.1 * ob ** 1.81)
    return 1048.0 * (1.0 + 0.00124 * ob ** -0.738) * (1.0 + g1 * om ** g2)


def sound_horizon(zs, p, n=4000):
    """Comoving sound horizon at z_s in units of c/H0 (baryon loading 3 omega_b / 4 omega_gamma = 31500 omega_b Theta^-4)."""
    Om, w0, wa, h, ob = p["Om"], p["w0"], p["wa"], p["h"], p["ob"]
    Rb, Or = 31500.0 * ob * THETA ** -4, omega_r(Om, h) / (h * h)
    a = np.linspace(0.0, 1.0 / (1.0 + zs), n + 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        de = np.where(a > 0, (1.0 - Om - Or) * a ** (1.0 - 3.0 * (w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a)), 0.0)
    return _simpson(1.0 / (np.sqrt(Om * a + Or + de) * np.sqrt(3.0 * (1.0 + Rb * a))), a[1] - a[0])


def rd_mpc(p):
    """Sound horizon at the drag epoch in Mpc, Aubourg et al. 2015 eq. 16 (fit to CAMB, sum m_nu = 0.06 eV)."""
    ocb = p["Om"] * p["h"] ** 2 - OMEGA_NU
    return 55.154 * np.exp(-72.3 * (OMEGA_NU + 0.0006) ** 2) / (ocb ** 0.25351 * p["ob"] ** 0.12807)


# ------------------------------------------------------------------ external data blocks
class CMBPrior:
    """Gaussian prior on (R, l_A, omega_b).  zstar: 'calibrated' (HS96 scaled to z*_ref at the reference point) or 'hs96'."""

    def __init__(self, mean, cov, source, reference=None, zstar_ref=None, zstar="calibrated", name="CMB"):
        self.mean, self.cov = _vector(mean, "CMB mean", 3), _covariance(cov, 3, "CMB covariance")
        self.source, self.reference, self.zstar_ref, self.name = source, reference, zstar_ref, name
        self.scale = 1.0
        if zstar == "calibrated":
            if reference is None or zstar_ref is None:
                raise ValueError("calibrated zstar needs a reference cosmology and zstar_ref")
            r = reference
            self.scale = zstar_ref / zstar_hs96(r["ob"], r["Om"] * r["h"] ** 2)
        elif zstar != "hs96":
            raise ValueError("zstar must be 'calibrated' or 'hs96'")
        self.W = solve_triangular(cholesky(self.cov, lower=True), np.eye(3), lower=True)

    def vector(self, p):
        zs = self.scale * zstar_hs96(p["ob"], p["Om"] * p["h"] ** 2)
        d = dc_single(zs, p)
        return np.array([np.sqrt(p["Om"]) * d, np.pi * d / sound_horizon(zs, p), p["ob"]])

    def pull_at_reference(self):
        """(model - mean) / sigma at the reference cosmology, for R, l_A, omega_b."""
        p = dict(PLANCK18, **self.reference)
        return (self.vector(p) - self.mean) / np.sqrt(np.diag(self.cov))


def planck18_distance_prior(zstar="calibrated"):
    """Chen, Huang & Wang 2019 Planck 2018 TT,TE,EE+lowE distance priors, LCDM block (see module header)."""
    sig = np.array([0.0046, 0.0895, 0.00015])               # l_A +0.089 / -0.090 symmetrised
    corr = np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]])
    return CMBPrior([1.750235, 301.4707, 0.02235976], corr * np.outer(sig, sig),
                    "Chen, Huang & Wang 2019, arXiv:1808.05724, Table 1 LCDM block, Planck 2018 TT,TE,EE+lowE",
                    reference=dict(Om=0.3166, h=0.6727, ob=0.02236), zstar_ref=1089.95, zstar=zstar, name="Planck18 (R, lA, ob)")


class BAO:
    def __init__(self, z, val, qty, cov, source, name="BAO"):
        self.z = _vector(z, "BAO redshifts")
        self.val, self.qty = _vector(val, "BAO distances", len(self.z)), list(qty)
        if np.any(self.z <= 0) or len(self.qty) != len(self.z) or not set(self.qty) <= {"DM", "DH", "DV"}:
            raise ValueError("give one DM, DH or DV per positive BAO redshift")
        self.cov, self.source, self.name = _covariance(cov, len(self.z), "BAO covariance"), source, name
        self.W = solve_triangular(cholesky(self.cov, lower=True), np.eye(len(self.val)), lower=True)


def _blocks(var, off):
    """Covariance from variances and the 2 x 2 off-diagonal pairs (i, j, value)."""
    C = np.diag(var)
    for i, j, v in off:
        C[i, j] = C[j, i] = v
    return C


def desi_bao(release="dr2"):
    """DESI BAO distances over r_d with their covariance, as in CobayaSampler/bao_data (Gaussian approximation)."""
    if release == "dr1":
        z = [0.295, 0.510, 0.510, 0.706, 0.706, 0.930, 0.930, 1.317, 1.317, 1.491, 2.330, 2.330]
        v = [7.92512927, 13.62003080, 20.98334647, 16.84645313, 20.07872919, 21.70841761, 17.87612922, 27.78720817,
             13.82372285, 26.07217182, 39.70838281, 8.52256583]
        q = ["DV", "DM", "DH", "DM", "DH", "DM", "DH", "DM", "DH", "DV", "DM", "DH"]
        C = _blocks([2.27230845e-02, 6.34662240e-02, 3.72968756e-01, 1.01975713e-01, 3.54449156e-01, 7.95675235e-02,
                     1.19935683e-01, 4.76569857e-01, 1.78270498e-01, 4.47134991e-01, 8.89752928e-01, 2.91860447e-02],
                    [(1, 2, -6.85337250e-02), (3, 4, -7.99403059e-02), (5, 6, -3.80110101e-02), (7, 8, -1.29405759e-01),
                     (10, 11, -7.69477120e-02)])
        src = "DESI 2024 III/VI (arXiv:2404.03002); CobayaSampler/bao_data@bb0c1c90 desi_2024_gaussian_bao_ALL_GCcomb"
    elif release == "dr2":
        z = [0.295, 0.510, 0.510, 0.706, 0.706, 0.934, 0.934, 1.321, 1.321, 1.484, 1.484, 2.33, 2.33]
        v = [7.94167639, 13.58758434, 21.86294686, 17.35069094, 19.45534918, 21.57563956, 17.64149464, 27.60085612,
             14.17602155, 30.51190063, 12.81699964, 8.631545674846294, 38.988973961958784]
        q = ["DV", "DM", "DH", "DM", "DH", "DM", "DH", "DM", "DH", "DM", "DH", "DH", "DM"]
        C = _blocks([5.78998687e-03, 2.83473742e-02, 1.83928040e-01, 3.23752442e-02, 1.11469198e-01, 2.61732816e-02,
                     4.04183878e-02, 1.05336516e-01, 5.04233092e-02, 5.83020277e-01, 2.68336193e-01, 1.02136194e-02,
                     2.82685779e-01],
                    [(1, 2, -3.26062007e-02), (3, 4, -2.37445646e-02), (5, 6, -1.12938006e-02), (7, 8, -2.90308418e-02),
                     (9, 10, -1.95215562e-01), (11, 12, -2.31395216e-02)])
        src = "DESI DR2 II (arXiv:2503.14738); CobayaSampler/bao_data desi_bao_dr2 desi_gaussian_bao_ALL_GCcomb"
    else:
        raise ValueError("release: dr1 or dr2")
    return BAO(z, v, q, C, src, "DESI " + release.upper())


# ------------------------------------------------------------------ supernovae
class _DiagonalPlusModes:
    """Whitening of C = diag(err^2) + U U^T with the offset projected out, for W @ y and y @ W.

    Memory and time grow as n k for k modes, so 10^6 supernovae fit on a laptop: no n x n matrix is ever built.
    With A = U / err = Q s V^T, C^-1/2 = [1 - Q (1 - (1 + s^2)^-1/2) Q^T] / err."""
    __array_ufunc__ = None                                    # let numpy leave y @ W to __rmatmul__

    def __init__(self, err, modes=None):
        self.w = 1.0 / err
        A = np.zeros((len(err), 0)) if modes is None else modes * self.w[:, None]
        self.Q, s, _ = np.linalg.svd(A, full_matrices=False) if A.shape[1] else (A, np.zeros(0), None)
        self.g = 1.0 - 1.0 / np.sqrt(1.0 + s ** 2)
        u = self._shrink(self.w)
        self.u = u / np.linalg.norm(u)

    @staticmethod
    def _out(y, Q, g=1.0):
        c = Q.T @ y
        return y - Q @ (c.T * g).T

    def _shrink(self, y):
        return self._out(y, self.Q, self.g)

    def __matmul__(self, y):
        y = np.asarray(y, float)
        return self._out(self._shrink((y.T * self.w).T), self.u[:, None])

    def __rmatmul__(self, y):
        x = self._out(np.asarray(y, float).T, self.u[:, None])
        return self._shrink(x).T * self.w


class SNSample:
    """Hubble diagram: z_HD, z_hel, mu (mag, any constant offset; None = no measured distances) and one of cov (n, n),
    inv_cov (n, n) or err (n,).  The whitening W includes the analytic marginalisation of the offset.
    modes, with err: (n, k) errors shared between supernovae, one column per systematic (its mag at +1 sigma), so that
    C = diag(err^2) + modes modes^T.  No n x n matrix is built: use this form above about 5,000 supernovae.
    Omitting zhel assumes z_hel = z_HD (zhel_assumed=True), as in a synthetic forecast without peculiar motions.
    The release readers retain the selected rows with their original indices and IDs in hd."""

    def __init__(self, zhd, zhel=None, mu=None, cov=None, err=None, inv_cov=None, name="SN", modes=None):
        self.hd, self.modes, self.mode_labels = None, None, None
        self.zhd = _vector(zhd, "zhd")
        self.n, self.name = len(self.zhd), name
        self.zhel_assumed = zhel is None
        self.zhel = self.zhd.copy() if zhel is None else _vector(zhel, "zhel", self.n)
        if np.any(self.zhd <= 0) or np.any(self.zhel <= -1):
            raise ValueError("distances require zhd > 0 and 1 + zhel > 0")
        self.mu = None if mu is None else _vector(mu, "mu", self.n)
        if sum(x is not None for x in (inv_cov, cov, err)) != 1:
            raise ValueError("give exactly one of cov, inv_cov or err")
        if err is not None:
            err = _vector(err, "err", self.n)
            if np.any(err <= 0):
                raise ValueError("err must be strictly positive")
            if modes is not None:
                self.modes = np.asarray(modes, float)
                if self.modes.ndim != 2 or len(self.modes) != self.n or not np.isfinite(self.modes).all():
                    raise ValueError("modes must be a finite (n, k) matrix, one column per shared error")
            self.W = _DiagonalPlusModes(err, self.modes)
            return
        if modes is not None:
            raise ValueError("modes go with err; cov and inv_cov must already hold them")
        if inv_cov is not None:
            W0 = cholesky(_covariance(inv_cov, self.n, "inv_cov"), lower=False)  # P = U^T U, U C U^T = 1
        else:
            W0 = solve_triangular(cholesky(_covariance(cov, self.n, "cov"), lower=True), np.eye(self.n), lower=True)
        u = W0 @ np.ones(self.n)
        uh = u / np.linalg.norm(u)
        self.W = W0 - np.outer(uh, uh @ W0)


def _keep_rows(keep, n):
    idx = np.arange(n) if keep is None else np.asarray(keep)
    if idx.dtype.kind == "b" and idx.shape == (n,):
        idx = np.flatnonzero(idx)
    if (idx.ndim != 1 or not idx.size or idx.dtype.kind not in "iu" or (idx < 0).any() or (idx >= n).any()
            or np.unique(idx).size != idx.size):
        raise ValueError("keep must select at least one row by a boolean mask or distinct zero-based row indices")
    return idx


def _npz_sample(hd, idx, n, cov_file, name):
    """The rows idx of an n-row Hubble diagram with a covariance written by SNANA's create_covariance.py: diag and U
    (variances and one column per systematic), or cov (upper triangle of the INVERSE of the total covariance)."""
    with np.load(cov_file, allow_pickle=False) as d:
        part = {k: d[k] for k in ("nsn", "cov", "diag", "U", "vec_labels") if k in d.files}
    if "diag" in part and "U" in part:
        var, U = part["diag"], part["U"]
        if var.shape != (n,) or U.ndim != 2 or len(U) != n:
            raise ValueError("covariance size does not match the HD file")
        err = np.sqrt(np.where(var[idx] > 0, var[idx], np.nan))
        if "MUERR" in hd and not np.allclose(err, hd.MUERR.to_numpy(float), rtol=0, atol=2e-5):    # printed to 1e-5
            raise ValueError("the variances of the covariance file are not MUERR^2 of the HD file: other rows, or another order")
        sn = SNSample(hd.zHD, hd.zHEL, hd.MU, err=err, modes=U[idx], name=name)
        sn.mode_labels = [str(x) for x in part.get("vec_labels", [])]
        return sn
    packed = np.ravel(part["cov"])
    if int(np.ravel(part["nsn"])[0]) != n or packed.size != n * (n + 1) // 2:
        raise ValueError("covariance size does not match the HD file")
    P = np.zeros((n, n))
    P[np.triu_indices(n)] = packed
    P = P + np.triu(P, 1).T
    if len(idx) < n or (idx != np.arange(n)).any():
        # (C_kept)^(-1) = P_kk - P_ku P_uu^(-1) P_uk, where u indexes the omitted rows.
        u = np.setdiff1d(np.arange(n), idx)
        Pkk = P[np.ix_(idx, idx)]
        if u.size:
            B = solve_triangular(cholesky(P[np.ix_(u, u)], lower=True), P[np.ix_(u, idx)], lower=True)
            Pkk -= B.T @ B
        P = Pkk
    return SNSample(hd.zHD, hd.zHEL, hd.MU, inv_cov=P, name=name)


def read_des_sn5yr(hd_csv, cov_file, keep=None):
    """DES-SN5YR public release.  Legacy (tag 1.3): DES-SN5YR_HD.csv + STAT+SYS.txt.gz (systematics only; total = it +
    diag(MUERR_FINAL^2), as the release's likelihood does).  DES-Dovekie: DES-Dovekie_HD.csv + STAT+SYS.npz (upper
    triangle of the INVERSE total covariance; rows in HD-file order, not the metadata order).
    keep: a boolean mask in HD order or distinct zero-based row positions. Omitted SNe are marginalised.
    sn.hd holds the selected rows in the order used by sn.W and shift()."""
    from .lightcurves import _open, read_fitres
    with _open(hd_csv) as fh:
        snana = any(line.lstrip().startswith("VARNAMES:") for line in fh)
    if snana:                                     # DES-Dovekie_HD.csv is a SNANA VARNAMES / SN: table despite its name
        t = read_fitres(hd_csv)
        if t.attrs.get("rows_too_short"):
            raise ValueError("short rows in the HD file prevent reliable alignment with the covariance")
    else:
        t = pd.read_csv(hd_csv, comment="#", dtype={"CID": str}, keep_default_na=False)
    n = len(t)
    idx = _keep_rows(keep, n)
    hd = t.iloc[idx]
    if str(cov_file).endswith(".npz"):
        sn = _npz_sample(hd, idx, n, cov_file, "DES-Dovekie")
    else:
        C = _read_square(cov_file)
        if len(C) != n:
            raise ValueError("covariance size does not match the HD file")
        err = _vector(hd["MUERR_FINAL"] if "MUERR_FINAL" in hd else hd["MUERR"], "MUERR", len(hd))
        if (err <= 0).any():
            raise ValueError("MUERR must be strictly positive")
        sn = SNSample(hd.zHD, hd.zHEL, hd.MU, cov=C[np.ix_(idx, idx)] + np.diag(err ** 2), name="DES-SN5YR")
    sn.hd = hd
    return sn


def read_snana_hd(hd_file, cov_file=None, keep=None, name="SNANA HD"):
    """Hubble diagram of SNANA's create_covariance.py (hubble_diagram.txt; one row per supernova or per bin) with its npz covariance.

    cov_file  covtot_factorized_NNN.npz: variances and one column per systematic, the default output since October 2026.
              Read without an n x n matrix; sn.mode_labels names the columns of sn.modes, so that shift(sn.modes[:, j], sn)
              is the effect of systematic j at +1 sigma.  covtot_inv_NNN.npz: upper triangle of the inverse (n x n).
              None: MUERR alone, no systematics.  INFO.YML in the same folder says which NNN holds which systematics.
    keep      a boolean mask or distinct zero-based row positions; the errors of the omitted supernovae are marginalised.
    sn.hd holds the selected rows in the order of sn.W.  MU of a simulation holds its own cosmology: see MUSIM."""
    from .lightcurves import read_fitres
    t = read_fitres(hd_file)
    if t.attrs.get("rows_too_short"):
        raise ValueError("short rows in the HD file prevent reliable alignment with the covariance")
    need = [c for c in ("zHD", "zHEL", "MU", "MUERR") if c not in t]
    if need or not len(t):
        raise ValueError(f"the HD file has no {', '.join(need) or 'rows'}")
    idx = _keep_rows(keep, len(t))
    hd = t.iloc[idx]
    sn = SNSample(hd.zHD, hd.zHEL, hd.MU, err=hd.MUERR, name=name) if cov_file is None else _npz_sample(hd, idx, len(t), cov_file, name)
    sn.hd = hd
    return sn


def _read_square(path):
    import gzip
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        n = int(fh.readline())
        a = np.array(fh.read().split(), float)
    if a.size != n * n:
        raise ValueError(f"{path}: expected {n * n} numbers, found {a.size}")
    return a.reshape(n, n)


def read_pantheon(dat, cov_file, zmin=0.01):
    """Pantheon+ public release (Pantheon+SH0ES.dat, Pantheon+SH0ES_STAT+SYS.cov, which includes statistics), without
    SH0ES: rows with z_HD > zmin (Brout+22 cosmology sample), mu = MU_SH0ES (its offset is marginalised)."""
    t = pd.read_csv(dat, sep=r"\s+", dtype={"CID": str}, keep_default_na=False)
    C = _read_square(cov_file)
    if len(C) != len(t):
        raise ValueError("covariance size does not match the HD file")
    k = (t.zHD > zmin).to_numpy()
    sn = SNSample(t.zHD[k], t.zHEL[k], t.MU_SH0ES[k], cov=C[np.ix_(k, k)], name="Pantheon+")
    sn.hd = t[k]
    return sn


# ------------------------------------------------------------------ likelihood and fits
class Likelihood:
    """chi-square of SN (offset marginalised), CMB prior and BAO, for model 'lcdm', 'wcdm' or 'w0wa'.

    asimov=True replaces every data vector by the fiducial model (noise-free sensitivity study).
    The model fixes wa=0 for wCDM and (w0, wa)=(-1, 0) for LCDM regardless of fiducial."""

    def __init__(self, model, sn=None, cmb=None, bao=None, fiducial=None, asimov=False):
        if model not in MODELS or (sn is None and cmb is None and bao is None):
            raise ValueError("give a model in lcdm, wcdm, w0wa and at least one data block")
        if sn is not None and sn.mu is None and not asimov and (cmb is not None or bao is not None):
            raise ValueError("missing SN distances: pass asimov=True to replace all blocks by the fiducial model")
        self.model, self.sn, self.cmb, self.bao = model, sn, cmb, bao
        self.fid = dict(PLANCK18, **(fiducial or {}))
        self.free = list(MODELS[model]) + (["h", "ob"] if cmb is not None else []) + (["rdh"] if bao is not None and cmb is None else [])
        self.fixed = dict(self.fid)
        if "w0" not in self.free:
            self.fixed["w0"] = -1.0
        if "wa" not in self.free:
            self.fixed["wa"] = 0.0
        if cmb is None and bao is None:
            self.fixed["h"] = H_SN_ONLY
        zmax = max([0.1] + ([float(sn.zhd.max())] if sn else []) + ([float(bao.z.max())] if bao else []))
        self.dist = Distances(zmax * 1.02 + 0.01)
        self.dmu = np.zeros(sn.n) if sn is not None else None
        self.asimov = bool(asimov or (sn is not None and sn.mu is None))
        self.data = self.model_vec(self.x0()) if self.asimov else self._observed()

    def _observed(self):
        parts = ([self.sn.mu] if self.sn is not None else []) + ([self.cmb.mean] if self.cmb is not None else []) + \
            ([self.bao.val] if self.bao is not None else [])
        return np.concatenate(parts)

    def params(self, x):
        p = dict(self.fixed)
        p.update(zip(self.free, x))
        return p

    def model_vec(self, x):
        p = self.params(x)
        g = self.dist.grid(p)
        out = []
        if self.sn is not None:
            out.append(5.0 * np.log10((1.0 + self.sn.zhel) * self.dist.dc(self.sn.zhd, p, g)))
        if self.cmb is not None:
            out.append(self.cmb.vector(p))
        if self.bao is not None:
            dc = self.dist.dc(self.bao.z, p, g)
            dh = 1.0 / np.sqrt(E2(self.bao.z, p))
            scale = (C_KMS / 100.0) / (p["h"] * rd_mpc(p)) if self.cmb is not None else (C_KMS / 100.0) / p["rdh"]
            v = {"DM": dc, "DH": dh, "DV": (self.bao.z * dc ** 2 * dh) ** (1 / 3)}
            out.append(scale * np.array([v[q][i] for i, q in enumerate(self.bao.qty)]))
        return np.concatenate(out)

    def whiten(self, v):
        out, i = [], 0
        for blk in (self.sn, self.cmb, self.bao):
            if blk is not None:
                m = blk.n if blk is self.sn else len(blk.W)
                out.append(blk.W @ v[i:i + m])
                i += m
        return np.concatenate(out)

    def resid(self, x, dmu=None):
        d = self.data.copy()
        if dmu is not None:
            d[:self.sn.n] += dmu
        return self.whiten(d - self.model_vec(x))

    def jac_model(self, x):
        cols = []
        for k, name in enumerate(self.free):
            a, b = np.array(x, float), np.array(x, float)
            a[k] += STEP[name]; b[k] -= STEP[name]
            cols.append((self.model_vec(a) - self.model_vec(b)) / (2 * STEP[name]))
        return np.column_stack(cols)

    def x0(self):
        return np.array([self.fixed[k] for k in self.free])

    def fit(self, dmu=None, x0=None):
        """Best fit by bounded least squares (trf, tolerances 1e-14) on the whitened residuals.

        Returns dict(x, params, chi2, cov (inverse observed Hessian), cov_fisher, ok, at_bound).  Where the observed Hessian is not
        positive definite the point is no minimum: ok is False and cov is nan."""
        if dmu is not None:
            if self.sn is None:
                raise ValueError("dmu requires an SN data block")
            dmu = _vector(dmu, "dmu", self.sn.n)
        x0 = self.x0() if x0 is None else _vector(x0, "x0", len(self.free))
        lo, hi = np.array([BOUNDS[k][0] for k in self.free]), np.array([BOUNDS[k][1] for k in self.free])
        r = least_squares(self.resid, np.clip(x0, lo + 1e-9, hi - 1e-9), jac=lambda x, *a: -self.whiten(self.jac_model(x)),
                          bounds=(lo, hi), method="trf", x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=500, args=(dmu,))
        J = self.whiten(self.jac_model(r.x))
        F = J.T @ J
        at = [k for k, v, a, b in zip(self.free, r.x, lo, hi) if min(v - a, b - v) < 1e-6]
        # Repeated redshifts add precision but no new shape information. One SN mode is lost to the
        # offset, even if roundoff in the whitening leaves an apparently invertible Fisher matrix.
        modes = np.unique(self.sn.zhd).size - 1 if self.sn is not None else 0
        modes += sum(len(block.W) for block in (self.bao, self.cmb) if block is not None)
        s = np.sqrt(np.diag(F))
        scale = np.outer(s, s)
        rank_ok = modes >= len(s) and (s > 0).all() and np.linalg.matrix_rank(F / scale) == len(s)
        H = self.hessian_obs(r.x, dmu, F) if rank_ok else np.full_like(F, np.nan)
        proper = bool(rank_ok and np.isfinite(H).all() and np.linalg.eigvalsh(H / scale)[0] > 0)
        return dict(x=r.x, params=dict(zip(self.free, map(float, r.x))), chi2=float(2 * r.cost),
                    cov=np.linalg.inv(H) if proper else np.full_like(H, np.nan),
                    cov_fisher=np.linalg.inv(F) if rank_ok else np.full_like(F, np.nan), H=H, F=F, J=J,
                    ok=bool(r.success and proper), at_bound=at)

    def hessian_obs(self, x, dmu=None, F=None, rel=1e-5):
        """Observed Hessian of chi2/2 by central differences of the analytic-in-data gradient J^T r.

        The step is rel x the Fisher error, but at most 10 x STEP: along a nearly degenerate direction (w0wa without BAO) chi-square is
        quadratic only very close to the minimum, and with rel 1e-3 true minima came out with a negative curvature."""
        F = F if F is not None else (lambda J: J.T @ J)(self.whiten(self.jac_model(x)))
        s = np.minimum(rel * np.sqrt(np.diag(np.linalg.inv(F))), [10 * STEP[k] for k in self.free])
        grad = lambda y: -self.whiten(self.jac_model(y)).T @ self.resid(y, dmu)  # noqa: E731
        H = np.empty((len(x), len(x)))
        for k in range(len(x)):
            a, b = np.array(x, float), np.array(x, float)
            a[k] += s[k]; b[k] -= s[k]
            H[:, k] = (grad(a) - grad(b)) / (2 * s[k])
        return 0.5 * (H + H.T)

    def response(self, fit):
        """(params, n_SN) first-order response d theta / d mu_i at a fit: observed Hessian and Fisher forms."""
        if not fit["ok"]:
            raise ValueError("a response needs a proper minimum with a full-rank Fisher matrix")
        Jsn = fit["J"][:self.sn.n]
        G = Jsn.T @ self.sn.W
        return np.linalg.solve(fit["H"], G), np.linalg.solve(fit["F"], G)


# ------------------------------------------------------------------ the user-facing step
def _shift_covariance(cov, n):
    C = _covariance(cov, n, "cov_dmu")
    # Common calibration modes can be rank deficient. Allow roundoff, but never force a negative
    # variance from an indefinite matrix to zero when reporting the propagated shift error.
    # Roundoff scales with the largest eigenvalue, about n times the largest element for a shared offset.
    e = np.linalg.eigvalsh(C)
    if np.any(C.diagonal() < 0) or e[0] < -1e-12 * e[-1]:
        raise ValueError("cov_dmu must be positive semidefinite")
    return C


def expand_bins(dmu_bins, edges, z, cov_bins=None):
    """Per-SN delta mu from per-bin values (bins left-closed on z, ends clipped), and the membership matrix Z (n, k)
    so that the per-SN covariance is Z cov_bins Z^T. If supplied, cov_bins is checked here."""
    edges, z = _vector(edges, "edges"), _vector(z, "z")
    dmu_bins = _vector(dmu_bins, "dmu_bins", len(edges) - 1)
    if np.any(np.diff(edges) <= 0):
        raise ValueError("redshift bin edges must be strictly increasing")
    if cov_bins is not None:
        _shift_covariance(cov_bins, len(dmu_bins))
    k = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, len(edges) - 2)
    Z = np.eye(len(edges) - 1)[k]
    if (Z.sum(0) == 0).any():
        raise ValueError(f"empty redshift bins: {list(np.flatnonzero(Z.sum(0) == 0))}")
    return Z @ dmu_bins, Z


def shift(dmu, sn, cmb=None, bao=None, models=("lcdm", "wcdm", "w0wa"), combos=None, edges=None, cov_dmu=None,
          asimov=False, fiducial=None, tol=0.1):
    """Shift of the cosmological parameters caused by delta_mu (mag, positive = fainter), refit and linear.

    dmu       (n,) per SN in the order of sn, or (k,) per bin with edges (k+1) on sn.zhd.
    cov_dmu   covariance of dmu ((n, n) or (k, k)): propagated linearly to 'err_shift'.
    combos    subset of 'SN', 'SN+CMB', 'SN+BAO', 'SN+BAO+CMB' (default: all that the blocks given allow).
    One common question is how well an effect must be known.  With dmu = the effect, 0.1 / |shift_over_sigma| of it moves the
    parameter by a tenth of its error; the 'ellipse' row answers the same for w0 and wa together, which is the stricter number.
    requirement does this in one call.
    asimov    True: fit the fiducial model's own distances (needs no measured mu; a design study). If sn.mu is None
              SN-only forecasts are automatically Asimov. Adding other blocks then requires asimov=True.
    Returns a DataFrame, one row per (data, model, parameter): base, sigma, shift (refit), shift_linear (observed
    Hessian), shift_fisher, shift_over_sigma, linear_minus_refit_over_sigma, err_shift, flag; plus rows param='ellipse'
    with the joint size sqrt(d^T C^-1 d) of the refit shift in the (Om, w0) plane (wcdm) or (w0, wa) plane (w0wa).
    flag is True where linear and refit differ by more than tol sigma, where a fit is no proper minimum (the shifts are then nan) and
    where one sits at a bound; one UserWarning names them.  df.attrs['warnings'] lists them, and says when SN-only CPL (prior-dominated)
    is among the fits.
    """
    dmu = _vector(dmu, "dmu")
    Cd = _shift_covariance(cov_dmu, len(dmu)) if cov_dmu is not None else None
    Z = None
    if edges is not None:
        dmu, Z = expand_bins(dmu, edges, sn.zhd)
    if len(dmu) != sn.n:
        raise ValueError("dmu must have one value per supernova (or per bin with edges)")
    if combos is None:
        combos = ["SN"] + (["SN+CMB"] if cmb else []) + (["SN+BAO"] if bao else []) + (["SN+BAO+CMB"] if cmb and bao else [])
    combos = [combos] if isinstance(combos, str) else list(combos)
    models = [models] if isinstance(models, str) else list(models)
    if not combos or not models or not set(models) <= MODELS.keys():
        raise ValueError("specify at least one data combination and a model in lcdm, wcdm, w0wa")
    for combo in combos:
        if combo not in ("SN", "SN+CMB", "SN+BAO", "SN+BAO+CMB", "SN+CMB+BAO"):
            raise ValueError(f"unknown data combination: {combo}")
        if ("CMB" in combo and cmb is None) or ("BAO" in combo and bao is None):
            raise ValueError(f"{combo}: supply all the named data blocks")
    rows, warn, cpl = [], [], []              # warn: raised as one UserWarning at the end; cpl: known beforehand, only listed
    for combo in combos:
        for model in models:
            L = Likelihood(model, sn, cmb if "CMB" in combo else None, bao if "BAO" in combo else None, fiducial, asimov)
            f0 = L.fit()
            f1 = L.fit(dmu=dmu, x0=f0["x"])
            valid = f0["ok"] and f1["ok"]
            es = np.full(len(L.free), np.nan)
            if valid:
                K, KF = L.response(f0)
                d_ref, d_lin, d_fis = f1["x"] - f0["x"], K @ dmu, KF @ dmu
                sig = np.sqrt(np.diag(f0["cov"]))
                if Cd is not None:
                    A = K @ Z if Z is not None else K
                    es = np.sqrt(np.maximum(np.diag(A @ Cd @ A.T), 0))
            else:
                sig = d_ref = d_lin = d_fis = np.full(len(L.free), np.nan)
            tag = f"{combo} {model}"
            bad = bool(f0["at_bound"] or f1["at_bound"] or not valid)
            for name, f in (("before", f0), ("after", f1)):
                if not f["ok"]:
                    warn.append(f"{tag}: the fit {name} the change is no proper minimum of chi-square: no error and no shift can be quoted")
            if f0["at_bound"] or f1["at_bound"]:
                warn.append(f"{tag}: fit at a parameter bound ({f0['at_bound'] or f1['at_bound']})")
            if combo == "SN" and model == "w0wa":
                cpl.append(f"{tag}: SN-only CPL is barely constrained; shifts and sigma are local and prior-dependent")
            for i, k in enumerate(L.free):
                if k not in MODELS[model]:
                    continue
                gap = (d_lin[i] - d_ref[i]) / sig[i]
                flag = bad or not abs(gap) <= tol                  # nan is not agreement
                if abs(gap) > tol:
                    warn.append(f"{tag} {k}: linear and refit differ by {gap:+.2f} sigma: quote the refit")
                rows.append(dict(data=combo, model=model, param=k, base=f0["x"][i], sigma=sig[i], shift=d_ref[i],
                                 shift_linear=d_lin[i], shift_fisher=d_fis[i], shift_over_sigma=d_ref[i] / sig[i],
                                 linear_minus_refit_over_sigma=gap, err_shift=es[i], flag=flag, chi2_base=f0["chi2"]))
            pl = {"wcdm": ("Om", "w0"), "w0wa": ("w0", "wa")}.get(model)
            if pl:
                j = [L.free.index(a) for a in pl]
                C2 = f0["cov"][np.ix_(j, j)]
                size = gap = np.nan
                if valid:
                    size = float(np.sqrt(d_ref[j] @ np.linalg.solve(C2, d_ref[j])))
                    gap = float(np.sqrt(d_lin[j] @ np.linalg.solve(C2, d_lin[j]))) - size
                    if abs(gap) > tol:
                        warn.append(f"{tag} ellipse: linear and refit differ by {gap:+.2f} sigma: quote the refit")
                rows.append(dict(data=combo, model=model, param="ellipse:" + ",".join(pl), base=np.nan, sigma=np.nan,
                                 shift=np.nan, shift_linear=np.nan, shift_fisher=np.nan,
                                 shift_over_sigma=size, linear_minus_refit_over_sigma=gap, err_shift=np.nan,
                                 flag=bad or not abs(gap) <= tol,
                                 chi2_base=f0["chi2"]))
    df = pd.DataFrame(rows)
    df.attrs["asimov"] = bool(asimov or sn.mu is None)
    df.attrs["warnings"] = cpl + warn
    if warn:
        warnings.warn("cosmoshift: " + "; ".join(warn), stacklevel=2)
    df.attrs["input_span_mmag"] = 1000 * float(np.ptp(dmu))
    df.attrs["sign"] = "shift = after - before; dmu > 0 makes supernovae fainter"
    return df


# ------------------------------------------------------------------ surveys that are still to come
# z: mean redshift of a bin, n: supernovae after the cuts of the source, scatter: total statistical error of one distance (mag).
FORECAST = {
    "lowz": dict(z=[0.047], n=[2400], scatter=[0.105]),
    "rubin_wide": dict(z=[0.079, 0.159, 0.253, 0.349, 0.443, 0.544, 0.639, 0.738, 0.836], n=[2500, 17700, 35600, 40300, 28800, 12300, 4900, 1300, 200],
                       scatter=[0.112, 0.110, 0.109, 0.124, 0.153, 0.188, 0.210, 0.25, 0.25]),
    "rubin_deep": dict(z=[0.135, 0.185, 0.245, 0.309, 0.383, 0.467, 0.557, 0.668, 0.785, 0.917, 1.073, 1.262],
                       n=[20, 33, 68, 189, 159, 257, 522, 646, 994, 1159, 587, 297],
                       scatter=[0.153, 0.142, 0.126, 0.159, 0.135, 0.153, 0.191, 0.196, 0.206, 0.232, 0.220, 0.230]),
    "roman_wide": dict(z=np.arange(0.05, 2.3, 0.1), scatter=0.12, n=[6, 46, 108, 204, 332, 415, 552, 660, 774, 809, 777, 708, 630, 489, 410, 285, 180, 104,
                                                                      58, 27, 10, 5, 1]),
    "roman_deep": dict(z=np.arange(0.05, 3.0, 0.1), scatter=0.12, n=[2, 24, 52, 91, 141, 193, 255, 307, 360, 421, 455, 463, 515, 490, 451, 426, 380, 345,
                                                                      306, 251, 222, 192, 142, 118, 83, 58, 37, 23, 23, 12]),
}


def forecast_sample(surveys=("lowz", "rubin_wide", "rubin_deep", "roman_wide", "roman_deep"), floor=0.005, zero_point=0.005):
    """A Hubble diagram of surveys that are still to come: one row per survey and redshift bin, without distances (SYNTHETIC, Asimov).

    surveys     names below; or {name: factor}, for more or fewer supernovae, or {name: dict(z=, n=, scatter=)} for your own numbers
    floor       systematic error of every row, mag, independent from row to row: 0.005 is an ASSUMPTION, and it means more with finer bins
    zero_point  mag, a calibration error shared by all rows of one instrument (rubin_wide and rubin_deep: the name up to the first "_"): a number,
                or {instrument: number}.  Kessler et al. 2025 (below) take 0.005 for the zero point of every band; as an error of the distance,
                and for lowz, it is an ASSUMPTION

    err^2 = scatter^2 / n + floor^2.  scatter is the total statistical error of one supernova: intrinsic, photometric, lensing, velocity.
    Returns an SNSample; sn.hd lists survey, z, n, scatter, err_stat, err of the rows, so that an effect can be given to one survey alone.

    Where the numbers come from.  All are forecasts, simulated by the authors named, and none is a measurement:
      lowz        2,400 at z < 0.1, reached only at the end of ten years of LSST (LSST DESC 2018, arXiv:1809.01669, appendix D4); redshifts
                  as in Frohmaier et al. 2025, Fig. 11
      rubin_wide  131,000 with a host redshift and 12,600 with a spectrum from five years of 4MOST-TiDES on the LSST wide survey (Frohmaier et
                  al. 2025, arXiv:2501.16311, section 5.1).  n(z) is their Fig. 11, read from the curves and scaled to these numbers; scatter from
                  their residual error bars and n (above z 0.7 rounded).  Contamination is not in it
      rubin_deep  4,900 beyond z 0.1 from three years of the deep drilling fields, all with photometric redshifts and types (Mitra et al. 2025,
                  arXiv:2512.06319, Fig. 9: number and distance error per bin).  {"rubin_deep": 10 / 3} is a guess for ten years
      roman_wide, roman_deep  7,590 and 6,838 with a summed S/N above 40 in the High Latitude Time Domain Survey (Rubin et al. 2025,
                  arXiv:2506.04327, Fig. 9; the definition committee, arXiv:2505.10574, rounds them to 7,500 and 6,800).  scatter 0.12: Kessler et
                  al. 2025, arXiv:2506.04402, Figs. 15 and 16 give 0.11 to 0.12 between z 0.6 and 2, with half of the lensing removed and
                  photometric redshifts.  They keep 6,180 and 4,010 after all their cuts

    Checked with a separate Fisher code, without systematic errors and with the shift parameter of the CMB as in the papers: the numbers of
    Kessler et al. give a figure of merit of 656 (published 680), rubin_deep with its low-z bin sigma(w0) 0.066 and sigma(wa) 0.29 (0.063, 0.27),
    lowz + rubin_wide sigma(w) 0.012 (0.012).  The figure of merit of 85 in Frohmaier et al. is not reproduced (39 without the CMB, 800 with it;
    they do not state the prior).  All five surveys with the defaults, planck18_distance_prior and desi_bao("dr2"): sigma(w0)
    0.0255, sigma(wa) 0.113.
    """
    if isinstance(surveys, str):
        surveys = [surveys]
    surveys = dict(surveys) if isinstance(surveys, dict) else {k: 1.0 for k in surveys}
    if not surveys:
        raise ValueError("give at least one survey")
    rows = []
    for name, s in surveys.items():
        if not isinstance(s, dict):
            if name not in FORECAST:
                raise ValueError(f"unknown survey {name}: use {list(FORECAST)}, or give dict(z=, n=, scatter=)")
            s = dict(FORECAST[name], n=np.asarray(FORECAST[name]["n"], float) * float(s))
        z = _vector(s["z"], f"{name}: z")
        n, scatter = (_vector(np.broadcast_to(np.asarray(s[k], float), z.shape), f"{name}: {k}") for k in ("n", "scatter"))
        if (n < 0).any() or (scatter <= 0).any():
            raise ValueError(f"{name}: n must not be negative, and scatter must be positive")
        rows.append(pd.DataFrame(dict(survey=name, z=z, n=n, scatter=scatter))[n > 0])
    t = pd.concat(rows, ignore_index=True)
    t["err_stat"] = t.scatter / np.sqrt(t.n)
    t["err"] = np.hypot(t.err_stat, floor)
    camera = t.survey.str.split("_").str[0]
    shared = zero_point if isinstance(zero_point, dict) else {k: zero_point for k in camera.unique()}
    if set(shared) - set(camera):
        raise ValueError(f"zero_point for {sorted(set(shared) - set(camera))}: the instruments are {camera.unique().tolist()}")
    modes = [np.where(camera == k, float(v), 0.0) for k, v in shared.items() if v]
    sn = SNSample(t.z, err=t.err, modes=np.column_stack(modes) if modes else None, name="SYNTHETIC forecast: " + " + ".join(surveys))
    sn.hd, sn.mode_labels = t, [f"zero point {k}" for k, v in shared.items() if v]
    return sn


def photoz_dmu(z, bias=0.0, scatter=0.0, density=None, response=0.0, fiducial=None):
    """Distance error (mag, positive = too far) at each photometric redshift z from a redshift error, to second order in that error.

    bias      mean of z_phot - z_true, a number or one per z;  scatter: its standard deviation
    density   needed with scatter: supernovae per unit redshift at z (number of a bin / its width, any scale).  Where it rises with z,
              more supernovae scatter down than up, so that the true redshift lies above the photometric one on average
    response  d(mB + alpha x1 - beta c) / dz when the same light curve is fitted at another redshift.  0: light-curve parameters held fixed
              (they came with a good redshift).  A refit makes up for part of the error, because colour and brightness move with the
              redshift: for Roman light curves it is 0.6 to 1.3 times slope between z 0.4 and 2.4 (Kessler et al. 2025, arXiv:2506.04402, Fig. 18)

        dmu = (response - slope) [bias - (scatter^2 density)' / density] + slope' scatter^2 / 2,     slope = dmu/dz of the fiducial cosmology

    Returns dict(dmu, bias, scatter (the two parts of dmu), sigma_mu (scatter that a redshift error adds to one distance), slope).
    An analysis that simulates its photometric redshifts corrects both parts.  What stays is dmu["bias"] for the error of the assumed mean, and
    2 x dmu["scatter"] x the relative error of the assumed scatter.  Catastrophic redshifts are not in it: treat them as another population.
    Checked against 20 million SYNTHETIC redshifts: for a scatter of 0.03 (1 + z) within 4 % from z 0.4 on and 6 % at z 0.2, for 0.05 (1 + z)
    within 8 % and 13 %.  Uncorrected, a scatter of 0.03 (1 + z) gave +110 mmag at z 0.2 and -40 mmag at z 1.4 in that sample.
    """
    z = _vector(z, "z")
    if (z <= 0).any():
        raise ValueError("redshifts must be positive")
    bias, scatter, response = (_vector(np.broadcast_to(np.asarray(a, float), z.shape), k) for a, k in ((bias, "bias"), (scatter, "scatter"), (response, "response")))
    if (scatter < 0).any():
        raise ValueError("scatter must not be negative")
    p = dict(PLANCK18, **(fiducial or {}))
    h, d = 1e-4, Distances(z.max() * 1.02 + 0.01).dc(z, p)
    e, de = E2(z, p) ** -0.5, (E2(z + h, p) ** -0.5 - E2(z - h, p) ** -0.5) / (2 * h)
    k = 5 / np.log(10)
    slope, curve = k * (1 / (1 + z) + e / d), k * (de / d - (e / d) ** 2 - 1 / (1 + z) ** 2)
    drift = np.zeros(z.shape)
    if scatter.any():
        if density is None:
            raise ValueError("scatter needs density: how many supernovae per unit redshift lie at each z")
        density = _vector(density, "density", len(z))
        if (density <= 0).any() or len(z) < 3 or not (np.diff(z) > 0).all():
            raise ValueError("scatter needs a positive density at three or more increasing redshifts")
        drift = np.gradient(scatter ** 2 * density, z, edge_order=2) / density
    parts = dict(bias=(response - slope) * bias, scatter=(slope - response) * drift + 0.5 * curve * scatter ** 2)
    return dict(dmu=parts["bias"] + parts["scatter"], **parts, sigma_mu=np.abs(response - slope) * scatter, slope=slope)


def requirement(shape, sn, cmb=None, bao=None, fraction=0.1, models=("wcdm", "w0wa"), combos=None, edges=None, asimov=True, fiducial=None, tol=0.1):
    """How small a distance error of a given form in redshift has to be, so that it moves w0 and wa by no more than fraction of their error.

    shape    the distance error per mag of the effect, per row of sn (or per bin, with edges).  Example: a brightness step between two kinds of
             host that is left in the distances has as its shape the share of one kind at each redshift.  A constant part does not matter.
             hostbias.distance_bias gives the shape of a fitted model: dmu / size of the effect
    fraction of the error that sn, cmb and bao give for the parameter.  The other arguments are those of shift
    asimov   True: only the errors of sn, cmb and bao count, and the fiducial model takes the place of their values.  False: keep the values

    Returns a DataFrame, one row per data combination, model and parameter; param "w0,wa" is both together, the size
    sqrt(d^T C^-1 d) of the shift in their plane, and the strictest of the three:
      sigma                    error of the parameter
      shift_per_mmag           shift of the parameter for 1 mmag of the effect
      amplitude_mmag           size of the effect that moves the parameter by fraction x sigma: the requirement
      span_mmag                the same as a distance error, from its lowest to its highest redshift value
      reached                  shift / sigma of the full refit at that size, brought to fraction within 1 %.  flag: that failed by more than tol of
                               fraction, or a fit failed.  It happens where a parameter hardly feels the shape: use "w0,wa"
    The effect itself may be larger: the requirement is on what is left of it after the correction.
    Tested: agrees with a separate Fisher code to 0.4 % for four shapes in w0 and in "w0,wa".
    """
    shape = _vector(shape, "shape")
    size = float(np.ptp(shape))
    if size <= 1e-12 * np.abs(shape).max():
        raise ValueError("this shape is the same at every redshift: it goes into the absolute magnitude and moves no parameter")
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie between 0 and 1")
    models = [models] if isinstance(models, str) else list(models)
    if not set(models) <= {"wcdm", "w0wa"}:
        raise ValueError("models with dark energy parameters are wcdm and w0wa")
    kw = dict(cmb=cmb, bao=bao, edges=edges, asimov=asimov, fiducial=fiducial)
    rows = []
    for _, r in shift(shape * 1e-3 / size, sn, models=models, combos=combos, **kw).iterrows():
        if r.param == "Om" or r.param == "ellipse:Om,w0":
            continue
        a, reached, flag = 1e-3 / size, abs(r.shift_over_sigma), True
        with warnings.catch_warnings():                           # the flag of the row says it
            warnings.simplefilter("ignore")
            for _ in range(5):
                a *= fraction / reached if reached else np.nan
                if not np.isfinite(a) or a * size > 1:            # 1 mag: this parameter does not feel the shape
                    a, reached, flag = np.nan, np.nan, True
                    break
                q = shift(shape * a, sn, models=[r.model], combos=[r.data], **kw).set_index("param").loc[r.param]
                reached, flag = abs(q.shift_over_sigma), bool(q.flag)
                if abs(reached / fraction - 1) < 0.01:
                    break
        rows.append(dict(data=r.data, model=r.model, param=r.param.split(":")[-1], sigma=r.sigma, shift_per_mmag=r["shift"] * size, amplitude_mmag=1000 * a,
                         span_mmag=1000 * a * size, reached=reached, flag=flag or not abs(reached / fraction - 1) <= tol))
    return pd.DataFrame(rows)

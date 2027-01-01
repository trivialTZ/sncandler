"""Galaxy size and shape from survey images: one elliptical Sersic profile shared by all bands, fitted against each band's
pixel PSF, with errors that include the PSF width, a per-galaxy simulation correction of the noise bias (calibrate=True),
and an upper limit instead of a number where the galaxy is not resolved.

Conventions
- Images [y, x]; pixel (i, j) centred at x = j, y = i (0-based), as in imphot.  Sizes in arcsec unless named _pix.
- re = half-light SEMI-MAJOR axis (Tractor's shape_r); re_circ = re sqrt(q).  q = b/a.  theta: major axis in the pixel frame,
  from +x toward +y; pa_deg (north through east) when a WCS is given.  Tractor ellipticity |e| = (1 - q) / (1 + q).
- PSF: the image of a point source (it already holds the detector pixel), odd stamp, centred.  The model is drawn in
  Fourier space, using a positive mixture fitted to enclosed light. Broad, well-sampled wings are
  evaluated at their true spatial offsets before convolution. An oversampled PSF is accepted
  (psf_oversample, psf_has_pixel).
- Flux and sky are linear (one each per band); centre, ln re, n (logistic within n_range), softened ellipticity are not.

Why small galaxies came out too large (a plain fit: +0.031 dex at R_e = 0.3-0.5 FWHM).  SYNTHETIC GalSim galaxies (Moffat PSF,
0.262" pixels, 5 n x 3 q x 10 sizes), plain ML fit, median dlog R_e at R_e/FWHM 0.3-0.5, 4,500 fits per variant and S/N;
S/N = optimal (matched-filter) S/N of the whole galaxy:
- Without noise every variant with the right PSF and Fourier drawing is unbiased (|bias| <= 0.003; 0.012 at 0.15 FWHM).
- Noise makes a round galaxy look elongated (|e| > 0) and R_major = R_circ / sqrt(q): round galaxies +0.033 at S/N 50,
  +0.018 at 100, +0.008 at 200, +0.003 at 500, while their circularised radius is unbiased (<= 0.002).
- Tractor's ellipticity prior (Gaussian 0.25 on the softened components) pulls small elongated galaxies round, so their
  circularised radius comes out large: q = 0.4, +0.045 at S/N 50, +0.019 at 100; without the pull -0.009 and -0.001.
- Shape fixed at the truth: <= 0.002 at S/N >= 50.  Free index: +0.004 on average, +0.011 for n = 4 (+0.011
  of the 0.031).  Free sky against sky fixed at the truth: no difference.
- In that test the PSF was exact and image and PSF were sampled alike, so PSF and sampling made none of its bias.  In real data they
  do: a PSF 2 % too narrow gives +0.02 to +0.03 (+0.065 at 0.15 FWHM), 2 % too wide -0.02 to -0.035; integrating the
  model over the pixel when the PSF already holds it gives -0.01 to -0.03 (-0.11 at 0.15 FWHM); point-sampling the
  profile in real space loses the cusp (n = 4: -0.26).
So the 0.031: about 2/3 the shape (noise on round galaxies, the prior on elongated ones), 1/3 the free index; all of it
noise, fading by S/N 200.  On REAL images another cause is larger: the PSF model is wrong (next but one section).

What fit_sersic does about it
- No pull toward round (e_prior='wall' only stops runaways below q = 0.08).
- Axis ratio de-biased on the median (Rice inversion, rice_debias), ellipticity noise from the Jacobian or (calibrate)
  from the draws.
- calibrate=True: the fitted galaxy is redrawn n_sim times with fresh noise (white from ivar, or noise='measured': the
  pixel covariance measured in the residual away from the galaxy) and a PSF width from N(1, psf_fwhm_err); the median
  shifts of ln re_circ, n and of the whole major-axis estimator are removed; the spread of the draws is the error.
- The PSF width error enters the size error (linearised slope; in the draws with calibrate) and the resolved test.
- Below the measurable size no number: status 'unresolved' (a round profile does not beat a point source whose PSF may be
  wider by up to 1.64 psf_fwhm_err, 95 %) or 'marginal' (dchi2_resolved < min_dchi2 = 25); both give re_upper_arcsec (95 %, round
  profile of index upper_index, PSF narrowed by psf_fwhm_err).  Do not drop these rows from a population statistic: the
  rows that pass near the limit are the ones that scattered large.

Checks (docs/VALIDATION.md; SYNTHETIC except the last)
- 50 GalSim images at S/N 100 against an independent fitter: |dlog R_e| <= 4e-4 dex, |dn| <= 0.007, |dq| <= 3e-4.
- render() against GalSim: median 9e-4 of the peak, worst 3.3e-3 (150 galaxies).
- R_e/FWHM 0.3-0.5, exact PSF, white noise, calibrate=True (40 draws), median dlog R_e, plain fit -> calibrated (pull NMAD):
    fresh bank (600 GalSim galaxies, other seed, FWHM 0.9-1.5", Moffat beta 2.8-4.5; 532 fits per S/N):
      S/N 50 +0.017 -> +0.001 (1.08), 1 % get a limit only; S/N 100 +0.005 -> -0.001 (1.14); 200 +0.003 -> +0.001
      (0.95); 500 0.000 -> -0.001 (1.13)
    grid bank (R_e/FWHM 0.3, 0.4, 0.5; 700-900 fits per S/N): S/N 50 +0.010 -> +0.004 (1.15; circularised 0.000, 0.99),
      round galaxies +0.034 -> +0.013 (circularised 0.000); S/N 100 +0.006 -> +0.001 (1.08); 200 -> 0.000; 500 -> -0.001
    R_e 0.5-3.5 FWHM, S/N >= 50: |calibrated| <= 0.006 in every bin, scatter as the plain fit.
- PSF off by N(0, 2 %) and declared 0.02: S/N 100 +0.003 (pull 0.88), S/N 500 -0.002 (0.93).
- Correlated noise (lag-1 0.45, unknown to ivar) with noise='measured': ivar-based S/N 50 (true flux S/N about 25)
  +0.052 -> +0.026 (circularised +0.010, pull 1.13); S/N 100 +0.012 -> -0.004 (1.21).  With noise='ivar' the pulls are
  1.6-2.3: errors too small by 2.
- Where the limit lies (share with a limit only, exact PSF, fresh bank): S/N 20: 85 % at 0.3-0.5 FWHM, 44 % at
  0.5-0.8, 11 % at 0.8-1.2; S/N 50: 76 % at 0.1-0.2, 36 % at 0.2-0.3, 1 % at 0.3-0.5; S/N 100: 12 % at 0.1-0.2.
  Sizes that pass below that are too large (S/N 50, 0.2-0.3 FWHM: +0.05; S/N 20, 0.3-0.5: +0.06).  The limits hold the
  true circularised R_e in 92-93 % (95 % asked; 87 % for n > 3).
- Time per galaxy, one core: a plain fit 0.15 s; fit_sersic 0.1-0.5 s; calibrate=True (40 draws) 5 s (90 %: 9 s);
  from_legacy on a COSMOS cutout: i alone 6 s, griz 21 s.

On real images the PSF decides
- The viewer's coadd PSF is not the PSF of the coadd.  Widths of catalogued stars relative to it: 30 band-fields at 11
  random positions, median |off| 2 %, but 8 of the 30 are 14-24 % off (r and z, stars wider); in COSMOS the stars are
  5 % wider in the median, with a spread of 10 % (116 fields).  psf_from_stars measures the PSF in the image itself (2' field, 4' where stars are few:
  150 of 150 COSMOS fields then had 2-14 stars; they differ among themselves by 2 %, median).
- Against HST (COSMOS, F814W, i band, R_e = the geometric mean of two catalogues: Zurich GIM2D and Griffith+12 GALFIT,
  which themselves differ by 0.05-0.12 dex, GALFIT larger), from_legacy as shipped, calibrated, measured noise:
    R_e < 0.5 FWHM (43): plain fit +0.068 (NMAD 0.16), this fit with the viewer's PSF +0.095 (0.14), with the stars' PSF
                         +0.015 (0.074); 6 get a limit only.  Tractor's catalogue size: -0.030 (0.096)
    R_e 0.5-2 FWHM (81): plain fit +0.004 (0.050), this fit with the stars' PSF +0.011 (0.036), Tractor +0.015 (0.047)
    > 2 FWHM (23): -0.021 (0.092), 5 off by > 0.2 dex: tidal arms, crowded fields, or the two HST values 2-4 x apart
  68 % range of the median below 0.5 FWHM: +0.006 to +0.035.  Scatter beyond the quoted errors, HST's own included:
  0.10 / 0.05 / 0.15 dex in the three ranges (SYS_FLOOR).  70 of the 147 galaxies were not used to choose anything; there
  the medians are -0.11 (4), -0.04 (4), -0.02 (5), +0.02 (9), 0.00 (22), -0.02 (23) from small to large.
- That check covers one southern field with data in all four bands.  Two cases that version 0.8.0 got wrong lie outside it: a band
  without data (i in most of the survey, in all of the north) switched every band to the viewer's PSF, and the viewer's g and
  r stamps in the north were read 1.7 times too narrow (imphot.legacy_psf).  Now only a band that has data but no two stars
  takes the viewer's PSF, on the right pixel scale.
- The noise correction (calibrate) moves these real sizes by 0.001 dex: at S/N 85 (median) noise is not the problem.
- star_psf on SYNTHETIC stars drawn with real coadd PSF stamps: galaxies of n = 1 come back within 0.01 dex, n = 4 +0.01 to
  +0.03 (a plain Moffat: up to +0.10).
- A weak index prior (n_prior = (1, 1)) cuts the scatter below 0.5 FWHM by a fifth but makes n >= 4 galaxies of R_e >= 1 FWHM
  0.05-0.2 dex too small at S/N <= 100 (SYNTHETIC): a bias that follows galaxy type, so it is not the default.

Not done or not checked: fit_bulge_disc (UNCHECKED); colour gradients (one shape for all bands is a flux-weighted
compromise; fit one band to compare with another telescope's band); neighbours are masked, not fitted.
"""
from __future__ import annotations

import time
from functools import lru_cache
from numbers import Real

import numpy as np
from scipy import fft as sfft
from scipy.optimize import least_squares, nnls
from scipy.special import gammaincinv

from ._arrays import floats

FWHM_TO_SIGMA = 1 / 2.354820045
E_PRIOR = 0.25                     # Gaussian prior width on each softened ellipticity component (Legacy Surveys' Tractor)
N_RANGE = (0.5, 6.0)               # Tractor's index limits
G_WALL = -np.log(1 - 0.85)         # softened ellipticity of the wall (|e| = 0.85, q = 0.08)
SYS_FLOOR = ((0.5, 0.10), (2.0, 0.05), (np.inf, 0.15))    # (R_e / FWHM below, dex): scatter of from_legacy against HST beyond
                                                          # the quoted errors (COSMOS, 141 galaxies; HST's own scatter included)
MAX_SHARE = 0.2                    # no size is returned when R_e exceeds this share of the image width (sky and wings undetermined)
MIN_FWHM_PIX = 1.8                 # below this (detector pixel included) a PSF stamp on the image's own pixels cannot be shifted to a
                                   # sub-pixel centre: fit_sersic flags it
MIN_DCHI2 = 25.0                   # extent significance below which no size is returned (chosen on the SYNTHETIC grid bank)


# ------------------------------------------------------------------ Sersic as a mixture of Gaussians
# A Gaussian contains exactly half its light inside R_e at this dispersion.
_SIG_HALF = 1. / np.sqrt(2. * np.log(2.))
# Low n needs a dense grid around that one component. High n needs both a
# compact core and broad wings extending well beyond the image.
LSIG = np.log(_SIG_HALF) + np.r_[np.arange(-20, 0) * .4, -.30, -.20, -.10, -.05,
                                0., .05, .10, .15, .20, .25, .30, .35, .40, .50, .60, .70,
                                np.arange(2, 16) * .4]
NSIG = len(LSIG)
NGRID = np.geomspace(.5, 8., 121)


def b_n(n):
    """Exact b_n of a Sersic profile (half the light inside R_e)."""
    return gammaincinv(2 * np.asarray(n, float), 0.5)


@lru_cache(maxsize=1)
def _mog_basis():
    """Gaussian enclosed light on a log-radius grid and two normalization constraints."""
    s = np.exp(LSIG)
    r = np.geomspace(1.e-5, 2.e3, 561)
    half = -np.expm1(-.5 / s**2)
    cdf = -np.expm1(-.5 * (r[:, None] / s)**2)
    anchor = 16.
    basis = np.vstack((cdf, anchor * half, np.full_like(s, anchor)))
    scale = np.linalg.norm(basis, axis=0)
    return r, s, basis / scale, scale, anchor


def _mog_for_n(n):
    from scipy.special import gammainc
    r, s, basis, scale, anchor = _mog_basis()
    if n == .5:
        a = np.zeros_like(s)
        a[np.argmin(abs(s - _SIG_HALF))] = 1.
    else:
        target = np.r_[gammainc(2.*n, b_n(n) * r**(1./n)), .5 * anchor, anchor]
        try:
            v = nnls(basis, target, maxiter=4 * NSIG)[0]
        except (RuntimeError, np.linalg.LinAlgError):
            # The most closely spaced columns can stall an active-set solve.
            from scipy.optimize import lsq_linear
            result = lsq_linear(basis, target, bounds=(0., np.inf), method="bvls", tol=2.e-11, max_iter=200)
            if not result.success:
                raise RuntimeError(f"could not fit the Sersic mixture at n={n}")
            v = result.x.clip(min=0.)
        a = v / scale
    return a / a.sum(), s.copy()


@lru_cache(maxsize=1)
def _mog_table():
    return np.array([_mog_for_n(n)[0] for n in NGRID])


def mog(n):
    """Nonnegative weights and dispersions in R_e units for a unit-flux Sersic (n from 0.5 to 8).

    Fit enclosed light on a common grid of widths, anchor the half-light fraction and total, and
    interpolate the weights linearly in ln n. A common basis preserves the mass constraints between
    nodes. A single component represents the exact Gaussian at n=0.5.
    """
    amp = _mog_table()
    x = np.interp(np.log(np.clip(n, 0.5, 8.0)), np.log(NGRID), np.arange(NGRID.size))
    k = int(np.clip(np.floor(x), 0, NGRID.size - 2))
    f = x - k
    return (1 - f) * amp[k] + f * amp[k + 1], _mog_basis()[1].copy()


# ------------------------------------------------------------------ ellipticity conventions
def e_to_qtheta(e1, e2):
    """Tractor-style ellipticity |e| = (1 - q) / (1 + q) to (q, theta)."""
    e = np.hypot(e1, e2)
    return (1 - e) / (1 + e), 0.5 * np.arctan2(e2, e1)


def qtheta_to_e(q, theta):
    e = (1 - q) / (1 + q)
    return e * np.cos(2 * theta), e * np.sin(2 * theta)


def _soft(g1, g2):
    g = np.hypot(g1, g2)
    f = (1.0 - np.exp(-g)) / g if g > 0 else 1.0
    return g1 * f, g2 * f


def _unsoft(e1, e2):
    e = min(np.hypot(e1, e2), 0.999)
    f = -np.log(1 - e) / e if e > 0 else 1.0
    return e1 * f, e2 * f


# ------------------------------------------------------------------ one image and its model
def _unit_psf(psf):
    """Normalise a centred PSF, preserving negative sidelobes of a sampled response."""
    p = floats(psf)
    if p.ndim != 2 or any(n % 2 == 0 for n in p.shape) or not np.isfinite(p).all():
        raise ValueError("PSF must be an odd-sized finite 2-D stamp with positive sum")
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("PSF must be an odd-sized finite 2-D stamp with positive sum")
    return p / total


def _sampling_factor(k):
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("psf_oversample must be a positive integer")
    return int(k)


class Band:
    """One image with inverse variance (0 = masked) and PSF, ready to draw models on.

    psf: image of a point source (odd stamp, centred, any normalisation).  psf_oversample k > 1: the PSF is given on a grid
    k times finer than the image; psf_has_pixel says whether it already holds the detector pixel (an 'effective' PSF);
    if not, the model is integrated over the pixel.  sampling (diagnosis only; keep 'fourier'): 'pixel' integrates the model
    over the pixel AS WELL (counts the pixel twice with a pixel PSF), 'point' samples the profile on the model grid in real space.
    pad is the minimum Fourier expansion on each axis. The grid always leaves room for the full PSF on both sides
    of the image, including when the PSF is replaced. Check convergence for extended or very thin sources.
    """

    def __init__(self, data, ivar, psf, pad=1.5, psf_oversample=1, psf_has_pixel=True, sampling="fourier"):
        self.data, self.ivar = floats(data), floats(ivar)
        if self.data.ndim != 2 or self.ivar.shape != self.data.shape:
            raise ValueError("image and inverse variance must be matched 2-D arrays")
        good = np.isfinite(self.data) & np.isfinite(self.ivar) & (self.ivar > 0.)
        self.data, self.ivar = np.where(good, self.data, 0.), np.where(good, self.ivar, 0.)
        if sampling not in ("fourier", "pixel", "point"):
            raise ValueError("sampling must be 'fourier', 'pixel' or 'point'")
        self.ny, self.nx = self.data.shape
        self.k, self.sampling = _sampling_factor(psf_oversample), sampling
        if (min(self.ny, self.nx) == 0 or isinstance(pad, (bool, np.bool_)) or
                not isinstance(pad, (int, float, np.integer, np.floating)) or not 1 <= pad < np.inf):
            raise ValueError("need a nonempty image and a finite pad factor of at least one")
        self.pad = float(pad)
        self.sw = np.sqrt(np.clip(self.ivar, 0, None))
        self.set_psf(psf, psf_has_pixel)

    def set_psf(self, psf, psf_has_pixel=True):
        """Replace both the PSF and the detector integration convention."""
        if not isinstance(psf_has_pixel, (bool, np.bool_)):
            raise ValueError("psf_has_pixel must be boolean")
        p = _unit_psf(psf)
        # Linear convolution over the reported image needs a halo on *both*
        # sides. Work in detector pixels until rounding up to a fast FFT size.
        def length(size, stamp):
            halo = (stamp - 1 + self.k - 1) // self.k
            return self.k * sfft.next_fast_len(max(int(np.ceil(size * self.pad)), size + halo))

        self.N = length(self.ny, p.shape[0]), length(self.nx, p.shape[1])
        self.vy = sfft.fftfreq(self.N[0])[:, None] * self.k          # cycles per IMAGE pixel
        self.vx = sfft.rfftfreq(self.N[1])[None, :] * self.k
        self.psf_has_pixel = bool(psf_has_pixel)
        P = np.zeros(self.N)
        hy, hx = p.shape[0] // 2, p.shape[1] // 2
        iy, ix = np.arange(-hy, hy + 1) % self.N[0], np.arange(-hx, hx + 1) % self.N[1]
        P[iy[:, None], ix[None, :]] = p
        self.psf, self.Pf = p, sfft.rfft2(P)
        self.box = np.sinc(self.vx) * np.sinc(self.vy) if not psf_has_pixel or self.sampling == "pixel" else None

    def _copy(self, data=None, psf=None):
        """Preserve sampling and padding in width derivatives and simulated refits."""
        return Band(self.data if data is None else data, self.ivar, self.psf if psf is None else psf,
                    pad=self.pad, psf_oversample=self.k, psf_has_pixel=self.psf_has_pixel, sampling=self.sampling)

    def profile_ft(self, re, n, q, theta, split=False):
        """Transform of the intrinsic profile. Optionally set broad, resolved wings aside."""
        if re == 0.:
            point = np.ones(self.Pf.shape)
            return (point, ()) if split else point
        a, s = mog(n)
        wings = ()
        if split:
            # A frequency-domain Gaussian spans the *periodic* image. Render broad,
            # well sampled components in real space before applying the same PSF.
            # Smooth transitions keep the likelihood differentiable in size and q.
            def blend(t):
                y = np.clip(t, 0., 1.)
                return y*y*(3. - 2.*y)
            sigma = s * re
            fine = self.k * sigma
            broad = blend((fine / min(self.N) - .06) / .035) * blend((fine*q - 1.2) / .4)
            weight = a * broad
            use = weight > 0.
            if use.any():
                wings = tuple(zip(weight[use], sigma[use]))
                a = a - weight
        c, sn = np.cos(theta), np.sin(theta)
        u, v = self.vx, self.vy
        quad = (c * c + q * q * sn * sn) * u * u + 2 * c * sn * (1 - q * q) * u * v + (sn * sn + q * q * c * c) * v * v
        g = np.zeros(quad.shape)
        t = -2 * np.pi ** 2 * re * re * quad
        for ak, sk in zip(a, s):
            if ak > 0:
                g += ak * np.exp(t * sk * sk)
        return (g, wings) if split else g

    def _wings_ft(self, x0, y0, q, theta, wings):
        """Evaluate the outer light at its true offsets in the padded image, without wrapping."""
        def axis(length, size, center):
            idx = np.arange(length)
            stop = (length + (size-1)*self.k) // 2
            return np.where(idx > stop, idx - length, idx) / self.k - center
        u = axis(self.N[1], self.nx, x0)[None, :]
        v = axis(self.N[0], self.ny, y0)[:, None]
        c, sn = np.cos(theta), np.sin(theta)
        d = -.5 * ((c*u + sn*v)**2 + ((-sn*u + c*v)/q)**2)
        field = np.zeros(self.N)
        for weight, sigma in wings:
            field += (weight / sigma**2) * np.exp(d / sigma**2)
        return sfft.rfft2(field) / (2*np.pi*q*self.k**2)

    def phase(self, x0, y0):
        """Transform of a shift to (x0, y0)."""
        return np.exp(-2j * np.pi * (self.vx * x0 + self.vy * y0))

    def render(self, x0, y0, re, n, q, theta, part=None):
        """Unit-flux Sersic convolved with the PSF, centred at (x0, y0) image pixels, R_e in image pixels, on the image grid.
        part(method name, band, arguments): where to get profile_ft and phase from (_Problem keeps them)."""
        k = self.k
        if self.sampling == "point" and re > 0.:
            a, s = mog(n)
            F = self._wings_ft(x0, y0, q, theta, ((w, sk * re) for w, sk in zip(a, s) if w > 0.))
        else:
            part = part or (lambda what, b, *a: getattr(b, what)(*a))
            core, wings = part("profile_ft", self, re, n, q, theta, True)
            F = core * part("phase", self, x0, y0)
            if wings:
                F += self._wings_ft(x0, y0, q, theta, wings)
        F *= self.Pf
        if self.box is not None:
            F = F * self.box
        im = sfft.irfft2(F, s=self.N)
        return im[:self.ny * k:k, :self.nx * k:k] * k ** 2 if k > 1 else im[:self.ny, :self.nx]     # per image pixel, not per fine cell


def _lsq(A, y):
    M = A.T @ A
    d = np.sqrt(np.diag(M))
    if not (d > 0).all():
        return np.linalg.lstsq(A, y, rcond=None)[0]
    try:
        return np.linalg.solve(M / np.outer(d, d), (A.T @ y) / d) / d
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


# ------------------------------------------------------------------ the fit
class _Problem:
    """Nonlinear parameters p = [x0, y0, ln R_e(pix), (n logit), g1, g2]; fluxes and skies solved linearly per band."""

    def __init__(self, bands, n_fixed=None, n_range=N_RANGE, n_prior=None, e_prior=E_PRIOR, fit_sky=True, sky=None, re_fixed=None,
                 q_fixed=None):
        self.bands, self.n_fixed, self.n_range, self.n_prior, self.e_prior = bands, n_fixed, n_range, n_prior, e_prior
        self.fit_sky, self.re_fixed, self.q_fixed = fit_sky, re_fixed, q_fixed          # q_fixed = (q, theta) or None
        self.sky = np.zeros(len(bands)) if sky is None else np.broadcast_to(np.asarray(sky, float), (len(bands),))
        self.ys = [((b.data - (0.0 if fit_sky else s)) * b.sw).ravel() for b, s in zip(bands, self.sky)]
        self._kept, self._room = {}, 8 * len({(b.N, b.k) for b in bands})      # 5 shapes and 3 centres of one Jacobian

    def unpack(self, p):
        x0, y0 = p[0], p[1]
        i = 2
        if self.re_fixed is None:
            re, i = np.exp(p[2]), 3
        else:
            re = self.re_fixed
        if self.n_fixed is None:
            lo, hi = self.n_range
            n, i = lo + (hi - lo) / (1 + np.exp(-np.clip(p[i], -50, 50))), i + 1
        else:
            n = self.n_fixed
        if self.q_fixed is not None:
            return x0, y0, re, n, self.q_fixed[0], self.q_fixed[1], (0.0, 0.0)
        e1, e2 = _soft(p[i], p[i + 1])
        q, th = e_to_qtheta(e1, e2)
        return x0, y0, re, n, q, th, (p[i], p[i + 1])

    def pack(self, x0, y0, re, n, q, th):
        p = [x0, y0] + ([np.log(re)] if self.re_fixed is None else [])
        if self.n_fixed is None:
            lo, hi = self.n_range
            nn = np.clip(n, lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
            p.append(np.log((nn - lo) / (hi - nn)))
        return np.array(p + ([] if self.q_fixed is not None else list(_unsoft(*qtheta_to_e(q, th)))), float)

    def _part(self, what, b, *args):
        """profile_ft or phase, most of the cost of a model, kept for the last few arguments: bands on one grid share both, and a step of
        the centre leaves the profile as it is, a step of the shape the phase."""
        key = (what, b.N, b.k, *args)
        if key not in self._kept:
            if len(self._kept) >= self._room:
                del self._kept[next(iter(self._kept))]
            self._kept[key] = getattr(b, what)(*args)
        return self._kept[key]

    def linear(self, p):
        x0, y0, re, n, q, th, g = self.unpack(p)
        res, fl, sk, mods = [], [], [], []
        for b, y in zip(self.bands, self.ys):
            m = b.render(x0, y0, re, n, q, th, self._part).ravel()
            w = b.sw.ravel()
            A = (np.column_stack([m, np.ones(m.size)]) if self.fit_sky else m[:, None]) * w[:, None]
            c = _lsq(A, y)
            res.append(y - A @ c)
            fl.append(c[0]), sk.append(c[1] if self.fit_sky else 0.0), mods.append(m)
        if self.e_prior is not None and self.q_fixed is None:
            if self.e_prior == "wall":           # no pull toward round; a soft wall stops runaways below q = 0.08
                gm = np.hypot(*g)
                res.append(np.array([max(gm - G_WALL, 0.0) / 0.1]))
            else:
                res.append(np.array(g) / self.e_prior)
        if self.n_prior is not None and self.n_fixed is None:
            res.append(np.atleast_1d(np.log10(n / self.n_prior[1]) / self.n_prior[2] if self.n_prior[0] == "log"
                                     else (n - self.n_prior[0]) / self.n_prior[1]))
        return np.concatenate(res), np.array(fl), np.array(sk) + (0.0 if self.fit_sky else self.sky)

    def resid(self, p):
        return self.linear(p)[0]


def _solve(prob, p0, max_nfev=400):
    lo, hi = np.full(p0.size, -np.inf), np.full(p0.size, np.inf)
    if prob.re_fixed is None:
        lo[2], hi[2] = np.log(0.02), np.log(max(prob.bands[0].nx, prob.bands[0].ny))
        p0 = p0.copy()
        p0[2] = np.clip(p0[2], lo[2] + 1e-6, hi[2] - 1e-6)
    return least_squares(prob.resid, p0, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev, diff_step=1e-3)


def _names(images, bands):
    """Band names: the keys of images, else `bands`, else None (images that are not named)."""
    if isinstance(images, dict):
        return list(images)
    n = 1 if isinstance(images, np.ndarray) and images.ndim == 2 else len(images)
    if bands is None:
        return [None] * n
    if len(bands) != n:
        raise ValueError(f"{n} images but {len(bands)} band names")
    return list(bands)


def _per_band(x, names, what):
    """One entry of x per band: a dict by its keys, a list by position, a single array for all bands.  Anything else raises: a
    PSF paired with the wrong band, or a band dropped, gives a fit that looks fine."""
    if x is None:
        return [None] * len(names)
    if isinstance(x, dict):
        miss = [b for b in names if b not in x]
        if miss:
            raise ValueError(f"{what} is a dict without an entry for band {miss[0]!r}" if miss[0] is not None
                             else f"{what} is a dict but the images have no names: give images as a dict, or bands=")
        return [x[b] for b in names]
    x = [x] if isinstance(x, np.ndarray) and x.ndim == 2 else list(x)
    if len(x) == 1:
        x = x * len(names)
    if len(x) != len(names):
        raise ValueError(f"{len(x)} {what} for {len(names)} images")
    return x


def scale_psf(psf, s):
    """Stretch the signed PSF by s in width. Cubic interpolation with zero extension, same stamp, unit sum."""
    from scipy.ndimage import map_coordinates
    if not np.isscalar(s) or not np.isfinite(s) or s <= 0:
        raise ValueError("PSF scale must be positive and finite")
    p = _unit_psf(psf)
    if s == 1:
        return p
    hy, hx = p.shape[0] // 2, p.shape[1] // 2
    yy, xx = np.mgrid[-hy:hy + 1, -hx:hx + 1]
    # grid-constant interpolates across the boundary. A tiny shrink should not drop a whole row.
    return _unit_psf(map_coordinates(p, [yy / s + hy, xx / s + hx], order=3, mode="grid-constant"))


def _bands(images, ivars, psfs, masks, k, has_pixel, sampling, bands=None):
    names = _names(images, bands)
    labels = [f"b{i}" if b is None else b for i, b in enumerate(names)]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("need at least one image and distinct band names")
    out = []
    for im, iv, p, m in zip(*(_per_band(x, names, w) for x, w in ((images, "images"), (ivars, "ivars"), (psfs, "psfs"), (masks, "masks")))):
        if np.shape(iv) != np.shape(im) or (m is not None and np.shape(m) != np.shape(im)):
            raise ValueError("image, inverse variance and mask must have the same shape in each band")
        if m is not None:
            iv = np.where(np.ma.filled(m, True), 0.0, floats(iv))
        out.append(Band(im, iv, p, psf_oversample=k, psf_has_pixel=has_pixel, sampling=sampling))
    return out


def _start_re(prob, x0, y0, n0, fwhm_pix):
    """Coarse scan of ln R_e at the given centre, round, n0: the start of the fit."""
    rs = fwhm_pix * np.geomspace(0.1, 4.0, 9)
    c = [float(np.sum(prob.resid(prob.pack(x0, y0, r, n0, 1.0, 0.0)) ** 2)) for r in rs]
    return float(rs[int(np.argmin(c))])


def psf_fwhm(psf, oversample=1, up=16):
    """FWHM in image pixels from the area above half maximum, on the stamp Fourier-interpolated `up` times finer (round
    Gaussian or Moffat: exact to < 0.5 %; elliptical PSF: the geometric mean of the two axes)."""
    oversample = _sampling_factor(oversample)
    p = _unit_psf(psf)
    h = min(p.shape[0] // 2, p.shape[1] // 2, 20 * oversample)
    p = p[p.shape[0] // 2 - h:p.shape[0] // 2 + h + 1, p.shape[1] // 2 - h:p.shape[1] // 2 + h + 1]
    p = p / p.sum()
    ny, nx = p.shape
    F = sfft.fftshift(sfft.fft2(sfft.ifftshift(p)))
    G = np.zeros((ny * up, nx * up), complex)
    oy, ox = (ny * up) // 2 - ny // 2, (nx * up) // 2 - nx // 2          # zero frequency onto zero frequency
    G[oy:oy + ny, ox:ox + nx] = F
    f = np.real(sfft.fftshift(sfft.ifft2(sfft.ifftshift(G))))
    return float(2 * np.sqrt(np.sum(f >= 0.5 * f.max()) / np.pi)) / up / oversample


def _ml(bands, x0, y0, re0, n0, q0, th0, kw, max_nfev, n_starts=None):
    """Maximum-likelihood fit (with the priors as extra residuals).  Returns (problem, least_squares result)."""
    prob = _Problem(bands, **kw)
    best = None
    for ns in ([n0] if prob.n_fixed is not None or n_starts is None else n_starts):
        r = _solve(prob, prob.pack(x0, y0, re0, ns, q0, th0), max_nfev)
        if best is None or (not r.success, r.cost) < (not best.success, best.cost):
            best = r
    if best is None:
        raise ValueError("n_starts is empty")
    return prob, best


def _summary(prob, r):
    x0, y0, re, n, q, th, _ = prob.unpack(r.x)
    res, fl, sk = prob.linear(r.x)
    return dict(x0=float(x0), y0=float(y0), re=float(re), n=float(n), q=float(q), theta=float(th), flux=fl, sky=sk,
                chi2=float(np.sum(res ** 2)))


def _covariance(prob, r, chi2, dof):
    try:                                 # pinv: a parameter pinned at a limit has no information, not an infinite error
        J = r.jac
        return np.linalg.pinv(J.T @ J, rcond=1e-12) * max(chi2 / max(dof, 1), 1.0)
    except (np.linalg.LinAlgError, ValueError):
        return np.full((r.x.size, r.x.size), np.nan)


# ------------------------------------------------------------------ corrections and limits
@lru_cache(maxsize=1)
def _rice_table():
    from scipy.stats import rice
    nu = np.concatenate([np.linspace(0, 4, 81), np.linspace(4.25, 30, 104)])
    return nu, np.array([rice(b).median() if b > 0 else rice(1e-9).median() for b in nu])


def rice_debias(e_hat, sigma):
    """Ellipticity magnitude whose noisy estimate has median e_hat, for Gaussian noise sigma on each component (Rice
    distribution).  0 where e_hat is below the median of pure noise (1.18 sigma).  A round galaxy measured with noise looks
    elongated; this undoes that on the median, as a polarisation fraction is de-biased."""
    nu, med = _rice_table()
    e_hat, sigma = np.asarray(e_hat, float), np.asarray(sigma, float)
    x = np.where(sigma > 0, e_hat / np.where(sigma > 0, sigma, 1), np.inf)
    out = np.where(x <= med[0], 0.0, np.interp(x, med, nu, right=np.nan) * sigma)
    return np.where(np.isfinite(out), out, np.sqrt(np.clip(e_hat ** 2 - sigma ** 2, 0, None)))


def _e_cov(g, Cg):
    """Covariance of the Tractor ellipticity (e1, e2) from that of the softened components g."""
    h, e0 = 1e-6, np.array(_soft(*g))
    J = np.column_stack([(np.array(_soft(g[0] + h, g[1])) - e0) / h, (np.array(_soft(g[0], g[1] + h)) - e0) / h])
    return J @ Cg @ J.T


def _point_chi2(bands, x0, y0, kw, max_nfev):
    """chi2 of a point source (PSF only; centre, fluxes and skies free)."""
    k = dict(kw, re_fixed=1e-3, n_fixed=1.0, q_fixed=(1.0, 0.0), n_prior=None)
    prob = _Problem(bands, **{a: b for a, b in k.items() if a in _PKEYS})
    r = least_squares(prob.resid, np.array([x0, y0], float), x_scale="jac", max_nfev=max_nfev, diff_step=1e-3)
    return 2 * r.cost if r.success else np.nan


def _point_chi2_wider(bands, x0, y0, widest, kw, max_nfev):
    """Smallest chi2 of a point source whose PSF may be up to `widest` times wider than the nominal one.  Not only the widest PSF: that
    one fits a bright star worse than the nominal PSF does, and every star of S/N above 300 (above 100 for a PSF error of 0.1)
    used to come out 'resolved', with R_e below 0.1 pixel."""
    from scipy.optimize import minimize_scalar

    def c(s):
        return _point_chi2(_rebanded(bands, s), x0, y0, kw, max_nfev)
    hi = c(widest)
    if widest <= 1 or hi < c(1 + 0.9 * (widest - 1)):          # still falling at the end: wider than every allowed PSF
        return hi
    return min(hi, c(1.0), minimize_scalar(c, bounds=(1.0, widest), method="bounded", options=dict(xatol=3e-4)).fun)


_PKEYS = ("n_fixed", "n_range", "n_prior", "e_prior", "fit_sky", "sky", "re_fixed", "q_fixed")


def _measure(bands, x0, y0, fw, kw, max_nfev, n_starts=None, start=None):
    """One ML fit and the cheap corrections: Rice-de-biased axis ratio, circularised and major-axis radii (pixels),
    Jacobian errors.  start = (re, n, q, theta) skips the scan."""
    prob = _Problem(bands, **{a: b for a, b in kw.items() if a in _PKEYS})
    n0 = kw.get("n_fixed") or kw.get("n0", 1.5)
    if start is None:
        re0 = kw.get("re0") or _start_re(prob, x0, y0, n0, fw)
        start = (re0, n0, 1.0, 0.0)
    prob, r = _ml(bands, x0, y0, start[0], start[1], start[2], start[3], {a: b for a, b in kw.items() if a in _PKEYS}, max_nfev, n_starts)
    s = _summary(prob, r)
    npix = int(sum((b.ivar > 0).sum() for b in bands))
    dof = npix - r.x.size - len(bands) * (2 if prob.fit_sky else 1)
    C = _covariance(prob, r, s["chi2"], dof)
    i_n = 3 if prob.re_fixed is None else 2
    s.update(dof=dof, cost=r.cost, nfev=int(r.nfev), success=bool(r.success), p=r.x, jac=r.jac, prob=prob, C=C,
             se_lnre=float(np.sqrt(max(C[2, 2], 0.0))) if prob.re_fixed is None else np.nan)
    if prob.n_fixed is None:
        lo, hi = prob.n_range
        s["se_n"] = float(np.sqrt(max(C[i_n, i_n], 0.0)) * (s["n"] - lo) * (hi - s["n"]) / (hi - lo))
    else:
        s["se_n"] = 0.0
    e = (1 - s["q"]) / (1 + s["q"])
    if prob.q_fixed is None:
        Ce = _e_cov(r.x[-2:], C[-2:, -2:])
        sig_e = float(np.sqrt(max(np.trace(Ce) / 2, 0)))
        e_c = float(rice_debias(e, sig_e)) if np.isfinite(sig_e) else e
    else:
        sig_e, e_c = 0.0, e
    q_c = (1 - e_c) / (1 + e_c)
    s.update(q_ml=s["q"], q=q_c, sig_e=sig_e, re_ml=s["re"], re_circ=s["re"] * np.sqrt(s["q"]), re_major=s["re"] * np.sqrt(s["q"] / q_c))
    return s


def _flux_var_shape(s):
    """Variance of each band's flux from the uncertainty of centre, size, index and ellipse: g^T C g with g = d flux / d p, the
    fluxes and skies re-solved at each step (steps of 0.3 sigma)."""
    prob, p, C = s["prob"], s["p"], s["C"]
    h = np.clip(0.3 * np.sqrt(np.clip(np.diag(C), 0, None)), 1e-4, 0.1)
    if not np.isfinite(h).all():
        return np.full(len(s["flux"]), np.nan)
    g = np.array([(prob.linear(p + d)[1] - prob.linear(p - d)[1]) / (2 * d.max()) for d in np.diag(h)])
    return np.einsum("ib,ij,jb->b", g, C, g)


def _psf_response(bands, s, kw, h=0.01):
    """Derivative of every fitted parameter with respect to ln(PSF width), by linearisation."""
    sb = [b._copy(psf=scale_psf(b.psf, 1 + h)) for b in bands]
    prob = _Problem(sb, **{a: c for a, c in kw.items() if a in _PKEYS})
    dr = (prob.resid(s["p"]) - s["prob"].resid(s["p"])) / h
    return -np.linalg.lstsq(s["jac"], dr, rcond=None)[0]


def _profile_upper(bands, x0, y0, fw, kw, chi2_min, dchi2, max_nfev, r_lo):
    """Largest circularised R_e (pixels) of a round profile (index profiled within n_range unless fixed) whose best chi2 is
    within dchi2 of chi2_min: bisection in ln R_e."""
    def c2(re):
        k = dict(kw, re_fixed=re, q_fixed=(1.0, 0.0))
        prob = _Problem(bands, **{a: b for a, b in k.items() if a in _PKEYS})
        n0 = k.get("n_fixed") or 1.0
        r = _solve(prob, prob.pack(x0, y0, re, n0, 1.0, 0.0), max_nfev)
        return 2 * r.cost if r.success else np.nan
    lo, hi = np.log(max(r_lo, 0.05)), np.log(max(r_lo, 0.05))
    for _ in range(12):
        hi += np.log(1.6)
        delta = c2(np.exp(hi)) - chi2_min
        if not np.isfinite(delta):
            return np.nan
        if delta > dchi2:
            break
    else:
        return np.nan
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        delta = c2(np.exp(mid)) - chi2_min
        if not np.isfinite(delta):
            return np.nan
        if delta > dchi2:
            hi = mid
        else:
            lo = mid
    return float(np.exp(0.5 * (lo + hi)))


def _rebanded(bands, scale):
    return [b._copy(psf=scale_psf(b.psf, scale) if scale != 1 else b.psf) for b in bands]


def noise_kernel(resid, ivar, use, half=4, clip=4.0):
    """Kernel K such that white unit noise convolved with K has the covariance measured in resid * sqrt(ivar) on the pixels
    `use` (away from the galaxy): K = transform^-1 sqrt(power), the autocorrelation kept to +-half pixels.  For white noise
    that ivar describes, K is a delta of 1; the kernel's sum of squares is the variance ratio (noise / ivar prediction).
    Pixels beyond clip robust sigmas (faint sources, artefacts the mask missed) and 2 pixels around them are left out."""
    from scipy.ndimage import binary_dilation
    use = use & (ivar > 0)
    z = np.where(use, resid * np.sqrt(np.clip(ivar, 0, None)), 0.0)
    if use.sum() >= 200:
        med = np.median(z[use])
        sd = 1.4826 * np.median(np.abs(z[use] - med))
        use = use & ~binary_dilation(np.abs(z - med) > clip * sd, iterations=2)
        z = np.where(use, z, 0.0)
    w = use.astype(float)
    if w.sum() < 200:
        return np.ones((1, 1))
    z = np.where(w > 0, z - np.sum(z * w) / w.sum(), 0.0)
    N = (sfft.next_fast_len(z.shape[0] + half), sfft.next_fast_len(z.shape[1] + half))
    Z, W = sfft.rfft2(z, N), sfft.rfft2(w, N)
    A = sfft.irfft2(Z * np.conj(Z), N) / np.maximum(sfft.irfft2(W * np.conj(W), N), 1.0)
    a = np.roll(np.roll(A, half, 0), half, 1)[:2 * half + 1, :2 * half + 1]
    a = 0.5 * (a + a[::-1, ::-1])
    P = np.clip(np.real(sfft.fft2(sfft.ifftshift(a))), 0, None)
    K = np.real(sfft.fftshift(sfft.ifft2(np.sqrt(P))))
    return K


def _bootstrap(bands, s, fw, kw, psf_fwhm_err, n_sim, seed, max_nfev, n_starts, kernels=None):
    """Parametric bootstrap: draw the fitted galaxy (with the corrected axis ratio) n_sim times with fresh noise (white from
    ivar, or shaped by `kernels`) and a PSF width drawn from N(1, psf_fwhm_err), refit each with the nominal PSF.  Returns
    the plain ML draws of (ln R_circ, n, e1, e2, flux per band) and the values of the first four they were drawn at."""
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed)
    q_in, n_in, th = s["q"], s["n"], s["theta"]
    re_in = s["re_circ"] / np.sqrt(q_in)
    truth = np.array([np.log(s["re_circ"]), n_in, *qtheta_to_e(q_in, th)])
    draws = []
    for _ in range(n_sim):
        sc = float(1 + rng.normal(0, psf_fwhm_err)) if psf_fwhm_err else 1.0
        src = _rebanded(bands, sc) if sc != 1 else bands
        sims = []
        for i, (b, bs, f, sk) in enumerate(zip(bands, src, s["flux"], s["sky"])):
            ok = b.ivar > 0
            d = f * bs.render(s["x0"], s["y0"], re_in, n_in, q_in, th) + sk
            e = rng.normal(0, 1, d.shape)
            if kernels is not None and kernels[i].size > 1:
                e = fftconvolve(e, kernels[i], mode="same")
            d = np.where(ok, d + e / np.sqrt(np.where(ok, b.ivar, 1)), 0.0)
            sims.append(b._copy(data=d))
        try:
            r = _measure(sims, s["x0"], s["y0"], fw, kw, max_nfev, n_starts)
            if not r["success"] or r["dof"] <= 0:
                continue
            draws.append([np.log(r["re_circ"]), r["n"], *qtheta_to_e(r["q_ml"], r["theta"]), *r["flux"]])
        except (ValueError, np.linalg.LinAlgError):
            continue
    return np.array(draws), truth


def _nmad(x, axis=0):
    x = np.asarray(x, float)
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x, axis=axis)), axis=axis)


def _rsd(x, axis=0):
    """Standard deviation after dropping points beyond 4 NMAD from the median (more stable than the NMAD for 30-40 draws,
    and it follows a skewed spread)."""
    x = np.asarray(x, float)
    m = np.nanmedian(x, axis=axis, keepdims=True)
    s = 1.4826 * np.nanmedian(np.abs(x - m), axis=axis, keepdims=True)
    keep = np.abs(x - m) <= 4 * np.maximum(s, 1e-12)
    return np.sqrt(np.nansum(np.where(keep, (x - m) ** 2, 0), axis=axis) / np.maximum(np.sum(keep & np.isfinite(x), axis=axis) - 1, 1))


def fit_sersic(images, ivars, psfs, x0, y0, pixscale, masks=None, bands=None, re0=None, n0=1.5, n_fixed=None, n_range=N_RANGE,
               n_prior=None, e_prior="wall", fit_sky=True, sky=None, psf_oversample=1, psf_has_pixel=True, psf_fwhm_err=0.02,
               calibrate=False, n_sim=40, noise="ivar", resolve_level=0.95, min_dchi2=MIN_DCHI2, upper_index=1.0, wcs=None, seed=0,
               max_nfev=400, n_starts=None, sampling="fourier"):
    """Fit one elliptical Sersic profile (shared shape and centre, one flux and one constant sky per band) to one or more
    images of the same galaxy on the same pixel grid.

    images, ivars, psfs  2-D arrays, lists of them (paired by position) or dicts keyed by band (paired by key; for a list of images
                         the keys are the names in `bands`); ivar 0 = ignore.  One ivar, PSF or mask serves all bands; any other
                         number than one per image raises ValueError
    x0, y0               starting centre in pixels (0-based, x = column); pixscale arcsec per pixel
    masks                True = neighbour / bad pixel (or fold them into ivar = 0)
    n_fixed / n_range / n_prior   index fixed, its limits (Tractor's 0.5-6, model grid 0.5-8), or a Gaussian prior: (mean, sigma) in n, or
                         ("log", centre, sigma in dex) in log n
    e_prior              'wall' (default: no pull toward round, a soft wall at q = 0.08), a number (Gaussian width on each
                         softened component, Tractor uses 0.25: it pulls small elongated galaxies round) or None
    fit_sky              constant sky per band; False holds it at `sky` (default 0)
    psf_oversample       k: the PSF stamps are on a grid k times finer than the image (odd stamps, centred).  Needed where the
                         stamp is narrower than about 1.8 pixels, as in space images (flagged).  SYNTHETIC, S/N 200, stamps on the image's own
                         pixels, FWHM 1.7 and 1.5 pixels (1.35 and 1.0 before the detector pixel): fluxes 1 and 2 % low, size pulls 1.5 and
                         2.7 wide; with k = 5 no bias and pulls of 1.0
    psf_has_pixel        True: the stamps already hold the response of the detector pixel; False: the model is integrated over the
                         pixel.  Coupling between pixels belongs in the stamp too: leaving out 2 % per side made galaxies of
                         R_e = 1 pixel 0.016 dex too large
    psf_fwhm_err         fractional 1-sigma error of the PSF width; enters the size error, the resolved test and the limit
    calibrate            parametric bootstrap with n_sim draws: corrects the remaining noise bias of the whole estimator and
                         gives its errors (about n_sim + 3 fits)
    noise                'ivar': bootstrap noise white from ivar; 'measured': with the covariance measured in the residual
                         away from the galaxy (resampled or coadded images: neighbouring pixels are correlated)
    resolve_level        one-sided confidence of the resolved test and of the upper limit
    min_dchi2            a size is returned only where a round profile beats a point source (PSF up to 1.64
                         psf_fwhm_err wider) by at least this chi2; between the resolved test and this, status 'marginal': upper limit, and the
                         value only as re_marginal_arcsec
    wcs                  astropy WCS of the images: adds pa_deg (north through east)

    Returns a dict (sizes in arcsec, errors in dex):
      re_arcsec          half-light SEMI-MAJOR axis, after the corrections; nan when not resolved
      re_circ_arcsec     circularised R_e sqrt(q)
      re_err_dex         total error of log10 re (noise, PSF width, calibration). re_circ_err_dex includes the covariance of
                         size and ellipticity. Use calibrate=True for the nonlinear transformation near a round profile.
      re_upper_arcsec    circularised upper limit of a round profile of index upper_index, when not resolved
      n, n_err, q, q_err, q_ml (before the noise correction), theta_rad (pixel frame, from +x toward +y), pa_deg
      x0, y0, flux, flux_err, sky (dicts by band), chi2, dof, dchi2_resolved, fwhm_arcsec (dict by band)
      flux_err           1-sigma noise error of the total flux with centre, size, index and ellipse free (SYNTHETIC, 5 x 100 draws:
                         pulls 0.95-1.09 wide; with the shape held fixed, as up to version 0.8.0, 1.9-7.2).  Not in it: correlated
                         noise, and the PSF width error (2 % in width moves the flux by 0.1 % for n = 1, 1-2 % for n = 4).
                         With calibrate=True and noise='measured' it is the spread of the draws and holds both (SYNTHETIC, 240
                         galaxies of S/N 200: pulls 0.8-0.9 wide; without it 2.2-2.9 where the lag-1 correlation is 0.6)
      flux_err_fixed_shape   the same at the fitted shape (dict by band): the error of a colour between bands of one fit (pulls
                         0.90-1.10), because the shape part is common to them
      re_ml_arcsec       plain maximum-likelihood major axis (no correction)
      cal_dex            calibration shift applied to log10 re (0 without calibrate)
      resolved, status ('ok', 'calibrated', 'unresolved', 'marginal', 'failed'), flags, seconds
      re_upper_arcsec    upper limit on re_circ where status is 'unresolved' or 'marginal'; re_marginal_arcsec: the value then
    """
    from scipy.stats import chi2 as _chi2, norm
    t0 = time.time()
    if not np.isfinite(pixscale) or pixscale <= 0:
        raise ValueError("pixscale must be finite and positive")
    if not 0.5 <= upper_index <= 8 or (n_fixed is not None and not 0.5 <= n_fixed <= 8) or not 0.5 <= n_range[0] < n_range[1] <= 8:
        raise ValueError("Sersic indices must lie within the model grid [0.5, 8]")
    if noise not in ("ivar", "measured"):
        raise ValueError("noise must be 'ivar' or 'measured'")
    if not 0 <= psf_fwhm_err < 1 or not 0.5 < resolve_level < 1:
        raise ValueError("require 0 <= psf_fwhm_err < 1 and 0.5 < resolve_level < 1")
    B = _bands(images, ivars, psfs, masks, psf_oversample, psf_has_pixel, sampling, bands)
    names = [f"b{i}" if b is None else b for i, b in enumerate(_names(images, bands))]
    fws = [psf_fwhm(b.psf, psf_oversample) for b in B]
    fw = float(min(fws))
    kw = dict(n_fixed=n_fixed, n_range=n_range, n_prior=n_prior, e_prior=e_prior, fit_sky=fit_sky, sky=sky, n0=n0,
              re0=re0 / pixscale if re0 else None)
    out = dict(re_arcsec=np.nan, re_circ_arcsec=np.nan, re_err_dex=np.nan, re_circ_err_dex=np.nan, re_upper_arcsec=np.nan,
               resolved=False, status="failed", flags=[], fwhm_arcsec=dict(zip(names, np.array(fws) * pixscale)), cal_dex=0.0)
    if psf_oversample == 1 and fw < MIN_FWHM_PIX:
        out["flags"].append(f"undersampled PSF: FWHM {fw:.2f} pixels.  Give the PSF on a finer grid (psf_oversample): errors are up to 3 times too small")
    try:
        s = _measure(B, x0, y0, fw, kw, max_nfev, n_starts)
    except (ValueError, np.linalg.LinAlgError) as ex:
        out.update(flags=[f"fit error: {ex}"], seconds=time.time() - t0)
        return out
    if not s["success"] or s["dof"] <= 0:
        why = "fit hit max_nfev" if not s["success"] else "too few unmasked pixels"
        out.update(flags=[why], nfev=s["nfev"], dof=s["dof"], seconds=time.time() - t0)
        return out
    flux_err = []
    for b, f in zip(B, s["flux"]):
        m = b.render(s["x0"], s["y0"], s["re_ml"], s["n"], s["q_ml"], s["theta"])
        A = np.column_stack([m.ravel(), np.ones(m.size)]) if fit_sky else m.ravel()[:, None]
        try:
            flux_err.append(float(np.sqrt(np.linalg.inv((A * b.ivar.ravel()[:, None]).T @ A)[0, 0])))
        except np.linalg.LinAlgError:
            flux_err.append(np.nan)
    fixed = np.array(flux_err)                       # the detection test below is about light at this place, not about its total
    flux_err = np.sqrt(fixed ** 2 * max(s["chi2"] / max(s["dof"], 1), 1.0) + _flux_var_shape(s))
    empty = np.array([not (b.ivar > 0).any() for b in B])
    if empty.any():                                  # the solver gives such a band a flux of exactly 0
        s["flux"], s["sky"] = (np.where(empty, np.nan, s[k]) for k in ("flux", "sky"))
        out["flags"].append(f"no data in {', '.join(n for n, e in zip(names, empty) if e)}")
    th = s["theta"] % np.pi
    out.update(n=s["n"], n_err=s["se_n"], q=s["q"], q_ml=s["q_ml"], theta_rad=th, x0=s["x0"], y0=s["y0"], chi2=s["chi2"], dof=s["dof"],
               flux=dict(zip(names, s["flux"])), flux_err=dict(zip(names, flux_err)), flux_err_fixed_shape=dict(zip(names, fixed)), sky=dict(zip(names, s["sky"])),
               re_ml_arcsec=s["re_ml"] * pixscale, nfev=s["nfev"])
    if wcs is not None:
        xi, eta = wcs.pixel_scale_matrix @ np.array([np.cos(th), np.sin(th)])
        out["pa_deg"] = float(np.degrees(np.arctan2(xi, eta)) % 180.0)
    if s["chi2"] > 2 * max(s["dof"], 1):
        out["flags"].append(f"poor fit: chi2/dof {s['chi2'] / max(s['dof'], 1):.1f} (unmasked neighbour or artefact?)")
    if s["prob"].n_fixed is None and min(s["n"] - n_range[0], n_range[1] - s["n"]) < 0.02 * (n_range[1] - n_range[0]):
        out["flags"].append("n at a limit")
    if not any(f > 5 * e for f, e in zip(s["flux"], fixed)):
        out["flags"].append("no source: flux below 5 sigma in every band")
        out.update(status="failed", seconds=time.time() - t0)
        return out
    if s["re_ml"] > MAX_SHARE * min(min(b.ny, b.nx) for b in B):
        out["flags"].append(f"image too small: the fit wants R_e {s['re_ml'] * pixscale:.0f} arcsec, more than {MAX_SHARE:.0%} of its width")
        out.update(status="failed", seconds=time.time() - t0)
        return out
    # resolved?  round profile of index upper_index against a point source whose PSF may be wider by z psf_fwhm_err
    z, dchi2 = norm.ppf(resolve_level), _chi2.ppf(2 * resolve_level - 1, 1)
    kr = dict(kw, n_fixed=upper_index, q_fixed=(1.0, 0.0), n_prior=None)
    rr = _measure(B, s["x0"], s["y0"], fw, kr, max_nfev, start=(max(s["re_circ"], 0.1), upper_index, 1.0, 0.0))
    c_pt = _point_chi2_wider(B, s["x0"], s["y0"], 1 + z * psf_fwhm_err, kw, max_nfev)
    if not rr["success"] or not np.isfinite(c_pt):
        out["flags"].append("resolution test did not converge")
        out.update(seconds=time.time() - t0)
        return out
    out["dchi2_resolved"] = float(c_pt - rr["chi2"])
    if not out["dchi2_resolved"] >= min_dchi2:
        Bn = _rebanded(B, 1 - psf_fwhm_err) if psf_fwhm_err else B
        rn = _measure(Bn, s["x0"], s["y0"], fw, kr, max_nfev, start=(max(rr["re_ml"], 0.1), upper_index, 1.0, 0.0))
        ul = _profile_upper(Bn, s["x0"], s["y0"], fw, kr, rn["chi2"], dchi2, max_nfev, rn["re_ml"]) if rn["success"] else np.nan
        if not np.isfinite(ul):
            out["flags"].append("no upper limit: profile did not converge or cross the confidence threshold")
            out.update(seconds=time.time() - t0)
            return out
        out["re_upper_arcsec"] = ul * pixscale
        if not out["dchi2_resolved"] > dchi2:
            out.update(status="unresolved", seconds=time.time() - t0)
            return out
    out["resolved"] = True
    dp = _psf_response(B, s, kw)
    slope = float(dp[2])
    e_psf = abs(slope) * psf_fwhm_err / np.log(10)
    e_noise = s["se_lnre"] / np.log(10)
    # ln R_circ = ln R_major + 0.5 ln q.  With |e| = 1 - exp(-|g|),
    # d(0.5 ln q)/d|g| = -1/(1 + |e|). Include the covariance with size.
    grad = np.zeros_like(dp)
    grad[2] = 1.0
    g = s["p"][-2:]
    length = np.linalg.norm(g)
    if length > 0:
        grad[-2:] = -g / (length * (2 - np.exp(-length)))
    var_circ = grad @ s["C"] @ grad + (grad @ dp * psf_fwhm_err) ** 2
    sig_q = 2 * s["sig_e"] / (1 + (1 - s["q"]) / (1 + s["q"])) ** 2
    re_major, re_circ = s["re_major"], s["re_circ"]
    out.update(re_err_dex_noise=e_noise, re_err_dex_psf=e_psf, psf_slope=slope, q_err=float(sig_q),
               re_err_dex=float(np.hypot(e_noise, e_psf)), re_circ_err_dex=float(np.sqrt(max(var_circ, 0)) / np.log(10)), status="ok")
    if calibrate:
        kern = None
        if noise == "measured":
            kern = []
            for b, f, sk in zip(B, s["flux"], s["sky"]):
                m = f * b.render(s["x0"], s["y0"], s["re_ml"], s["n"], s["q_ml"], s["theta"]) + sk
                yy, xx = np.mgrid[0:b.ny, 0:b.nx]
                far = np.hypot(xx - s["x0"], yy - s["y0"]) > 3 * s["re_ml"] + 2 * fw
                kern.append(noise_kernel(b.data - m, b.ivar, far & (b.ivar > 0)))
            out["noise_ratio"] = {k: float(np.sqrt(np.sum(K ** 2))) for k, K in zip(names, kern)}
        d, truth = _bootstrap(B, s, fw, kw, psf_fwhm_err, n_sim, seed, max_nfev, n_starts, kern)
        if len(d) >= max(3, (n_sim + 1) // 2):
            # circularised size and index: subtract the median shift of the draws.  Axis ratio: Rice inversion with the
            # ellipticity noise the draws show (the Jacobian's is too small for correlated noise).  Major axis: the
            # estimator R_circ / sqrt(q) applied to every draw, its median shift from the drawn major axis subtracted (for
            # a near-round galaxy this is not circ / sqrt(q): the product of two median-unbiased numbers is not)
            bias = np.nanmedian(d[:, :2], axis=0) - truth[:2]
            sig_e = float(np.hypot(_rsd(d[:, 2]), _rsd(d[:, 3])) / np.sqrt(2))
            e_ml = (1 - s["q_ml"]) / (1 + s["q_ml"])
            e_c = float(rice_debias(e_ml, sig_e))
            q_c = (1 - e_c) / (1 + e_c)
            re_circ = s["re_circ"] * np.exp(-bias[0])
            ed = rice_debias(np.hypot(d[:, 2], d[:, 3]), sig_e)                   # the same estimator on every draw
            lmaj = d[:, 0] - 0.5 * np.log((1 - ed) / (1 + ed))
            e_in = float(np.hypot(truth[2], truth[3]))
            b_maj = float(np.nanmedian(lmaj)) - (truth[0] - 0.5 * np.log((1 - e_in) / (1 + e_in)))
            re_major = s["re_circ"] / np.sqrt(q_c) * np.exp(-b_maj)
            k = np.hypot(1, 1.2533 / np.sqrt(len(d)))
            out.update(n=float(np.clip(s["n"] - bias[1], *n_range)) if s["prob"].n_fixed is None else s["n"], q=float(q_c),
                       n_err=float(_rsd(d[:, 1])), q_err=float(2 * sig_e / (1 + e_c) ** 2), sig_e=sig_e,
                       re_err_dex=float(_rsd(lmaj) * k / np.log(10)), re_circ_err_dex=float(_rsd(d[:, 0]) * k / np.log(10)),
                       cal_dex=float(np.log10(re_major / s["re_major"])), cal_circ_dex=float(-bias[0] / np.log(10)), n_sim_used=len(d),
                       status="calibrated")
            if kern is not None:                           # the draws know the correlated noise, the formula above does not
                out["flux_err"] = dict(zip(names, (float(v) for v in np.where(empty, np.nan, _rsd(d[:, 4:])))))
        else:
            out["flags"].append(f"calibration failed ({len(d)} of {n_sim} draws)")
    out.update(re_arcsec=re_major * pixscale, re_circ_arcsec=re_circ * pixscale, seconds=time.time() - t0)
    if out["dchi2_resolved"] < min_dchi2:                      # resolved, but not well enough for a number
        out.update(status="marginal", re_marginal_arcsec=out["re_arcsec"], re_circ_marginal_arcsec=out["re_circ_arcsec"],
                   re_marginal_err_dex=out["re_err_dex"], re_arcsec=np.nan, re_circ_arcsec=np.nan, re_err_dex=np.nan, re_circ_err_dex=np.nan)
    return out


# ------------------------------------------------------------------ SYNTHETIC images and degraded images
def render(shape, x0, y0, re, n, q=1.0, theta=0.0, flux=1.0, psf=None, oversample=5, sub=5, center_sub=61, psf_has_pixel=True):
    """SYNTHETIC: image of a Sersic galaxy (re = half-light semi-major axis in pixels, centre (x0, y0), q, theta from +x toward
    +y), written independently of the fitter's Gaussian mixture.  The exact profile is averaged over sub x sub points on a grid
    `oversample` times finer than the pixels (centre_sub x centre_sub in the 3 x 3 fine cells round the centre: the cusp),
    convolved with the PSF interpolated onto that grid, then point-sampled at pixel centres (psf_has_pixel=True: an
    effective pixel PSF already holds the pixel) or summed over each pixel (False).  No PSF: the profile integrated over
    pixels.  The input PSF is a centred finite odd-sized stamp. Signed sidelobes and interpolation
    ringing are retained. Total flux normalised analytically (light outside the stamp is lost). Checked against GalSim: see
    docs/VALIDATION.md.  Any output is SYNTHETIC."""
    from scipy.special import gamma
    k = int(oversample) | 1
    ny, nx = shape
    b, c, s_ = b_n(n), np.cos(theta), np.sin(theta)
    norm = flux / (2 * np.pi * re * re * q * n * np.exp(b) * b ** (-2 * n) * gamma(2 * n))

    def prof(X, Y):
        u, v = X * c + Y * s_, (-X * s_ + Y * c) / q
        return np.exp(-b * ((np.hypot(u, v) / re) ** (1 / n) - 1))
    off = ((np.arange(sub) + 0.5) / sub - 0.5) / k
    xf = (np.arange(nx * k) - (k - 1) / 2) / k - x0             # fine-cell centres relative to the galaxy, image pixels
    yf = (np.arange(ny * k) - (k - 1) / 2) / k - y0
    G = np.zeros((ny * k, nx * k))
    for dy in off:
        for dx in off:
            G += prof(xf[None, :] + dx, yf[:, None] + dy)
    G /= sub * sub
    jx, jy = int(np.argmin(np.abs(xf))), int(np.argmin(np.abs(yf)))
    o2 = ((np.arange(center_sub) + 0.5) / center_sub - 0.5) / k
    for iy in range(max(jy - 1, 0), min(jy + 2, ny * k)):
        for ix in range(max(jx - 1, 0), min(jx + 2, nx * k)):
            G[iy, ix] = prof(xf[ix] + o2[None, :], yf[iy] + o2[:, None]).mean()
    G *= norm / k ** 2                                          # flux per fine cell
    if psf is None:
        return G.reshape(ny, k, nx, k).sum(axis=(1, 3))
    p = _unit_psf(psf)
    from scipy.signal import fftconvolve
    py, px = p.shape[0] * (k - 1) // 2, p.shape[1] * (k - 1) // 2   # odd stamp times odd k: zero frequency stays central
    # Fourier padding preserves DC. Rectifying the fine grid and normalising again
    # would lower the core, even for strictly positive native Moffat samples.
    ft = sfft.fftshift(sfft.fft2(sfft.ifftshift(p)))
    P = np.real(sfft.fftshift(sfft.ifft2(sfft.ifftshift(np.pad(ft, ((py, py), (px, px)))))))
    C = fftconvolve(G, P, mode="same")
    if psf_has_pixel:
        return C[(k - 1) // 2::k, (k - 1) // 2::k] * k * k        # value of (galaxy * pixel PSF) at the pixel centre
    return C.reshape(ny, k, nx, k).sum(axis=(1, 3))


def moffat_psf(fwhm_pix, beta=3.5, half=None):
    """Unit-sum Moffat stamp, point-sampled (no pixel response), FWHM in pixels."""
    alpha = fwhm_pix / (2 * np.sqrt(2 ** (1 / beta) - 1))
    half = half or int(np.ceil(4 * fwhm_pix))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    m = (1 + (xx * xx + yy * yy) / alpha ** 2) ** (-beta)
    return m / m.sum()


def _box_sum(img, w):
    """Sum of the field over a square of side w pixels centred on each pixel (fractional edges), i.e. integration over a
    larger output pixel before point-sampling."""
    from scipy.ndimage import convolve1d
    j = np.arange(-int(np.ceil(w / 2)), int(np.ceil(w / 2)) + 1)
    t = np.clip(np.minimum(w / 2, j + 0.5) - np.maximum(-w / 2, j - 0.5), 0, None)
    return convolve1d(convolve1d(img, t, axis=0, mode="constant"), t, axis=1, mode="constant")


def degrade(image, var, psf_in, fwhm_out, pixscale_in, pixscale_out, x0, y0, beta=3.5, kernel=None, sigma_out=None, rng=None,
            size_out=None):
    """A sharp image (space telescope, or a ground image of better seeing) as a worse survey would see it: convolved with a
    Moffat of FWHM fwhm_out arcsec (or `kernel`, a unit-sum stamp on the input grid), INTEGRATED over the output pixels,
    sampled on a grid of pixscale_out whose central pixel holds (x0, y0) at its sub-pixel offset, and given white noise up to
    sigma_out per output pixel.  The output PSF is psf_in through the same steps, so it holds the output pixel once.

    image, var      input image and its variance (same units per input pixel; var may be a number); masked pixels must be
                    filled (with a model) before calling, or they leak
    Returns dict(image, ivar, psf, x0, y0, sigma_existing, kernel_fwhm_arcsec).  sigma_existing: the input noise carried
    through (correlated on the kernel's scale, not white); ivar assumes max(sigma_out, sigma_existing).
    The blurred field and the PSF are integrated over the output pixel, not point-sampled."""
    from scipy.ndimage import map_coordinates
    from scipy.signal import fftconvolve
    rng = rng or np.random.default_rng(0)
    img = np.asarray(image, float)
    ratio = pixscale_out / pixscale_in
    K = moffat_psf(fwhm_out / pixscale_in, beta) if kernel is None else _unit_psf(kernel)
    conv = _box_sum(fftconvolve(img, K, mode="same"), ratio)
    nout = size_out or (int(np.floor(min(img.shape) / ratio)) | 1)
    ic = nout // 2
    f = (np.arange(nout) - ic) * ratio
    YY, XX = np.meshgrid(y0 + f, x0 + f, indexing="ij")
    out = map_coordinates(conv, [YY, XX], order=3, mode="constant")
    W = _box_sum(np.pad(K, int(np.ceil(ratio))), ratio)
    s_exist = float(np.sqrt(np.nanmedian(np.broadcast_to(var, img.shape)) * np.sum(W ** 2)))
    s_tot = s_exist if sigma_out is None else max(float(sigma_out), s_exist)
    if sigma_out is not None and sigma_out > s_exist:
        out = out + rng.normal(0, np.sqrt(sigma_out ** 2 - s_exist ** 2), out.shape)
    p = _unit_psf(psf_in)
    H = max(K.shape) // 2 + int(np.ceil(ratio)) + max(p.shape) // 2
    big = np.zeros((2 * H + 1, 2 * H + 1))
    hy, hx = p.shape[0] // 2, p.shape[1] // 2
    big[H - hy:H + hy + 1, H - hx:H + hx + 1] = p
    pc = _box_sum(fftconvolve(big, K, mode="same"), ratio)
    nps = int(np.floor((2 * H + 1) / ratio)) | 1
    g = H + (np.arange(nps) - nps // 2) * ratio
    PY, PX = np.meshgrid(g, g, indexing="ij")
    psf_out = _unit_psf(map_coordinates(pc, [PY, PX], order=3))
    return dict(image=out, ivar=np.full(out.shape, 1 / s_tot ** 2), psf=psf_out, x0=float(ic), y0=float(ic),
                sigma_existing=s_exist, kernel_fwhm_arcsec=float(fwhm_out), SYNTHETIC_noise=sigma_out is not None)


# ------------------------------------------------------------------ real images
def segment_mask(images, ivars, x0, y0, nsig=2.0, smooth=1.5, grow=3, core=5, peak=4.0):
    """Mask of other sources by segmentation of the inverse-variance-weighted stack: smoothed S/N above
    nsig, connected regions; the region holding the brightest smoothed pixel within `core` pixels of (x0, y0) is the target,
    all others that reach `peak` are masked and grown by `grow` pixels.  Returns (other_mask, target_mask).

    Both limits are in units of the noise of the smoothed image: measured (clipped median and MAD), at least that of white
    noise, because the pixels of a resampled image are correlated.  Up to version 0.10.0.dev1 there was no `peak` and the noise
    was taken as white: the mask then removed the highest noise peaks from the sky, the fitted sky sat low and the galaxy came
    out too bright and too large.  SYNTHETIC (200-270 galaxies each), median change of flux and of R_e by the mask, S/N = matched
    filter with the pixel ivar: white noise, 13 % of the sky masked, S/N 50 +4 % and +0.013 dex, S/N 200 +1 % and +0.004;
    pixels with a lag-1 correlation of 0.6, half of the sky masked, S/N 50 +80 % and +0.34 dex, S/N 200 +17 % and +0.09.  Now
    below 0.6 % and 0.001 dex without neighbours.  REAL, from_legacy on 40 COSMOS galaxies of I = 18-22.5, where the catalogue mask does
    most of the work: flux -0.5 % (68 %: -1.5 to -0.1), R_e -0.002 dex against before; agreement with HST unchanged."""
    from scipy import ndimage
    names = _names(images, None)
    ims = _per_band(images, names, "images")
    num = np.zeros_like(ims[0], float)
    den = np.zeros_like(num)
    for im, iv in zip(ims, _per_band(ivars, names, "ivars")):
        if np.shape(im) != num.shape or np.shape(iv) != num.shape:
            raise ValueError("segmentation requires images and inverse variances on the same grid")
        im, iv = floats(im), floats(iv)
        use = np.isfinite(im) & np.isfinite(iv) & (iv > 0)
        num[use] += im[use] * iv[use]
        den[use] += iv[use]
    good = den > 0
    if not good.any():
        return good, good.copy()
    sn = np.where(good, num / np.sqrt(np.where(good, den, 1)), 0.0)
    sn -= np.median(sn[good])
    sm = ndimage.gaussian_filter(sn, smooth)
    v = sm[good]
    for _ in range(10):                                   # level and noise of the smoothed sky
        level, noise = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
        keep = np.abs(v - level) <= 3 * noise
        if not noise > 0 or keep.all():
            break
        v = v[keep]
    sm -= level
    noise = max(noise, 1 / (2 * np.sqrt(np.pi) * smooth))
    lab, n = ndimage.label(sm > nsig * noise)
    iy, ix = int(round(y0)), int(round(x0))
    box = lab[max(0, iy - core):iy + core + 1, max(0, ix - core):ix + core + 1]
    smb = sm[max(0, iy - core):iy + core + 1, max(0, ix - core):ix + core + 1]
    tl = box.ravel()[np.argmax(np.where(box > 0, smb, -np.inf).ravel())] if (box > 0).any() else 0
    top = np.r_[0.0, ndimage.maximum(sm, lab, np.arange(1, n + 1))] if n else np.zeros(1)
    other = (lab > 0) & (lab != tl) & (top[lab] > peak * noise)
    target = (lab == tl) if tl > 0 else np.zeros(lab.shape, bool)
    if grow > 0 and other.any():
        other = ndimage.binary_dilation(other, iterations=grow) & ~target
    return other, target


def catalogue_mask(cat, wcs, shape, ra0, dec0, fwhm_arcsec, pixscale, keep_arcsec=None, k_fwhm=2.0, k_re=3.0, keep_target=2.0):
    """Discs over the other sources of a Tractor table (query.legacy_surveys) inside the image: radius max(k_fwhm FWHM,
    k_re shape_r), doubled for sources with flux S/N > 500, but each disc ends keep_target FWHM short of (ra0, dec0) (at
    least 0.5 FWHM).  Sources within keep_arcsec (default 1 FWHM) of (ra0, dec0) are the target and kept.  Catches
    neighbours that the segmentation joins to the target in deep images."""
    from .imphot import _image_sources
    from .sky import separation
    m = np.zeros(shape, bool)
    if cat is None or not len(cat):
        return m
    c = _image_sources(cat, {"shape_r", "flux_r", "flux_ivar_r"})
    if "type" in c:
        c = c[c["type"] != "DUP"]
    ra, dec = floats(c.ra), floats(c.dec)
    valid = np.isfinite(ra) & (np.abs(dec) <= 90.)
    c = c[valid]
    sep = separation(ra0, dec0, ra[valid], dec[valid])
    c = c[sep > (keep_arcsec if keep_arcsec is not None else fwhm_arcsec)]
    if not len(c):
        return m
    px, py = wcs.world_to_pixel_values(c.ra.to_numpy(float), c.dec.to_numpy(float))
    radii = floats(c.shape_r) if "shape_r" in c else np.zeros(len(c))
    rr = np.maximum(k_fwhm * fwhm_arcsec, k_re * np.where(np.isfinite(radii), radii, 0.)) / pixscale
    if "flux_r" in c and "flux_ivar_r" in c:
        sn = np.abs(floats(c.flux_r)) * np.sqrt(np.clip(floats(c.flux_ivar_r), 0, None))
        rr = np.where(sn > 500, 2 * rr, rr)
    x0, y0 = wcs.world_to_pixel_values(ra0, dec0)                 # a disc stops short of the target's own region
    rr = np.minimum(rr, np.maximum(np.hypot(px - x0, py - y0) - keep_target * fwhm_arcsec / pixscale, 0.5 * fwhm_arcsec / pixscale))
    inside = (px > -rr) & (px < shape[1] + rr) & (py > -rr) & (py < shape[0] + rr)
    for x, y, r in zip(px[inside], py[inside], rr[inside]):
        x0, x1, y0, y1 = max(0, int(x - r - 1)), min(shape[1], int(x + r + 2)), max(0, int(y - r - 1)), min(shape[0], int(y + r + 2))
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m[y0:y1, x0:x1] |= np.hypot(xx - x, yy - y) <= r
    return m


def psf_scale_from_stars(image, ivar, psf, xys, half=10, scales=np.linspace(0.8, 1.25, 46), return_err=False,
                         *, psf_oversample=1, psf_has_pixel=True):
    """Stellar width relative to the PSF model, one result per input (x, y).
    Fit flux, centre and constant sky at each trial width and interpolate the
    minimum of chi2 with the neighbouring two points. Positions and half are
    in detector pixels. Supply the same psf_oversample and psf_has_pixel as
    for Band. Scale the supplied response, including the pixel if present.
    An optical PSF is stretched before detector integration. Supply at least three
    finite positive scales in strictly increasing order. With return_err,
    also return the 1-sigma error from the local curvature of chi2.

    A median above 1 suggests the model is too narrow. A star gets NaN
    for an incomplete or masked stamp, invalid position, boundary minimum
    or unreliable fits in the three-point neighbourhood. Negative peaks
    cannot supply a stellar width. See synthetic controls in the tests.
    """
    sampling = _sampling_factor(psf_oversample)
    if not isinstance(psf_has_pixel, (bool, np.bool_)):
        raise ValueError("psf_has_pixel must be boolean")
    image, ivar = floats(image), floats(ivar)
    if image.ndim != 2 or ivar.shape != image.shape:
        raise ValueError("image and inverse variance must be matched 2-D arrays")
    if isinstance(half, (bool, np.bool_)) or not isinstance(half, (int, np.integer)) or half < 2:
        raise ValueError("half must be an integer of at least 2")
    message = "scales must contain at least three increasing positive finite numbers"
    try:
        grid = list(scales)
    except TypeError as exc:
        raise ValueError(message) from exc
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in grid):
        raise ValueError(message)
    scales = np.asarray(grid, float)
    if len(scales) < 3 or not np.isfinite(scales).all() or scales[0] <= 0 or np.any(np.diff(scales) <= 0):
        raise ValueError(message)
    models = [scale_psf(psf, s) for s in scales]
    out, err = [], []
    for xy in xys:
        out.append(np.nan)
        err.append(np.nan)
        x, y = floats(xy)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ix, iy = int(round(x)), int(round(y))
        sl = (slice(iy - half, iy + half + 1), slice(ix - half, ix + half + 1))
        if (iy - half < 0 or ix - half < 0 or iy + half >= image.shape[0] or ix + half >= image.shape[1]
                or not (np.isfinite(image[sl]) & np.isfinite(ivar[sl]) & (ivar[sl] > 0)).all()):
            continue
        d, iv = image[sl], ivar[sl]
        if np.ptp(d) == 0:
            continue
        c2, valid = [], []
        for p in models:
            band = Band(d, iv, p, psf_oversample=sampling, psf_has_pixel=psf_has_pixel)
            prob = _Problem([band], re_fixed=0., n_fixed=1.0, q_fixed=(1.0, 0.0), e_prior=None)
            r = least_squares(prob.resid, np.array([x - ix + half, y - iy + half]), x_scale="jac", max_nfev=100)
            c2.append(2*r.cost)
            flux = prob.linear(r.x)[1][0]
            valid.append(r.success and np.isfinite(flux) and flux > 0 and np.max(abs(np.rint(r.x)-half)) <= half-2)
        k = int(np.argmin(c2))
        if not 0 < k < len(scales)-1 or not all(valid[k-1:k+2]):
            continue
        # Slopes on each side give the curvature even for irregular spacing.
        left, right = np.diff(scales[k-1:k+2])
        down = (c2[k-1]-c2[k])/left
        up = (c2[k+1]-c2[k])/right
        a = (up+down)/(left+right)
        if not np.isfinite(a) or a <= 0:
            continue
        out[-1] = float(scales[k] + .5*(right-up/a))
        err[-1] = float(1/np.sqrt(a))
    return (np.array(out), np.array(err)) if return_err else np.array(out)


# ------------------------------------------------------------------ the PSF from the image's own stars
def _moffat(xx, yy, x0, y0, fwhm, beta, g1, g2):
    """Elliptical Moffat of unit sum over the plane (pixels); g1, g2 = reduced shear of the isophotes."""
    k = np.sqrt(max(1 - g1 * g1 - g2 * g2, 1e-3))
    u, v = ((1 - g1) * (xx - x0) - g2 * (yy - y0)) / k, (-g2 * (xx - x0) + (1 + g1) * (yy - y0)) / k
    a = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    return (beta - 1) / (np.pi * a * a) * (1 + (u * u + v * v) / a ** 2) ** (-beta)


def star_psf(image, ivar, xys, half=20, stamp_half=31, floor=0.01, min_stars=2, max_dev=0.12, core=True,
             psf_oversample=1):
    """PSF of an image from its own stars: one elliptical Moffat (width, beta, two shears) fitted to all stars (x, y) at
    once, each with its own centre, flux and constant sky.  It is the PSF of the image as delivered: detector pixel,
    stacking and resampling included.  floor: share of each star's peak added to the noise, so that a bright star does not
    decide alone; robust loss.  core: add to the Moffat the round residual that all stars share (real coadd PSFs are not
    Moffats: without it n = 4 galaxies come out 0.03-0.07 dex too large).
    A calibrator needs positive fitted flux and a valid central 5 by 5 at its input and fitted
    positions. Repeated detector pixels count once. When fits in separate stamps converge
    within half a pixel, keep the closest starting position. Use isolated stars.
    Stars within `half` pixels of the edge or with masked cores are left out, and so is, one at
    a time, any object whose own width is more than max_dev from the median width of the others (a galaxy or a blend that
    the catalogue calls a star); two objects that disagree by more than that decide nothing.
    psf_oversample=k evaluates the fitted effective response at k samples per detector pixel. Pass the same
    k and psf_has_pixel=True to the renderer. This assumes that one continuous response describes all the
    stars. Check the measured phases and widths or use independent calibration stars to test this assumption.
    Returns None below min_stars, else dict(psf (unit sum), fwhm_pix (detector pixels), beta, shear, scales
    (width of each star relative to the common one), width_sd, n_stars, n_dropped, psf_oversample,
    psf_has_pixel, star_indices (indices into xys), star_xy (fitted image coordinates, aligned with scales),
    phase_resultant). The last pair is the mean resultant length of the fitted fractional
    pixel coordinates on each axis. Near one means little phase diversity on that axis."""
    k = _sampling_factor(psf_oversample)
    for name, v, lower in (("half", half, 2), ("stamp_half", stamp_half, 1), ("min_stars", min_stars, 1)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < lower:
            raise ValueError(f"{name} must be an integer of at least {lower}")
    for name, v in (("max_dev", max_dev), ("floor", floor)):
        if not isinstance(v, Real) or isinstance(v, bool) or not np.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    yy, xx = np.mgrid[:2 * half + 1, :2 * half + 1]
    image, ivar = floats(image), floats(ivar)
    if image.ndim != 2 or ivar.shape != image.shape:
        raise ValueError("image and inverse variance must be matched 2-D arrays")
    seen = set()
    st, origins, indices = [], [], []
    for index, xy in enumerate(xys):
        x, y = floats(xy)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ix, iy = int(round(x)), int(round(y))
        if (ix, iy) in seen:
            continue
        seen.add((ix, iy))
        if min(ix, iy) < half or ix + half >= image.shape[1] or iy + half >= image.shape[0]:
            continue
        sl = (slice(iy - half, iy + half + 1), slice(ix - half, ix + half + 1))
        d, iv = np.asarray(image[sl], float), np.asarray(ivar[sl], float)
        valid = np.isfinite(d) & np.isfinite(iv) & (iv > 0)
        if (~valid).mean() > 0.02 or not valid[half - 2:half + 3, half - 2:half + 3].all():
            continue
        sky = np.median(d[0, valid[0]]) if valid[0].any() else np.median(d[valid])
        pk = float(d[valid].max() - sky)
        if pk <= 0:
            continue
        w = np.where(valid, 1 / np.sqrt(1 / np.where(valid, iv, 1.0) + (floor * pk) ** 2), 0.0)
        st.append((np.where(valid, d, 0.0), w, x - ix + half, y - iy + half))
        origins.append((ix - half, iy - half))
        indices.append(index)
    if len(st) < min_stars:
        return None

    def one(j, x0, y0, lf, lb, g1, g2, *, flux=False):
        d, w = st[j][:2]
        m = _moffat(xx, yy, x0, y0, np.exp(lf), 1.5 + np.exp(lb), g1, g2).ravel()
        A, b = np.column_stack([m, np.ones(m.size)]) * w.ravel()[:, None], (d * w).ravel()
        c = _lsq(A, b)
        return c[0] if flux else b - A @ c

    def retained(fits):
        valid = []
        for j, fit in enumerate(fits):
            if fit is None or not np.isfinite(fit).all():
                continue
            x, y = fit[:2]
            u, v = round(x), round(y)
            if min(u, v, 2*half-u, 2*half-v) < 2:
                continue
            if not (st[j][1][v-2:v+3, u-2:u+3] > 0).all():
                continue
            f = one(j, *fit, flux=True)
            if not np.isfinite(f) or f <= 0:
                continue
            dist = np.hypot(x-st[j][2], y-st[j][3])
            valid.append((dist, j, x+origins[j][0], y+origins[j][1]))
        found = {}
        for _, j, x, y in sorted(valid):
            if all(np.hypot(x-u, y-v) > .5 for u, v in found.values()):
                found[j] = x, y
        return sorted(found)

    def keep(rows):
        for values in (st, origins, indices, alone):
            values[:] = [values[j] for j in rows]

    initial = len(st)
    fits = []
    alone = []
    for j in range(len(st)):
        q = least_squares(lambda q: one(j, q[1], q[2], q[0], np.log(1.8), 0.0, 0.0), [np.log(3.5), *st[j][2:4]], loss="soft_l1", x_scale="jac")
        alone.append(float(q.x[0]))
        fits.append((*q.x[1:3], q.x[0], np.log(1.8), 0., 0.) if q.success else None)
    rows = retained(fits)
    while len(rows) >= min_stars:
        keep(rows)
        while len(st) > 1:
            dev = [abs(a - np.median(alone[:j] + alone[j + 1:])) for j, a in enumerate(alone)]
            if max(dev) <= max_dev:
                break
            if len(st) <= max(min_stars, 2):
                return None
            worst = int(np.argmax(dev))
            keep([j for j in range(len(st)) if j != worst])
        p0 = np.r_[np.median(alone), np.log(1.8), 0.0, 0.0, np.ravel([a[2:4] for a in st])]
        r = least_squares(lambda p: np.concatenate([one(j, p[4 + 2*j], p[5 + 2*j], *p[:4]) for j in range(len(st))]), p0,
                          loss="soft_l1", x_scale="jac", max_nfev=200)
        if not r.success:
            return None
        lf, lb, g1, g2 = r.x[:4]
        rows = retained([(*pos, *r.x[:4]) for pos in r.x[4:].reshape(-1, 2)])
        if len(rows) < len(st):
            continue
        # Every individual scale contributes to the spatial interpolation. If a fit
        # fails, the common response must also be refitted on the retained stars.
        sc, fits = [], []
        for j, pos in enumerate(r.x[4:].reshape(-1, 2)):
            z = least_squares(lambda q: one(j, q[1], q[2], lf + q[0], lb, g1, g2), [0., *pos], x_scale="jac")
            sc.append(float(np.exp(z.x[0])))
            good = z.success and np.isfinite(sc[-1]) and sc[-1] > 0.
            fits.append((*z.x[1:3], lf+z.x[0], lb, g1, g2) if good else None)
        rows = retained(fits)
        if len(rows) == len(st):
            break
    else:
        return None
    half_grid = k * stamp_half
    Y, X = np.mgrid[-half_grid:half_grid + 1, -half_grid:half_grid + 1] / k
    P = _moffat(X, Y, 0.0, 0.0, np.exp(lf), 1.5 + np.exp(lb), g1, g2)
    if core:                              # what the Moffat misses: round Gaussians of fixed widths, shared by all stars (linear)
        sig = np.exp(lf) * FWHM_TO_SIGMA * np.array([0.45, 0.65, 0.95, 1.4, 2.0, 3.0])
        rows, rhs = [], []
        for j, (d, w, _, _) in enumerate(st):
            x0, y0 = r.x[4 + 2 * j:6 + 2 * j]
            m = _moffat(xx, yy, x0, y0, np.exp(lf), 1.5 + np.exp(lb), g1, g2).ravel()
            c = _lsq(np.column_stack([m, np.ones(m.size)]) * w.ravel()[:, None], (d * w).ravel())
            r2 = ((xx - x0) ** 2 + (yy - y0) ** 2).ravel()
            g = np.exp(-0.5 * r2[:, None] / sig ** 2) / (2 * np.pi * sig ** 2)
            sky = np.zeros((m.size, len(st)))
            sky[:, j] = 1.0
            rows.append(np.column_stack([c[0] * g, sky]) * w.ravel()[:, None])
            rhs.append((d.ravel() - c[0] * m - c[1]) * w.ravel())
        A, b = np.vstack(rows), np.concatenate(rhs)
        ridge = np.zeros((sig.size, A.shape[1]))
        ridge[:, :sig.size] = np.eye(sig.size) / 0.3                             # each Gaussian holds at most a few tenths of the light
        co = np.linalg.lstsq(np.vstack([A, ridge]), np.r_[b, np.zeros(sig.size)], rcond=None)[0][:sig.size]
        R2 = X ** 2 + Y ** 2
        P = np.clip(P + sum(a * np.exp(-0.5 * R2 / q ** 2) / (2 * np.pi * q ** 2) for a, q in zip(co, sig)), 0, None)
    phase = np.abs(np.mean(np.exp(2j * np.pi * r.x[4:].reshape(-1, 2)), axis=0))
    return dict(psf=_unit_psf(P), fwhm_pix=float(np.exp(lf)), beta=float(1.5 + np.exp(lb)), shear=(float(g1), float(g2)),
                psf_oversample=k, psf_has_pixel=True, phase_resultant=tuple(map(float, phase)),
                scales=np.array(sc), width_sd=float(np.std(sc, ddof=1)) if len(sc) > 1 else np.nan, n_stars=len(st),
                n_dropped=initial-len(st), star_indices=np.array(indices),
                star_xy=np.asarray(origins) + r.x[4:].reshape(-1, 2))


def local_psf(calibration, x, y):
    """Optional width interpolation for an effective PSF returned by star_psf.

    Supply the target (x, y) in the same zero-based detector coordinates as star_xy. Fit a
    plane to log(scales) using at least six retained stars more than half a pixel apart. Require the target in
    their convex hull, lower leave-one-out RMS than both a fitted constant and the unscaled
    PSF, and the same sign of the adjustment after leaving out any one star. This tests
    the width interpolation conditional on the common fitted shape. It cannot validate
    spatial changes in the core, ellipticity or wings. Check on independent stars.

    Returns a dict with psf, psf_oversample, psf_has_pixel, fwhm_pix, scale (applied width
    ratio), supported, status, proposed_scale (before the predictive checks), gradient
    (natural log width per detector pixel), loo_range (extrema of omitted-star predictions
    of the target scale), and loo_rms, constant_rms, common_rms (log widths). Unavailable
    diagnostics are None. If unsupported, psf and fwhm_pix retain their common values.
    """
    from scipy.spatial import ConvexHull, QhullError, cKDTree

    p = _unit_psf(calibration["psf"])
    k = _sampling_factor(calibration["psf_oversample"])
    xy, s = floats(calibration["star_xy"]), floats(calibration["scales"])
    fw = floats(calibration["fwhm_pix"])
    pos = np.array([floats(x), floats(y)])
    if pos.shape != (2,) or not np.isfinite(pos).all():
        raise ValueError("Target (x, y) must be finite scalar detector coordinates")
    if (s.ndim != 1 or xy.shape != (s.size, 2) or calibration["n_stars"] != s.size
            or not np.isfinite(xy).all() or not np.isfinite(s).all() or np.any(s <= 0)):
        raise ValueError("Need aligned finite star_xy and positive scales for all n_stars")
    if fw.ndim or not np.isfinite(fw) or fw <= 0 or not calibration["psf_has_pixel"]:
        raise ValueError("Need an effective PSF with positive finite fwhm_pix")
    n = len(s)
    out = dict(psf=p, psf_oversample=k, psf_has_pixel=True, fwhm_pix=float(fw), n_stars=n,
               scale=1., supported=False, status="too_few", proposed_scale=None, gradient=None,
               loo_range=None, loo_rms=None, constant_rms=None, common_rms=None)
    if n < 6:
        return out
    out["status"] = "geometry"
    if cKDTree(xy).query_pairs(.5):
        return out
    centre, extent = xy.mean(axis=0), np.ptp(xy, axis=0).max()
    z = (xy - centre) / extent
    design = np.column_stack([np.ones(n), z])
    u, sv, vt = np.linalg.svd(design, full_matrices=False)
    gap = 1. - np.sum(u*u, axis=1)
    if sv[-1] <= 1.e-6 * sv[0] or gap.min() <= 1.e-8:
        return out
    try:
        edges = ConvexHull(z).equations
    except QhullError:
        return out
    target = (pos - centre) / extent
    if np.any(edges[:, :2] @ target + edges[:, 2] > 1.e-12):
        return dict(out, status="outside")
    log_s = np.log(s)
    inverse = (vt.T / sv) @ u.T
    coef = inverse @ log_s
    at = np.r_[1., target]
    proposal = at @ coef
    # Deleting row i subtracts column i of the pseudoinverse times its PRESS residual.
    residual = (log_s - design @ coef) / gap
    omitted = proposal - (at @ inverse) * residual
    rms = float(np.sqrt(np.mean(residual**2)))
    constant = float(np.std(log_s) * n / (n - 1))
    common = float(np.sqrt(np.mean(log_s**2)))
    lo, hi = float(omitted.min()), float(omitted.max())
    out.update(loo_rms=rms, constant_rms=constant, common_rms=common, gradient=tuple(map(float, coef[1:] / extent)))
    if max(abs(proposal), abs(lo), abs(hi)) > np.log(np.finfo(float).max):
        return dict(out, status="unstable")
    scale = float(np.exp(proposal))
    out.update(proposed_scale=scale, loo_range=(float(np.exp(lo)), float(np.exp(hi))))
    if rms + 1.e-12 >= min(constant, common):
        return dict(out, status="no_gain")
    if min(lo, proposal) <= 1.e-12 and max(hi, proposal) >= -1.e-12:
        return dict(out, status="unstable")
    return dict(out, status="ok", supported=True, scale=scale, fwhm_pix=float(fw)*scale, psf=scale_psf(p, scale))


def psf_stars(cat, wcs, shape, band="r", half=20, mag=(17.5, 21.5), snr_min=100.0, isolation_arcsec=5.0, dmag=3.0,
              *, exclude=None):
    """Pixel positions of isolated PSF stars with usable measurements and full stamps.

    Accept a Tractor table with type, ra, dec, flux and inverse variance in the requested band.
    Require type PSF, magnitude within mag and S/N above snr_min. Any other non-DUP row within
    isolation_arcsec brighter than the star + dmag can veto it, even at subpixel separation.
    Optional exclude=(ra_deg, dec_deg, radius_arcsec) removes candidates within the given
    radius. They still count as possible neighbours when checking isolation.
    """
    from .imphot import _image_sources
    from .sky import separation

    if exclude is not None:
        pos = floats(exclude)
        if pos.shape != (3,) or not np.isfinite(pos).all() or abs(pos[1]) > 90. or pos[2] < 0.:
            raise ValueError("exclude needs finite (ra, dec, radius_arcsec) with valid declination and non-negative radius")
    if cat is None or not len(cat):
        return []
    flux, weight = f"flux_{band}", f"flux_ivar_{band}"
    keys = {"type", "ra", "dec", flux, weight}
    c = _image_sources(cat, keys)
    if not keys <= set(c.columns):
        return []
    kind = c["type"].to_numpy()
    ra, dec = floats(c["ra"]), floats(c["dec"])
    keep = (kind != "DUP") & np.isfinite(ra) & (np.abs(dec) <= 90.)
    kind, ra, dec = kind[keep], ra[keep], dec[keep]
    f, iv = floats(c[flux])[keep], floats(c[weight])[keep]
    valid = (f > 0.) & np.isfinite(f)
    m = np.full(len(f), np.inf)
    m[valid] = 22.5 - 2.5 * np.log10(f[valid])
    ok = valid & (kind == "PSF") & (m > mag[0]) & (m < mag[1]) & np.isfinite(iv) & (iv > 0.)
    ok[ok] &= f[ok] * np.sqrt(iv[ok]) > snr_min
    if exclude is not None:
        ok &= separation(pos[0], pos[1], ra, dec) > pos[2]
    out = []
    for i in np.flatnonzero(ok):
        near = separation(ra[i], dec[i], ra, dec) < isolation_arcsec
        near[i] = False
        if (m[near] < m[i] + dmag).any():
            continue
        x, y = (float(v) for v in wcs.world_to_pixel_values(ra[i], dec[i]))
        if half < x < shape[1] - half - 1 and half < y < shape[0] - half - 1:
            out.append((x, y))
    return out


def psf_from_stars(ra, dec, bands="griz", size_arcsec=120.0, layer="ls-dr10", catalogue=None, min_stars=2, widen_arcsec=240.0,
                   *, exclude_arcsec=None, **kw):
    """star_psf for a Legacy Surveys position: the cutout of size_arcsec around it and the Tractor stars in it; bands that
    find fewer than min_stars are tried once more on widen_arcsec (None disables it). Set exclude_arcsec to omit
    stars this close to (ra, dec) from calibration in both fields. Returns (dict band -> PSF stamp,
    dict band -> dict(n_stars, fwhm_arcsec, width_sd, beta, field_arcsec)); bands with too few stars are absent."""
    from . import imphot, query
    psfs, info = {}, {}
    exclude = None if exclude_arcsec is None else (ra, dec, exclude_arcsec)
    for size in (size_arcsec, widen_arcsec):
        todo = "".join(b for b in bands if b not in psfs)
        if not todo or size is None:
            break
        cat = catalogue if catalogue is not None and size == size_arcsec else query.legacy_surveys(ra, dec, radius=0.71 * size)
        cut = imphot.legacy_cutout(ra, dec, size, todo, layer)
        for i, b in enumerate(cut["bands"]):
            xy = psf_stars(cat, cut["wcs"], cut["image"][i].shape, b, half=kw.get("half", 20), exclude=exclude)
            p = star_psf(cut["image"][i], cut["ivar"][i], xy, min_stars=min_stars, **kw) if len(xy) >= min_stars else None
            if p is not None:
                psfs[b] = p["psf"]
                info[b] = dict(n_stars=p["n_stars"], fwhm_arcsec=p["fwhm_pix"] * cut["pixscale"], width_sd=p["width_sd"],
                               beta=p["beta"], field_arcsec=size, psf_oversample=p["psf_oversample"],
                               psf_has_pixel=True, phase_resultant=p["phase_resultant"])
    return psfs, info


def from_legacy(ra, dec, bands="griz", size_arcsec=None, layer="ls-dr10", catalogue=None, mask_neighbours=True, max_sep=1.5,
                fit_bands=None, psf="stars", psfs=None, sys_floor=SYS_FLOOR, **fit_kw):
    """Fetch Legacy Surveys cutouts (cached), take the PSF from the stars in them, mask Gaia stars, other segments and the
    other Tractor sources (catalogue_mask), and fit fit_sersic with one shape for all bands that have data (or only those in
    fit_bands).  Returns the fit dict plus psf_source, psf_info, the Tractor row of the target (tractor_type,
    tractor_shape_r, tractor_sersic, ...), the bands used, the masked share and the cutout layer.

    catalogue  local Tractor rows for one imaging layer covering the current field. Recompute sep in
             arcsec from ra and dec, including when reusing a cone from another position. Only
             primary detections other than DUP within max_sep can supply the target metadata.
             Missing profile parameters are reported as nan.
    psf      'stars' (default) measures the PSF from stars outside the target's max_sep matching radius.
             Bands without two usable calibration stars at native sampling take the
             viewer's coadd PSF (psf_source 'viewer (too few stars)' if that is every band, else 'stars (viewer: z)' with
             the bands named).  'viewer': always the viewer's.  A flag says when the viewer's r stamp is less than 0.55 of the
             Tractor's psfsize_r wide: then the two are not on one pixel scale and the sizes are wrong.
    psfs     dict band -> PSF stamp to use instead
    psf_oversample  sampling factor for given stamps or the fitted star model. The viewer only supplies a
             native effective PSF. At finer sampling bands without enough stars are omitted with a flag.
             Only explicitly supplied stamps can use psf_has_pixel=False.
    psf_fwhm_err  default: the star-to-star spread of the widths (0.02-0.1); 0.1 as soon as one band uses the viewer's PSF, which is
             right to 2 % in most bands and 14-24 % off in about one in four; 0.03 for given stamps
    The cutout is resampled by the viewer (noise correlated between pixels; ivar does not know): use calibrate=True with
    noise='measured' for errors that know it.
    Real-data floor (sys_floor, by fitted R_e / FWHM; module text): re_sys_dex, and re_err_total_dex = hypot(re_err_dex,
    re_sys_dex).
    size_arcsec default: max(30, 12 Tractor shape_r), at most 120; 120 at once if the galaxy turns out too large for that.
    Galaxies of R_e above 24" come back 'failed': give a larger size_arcsec."""
    from . import imphot, query
    k = _sampling_factor(fit_kw.get("psf_oversample", 1))
    has_pixel = fit_kw.get("psf_has_pixel", True)
    if not isinstance(has_pixel, (bool, np.bool_)):
        raise ValueError("psf_has_pixel must be boolean")
    if not psfs:
        if psf not in ("stars", "viewer"):
            raise ValueError("psf must be 'stars' or 'viewer'")
        if not has_pixel:
            raise ValueError("PSFs from stars or the viewer already include the detector pixel")
        if psf == "viewer" and k != 1:
            raise ValueError("the viewer supplies only a native PSF (psf_oversample=1)")
    if not isinstance(max_sep, Real) or not np.isfinite(max_sep) or max_sep < 0.:
        raise ValueError("max_sep must be a finite non-negative radius in arcsec")
    if catalogue is None:
        cat = query.legacy_surveys(ra, dec, radius=85.0 if psf == "stars" and not psfs else 60.0)
    elif len(catalogue):
        # Re-centre the supplied rows. The user controls the field extent, including
        # any sources outside the cutout whose light may enter a mask or star stamp.
        cat = query.tractor_rows(ra, dec, catalogue, radius=180. * 3600.)
    else:
        cat = catalogue
    row = None
    if cat is not None and len(cat):
        c = cat[cat["type"].astype(str).str.strip() != "DUP"].sort_values("sep")
        if len(c) and float(c["sep"].iloc[0]) <= max_sep:
            row = c.iloc[0]

    def parameter(name):
        v = float(floats([row.get(name, np.nan)])[0]) if row is not None else np.nan
        return v if np.isfinite(v) else np.nan

    rs = parameter("shape_r")
    if not np.isfinite(rs):
        rs = 1.0
    size = size_arcsec or float(np.clip(12 * rs, 30.0, 120.0))
    cut = imphot.legacy_cutout(ra, dec, size, bands, layer)
    want = [b for i, b in enumerate(cut["bands"]) if (cut["ivar"][i] > 0).mean() > 0.5 and (fit_bands is None or b in fit_bands)]
    if not want:                                                     # a band without data (often i) must not decide which PSF the others get
        return dict(status="failed", flags=["no band with data"], layer=cut["layer"])
    psfd, source, info = dict(psfs or {}), "given", {}
    if not psfs and psf == "stars":
        psfd, info = psf_from_stars(ra, dec, "".join(want), layer=layer, catalogue=cat, psf_oversample=k,
                                    exclude_arcsec=max_sep)
        source = "stars"
    lack = [] if psfs else [b for b in want if b not in psfd]
    odd = []
    if lack and k > 1:
        odd.append(f"no oversampled PSF in {''.join(lack)}. Omitted those bands")
        lack = []
    if lack:                                                         # asked for, or too few stars in some band
        source = "viewer" if psf != "stars" else f"stars (viewer: {''.join(lack)})" if len(lack) < len(want) else "viewer (too few stars)"
        got = imphot.legacy_psf(ra, dec, cut["layer"] if cut["layer"] != "ls-dr9-north" else layer, "".join(lack), pixscale=cut["pixscale"])
        psfd.update({b: got[b] for b in lack if b in got})
    if "r" in lack and "r" in psfd and cat is not None and "psfsize_r" in cat and (cat["psfsize_r"] > 0).any():
        w, size_r = psf_fwhm(psfd["r"]) * cut["pixscale"], float(np.median(cat["psfsize_r"][cat["psfsize_r"] > 0]))
        if w < 0.55 * size_r:
            odd = [f"PSF: the viewer's r stamp is {w:.2f} arcsec wide, the Tractor's psfsize_r {size_r:.2f}: wrong pixel scale?"]
    use = [i for i, b in enumerate(cut["bands"]) if b in want and b in psfd]
    if not use:
        return dict(status="failed", flags=["no PSF for any band with data", *odd], layer=cut["layer"])
    ims, ivs = [cut["image"][i] for i in use], [cut["ivar"][i] for i in use]
    x0, y0 = cut["xy"]
    mask = np.zeros(ims[0].shape, bool)
    if mask_neighbours:
        if cat is not None and len(cat) and "ref_cat" not in cat:
            odd.append("No Gaia associations (ref_cat missing). Using only segmentation and catalogue masks")
        sx, sy, srad = imphot.stars_to_mask(cat, ra, dec)
        if len(sx):
            px, py = cut["wcs"].world_to_pixel_values(sx, sy)
            projected = np.isfinite(px) & np.isfinite(py)
            mask |= imphot.disc_mask(mask.shape, px[projected], py[projected], srad[projected] / cut["pixscale"])
        other, _ = segment_mask(ims, ivs, x0, y0)
        fwhm = min(psf_fwhm(psfd[cut["bands"][i]], oversample=k) for i in use) * cut["pixscale"]
        mask |= other | catalogue_mask(cat, cut["wcs"], mask.shape, ra, dec, fwhm, cut["pixscale"])
        yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
        mask &= np.hypot(xx - x0, yy - y0) > fwhm / cut["pixscale"]          # never mask the target's core
    if fit_kw.get("psf_fwhm_err") is None:
        sd = [info[b]["width_sd"] for b in info if b in [cut["bands"][i] for i in use]]
        fit_kw["psf_fwhm_err"] = 0.1 if lack else float(np.clip(np.median(sd), 0.02, 0.1)) if source == "stars" else 0.03
    f = fit_sersic(ims, ivs, [psfd[cut["bands"][i]] for i in use], x0, y0, cut["pixscale"], masks=[mask] * len(use),
                   bands=[cut["bands"][i] for i in use], wcs=cut["wcs"], **fit_kw)
    if f["status"] == "failed" and any("image too small" in x for x in f["flags"]) and size < 120.0 and size_arcsec is None:
        g = from_legacy(ra, dec, bands, 120.0, layer, cat, mask_neighbours, max_sep, fit_bands, psf, psfd, sys_floor, **fit_kw)
        g.update(psf_source=source, psf_info=info, flags=g["flags"] + [s for s in odd if s not in g["flags"]])
        return g
    f["flags"] += odd
    f.update(psf_source=source, psf_info=info, psf_fwhm_err=fit_kw["psf_fwhm_err"], psf_oversample=k, psf_has_pixel=bool(has_pixel),
             bands_used="".join(cut["bands"][i] for i in use), masked_frac=float(mask.mean()), layer=cut["layer"], size_arcsec=size)
    rx = next((f.get(k) for k in ("re_arcsec", "re_marginal_arcsec", "re_upper_arcsec") if np.isfinite(f.get(k, np.nan))), np.nan)
    if np.isfinite(rx) and sys_floor:
        x = rx / min(f["fwhm_arcsec"].values())
        f["re_sys_dex"] = next(v for lim, v in sys_floor if x < lim)
        f["re_err_total_dex"] = float(np.hypot(f.get("re_err_dex", np.nan), f["re_sys_dex"]))
        if x < 0.5:
            f["flags"].append("R_e < 0.5 FWHM: sizes this small scatter 0.10 dex beyond the errors (COSMOS check)")
    if row is not None:
        f.update(tractor_type=str(row["type"]).strip(), tractor_shape_r=parameter("shape_r"), tractor_sersic=parameter("sersic"),
                 tractor_e1=parameter("shape_e1"), tractor_e2=parameter("shape_e2"), tractor_sep=float(row["sep"]))
    return f


# ------------------------------------------------------------------ bulge + disc (UNCHECKED)
def fit_bulge_disc(image, ivar, psf, x0, y0, pixscale, re_b0, re_d0, n_b=4.0, n_d=1.0, fit_sky=True, e_prior=E_PRIOR, max_nfev=600):
    """UNCHECKED: bulge (index n_b) + disc (index n_d) with one centre, each with its own radius and ellipse, fluxes linear
    (a negative component is dropped and the other refitted).  No recovery test was run.  re_b0, re_d0 in arcsec.  Returns BT, fluxes, radii (arcsec), axis ratios, angles, centre, chi2."""
    b = Band(np.where(ivar > 0, image, 0.0), np.where(ivar > 0, ivar, 0.0), psf)

    def lin(p):
        rb, rd = np.exp(p[2]), np.exp(p[3])
        qb, tb = e_to_qtheta(*_soft(p[4], p[5]))
        qd, td = e_to_qtheta(*_soft(p[6], p[7]))
        mb, md = b.render(p[0], p[1], rb, n_b, qb, tb).ravel(), b.render(p[0], p[1], rd, n_d, qd, td).ravel()
        A = np.column_stack([mb, md] + ([np.ones(mb.size)] if fit_sky else [])) * b.sw.ravel()[:, None]
        y = b.data.ravel() * b.sw.ravel()
        c = _lsq(A, y)
        if c[0] < 0 or c[1] < 0:
            keep = ([1] if c[0] < 0 else [0]) + ([2] if fit_sky else [])
            cc = np.linalg.lstsq(A[:, keep], y, rcond=None)[0]
            c = np.zeros(A.shape[1])
            c[keep] = cc
        r = y - A @ c
        return (np.concatenate([r, p[4:8] / e_prior]) if e_prior else r), c
    p0 = np.array([x0, y0, np.log(max(re_b0 / pixscale, 0.5)), np.log(max(re_d0 / pixscale, 1.0)), 0.0, 0.0, 0.2, 0.0])
    lo, hi = np.full(8, -np.inf), np.full(8, np.inf)
    lo[2], hi[2] = np.log(0.3), np.log(max(b.nx, b.ny))
    lo[3], hi[3] = np.log(0.5), np.log(max(b.nx, b.ny))
    r = least_squares(lambda p: lin(p)[0], p0, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev, diff_step=1e-3)
    res, c = lin(r.x)
    qb, tb = e_to_qtheta(*_soft(r.x[4], r.x[5]))
    qd, td = e_to_qtheta(*_soft(r.x[6], r.x[7]))
    tot = c[0] + c[1]
    return dict(UNCHECKED=True, BT=float(c[0] / tot) if tot > 0 else np.nan, flux_bulge=float(c[0]), flux_disc=float(c[1]),
                re_bulge_arcsec=float(np.exp(r.x[2])) * pixscale, re_disc_arcsec=float(np.exp(r.x[3])) * pixscale, q_bulge=float(qb),
                q_disc=float(qd), theta_bulge=float(tb), theta_disc=float(td), x0=float(r.x[0]), y0=float(r.x[1]),
                chi2=float(np.sum(res ** 2)), success=bool(r.success))

"""How much of the brightness difference between hosts is grey, how much is dust, how much is width and intrinsic colour?

One likelihood answers all of it at once, given what the survey could see.  The host enters as a CONTINUOUS variable (or several);
two classes of host are the special case of a 0/1 variable.

    fit          parameters, errors and flags          simulate   SYNTHETIC samples from the fitted model
    bootstrap    errors from resampled hosts           transfer   does the fit of survey A predict survey B?
    decompose    the four parts and their covariance   world      a SYNTHETIC survey with known truth

Model of one supernova whose host has the value h (signs as in standardize: larger mB is fainter, gamma > 0 is fainter with h):
    width             x ~ N(mx0 + mx h, sx^2)
    intrinsic colour  u ~ N(mc0 + mc h, sc^2)
    dust colour       E ~ exponential with mean tau(h) = exp(lt0 + lt h);  dust_shape = 2, 3 ...: gamma law of that shape
    brightness        mB = M + mu + gamma h - alpha x + beta u + R(h) E + N(0, sigma_int^2 + sigma_mu^2),   R(h) = R0 + r h
    observed          (mB, x1, c) = (mB, x, u + E) + noise with the 3 x 3 covariance of that supernova
R is a cost, mag of B per mag of colour: R_V + 1 in a simple dust law.  The logarithms of sx, sc and sigma_int are the parameters
lsx0, lsc0 and lsi0.  Each survey has its own M, mx0 and mc0 (M[name] ...: zero point, mean width, mean colour) and its own selection:
detected with probability Phi[(m_lim - mB - k_c c) / width], then cut to a window in c and in x1.

From a table t of SALT fits (SNANA columns) with host masses:

    t = t[(t.c.abs() < 0.3) & (t.x1.abs() < 3)]                       # the cuts you state below, and no missing values
    d = dict(mB=t.mB, x1=t.x1, c=t.c, cov=lightcurves.salt_covariance(t), mu=sky.COSMO.mu(t.zCMB, t.zHEL),
             sigma_mu=frames.sigma_mu_from_velocity(t.zCMB),
             p_low=1 - measure.prob_above(t.HOST_LOGMASS, t.HOST_LOGMASS_ERR),            # class 1: hosts below 10^10 Msun
             selection=dict(m_lim=18.6, width=0.3, c_window=(-0.3, 0.3), x1_window=(-3, 3)))
    f = popfit.fit(**d)
    f["converged"], f["notes"]                                        # read these first
    f["params"]["gamma"], f["err"]["gamma"]                           # grey step; > 0: hosts of class 1 are fainter
    popfit.decompose(f)["table"]                                      # width, intrinsic colour, dust, grey
    popfit.fit(**d, dust_shape=2)["params"]["gamma"]                  # the change is the systematic error from the dust shape
    popfit.fit(**d, fit_selection=("m_lim", "width"))                 # if the limit is only a guess

m_lim is the mB (zero point of your column) at which the survey keeps half of its supernovae, width the softness of that edge.  For a continuous host give
host=t.HOST_LOGMASS - 10, host_err=t.HOST_LOGMASS_ERR instead of p_low; every slope is then per dex.

Likelihood: p(mB, x1, c | host, distance, errors) / P(selected | host, distance, errors) for every supernova.  The integral over E
is done in closed form, with functions that stay exact far in the tails.  The selected fraction is part of the likelihood, not a
correction afterwards: closed form for a magnitude limit or a colour window alone, usually 24 x 5 nodes of quadrature for both.  A host
class known with probability p_low, or a host value with an error, is averaged over in numerator and denominator.  The gradient is
analytic; 1,000 supernovae take 2 to 5 s of processor time (0.2 s without a magnitude limit), 2,000 about 6 s.

What the data cannot separate:
  * beta against R.  Colour noise and a narrow intrinsic colour (sc below the colour errors) leave beta free, and M with it.  Small
    colour errors help, or fixed={"beta": ...} at several values.
  * the amount of dust against the mean intrinsic colour (lt0 with mc0; lt with mc).  Only the SHAPE of the colour distribution
    tells them apart, so a sample cut at a blue c_window, or one with little dust (tau below about 0.03), says little.
  * without dust, R0 and r mean nothing.
Such parameters come back as nan (at_bound), or with a large error and a name in weak, correlated and notes.  Read notes.

Tested on SYNTHETIC data (tests/test_popfit.py; docs/VALIDATION.md has the table):
  * ln density against direct integration: 1e-12.  ln of the selected fraction: 1e-6 in the median, 1e-4 for nine rows in ten, at worst
    0.02 (colour errors above 0.07 and costly dust).  A finer rule moved no parameter by more than 0.005 of its error.
  * 1,380 fits of 1,000 supernovae with and without grey step and host-dependent dust, near and deep, class and continuous host, one
    survey and two: all converged; no parameter off by more than 0.2 of its error on average; gamma inside 1 (1.96) quoted errors in
    68 % (95 %), r in 68 % (96 %).  Typical errors: gamma 0.015 mag, R0 0.15, r 0.23, tau0 0.011, beta 0.25.  160 samples of 6,000:
    gamma off by 0.0004 +- 0.0005, alpha by 0.0003 +- 0.0002.
  * two surveys that differ by 0.7 in mean x1, 0.04 in mean colour, in depth and in host mix, 1,300 supernovae together: gamma -0.002 +-
    0.001 (0.000 +- 0.001 with 6,000), mx right; with one mean for both (per_group=("M",)) mx came out as 0.92 for 0.60.
  * dust that costs 3.9 in one class and 2.8 in the other, no grey step: gamma 0.000 +- 0.002, where standardize.fit_tripp finds a
    step of 0.062 +- 0.002.  fit_tripp is right that the residuals differ; it cannot say that dust does it.
  * m_lim wrong by 0.2 mag, or a logistic selection: gamma moves by 0.001 +- 0.001 on average, tau0 by up to 0.011.
    The limit left out: gamma still right, but tau0 0.025 too small.

Limits:
  * the assumed shape of the dust distribution is the main systematic.  True shape 2 fitted as 1, with the dust difference above: gamma
    +0.017 +- 0.002, beta +0.3, tau0 -0.026 (true shape 0.7: gamma -0.006 +- 0.002); fitted with dust_shape=2: gamma -0.003 +- 0.003.
    1,000 supernovae seldom tell the shapes apart: nll differs by 1, and the true shape wins in 65 to 80 % of the samples.  So fit both
    and quote the change of gamma.  Without a dust difference gamma stays right.
  * almost no dust: gamma trades with the dust terms, and its error is too small.  300 supernovae without dust: 1.96 err holds the true
    gamma in 80 % of the converged fits, with the bootstrap in 87 %, with depends=("width", "colour", "brightness") in 94 %.  The total of
    decompose stays right.  notes says when this applies.
  * small samples and little dust: with 150 supernovae a third of the fits flag a weak parameter and gamma scatters by 0.06 to 0.07,
    with long tails, though the errors still cover (66 % and 94 %, 200 samples).  With a mean dust colour of 0.03 and 300 supernovae
    the 1.96 err interval of R0 holds the truth in 88 %, of gamma in 92 %: use bootstrap there (97 % and 96 %).  Elsewhere the
    bootstrap adds little, and its err, with the factor 1.10, is on the safe side (about 80 % and 97 %).
  * many small surveys: every survey takes three parameters of its own.  80 surveys of 10: gamma 0.000 +- 0.003 off, but sx 6 % and
    sigma_int 20 % too small and beta 0.8 too low; 40 surveys of 20: 3 %, 9 % and 0.06.  Put small surveys under one name.
  * the change with the host is linear in h (ln tau for the amount).  A step at log M = 10 fitted as a line gives 0.036 to 0.038
    instead of 0.050 for the grey part between the class means, and 0.064 to 0.067 instead of 0.090 for the width part.  nll shows it:
    in all 220 samples of 1,000 it was worse than for the class fit, by 11 (grey step alone, magnitude limit) to 25 (dust differs too,
    no limit) on average.  A line fitted as a step: 0.045 for 0.041, and nll 12 to 17 worse.  Fit both and compare nll before you quote a part.
  * errors of the host variable flatten the slopes unless host_err is given (0.3 dex in log M: by 14 %; with host_err 3 % remain).
    With several host variables they also hand the effect of a noisy one to a precise one that follows it: give host_err for all.
  * the errors of a supernova are taken as given.  Where they grow steeply with magnitude, a missed supernova would have had larger ones:
    mx0 came out 0.05 too high and mc0 0.005 too low, the changes with the host stayed right.
  * one alpha for all widths and Gaussian widths.  A bend of 0.08 at x1 = 0 and an x1 distribution with two peaks 1.5 apart moved
    gamma by 0.001 +- 0.002.
  * errors shared by many supernovae (calibration, a wrong cosmology) are not in the model.
"""
from __future__ import annotations

from copy import copy
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erfcx, gammaln, log_ndtr, roots_legendre

from .eiv import _inv3, _log_window, check_covariance
from .samples import floats, host_key, row_labels
from .standardize import FACTOR

PLAIN = {"lsx0": "sx", "lsc0": "sc", "lt0": "tau0", "lsi0": "sigma_int", "lw": "width"}       # logarithms and their plain values
HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)
SELECTION = dict(m_lim=np.inf, width=0.0, k_c=0.0, c_window=None, x1_window=None)
INPUTS = ("mB", "x1", "c", "cov", "mu", "sigma_mu", "host", "host_err", "p_low", "groups")

# One row per local quantity: its value at host = 0, its slope with the host, and the word in depends= that frees the slope.
# _BASE: lowest and highest value allowed, a typical error for 1,000 supernovae (it scales the search), and the error above which
# the value says nothing (flag "weak").
_LOCAL = (("M", "gamma", "brightness"), ("alpha", None, None), ("beta", None, None), ("mx0", "mx", "width"), ("lsx0", "lsx", "width_scatter"),
          ("mc0", "mc", "colour"), ("lsc0", None, None), ("lt0", "lt", "dust"), ("R0", "r", "dust_cost"), ("lsi0", "lsi", "scatter"))
_BASE = {"M": (-30.0, -10.0, 0.02, 0.2), "alpha": (-1.0, 1.0, 0.007, 0.1), "beta": (-5.0, 12.0, 0.25, 1.5), "mx0": (-6.0, 6.0, 0.05, 1.0),
         "lsx0": (np.log(0.02), np.log(8.0), 0.03, 0.7), "mc0": (-0.6, 0.6, 0.005, 0.05), "lsc0": (np.log(0.003), np.log(0.6), 0.07, 0.7),
         "lt0": (np.log(0.003), np.log(1.5), 0.07, 0.7), "R0": (-5.0, 15.0, 0.2, 1.5), "lsi0": (np.log(0.003), np.log(1.5), 0.07, 0.7),
         "m_lim": (-np.inf, np.inf, 0.05, 0.5), "lw": (np.log(0.01), np.log(3.0), 0.15, 1.0)}
_SLOPE = {"gamma": (2.0, 0.02, 0.1), "mx": (6.0, 0.05, 1.0), "lsx": (3.0, 0.04, 0.7), "mc": (0.5, 0.006, 0.05), "lt": (4.0, 0.09, 0.7),
          "r": (12.0, 0.2, 1.5), "lsi": (3.0, 0.09, 0.7)}        # half range, typical error, weak: all per standard deviation of the host variable
DEPENDS = ("width", "colour", "dust", "dust_cost", "brightness")
PER_GROUP = ("M", "mx0", "mc0")               # what every survey has for itself: with one mean for all, a difference between surveys passes for one between hosts


# ------------------------------------------------------------------ functions that stay exact far in the tails
def _log_mills(t):
    """ln[Phi(t) / phi(t)]."""
    n = t < 0
    out = np.empty_like(t)
    out[n] = np.log(erfcx(-t[n] / np.sqrt(2))) + 0.5 * np.log(np.pi / 2)
    out[~n] = log_ndtr(t[~n]) + 0.5 * t[~n] ** 2 + HALF_LOG_2PI
    return out


def _t_plus_rho(t, log_mills):
    """t + phi(t)/Phi(t), the mean of a unit normal around t that is cut at zero.  Series where the two terms cancel."""
    out = t + np.exp(-log_mills)
    far = t < -30
    x = -t[far]
    out[far] = 1 / x - 2 / x ** 3 + 10 / x ** 5 - 74 / x ** 7
    return out


def _ratios(t, log_mills, n):
    """I_j / I_(j-1) for j = 1 ... n, with I_j the integral of s^j exp(-s^2/2 + t s) over s > 0 and I_0 = exp(log_mills)."""
    out = [_t_plus_rho(t, log_mills)]
    for j in range(1, n):
        out.append(t + j / out[-1])                               # I_(j+1) = t I_j + j I_(j-1)
    far = t < -4
    if n > 1 and far.any():                                       # where that recursion loses digits it runs downwards
        q = t[far]
        r = 0.5 * (q + np.sqrt(q * q + 160))
        for j in range(40, 0, -1):
            r = j / (r - q)
            if j <= n:
                out[j - 1][far] = r
    return out


def _log_cdf(L, S2, k, shape=1):
    """ln P(S Z + k e < L) for Z ~ N(0, 1), e ~ Gamma(shape, 1), any sign of k, and its derivatives with respect to L, S^2 and k.

    shape 1, k > 0:  P = Phi(q) - phi(q) mills(t),   q = L/S, t = q - S/k;    k < 0:  P = Phi(q) + phi(q) mills(-t).
    Each step in shape takes k times the density of the sum at L from P.
    """
    S = np.sqrt(S2)
    neg = k < 0
    a = np.maximum(np.abs(k), 1e-6 * S)                         # avoids 0/0
    q = L / S
    t = np.where(neg, -q, q) - S / a
    lq, lt = log_ndtr(q), _log_mills(t)
    lphi = -0.5 * q ** 2 - HALF_LOG_2PI
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lp = np.where(neg, np.logaddexp(lq, lphi + lt), lq + np.log(-np.expm1(np.minimum(lt - _log_mills(q), -1e-300))))
        before, dens, rho = lphi - np.log(S), lphi + lt - np.log(a), _ratios(t, lt, shape)       # ln density of the sum at L, for shape 0 and 1
        for j in range(1, shape):
            before, dens = dens, dens + np.log(S / a * rho[j - 1] / j)
            step = np.log(a) + dens - lp
            lp = lp + np.where(neg, np.logaddexp(0, step), np.log(-np.expm1(np.minimum(step, -1e-300))))
    dL = np.exp(dens - lp)
    dS2 = 0.5 * (np.exp(before - lp) - dL) / np.where(neg, -a, a)
    return lp, dL, dS2, -dL * S / a * rho[-1]                     # the last factor: mean of e among sums equal to L


@lru_cache(maxsize=32)
def _cut_normal_rule(n):
    """Gauss rules for the weight exp(-s^2/2 + a s) on s > 0, on a grid of a: nodes and log weights (sum 1)."""
    a = np.arange(-40.0, 12.01, 0.25)
    x, w = np.polynomial.legendre.leggauss(160)
    lo = np.maximum(0.0, a - 9.0)
    hi = np.where(a > 0, a + 9.0, a + np.sqrt(a ** 2 + 90.0))
    s = lo[:, None] + (hi - lo)[:, None] * (x + 1) / 2
    lw = -0.5 * s ** 2 + a[:, None] * s
    w = w * np.exp(lw - lw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    al, be, p0, p1 = np.zeros((len(a), n)), np.zeros((len(a), n)), np.zeros_like(s), np.ones_like(s)
    for j in range(n):                                            # Stieltjes: three-term recursion of the orthonormal polynomials
        al[:, j] = (w * p1 * p1 * s).sum(1)
        r = (s - al[:, j, None]) * p1 - (be[:, j - 1, None] * p0 if j else 0.0)
        be[:, j] = np.sqrt((w * r * r).sum(1))
        p0, p1 = p1, r / be[:, j, None]
    J = np.zeros((len(a), n, n))
    i = np.arange(n)
    J[:, i, i] = al
    J[:, i[:-1], i[1:]] = J[:, i[1:], i[:-1]] = be[:, :-1]
    v, U = np.linalg.eigh(J)
    return a, v, np.log(U[:, 0, :] ** 2)


def _cut_normal(a, n):
    """Nodes and log weights of the rule above at any a (last axis: nodes)."""
    g, v, lw = _cut_normal_rule(n)
    b = np.clip(a, g[0], g[-1])
    i = np.clip(((b - g[0]) / 0.25).astype(int) - 1, 0, len(g) - 4)
    f = (b - g[i]) / 0.25
    c = np.stack([-(f - 1) * (f - 2) * (f - 3) / 6, f * (f - 2) * (f - 3) / 2, -f * (f - 1) * (f - 3) / 2, f * (f - 1) * (f - 2) / 6], -1)
    j = i[..., None] + np.arange(4)
    s = np.einsum("...k,...kn->...n", c, v[j])
    s = np.where((a < g[0])[..., None], s * (g[0] / np.minimum(a, g[0]))[..., None], s + np.maximum(a - g[-1], 0)[..., None])
    return s, np.einsum("...k,...kn->...n", c, lw[j])


# ------------------------------------------------------------------ density and selected fraction of one row
# Both return (ln value, D) with D (11, rows) the derivatives with respect to the three means at E = 0, the six elements
# V11 V12 V13 V22 V23 V33 of the covariance, R and ln tau.  _chain turns D into derivatives of the ten local quantities.
def _log_density(r, V, R, lt, shape=1):
    """ln of int_0^inf dE p(E) N(r - E (R, 0, 1); 0, V), r = observed minus mean at E = 0, p(E) the gamma law of mean tau."""
    det, _, (c11, c12, c13, c22, c23, c33) = _inv3(*V)
    P11, P12, P13, P22, P23, P33 = c11 / det, c12 / det, c13 / det, c22 / det, c23 / det, c33 / det
    u1, u2, u3 = P11 * r[0] + P12 * r[1] + P13 * r[2], P12 * r[0] + P22 * r[1] + P23 * r[2], P13 * r[0] + P23 * r[1] + P33 * r[2]
    w1, w2, w3 = R * P11 + P13, R * P12 + P23, R * P13 + P33
    A, B, lam = R * w1 + w3, R * u1 + u3, shape * np.exp(-lt)
    s = np.sqrt(A)
    t = (B - lam) / s
    lm = _log_mills(t)
    rho = _ratios(t, lm, shape + 1)
    lf = shape * np.log(lam / s) - 3 * HALF_LOG_2PI - 0.5 * np.log(det) - 0.5 * (r[0] * u1 + r[1] * u2 + r[2] * u3) + lm
    for j in range(1, shape):
        lf = lf + np.log(rho[j - 1] / j)
    E1, E2 = rho[-2] / s, rho[-2] * rho[-1] / A                   # mean and mean square of E given the data
    D = np.array([u1 - E1 * w1, u2 - E1 * w2, u3 - E1 * w3,
                  0.5 * (u1 * u1 - 2 * E1 * u1 * w1 + E2 * w1 * w1 - P11), u1 * u2 - E1 * (u1 * w2 + w1 * u2) + E2 * w1 * w2 - P12,
                  u1 * u3 - E1 * (u1 * w3 + w1 * u3) + E2 * w1 * w3 - P13, 0.5 * (u2 * u2 - 2 * E1 * u2 * w2 + E2 * w2 * w2 - P22),
                  u2 * u3 - E1 * (u2 * w3 + w2 * u3) + E2 * w2 * w3 - P23, 0.5 * (u3 * u3 - 2 * E1 * u3 * w3 + E2 * w3 * w3 - P33),
                  E1 * u1 - E2 * w1, lam * E1 - shape])
    return lf, D


def _magnitude_only(A, kc, w2, shape, m, V, R, tau):
    """Selected fraction with a magnitude limit alone, closed form.  A = m_lim - mu."""
    L, S2 = A - m[0] - kc * m[2], w2 + V[0] + 2 * kc * V[2] + kc ** 2 * V[5]
    e = tau / shape
    lp, dL, dS, dk = _log_cdf(L, S2, (R + kc) * e, shape)
    z = np.zeros_like(L)
    return lp, np.array([-dL, z, -kc * dL, dS, z, 2 * kc * dS, z, z, kc ** 2 * dS, e * dk, (R + kc) * e * dk])


def _colour_only(lo, hi, shape, m, V, tau):
    """Use the survival function on the red side, where both CDFs can round to one.
    Reflecting the colour also puts the open end of a one-sided cut at minus infinity."""
    sign = np.where((lo >= m[2]) | np.isposinf(hi), -1., 1.)
    upper = np.where(sign > 0, hi - m[2], m[2] - lo)
    lower = np.where(sign > 0, lo - m[2], m[2] - hi)
    e = sign * tau / shape
    a, aL, aS, ak = _log_cdf(upper, V[5], e, shape)
    finite = np.isfinite(lower)
    b, bL, bS, bk = _log_cdf(np.where(finite, lower, 0.), V[5], e, shape)
    delta = np.where(finite, np.minimum(b - a, -1e-15), -np.inf)
    gap = -np.expm1(delta)
    up, dn = 1 / gap, np.exp(delta) / gap
    D = np.zeros((11, len(a)))
    D[2], D[8], D[10] = -sign * (up * aL - dn * bL), up * aS - dn * bS, e * (up * ak - dn * bk)
    return a + np.log(gap), D


_legendre = lru_cache(maxsize=64)(roots_legendre)


def _both(A, kc, w2, lo, hi, shape, m, V, R, tau, n_c=24, n_e=5):
    """Selected fraction with a magnitude limit and a colour window: Gauss-Legendre in the observed colour, and the Gauss
    rule of the cut normal for the dust colour at that observed colour.  All terms are positive, so small fractions keep
    their relative precision."""
    t = np.sqrt(V[5])
    a0, b0 = np.maximum(lo, m[2] - 7 * t), np.minimum(hi, m[2] + 7 * t + 25 * tau)
    empty = b0 <= a0
    # A cut entirely in a tail still needs a finite interval for quadrature.
    a0 = np.where(empty & (hi <= m[2]), np.maximum(lo, hi - 7 * t), a0)
    b0 = np.where(empty & (lo >= m[2]), np.minimum(hi, lo + 7 * t + 25 * tau), b0)
    # The blue edge of the distribution has width t, even for a long red dust tail.
    # Near an endpoint Gauss-Legendre node spacing scales as the span divided by n^2.
    span = np.max((b0 - a0) / t)
    x, w = _legendre(max(n_c, int(np.ceil(8 * np.sqrt(min(576., span))))))
    c = a0[:, None] + (b0 - a0)[:, None] * (x + 1) / 2
    b, z = V[2] / V[5], (c - m[2][:, None]) / t[:, None]
    S2 = w2 + V[0] - V[2] * b
    S = np.sqrt(S2)
    lam = shape / tau
    a = z - (t * lam)[:, None]
    # At fixed observed colour, a change t in E moves the argument of Phi by (b - R) t / S.
    # Resolve that transition for sharp limits and the s**(shape - 1) factor for gamma dust.
    sharp = np.max(np.abs(R - b) * t / S)
    n_e = max(n_e, int(np.ceil(min(32., shape + 4 * sharp))))
    s, lw = _cut_normal(a, n_e)
    if shape > 1:
        lw = lw + (shape - 1) * np.log(s)
    E = t[:, None, None] * s
    d = (c - m[2][:, None])[..., None] - E
    Q = ((A - m[0])[:, None, None] - kc[:, None, None] * c[..., None] - b[:, None, None] * d - R[:, None, None] * E) / S[:, None, None]
    lq = log_ndtr(Q)
    l = lw + lq + ((np.log((b0 - a0) / 2 * lam) + (shape - 1) * np.log(lam * t) - gammaln(shape))[:, None] - 0.5 * z ** 2 - HALF_LOG_2PI + _log_mills(a) + np.log(w))[..., None]
    top = l.max((1, 2))
    p = np.exp(l - top[:, None, None])
    tot = p.sum((1, 2))
    p /= tot[:, None, None]
    h = p * np.exp(-0.5 * Q * Q - HALF_LOG_2PI - lq)
    r1, rE, rQ, rd = h.sum((1, 2)), (h * E).sum((1, 2)), (h * Q).sum((1, 2)), (h * d).sum((1, 2))
    pd_ = p * d
    d1, d2, e1 = pd_.sum((1, 2)), (pd_ * d).sum((1, 2)), (p * E).sum((1, 2))
    z = np.zeros_like(t)
    v = V[5]
    return top + np.log(tot), np.array([-r1 / S, z, d1 / v + b * r1 / S, -0.5 * rQ / S2, z, b * rQ / S2 - rd / (v * S), z, z,
                                        0.5 * (d2 / v - 1) / v + b * rd / (v * S) - 0.5 * b * b * rQ / S2, -rE / S, e1 * lam - shape])


def _inside_width(inner, lo, hi, m, V, R, tau, n_x=10):
    """Selected fraction with an x1 window on top of the selection inner(k, m, V, R, tau): Gauss-Legendre in the observed x1,
    with the means and covariance of brightness and colour given x1."""
    t = np.sqrt(V[3])
    a0, b0 = np.maximum(lo, m[1] - 7 * t), np.minimum(hi, m[1] + 7 * t)
    empty = b0 <= a0
    a0 = np.where(empty & (hi <= m[1]), np.maximum(lo, hi - 7 * t), a0)[:, None]
    b0 = np.where(empty & (lo >= m[1]), np.minimum(hi, lo + 7 * t), b0)[:, None]
    # Ten nodes across fourteen sigma miss 2.6% of even an untruncated normal.
    n_x = max(n_x, int(np.ceil(1.6 * min(14., np.max((b0 - a0)[:, 0] / t)))))
    x, w = _legendre(n_x)
    d = a0 + (b0 - a0) * (x + 1) / 2 - m[1][:, None]
    v, b1, b3 = V[3], V[1] / V[3], V[4] / V[3]
    k = np.repeat(np.arange(len(t)), n_x)
    dr = d.ravel()
    lp, G = inner(k, np.array([m[0][k] + b1[k] * dr, m[1][k], m[2][k] + b3[k] * dr]),
                  np.array([(V[0] - b1 * b1 * v)[k], 0 * dr, (V[2] - b1 * b3 * v)[k], v[k], 0 * dr, (V[5] - b3 * b3 * v)[k]]), R[k], tau[k])
    l = lp.reshape(d.shape) - 0.5 * d * d / v[:, None] - 0.5 * np.log(v)[:, None] - HALF_LOG_2PI + np.log(w * (b0 - a0) / 2)
    top = l.max(1)
    p = np.exp(l - top[:, None])
    tot = p.sum(1)
    p /= tot[:, None]
    G = G.reshape(11, *d.shape)
    g = (G * p).sum(2)
    d1, d2, s1, s3 = (p * d).sum(1), (p * d * d).sum(1), (p * d * G[0]).sum(1), (p * d * G[2]).sum(1)
    h1, h3 = s1 - 2 * b1 * v * g[3] - b3 * v * g[5], s3 - b1 * v * g[5] - 2 * b3 * v * g[8]           # derivatives with respect to b1 and b3
    return top + np.log(tot), np.array([g[0], d1 / v - b1 * g[0] - b3 * g[2], g[2], g[3], h1 / v, g[5],
                                        0.5 * (d2 / v - 1) / v - b1 * b1 * g[3] - b1 * b3 * g[5] - b3 * b3 * g[8] - (b1 * h1 + b3 * h3) / v, h3 / v, g[8], g[9], g[10]])


def _log_selected(D, m, V, R, lt, shape=1):
    """ln of the fraction of supernovae like this row (same distance, host and errors) that the survey keeps, and derivatives.

    An x1 window extending at least 2.5 observed standard deviations either side of the survey mean enters as a factor
    computed without the colour window. A tighter or one-sided window is integrated together with it."""
    lp, G, tau = np.zeros(D.N), np.zeros((11, D.N)), np.exp(lt)
    mag = lambda k: lambda i, *a: _magnitude_only(D.A[k][i], D.kc[k][i], D.w2[k][i], shape, *a)                                     # noqa: E731
    col = lambda k: lambda i, m, V, R, tau: _colour_only(D.clo[k][i], D.chi[k][i], shape, m, V, tau)                                # noqa: E731
    two = lambda k, **n: lambda i, *a: _both(D.A[k][i], D.kc[k][i], D.w2[k][i], D.clo[k][i], D.chi[k][i], shape, *a, **n)           # noqa: E731

    def put(where, inner, add=False, back=False, x=False, **n):
        rows = np.flatnonzero(where)
        block = 50 if x and inner is two else 600                 # the joint rule adds an axis of width nodes
        for q in range(0, len(rows), block):
            k = rows[q:q + block]
            a = m[:, k], V[:, k], R[k], tau[k]
            l, g = _inside_width(inner(k, **n), D.xlo[k], D.xhi[k], *a) if x else inner(k)(slice(None), *a)
            sign = -1 if back else 1
            lp[k], G[:, k] = (lp[k] + sign * l, G[:, k] + sign * g) if add else (l, g)
    plain = ~D.has_x | ~D.tight
    put(D.has_mag, mag)
    dim = D.has_mag & (lp < -1e-9)                                # for the brighter rows the magnitude limit does not matter
    put(D.has_x & dim & ~D.has_c, mag, x=True)
    put(D.has_x & D.tight & D.has_c & ~dim, col, x=True)
    put(D.has_x & D.tight & D.has_c & dim, two, x=True, n_c=16, n_e=5)
    put(D.has_c & plain & ~dim, col)
    put(D.has_c & plain & dim, two)
    wide = D.has_x & plain & D.has_c
    put(wide & dim, mag, add=True, x=True)
    put(wide & dim, mag, add=True, back=True)
    k = np.flatnonzero(D.has_x & ~dim & (plain | ~D.has_c))
    if len(k):
        t = np.sqrt(V[3, k])
        a, b = (D.xlo[k] - m[1, k]) / t, (D.xhi[k] - m[1, k]) / t
        l = _log_window(a, b)
        pa, pb = np.exp(-0.5 * a * a - HALF_LOG_2PI - l), np.exp(-0.5 * b * b - HALF_LOG_2PI - l)
        lp[k] += l
        G[1, k] += (pa - pb) / t
        G[6, k] += 0.5 * (np.where(np.isfinite(a), a, 0) * pa - np.where(np.isfinite(b), b, 0) * pb) / V[3, k]
    return lp, G


# ------------------------------------------------------------------ data, parameters, likelihood
def _true_host(x, noise, sample, mean_noise):
    """Mean and covariance of the true host values given the measured x (n, q) with covariance noise, for a normal population
    whose observed values are sample.  Every variable helps: with one known well, a noisy one that follows it is known better."""
    sd = sample.std(0)
    sd = np.where(sd > 0, sd, 1.0)                                # a variable that is constant in this survey stays as it is
    S, N, ss = np.cov((sample / sd).T, bias=True).reshape(len(sd), -1), mean_noise / np.outer(sd, sd), np.outer(sd, sd)
    v, U = np.linalg.eigh(S)
    v = np.where(v > 1e-9, v, 0.0)
    half, back = (U * np.sqrt(v)) @ U.T, (U * np.where(v > 0, 1 / np.sqrt(np.where(v > 0, v, 1)), 0)) @ U.T
    w, W = np.linalg.eigh(back @ N @ back)                        # observed = true + noise; the true part keeps at least 5 % of the variance
    T = half @ (W * np.clip(1 - w, 0.05, None)) @ W.T @ half
    G = T @ np.linalg.pinv(T + noise / ss, hermitian=True)
    mean = sample.mean(0)
    P = T - G @ T
    return mean + np.einsum("nij,nj->ni", G, (x - mean) / sd) * sd, 0.5 * (P + P.transpose(0, 2, 1)) * ss


def _clusters(cluster, n):
    if cluster is None:
        return np.arange(n)
    hosts, index = np.unique(host_key(cluster, n), return_inverse=True)
    if len(hosts) < 2:
        raise ValueError("clustered errors need at least two independent host galaxies")
    return index


def _window(name, value):
    if value is None:
        return None
    limits = floats(value)
    if limits.shape != (2,) or not limits[0] < limits[1]:
        raise ValueError(f"{name} must have two increasing limits")
    return tuple(limits)


class _Data:
    """Supernovae, their rows (one per host node) and the survey selection."""

    def __init__(self, mB, x1, c, cov, mu, sigma_mu=0.0, host=None, host_err=None, p_low=None, groups=None, selection=None,
                 host_prior="normal", n_host=3, check=True):
        self.y = np.array([floats(a) for a in (mB, x1, c)])
        if self.y.ndim != 2 or not self.y.shape[1]:
            raise ValueError("mB, x1 and c must be nonempty one-dimensional columns of equal length")
        self.n = n = self.y.shape[1]
        self.mu = np.broadcast_to(floats(mu), (n,)).copy()
        sigma_mu = np.broadcast_to(floats(sigma_mu), (n,))
        if (sigma_mu < 0).any():
            raise ValueError("sigma_mu must be nonnegative")
        self.v = sigma_mu ** 2
        self.cov = floats(cov)
        if self.cov.shape != (n, 3, 3):
            raise ValueError(f"cov must have shape ({n}, 3, 3) in (mB, x1, c) order")
        check_covariance(self.cov)
        self.C = np.array([self.cov[:, i, j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))])
        self.g = np.zeros(n, int).astype(str) if groups is None else row_labels(groups, n, "groups").astype(str)
        self.groups = sorted(set(self.g.tolist()))
        if host is not None and p_low is not None:
            raise ValueError("give host or p_low, not both; for a class you are sure of, pass a 0/1 column in host")
        if host is None and host_err is not None:
            raise ValueError("host_err needs host; for a class include the uncertainty in p_low")
        bad = ~(np.isfinite(self.y).all(0) & np.isfinite(self.mu) & np.isfinite(self.v))
        if host is not None:
            if np.ndim(host) not in (1, 2) or len(host) != n or np.size(host) == 0:
                raise ValueError(f"host must have shape ({n},) or ({n}, q)")
            host = floats(host).reshape(n, -1)
            e = floats(0.0 if host_err is None else host_err)
            host_err = np.broadcast_to(e[:, None] if e.shape == (n,) else e, host.shape).copy()
            if (host_err < 0).any():
                raise ValueError("host_err must be nonnegative")
            bad |= ~(np.isfinite(host).all(1) & np.isfinite(host_err).all(1))
        if p_low is not None:
            p_low = np.broadcast_to(floats(p_low), (n,)).copy()
            bad |= ~((p_low >= 0) & (p_low <= 1))
        if bad.any():
            raise ValueError(f"{int(bad.sum())} rows have a masked value, a value that is not finite, or p_low outside 0 to 1: remove them first")
        self._selection(selection, check)
        self.host_prior = host_prior
        self._rows(host, host_err, p_low, host_prior, n_host, check)

    def _selection(self, selection, check):
        s = {} if selection is None else {str(u): q for u, q in selection.items()}
        if set(s) <= set(SELECTION):
            s = {u: s for u in self.groups}
        miss = [u for u in self.groups if u not in s]
        if miss:
            raise ValueError(f"no selection for {miss}: give one dict with keys {sorted(SELECTION)}, or one such dict per group")
        self.sel = {u: {**SELECTION, **(s[u] or {})} for u in self.groups}
        for u, q in self.sel.items():
            if set(q) != set(SELECTION):
                raise ValueError(f"unknown selection keys {sorted(set(q) - set(SELECTION))}")
            if not (np.isfinite(q["m_lim"]) or np.isposinf(q["m_lim"])) or not np.isfinite(q["k_c"]):
                raise ValueError("selection needs a finite m_lim (or +inf for no limit) and a finite k_c")
            if not np.isfinite(q["width"]) or q["width"] < 0:
                raise ValueError("selection width must be finite and nonnegative")
            for name in ("c_window", "x1_window"):
                q[name] = _window(name, q[name])
        a = {k: np.array([self.sel[u][k] for u in self.g], float) for k in ("m_lim", "width", "k_c")}
        win = lambda k: np.array([self.sel[u][k] or (-np.inf, np.inf) for u in self.g], float).T            # noqa: E731
        self.lim, self.wid, self.kco, (clo, chi), (xlo, xhi) = a["m_lim"], a["width"], a["k_c"], win("c_window"), win("x1_window")
        self.windows = clo, chi, xlo, xhi
        if check:
            out = (self.y[2] < clo) | (self.y[2] > chi) | (self.y[1] < xlo) | (self.y[1] > xhi) | ((self.wid == 0) & (self.y[0] + self.kco * self.y[2] > self.lim))
            if out.any():
                raise ValueError(f"{int(out.sum())} rows lie outside the selection you state (window, or a sharp limit): cut them first")

    def _rows(self, host, host_err, p_low, prior, n_host, check):
        n = self.n
        self.hs, self.h_obs, self.h_obs_err = np.ones(0), host, host_err
        self.q, self.h_mean, self.h_root, self.p = 0, np.zeros((n, 0)), np.zeros((n, 0, 0)), None
        obj, H, lw = np.arange(n), np.zeros((n, 0)), np.zeros(n)
        if p_low is not None:
            self.q, self.p = 1, p_low
            k1, k0 = p_low > 1e-9, p_low < 1 - 1e-9
            obj = np.concatenate([obj[k0], obj[k1]])
            H = np.concatenate([np.zeros(k0.sum()), np.ones(k1.sum())])[:, None]
            with np.errstate(divide="ignore"):
                lw = np.concatenate([np.log1p(-p_low[k0]), np.log(p_low[k1])])
            self.hs = np.array([max(np.sqrt(np.mean(p_low) * (1 - np.mean(p_low))), 0.05)])
        elif host is not None:
            self.q, m = host.shape[1], host.copy()
            self.hs = host.std(0)
            if check and (self.hs == 0).any():
                raise ValueError("a host variable has the same value in every row")
            if check and (~np.isin(host, (0, 1)).all(0) & (np.abs(host.mean(0)) > 3 * self.hs)).any():          # a rare class is no reason to complain
                raise ValueError("centre the host variable first, for example log M - 10: M, R0, lt0 and mc0 are values at host = 0")
            if prior not in ("normal", "flat"):
                raise ValueError("host_prior is 'normal' or 'flat'")
            noise = np.zeros((n, self.q, self.q))
            noise[:, np.arange(self.q), np.arange(self.q)] = host_err ** 2
            raw = noise.copy()
            if prior == "normal":                                             # the true values given ALL measured ones, normal population per survey
                for u in self.groups:
                    k_ = self.g == u
                    k = k_ if k_.sum() >= 30 else np.ones(n, bool)
                    m[k_], noise[k_] = _true_host(host[k_], raw[k_], host[k], raw[k].mean(0))
            r = int((host_err > 0).any(0).sum())                              # directions with an error: the largest ones of the covariance
            v, U = np.linalg.eigh(noise)
            root = (U * np.sqrt(np.maximum(v, 0))[:, None, :])[:, :, self.q - r:]
            self.h_mean, self.h_root = m, root
            x, w = np.polynomial.hermite_e.hermegauss(n_host)
            H = m
            for j in range(r):
                obj, lw = np.repeat(obj, n_host), np.repeat(lw, n_host) + np.tile(np.log(w / w.sum()), len(lw))
                H = np.repeat(H, n_host, 0) + np.tile(x, len(H))[:, None] * root[obj, :, j]
        o = np.argsort(obj, kind="stable")
        self.obj, self.H, self.lw = obj[o], H[o].T, lw[o]
        self.N = len(o)
        self.start = np.flatnonzero(np.diff(self.obj, prepend=-1))
        i = self.obj
        self.gi = np.searchsorted(self.groups, self.g)
        self.kc = self.kco[i]
        self.clo, self.chi, self.xlo, self.xhi = (w_[i] for w_ in self.windows)
        self.has_mag, self.has_c, self.has_x = np.isfinite(self.lim)[i], np.isfinite(self.clo) | np.isfinite(self.chi), np.isfinite(self.xlo) | np.isfinite(self.xhi)
        widths = [self.y[1][self.gi == j] for j in range(len(self.groups))]
        center = np.array([x.mean() for x in widths])[self.gi[i]]
        sd = np.array([x.std() for x in widths])[self.gi[i]]
        half = np.minimum(self.xhi - center, center - self.xlo)
        self.tight = self.has_x & ((half <= 2.5 * sd) | np.isinf(self.xhi - self.xlo)) if check else np.zeros(self.N, bool)
        self.Cr, self.vr, self.y0 = self.C[:, i], self.v[i], np.array([self.y[0] - self.mu, self.y[1], self.y[2]])[:, i]
        self.any_sel = bool((self.has_mag | self.has_c | self.has_x).any())
        self.limit(self.lim, self.wid)

    def limit(self, lim, wid):
        """Set the magnitude limit and its width (per supernova)."""
        self.A, self.w2 = (lim - self.mu)[self.obj], (wid ** 2)[self.obj]
        k = np.isfinite(lim) & (wid > 0)
        self.arg = np.where(k, (lim - self.y[0] - self.kco * self.y[2]) / np.where(k, wid, 1.0), np.inf)
        self.has_lim = k

    def sum(self, a):
        """Sum over the rows of each supernova (last axis)."""
        return a if self.N == self.n else np.add.reduceat(a, self.start, axis=-1)


class _Layout:
    """Names of all parameters and how each supernova's local quantities follow from them: value = base + slope . host."""

    def __init__(self, q, groups, depends=DEPENDS, per_group=PER_GROUP, fit_selection=(), host_names=None, dust_shape=1):
        if dust_shape not in range(1, 11):
            raise ValueError("dust_shape is a whole number from 1 (exponential) to 10")
        self.dust_shape = int(dust_shape)
        words = [w for _, _, w in _LOCAL if w]
        wrong = [w for w in depends if w not in words] + [w for w in per_group if w not in _BASE or w in ("m_lim", "lw")] \
            + [w for w in fit_selection if w not in ("m_lim", "width")]
        if wrong:
            raise ValueError(f"unknown: {wrong}; depends takes {words}, per_group {[b for b, _, _ in _LOCAL]}, fit_selection m_lim and width")
        self.q, self.groups, self.depends, self.per_group, self.fit_selection = q, list(groups), tuple(depends) if q else (), tuple(per_group), tuple(fit_selection)
        self.host_names = list(host_names) if host_names is not None else ([""] if q == 1 else [str(j) for j in range(q)])
        if len(self.host_names) != q and q:
            raise ValueError(f"{q} host variables but {len(self.host_names)} names")
        if len(set(self.host_names)) != len(self.host_names):
            raise ValueError("host_names must be distinct")
        self.names, self.kind = [], []                            # kind: (table key, host index or None)
        many = len(self.groups) > 1

        def add(name, kind, j=None):
            self.names.append(name)
            self.kind.append((kind, j))
            return len(self.names) - 1

        self.base, self.slope = np.zeros((10, len(self.groups)), int), np.full((10, q), -1)
        for k, (b, s, word) in enumerate(_LOCAL):
            if b in per_group and many:
                self.base[k] = [add(f"{b}[{u}]", b) for u in self.groups]
            else:
                self.base[k] = add(b, b)
            if word in self.depends:
                self.slope[k] = [add(s + (f"[{h}]" if h else ""), s, j) for j, h in enumerate(self.host_names)]
        tag = lambda u: f"[{u}]" if many else ""                  # noqa: E731
        self.i_lim = [add("m_lim" + tag(u), "m_lim") if "m_lim" in fit_selection else -1 for u in self.groups]
        self.i_wid = [add("lw" + tag(u), "lw") if "width" in fit_selection else -1 for u in self.groups]
        self.K = len(self.names)

    def table(self, column, hs):
        """Column of _BASE / _SLOPE for every parameter; slopes are per unit of the host variable.  0, 1: bounds, 2: typical error, 3: weak."""
        o = []
        for key, j in self.kind:
            if key in _SLOPE:
                a = _SLOPE[key]
                o.append((-a[0], a[0], a[1], a[2])[column] / hs[j])
            else:
                o.append(_BASE[key][column])
        return np.array(o, float)

    def local(self, theta, gi, H):
        """The ten local quantities for objects of group index gi at host values H (q, rows)."""
        f = theta[self.base[:, gi]]
        for k in range(10):
            for j in range(self.q):
                if self.slope[k, j] >= 0:
                    f[k] = f[k] + theta[self.slope[k, j]] * H[j]
        return f


def _moments(f, C, v):
    """Mean at zero dust and covariance of (mB - mu, x1, c) for local quantities f, noise C (6, rows) and variance v."""
    M, a, b, mx, lsx, mc, lsc, lt, R, lsi = f
    sx2, sc2 = np.exp(2 * lsx), np.exp(2 * lsc)
    m = np.array([M - a * mx + b * mc, mx, mc])
    V = np.array([C[0] + a * a * sx2 + b * b * sc2 + np.exp(2 * lsi) + v, C[1] - a * sx2, C[2] + b * sc2, C[3] + sx2, C[4], C[5] + sc2])
    return m, V


def _limits(theta, D, lay):
    """Magnitude limit and its width per supernova: as stated, or as fitted."""
    lim = theta[np.array(lay.i_lim)[D.gi]] if "m_lim" in lay.fit_selection else D.lim
    wid = np.exp(theta[np.array(lay.i_wid)[D.gi]]) if "width" in lay.fit_selection else D.wid
    return np.where(np.isfinite(D.lim), lim, np.inf), np.where(np.isfinite(D.lim), wid, D.wid)


def _evaluate(theta, D, lay, w=None, scores=False):
    """Negative log likelihood and gradient over all parameters; with scores also each supernova's own ln L and gradient."""
    if lay.fit_selection:
        D.limit(*_limits(theta, D, lay))
    f = lay.local(theta, D.gi[D.obj], D.H)
    M, a, b, mx, lsx, mc, lsc, lt, R, lsi = f
    m, V = _moments(f, D.Cr, D.vr)
    lf, G = _log_density(D.y0 - m, V, R, lt, lay.dust_shape)
    if D.any_sel:
        lp, P = _log_selected(D, m, V, R, lt, lay.dust_shape)
    if D.N == D.n:
        ll = lf - (lp if D.any_sel else 0.0)
        G = G - P if D.any_sel else G
        P = P if D.any_sel else None
    else:
        def mix(l):
            top = np.maximum.reduceat(l, D.start)
            p = np.exp(l - top[D.obj])
            s = np.add.reduceat(p, D.start)
            return top + np.log(s), p / s[D.obj]
        ll, r = mix(lf + D.lw)
        G = G * r
        if D.any_sel:
            l2, r = mix(lp + D.lw)
            P = P * r
            ll, G = ll - l2, G - P
    ll = ll + log_ndtr(D.arg)
    sx2, sc2 = np.exp(2 * lsx), np.exp(2 * lsc)
    g1, g2, g3, G11, G12, G13, G22, _, G33, gR, gt = G
    d = np.array([g1, -mx * g1 + sx2 * (2 * a * G11 - G12), mc * g1 + sc2 * (2 * b * G11 + G13), g2 - a * g1, 2 * sx2 * (a * a * G11 - a * G12 + G22),
                  b * g1 + g3, 2 * sc2 * (b * b * G11 + b * G13 + G33), gt, gR, 2 * np.exp(2 * lsi) * G11])
    S = np.zeros((lay.K, D.n))
    per = D.sum(d)
    for k in range(10):
        if len(set(lay.base[k])) > 1:
            S[lay.base[k][D.gi], np.arange(D.n)] += per[k]
        else:
            S[lay.base[k, 0]] += per[k]
        for j in range(lay.q):
            if lay.slope[k, j] >= 0:
                S[lay.slope[k, j]] += D.sum(d[k] * D.H[j])
    if lay.fit_selection:
        rho, o = np.where(D.has_lim, np.exp(-0.5 * np.where(D.has_lim, D.arg, 0) ** 2 - HALF_LOG_2PI - log_ndtr(D.arg)), 0.0), np.arange(D.n)
        wid = np.sqrt(D.w2[D.start])
        if "m_lim" in lay.fit_selection:
            S[np.array(lay.i_lim)[D.gi], o] += np.where(D.has_lim, rho / wid + D.sum(P[0]), 0.0)
        if "width" in lay.fit_selection:
            S[np.array(lay.i_wid)[D.gi], o] += np.where(D.has_lim, -rho * np.where(D.has_lim, D.arg, 0) - 2 * wid ** 2 * D.sum(P[3]), 0.0)
    if scores:
        return ll, S
    return (-float(ll.sum()), -S.sum(1)) if w is None else (-float(ll @ w), -S @ w)


# ------------------------------------------------------------------ the fit
class _Free:
    """Linear map from the searched parameters to all parameters: theta = T u + t (fixed values and shared parameters)."""

    def __init__(self, lay, fixed=None, shared=None):
        fixed, shared = dict(fixed or {}), dict(shared or {})
        wrong = [k for k in [*fixed, *shared, *shared.values()] if k not in lay.names]
        if wrong or set(fixed) & set(shared) or set(shared) & set(shared.values()):
            raise ValueError(f"fixed / shared: {wrong or 'a parameter is used twice'}; the parameters of this model are {lay.names}")
        self.names = [k for k in lay.names if k not in fixed and k not in shared]
        if not self.names:
            raise ValueError("fit needs at least one free parameter")
        self.index = np.array([lay.names.index(k) for k in self.names])
        self.T, self.t = np.zeros((lay.K, len(self.names))), np.zeros(lay.K)
        self.T[self.index, np.arange(len(self.names))] = 1
        for k, v in fixed.items():
            self.t[lay.names.index(k)] = float(v)
        for k, k2 in shared.items():
            if k2 in fixed:
                self.t[lay.names.index(k)] = float(fixed[k2])
            else:
                self.T[lay.names.index(k), self.names.index(k2)] = 1

    def full(self, u):
        return self.T @ u + self.t


def _start(D, lay, variant):
    """Starting values from moments of the data; variants differ in how the colour is split."""
    c, x = D.y[2], D.y[1]
    d = c - np.mean(c)
    third = np.clip(np.mean(np.clip(d, -4 * d.std(), 4 * d.std()) ** 3), 0, None)
    tau = float(np.clip((third / 2) ** (1 / 3), 0.02, 0.15)) * (1.0, 0.5, 1.6)[variant]
    al, be, R = ((0.14, 2.5, 3.5), (0.14, 3.5, 3.0), (0.14, 1.5, 4.0))[variant]
    res = D.y[0] - D.mu + al * x - R * c
    v = {"alpha": al, "beta": be, "lsx0": 0.5 * np.log(max(x.var() - D.C[3].mean(), 0.1)),
         "lsc0": 0.5 * np.log(np.clip(c.var() - D.C[5].mean() - tau ** 2, 0.03 ** 2, 0.1 ** 2)), "lt0": np.log(tau), "R0": R, "lsi0": np.log(0.12),
         "m_lim": np.nan, "lw": np.log(0.3)}
    t = np.array([v.get(k, 0.0) for k, _ in lay.kind])
    own = np.eye(len(lay.groups))[D.gi]
    for i in range(len(lay.groups)):
        k = D.gi == i
        t[lay.base[5, i]] = mc = np.median(c[k] if "mc0" in lay.per_group else c) - 0.7 * tau
        t[lay.base[0, i]] = np.median(res[k]) + (R - be) * mc
        if lay.i_lim[i] >= 0:
            t[lay.i_lim[i]] = D.lim[k][0]
        if lay.i_wid[i] >= 0:
            t[lay.i_wid[i]] = np.log(max(D.wid[k][0], 0.05))
    # mean widths and their change with the host from a regression
    X = own if "mx0" in lay.per_group else np.ones((D.n, 1))
    m = X.shape[1]
    if D.q and lay.slope[3, 0] >= 0:
        X = np.column_stack([X, np.array([np.bincount(D.obj, np.exp(D.lw) * q, minlength=D.n) for q in D.H]).T])
    b = np.linalg.lstsq(X, x, rcond=None)[0]
    t[lay.base[3]] = b[:m]
    if len(b) > m:
        t[lay.slope[3]] = b[m:]
    return t


def _information(fun, u, s):
    """Hessian of the negative log likelihood from central differences of the analytic gradient (steps in units of s)."""
    H = np.empty((len(u), len(u)))
    for i in range(len(u)):
        e = np.zeros(len(u))
        e[i] = 0.02 * s[i]
        H[i] = (fun(u + e)[1] - fun(u - e)[1]) / (0.04 * s[i])
    return 0.5 * (H + H.T)


def _invert(H, s):
    """Inverse of an information matrix.  Directions the data do not fix get a huge variance, never a small one."""
    if not len(s):
        return np.empty_like(H), False
    v, U = np.linalg.eigh(H * s[:, None] * s)
    C = (U / np.maximum(v, 1e-8)) @ U.T
    return C * s[:, None] * s, bool(v.min() > 1e-6)


def fit(mB, x1, c, cov, mu, *, host=None, host_err=None, p_low=None, sigma_mu=0.0, groups=None, selection=None, depends=DEPENDS,
        fixed=None, shared=None, per_group=PER_GROUP, fit_selection=(), cluster=None, host_names=None, host_prior="normal", n_host=3,
        dust_shape=1, n_start=2, warm=None):
    """Maximum likelihood of the model in the module docstring.  All arguments after mu are given by name.

    mB, x1, c  light-curve parameters; cov (n, 3, 3) their covariance, the full matrix; mu distance modulus from the redshift
    host       (n,) or (n, q) host variables, any units, centred (log M - 10, not log M).  A 0/1 column is a class.
    host_err   their errors: the likelihood is averaged over the true value.  host_prior "normal" takes it from all measured host
               variables and a normal population per survey; "flat" leaves the slopes too small by the reliability of the variable.
    n_host     nodes of that average, per variable with an error
    dust_shape 1: exponential dust colours.  2, 3 ... 10: gamma law of that shape with the same meaning of tau, fewer supernovae
               without dust.  It is not fitted: fit 1 and 2 and quote the change
    p_low      instead of host: probability of class 1 (standardize and measure use low mass = 1), 0 to 1
    sigma_mu   distance error, mag (frames.sigma_mu_from_velocity)
    groups     survey of each supernova.  With several, every survey has its own M, mx0 and mc0, named M[survey] ...: a difference between
               surveys must not pass for one between hosts.  per_group=("M", "mx0", "mc0", "lt0") adds the amount of dust, and so on
    selection  dict(m_lim, width, k_c, c_window, x1_window), or {survey: dict}: the survey keeps a supernova with probability
               Phi[(m_lim - mB - k_c c) / width] if c and x1 lie inside their windows.  Leave out what does not apply.
    depends    which quantities follow the host: "width", "colour", "dust", "dust_cost", "brightness" (all five by default),
               "width_scatter", "scatter"
    fixed      {parameter: value};  shared {parameter: other parameter}, e.g. {"R0": "beta"} for one colour slope
    fit_selection  ("m_lim",) or ("m_lim", "width"): fit them, starting from the values given
    cluster    name of the host galaxy, for errors that allow for two supernovae in one galaxy. Also used by bootstrap.
               Each row still contributes to the likelihood. Reconcile repeat observations of the same supernova before fitting.
    n_start    number of starting points; warm: a fit, or a dict of parameters, to start from instead

    Returns a dict:
      params, err        value and error of every parameter, with sx, sc, tau0 and sigma_int in plain units.
                         err is the larger of err_hessian (inverse information) and err_sandwich (clustered)
      converged          False: do not use the numbers
      at_bound           parameters that ran to the edge of the allowed range; they are nan in params and err
      weak, correlated   parameters the data do not measure, and pairs known only in combination (|correlation| > 0.95)
      notes              the same in words; read them
      nll                negative log likelihood of the selected sample. The usual chi-square approximation to twice the difference
                         between nested fits requires identifiable parameters away from bounds and a large sample.
      cov, cov_sandwich  covariance of the parameters in names
      starts             nll reached from each start
    The other keys (_data ...) carry what bootstrap, simulate, decompose and transfer need.
    """
    D = _Data(mB, x1, c, cov, mu, sigma_mu, host, host_err, p_low, groups, selection, host_prior, n_host)
    D.cluster = _clusters(cluster, D.n)
    lay = _Layout(D.q, D.groups, depends, per_group, fit_selection, host_names, dust_shape)
    F = _Free(lay, fixed, shared)
    if fit_selection and not all(np.isfinite(D.lim[D.gi == i][0]) for i in range(len(D.groups))):
        raise ValueError("fit_selection needs a starting m_lim (and width) for every group")
    if "m_lim" in fit_selection and "width" not in fit_selection and (D.wid == 0).any():
        raise ValueError("fitting m_lim requires a positive width or fitting width as well")
    if warm is None and (not isinstance(n_start, (int, np.integer)) or n_start < 1):
        raise ValueError("n_start must be a positive integer")
    s, lo, hi, weak = (lay.table(j, D.hs)[F.index] for j in (2, 0, 1, 3))
    # A change of magnitude zero point moves M and its allowed range by the same amount.
    location = D.y[0] - D.mu + .14 * D.y[1] - 3.1 * D.y[2]
    for j, k in enumerate(F.index):
        if lay.kind[k][0] == "M":
            shift = np.median(location[lay.base[0, D.gi] == k]) - (lo[j] + hi[j]) / 2
            lo[j] += shift
            hi[j] += shift
    fun = lambda u: _project(_evaluate(F.full(u), D, lay), F)     # noqa: E731
    best, tried = None, []
    if warm is not None:
        warm = dict(zip(warm["names"], warm["_u"])) if "_u" in warm else warm
    for v in range(1 if warm is not None else n_start):
        u0 = _start(D, lay, v % 3)[F.index]
        u0 = u0 if warm is None else np.array([warm.get(k, q) for k, q in zip(F.names, u0)])
        a, b = np.where(np.isfinite(lo), lo, u0 - 3.0), np.where(np.isfinite(hi), hi, u0 + 3.0)
        u0 = np.clip(u0, a + 1e-3 * s, b - 1e-3 * s)
        with np.errstate(all="ignore"):
            r = _minimise(fun, u0, a, b, s)
        tried.append(float(r.fun))
        if best is None or r.fun < best[0].fun:
            best = r, a, b
    r, a, b = best
    return _finish(r.x, r, tried, D, lay, F, fun, s, a, b, weak)


def _project(e, F):
    f, g = e
    if not np.isfinite(f) or not np.isfinite(g).all():
        return 1e20, np.zeros(F.T.shape[1])
    return f, F.T.T @ g


def _minimise(fun, u0, a, b, s, maxiter=400):
    g = lambda z: (lambda f, d: (f, d * s))(*fun(u0 + s * z))     # noqa: E731
    r = minimize(g, np.zeros(len(u0)), jac=True, method="L-BFGS-B", bounds=list(zip((a - u0) / s, (b - u0) / s)),
                 options=dict(maxiter=maxiter, maxcor=30, ftol=1e-10, gtol=1e-3))
    r.x = np.clip(u0 + s * r.x, a, b)
    return r


def _finish(u, r, tried, D, lay, F, fun, s, a, b, weak):
    """Newton polish, information matrix, sandwich, flags."""
    f, g = fun(u)
    edge = lambda q: (q - a < 0.02 * s) | (b - q < 0.02 * s)       # noqa: E731
    H = _information(fun, u, s)
    polished = False
    inside = ~edge(u)
    k = np.flatnonzero(inside)
    for _ in range(4):
        C, definite = _invert(H[np.ix_(k, k)], s[k])
        step = -C @ g[k]
        if not definite or -g[k] @ step < 1e-6:
            break
        new = u.copy()
        new[k] += step * min(1.0, 3 / max(np.max(np.abs(step / s[k])), 1e-12))
        f2, g2 = fun(np.clip(new, a, b))
        if not f2 < f:
            break
        u, f, g = np.clip(new, a, b), f2, g2
        polished = True
    if polished:                                                  # errors and bound flags belong to the polished fit
        inside = ~edge(u)
        k = np.flatnonzero(inside)
        H = _information(fun, u, s)
    C, definite = _invert(H[np.ix_(k, k)], s[k])
    edm = float(0.5 * g[k] @ C @ g[k])
    _, S = _evaluate(F.full(u), D, lay, scores=True)
    G = (F.T.T @ S)[k]
    G = np.array([np.bincount(D.cluster, q) for q in G]).reshape(len(k), D.cluster.max() + 1)
    n_c = G.shape[1]
    Cr = C @ (G @ G.T) @ C * n_c / max(n_c - 1, 1)
    whole = np.zeros((2, len(u), len(u)))
    whole[0][np.ix_(k, k)], whole[1][np.ix_(k, k)] = C, Cr
    C, Cr = whole
    names = F.names
    se, sr = np.sqrt(np.diag(C)), np.sqrt(np.diag(Cr))
    at_bound = [n for n, i in zip(names, inside) if not i]
    is_weak = [n for n, i, e, w in zip(names, inside, se, weak) if i and (not e < w)]
    rho = C / np.outer(np.where(se > 0, se, 1), np.where(se > 0, se, 1))
    pairs = [(names[i], names[j], round(float(rho[i, j]), 3)) for i in range(len(names)) for j in range(i) if abs(rho[i, j]) > 0.95]
    th, notes = F.full(u), []
    if at_bound:
        notes.append(f"{at_bound} ran to the edge of the allowed range: given as nan, and the other errors hold them there")
    if is_weak:
        notes.append(f"{is_weak} are not measured by these data: the error is as large as any plausible value")
    if pairs:
        notes.append(f"only a combination is measured of: {pairs[:4]}" + (f" and {len(pairs) - 4} more pairs" if len(pairs) > 4 else ""))
    if {q.split("[")[0] for q in at_bound + is_weak} & {"lt0", "lt", "R0", "r"} and any(q.startswith("gamma") for q in names) and {"dust", "dust_cost"} & set(lay.depends):
        notes.append("these data hardly measure the dust, and the error of gamma is then too small: compare gamma and nll with a fit whose dust does not "
                     "follow the host, depends=('width', 'colour', 'brightness')")
    if not definite:
        notes.append("the likelihood is flat or not a maximum in at least one direction")
    if max(tried) - min(tried) > 0.5:
        notes.append(f"the starts ended at different likelihoods ({', '.join(f'{t - min(tried):.1f}' for t in tried)} above the best): look for a second solution")
    far = int((D.arg < -4).sum())
    if far:
        notes.append(f"{far} supernovae are more than 4 widths fainter than the stated limit: check m_lim")
    if D.p is not None and D.p.var() < 0.04 * D.p.mean() * (1 - D.p.mean()):       # certain labels would have p (1 - p), however rare a class is
        notes.append("p_low hardly differs between these supernovae: the two classes are told apart by the shape of the distributions, not by the hosts")
    if len(D.groups) > 1 and D.n < 20 * len(D.groups):
        notes.append("fewer than 20 supernovae per survey on average: the scatters, and beta with them, come out too small; put small surveys under one name")
    ok = bool(definite and edm < 0.01)
    if not ok:
        notes.insert(0, "NOT CONVERGED: do not use the numbers")
    if not D.any_sel:
        notes.append("no selection was stated: the numbers hold only for a sample that lost no supernova to brightness, colour or width")
    val = np.where(inside, u, np.nan)
    err = np.where(inside, np.maximum(se, sr), np.nan)
    p, e = dict(zip(names, val.tolist())), dict(zip(names, err.tolist()))
    for n, v in zip(lay.names, th):                               # fixed and shared parameters are listed too, without an error of their own
        if n not in p:
            src = F.T[lay.names.index(n)]
            p[n], e[n] = (p[names[int(src.argmax())]], e[names[int(src.argmax())]]) if src.any() else (float(v), 0.0)
    p, e = {n: p[n] for n in lay.names}, {n: e[n] for n in lay.names}
    for key, new in PLAIN.items():
        for n in [q for q in lay.names if q.split("[")[0] == key]:
            p[n.replace(key, new)], e[n.replace(key, new)] = float(np.exp(p[n])), float(np.exp(p[n]) * e[n])
    return dict(params=p, err=e, err_hessian=dict(zip(names, np.where(inside, se, np.nan).tolist())), err_sandwich=dict(zip(names, np.where(inside, sr, np.nan).tolist())),
                names=names, cov=C, cov_sandwich=Cr, converged=ok, at_bound=at_bound, weak=is_weak, correlated=pairs, notes=notes, nll=f, edm=edm,
                starts=tried, n=D.n, dust_shape=lay.dust_shape, n_eval=int(r.nfev), _u=u, _theta=th, _data=D, _layout=lay, _free=F, _range=(a, b), _scale=s)


def _draws(fit, boot):
    if len(boot["draws"]) < 2:
        raise ValueError("at least two successful bootstrap draws are needed for a covariance")
    draws = boot["draws"][fit["names"]].to_numpy()
    if np.all(draws == draws[0]):
        raise ValueError("all successful bootstrap draws are identical. Check the host groups and increase n_boot")
    return draws


def _spread(fit, boot=None):
    """Covariance of the searched parameters to use for derived errors: the larger of Hessian and sandwich in every direction,
    or that of the bootstrap draws."""
    if boot is not None:
        return np.atleast_2d(np.cov(_draws(fit, boot).T))
    s = fit["_scale"]
    v, U = np.linalg.eigh(fit["cov"] / np.outer(s, s))
    B = (U * np.sqrt(np.maximum(v, 1e-30))) @ U.T
    Bi = (U / np.sqrt(np.maximum(v, 1e-30))) @ U.T
    w, W = np.linalg.eigh(Bi @ (fit["cov_sandwich"] / np.outer(s, s)) @ Bi)
    return B @ (W * np.maximum(w, 1.0)) @ W.T @ B * np.outer(s, s)


def bootstrap(fit, cluster=None, n_boot=100, seed=0):
    """Resample whole host galaxies and refit.  cluster: name of the host galaxy per supernova, as given to fit by default.
    Resampling is within each survey. Galaxies spanning several surveys are resampled together within that combination of surveys.

    Returns dict(draws (one row per refit), sd, err = 1.10 x the largest of sd, Hessian and sandwich error (the rule of
    standardize.se), n_failed, n_at_bound).  Refits that failed are counted, not hidden.  Pass the result as boot= to decompose
    and transfer.  Worth it when fit names a weak parameter, for small samples, and for galaxies with several supernovae.
    About 0.3 s of processor time per draw for 1,000 supernovae.
    """
    D, lay, F, (a, b) = fit["_data"], fit["_layout"], fit["_free"], fit["_range"]
    ci = D.cluster if cluster is None else _clusters(cluster, D.n)
    rng = np.random.default_rng(seed)
    memberships = [set() for _ in range(ci.max() + 1)]
    for i, g in zip(ci, D.gi):
        memberships[i].add(g)
    by_survey = {}
    for i, groups in enumerate(memberships):
        by_survey.setdefault(tuple(sorted(groups)), []).append(i)
    strata = [by_survey[g] for g in sorted(by_survey)]
    if all(len(q) == 1 for q in strata):
        raise ValueError("cannot resample hosts: each survey or combination of surveys has only one host")
    s, u0 = fit["_scale"], fit["_u"]
    lost = np.array([k in fit["at_bound"] for k in fit["names"]])
    v, U = np.linalg.eigh(fit["cov"] / np.outer(s, s) + np.diag(lost.astype(float)))
    B = (U * np.sqrt(np.clip(v, 1e-4, 25.0))) * s[:, None]        # search in units of the errors of the fit
    rows, failed, edge = [], 0, 0
    for _ in range(n_boot):
        m = np.zeros(len(memberships))
        for q in strata:
            m[q] = rng.multinomial(len(q), np.ones(len(q)) / len(q))
        w = m[ci]

        def fun(z):
            u = np.clip(u0 + B @ z, a, b)
            f, g = _project(_evaluate(F.full(u), D, lay, w), F)
            out = u0 + B @ z - u                                   # outside the allowed range the function rises again
            return f + 0.5 * np.sum((out / s) ** 2), B.T @ (np.where(out != 0, 0, g) + out / s ** 2)
        with np.errstate(all="ignore"):
            r = minimize(fun, np.zeros(len(u0)), jac=True, method="BFGS", options=dict(gtol=0.02, maxiter=150))
        u = np.clip(u0 + B @ r.x, a, b)
        if not np.isfinite(r.fun) or r.fun > 1e19 or np.linalg.norm(r.jac) > 0.5:
            failed += 1
            continue
        edge += bool(((u - a < 0.02 * s) | (b - u < 0.02 * s)).any())
        rows.append(u)
    t = pd.DataFrame(np.array(rows).reshape(-1, len(u0)), columns=fit["names"])
    sd = t.std(ddof=1)
    top = {n: np.nan if n in fit["at_bound"] else max(sd[n], fit["err_hessian"][n], fit["err_sandwich"][n]) for n in fit["names"]}
    return dict(draws=t, sd=sd.to_dict(), err={n: float(FACTOR * q) for n, q in top.items()}, n_failed=failed, n_at_bound=edge, n_boot=n_boot)


# ------------------------------------------------------------------ SYNTHETIC samples from the fitted model
def _draw(theta, D, lay, rng, gi, max_rounds=60):
    """One accepted supernova per object of D: (3, n) values and (q, n) true host values.  Rejection acts on the pair
    (host value, supernova), so the host class of the survivors is right as well.  nan where nothing was accepted."""
    y, h, todo, k = np.full((3, D.n), np.nan), np.full((D.q, D.n), np.nan), np.arange(D.n), 3
    lim, wid = D.lim, D.wid
    v, U = np.linalg.eigh(D.cov)
    root = U * np.sqrt(np.maximum(v, 0))[:, None, :]
    for _ in range(max_rounds):
        i = np.repeat(todo, k)
        m = len(i)
        if D.p is not None:
            H = (rng.random(m) < D.p[i]).astype(float)[None]
        else:
            H = (D.h_mean[i] + np.einsum("mjk,mk->mj", D.h_root[i], rng.normal(size=(m, D.h_root.shape[2])))).T
        M, al, be, mx, lsx, mc, lsc, lt, R, lsi = lay.local(theta, gi[i], H)
        z = rng.normal(size=(7, m))
        x, u, E = mx + np.exp(lsx) * z[0], mc + np.exp(lsc) * z[1], np.exp(lt) * rng.gamma(lay.dust_shape, 1 / lay.dust_shape, m)
        o = np.array([M + D.mu[i] - al * x + be * u + R * E + np.sqrt(np.exp(2 * lsi) + D.v[i]) * z[5], x, u + E])
        o += np.einsum("mjk,km->jm", root[i], z[2:5])
        ok = o[0] + D.kco[i] * o[2] + np.where(np.isfinite(lim[i]), wid[i] * z[6], 0) <= lim[i]
        ok &= (o[2] >= D.windows[0][i]) & (o[2] <= D.windows[1][i]) & (o[1] >= D.windows[2][i]) & (o[1] <= D.windows[3][i])
        j = np.flatnonzero(ok)
        got, f = np.unique(i[j], return_index=True)
        y[:, got], h[:, got] = o[:, j[f]], H[:, j[f]]
        todo = np.setdiff1d(todo, got, assume_unique=True)
        if not len(todo):
            break
        k = min(4 * k, max(3, 400000 // len(todo)))
    return y, h


def _dress(data, selection, host_prior="normal"):
    """A _Data without supernova values: only distances, errors, hosts and selection."""
    d = {k: data[k] for k in INPUTS if k in data and data[k] is not None}
    z = np.zeros(len(np.asarray(d["mu"])))
    return _Data(**{**d, "mB": z, "x1": z, "c": z}, selection=data.get("selection") if selection is None else selection,
                 host_prior=data.get("host_prior", host_prior), check=False)


def _group_index(lay, D, survey):
    """Which survey's own parameters each object of D takes."""
    if survey is None and lay.groups == D.groups:
        return D.gi
    if survey is None and all(u in lay.groups for u in D.groups):
        return np.array([lay.groups.index(u) for u in D.g])
    if survey is None and len(lay.groups) > 1:
        raise ValueError(f"the model has parameters for each of {lay.groups}: say with survey= which ones the new data take")
    return np.full(D.n, 0 if survey is None else lay.groups.index(str(survey)))


def _layout_of(params, D, dust_shape=1):
    """The layout that a dict of parameters describes.  Plain values beside their logarithms (tau0 beside lt0) are allowed if they agree."""
    logs = {k.replace(a, b, 1): k for k in params for a, b in PLAIN.items() if k.split("[")[0] == a}
    wrong = [f"{k} and {logs[k]}" for k in params if k in logs and not np.isclose(params[k], np.exp(params[logs[k]]), equal_nan=True)]
    if wrong:
        raise ValueError(f"{wrong} disagree: change the logarithm")
    # Like a fitted model applied to new data, the parameter dictionary supplies the population only.
    params = {k: v for k, v in params.items() if k not in logs and k.split("[")[0] not in ("m_lim", "lw")}
    word = {s: w for _, s, w in _LOCAL if w}
    split = [(k.split("[")[0], k.split("[")[1][:-1] if "[" in k else None) for k in params]
    hosts = list(dict.fromkeys(b for a, b in split if a in word and b is not None))
    lay = _Layout(D.q, D.groups, {word[a] for a, _ in split if a in word}, {a for a, b in split if a in _BASE and b is not None}, (), hosts or None, dust_shape)
    miss, extra = [k for k in lay.names if k not in params], [k for k in params if k not in lay.names]
    if miss or extra:
        raise ValueError(f"parameters missing: {miss}; not understood: {extra}")
    theta = np.array([params[k] for k in lay.names], float)
    if not np.isfinite(theta).all():
        raise ValueError("simulation needs finite parameter values. Check at_bound in the fit")
    return lay, theta


def simulate(model, data=None, selection=None, survey=None, seed=0, dust_shape=1):
    """Draw SYNTHETIC supernovae from the model, each at the distance, host, errors and survey of a real one and through its selection.

    model      a fit, or a dict of parameters with the names of fit()["params"] (M, gamma, alpha, beta, mx0 ... lsi0; TRUTH is one)
    data       dict with cov, mu and, where they apply, sigma_mu, host, host_err, p_low, groups; default: the data of the fit
               host_prior defaults to the fit's choice, or "normal" for a dict of parameters
    selection  as in fit. Replaces the selection if given. Defaults to data["selection"] or, without new data, the fitted selection.
               With new data, m_lim and width from the original fit or its parameter dict do not apply.
    survey     which survey's own parameters (M, mx0, mc0) the new data take, when the fit has several
    dust_shape for a dict of parameters, as in fit; a fit brings its own
    Returns the columns of fit plus host_true, kept (False: no draw passed the selection, values are nan) and SYNTHETIC = True.
    fit(**inputs(sample)) fits it again: that is the parametric bootstrap and the test of your own configuration.
    """
    if "_data" in model:
        lay, theta = model["_layout"], model["_theta"]
        if data is None:
            D = copy(model["_data"])
            if selection is None:
                # Use the fitted limit and width in the draw and the metadata for refitting.
                lim, wid = _limits(theta, D, lay)
                first = np.unique(D.gi, return_index=True)[1]
                selection = {u: dict(D.sel[u], m_lim=lim[i], width=wid[i]) for u, i in zip(D.groups, first)}
            D._selection(selection, check=False)
        else:
            D = _dress(data, selection, model["_data"].host_prior)
            if lay.q and D.q != lay.q:
                raise ValueError(f"model has {lay.q} host variables, data have {D.q}")
    elif data is None:
        raise ValueError("a dict of parameters needs data=: cov, mu and the host columns of the supernovae to draw")
    else:
        D = _dress(data, selection)
        lay, theta = _layout_of(model, D, dust_shape)
    y, h = _draw(theta, D, lay, np.random.default_rng(seed), _group_index(lay, D, survey))
    o = dict(mB=y[0], x1=y[1], c=y[2], cov=D.cov, mu=D.mu, sigma_mu=np.sqrt(D.v), groups=D.g, selection=D.sel)
    o |= {"p_low": D.p} if D.p is not None else {"host": D.h_obs, "host_err": D.h_obs_err} if D.q else {}
    if D.h_obs is not None and D.host_prior != "normal":
        o["host_prior"] = D.host_prior
    return o | dict(host_true=h.T, kept=np.isfinite(y[0]), SYNTHETIC=True)


def inputs(sample):
    """The columns of a SYNTHETIC sample (simulate, world) that fit takes, without rows that no draw could fill:
    fit(**inputs(sample))."""
    n = len(sample["mB"])
    k = np.asanyarray(sample.get("kept", np.ones(n, bool)))
    if k.shape != (n,) or np.ma.is_masked(k) or k.dtype.kind not in "biu" or not np.isin(k, (0, 1)).all():
        raise ValueError("kept must contain one boolean or 0/1 flag per row")
    k = np.asarray(k, bool)
    o = {}
    for a in INPUTS:
        if sample.get(a) is not None:
            v = np.asanyarray(sample[a]) if a == "groups" else floats(sample[a])
            o[a] = (np.repeat(v, n) if v.ndim == 0 else v)[k]
    if "host_prior" in sample:
        o["host_prior"] = sample["host_prior"]
    return o | {"selection": sample.get("selection")}


# ------------------------------------------------------------------ what the brightness difference is made of
NEEDS = (("alpha", "mx0", "mx"), ("beta", "mc0", "mc"), ("lt0", "lt", "R0", "r"), ("M", "gamma"))
PARTS = {"width": "narrower or wider light curves: -alpha times the change of the mean x1",
         "intrinsic colour": "bluer or redder supernovae before dust: beta times the change of the mean intrinsic colour",
         "dust": "change of the mean dimming by dust, R times the mean dust colour",
         "grey": "what is left at the same width and the same colour, seen in all colours alike"}


def decompose(fit, h1=1.0, h0=0.0, alpha=0.0, beta=0.0, boot=None, survey=None):
    """Split the difference in mean brightness, host value h1 minus h0, into four parts with their covariance.

        width             -alpha [mx(h1) - mx(h0)]
        intrinsic colour   beta  [mc(h1) - mc(h0)]
        dust               R(h1) tau(h1) - R(h0) tau(h0)
        grey               gamma (h1 - h0)
    Positive: fainter at h1.  The sum is the difference of the mean mB - mu before any correction and before any selection.
    With alpha and beta given (those of a Tripp fit) the parts are what is LEFT after adding alpha x1 - beta c, and "dust" is
    [R(h1) - beta] tau(h1) - [R(h0) - beta] tau(h0).  Their sum is the step of a standardisation with these slopes in a sample that
    lost nothing.  A magnitude limit removes the dustiest supernovae, so the step measured in the survey itself is smaller (0.062
    against 0.089 in the world of the module docstring).
    Class fits (p_low): h1 = 1, h0 = 0.  Several host variables: h1 and h0 are sequences.
    boot: use the bootstrap covariance instead of the larger of Hessian and sandwich.
    survey: which survey, when a slope, the dust or its cost is set per survey (per_group); the default ones do not enter the parts.
    A part that needs a parameter at the edge of its range is nan; the total is still given, unless the mean dust colour ran above 1 mag.
    Returns dict(table (part, value, err, meaning), cov (4, 4), notes).
    """
    lay, F = fit["_layout"], fit["_free"]
    if not lay.q:
        raise ValueError("the fit has no host variable")
    if survey is None and (np.ptp(lay.base[[1, 2, 7, 8]], axis=1) > 0).any():
        raise ValueError(f"the parts differ between {lay.groups}: say with survey= which one")
    h, g = [np.broadcast_to(np.asarray(q, float), (lay.q,))[:, None] for q in (h1, h0)], np.array([0 if survey is None else lay.groups.index(str(survey))])

    def parts(u):
        (M1, a1, b1, x1_, _, c1, _, t1, k1, _), (M0, a0, b0, x0, _, c0, _, t0, k0, _) = (lay.local(F.full(u), g, q)[:, 0] for q in h)
        return np.array([-(a1 - alpha) * x1_ + (a0 - alpha) * x0, (b1 - beta) * c1 - (b0 - beta) * c0,
                         (k1 - beta) * np.exp(t1) - (k0 - beta) * np.exp(t0), M1 - M0])

    u, s = fit["_u"], fit["_scale"]
    v = parts(u)
    if boot is None:
        J = np.array([(parts(u + e) - parts(u - e)) / (2 * e.sum()) for e in np.diag(1e-3 * s)]).T
        C = J @ _spread(fit) @ J.T
    else:
        C = np.cov(np.array([parts(q) for q in _draws(fit, boot)]).T)
    one = np.ones(4)
    table = pd.DataFrame(dict(part=[*PARTS, "total"], value=[*v, v.sum()], err=np.sqrt([*np.diag(C), one @ C @ one]),
                              meaning=[*PARTS.values(), "sum of the four"]))
    used = (*lay.base[:, g[0]], *lay.slope[lay.slope >= 0])
    bound = F.T[:, np.isin(F.names, fit["at_bound"])].any(axis=1)  # includes shared parameters
    lost = {lay.kind[i][0] for i in used if bound[i]}
    no_scale = max(lay.local(fit["_theta"], g, q)[7, 0] for q in h) > 0           # mean dust colour above 1 mag: no dust amount was found
    gone = np.array([bool(lost & set(q)) for q in NEEDS] + [False]) | (not fit["converged"]) | np.array([False, False, no_scale, False, no_scale])
    table.loc[gone, ["value", "err"]] = np.nan
    return dict(table=table, cov=C, notes=list(fit["notes"]))


# ------------------------------------------------------------------ does one set of parameters describe another survey?
def _table_statistics(y, mu, W, alpha, beta, free):
    """Mean and scatter for each column of normalised weights W (n, bins), and the overall mean residual."""
    res = y[0] - mu + alpha * y[1] - beta * y[2]
    lost = int((~np.isfinite(res)).sum())
    if lost:
        raise ValueError(f"{lost} supernovae of B could not be drawn. Check the model and selection before comparing the samples")
    off = res.mean()
    o = []
    for q in (y[1], y[2], res - (off if free else 0.0)):
        m = q @ W
        o += [m, np.sqrt(((q[:, None] - m) ** 2 * W).sum(0))]
    return np.append(np.array(o).T.ravel(), off)


def transfer(fit_a, data_b, selection_b=None, bins=3, along=0, n_sim=300, zero_point="frozen", survey=None, alpha=None, beta=None,
             boot=None, seed=0):
    """Freeze ALL parameters found in survey A and predict survey B: mean and scatter of x1, c and the residual along the host.

    data_b      dict with the columns of fit (mB ... groups), for the same kind of host variable; selection_b as in fit
                host_prior defaults to the choice made in A
    bins        number of equal-count bins of the host variable, or their edges; along: which host variable.  p_low: two classes
                if it varies, otherwise a single comparison for the whole sample. A known 0/1 host column also gets
                two classes unless you give edges or request a single bin. Each class needs an effective size
                (sum(w)**2 / sum(w**2)) of at least 10.
    zero_point  "frozen": survey A's M must hold in B.  "free": one offset between the surveys is removed first (it is reported)
    survey      which survey of A lends its own parameters, when A had several
    alpha, beta reference slopes of the residual mB - mu + alpha x1 - beta c; default: from A.  They define a plot, not a fit
    n_sim       SYNTHETIC copies of B, drawn at B's distances, hosts and errors through B's selection, each with parameters drawn
                from their covariance in A (or the covariance of boot, the bootstrap of A)
    Returns dict(table, chi2, dof, p, offset, err_offset, ...).  In the table pull = (observed - predicted) / error, where the
    error holds the sampling of B (err_sampling) and the parameter error of A (err_parameters).  p is for all rows together,
    with their covariance.  A failure says which quantity does not carry over; a wrong selection of B looks the same, so repeat
    with m_lim 0.2 mag brighter and fainter.  notes says when the errors of A are so wide that agreement means little.
    Check for shared supernovae, host galaxies and calibration between A and B first. The comparison assumes independent samples.
    """
    from scipy.stats import f as f_dist
    if zero_point not in ("frozen", "free"):
        raise ValueError("zero_point is 'frozen' or 'free'")
    if not fit_a["converged"]:
        raise ValueError("the fit of survey A did not converge")
    sel = data_b.get("selection") if selection_b is None else selection_b
    D = _Data(**{k: data_b[k] for k in INPUTS if data_b.get(k) is not None}, selection=sel, host_prior=data_b.get("host_prior", fit_a["_data"].host_prior))
    lay, F, u0, (a, b) = fit_a["_layout"], fit_a["_free"], fit_a["_u"], fit_a["_range"]
    if D.q != lay.q:
        raise ValueError(f"survey A was fitted with {lay.q} host variables, survey B brings {D.q}")
    gi, rng = _group_index(lay, D, survey), np.random.default_rng(seed)
    f = lay.local(fit_a["_theta"], gi, D.h_mean.T if D.p is None else D.p[None])
    if alpha is None:
        alpha = float(f[1].mean())
    if beta is None:                                               # the slope of brightness with colour over both kinds of colour
        s2, t2 = np.exp(2 * f[6]), np.exp(2 * f[7]) / lay.dust_shape   # tau is the mean of E, its variance is tau^2 / shape
        beta = float(np.mean((f[2] * s2 + f[8] * t2) / (s2 + t2)))
    prob = D.p
    if prob is None and D.q and np.ndim(bins) == 0 and bins > 1:
        x = D.h_obs[:, along]
        if np.isin(x, (0., 1.)).all() and not D.h_obs_err[:, along].any():
            prob = x
    # Below this variation the squared contrast is at machine precision in the covariance.
    constant_p = prob is not None and np.ptp(prob) <= np.sqrt(np.finfo(float).eps)
    if constant_p:
        W, label = np.ones((D.n, 1)), ["all"]
    elif prob is not None:
        W, label = np.column_stack([prob, 1 - prob]), ["class 1 (p_low)" if D.p is not None else "class 1", "class 0"]
    elif D.q:
        x = D.h_obs[:, along]
        e = np.quantile(x, np.linspace(0, 1, bins + 1)) if np.ndim(bins) == 0 else floats(bins)
        if e.ndim != 1 or len(e) < 2 or not (e[1:] > e[:-1]).all() or e[0] > x.min() or e[-1] < x.max():
            raise ValueError("bin edges must increase and cover all host values in B")
        j = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)
        W, label = np.eye(len(e) - 1)[j], [f"{e[i]:.3g} to {e[i + 1]:.3g}" for i in range(len(e) - 1)]
    else:
        W, label = np.ones((D.n, 1)), ["all"]
    total = W.sum(0)
    if D.q and not constant_p and ((total == 0) | (total ** 2 < (10 - 1e-12) * np.sum(W ** 2, axis=0))).any():
        raise ValueError("a bin of the host variable holds fewer than 10 effective supernovae")
    W = W / total
    free = zero_point == "free"
    K = 6 * len(label) - int(free)
    if n_sim <= K:
        raise ValueError(f"n_sim must exceed {K} to estimate the covariance of {K} statistics")
    stat = lambda y: _table_statistics(y, D.mu, W, alpha, beta, free)         # noqa: E731
    obs = stat(D.y)
    C = _spread(fit_a, boot)
    v, U = np.linalg.eigh(C)
    B = U * np.sqrt(np.maximum(v, 0))
    fixed, moved = [], []
    for _ in range(n_sim):
        fixed.append(stat(_draw(F.full(u0), D, lay, rng, gi)[0]))
        y = _draw(F.full(np.clip(u0 + B @ rng.normal(size=len(u0)), a, b)), D, lay, rng, gi)[0]
        moved.append(stat(y))
    fixed, moved = np.array(fixed), np.array(moved)
    pred, tot, samp = moved.mean(0), moved.std(0, ddof=1), fixed.std(0, ddof=1)
    names = [(g, q, m) for g in label for q in ("x1", "c", "residual") for m in ("mean", "scatter")]
    t = pd.DataFrame(names + [("all", "residual", "mean")], columns=["host", "quantity", "statistic"])
    t["observed"], t["predicted"], t["err_sampling"], t["err_parameters"] = obs, pred, samp, np.sqrt(np.maximum(tot ** 2 - samp ** 2, 0))
    t["pull"] = np.divide(obs - pred, tot, out=np.full_like(tot, np.nan), where=tot > 0)
    use = np.arange(len(obs) - 1)                                 # the overall mean residual follows from the bins
    if free:
        use = np.setdiff1d(use, [6 * (len(label) - 1) + 4])        # with a free zero point one mean residual is not independent
    # Compute the Mahalanobis distance from centred simulations directly. Forming and
    # inverting their covariance squares the condition number for nearly identical bins.
    scale = np.where(tot[use] > 0, tot[use], 1.)
    Z = (moved[:, use] - pred[use]) / scale
    d = (obs - pred)[use] / scale
    coeff, _, rank, _ = np.linalg.lstsq(Z.T, d, rcond=np.sqrt(np.finfo(float).eps))
    if rank < K or (np.ptp(moved[:, use], axis=0) == 0).any():
        raise ValueError("singular prediction covariance: check the host bins and the number of independent simulations")
    T2 = float(coeff @ coeff) * (n_sim - 1) / (1 + 1 / n_sim)
    p = float(f_dist.sf(T2 * (n_sim - K) / (K * (n_sim - 1)), K, n_sim - K)) if n_sim > K + 5 else np.nan
    notes = []
    if constant_p:
        notes.append("p_low is effectively constant in B: only the whole population can be compared, with no host contrast")
    wide = t[t.err_parameters > 3 * t.err_sampling]
    if len(wide):
        notes.append(f"survey A leaves {len(wide)} of {len(t)} rows open by more than 3 times the sampling error of B: agreement there says little")
    return dict(table=t, chi2=T2, dof=K, p=p, offset=float(obs[-1] - pred[-1]), err_offset=float(tot[-1]), alpha=alpha, beta=beta, notes=notes + fit_a["notes"], n=D.n)


# ------------------------------------------------------------------ a SYNTHETIC world with known truth
SURVEYS = {"near": dict(z=(0.015, 0.12), m_lim=18.6, noise=(0.04, 0.25, 0.030), m0=17.5),
           "deep": dict(z=(0.08, 0.85), m_lim=23.3, noise=(0.04, 0.35, 0.035), m0=22.0)}
TRUTH = dict(M=-19.3, gamma=0.0, alpha=0.15, beta=2.0, mx0=-0.4, mx=0.6, lsx0=np.log(0.9), mc0=-0.05, mc=0.0, lsc0=np.log(0.04),
             lt0=np.log(0.08), lt=0.0, R0=3.0, r=0.0, lsi0=np.log(0.10))


def world(n=1000, survey="near", host="class", seed=0, dust_shape=1.0, logistic=False, limit=True, width=0.35, k_c=0.0, c_window=(-0.3, 0.3),
          x1_window=(-3.0, 3.0), correlated=True, noise=1.0, sigma_v=250.0, logm_err=0.12, pairs=0.0, x1_split=0.0, bend=0.0, **truth):
    """A SYNTHETIC survey with known truth: hosts, dust, peculiar velocities, correlated errors that grow for faint objects, and cuts.

    n          supernovae that pass the selection, per survey
    survey     "near" (z 0.015 to 0.12, limit 18.6) or "deep" (z 0.08 to 0.85, limit 23.3), or a tuple of both
    host       "class": brightness, dust ... step at log M = 10, and p_low is given.  "linear": they follow log M - 10
    truth      any of TRUTH by name: gamma, r, lt, mx ... are the change with the host (class 1 = low mass, or per dex)
    Ways to break the model of fit: dust_shape (gamma-law dust; fit takes 1, exponential, unless told), logistic (selection), x1_split (two peaks of
    x1 this far apart), bend (extra slope of brightness with x1 below 0).  correlated=False switches off the correlations of
    the errors, limit=False the magnitude limit, pairs puts a share of the supernovae in the galaxy of another one.
    Returns the columns of fit, z, logm, logm_err, galaxy, host_true, selection, truth and SYNTHETIC = True.
    Raises ValueError after 32 consecutive batches with no accepted supernovae.
    """
    from .sky import C_KMS, COSMO
    from scipy.special import ndtr
    if set(truth) - set(TRUTH):
        raise ValueError(f"unknown: {sorted(set(truth) - set(TRUTH))}; the truth is given by {sorted(TRUTH)}")
    if not isinstance(survey, str):
        ns = np.broadcast_to(n, len(survey))
        w = [world(int(ns[i]), u, host, seed + 7919 * i, dust_shape, logistic, limit, width, k_c, c_window, x1_window, correlated, noise, sigma_v,
                   logm_err, pairs, x1_split, bend, **truth) for i, u in enumerate(survey)]
        o = {k: np.concatenate([q[k] for q in w]) for k in w[0] if isinstance(w[0][k], np.ndarray)}
        o["galaxy"] = np.concatenate([[f"{u}-{g}" for g in q["galaxy"]] for u, q in zip(survey, w)])
        return o | dict(selection={u: q["selection"] for u, q in zip(survey, w)}, truth=w[0]["truth"], SYNTHETIC=True)
    if host not in ("class", "linear"):
        raise ValueError("host must be 'class' or 'linear'")
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if not np.isfinite([noise, sigma_v, logm_err, width]).all() or min(noise, sigma_v, logm_err, width) < 0:
        raise ValueError("noise, sigma_v, logm_err and width must be finite and nonnegative")
    if not np.isfinite(dust_shape) or dust_shape <= 0:
        raise ValueError("dust_shape must be positive and finite")
    c_window, x1_window = _window("c_window", c_window), _window("x1_window", x1_window)
    q, S, rng, out, have = {**TRUTH, **truth}, SURVEYS[survey], np.random.default_rng(seed), [], 0
    g = np.linspace(*S["z"], 2000)
    d = COSMO.comoving_mpc(g)
    cum = np.cumsum(d ** 2 * np.gradient(d, g) * (1 + g) ** 0.5)
    empty_batches = 0
    while have < n:
        N = int(max(3 * (n - have), 2000))
        z, gal = np.interp(rng.random(N), cum / cum[-1], g), np.arange(N)
        logm = np.where(rng.random(N) < 0.45, rng.normal(9.4, 0.5, N), rng.normal(10.7, 0.4, N))
        measured = logm + rng.normal(0, logm_err, N)
        if pairs:                                                 # a share of the supernovae sits in the galaxy of another one
            k = rng.random(N) < pairs
            gal[k] = rng.integers(0, N, k.sum())
            z, logm, measured = z[gal], logm[gal], measured[gal]
        H = (logm < 10).astype(float) if host == "class" else logm - 10
        x = q["mx0"] + q["mx"] * H + np.exp(q["lsx0"]) * rng.normal(size=N)
        if x1_split:
            x += x1_split * (rng.integers(0, 2, N) - 0.5)
        u = q["mc0"] + q["mc"] * H + np.exp(q["lsc0"]) * rng.normal(size=N)
        E = np.exp(q["lt0"] + q["lt"] * H) * rng.gamma(dust_shape, 1 / dust_shape, N)
        mu = COSMO.mu(z)
        mB = q["M"] + mu + q["gamma"] * H - q["alpha"] * x - bend * np.minimum(x, 0) + q["beta"] * u + (q["R0"] + q["r"] * H) * E + np.exp(q["lsi0"]) * rng.normal(size=N)
        sg = np.array(S["noise"])[None] * (noise * (1 + 0.35 * np.clip(mB - S["m0"], 0, None)))[:, None]
        C = np.zeros((N, 3, 3))
        C[:, [0, 1, 2], [0, 1, 2]] = sg ** 2
        for i, j, rho in ((0, 2, 0.6), (0, 1, 0.2), (1, 2, 0.1)):
            C[:, i, j] = C[:, j, i] = rho * sg[:, i] * sg[:, j] * correlated
        e = np.einsum("nij,nj->ni", np.linalg.cholesky(C) if noise else C, rng.normal(size=(N, 3)))
        s_mu = 5 / np.log(10) * sigma_v / (C_KMS * z)
        o = dict(mB=mB + e[:, 0], x1=x + e[:, 1], c=u + E + e[:, 2], cov=C, mu=mu + rng.normal(0, s_mu), sigma_mu=s_mu, z=z, logm=measured,
                 logm_err=np.full(N, logm_err), host_true=H, galaxy=gal + have * 1000003, groups=np.full(N, survey))
        if host == "class":
            o["p_low"] = ndtr((10 - measured) / logm_err) if logm_err else H.copy()
        else:
            o.update(host=measured - 10, host_err=np.full(N, logm_err))
        k = np.ones(N, bool)
        if limit:
            t = rng.logistic(0, 0.6 * width, N) if logistic else rng.normal(0, width, N)
            k &= o["mB"] + k_c * o["c"] + t < S["m_lim"]
        for col, win in (("c", c_window), ("x1", x1_window)):
            if win is not None:
                k &= (o[col] > win[0]) & (o[col] < win[1])
        empty_batches = 0 if k.any() else empty_batches + 1
        if empty_batches >= 32:
            raise ValueError(f"no SYNTHETIC supernova passed selection in {empty_batches} consecutive batches. Check the cuts and model")
        out.append({a: b[k] for a, b in o.items()})
        have += int(k.sum())
    o = {a: np.concatenate([b[a] for b in out])[:n] for a in out[0]}
    sel = dict(m_lim=S["m_lim"] if limit else np.inf, width=width if limit else 0.0, k_c=k_c, c_window=c_window, x1_window=x1_window)
    return o | dict(selection=sel, truth=q, SYNTHETIC=True)

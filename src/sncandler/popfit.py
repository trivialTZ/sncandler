"""How much of the brightness difference between hosts is grey, how much is dust, how much is width and intrinsic colour?

One likelihood answers all of it at once, given what the survey could see.  The host enters as a CONTINUOUS variable (or several);
two classes of host are the special case of a 0/1 variable.

    fit          parameters, errors and flags          simulate   SYNTHETIC samples from the fitted model
    bootstrap    errors from resampled hosts           transfer   does the fit of survey A predict survey B?
    decompose    the four parts and their covariance   world      a SYNTHETIC survey with known truth
    photoz_alternatives                                photometric redshifts, and host masses computed with them, for alt= of fit
    redshift_alternatives, merge_alternatives          the same without a host mass; several candidate hosts
    compare_shapes                                     line, step or bend: the shape of the dependence on the host
    selection_from_depth                               limits in observed bands, for selection= of fit
    distance_templates                                 a distance scale that is free in redshift, for templates= of fit

Model of one supernova whose host has the value h (signs as in standardize: larger mB is fainter, gamma > 0 is fainter with h):
    width             x ~ N(mx0 + mx h, sx^2)
    intrinsic colour  u ~ N(mc0 + mc h, sc^2)
    dust colour       E ~ exponential with mean tau(h) = exp(lt0 + lt h);  dust_shape = 2, 3 ...: gamma law of that shape
    brightness        mB = M + mu + gamma h - alpha x + beta u + R(h) E + N(0, sigma_int^2 + sigma_mu^2),   R(h) = R0 + r h
    observed          (mB, x1, c) = (mB, x, u + E) + noise with the 3 x 3 covariance of that supernova
On request a second kind of supernova, not type Ia, with probability 1 - p (other=, p_ia=):  (mB - mu, x, c) ~ one normal law, through the same selection.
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
    popfit.fit(**d, dust_shape=2, warm=f)                             # the same, starting from f: less than half the time
    popfit.fit(**d, fit_selection=("m_lim", "width"))                 # if the limit is only a guess
    popfit.fit(**d, p_ia=t.PROB_IA)                                   # types from a classifier;  other=True without one
    popfit.fit(**d, fit_errors="all")                                 # if the light-curve errors may be off by a factor
    T, names = popfit.distance_templates(t.zCMB)                      # and with a distance scale that is free in redshift:
    popfit.fit(**d, templates=T, template_names=names)

m_lim is the mB (zero point of your column) at which the survey keeps half of its supernovae, width the softness of that edge.  For a continuous host give
host=t.HOST_LOGMASS - 10, host_err=t.HOST_LOGMASS_ERR instead of p_low; every slope is then per dex.

Likelihood: p(mB, x1, c | host, distance, errors) / P(selected | host, distance, errors) for every supernova.  The integral over E
is done in closed form, with functions that stay exact far in the tails.  The selected fraction is part of the likelihood, not a
correction afterwards: closed form for a magnitude limit or a colour window alone, usually 24 x 5 nodes of quadrature for both.  A host
class known with probability p_low, or a host value with an error, is averaged over in numerator and denominator.  So are the alternatives
of alt=: several redshifts, several candidate hosts.  The gradient is analytic.  Processor time on one core of a laptop:
1,000 supernovae 1 s (0.1 s without a magnitude limit), 20,000 7 s, 100,000 30 s; with nine redshifts each 5,000 take 30 s, 20,000 90 s, 100,000
(1.4 million rows, 2.4 GB) 2 minutes with n_jobs=3.  Above 4,000 supernovae the starts are tried on 2,000 of them, and a few Newton-like steps with all of them follow.
With little dust, or anything else that leaves a parameter weak or at its edge, every start is tried with all of them too: three to seven times as long.

What the data cannot separate:
  * beta against R.  Colour noise and a narrow intrinsic colour (sc below the colour errors) leave beta free, and M with it.  Small
    colour errors help, or fixed={"beta": ...} at several values.
  * the amount of dust against the mean intrinsic colour (lt0 with mc0; lt with mc).  Only the SHAPE of the colour distribution
    tells them apart, so a sample cut at a blue c_window, or one with little dust (tau below about 0.03), says little.
  * without dust, R0 and r mean nothing.
  * a scale of the errors (fit_errors) against wider populations.  Only stated errors that differ between supernovae tell them apart, and for mB, whose
    errors are smaller than sigma_int, not even they do.
  * a template that follows the host variable against gamma, and one that is the same for all against M.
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
  * a limit in the observed i band, z 0.08 to 0.85, given per supernova (selection_from_depth): gamma -0.0003 +- 0.0006, alpha 0.0003, tau0 -0.0007
    +- 0.0004 (120 samples of 5,000); with one m_lim for all gamma is right too, but tau0 is 0.005 too large and alpha 0.004 too small.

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
  * the change with the host is linear in h (ln tau for the amount) unless host_basis says otherwise.  A step at log M = 10 fitted as a line
    gives 0.036 to 0.038 instead of 0.050 for the grey part between the class means, and 0.064 to 0.067 instead of 0.090 for the width part.
    nll shows it: in all 220 samples of 1,000 it was worse than for the class fit, by 11 (grey step alone, magnitude limit) to 25 (dust differs
    too, no limit) on average.  A line fitted as a step: 0.045 for 0.041, and nll 12 to 17 worse.  Run compare_shapes before you quote a part.
  * errors of the host variable flatten the slopes unless host_err is given (0.3 dex in log M: by 14 %; with host_err 3 % remain).
    With several host variables they also hand the effect of a noisy one to a precise one that follows it: give host_err for all.
  * the errors of a supernova are taken as given.  Where they grow steeply with magnitude, a missed supernova would have had larger ones:
    mx0 came out 0.05 too high and mc0 0.005 too low, the changes with the host stayed right.
  * one alpha for all widths and Gaussian widths.  A bend of 0.08 at x1 = 0 and an x1 distribution with two peaks 1.5 apart moved
    gamma by 0.001 +- 0.002.
  * light-curve errors are used as stated, unless fit_errors says otherwise.  Real errors 1.2 times the stated ones (deep world, step 0.04, dust cost 0.8
    apart, 40 samples of 5,000, tests/validate_popfit_kinds.py, also for the templates and the other types below): gamma -0.009 +- 0.001, alpha -0.013, beta -0.41,
    sigma_int +0.014, and no flag.  With fit_errors="all": factor 1.17 +- 0.01, gamma -0.002 +- 0.001, alpha -0.002, beta -0.06 +- 0.04.  The rest comes from
    errors that grow with the brightness of the supernova itself; where they follow from the distance alone the factor is 1.19 +- 0.01 and nothing is off.
    A factor for each of mB, x1 and c asks too much: that of mB comes out near 0.4 for 1.2, beta 0.3 too high, and the error of gamma grows by 20 % (one factor: 4 %).
    Errors too small for faint supernovae only, by 1 + 0.3 (mB - 22): no factor is right.  gamma is -0.008 off without and +0.022 with it, beta +2.6;
    sigma_int then runs to its lower edge, and notes says not to use the fit.
  * a host mass computed at the photometric redshift moves with it, by 0.4 dex per mag of distance.  With one mass per supernova the fit then makes a
    grey step from nothing: +0.014 +- 0.002 and, with every other difficulty at once, +0.019 +- 0.002 where there is none, and +0.015 and +0.017 on a step of 0.04,
    in samples of 10,000 from a generator that shares no code with this module (tests/validate_second_world.py).  photoz_alternatives takes mass and mass
    function at every redshift: -0.003, +0.002, -0.003 and -0.001 +- 0.002.  Two such samples of 100,000: +0.003 and, without a step, +0.007 +- 0.002, at a quoted
    error of 0.003.  There beta is 0.2 to 0.3 too low, and a dust cost that is constant seems to rise by 0.25 per unit z.
  * what a light curve says about its redshift: scan= of photoz_alternatives.  From SYNTHETIC LSST light curves with photometric redshifts to the step
    (tests/validate_chain.py, 18 samples of 2,640): gamma +0.003 +- 0.002.  With one redshift and error per light curve instead: -0.048 (salt_z_response) and
    -0.027 (fit_salt_photoz), and +0.032 with the redshift error in sigma_mu.
  * a photometric redshift moves mB - mu, x1 and c together, and mu(z) is curved: give alt=redshift_alternatives(...).  Deep world, step 0.04,
    dust cost 0.8 apart, errors 0.02 (1 + z) in one class and 0.04 in the other, 40 samples of 5,000 (tests/validate_popfit_alternatives.py).  Error in
    sigma_mu alone: gamma 0.043 +- 0.002 too large, lt 0.97, beta 1.0, sigma_int at zero (notes says so).  Nine redshifts, prior="volume": gamma
    -0.001 +- 0.002, r 0.01 +- 0.03, lt -0.01 +- 0.02, beta 0.08 +- 0.04, and 1.96 errors hold gamma in 95 %; without that prior gamma 0.015 and r 0.19
    too large.  One redshift in twenty off by 0.15 (1 + z), with outlier=(0.05, 0.15): gamma -0.003 +- 0.002.  Samples of 20,000 show a small rest: gamma
    -0.0027 +- 0.0010, and -0.0001 +- 0.0008 with light-curve errors that do not grow with faintness (40 samples each).  Errors that do grow tell
    something of the distance, which the model does not use.  The error of gamma is 1.8 times that with exact redshifts.
    Redshifts that are wrong ON AVERAGE in one class are not found: 0.003 (1 + z) moved gamma by -0.009, without a flag.
  * wrong hosts: labels exchanged for 2 % + 8 % z of the hosts gave gamma -0.0040 +- 0.0007 (step 0.04), a neighbour of the other class in place of an
    unseen host in 8 % of one class -0.0031 and R0 0.07 too high.  With the second host as an alternative: -0.0009 and -0.0010 +- 0.0007, R0 right.
  * nothing changes with redshift, unless host_basis=("with_z", z0).  Drifts per unit z of 0.6 in the mean x1, -0.03 in colour, 50 % in dust
    or 0.05 mag in M each moved gamma by 0.001 or less.  A grey step that changes with redshift comes out as its mean over the sample.
  * errors shared by many supernovae (calibration, a wrong cosmology) are in the model only as templates.  A colour error that swings by 0.01 with
    redshift, left out, moved gamma by 0.002.  mu off by 0.015 mag per 0.2 in z, in a sample whose host mix changes with redshift: gamma +0.007 +- 0.001,
    with six bins of distance_templates 0.000 +- 0.001, at an error 2 % larger.  A parabola instead of a line: 0.000 too.  Without a trend: -0.001 +- 0.001.
    The offsets follow the trend to 0.003 mag; that rest again comes from errors that grow with the brightness.
  * other types.  Without other= or p_ia= every row counts as a type Ia supernova.  The others are faint and red, so the dust terms follow
    them: 1 % of them (1 mag fainter, scatter 0.7, more often in low-mass hosts) moved gamma by -0.03 to -0.04 and gave a false change of the
    dust cost of 3 to 5 (samples of 20,000).  notes warns, and pull names the rows.  2 % in one class and 6 % in the other, 0.9 +- 0.7 mag fainter:
        plain fit                         gamma -0.039 +- 0.002, r +1.3, beta -0.76, sigma_int +0.04
        p_ia, or other=True without it    gamma -0.001 +- 0.001, r 0.00 +- 0.02, beta -0.01 +- 0.02, and an error of gamma 6 % above that of a pure sample
        p_ia with half the true shares    gamma -0.003, beta -0.09, and a note
        two different other kinds         gamma -0.001 +- 0.001, R0 -0.05; the share comes out as 0.043 for 0.037
        only rows above p = 0.5 of a classifier that separates by 3 sigma, plain fit: gamma -0.012, beta -0.39;  p_ia from the same one: -0.001, -0.01
    A classifier that has used mB, x1 and c is counted twice: beta +0.24, and with calibrate +0.95.  notes says so.  Give the share alone instead.
    A pure sample with other=True: nll gains 7 in the middle, 17 at most (40 samples, nine parameters; 4 % of other types gain 500 to 1,000), half of the
    shares are below 0.005, the largest is 0.035: then the second kind is a wing of the first (notes).  gamma moves by 0.002, up or down.
  * all of it at once: photometric redshifts as above, 2 % and 6 % of other types, errors 10 % too small.  Redshift error in sigma_mu and nothing else: gamma
    +0.023 +- 0.006 off, with 1.96 errors that hold it in 38 %, beta +0.8, r +0.9.  Redshifts alone: -0.037, r +5.  All
    three: gamma -0.005 +- 0.002, held in 97 %, r 0.07 +- 0.04, beta -0.02 +- 0.05, and gamma -0.001 +- 0.002 where the errors follow from the distance
    alone.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache, partial
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erfcx, gammaln, log_ndtr, ndtr, roots_legendre

from .eiv import _inv3, _log_window, check_covariance
from .samples import floats, host_key, row_labels
from .standardize import FACTOR

PLAIN = {"lsx0": "sx", "lsc0": "sc", "lt0": "tau0", "lsi0": "sigma_int", "lw": "width", "le": "err_scale", "le_m": "err_scale_m",
         "le_x": "err_scale_x", "le_c": "err_scale_c", "other.lsm": "other.sm", "other.lsx": "other.sx", "other.lsc": "other.sc"}                            # logarithms and their plain values
HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)
SELECTION = dict(m_lim=np.inf, width=0.0, k_c=0.0, c_window=None, x1_window=None)
INPUTS = ("mB", "x1", "c", "cov", "mu", "sigma_mu", "host", "host_err", "p_low", "groups", "z", "p_ia", "templates")
OPTIONS = ("host_prior", "host_basis", "host_names", "other", "fit_errors", "template_prior", "template_names")          # what else a sample says about its model
ALTERNATIVE = {"weight": (), "mu": (), "dy": (3,), "cov_add": (3, 3), "host": None, "host_err": None, "p_low": (), "z": ()}      # keys of alt= and their axes after (n, K)
SIX = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))                    # order of the elements of a 3 x 3 covariance below
BLOCK = 6000                                  # rows of the likelihood taken at a time: keeps the memory flat, and is what a worker process takes
TIGHT = 2.1                                   # an x1 window narrower than this (sd to either side) is integrated together with the colour window
LARGE, N_START = 4000, 2000                   # with more supernovae than LARGE the starts are tried on N_START of them

# One row per local quantity: its value at host = 0, its slope with the host, and the word in depends= that frees the slope.
# _BASE: lowest and highest value allowed, a typical error for 1,000 supernovae (it scales the search), and the error above which
# the value says nothing (flag "weak").
_LOCAL = (("M", "gamma", "brightness"), ("alpha", None, None), ("beta", None, None), ("mx0", "mx", "width"), ("lsx0", "lsx", "width_scatter"),
          ("mc0", "mc", "colour"), ("lsc0", None, None), ("lt0", "lt", "dust"), ("R0", "r", "dust_cost"), ("lsi0", "lsi", "scatter"))
_BASE = {"M": (-30.0, -10.0, 0.02, 0.2), "alpha": (-1.0, 1.0, 0.007, 0.1), "beta": (-5.0, 12.0, 0.25, 1.5), "mx0": (-6.0, 6.0, 0.05, 1.0),
         "lsx0": (np.log(0.02), np.log(8.0), 0.03, 0.7), "mc0": (-0.6, 0.6, 0.005, 0.05), "lsc0": (np.log(0.003), np.log(0.6), 0.07, 0.7),
         "lt0": (np.log(0.003), np.log(1.5), 0.07, 0.7), "R0": (-5.0, 15.0, 0.2, 1.5), "lsi0": (np.log(0.003), np.log(1.5), 0.07, 0.7),
         "m_lim": (-np.inf, np.inf, 0.05, 0.5), "lw": (np.log(0.01), np.log(3.0), 0.15, 1.0),
         "le": (-2.0, 2.0, 0.03, 0.3), "le_m": (-2.0, 2.0, 0.05, 0.3), "le_x": (-2.0, 2.0, 0.05, 0.3), "le_c": (-2.0, 2.0, 0.05, 0.3),
         "other.M": (-30.0, -10.0, 0.1, 1.0), "other.a": (-10.0, 10.0, 0.5, 5.0), "other.x1": (-6.0, 6.0, 0.2, 2.0), "other.c": (-0.6, 1.0, 0.02, 0.3),
         "other.lsm": (np.log(0.1), np.log(5.0), 0.1, 0.7), "other.lsx": (np.log(0.1), np.log(8.0), 0.1, 0.7), "other.lsc": (np.log(0.02), np.log(1.5), 0.1, 0.7),
         "other.rho": (-0.95, 0.95, 0.15, 0.7), "p.A": (-10.0, 10.0, 0.3, 3.0), "p.B": (0.0, 5.0, 0.15, 1.0), "other.q0": (-9.0, 4.0, 0.2, 2.0)}
_SLOPE = {"gamma": (2.0, 0.02, 0.1), "mx": (6.0, 0.05, 1.0), "lsx": (3.0, 0.04, 0.7), "mc": (0.5, 0.006, 0.05), "lt": (4.0, 0.09, 0.7),
          "r": (12.0, 0.2, 1.5), "lsi": (3.0, 0.09, 0.7), "other.q": (6.0, 0.2, 2.0)}        # half range, typical error, weak: all per standard deviation of the host variable
_LOCAL_BASE = tuple(b for b, _, _ in _LOCAL)
DEPENDS = ("width", "colour", "dust", "dust_cost", "brightness")
ERRORS = {"mB": "le_m", "x1": "le_x", "c": "le_c"}
OTHER = ("M", "x1", "c", "lsm", "lsx", "lsc", "rho")
PER_GROUP = ("M", "mx0", "mc0")               # what every survey has for itself: with one mean for all, a difference between surveys passes for one between hosts


# ------------------------------------------------------------------ functions that stay exact far in the tails
def _log_mills(t):
    """ln[Phi(t) / phi(t)]."""
    out = np.log(erfcx(np.maximum(-t, -20.0) / np.sqrt(2))) + 0.5 * np.log(np.pi / 2)
    far = t > 20                                                  # erfcx overflows beyond 37
    if far.any():
        out[far] = log_ndtr(t[far]) + 0.5 * t[far] ** 2 + HALF_LOG_2PI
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


@lru_cache(maxsize=32)
def _cut_normal_table(n):
    """The cubic through every four neighbours of that grid: first a of the grid, last a, coefficients (interval, power, nodes and then log weights)."""
    a, v, lw = _cut_normal_rule(n)
    y = np.concatenate([v, lw], 1)
    y0, y1, y2, y3 = y[:-3], y[1:-2], y[2:-1], y[3:]
    return a[0], a[-1], np.stack([y0, (-11 * y0 + 18 * y1 - 9 * y2 + 2 * y3) / 6, (2 * y0 - 5 * y1 + 4 * y2 - y3) / 2, (-y0 + 3 * y1 - 3 * y2 + y3) / 6], 1)


def _cut_normal(a, n):
    """Nodes and log weights of the rule above at any a (last axis: nodes)."""
    lo, hi, table = _cut_normal_table(n)
    b = (np.clip(a, lo, hi) - lo) / 0.25
    i = np.clip(b.astype(int) - 1, 0, len(table) - 1)
    f = b - i
    o = np.einsum("...k,...kn->...n", np.stack([np.ones_like(f), f, f * f, f * f * f], -1), table.take(i, 0))
    s, lw = o[..., :n], o[..., n:]
    if (a < lo).any() or (a > hi).any():
        s = np.where((a < lo)[..., None], s * (lo / np.minimum(a, lo))[..., None], s + np.maximum(a - hi, 0)[..., None])
    return s, lw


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
    z = ((a0 - m[2])[:, None] + (b0 - a0)[:, None] * (x + 1) / 2) / t[:, None]
    v, b = V[5], V[2] / V[5]
    S2 = w2 + V[0] - V[2] * b
    S = np.sqrt(S2)
    lam = shape / tau
    a = z - (t * lam)[:, None]
    # At fixed observed colour, a change t in E moves the argument of Phi by (b - R) t / S.
    # Resolve that transition for sharp limits and the s**(shape - 1) factor for gamma dust.
    slope = (b - R) * t / S
    n_e = max(n_e, int(np.ceil(min(32., shape + 4 * np.max(np.abs(slope))))))
    s, lw = _cut_normal(a, n_e)
    if shape > 1:
        lw = lw + (shape - 1) * np.log(s)
    # The observed colour is mean + t z, the dust colour t s.  Phi(Q), Q = q + slope s, is the chance to pass the limit there.
    q = ((A - m[0] - kc * m[2]) / S)[:, None] - ((kc + b) * t / S)[:, None] * z
    Q = slope[:, None, None] * s
    Q += q[..., None]
    lw += ((np.log((b0 - a0) / 2 * lam) + (shape - 1) * np.log(lam * t) - gammaln(shape))[:, None] - 0.5 * z ** 2 - HALF_LOG_2PI + _log_mills(a) + np.log(w))[..., None]
    top = lw.max((1, 2))
    lw -= top[:, None, None]
    p = np.exp(lw)
    h = Q * Q
    h *= -0.5
    np.exp(h, out=h)
    h *= p
    h /= np.sqrt(2 * np.pi)
    p *= ndtr(Q)
    tot = p.sum((1, 2))
    far = ~(tot > 1e-250)                                         # far beyond the limit Phi leaves the range of the numbers: logarithms there
    if far.any():
        lq = log_ndtr(Q[far])
        l = lw[far] + lq
        more = l.max((1, 2))
        p[far] = np.exp(l - more[:, None, None])
        h[far] = p[far] * np.exp(-0.5 * Q[far] ** 2 - HALF_LOG_2PI - lq)
        top[far] += more
        tot[far] = p[far].sum((1, 2))
    # Sums over s first, then over z.  d = t (z - s) is the intrinsic colour minus its mean.
    p0, p1, p2, h0, h1 = p.sum(2), np.einsum("ijk,ijk->ij", p, s), np.einsum("ijk,ijk,ijk->i", p, s, s), h.sum(2), np.einsum("ijk,ijk->i", h, s)
    over = lambda *o: np.einsum(",".join(["ij"] * len(o)) + "->i", *o) / tot                                                          # noqa: E731
    r1, rz, rs, ps = over(h0), over(h0, z), h1 / tot, over(p1)
    rE, rQ, rd = t * rs, over(h0, q) + slope * rs, t * (rz - rs)
    d1, d2 = t * (over(p0, z) - ps), v * (over(p0, z, z) - 2 * over(p1, z) + p2 / tot)
    o = np.zeros_like(t)
    return top + np.log(tot), np.array([-r1 / S, o, d1 / v + b * r1 / S, -0.5 * rQ / S2, o, b * rQ / S2 - rd / (v * S), o, o,
                                        0.5 * (d2 / v - 1) / v + b * rd / (v * S) - 0.5 * b * b * rQ / S2, -rE / S, t * ps * lam - shape])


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

    An x1 window that extends at least TIGHT observed standard deviations to either side of the survey mean enters as a factor computed without
    the colour window.  A tighter or one-sided window is integrated together with it, which takes ten to twenty times as long."""
    lp, G, tau = np.zeros(D.N), np.zeros((11, D.N)), np.exp(lt)
    mag = lambda k: lambda i, *a: _magnitude_only(D.A[k][i], D.kc[k][i], D.w2[k][i], shape, *a)                                     # noqa: E731
    col = lambda k: lambda i, m, V, R, tau: _colour_only(D.clo[k][i], D.chi[k][i], shape, m, V, tau)                                # noqa: E731
    two = lambda k, **n: lambda i, *a: _both(D.A[k][i], D.kc[k][i], D.w2[k][i], D.clo[k][i], D.chi[k][i], shape, *a, **n)           # noqa: E731

    def put(where, inner, add=False, back=False, x=False, **n):
        rows = np.flatnonzero(where)
        block = (60 if x else 1200) if inner is two else 1200 if x else len(rows) or 1             # arrays that fit the cache: by the nodes of a row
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
        l, dm, dv = _window_part(D.xlo[k], D.xhi[k], m[1, k], V[3, k])
        lp[k] += l
        G[1, k] += dm
        G[6, k] += dv
    return lp, G


def _log_normal(r, V):
    """ln N(r; 0, V) of a normal law in three dimensions, and its derivatives (9, rows): the density of the second kind."""
    det, _, (c11, c12, c13, c22, c23, c33) = _inv3(*V)
    P11, P12, P13, P22, P23, P33 = c11 / det, c12 / det, c13 / det, c22 / det, c23 / det, c33 / det
    u1, u2, u3 = P11 * r[0] + P12 * r[1] + P13 * r[2], P12 * r[0] + P22 * r[1] + P23 * r[2], P13 * r[0] + P23 * r[1] + P33 * r[2]
    return -3 * HALF_LOG_2PI - 0.5 * np.log(det) - 0.5 * (r[0] * u1 + r[1] * u2 + r[2] * u3), np.array(
        [u1, u2, u3, 0.5 * (u1 * u1 - P11), u1 * u2 - P12, u1 * u3 - P13, 0.5 * (u2 * u2 - P22), u2 * u3 - P23, 0.5 * (u3 * u3 - P33)])


def _normal_selected(D, m, V):
    """ln of the selected fraction of the second kind, and its derivatives (9, rows).  With a limit and a colour window: Gauss-Legendre in the observed
    colour, the limit in closed form at each colour.  The x1 window is a factor: the correlation of x1 with the rest, which comes from the errors
    alone and is a few per cent of the widths, is left out."""
    lp, G = np.zeros(D.N), np.zeros((9, D.N))
    k = np.flatnonzero(D.has_mag & ~D.has_c)
    if len(k):
        kc = D.kc[k]
        S2 = D.w2[k] + V[0, k] + 2 * kc * V[2, k] + kc ** 2 * V[5, k]
        q = (D.A[k] - m[0, k] - kc * m[2, k]) / np.sqrt(S2)
        lp[k] = log_ndtr(q)
        h = np.exp(-0.5 * q * q - HALF_LOG_2PI - lp[k])
        dm, dv = -h / np.sqrt(S2), -0.5 * h * q / S2
        G[:, k] = np.array([dm, 0 * dm, kc * dm, dv, 0 * dm, 2 * kc * dv, 0 * dm, 0 * dm, kc ** 2 * dv])
    rows = np.flatnonzero(D.has_mag & D.has_c)
    for p in range(0, len(rows), 3000):
        k = rows[p:p + 3000]
        v, mc, kc, lo, hi = V[5, k], m[2, k], D.kc[k], D.clo[k], D.chi[k]
        t, b = np.sqrt(v), V[2, k] / v
        a0, b0 = np.maximum(lo, np.minimum(mc, hi) - 7 * t), np.minimum(hi, np.maximum(mc, lo) + 7 * t)
        S2 = D.w2[k] + V[0, k] - V[2, k] * b
        S = np.sqrt(S2)
        # The step of the limit in colour is S / |kc + b| wide: enough nodes for that and for the normal law.
        x, w = _legendre(int(np.ceil(np.clip(8 * np.sqrt(np.max((b0 - a0) * np.maximum(1 / t, np.abs(kc + b) / S))), 24, 200))))
        c = a0[:, None] + (b0 - a0)[:, None] * (x + 1) / 2
        d = c - mc[:, None]
        Q = ((D.A[k] - m[0, k])[:, None] - kc[:, None] * c - b[:, None] * d) / S[:, None]
        lq = log_ndtr(Q)
        l = lq + np.log(w) - 0.5 * d * d / v[:, None] + (np.log((b0 - a0) / 2 / t) - HALF_LOG_2PI)[:, None]
        lp[k], share = _mix_rows(l)
        h = share * np.exp(-0.5 * Q * Q - HALF_LOG_2PI - lq)
        r1, rQ, rd, d1, d2 = h.sum(1), (h * Q).sum(1), (h * d).sum(1), (share * d).sum(1), (share * d * d).sum(1)
        z = np.zeros_like(t)
        G[:, k] = np.array([-r1 / S, z, d1 / v + b * r1 / S, -0.5 * rQ / S2, z, b * rQ / S2 - rd / (v * S), z, z,
                            0.5 * (d2 / v - 1) / v + b * rd / (v * S) - 0.5 * b * b * rQ / S2])
    for on, lo, hi, i, g, j in ((D.has_c & ~D.has_mag, D.clo, D.chi, 2, 8, 5), (D.has_x, D.xlo, D.xhi, 1, 6, 3)):
        k = np.flatnonzero(on)
        if len(k):
            l, dm, dv = _window_part(lo[k], hi[k], m[i, k], V[j, k])
            lp[k] += l
            G[i, k] += dm
            G[g, k] += dv
    return lp, G


def _window_part(lo, hi, m, v):
    """ln of the part of N(m, v) between lo and hi, and its derivatives with respect to m and v."""
    t = np.sqrt(v)
    a, b = (lo - m) / t, (hi - m) / t
    l = _log_window(a, b)
    pa, pb = np.exp(-0.5 * a * a - HALF_LOG_2PI - l), np.exp(-0.5 * b * b - HALF_LOG_2PI - l)
    return l, (pa - pb) / t, 0.5 * (np.where(np.isfinite(a), a, 0) * pa - np.where(np.isfinite(b), b, 0) * pb) / v


def _mix_rows(l):
    """ln of the sum of exp(l) along the last axis, and the share of every term."""
    top = l.max(-1)
    p = np.exp(l - top[..., None])
    s = p.sum(-1)
    return top + np.log(s), p / s[..., None]


# ------------------------------------------------------------------ data, parameters, likelihood
def _true_host(x, noise, sample, mean_noise, weight=None):
    """Mean and covariance of the true host values given the measured x (n, q) with covariance noise, for a normal population
    whose observed values are sample.  Every variable helps: with one known well, a noisy one that follows it is known better.
    weight: of the rows of sample, when a supernova brings several candidate hosts."""
    sd = sample.std(0) if weight is None else np.sqrt(np.average((sample - np.average(sample, 0, weight)) ** 2, 0, weight))
    sd = np.where(sd > 0, sd, 1.0)                                # a variable that is constant in this survey stays as it is
    S, N, ss = np.cov((sample / sd).T, bias=True, aweights=weight).reshape(len(sd), -1), mean_noise / np.outer(sd, sd), np.outer(sd, sd)
    v, U = np.linalg.eigh(S)
    v = np.where(v > 1e-9, v, 0.0)
    half, back = (U * np.sqrt(v)) @ U.T, (U * np.where(v > 0, 1 / np.sqrt(np.where(v > 0, v, 1)), 0)) @ U.T
    w, W = np.linalg.eigh(back @ N @ back)                        # observed = true + noise; the true part keeps at least 5 % of the variance
    T = half @ (W * np.clip(1 - w, 0.05, None)) @ W.T @ half
    G = T @ np.linalg.pinv(T + noise / ss, hermitian=True)
    mean = sample.mean(0) if weight is None else np.average(sample, 0, weight)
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


class _Basis:
    """The columns B_j(h, z) that every local quantity follows, value = q0 + sum_j s_j B_j: see host_basis in fit.  Called with
    the raw host values (q, rows) and the redshifts it returns the columns (J, rows)."""

    def __init__(self, spec="linear", q=0, host_names=None, is_class=False):
        self.spec, self.kind, self.args = spec, spec, ()
        if not isinstance(spec, str) and not callable(spec):
            self.kind, *args = spec
            self.args = tuple(float(a) for a in args)
        if not callable(spec) and self.kind not in ("linear", "step", "hinge", "with_z"):
            raise ValueError("host_basis is 'linear', ('step', value), ('hinge', value, ...), ('with_z', z0) or a function B(h, z)")
        self.linear, self.knots, self.needs_z = not callable(spec) and self.kind == "linear", (), self.kind == "with_z"
        self.host_names, raw = host_names, list(host_names) if host_names is not None else ["h"] if q == 1 else [str(j) for j in range(q)]
        self.names = host_names                                   # linear: _Layout has its own default names
        if self.linear:
            if self.args:
                raise ValueError("'linear' takes no value")
            return
        if not q:
            raise ValueError("host_basis needs host, or p_low")
        if not callable(spec):
            if len(raw) != q:
                raise ValueError(f"{q} host variables but {len(raw)} names")
            if not np.isfinite(self.args).all() or (len(self.args) != 1 if self.kind == "with_z" else not self.args or (np.diff(self.args) <= 0).any()):
                raise ValueError(f"{self.kind} needs {'one redshift z0' if self.kind == 'with_z' else 'increasing host values'}")
        if self.kind in ("step", "hinge"):
            if q != 1 or is_class:
                raise ValueError(f"{self.kind} needs one continuous host variable; for several write a function B(h, z)")
            self.knots, (h,) = self.args, raw
            self.names = [f"{h}<{k:g}" for k in self.knots] if self.kind == "step" else [h] + [f"{h}>{k:g}" for k in self.knots]
        elif self.kind == "with_z":
            self.names = [*raw, "z", *(f"{h} z" for h in raw)]

    def __call__(self, h, z=None):
        if self.linear:
            return h
        if self.needs_z and z is None:
            raise ValueError("this host_basis needs the redshifts: give z")
        if self.kind == "step":
            return np.array([(h[0] < k).astype(float) for k in self.knots])
        if self.kind == "hinge":
            return np.array([h[0], *(np.maximum(h[0] - k, 0) for k in self.knots)])
        z = np.broadcast_to(floats(np.nan if z is None else z), h.shape[1:])
        if self.kind == "with_z":
            return np.concatenate([h, (z - self.args[0])[None], h * (z - self.args[0])])
        B = np.asarray(self.spec(h.T, z), float)
        if B.ndim != 2 or len(B) != h.shape[1] or not np.isfinite(B).all():
            raise ValueError(f"host_basis returned shape {B.shape}, need finite numbers of shape ({h.shape[1]}, columns)" + "; z is missing" * bool(np.isnan(z).any()))
        if self.names is None:
            self.names = [str(j) for j in range(B.shape[1])]
        if len(self.names) != B.shape[1]:
            raise ValueError(f"host_basis returned {B.shape[1]} columns but there are {len(self.names)} host_names")
        return B.T


def _cells(m, s, knots, n_node):
    """Nodes for a normal host value (mean m, sd s) and a function with a jump or a bend at the knots: the normal is cut there, and every
    piece holds n_node = 1 node (its mean) or 2 (mean -+ sd: exact mean and variance).  Returns (index, value, log weight)."""
    e = np.concatenate([[-np.inf], knots, [np.inf]])
    lo, hi = e[:-1], e[1:]
    sure = s <= 0
    t = np.where(sure, 1.0, s)[:, None]
    a, b = (lo - m[:, None]) / t, (hi - m[:, None]) / t
    lw = np.where(sure[:, None], np.where((m[:, None] >= lo) & (m[:, None] < hi), 0.0, -np.inf), _log_window(a, b))
    i, j = np.nonzero(lw > np.log(1e-9))
    a, b, W, lo, hi, t = a[i, j], b[i, j], np.exp(lw[i, j]), lo[j], hi[j], s[i]
    pa, pb = np.exp(-0.5 * a * a - HALF_LOG_2PI) / W, np.exp(-0.5 * b * b - HALF_LOG_2PI) / W
    d = np.where(t > 0, pa - pb, 0.0)
    with np.errstate(invalid="ignore"):
        v = 1 + np.where(np.isfinite(a), a, 0) * pa - np.where(np.isfinite(b), b, 0) * pb - d * d
    mean, sd = np.clip(m[i] + t * d, lo, hi), t * np.sqrt(np.clip(v, 0, 1))
    if n_node == 1:
        return i, mean, lw[i, j]
    split = np.where(t > 0, 2, 1)
    k = np.repeat(np.arange(len(i)), split)
    sign = np.where(np.diff(k, prepend=-1) > 0, -1.0, 1.0) * (split[k] == 2)
    return i[k], np.clip(mean[k] + sign * sd[k], lo[k], hi[k]), lw[i, j][k] - np.log(split[k])


class _Data:
    """Supernovae, their rows and the survey selection.  A supernova has one slot per alternative (alt=; one without), and a slot has one
    row per node of the host value."""

    def __init__(self, mB, x1, c, cov, mu=None, sigma_mu=0.0, host=None, host_err=None, p_low=None, groups=None, selection=None,
                 host_prior="normal", n_host=3, check=True, z=None, alt=None, host_basis="linear", host_names=None, p_ia=None, templates=None):
        self.y = np.array([floats(a) for a in (mB, x1, c)])
        if self.y.ndim != 2 or not self.y.shape[1]:
            raise ValueError("mB, x1 and c must be nonempty one-dimensional columns of equal length")
        self.n = n = self.y.shape[1]
        alt = {} if alt is None else {k: v for k, v in alt.items() if v is not None}
        twice = [k for k, v in (("mu", mu), ("host", host), ("p_low", p_low), ("host_err", host_err)) if k in alt and v is not None]
        if twice:
            raise ValueError(f"{twice} given twice: alt holds the values of every alternative, so leave them out (mu=None ...)")
        if mu is None and "mu" not in alt:
            raise ValueError("give mu, the distance modulus of every supernova, or alt with mu")
        self._slots(alt)
        self.smu = np.broadcast_to(floats(mu), (n,))[self.so].copy() if mu is not None else self.alt["mu"]
        self.mu = self.smu if self.S == n and not alt else self.mean(self.smu - (self.alt["dy"][0] if "dy" in self.alt else 0.0))
        sigma_mu = np.broadcast_to(floats(sigma_mu), (n,))
        if (sigma_mu < 0).any():
            raise ValueError("sigma_mu must be nonnegative")
        self.v = sigma_mu ** 2
        self.cov = floats(cov)
        if self.cov.shape != (n, 3, 3):
            raise ValueError(f"cov must have shape ({n}, 3, 3) in (mB, x1, c) order")
        check_covariance(self.cov)
        self.C = np.array([self.cov[:, i, j] for i, j in SIX])
        self.g = np.zeros(n, int).astype(str) if groups is None else row_labels(groups, n, "groups").astype(str)
        self.groups = sorted(set(self.g.tolist()))
        self.gi = np.searchsorted(self.groups, self.g)
        by_slot = bool({"host", "p_low"} & set(self.alt))         # the host values: one per supernova, or one per alternative
        host, host_err, p_low = (self.alt.get(k, v) for k, v in (("host", host), ("host_err", host_err), ("p_low", p_low)))
        m = self.S if by_slot else n
        if host is not None and p_low is not None:
            raise ValueError("give host or p_low, not both; for a class you are sure of, pass a 0/1 column in host")
        if host is None and host_err is not None:
            raise ValueError("host_err needs host; for a class include the uncertainty in p_low")
        bad = ~(np.isfinite(self.y).all(0) & np.isfinite(self.mu) & np.isfinite(self.v))
        lost = lambda k: k if len(k) == n else np.bincount(self.so, k, n) > 0                   # noqa: E731
        if host is not None:
            if np.ndim(host) not in (1, 2) or len(host) != m or np.size(host) == 0:
                raise ValueError(f"host must have shape ({n},) or ({n}, q)")
            host = floats(host).reshape(m, -1)
            e = floats(0.0 if host_err is None else host_err)
            if by_slot and e.shape == (n,) and "host_err" not in self.alt:
                e = e[self.so]
            host_err = np.broadcast_to(e[:, None] if e.shape == (m,) else e, host.shape).copy()
            if (host_err < 0).any():
                raise ValueError("host_err must be nonnegative")
            bad |= lost(~(np.isfinite(host).all(1) & np.isfinite(host_err).all(1)))
        if p_low is not None:
            p_low = np.broadcast_to(floats(p_low), (m,)).copy()
            bad |= lost(~((p_low >= 0) & (p_low <= 1)))
        self.basis = _Basis(host_basis, 1 if p_low is not None else 0 if host is None else host.shape[1], host_names, p_low is not None)
        self.z = None if z is None else np.broadcast_to(floats(z), (n,))
        self.sz = self.alt["z"] if "z" in self.alt else None if z is None else self.z[self.so]
        self._kinds(p_ia, templates)
        if self.basis.needs_z:
            if self.sz is None:
                raise ValueError("this host_basis needs the redshifts: give z")
            bad |= np.bincount(self.so, ~np.isfinite(self.sz), n) > 0
        if bad.any():
            raise ValueError(f"{int(bad.sum())} rows have a masked value, a value that is not finite, or p_low outside 0 to 1: remove them first")
        self._selection(selection, check)
        self.host_prior = host_prior
        self._rows(host, host_err, p_low, by_slot, host_prior, n_host, check)

    def _kinds(self, p_ia, templates):
        """odds: ln[p / (1 - p)] of the probability to be type Ia, infinite where it is certain, nan where it is not known.  T: the templates,
        one per alternative (S, 3, templates)."""
        self.typed, self.T = p_ia is not None, None
        p = np.broadcast_to(floats(np.nan if p_ia is None else p_ia), (self.n,))
        if ((p < 0) | (p > 1)).any():
            raise ValueError("p_ia must lie between 0 and 1 (nan: not known)")
        with np.errstate(divide="ignore"):
            self.odds = np.log(p) - np.log1p(-p)
        if templates is not None:
            T = floats(templates)
            K = self.K_alt if self.given else None
            if not (T.ndim == 3 and T.shape[:2] == (self.n, 3) or K and T.ndim == 4 and T.shape[:3] == (self.n, K, 3)) or not T.shape[-1]:
                raise ValueError(f"templates have shape {T.shape}, need ({self.n}, 3, templates)" + f", or ({self.n}, {K}, 3, templates) with one per alternative" * bool(K))
            self.T = T[self.so] if T.ndim == 3 else T[self.so, self.sk]
            if not np.isfinite(self.T).all():
                raise ValueError("templates must be finite")

    def _slots(self, alt):
        """Alternatives as flat columns in the order of the supernovae: so supernova, sk number of the alternative, slw log weight."""
        n = self.n
        self.given, self.alt, self.so, self.sk, self.slw = alt, {}, np.arange(n), np.zeros(n, int), np.zeros(n)
        if alt:
            wrong = sorted(set(alt) - set(ALTERNATIVE))
            if wrong or "weight" not in alt:
                raise ValueError(f"alt has keys {sorted(ALTERNATIVE)}, weight among them" + (f"; not understood: {wrong}" if wrong else ""))
            w = floats(alt["weight"])
            if w.ndim != 2 or len(w) != n:
                raise ValueError(f"alt['weight'] must have shape ({n}, alternatives)")
            if (w < 0).any() or np.isinf(w).any():
                raise ValueError("alt['weight'] must not be negative or infinite; nan marks an empty slot")
            total = np.nansum(w, 1)
            if not (total > 0).all():
                raise ValueError(f"{int((~(total > 0)).sum())} supernovae have no alternative with a positive weight")
            use = w > 0
            self.so, self.sk = np.nonzero(use)
            self.slw = np.log(w[use] / total[self.so])
            for k, axes in ALTERNATIVE.items():
                if k in alt and k != "weight":
                    a = floats(alt[k])
                    if a.shape[:2] != w.shape or (axes is not None and a.shape[2:] != axes):
                        raise ValueError(f"alt['{k}'] has shape {a.shape}, need {(*w.shape, *(axes or ()))}")
                    a = a[use]
                    if not np.isfinite(a).all():
                        raise ValueError(f"alt['{k}'] is not finite where the weight is positive")
                    self.alt[k] = a
            if "cov_add" in self.alt:
                check_covariance(self.alt["cov_add"])
                self.alt["cov_add"] = np.array([self.alt["cov_add"][:, i, j] for i, j in SIX])
            if "dy" in self.alt:
                self.alt["dy"] = self.alt["dy"].T
            self.K_alt = w.shape[1]
        self.S = len(self.so)

    def mean(self, a):
        """Mean over the alternatives of each supernova (last axis: slots)."""
        a = a * np.exp(self.slw)
        return a if self.S == self.n else np.add.reduceat(a, np.flatnonzero(np.diff(self.so, prepend=-1)), axis=-1)

    def _selection(self, selection, check):
        s = {} if selection is None else {str(u): q for u, q in selection.items()}
        if set(s) <= set(SELECTION):
            s = {u: s for u in self.groups}
        miss = [u for u in self.groups if u not in s]
        if miss:
            raise ValueError(f"no selection for {miss}: give one dict with keys {sorted(SELECTION)}, or one such dict per group")
        self.sel = {u: {**SELECTION, **(s[u] or {})} for u in self.groups}
        a, win = {k: np.empty(self.n) for k in ("m_lim", "width", "k_c")}, np.empty((4, self.n))
        for u, q in self.sel.items():
            if set(q) != set(SELECTION):
                raise ValueError(f"unknown selection keys {sorted(set(q) - set(SELECTION))}")
            rows = self.g == u
            for k in a:
                if np.ndim(q[k]):                                 # one value per supernova: of the whole table, or of this survey
                    v = floats(q[k])
                    if v.shape == (self.n,):
                        v = v[rows]
                    if v.shape != (rows.sum(),):
                        raise ValueError(f"selection {k} has shape {v.shape}: give one number, or one per supernova")
                    q[k] = np.full(self.n, np.nan)
                    q[k][rows] = v
                    a[k][rows] = v
                else:
                    a[k][rows] = q[k]
            lim, wid, kco = (a[k][rows] for k in ("m_lim", "width", "k_c"))
            if not (np.isfinite(lim) | np.isposinf(lim)).all() or not np.isfinite(kco).all():
                raise ValueError("selection needs a finite m_lim (or +inf for no limit) and a finite k_c")
            if not np.isfinite(wid).all() or (wid < 0).any():
                raise ValueError("selection width must be finite and nonnegative")
            for i, name in enumerate(("c_window", "x1_window")):
                q[name] = _window(name, q[name])
                win[2 * i:2 * i + 2, rows] = np.array(q[name] or (-np.inf, np.inf))[:, None]
        self.lim, self.wid, self.kco = a["m_lim"], a["width"], a["k_c"]
        has = np.isfinite(self.lim)                               # what fit_selection keeps: differences of the limits from their mean, ratios of the widths
        self.dlim, mean = self._from_mean(self.lim, has), self.wid - self._from_mean(self.wid, has)
        self.rwid = np.where(mean > 0, self.wid / np.where(mean > 0, mean, 1), 1.0)
        self.windows = clo, chi, xlo, xhi = tuple(win)
        if check:
            out = (self.y[2] < clo) | (self.y[2] > chi) | (self.y[1] < xlo) | (self.y[1] > xhi) | ((self.wid == 0) & (self.y[0] + self.kco * self.y[2] > self.lim))
            if out.any():
                raise ValueError(f"{int(out.sum())} rows lie outside the selection you state (window, or a sharp limit): cut them first")

    def _from_mean(self, a, has):
        """Column a minus its mean over the rows of the same survey that have a limit; exactly 0 where all are equal."""
        o = np.zeros(self.n)
        for j in range(len(self.groups)):
            k = (self.gi == j) & has
            if k.any() and np.ptp(a[k]) > 0:
                o[k] = a[k] - a[k].mean()
        return o

    def _rows(self, host, host_err, p_low, by_slot, prior, n_host, check):
        n, S, so = self.n, self.S, self.so
        level = np.arange(S) if by_slot else so                   # which host value a slot takes
        self.hs, self.h_obs, self.h_obs_err = np.ones(0), host, host_err
        self.q_raw, self.h_mean, self.h_root, self.p, self.sp = 0, np.zeros((S, 0)), np.zeros((S, 0, 0)), None, None
        slot, H, lw = np.arange(S), np.zeros((S, 0)), self.slw
        basis = self.basis
        if p_low is not None:
            self.q_raw, self.sp = 1, p_low[level]
            self.p = self.mean(p_low) if by_slot else p_low
            k1, k0 = self.sp > 1e-9, self.sp < 1 - 1e-9
            slot = np.concatenate([slot[k0], slot[k1]])
            H = np.concatenate([np.zeros(k0.sum()), np.ones(k1.sum())])[:, None]
            lw = self.slw[slot] + np.concatenate([np.log1p(-self.sp[k0]), np.log(self.sp[k1])])
            self.hs = np.array([max(np.sqrt(np.mean(self.p) * (1 - np.mean(self.p))), 0.05)])
        elif host is not None:
            self.q_raw, m = host.shape[1], host.copy()
            weight = np.exp(self.slw) if by_slot else None
            self.hs = host.std(0) if weight is None else np.sqrt(np.average((host - np.average(host, 0, weight)) ** 2, 0, weight))
            if basis.linear and check:
                self._check_columns(host.T, self.hs, np.average(host, 0, weight))
            if prior not in ("normal", "flat"):
                raise ValueError("host_prior is 'normal' or 'flat'")
            noise = np.zeros((len(m), self.q_raw, self.q_raw))
            noise[:, np.arange(self.q_raw), np.arange(self.q_raw)] = host_err ** 2
            raw = noise.copy()
            if prior == "normal":                                             # the true values given ALL measured ones, normal population per survey
                g = self.g[so] if by_slot else self.g
                for u in self.groups:
                    k_ = g == u
                    k = k_ if k_.sum() >= 30 else np.ones(len(m), bool)
                    w = None if weight is None else weight[k]
                    m[k_], noise[k_] = _true_host(host[k_], raw[k_], host[k], np.average(raw[k], 0, w), w)
            r = int((host_err > 0).any(0).sum())                              # directions with an error: the largest ones of the covariance
            v, U = np.linalg.eigh(noise)
            root = (U * np.sqrt(np.maximum(v, 0))[:, None, :])[:, :, self.q_raw - r:]
            self.h_mean, self.h_root = m[level], root[level]
            if by_slot:
                self.h_obs, self.h_obs_err = self.mean(host.T).T, self.mean(host_err.T).T
            if basis.knots:
                slot, H, l = _cells(self.h_mean[:, 0], np.abs(self.h_root[:, 0, 0]) if r else np.zeros(S), basis.knots, 1 if basis.kind == "step" else 2)
                H, lw = H[:, None], self.slw[slot] + l
            else:
                x, w = np.polynomial.hermite_e.hermegauss(n_host)
                H = self.h_mean
                for j in range(r):
                    slot, lw = np.repeat(slot, n_host), np.repeat(lw, n_host) + np.tile(np.log(w / w.sum()), len(lw))
                    H = np.repeat(H, n_host, 0) + np.tile(x, len(H))[:, None] * self.h_root[slot, :, j]
        o = np.argsort(slot, kind="stable")
        self.slot, self.H, self.lw = slot[o], H[o].T, lw[o]
        self.obj = i = so[self.slot]
        self.N = len(o)
        self.start = np.flatnonzero(np.diff(self.obj, prepend=-1))
        if not basis.linear:
            self.H = basis(self.H, None if self.sz is None else self.sz[self.slot])
            p = np.exp(self.lw) / n
            mean = self.H @ p
            self.hs = np.sqrt((self.H - mean[:, None]) ** 2 @ p)
            if check:
                self._check_columns(self.H, np.where(self.hs < 1e-9, 0.0, self.hs), mean)
            self.hs = np.where(np.isin(self.H, (0, 1)).all(1), np.maximum(self.hs, 0.05), np.where(self.hs > 0, self.hs, 1.0))
        self.q = len(self.H)
        self.Hm = self.sum(self.H * np.exp(self.lw))              # mean host columns of every supernova
        dy = self.alt["dy"][:, self.slot] if "dy" in self.alt else None
        self.kc = self.kco[i]
        self.clo, self.chi, self.xlo, self.xhi = (w_[i] for w_ in self.windows)
        self.has_mag, self.has_c, self.has_x = np.isfinite(self.lim)[i], np.isfinite(self.clo) | np.isfinite(self.chi), np.isfinite(self.xlo) | np.isfinite(self.xhi)
        widths = [self.y[1][self.gi == j] for j in range(len(self.groups))]
        center = np.array([x.mean() for x in widths])[self.gi[i]]
        sd = np.array([x.std() for x in widths])[self.gi[i]]
        half = np.minimum(self.xhi - center, center - self.xlo)
        self.tight = self.has_x & ((half <= TIGHT * sd) | np.isinf(self.xhi - self.xlo)) if check else np.zeros(self.N, bool)
        self.Cr, self.vr, self.off = self.C[:, i], self.v[i], self.smu[self.slot]
        self.y0 = np.array([self.y[0][i] - self.off, self.y[1][i], self.y[2][i]])
        if dy is not None:                                        # the rows hold y + dy, the values at the redshift of that alternative; the cuts were made on y
            self.y0 += dy
            self.off = self.off - dy[0] - self.kc * dy[2]
            self.clo, self.chi, self.xlo, self.xhi = self.clo + dy[2], self.chi + dy[2], self.xlo + dy[1], self.xhi + dy[1]
        self.Ur = None                                            # the part of Cr that is no light-curve error
        if "cov_add" in self.alt:
            self.Ur = self.alt["cov_add"][:, self.slot]
            self.Cr = self.Cr + self.Ur
        self.any_sel = bool((self.has_mag | self.has_c | self.has_x).any())
        self.limit(self.lim, self.wid)

    @staticmethod
    def _check_columns(H, sd, mean):
        if (sd == 0).any():
            raise ValueError("a host variable has the same value in every row")
        if (~np.isin(H, (0, 1)).all(1) & (np.abs(mean) > 3 * sd)).any():          # a rare class is no reason to complain
            raise ValueError("centre the host variable first, for example log M - 10: M, R0, lt0 and mc0 are values at host = 0")

    def limit(self, lim, wid):
        """Set the magnitude limit and its width (per supernova)."""
        self.A, self.w2 = lim[self.obj] - self.off, (wid ** 2)[self.obj]
        k = np.isfinite(lim) & (wid > 0)
        self.arg = np.where(k, (lim - self.y[0] - self.kco * self.y[2]) / np.where(k, wid, 1.0), np.inf)
        self.has_lim = k

    def large(self):
        return self.n > LARGE

    def sum(self, a):
        """Sum over the rows of each supernova (last axis)."""
        return a if self.N == self.n else np.add.reduceat(a, self.start, axis=-1)

    def parts(self):
        """(slice of supernovae, the data of these) in pieces of about BLOCK rows."""
        return [(slice(None), self)] if self.N <= BLOCK else self.pieces()

    def pieces(self):
        return self.split(np.searchsorted(self.start, np.arange(BLOCK, self.N, BLOCK)))

    def split(self, at):
        """(slice of supernovae, the data of these), cut at the supernova numbers at."""
        edge, row = np.unique([0, *at, self.n]), np.append(self.start, self.N)
        o = []
        for a, b in zip(edge[:-1], edge[1:]):
            r = slice(row[a], row[b])
            o.append((slice(a, b), self.piece(slice(a, b), r, slice(self.slot[r.start], self.slot[r.stop - 1] + 1))))
        return o

    def piece(self, s, r, q):
        """The data of the supernovae s with rows r and alternatives q (slices or masks): all that the likelihood and _start use."""
        d = object.__new__(_Data)
        number = lambda a: np.cumsum(np.diff(a, prepend=a[:1]) != 0)                                                   # noqa: E731
        d.obj, d.so, d.slot, d.groups, d.q, d.any_sel = number(self.obj[r]), number(self.so[q]), number(self.slot[r]), self.groups, self.q, self.any_sel
        d.start, d.N, d.n, d.S = np.flatnonzero(np.diff(d.obj, prepend=-1)), len(d.obj), int(d.obj[-1]) + 1, len(d.so)
        for keys, cut in ((("mu", "gi", "arg", "has_lim", "odds", "lim", "wid", "kco", "dlim", "rwid", "v"), s), (("y", "C", "Hm"), (slice(None), s)),
                          (("lw", "kc", "clo", "chi", "xlo", "xhi", "has_mag", "has_c", "has_x", "tight", "vr", "A", "w2", "off"), r),
                          (("H", "Cr", "Ur", "y0"), (slice(None), r)), (("sz", "T"), q)):
            for k in keys:
                a = getattr(self, k)
                setattr(d, k, None if a is None else a[cut])
        return d


class _Layout:
    """Names of all parameters and how each supernova's local quantities follow from them: value = base + slope . host."""

    def __init__(self, q, groups, depends=DEPENDS, per_group=PER_GROUP, fit_selection=(), host_names=None, dust_shape=1, basis=None, other=None,
                 fit_errors=(), templates=None):
        if dust_shape not in range(1, 11):
            raise ValueError("dust_shape is a whole number from 1 (exponential) to 10")
        self.dust_shape, self.basis = int(dust_shape), basis or _Basis()
        words = [w for _, _, w in _LOCAL if w]
        wrong = [w for w in depends if w not in words] + [w for w in per_group if w not in _BASE or w in ("m_lim", "lw")] \
            + [w for w in fit_selection if w not in ("m_lim", "width")]
        fit_errors = (fit_errors,) if isinstance(fit_errors, str) else tuple(fit_errors)
        if wrong:
            raise ValueError(f"unknown: {wrong}; depends takes {words}, per_group {[b for b, _, _ in _LOCAL]}, fit_selection m_lim and width")
        if set(fit_errors) - set(ERRORS) and fit_errors != ("all",):
            raise ValueError(f"fit_errors takes 'all', or some of {list(ERRORS)}")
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
        self.fit_errors, self.other, self.templates = tuple(k for k in ("all", *ERRORS) if k in fit_errors), other, templates
        self.i_err = np.array([[add("le" + tag(u), "le") for u in self.groups]] * 3 if self.fit_errors == ("all",) else       # one scale: three times the same parameter
                              [[add(ERRORS[k] + tag(u), ERRORS[k]) if k in fit_errors else -1 for u in self.groups] for k in ERRORS])
        self.i_t = np.array([add(f"t[{k}]", "t", j) for j, k in enumerate(templates["names"])], int) if templates else np.zeros(0, int)
        if other:
            self.i_other = np.array([add("other." + k, "other." + k) for k in OTHER])
            self.i_a = add("other.a", "other.a") if other["slope_z"] is not None else -1
            self.i_p = np.array([add(k, k) for k in ("p.A", "p.B")] if other["calibrate"] else [], int)
            self.i_q0 = np.array([add("other.q0" + tag(u), "other.q0") if u in other["free"] else -1 for u in self.groups])
            self.i_q = np.array([add("other.q" + (f"[{h}]" if h else ""), "other.q", j) for j, h in enumerate(self.host_names)] if q and (other["free"] or other["calibrate"]) else [], int)
        self.K = len(self.names)

    def table(self, column, hs):
        """Column of _BASE / _SLOPE for every parameter; slopes are per unit of the host variable.  0, 1: bounds, 2: typical error, 3: weak."""
        o = []
        for key, j in self.kind:
            if key in _SLOPE:
                a = _SLOPE[key]
                o.append((-a[0], a[0], a[1], a[2])[column] / hs[j])
            elif key == "t":
                o.append((-200, 200, 1, 10)[column] * self.templates["err"][j])
            else:
                o.append(_BASE[key][column])
        return np.array(o, float)

    def local(self, theta, gi, H):
        """The ten local quantities for objects of group index gi at host columns H (q, rows): self.basis(host values, z)."""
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


def _second_kind(other, D):
    """The options of other= with their defaults, and the surveys whose share of the second kind is fitted.  None: one kind of supernova."""
    if other is False or other is None and not D.typed:
        return None
    o = dict(start={}, slope_z=None, calibrate=False, prior="selected")
    if other is not None and other is not True:
        if not isinstance(other, dict) or set(other) - set(o) or set(other.get("start") or {}) - {"M", "x1", "c", "sd"}:
            raise ValueError(f"other is True or a dict with keys {list(o)}; start takes M, x1, c and sd = (mB, x1, c)")
        o |= {k: v for k, v in other.items() if v is not None}
    if o["prior"] not in ("selected", "before"):
        raise ValueError("prior of other is 'selected' or 'before'")
    if o["slope_z"] is False:
        o["slope_z"] = None
    if o["slope_z"] is not None:
        o["slope_z"] = float(o["slope_z"])
        if D.sz is None or not np.isfinite(D.sz).all():
            raise ValueError("slope_z needs the redshifts: give z")
    if o["calibrate"] and not np.isfinite(D.odds).any():
        raise ValueError("calibrate needs p_ia between 0 and 1: 0 and 1 are certain")
    if (D.odds == -np.inf).all():
        raise ValueError("p_ia is 0 for every supernova")
    if (D.odds == np.inf).all():
        return None
    unknown = np.isnan(D.odds)
    return o | {"free": [u for j, u in enumerate(D.groups) if (unknown & (D.gi == j)).any()]}


def _template_spec(D, names, prior):
    """names, a typical error (it scales the search) and the inverse covariance of the prior; None without templates."""
    if D.T is None:
        if names is not None or prior is not None:
            raise ValueError("template_names and template_prior need templates")
        return None
    J = D.T.shape[2]
    names = [str(j) for j in range(J)] if names is None else [str(k) for k in names]
    if len(names) != J or len(set(names)) != J:
        raise ValueError(f"{J} templates need {J} distinct names")
    size = np.sqrt((D.T ** 2).mean(0).T @ np.array([0.01, 0.02, 0.003]) ** -2.0)
    if not (size > 0).all():
        raise ValueError(f"templates {[k for k, q in zip(names, size) if not q > 0]} are zero for every supernova")
    err, prec = 1 / size, None
    if prior is not None:
        Q = floats(prior)
        Q = np.diag(np.broadcast_to(Q, (J,)) ** 2) if Q.ndim < 2 else Q
        if Q.shape != (J, J) or not np.isfinite(Q).all() or not np.allclose(Q, Q.T, rtol=1e-8) or not (np.diag(Q) > 0).all():
            raise ValueError(f"template_prior is one error, ({J},) errors, or a ({J}, {J}) covariance")
        sd = np.sqrt(np.diag(Q))
        if np.linalg.eigvalsh(Q / np.outer(sd, sd)).min() < 1e-10:
            raise ValueError("the covariance template_prior is singular: combine the templates that move together")
        err, prec = np.minimum(err, sd), np.linalg.inv(Q / np.outer(sd, sd)) / np.outer(sd, sd)
    return dict(names=names, err=err, prec=prec)


def _noise(theta, D, lay):
    """The covariance of the measured (mB, x1, c) for every row (6, rows): errors as stated, or times the fitted scales."""
    if not lay.fit_errors:
        return D.Cr
    k = _error_scale(theta, lay, D.gi)[:, D.obj]
    k = np.array([k[i] * k[j] for i, j in SIX])
    return k * D.Cr if D.Ur is None else k * (D.Cr - D.Ur) + D.Ur


def _error_scale(theta, lay, gi):
    """Factor of the stated errors of (mB, x1, c) for every supernova (3, n)."""
    return np.exp(np.where(lay.i_err < 0, 0.0, theta[lay.i_err]))[:, gi]


def _shift(theta, D, lay):
    """What the templates add to the mean of (mB - mu, x1, c), for every row."""
    return (D.T @ theta[lay.i_t]).T[:, D.slot] if lay.templates else 0.0


def _other_moments(theta, D, lay, C):
    """Mean of (mB - mu, x1, c) and covariance of the second kind for every row, with the noise C."""
    M, x, c, lsm, lsx, lsc, rho = theta[lay.i_other]
    sm, sx, sc, one = np.exp(lsm), np.exp(lsx), np.exp(lsc), np.ones(D.N)
    drift = theta[lay.i_a] * (D.sz[D.slot] - lay.other["slope_z"]) if lay.i_a >= 0 else 0.0
    return np.array([M * one + drift, x * one, c * one]), np.array([C[0] + sm ** 2 + D.vr, C[1], C[2] + rho * sm * sc, C[3] + sx ** 2, C[4], C[5] + sc ** 2])


def _log_odds(theta, D, lay, gi):
    """ln[p / (1 - p)] with p the probability to be type Ia: as stated, recalibrated, or from the fitted share."""
    o, mid, free = D.odds, np.isfinite(D.odds), np.isnan(D.odds)
    host = theta[lay.i_q] @ D.Hm if len(lay.i_q) else 0.0
    if len(lay.i_p):
        A, B = theta[lay.i_p]
        o = np.where(mid, A + B * np.where(mid, o, 0) - host, o)
    return np.where(free, -theta[lay.i_q0[gi]] - host, o)


def _pulls(theta, D, lay):
    """(mB minus its mean, given x1, c, distance and host) / its scatter there, for every supernova taken as type Ia.  Dust colour, host and alternatives are
    averaged over as the measured x1 and c allow.  The faint tail that a magnitude limit takes away is not taken out of mean and scatter."""
    parts = D.parts()
    if len(parts) > 1:
        return np.concatenate([_pulls(theta, d, lay) for _, d in parts])
    f = lay.local(theta, D.gi[D.obj], D.H)
    m, (V11, V12, V13, V22, V23, V33) = _moments(f, _noise(theta, D, lay), D.vr)
    m0, mx, mc = m + _shift(theta, D, lay)
    lt, R, shape = f[7], f[8], lay.dust_shape
    dx, dc, det = D.y0[1] - mx, D.y0[2] - mc, V22 * V33 - V23 ** 2
    A, B, lam = V22 / det, (V22 * dc - V23 * dx) / det, shape * np.exp(-lt)          # precision and mean / variance of c given x1 and E = 0
    k2, k3, s = (V12 * V33 - V13 * V23) / det, (V13 * V22 - V12 * V23) / det, np.sqrt(A)
    t = (B - lam) / s
    lm = _log_mills(t)
    rho = _ratios(t, lm, shape + 1)
    E1, E2 = rho[-2] / s, rho[-2] * rho[-1] / A                   # mean and mean square of the dust colour given x1 and c
    off, var = D.y0[0] - (m0 + R * E1 + k2 * dx + k3 * (dc - E1)), V11 - k2 * V12 - k3 * V13 + (R - k3) ** 2 * (E2 - E1 ** 2)
    if D.N > D.n:
        l = D.lw + shape * np.log(lam / s) - 0.5 * np.log(det) - 0.5 * (V33 * dx ** 2 - 2 * V23 * dx * dc + V22 * dc ** 2) / det + lm
        for j in range(1, shape):
            l = l + np.log(rho[j - 1] / j)
        w = _mix(l, D)[1]
        mean = D.sum(w * off)
        off, var = mean, D.sum(w * (var + (off - mean[D.obj]) ** 2))
    return off / np.sqrt(var)


def _mix(l, D):
    """ln of the sum of exp(l) over the rows of each supernova, and the share of every row in it."""
    if D.N == D.n:
        return l, np.ones_like(l)
    top = np.maximum.reduceat(l, D.start)
    p = np.exp(l - top[D.obj])
    s = np.add.reduceat(p, D.start)
    return top + np.log(s), p / s[D.obj]


def _alt_posterior(theta, D, lay, share=None):
    """Probability of every alternative given the light curve, (n, K): its share of the numerator of the likelihood.  share: of every row."""
    out = np.zeros((D.n, D.K_alt))
    out[D.so, D.sk] = np.bincount(D.slot, _evaluate(theta, D, lay, scores=True)[3] if share is None else share, D.S)
    return out


def _limits(theta, D, lay):
    """Magnitude limit and its width per supernova: as stated, or as fitted.  The fitted number is the mean over the survey; limits and widths
    that were stated per supernova keep their differences from the mean and their ratios to it."""
    lim, wid, has = D.lim, D.wid, np.isfinite(D.lim)
    if "m_lim" in lay.fit_selection:
        lim = theta[np.array(lay.i_lim)[D.gi]] + D.dlim
    if "width" in lay.fit_selection:
        wid = np.exp(theta[np.array(lay.i_wid)[D.gi]]) * D.rwid
    return np.where(has, lim, np.inf), np.where(has, wid, D.wid)


def _evaluate(theta, D, lay, w=None, scores=False, center=0.0, workers=None):
    """Negative log likelihood and gradient over all parameters.  With scores: ln L of each supernova, its gradient, its probability to be type Ia
    given the data, and the share of every row in its density.  w: weights of the supernovae.  center: of the template prior.
    workers: processes that hold the pieces of D (_workers), and the name of D there.  Pieces and order of the sum are the same with and without them."""
    if workers is not None:
        o = [q for k in [p.submit(_in_worker, theta, workers[1]) for p in workers[0]] for q in k.result()]
    else:
        if lay.fit_selection:
            D.limit(*_limits(theta, D, lay))
        o = [(s, _evaluate_part(theta, d, lay)) for s, d in D.parts()]
        if scores:
            return o[0][1] if len(o) == 1 else tuple(np.concatenate(q, -1) for q in zip(*(q[1] for q in o)))
        o = [(ll.sum(), S.sum(1)) if w is None else (ll @ w[s], S @ w[s]) for s, (ll, S, *_) in o]
    f, g = -sum(q[0] for q in o), -sum(q[1] for q in o)
    if lay.templates and lay.templates["prec"] is not None:
        d = theta[lay.i_t] - center
        p = lay.templates["prec"] @ d
        f, g[lay.i_t] = f + 0.5 * d @ p, g[lay.i_t] + p
    return float(f), g


def _evaluate_part(theta, D, lay):
    """ln L of every supernova, its gradient (parameters, supernovae), its probability to be type Ia given the data, and the share of every row in its density.

    A supernova with rows k (alternatives and host nodes) of weight w_k has L = S(y) sum_k w_k f_k(y + dy_k) / sum_k w_k P_k = S(y) A / B.  w_k is the
    probability of k BEFORE the survey selects, taken as the same for both kinds of supernovae.  S(y), the chance to keep the values that were
    measured, is the same for every row.  P_k is the kept fraction of the values y = (model of row k) - dy_k, so limit and windows are moved by dy_k (_Data._rows).
    With a second kind of density g_k and kept fraction Q_k, its sums are G = sum_k w_k g_k and Q = sum_k w_k Q_k.  p = P(type Ia | host, distance, classifier):
        among the supernovae that were kept     L = S(y) [p A / B + (1 - p) G / Q]
        among all that explode (prior "before") L = S(y) [p A + (1 - p) G] / [p B + (1 - p) Q]"""
    f = lay.local(theta, D.gi[D.obj], D.H)
    M, a, b, mx, lsx, mc, lsc, lt, R, lsi = f
    C, shift, i = _noise(theta, D, lay), _shift(theta, D, lay), D.obj
    m, V = _moments(f, C, D.vr)
    m = m + shift

    def both(density, selected):
        """(ln A, ln B) and their derivatives per row, already times the share of the row; and that share in A."""
        l, G = density
        l, r = _mix(l + D.lw, D)
        if selected is None:
            return l, 0.0, G * r, None, r
        l2, P = selected
        l2, r2 = _mix(l2 + D.lw, D)
        return l, l2, G * r, P * r2, r
    lA, lB, G, P, row = both(_log_density(D.y0 - m, V, R, lt, lay.dust_shape), _log_selected(D, m, V, R, lt, lay.dust_shape) if D.any_sel else None)
    if not lay.other:
        ll, p_ia, wide = lA - lB, np.ones(D.n), None
    else:
        m2, V2 = _other_moments(theta, D, lay, C)
        m2 = m2 + shift
        lG, lQ, O, Q, row2 = both(_log_normal(D.y0 - m2, V2), _normal_selected(D, m2, V2) if D.any_sel else None)
        odds = _log_odds(theta, D, lay, D.gi)
        l1, l0 = -np.logaddexp(0, -odds), -np.logaddexp(0, odds)
        if lay.other["prior"] == "before":
            top, low = np.logaddexp(l1 + lA, l0 + lG), np.logaddexp(l1 + lB, l0 + lQ)
            ll, p_ia, kept = top - low, np.exp(l1 + lA - top), np.exp(l1 + lB - low)
            e = p_ia - kept
        else:
            ll = np.logaddexp(l1 + lA - lB, l0 + lG - lQ)
            p_ia = kept = np.exp(l1 + lA - lB - ll)
            e = p_ia - np.exp(l1)
        G, O, row = G * p_ia[i], O * (1 - p_ia)[i], row * p_ia[i] + row2 * (1 - p_ia)[i]
        if D.any_sel:
            P, Q = P * kept[i], Q * (1 - kept)[i]
        wide = O - Q if D.any_sel else O
    G = G - P if D.any_sel else G
    ll = ll + log_ndtr(D.arg)
    sx2, sc2 = np.exp(2 * lsx), np.exp(2 * lsc)
    g1, g2, g3, G11, G12, G13, G22, _, G33, gR, gt = G
    d = np.array([g1, -mx * g1 + sx2 * (2 * a * G11 - G12), mc * g1 + sc2 * (2 * b * G11 + G13), g2 - a * g1, 2 * sx2 * (a * a * G11 - a * G12 + G22),
                  b * g1 + g3, 2 * sc2 * (b * b * G11 + b * G13 + G33), gt, gR, 2 * np.exp(2 * lsi) * G11])
    S, o = np.zeros((lay.K, D.n)), np.arange(D.n)
    per = D.sum(d)
    for k in range(10):
        if len(set(lay.base[k])) > 1:
            S[lay.base[k][D.gi], o] += per[k]
        else:
            S[lay.base[k, 0]] += per[k]
        for j in range(lay.q):
            if lay.slope[k, j] >= 0:
                S[lay.slope[k, j]] += D.sum(d[k] * D.H[j])
    if lay.fit_selection:
        rho = np.where(D.has_lim, np.exp(-0.5 * np.where(D.has_lim, D.arg, 0) ** 2 - HALF_LOG_2PI - log_ndtr(D.arg)), 0.0)
        wid = np.sqrt(D.w2[D.start])
        dm, dv = D.sum(P[0] + (Q[0] if lay.other else 0.0)), D.sum(P[3] + (Q[3] if lay.other else 0.0))
        if "m_lim" in lay.fit_selection:
            S[np.array(lay.i_lim)[D.gi], o] += np.where(D.has_lim, rho / wid + dm, 0.0)
        if "width" in lay.fit_selection:
            S[np.array(lay.i_wid)[D.gi], o] += np.where(D.has_lim, -rho * np.where(D.has_lim, D.arg, 0) - 2 * wid ** 2 * dv, 0.0)
    if lay.fit_errors or lay.templates:
        G = G[:9] if wide is None else G[:9] + wide               # what moves both kinds
    if lay.fit_errors:
        E = D.sum(G[3:] * (C if D.Ur is None else C - D.Ur))
        for k, n in enumerate(((2, 1, 1, 0, 0, 0), (0, 1, 0, 2, 1, 0), (0, 0, 1, 0, 1, 2))):
            if (lay.i_err[k] >= 0).any():
                S[lay.i_err[k][D.gi], o] += np.array(n) @ E
    if lay.templates:
        g = G[:3] if D.S == D.N else np.add.reduceat(G[:3], np.flatnonzero(np.diff(D.slot, prepend=-1)), axis=1)
        g = np.einsum("ks,skj->js", g, D.T)
        S[lay.i_t] += g if D.S == D.n else np.add.reduceat(g, np.flatnonzero(np.diff(D.so, prepend=-1)), axis=1)
    if lay.other:
        g1, g2, g3, G11, _, G13, G22, _, G33 = D.sum(wide)
        lsm, lsx, lsc, rho = theta[lay.i_other[3:]]
        sm, sc = np.exp(lsm), np.exp(lsc)
        S[lay.i_other] += np.array([g1, g2, g3, 2 * sm ** 2 * G11 + rho * sm * sc * G13, 2 * np.exp(2 * lsx) * G22, 2 * sc ** 2 * G33 + rho * sm * sc * G13, sm * sc * G13])
        if lay.i_a >= 0:
            S[lay.i_a] += D.sum(wide[0] * (D.sz[D.slot] - lay.other["slope_z"]))
        if len(lay.i_p):
            mid = np.isfinite(D.odds)
            S[lay.i_p] += np.array([e * mid, e * np.where(mid, D.odds, 0)])
        if lay.other["free"]:
            free = np.flatnonzero(np.isnan(D.odds))
            S[lay.i_q0[D.gi[free]], free] -= e[free]
        for j, k in enumerate(lay.i_q):
            S[k] -= np.where(np.isnan(D.odds) | bool(len(lay.i_p)) & np.isfinite(D.odds), e, 0) * D.Hm[j]
    return ll, S, p_ia, row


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
         "m_lim": np.nan, "lw": np.log(0.3), "p.B": 1.0, "other.q0": np.log(0.05)}
    if lay.other:
        q = {"M": np.median(D.y[0] - D.mu) + 0.7, "x1": -0.3, "c": 0.15, "sd": (0.7, 1.5, 0.15)} | (lay.other["start"] or {})
        v |= {"other.M": q["M"], "other.x1": q["x1"], "other.c": q["c"]} | dict(zip(("other.lsm", "other.lsx", "other.lsc"), np.log(q["sd"])))
    t = np.array([v.get(k, 0.0) for k, _ in lay.kind])
    own = np.eye(len(lay.groups))[D.gi]
    for i in range(len(lay.groups)):
        k = D.gi == i
        t[lay.base[5, i]] = mc = np.median(c[k] if "mc0" in lay.per_group else c) - 0.7 * tau
        t[lay.base[0, i]] = np.median(res[k]) + (R - be) * mc
        k = k & np.isfinite(D.lim)
        if lay.i_lim[i] >= 0:
            t[lay.i_lim[i]] = D.lim[k].mean()
        if lay.i_wid[i] >= 0:
            t[lay.i_wid[i]] = np.log(max(D.wid[k].mean(), 0.05))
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


def _information(fun, u, s, g=None):
    """Hessian of the negative log likelihood from central differences of the analytic gradient (steps in units of s).  With the gradient g at u:
    from one small step to one side, half the time.  The errors then differ by 1e-4 of themselves; small samples keep the wider, central step, because
    the number of quadrature nodes may change between two points."""
    h, H = 0.02 if g is None else 0.0005, np.empty((len(u), len(u)))
    for i in range(len(u)):
        e = np.zeros(len(u))
        e[i] = h * s[i]
        H[i] = (fun(u + e)[1] - fun(u - e)[1]) / (2 * e[i]) if g is None else (fun(u + e)[1] - g) / e[i]
    return 0.5 * (H + H.T)


def _invert(H, s):
    """Inverse of an information matrix.  Directions the data do not fix get a huge variance, never a small one."""
    if not len(s):
        return np.empty_like(H), False
    v, U = np.linalg.eigh(H * s[:, None] * s)
    C = (U / np.maximum(v, 1e-8)) @ U.T
    return C * s[:, None] * s, bool(v.min() > 1e-6)


def fit(mB, x1, c, cov, mu=None, *, host=None, host_err=None, p_low=None, sigma_mu=0.0, groups=None, selection=None, depends=DEPENDS,
        fixed=None, shared=None, per_group=PER_GROUP, fit_selection=(), cluster=None, host_names=None, host_prior="normal", n_host=3,
        dust_shape=1, n_start=2, warm=None, alt=None, host_basis="linear", z=None, p_ia=None, other=None, fit_errors=(), templates=None,
        template_prior=None, template_names=None, n_jobs=1):
    """Maximum likelihood of the model in the module docstring.  All arguments after mu are given by name.

    mB, x1, c  light-curve parameters; cov (n, 3, 3) their covariance, the full matrix; mu distance modulus from the redshift
    host       (n,) or (n, q) host variables, any units, centred (log M - 10, not log M).  A 0/1 column is a class.
    host_err   their errors: the likelihood is averaged over the true value.  host_prior "normal" takes it from all measured host
               variables and a normal population per survey; "flat" leaves the slopes too small by the reliability of the variable.
    n_host     nodes of that average, per variable with an error
    dust_shape 1: exponential dust colours.  2, 3 ... 10: gamma law of that shape with the same meaning of tau, fewer supernovae
               without dust.  It is not fitted: fit 1 and 2 and quote the change
    p_low      instead of host: probability of class 1 (standardize and measure use low mass = 1), 0 to 1
    host_basis what the quantities follow.  "linear": the host value itself.  ("step", k): 1 for hosts below k, 0 above, slope gamma[h<k].
               ("hinge", k): a line with a bend, gamma[h] below k and gamma[h] + gamma[h>k] above; more knots may follow.
               ("with_z", z0): slopes gamma[h], gamma[z], gamma[h z] of h, z - z0 and h (z - z0), also with p_low (h = 1 is class 1).  A
               function B(h (rows, q), z (rows,)) -> (rows, columns) with the column names in host_names.  B is taken at the TRUE host
               value: the average over host_err is cut at every knot of a step or hinge.  A function with a jump needs a larger n_host
    z          redshift per supernova, for a host_basis that uses it
    p_ia       probability of each supernova to be type Ia, 0 to 1: a second kind is then fitted too.  It is the probability AMONG THE SUPERNOVAE THAT
               THE SURVEY KEEPS, given the host, the distance and the classifier, but NOT given mB, x1 and c: these enter through the likelihood, and
               a classifier that has used them counts them twice.  Exactly 0 and 1 are certain (a spectrum).  nan: not classified, the share is
               fitted for these.  The likelihood is p x density / kept fraction of type Ia + (1 - p) x density / kept fraction of the others
    other      True: a second kind without p_ia, its share known from the shape of the distributions alone.  False: none.  Or a dict:
                 start      dict(M, x1, c, sd=(mB, x1, c)) to start from; default 0.7 mag fainter than the sample, -0.3, 0.15, (0.7, 1.5, 0.15)
                 calibrate  True: the odds of p_ia are off.  ln[p / (1 - p)] = p.A + p.B ln[p_ia / (1 - p_ia)] - other.q h.  other.q is there because a
                            classifier that sees only the light curve does not know that the other types prefer some hosts
                 slope_z    a redshift z0: the mean brightness of the second kind is other.M + other.a (z - z0).  Needs z
                 prior      "before": p_ia, or the fitted share, holds among all that explode.  Default "selected"
               Parameters: other.M, other.x1, other.c, other.sm, other.sx, other.sc (scatters), other.rho (correlation of mB and c).  Where the share
               is fitted: ln[share / (1 - share)] = other.q0 + other.q h; every survey has its own other.q0.  One normal law for all other types
    fit_errors "all": one factor err_scale for the stated errors of mB, x1 and c, per survey.  Or some of "mB", "x1", "c", each with its own factor
               err_scale_m, _x, _c.  Known only from stated errors that differ between supernovae, and only if ALL are wrong by the same factor
    templates  (n, 3, J), or (n, K, 3, J) with one per alternative: shifts of the means of (mB - mu, x1, c) with free amplitudes t[name], the same for both
               kinds: distance_templates, or d(mB, x1, c)/d(zero point) of every band.  template_names: J names
    template_prior  J errors or their (J, J) covariance, mean zero: the calibration uncertainty.  The errors of all parameters then hold it
    n_jobs     processes for the sum over supernovae, with the same result to the last digit.  They take a few seconds to start: worth it above some
               100,000 rows (supernovae x alternatives x host nodes).  A script needs the usual if __name__ == "__main__":
    alt        what is not known about each supernova, as K alternatives: dict(weight (n, K), mu (n, K), dy (n, K, 3), cov_add (n, K, 3, 3),
               host (n, K) or (n, K, q), host_err, p_low (n, K), z (n, K)).  Only weight must be there; nan or 0 marks an empty slot.  weight is
               the probability of the alternative BEFORE the survey selects, any scale; dy is added to (mB, x1, c), cov_add to cov.  What alt
               holds is not given a second time (mu=None).  See redshift_alternatives and merge_alternatives.  Time goes with n x K
    sigma_mu   distance error, mag (frames.sigma_mu_from_velocity).  For errors that leave the light curve alone.  An error of the redshift the
               light curve was fitted at also moves x1 and c: that is alt=redshift_alternatives(...)
    groups     survey of each supernova.  With several, every survey has its own M, mx0 and mc0, named M[survey] ...: a difference between
               surveys must not pass for one between hosts.  per_group=("M", "mx0", "mc0", "lt0") adds the amount of dust, and so on
    selection  dict(m_lim, width, k_c, c_window, x1_window), or {survey: dict}: the survey keeps a supernova with probability
               Phi[(m_lim - mB - k_c c) / width] if c and x1 lie inside their windows.  Leave out what does not apply.
               m_lim, width and k_c may hold one value per supernova (selection_from_depth makes them from limits in observed bands)
    depends    which quantities follow the host: "width", "colour", "dust", "dust_cost", "brightness" (all five by default),
               "width_scatter", "scatter"
    fixed      {parameter: value};  shared {parameter: other parameter}, e.g. {"R0": "beta"} for one colour slope
    fit_selection  ("m_lim",) or ("m_lim", "width"): fit them, starting from the values given.  With one value per supernova the mean is
               fitted, and the differences from it (for the width the ratios) stay
    cluster    name of the host galaxy, for errors that allow for two supernovae in one galaxy. Also used by bootstrap.
               Each row still contributes to the likelihood. Reconcile repeat observations of the same supernova before fitting.
    n_start    number of starting points; warm: a fit, or a dict of parameters, to start from instead.  With warm=f the variants you quote beside f
               (dust_shape=2, another m_lim, other errors) need less than half the time.  A new fit from its own starts is the better check for a second solution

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
      starts             nll reached from each start (for large samples: on the part that was used for the starts)
      p_ia_post, other_share  with a second kind: probability of each supernova to be type Ia, now given mB, x1 and c too, and the mean of 1 - that
      pull               (mB minus its expected value at this x1, c, distance and host) / its scatter, per supernova. notes counts those beyond 5
      alt_posterior      with alt: probability of every alternative given the light curve too, (n, K).  (alt_posterior * alt["z"]).sum(1) is the
                         mean redshift.  It describes the supernovae with the fitted model; it is no independent measurement
    The other keys (_data ...) carry what bootstrap, simulate, decompose and transfer need.
    With more than 4,000 supernovae the starts are tried on 2,000 of them, and the best goes on with all.  Where they disagree, or the fit leaves a parameter
    weak or at its edge, every start is tried with all supernovae too: there a part can lead to the lesser of two solutions.
    """
    D = _Data(mB, x1, c, cov, mu, sigma_mu, host, host_err, p_low, groups, selection, host_prior, n_host, z=z, alt=alt, host_basis=host_basis, host_names=host_names,
              p_ia=p_ia, templates=templates)
    D.cluster = _clusters(cluster, D.n)
    lay = _Layout(D.q, D.groups, depends, per_group, fit_selection, D.basis.names, dust_shape, D.basis, _second_kind(other, D), fit_errors,
                  _template_spec(D, template_names, template_prior))
    F = _Free(lay, fixed, shared)
    if fit_selection and not all(np.isfinite(D.lim[D.gi == i]).any() for i in range(len(D.groups))):
        raise ValueError("fit_selection needs a starting m_lim (and width) for every group")
    if "m_lim" in fit_selection and "width" not in fit_selection and (D.wid[np.isfinite(D.lim)] == 0).any():
        raise ValueError("fitting m_lim requires a positive width or fitting width as well")
    if warm is None and (not isinstance(n_start, (int, np.integer)) or n_start < 1):
        raise ValueError("n_start must be a positive integer")
    s, lo, hi, weak = (lay.table(j, D.hs)[F.index] for j in (2, 0, 1, 3))
    # A change of magnitude zero point moves M and its allowed range by the same amount.
    location = D.y[0] - D.mu + .14 * D.y[1] - 3.1 * D.y[2]
    for j, k in enumerate(F.index):
        if lay.kind[k][0] in ("M", "other.M"):
            shift = np.median(location[lay.base[0, D.gi] == k] if lay.kind[k][0] == "M" else location) - (lo[j] + hi[j]) / 2
            lo[j] += shift
            hi[j] += shift
    close = None                                                  # (parameters, covariance expected there, how far it may be) to search from
    if warm is not None and "_u" in warm:
        if warm["converged"] and not warm["at_bound"] and warm["names"] == F.names:
            close = warm["_u"], warm["cov"] * warm["n"] / D.n, 4.0
        warm = dict(zip(warm["names"], warm["_u"]))
    part, n_jobs = None, _jobs(n_jobs)
    if warm is None and D.large():                                # a part of the sample for the starts
        rng, k = np.random.default_rng(0), np.zeros(D.n, bool)
        for j in range(len(D.groups)):
            of = np.flatnonzero(D.gi == j)
            k[rng.permutation(of)[:max(int(np.ceil(N_START * len(of) / D.n)), 100)]] = True
        part = D.piece(k, k[D.obj], k[D.so])
    data = {"all": D} | ({"part": part} if part else {})
    workers = _workers(data, lay, n_jobs)
    fun = lambda u, name="all": _project(_evaluate(F.full(u), data[name], lay, workers=workers and (workers, name)), F)               # noqa: E731

    def limits(u0):
        return np.where(np.isfinite(lo), lo, u0 - 3.0), np.where(np.isfinite(hi), hi, u0 + 3.0)

    def search(name, first, count, ftol=1e-10):
        best, tried = None, []
        for v in range(count):
            u0 = _start(data[name], lay, v % 3)[F.index]
            u0 = u0 if first is None else np.array([first.get(k, q) for k, q in zip(F.names, u0)])
            a, b = limits(u0)
            u0 = np.clip(u0, a + 1e-3 * s, b - 1e-3 * s)
            with np.errstate(all="ignore"):
                r = _minimise(lambda u: fun(u, name), u0, a, b, s, ftol)
            tried.append(float(r.fun))
            if best is None or r.fun < best[0].fun:
                best = r, a, b
        return best, tried
    clear = lambda o: o["converged"] and agreed and not o["at_bound"] and not o["weak"]                               # noqa: E731
    tried, done, agreed = [], [], True
    try:
        if part is not None:                                      # all starts on the part, then one search with all of the sample from the best
            (r, _, _), tried = search("part", None, n_start, 1e-8)
            share, best, agreed = part.n / D.n, r.x, max(tried) - min(tried) < 0.1
            C, definite = _invert(_information(lambda u: fun(u, "part"), r.x, s, fun(r.x, "part")[1]) / share, s)
            close = (r.x, C, 4 / np.sqrt(share)) if definite else None
        if close is not None and not _near(close[0], *limits(close[0]), s).any():
            a, b = limits(close[0])
            r = _whitened(fun, close[0], fun(close[0])[1], close[1], a, b, s, gtol=0.002, reach=close[2])
            if np.isfinite(r.fun) and np.abs(r.jac).max() < 0.1 and not _near(r.x, a, b, s).any():
                done.append(_finish(r.x, r, tried or [float(r.fun)], D, lay, F, fun, s, a, b, weak))
                if clear(done[0]):
                    return done[0]
        # Small samples, and data that leave a direction flat, a parameter unmeasured or at its edge, or two solutions.  A part may mislead then: every
        # start with all rows after it, and the best of all.
        routes = [(warm, 1)] if warm is not None else [(dict(zip(F.names, best)), 1), (None, n_start)] if part is not None else [(None, n_start)]
        for first, count in routes:
            if first is not None and part is not None and done and done[0]["converged"]:
                continue                                          # that search has been made
            (r, a, b), found = search("all", first, count)
            done.append(_finish(r.x, r, tried if first is not None and part is not None else found, D, lay, F, fun, s, a, b, weak))
            if clear(done[-1]):
                return done[-1]
        return min(done, key=lambda o: o["nll"] - 0.01 * o["converged"])
    finally:
        for q in workers or ():
            q.shutdown(cancel_futures=True)


_HELD = {}                                    # what a worker process keeps between two calls


def _hold(**what):
    _HELD.update(what)


def _pool(n_workers, **what):
    """n_workers processes that hold what."""
    return ProcessPoolExecutor(n_workers, mp_context=get_context("spawn"), initializer=partial(_hold, **what))


def _workers(data, lay, n_jobs):
    """n_jobs processes, each with its share of the pieces of data, {name: _Data}; None for one."""
    if n_jobs == 1:
        return None
    lay = copy(lay)
    lay.basis, lay.templates = None, lay.templates and dict(lay.templates, prec=None)            # the prior of the templates is added once, not by every piece
    share = {k: np.array_split(np.arange(len(D.pieces())), n_jobs) for k, D in data.items()}
    return [_pool(1, lay=lay, **{k: [D.pieces()[j][1] for j in share[k][i]] for k, D in data.items()}) for i in range(n_jobs)]


def _in_worker(theta, name):
    lay, o = _HELD["lay"], []
    for d in _HELD[name]:
        if lay.fit_selection:
            d.limit(*_limits(theta, d, lay))
        with np.errstate(all="ignore"):
            ll, S = _evaluate_part(theta, d, lay)[:2]
        o.append((ll.sum(), S.sum(1)))
    return o


def _jobs(n_jobs):
    if not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    return int(n_jobs)


def _project(e, F):
    f, g = e
    if not np.isfinite(f) or not np.isfinite(g).all():
        return 1e20, np.zeros(F.T.shape[1])
    return f, F.T.T @ g


def _minimise(fun, u0, a, b, s, ftol=1e-10, maxiter=400):
    g = lambda z: (lambda f, d: (f, d * s))(*fun(u0 + s * z))     # noqa: E731
    r = minimize(g, np.zeros(len(u0)), jac=True, method="L-BFGS-B", bounds=list(zip((a - u0) / s, (b - u0) / s)),
                 options=dict(maxiter=maxiter, maxcor=30, ftol=ftol, gtol=1e-3))
    r.x = np.clip(u0 + s * r.x, a, b)
    return r


def _near(u, a, b, s):
    return (u - a < 0.02 * s) | (b - u < 0.02 * s)


def _whitened(fun, u0, g0, C, a, b, s, gtol=0.02, reach=4.0):
    """Minimum of fun, searched in units of the errors C expected there, so that few evaluations do.  It starts with a Newton step from u0, where the
    gradient is g0, of at most reach errors.  r.x is the minimum inside a ... b, r.jac the gradient in those units."""
    v, U = np.linalg.eigh(C / np.outer(s, s))
    B = (U * np.sqrt(np.clip(v, 1e-8, 25.0))) * s[:, None]

    def g(z):
        u = np.clip(u0 + B @ z, a, b)
        f, d = fun(u)
        out = u0 + B @ z - u                                       # outside the allowed range the function rises again
        return f + 0.5 * np.sum((out / s) ** 2), B.T @ (np.where(out != 0, 0, d) + out / s ** 2)
    with np.errstate(all="ignore"):
        r = minimize(g, np.clip(-B.T @ g0, -reach, reach), jac=True, method="BFGS", options=dict(gtol=gtol, maxiter=150))
    r.x = np.clip(u0 + B @ r.x, a, b)
    return r


def _finish(u, r, tried, D, lay, F, fun, s, a, b, weak):
    """Newton polish, information matrix, sandwich, flags."""
    f, g = fun(u)
    second = np.array([lay.kind[i][0] in ("other.a", *("other." + k for k in OTHER)) for i in F.index])
    # A second kind with fewer members than parameters is not measured: its mean and widths are held where they are.
    empty = second & bool(lay.other and (1 - _evaluate(F.full(u), D, lay, scores=True)[2]).sum() < len(OTHER))
    edge = lambda q: _near(q, a, b, s) | empty                                                                        # noqa: E731
    H = _information(fun, u, s, g if D.large() else None)
    ends = np.array([lay.kind[i][0] == "other.q" for i in F.index])                # where one kind of host holds no other types the slope of the share runs off
    empty = empty | ends & (np.diag(H) * s ** 2 < 0.01)
    moved = 0.0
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
        moved += np.max(np.abs(np.clip(new, a, b) - u)[k] / np.sqrt(np.diag(C)))
        u, f, g = np.clip(new, a, b), f2, g2
    if moved > 0.01 or (edge(u) == inside).any():                 # errors and bound flags belong to the polished fit; a step below 0.01 errors leaves them
        H = _information(fun, u, s, g if D.large() else None)
        inside = ~edge(u)
        k = np.flatnonzero(inside)
    C, definite = _invert(H[np.ix_(k, k)], s[k])
    edm = float(0.5 * g[k] @ C @ g[k])
    _, S, p_ia, row = _evaluate(F.full(u), D, lay, scores=True)
    G = (F.T.T @ S)[k]
    G = np.array([np.bincount(D.cluster, q) for q in G]).reshape(len(k), D.cluster.max() + 1)
    n_c = G.shape[1]
    G = G @ G.T * n_c / max(n_c - 1, 1)
    if lay.templates and lay.templates["prec"] is not None:       # the prior is a measurement of the templates: it scatters by its own covariance
        J = F.T[lay.i_t][:, k]
        G = G + J.T @ lay.templates["prec"] @ J
    Cr = C @ G @ C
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
    lost, at_bound = [n for n, q in zip(names, empty) if q], [n for n, q in zip(names, empty) if n in at_bound and not q]
    if at_bound:
        notes.append(f"{at_bound} ran to the edge of the allowed range: given as nan, and the other errors hold them there")
    if is_weak:
        notes.append(f"{is_weak} are not measured by these data: the error is as large as any plausible value")
    if pairs:
        notes.append(f"only a combination is measured of: {pairs[:4]}" + (f" and {len(pairs) - 4} more pairs" if len(pairs) > 4 else ""))
    if {q.split("[")[0] for q in at_bound + is_weak} & {"lt0", "lt", "R0", "r"} and any(q.startswith("gamma") for q in names) and {"dust", "dust_cost"} & set(lay.depends):
        notes.append("these data hardly measure the dust, and the error of gamma is then too small: compare gamma and nll with a fit whose dust does not "
                     "follow the host, depends=('width', 'colour', 'brightness')")
    if any(n.startswith("other.q") for n in lost):
        notes.append(f"{[n for n in lost if n.startswith('other.q')]} given as nan: at one end of the host range there are no supernovae of the second kind")
    at_bound = [n for n in names if n in at_bound + lost]
    if not definite:
        v = np.linalg.eigh(H[np.ix_(k, k)] * s[k][:, None] * s[k])[1][:, 0]
        notes.append("the likelihood is flat or not a maximum in at least one direction: mainly " + ", ".join(names[k[j]] for j in np.argsort(-np.abs(v))[:4] if abs(v[j]) > 0.1))
    notes += _notes_on_extras(th, D, lay, F, p_ia, H, C, s, k)
    if max(tried) - min(tried) > 0.5:
        notes.append(f"the starts ended at different likelihoods ({', '.join(f'{t - min(tried):.1f}' for t in tried)} above the best): look for a second solution")
    far = int((D.arg < -4).sum())
    if far:
        notes.append(f"{far} supernovae are more than 4 widths fainter than the stated limit: check m_lim")
    pull = _pulls(th, D, lay)
    wild = int(((np.abs(pull) > 5) & (p_ia > 0.5)).sum())
    if wild:
        notes.append(f"supernovae more than 5 sigma off in brightness at their x1 and c: {wild} (key pull). Other types, wrong redshifts or wrong errors? "
                     "The dust terms follow such rows and gamma moves with them: check them, and compare with a fit without them")
    if D.p is not None and D.p.var() < 0.04 * D.p.mean() * (1 - D.p.mean()):       # certain labels would have p (1 - p), however rare a class is
        notes.append("p_low hardly differs between these supernovae: the two classes are told apart by the shape of the distributions, not by the hosts")
    if len(D.groups) > 1 and D.n < 20 * len(D.groups):
        notes.append("fewer than 20 supernovae per survey on average: the scatters, and beta with them, come out too small; put small surveys under one name")
    ok = bool(definite and edm < 0.01)
    if not ok:
        notes.insert(0, "NOT CONVERGED: do not use the numbers")
    if any(q.split("[")[0] == "lsi0" for q in at_bound) and lay.fit_errors:
        notes.append("sigma_int ran to its lower edge beside a free scale of the errors: the stated errors are not wrong by ONE factor (perhaps only the faint supernovae are). "
                     "The scale, alpha, beta and gamma are then further off than without fit_errors: do not use this fit")
    if any(q.split("[")[0] == "lsi0" for q in at_bound) and (D.v > 0.01).mean() > 0.1 and not D.given:
        notes.append("sigma_int ran to its lower edge while sigma_mu is above 0.1 mag for more than a tenth of the supernovae: sigma_mu is too large for these data. "
                     "A photometric redshift also moves x1 and c and must be given as alt=redshift_alternatives(...), not as sigma_mu")
    if D.given and "mu" in D.alt and D.q_raw and not {"host", "p_low"} & set(D.alt) and np.ptp(D.alt["mu"]) > 0 and (np.bincount(D.so) > 1).any():
        notes.append("the host value is the same at every alternative distance.  A mass or luminosity that was computed at the photometric redshift moves with "
                     "it by 0.4 dex per mag of distance: take alt=photoz_alternatives(...), which knows the mass at every redshift.  Left out, this alone made "
                     "a grey step of 0.014 to 0.019 mag in SYNTHETIC samples.  A host value that does not hang on the redshift needs nothing")
    slow = int(D.so[np.unique(D.slot[D.tight & D.has_c & D.has_mag])].size) if D.tight.any() else 0
    if slow > 5000:
        notes.append(f"{slow} alternatives lie in a survey whose x1 window ends less than {TIGHT} standard deviations from the mean x1: these take ten to twenty times as long")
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
                starts=tried, pull=pull, n=D.n, dust_shape=lay.dust_shape, n_eval=int(r.nfev), _u=u, _theta=th, _data=D, _layout=lay, _free=F, _range=(a, b), _scale=s) \
        | ({"alt_posterior": _alt_posterior(th, D, lay, row)} if D.given else {}) | (dict(p_ia_post=p_ia, other_share=float(1 - p_ia.mean())) if lay.other else {})


def _notes_on_extras(theta, D, lay, F, p_ia, H, C, s, k):
    """What a user must know about the second kind, the error scales and the templates.  k: the parameters inside their range."""
    notes, names = [], [F.names[j] for j in k]
    if lay.other:
        M, _, _, lsm = theta[lay.i_other[:4]]
        members, f = (1 - p_ia).sum(), lay.local(theta, D.gi, D.Hm)
        raw = np.sqrt(np.mean(f[1] ** 2 * np.exp(2 * f[4]) + f[2] ** 2 * np.exp(2 * f[6]) + f[8] ** 2 * np.exp(2 * f[7]) / lay.dust_shape + np.exp(2 * f[9])))
        mean = np.mean(f[0] - f[1] * f[3] + f[2] * f[5] + f[8] * np.exp(f[7]))
        if members < len(OTHER):
            notes.append(f"no second kind in these data: {members:.1f} supernovae belong to it, fewer than it has parameters.  Its mean and widths are nan")
        elif members < 20:
            notes.append(f"only {members:.0f} supernovae belong to the second kind: its parameters are loose")
        elif np.exp(lsm) < 2 * np.exp(f[9]).mean() or np.exp(lsm) < 1.2 * raw and abs(M - mean) < 3 * raw:
            notes.append(f"the second kind is only a wing of the first: its scatter in brightness is {np.exp(lsm):.2f} mag, at a mean {M - mean:+.2f} mag from the type Ia "
                         "supernovae.  It describes the shape of their distribution, not another type: do not read its share as contamination, and compare with other=False")
        mid = np.isfinite(D.odds)
        if mid.any() and lay.other["prior"] == "selected":       # does the number of other types follow from p_ia?  The slope of ln L with p.A, over its scatter
            p, q = 1 / (1 + np.exp(-_log_odds(theta, D, lay, D.gi)[mid])), 1 / (1 + np.exp(-D.odds[mid]))
            off = (p - p_ia[mid]).sum() / max(np.sqrt(((p - p_ia[mid]) ** 2).sum()), 1e-30)
            said, found = (1 - q).sum(), (1 - p_ia[mid]).sum()
            if abs(off) > 3 or len(lay.i_p) and not 0.5 < found / said < 2:
                notes.append(f"p_ia says that {said:.0f} of the supernovae it types are not type Ia, the data say {found:.0f}. " +
                             ("The recalibration is that large: a classifier that has used mB, x1 or c leads there, and must not be given as p_ia" if len(lay.i_p) else
                              "Either the probabilities are off (other=dict(calibrate=True) fits that), or the classifier has already used mB, x1 or c: then give the share alone"))
        if (1 - p_ia).mean() > 0.3:
            notes.append(f"{(1 - p_ia).mean():.0%} of the supernovae belong to the second kind: one normal law is a poor description of so many")
    elif D.typed:
        notes.append("p_ia is 1 for every supernova: no second kind was fitted")
    for key in ("x1", "c") if lay.fit_errors == ("all",) else lay.fit_errors:
        v = D.C[{"mB": 0, "x1": 3, "c": 5}[key]]
        same = [u for j, u in enumerate(D.groups) if v[D.gi == j].std() < 0.2 * v[D.gi == j].mean()]
        if same:
            notes.append(f"the scale of the {key} errors is not measured" + (f" in {same}" if len(D.groups) > 1 else "") + ": the stated errors hardly differ between the supernovae, so a "
                         "larger scale looks like a wider population.  Do not use it")
        with np.errstate(invalid="ignore", divide="ignore"):
            along = [u for j, u in enumerate(D.groups) if u not in same and (D.gi == j).sum() > 20 and D.mu[D.gi == j].std() > 0
                     and abs(np.corrcoef(np.log(v[D.gi == j]), D.mu[D.gi == j])[0, 1]) > 0.9]
        if along:
            notes.append(f"the stated {key} errors follow the distance" + (f" in {along}" if len(D.groups) > 1 else "") + ": a population that widens with distance then looks like "
                         "a larger scale of the errors, and alpha or beta move with it.  The scale is right only if the widths of the populations do not change with redshift")
    t = [j for j, n in enumerate(names) if n in {lay.names[i] for i in lay.i_t}]
    if t:
        rest = np.setdiff1d(np.arange(len(k)), t)
        fixed = np.diag(_invert(H[np.ix_(k[rest], k[rest])], s[k[rest]])[0])
        for j, v in zip(rest, fixed):
            if F.T[lay.slope[0][lay.slope[0] >= 0], k[j]].any() and C[k[j], k[j]] > 4 * v > 0:
                notes.append(f"the templates take most of what the data say on {names[j]}: its error is {min(np.sqrt(C[k[j], k[j]] / v), 100):.1f} times that with the templates held (100: or more).  "
                             "They follow the host variable; give them a prior, or fewer of them")
    return notes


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


def _refit(held, draw):
    """The parameters for one set of weights, or None."""
    (D, lay, F, u0, C, a, b, s), (w, center, g) = held, draw
    k = w > 0                                                     # a third of the supernovae is not in a draw
    part, w = D.piece(k, k[D.obj], k[D.so]), w[k]
    r = _whitened(lambda u: _project(_evaluate(F.full(u), part, lay, w, center=center), F), u0, g, C, a, b, s)
    return r.x if np.isfinite(r.fun) and r.fun <= 1e19 and np.linalg.norm(r.jac) <= 0.5 else None


def _refit_in_worker(draw):
    return _refit(_HELD["fit"], draw)


def bootstrap(fit, cluster=None, n_boot=100, seed=0, n_jobs=1):
    """Resample whole host galaxies and refit.  cluster: name of the host galaxy per supernova, as given to fit by default.
    Resampling is within each survey. Galaxies spanning several surveys are resampled together within that combination of surveys.

    Returns dict(draws (one row per refit), sd, err = 1.10 x the largest of sd, Hessian and sandwich error (the rule of
    standardize.se), n_failed, n_at_bound).  Refits that failed are counted, not hidden.  Pass the result as boot= to decompose
    and transfer.  Worth it when fit names a weak parameter, for small samples, and for galaxies with several supernovae.
    n_jobs: processes, each with draws of its own; the draws are the same.  A script needs the usual if __name__ == "__main__":
    A draw starts from a Newton step and needs about three evaluations of the likelihood: 0.05 s for 1,000 supernovae, 0.4 s for 20,000, ten times
    that with nine redshifts each.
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
    C, theta, n_jobs = fit["cov"] + np.diag(np.where(lost, s ** 2, 0.0)), F.full(u0), _jobs(n_jobs)
    S = _evaluate(theta, D, lay, scores=True)[1]                  # one gradient per supernova: from it a Newton step, where every draw starts

    def draws():
        for _ in range(n_boot):
            m = np.zeros(len(memberships))
            for q in strata:
                m[q] = rng.multinomial(len(q), np.ones(len(q)) / len(q))
            w = m[ci]
            center, g = 0.0, -S @ w
            if lay.templates and lay.templates["prec"] is not None:       # the prior of the templates is a measurement too: draw it anew
                center = rng.multivariate_normal(np.zeros(len(lay.i_t)), np.linalg.inv(lay.templates["prec"]))
                g[lay.i_t] += lay.templates["prec"] @ (theta[lay.i_t] - center)
            yield w, center, np.where(lost, 0.0, F.T.T @ g)
    if n_jobs == 1:
        done = [_refit((D, lay, F, u0, C, a, b, s), q) for q in draws()]
    else:
        small = copy(lay)
        small.basis = None
        with _pool(n_jobs, fit=(D.split([])[0][1], small, F, u0, C, a, b, s)) as pool:
            done = list(pool.map(_refit_in_worker, draws()))
    rows = [u for u in done if u is not None]
    failed, edge = n_boot - len(rows), sum(bool(_near(u, a, b, s).any()) for u in rows)
    t = pd.DataFrame(np.array(rows).reshape(-1, len(u0)), columns=fit["names"])
    sd = t.std(ddof=1)
    top = {n: np.nan if n in fit["at_bound"] else max(sd[n], fit["err_hessian"][n], fit["err_sandwich"][n]) for n in fit["names"]}
    return dict(draws=t, sd=sd.to_dict(), err={n: float(FACTOR * q) for n, q in top.items()}, n_failed=failed, n_at_bound=edge, n_boot=n_boot)


# ------------------------------------------------------------------ what is not known about one supernova: the alt= of fit
def redshift_alternatives(z, z_err=None, dy_dz=(0.0, 0.0, 0.0), n=9, *, prior="?", pdf=None, outlier=None, z_fit=None, scan=None, cosmo=None):
    """alt= for photometric redshifts: at most n redshifts per supernova, each with its probability, distance modulus and light-curve shift.

    z, z_err  photometric redshift and its error (one normal law), or z=None and pdf=(grid (G,), p (n, G)), any tabulated probability
    dy_dz     (3,) or (n, 3): d(mB, x1, c)/dz of the light-curve fit at fixed photometry (lightcurves.salt_z_response), near (0, 2, -1.3) for
              SALT3 in griz.  A fit at a redshift too high by 0.05 is 0.06 too blue: more than the spread of the intrinsic colour.  Or a table
              (grid (G,), slopes (G, 3)) of the slope against redshift, which is then integrated from each redshift to that of the fit.  Take
              the table when the errors are not small: between z = 0.1 and 0.4 the x1 term swings from +2 to -6 and back in LSST bands.
              SYNTHETIC, that response, errors 0.02 and 0.04 (1 + z) in two classes, twice 40 samples: step -0.016 and -0.019 off (+- 0.002) with
              the local slope of each supernova, lt 0.2 off; -0.002 and -0.004 (+- 0.003), lt -0.01 with the table
    prior     to be stated, because it decides the step when the errors differ between hosts.  "volume" (or a function n(z)): z is an estimate that
              scatters around the true redshift, and n(z) supernovae per unit redshift explode, BEFORE the survey selects: more of them lie
              beyond the estimate than before it.  "volume" is the comoving volume times (1 + z)^0.5, a rate that grows as (1 + z)^1.5 seen with
              time dilation.  None: z, z_err or pdf already is the probability of the true redshift, as from a code with a prior of its own.
              SYNTHETIC, errors 0.02 and 0.04 (1 + z) in two classes, estimates around the truth: the step came out 0.015 +- 0.002 too large
              with None and right (-0.001 +- 0.002) with "volume"
              It is the prior of THIS supernova, after all that is known about its host.  A host mass or luminosity computed at the photometric
              redshift moves with it, and the mass function then belongs into the prior: photoz_alternatives.  Left out, a grey step of 0.014
              to 0.019 mag comes out of nothing.  Use the function here only if the host variable does not hang on the redshift
    outlier   (share, width): this share of the redshifts scatters by width (1 + z) instead.  Raise n to about 15 with it.  Not for z_err = 0
    z_fit     redshift at which the light curves were fitted, when it is not z (the mean of pdf)
    scan      one result of lightcurves.salt_redshift_scan per supernova: how likely its light curve is at every redshift, and the fit there.  It replaces
              dy_dz.  With real light curves use it: the light curve narrows the redshift by a factor of 2 to 4, but not as a normal law
    cosmo     for mu(z), default sky.COSMO

    The probability is cut into n overlapping pieces, narrow where it is high.  Each piece goes into the fit as a normal law with the exact
    mean and covariance of (mu, z) inside that piece, so the curvature of mu(z) and the slope of the prior are in it.  z_err = 0 gives one
    alternative.  Returns dict(weight, mu, dy, cov_add, z), nan where a slot is empty.  mu is then no longer given to fit:

        d = {**popfit.inputs(w), "mu": None}
        popfit.fit(**d, alt=popfit.redshift_alternatives(z, z_err, dy_dz, prior="volume"))

    A light curve also measures its redshift: that is in scan.  z_lc and z_lc_err of salt_z_response say it in two numbers, which holds for errors of the
    photometric redshift up to about 0.02 (1 + z).  At 0.04 (1 + z) their error is 1.5 times too small and one redshift in ten is far off: SYNTHETIC LSST
    curves gave a step of -0.008 for 0.040 that way (tests/validate_chain.py).
    """
    if scan is None:
        return _redshift_pieces(z, z_err, dy_dz, n, prior, pdf, outlier, z_fit, cosmo)[0]
    shift, known = _read_scan(scan, z, z_err, pdf)
    a, tot = _redshift_pieces(z, z_err, dy_dz, n, prior, pdf, outlier, z_fit, cosmo, known, shift)
    if not (tot > 0).all():
        raise ValueError(f"scan and photometric redshift share no redshift for {int((~(tot > 0)).sum())} supernovae")
    return a


def _read_scan(scan, z, z_err, pdf):
    """(shift(z, rows, z_fit), factor(z, rows)) from the results of lightcurves.salt_redshift_scan, one per supernova."""
    from .lightcurves import _between
    m = len(np.atleast_2d(floats(pdf[1]))) if z is None and pdf is not None else len(np.atleast_1d(floats(z)))
    if len(scan) != m or any(not s or not len(np.atleast_1d(s["z"])) > 4 or np.shape(s["y"]) != (len(s["z"]), 3) for s in scan):
        raise ValueError(f"scan holds one result of lightcurves.salt_redshift_scan with ok=True for each of the {m} supernovae: leave the others out first")
    known = np.zeros(m, bool) if z_err is None else np.broadcast_to(floats(z_err).T, np.shape(floats(z_err).T)[:-1] + (m,)).reshape(-1, m).max(0) == 0

    def shift(q, k, at):
        o = np.zeros((3, *q.shape))
        for i, j in enumerate(range(*k.indices(m))):
            s = scan[j]
            o[:, i] = (_between(s["z"], s["y"], q[i]) - _between(s["z"], s["y"], at[i])).T
        return o

    def factor(q, k):
        o = np.ones(q.shape)
        for i, j in enumerate(range(*k.indices(m))):
            if not known[j]:
                x, l = floats(scan[j]["z"]), floats(scan[j]["lnl"])
                o[i] = np.where((q[i] >= x[0]) & (q[i] <= x[-1]), np.exp(np.minimum(_between(x, l, q[i]) - l.max(), 5.0)), 0.0)
        return o
    return shift, factor


def _redshift_pieces(z, z_err, dy_dz, n, prior, pdf, outlier, z_fit, cosmo, factor=None, shift=None):
    """(alternatives, (n,) their summed probability).  factor(z (rows, G), rows): what else is known, as a weight of every redshift."""
    from .sky import COSMO
    mu_of = (COSMO if cosmo is None else cosmo).mu
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n is a positive number of redshifts")
    if (z is None) == (pdf is None) or (pdf is None) != (z_err is not None):
        raise ValueError("give z and z_err, or z=None and pdf=(grid, p)")
    if pdf is None:
        z = np.atleast_1d(floats(z))
        s = np.broadcast_to(floats(z_err), z.shape)
        if not (np.isfinite(z).all() and (z > 0).all() and np.isfinite(s).all() and (s >= 0).all()):
            raise ValueError("z must be positive and z_err finite and nonnegative")
        share, width = (0.0, 0.0) if outlier is None else map(float, outlier)
        if not (0 <= share < 1 and width >= 0):
            raise ValueError("outlier is (share below 1, width)")
        t = np.linspace(-5, 5, 201)
        m, wide, z_fit = len(z), width * (1 + z) if share else None, z if z_fit is None else z_fit
    else:
        grid, p = floats(pdf[0]), np.atleast_2d(floats(pdf[1]))
        if outlier is not None or grid.ndim != 1 or p.shape[1:] != grid.shape or not (np.diff(grid) > 0).all() or not (p >= 0).all() or not (p.sum(1) > 0).all():
            raise ValueError("pdf is (increasing grid (G,), nonnegative p (n, G)), without outlier")
        m = len(p)
    if isinstance(prior, str) and prior != "volume":
        if prior != "?" or pdf is not None or (s > 0).any() or share:
            raise ValueError("state prior: 'volume' or a function n(z) if z is an estimate that scatters around the true redshift, None if z and z_err (or pdf) "
                             "already are the probability of the true redshift")
        prior = None                                              # every redshift is known exactly
    z_fit = None if z_fit is None else np.broadcast_to(floats(z_fit), (m,))
    if shift is not None:
        pass                                                      # fits at every redshift instead of a slope
    elif isinstance(dy_dz, tuple) and len(dy_dz) == 2:            # integrated slopes
        zg, Jg = map(floats, dy_dz)
        if zg.ndim != 1 or Jg.shape != (len(zg), 3) or not (np.diff(zg) > 0).all() or not np.isfinite(Jg).all():
            raise ValueError("a table dy_dz is (increasing grid (G,), finite slopes (G, 3))")
        fine = np.linspace(0, 5, 5001)
        S = [np.interp(fine, zg, q) for q in Jg.T]
        S = [np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(fine))]) for q in S]
        shift = lambda q, k, at: np.array([np.interp(q, fine, y) - np.interp(at, fine, y) for y in S])                  # noqa: E731
    else:
        J = np.broadcast_to(floats(dy_dz), (m, 3))
        if not np.isfinite(J).all():
            raise ValueError("dy_dz is not finite")
        shift = lambda q, k, at: J[k].T[:, :, None] * (q - at)    # noqa: E731
    if isinstance(prior, str):
        prior = lambda q: np.interp(q, *_volume(mu_of))            # noqa: E731
    o, total = np.full((12, m, n), np.nan), np.zeros(m)
    for a in range(0, m, 2000):
        k = slice(a, a + 2000)
        if pdf is None:
            zi, si = z[k, None], np.where(s[k] > 0, np.maximum(s[k], 1e-3 * wide[k] if share else 1e-9), 1e-9)[:, None]
            far = np.where(s[k] > 0, share, 0.0)[:, None]
            q = zi + si * t
            d = np.exp(-0.5 * t ** 2) / si * np.ones_like(q)
            if share:
                q = np.sort(np.concatenate([q, zi + wide[k, None] * t], 1), 1)
                d = (1 - far) * np.exp(-0.5 * ((q - zi) / si) ** 2) / si + far * np.exp(-0.5 * ((q - zi) / wide[k, None]) ** 2) / wide[k, None]
        else:
            q, d = np.broadcast_to(grid, p[k].shape), p[k]
        qq = np.where(q > 1e-3, q, 1.0)                           # no distance below that
        mu = mu_of(qq)
        good = (q > 1e-3) & np.isfinite(mu)
        qq, mu = np.where(good, qq, 1.0), np.where(good, mu, 0.0)
        d = np.where(good, d, 0.0) * (1.0 if prior is None else np.clip(floats(prior(qq)), 0, None))
        step = 0.5 * (np.diff(q, prepend=q[:, :1], axis=1) + np.diff(q, append=q[:, -1:], axis=1))
        pk = d * step                                             # not p: that name holds the table of pdf for the next block
        if not (pk.sum(1) > 0).all():
            raise ValueError(f"{int((~(pk.sum(1) > 0)).sum())} supernovae have no probability at any redshift above 0.001 that the prior allows")
        if factor is not None:                                    # none left: the pieces are those without the factor, and their sum says so
            f = factor(qq, k) * good
            left = (pk * f).sum(1) > 1e-12 * pk.sum(1)
            total[k] = np.where(left, (pk * f).sum(1), 0.0)
            f = np.where(left[:, None], f, 1.0)
            pk, d = pk * f, d * f
        at = z_fit[k, None] if z_fit is not None else (pk * qq).sum(1, keepdims=True) / pk.sum(1, keepdims=True)
        o[:, k] = _pieces(qq, mu, shift(qq, k, at), pk, np.cbrt(d) * step, n)
        if pdf is None and (s[k] == 0).any():       # known exactly: one alternative, without rounding
            sure = np.flatnonzero(s[k] == 0)
            o[:, a + sure] = np.nan
            o[:, a + sure, 0] = np.concatenate([[1 + 0 * sure, z[a + sure], mu_of(z[a + sure])], shift(z[k, None], k, at)[:, sure, 0], np.zeros((6, len(sure)))])
    return dict(weight=o[0], mu=o[2], dy=np.moveaxis(o[3:6], 0, 2), cov_add=np.moveaxis(o[[6, 7, 8, 7, 9, 10, 8, 10, 11]], 0, 2).reshape(m, n, 3, 3), z=o[1]), total


def photoz_alternatives(z, z_err=None, log_mass=None, mass_err=0.1, dy_dz=(0.0, 0.0, 0.0), n=9, *, prior="?", split=10.0, mass_function="sample", groups=None,
                        z_mass=None, z_lc=None, scan=None, pdf=None, outlier=None, z_fit=None, cosmo=None):
    """alt= for photometric redshifts AND the host masses that were computed with them.  Use this, not redshift_alternatives, for such a sample.

    A mass from a flux moves with the redshift, by 0.4 dex per mag of distance.  So a host measured near the limit of 10 is either nearer and
    lighter or farther and heavier, and the mass function of the hosts says which is likelier.  Leave that out and a grey step appears from
    nothing: +0.014 to +0.019 mag in SYNTHETIC samples, converged and without a large error, also where the true step is zero.  Here every
    redshift has the mass that the host has there, and the mass function at that mass is part of its probability:

        p(z, class | data) ~ p(z_phot | z) n(z) phi(log M(z)) P(class | log M(z))

    z, z_err, prior, pdf, outlier, z_fit, dy_dz, n, cosmo: as in redshift_alternatives.  z_err may be (n, 2): the error if the host lies above and
              below the split.  With pdf the probability must come from a code without a luminosity prior; one that has such a prior goes in
              with prior=None, mass_function=None
    log_mass  (n,), at the redshift z_mass (default z), then moved by 0.4 [mu(z) - mu(z_mass)].  Or (grid (G,), table (n, G)): the mass refitted
              at several redshifts, for example with hostsed.fit, which also knows how the colours shift
    mass_err  its error at fixed redshift, a number or (n,)
    scan      as in redshift_alternatives: what the light curve says about every redshift.  Scan with the larger z_err if there are two
    z_lc      (redshifts (n,), errors (n,)): instead of scan a second, independent measurement of the redshift with a normal error, nan where there is
              none.  It must not be ten times sharper than z_err.  Do not combine the two before: the error of z may differ between classes
    split     the class limit: two sets of n alternatives, with p_low 1 and 0.  None: a continuous host, host = log M(z) - 10 and host_err
    mass_function  "sample": the measured masses of this sample, smoothed by 0.1 dex, for each survey of groups (n,) by itself.  A function
              phi(log M): any density, any scale.  None: flat, which leaves +0.013 mag of the false step
    A redshift known exactly (z_err = 0) keeps its one mass.  Where z or log_mass is nan all slots are empty: with several candidate hosts, each with a
    redshift and a mass of its own, merge_alternatives(dict(weight=w), [photoz_alternatives(z[:, i], ...) for i in ...]).  Returns the dict of redshift_alternatives with p_low, or host and host_err:

        alt = popfit.photoz_alternatives(z, z_err, log_mass, mass_err, dy_dz, prior="volume")
        popfit.fit(mB, x1, c, cov, alt=alt)                       # no mu, host or p_low beside it
    """
    from .sky import COSMO
    mu_of = (COSMO if cosmo is None else cosmo).mu
    if log_mass is None:
        raise ValueError("log_mass is missing; redshift_alternatives does without a host mass")
    m = len(np.atleast_2d(floats(pdf[1]))) if z is None and pdf is not None else len(np.atleast_1d(floats(z)))
    if z is not None and not isinstance(log_mass, tuple):
        ok = np.isfinite(np.broadcast_to(floats(z), (m,))) & np.isfinite(np.broadcast_to(floats(log_mass), (m,)))
        if ok.any() and not ok.all():                             # such rows get empty slots
            cut = lambda v: v if v is None or np.ndim(v) == 0 or len(v) != m else np.asarray(v)[ok]                    # noqa: E731
            a = photoz_alternatives(cut(z), cut(z_err), cut(log_mass), cut(mass_err), cut(dy_dz) if np.ndim(dy_dz) == 2 and not isinstance(dy_dz, tuple) else dy_dz, n,
                                    prior=prior, split=split, mass_function=mass_function, groups=cut(groups), z_mass=cut(z_mass),
                                    z_lc=None if z_lc is None else tuple(map(cut, z_lc)), scan=None if scan is None else [s for s, g in zip(scan, ok) if g], outlier=outlier, z_fit=cut(z_fit), cosmo=cosmo)
            o = {q: np.full((m, *v.shape[1:]), np.nan) for q, v in a.items()}
            for q, v in a.items():
                o[q][ok] = v
            return o
    if isinstance(log_mass, tuple):
        zg, table = floats(log_mass[0]), np.atleast_2d(floats(log_mass[1]))
        if zg.ndim != 1 or len(zg) < 2 or not (np.diff(zg) > 0).all() or table.shape != (m, len(zg)) or not np.isfinite(table).all():
            raise ValueError("a table log_mass is (increasing grid (G,), finite log M (n, G))")

        def mass(q, k):                                           # beyond the table the distance term alone goes on
            T, x, rows = table[k], np.clip(q, zg[0], zg[-1]), np.arange(len(q))[:, None]
            j = np.clip(np.searchsorted(zg, x) - 1, 0, len(zg) - 2)
            u = (x - zg[j]) / (zg[j + 1] - zg[j])
            return T[rows, j] * (1 - u) + T[rows, j + 1] * u + 0.4 * (mu_of(q) - mu_of(x))
        seen = mass(np.broadcast_to(floats(z_mass if z_mass is not None else z if z is not None else _mean_of(pdf)), (m,))[:, None], slice(None))[:, 0]
    else:
        at = z if z_mass is None else z_mass
        if at is None:
            raise ValueError("z_mass: the redshift at which log_mass was computed")
        seen, at = np.broadcast_to(floats(log_mass), (m,)), np.broadcast_to(floats(at), (m,))
        if not (np.isfinite(seen).all() and np.isfinite(at).all() and (at > 0).all()):
            raise ValueError("log_mass and its redshift must be finite, and the redshift positive")
        mu_at = mu_of(at)
        mass = lambda q, k: seen[k, None] + 0.4 * (mu_of(q) - mu_at[k, None])                                           # noqa: E731
    err = np.broadcast_to(floats(mass_err), (m,))
    if not (np.isfinite(err).all() and (err >= 0).all()):
        raise ValueError("mass_err must be finite and nonnegative")
    gi = np.zeros(m, int) if groups is None else np.unique(np.broadcast_to(np.asarray(groups), (m,)), return_inverse=True)[1]
    if mass_function is None:
        phi = lambda q, k: 1.0                                    # noqa: E731
    elif isinstance(mass_function, str) and mass_function == "sample":
        laws = [_smooth_density(seen[gi == j]) for j in range(gi.max() + 1)]

        def phi(q, k):
            o = np.zeros(q.shape)
            for j in np.unique(gi[k]):
                o[gi[k] == j] = laws[j](q[gi[k] == j]) / np.maximum(laws[j](seen[k][gi[k] == j]), 1e-300)[:, None]
            return o
    elif callable(mass_function):
        phi = lambda q, k: np.clip(floats(mass_function(q)), 0, None)                                                   # noqa: E731
    else:
        raise ValueError("mass_function is 'sample', a function of log M, or None")
    ze = None if z_err is None else floats(z_err)
    if ze is not None and ze.ndim == 2 and (ze.shape != (m, 2) or split is None):
        raise ValueError("z_err is (n,), or (n, 2) for the classes above and below the split")
    if z_lc is not None:
        z2, e2 = (np.broadcast_to(floats(q), (m,)) for q in z_lc)
        has = np.isfinite(z2) & np.isfinite(e2)
        if (e2[has] <= 0).any() or (ze is not None and (e2[has] < 0.1 * (ze if ze.ndim < 2 else ze.max(1))[has]).any()):
            raise ValueError("the errors of z_lc must be positive and not below a tenth of z_err: take the sharper redshift as z then")
        has &= True if ze is None else (ze if ze.ndim < 2 else ze.max(1)) > 0                # a known redshift needs no second one
        z2, e2 = np.where(has, z2, 0.0), np.where(has, e2, np.inf)
        known = lambda q, k: np.exp(-0.5 * ((q - z2[k, None]) / e2[k, None]) ** 2)                                      # noqa: E731
    else:
        known = lambda q, k: 1.0                                  # noqa: E731
    shift = None
    if scan is not None:
        if z_lc is not None:
            raise ValueError("scan or z_lc, not both: they are the same light curve")
        shift, known = _read_scan(scan, z, ze, pdf)
    pieces = lambda s, factor: _redshift_pieces(z, s, dy_dz, n, prior, pdf, outlier, z_fit, cosmo, factor, shift)       # noqa: E731
    if split is None:
        a, tot = pieces(ze, lambda q, k: phi(mass(q, k), k) * known(q, k))
        if not (tot > 0).all():
            raise ValueError(f"mass function and light curve leave no probability at any redshift of {int((~(tot > 0)).sum())} supernovae")
        there = np.where(np.isfinite(a["z"]), a["z"], 1.0)
        a["host"] = np.where(np.isfinite(a["z"]), mass(there, slice(None)) - 10, np.nan)
        a["host_err"] = np.where(np.isfinite(a["z"]), err[:, None], np.nan)
        return a
    above = lambda M, k: ndtr((M - split) / np.maximum(err[k, None], 1e-6))                                             # noqa: E731
    sets = []
    for low in (0, 1):
        a, tot = pieces(ze if ze is None or ze.ndim < 2 else ze[:, low],
                        lambda q, k, low=low: (lambda M: phi(M, k) * known(q, k) * (1 - above(M, k) if low else above(M, k)))(mass(q, k)))
        a["weight"] = np.where((tot > 0)[:, None], a["weight"] * tot[:, None], np.nan)
        a["p_low"] = np.where(np.isfinite(a["weight"]), float(low), np.nan)
        sets.append(a)
    a = {q: np.concatenate([b[q] for b in sets], 1) for q in sets[0]}
    whole = np.nansum(a["weight"], 1, keepdims=True)
    if not (whole > 0).all():
        raise ValueError(f"mass function and light curve leave no probability at any redshift of {int((~(whole > 0)).sum())} supernovae")
    a["weight"] = a["weight"] / whole
    a["weight"][~(a["weight"] > 1e-8)] = np.nan
    return a


def _mean_of(pdf):
    grid, p = floats(pdf[0]), np.atleast_2d(floats(pdf[1]))
    return (p * grid).sum(1) / p.sum(1)


def _smooth_density(x, width=0.1, step=0.05):
    """The density of the values x smoothed with a normal law of this width, never below 1e-3 of its peak: a function."""
    edges = np.arange(np.floor(x.min()) - 3, np.ceil(x.max()) + 3 + step, step)
    t = np.arange(-int(4 * width / step), int(4 * width / step) + 1) * step / width
    k = np.exp(-0.5 * t ** 2)
    h = np.convolve(np.histogram(x, edges)[0].astype(float), k / k.sum(), mode="same")
    return lambda q: np.exp(np.interp(q, 0.5 * (edges[1:] + edges[:-1]), np.log(h + 1e-3 * h.max())))


@lru_cache(maxsize=4)
def _volume(mu_of):
    """(z, supernovae per unit z): comoving volume element times (1 + z)^0.5."""
    g = np.concatenate([[0.0], np.geomspace(1e-4, 4.9, 4000)])
    d = np.concatenate([[0.0], 10 ** (0.2 * mu_of(g[1:])) / (1 + g[1:])])
    return g, d ** 2 * np.gradient(d, g) * (1 + g) ** 0.5


def _pieces(z, mu, y, w, r, n):
    """Cut the probabilities w (rows, grid) into n overlapping pieces, spaced evenly in the running sum of r.  Of each piece: probability, mean
    of z, of mu and of the shift y (3, rows, grid), and the six covariance elements of (mu, 0, 0) - y: (12, rows, n).  Every grid point is
    shared by two neighbours, so the pieces add up to w exactly."""
    m, one = len(z), np.ones(z.shape)
    c = np.cumsum(r, 1)
    u = np.clip((c - 0.5 * r) / c[:, -1:] * n - 0.5, 0, n - 1)
    j = np.minimum(u.astype(int), max(n - 2, 0))
    left, right, at = (w * (1 - u + j)).ravel(), (w * (u - j)).ravel(), (np.arange(m)[:, None] * n + j).ravel()
    add = lambda q: (np.bincount(at, left * q.ravel(), m * n) + np.bincount(at + (n > 1), right * q.ravel(), m * n + 1)[:m * n]).reshape(m, n)           # noqa: E731
    W = add(one)
    W = np.where(W > 1e-6 * W.sum(1, keepdims=True), W, np.nan)
    first = [(w * q).sum(1, keepdims=True) / w.sum(1, keepdims=True) for q in (z, mu, *y)]           # the means are taken out: less rounding
    d = [q - a for q, a in zip((z, mu, *y), first)]
    mean = [add(q) / W for q in d]
    d, e = [d[1] - d[2], -d[3], -d[4]], [mean[1] - mean[2], -mean[3], -mean[4]]
    C = np.array([add(d[i] * d[j]) / W - e[i] * e[j] for i, j in SIX])
    # A piece of one or two grid points has no spread, or spread along one line: rounding then leaves -1e-20 on the diagonal or a matrix
    # that is not a covariance, and fit refuses it.  Such matrices are projected, and a direction without spread is set to zero.
    M = np.moveaxis(C[[0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(3, 3, m, n), (0, 1), (2, 3))
    ok = np.isfinite(M).all((2, 3))
    v, U = np.linalg.eigh(np.where(ok[..., None, None], M, 0.0))
    P = (U * np.maximum(v, 0.0)[..., None, :]) @ np.swapaxes(U, -1, -2)
    M = np.where((ok & (v[..., 0] < 0))[..., None, None], P, M)
    dg = np.einsum("...ii->...i", M)
    flat = ~(dg > 1e-14 * np.max(np.where(ok[..., None], dg, 0.0), -1, keepdims=True))
    M = np.where(ok[..., None, None] & (flat[..., :, None] | flat[..., None, :]), 0.0, M)
    C = [M[..., i, j] for i, j in SIX]
    return np.array([W / np.nansum(W, 1, keepdims=True), *(q + a for q, a in zip(mean, first)), *C])


def merge_alternatives(a, b):
    """The alternatives of a, each with every alternative of b, for example hosts.alternatives and redshift_alternatives: weights multiply,
    dy and cov_add add up, everything else may come from one of the two only.  Slot (i, j) becomes number i * K_b + j.

    Where the redshift follows from the host (a photometric redshift for every candidate) b is a list with one such dict per slot of a:
    merge_alternatives(hosts, [redshift_alternatives(z[:, i], ...) for i in range(K_a)]).
    """
    if not isinstance(b, dict):
        K = np.shape(a["weight"])[1]
        if len(b) != K:
            raise ValueError(f"a has {K} alternatives, b holds {len(b)} dicts")
        o = [merge_alternatives({k: np.asarray(v)[:, i:i + 1] for k, v in a.items() if v is not None}, q) for i, q in enumerate(b)]
        if any(set(q) != set(o[0]) for q in o):
            raise ValueError("the dicts of b have different keys")
        return {k: np.concatenate([q[k] for q in o], 1) for k in o[0]}
    a, b = ({k: floats(v) for k, v in q.items() if v is not None} for q in (a, b))
    n, A, B = *a["weight"].shape, b["weight"].shape[1]
    if len(b["weight"]) != n:
        raise ValueError("a and b describe different numbers of supernovae")
    both = (set(a) & set(b)) - {"weight", "dy", "cov_add"}
    if both:
        raise ValueError(f"{sorted(both)} in both: which one holds?")
    wide = lambda v, first: (np.repeat(v, B, 1) if first else np.tile(v, (1, A) + (1,) * (v.ndim - 2)))              # noqa: E731
    o = {k: wide(v, True) for k, v in a.items()}
    for k, v in b.items():
        v = wide(v, False)
        o[k] = v if k not in o else o[k] * v if k == "weight" else o[k] + v
    return o


# ------------------------------------------------------------------ nuisance templates: the templates= of fit
def distance_templates(z, edges=6):
    """(templates, names) for fit: a distance scale that is free in redshift, one offset in mB - mu per redshift bin.

    z      (n,) redshifts, or (n, K), those of alt=redshift_alternatives(...) (key z; nan in empty slots): then every alternative takes the
           offset of its own redshift
    edges  bin edges; the first and the last bin are open to the outside.  Or a whole number: so many bins with equal numbers
    The first bin has no template: M is its zero point, and t[z a-b] is the offset of the bin from a to b, positive: fainter than mu says.  The
    host terms then come from differences between supernovae at the same redshift, whatever cosmology made mu.

        T, names = popfit.distance_templates(z)
        popfit.fit(**d, templates=T, template_names=names)
    """
    z = floats(z)
    ok = np.isfinite(z)
    if isinstance(edges, (int, np.integer)):
        edges = np.quantile(z[ok], np.linspace(0, 1, edges + 1)) if edges > 1 else []
    edges = floats(edges)
    if edges.ndim != 1 or len(edges) < 3 or not (np.diff(edges) > 0).all():
        raise ValueError("edges are at least three increasing redshifts, or a number of bins above 1")
    j = np.where(ok, np.searchsorted(edges[1:-1], z, side="right"), -1)
    count = np.bincount(j[ok], minlength=len(edges) - 1)
    if (count == 0).any():
        raise ValueError(f"no supernova in {int((count == 0).sum())} of the redshift bins")
    T = np.zeros((*z.shape, 3, len(edges) - 2))
    T[..., 0, :] = j[..., None] == np.arange(1, len(edges) - 1)
    return T, [f"z {a:.3g}-{b:.3g}" for a, b in zip(edges[1:-1], edges[2:])]


# ------------------------------------------------------------------ SYNTHETIC samples from the fitted model
def _draw(theta, D, lay, rng, gi, max_rounds=60, pick=None, other=None):
    """One accepted supernova per object of D: (3, n) values and (q, n) true host values.  Rejection acts on the triple
    (alternative, host value, supernova), so the hosts and redshifts of the survivors are right as well.  nan where nothing was accepted.
    pick: integer column that receives the number of the alternative that was drawn;  other: boolean column that receives the kind.
    The kind is drawn first and kept until one of that kind passes, or, with prior "before", anew in every trial."""
    y, h, todo, k = np.full((3, D.n), np.nan), np.full((D.q_raw, D.n), np.nan), np.arange(D.n), 3
    lim, wid = D.lim, D.wid
    root_of = lambda C: (lambda v, U: U * np.sqrt(np.maximum(v, 0))[:, None, :])(*np.linalg.eigh(C))                    # noqa: E731
    root = root_of(D.cov)
    if lay.fit_errors:
        root = root * _error_scale(theta, lay, gi).T[:, :, None]
    if lay.other:
        (M2, x2, c2, *ls, rho), before = theta[lay.i_other], lay.other["prior"] == "before"
        p_ia, (sm, sx, sc) = 1 / (1 + np.exp(-_log_odds(theta, D, lay, gi))), np.exp(ls)
        two = rng.random(D.n) >= p_ia
    if lay.templates:
        shift = D.T @ theta[lay.i_t]
    if D.given:
        cum, first = np.cumsum(np.exp(D.slw)), np.append(np.flatnonzero(np.diff(D.so, prepend=-1)), D.S)
        dy = D.alt.get("dy")
        extra = root_of(D.alt["cov_add"][[0, 1, 2, 1, 3, 4, 2, 4, 5]].T.reshape(-1, 3, 3)) if "cov_add" in D.alt else None
    for _ in range(max_rounds):
        i = np.repeat(todo, k)
        m = len(i)
        e = np.clip(np.searchsorted(cum, i + rng.random(m), side="right"), first[i], first[i + 1] - 1) if D.given else i          # the alternative
        if D.p is not None:
            H = (rng.random(m) < D.sp[e]).astype(float)[None]
        else:
            H = (D.h_mean[e] + np.einsum("mjk,mk->mj", D.h_root[e], rng.normal(size=(m, D.h_root.shape[2])))).T
        M, al, be, mx, lsx, mc, lsc, lt, R, lsi = lay.local(theta, gi[i], lay.basis(H, None if D.sz is None else D.sz[e]))
        z = rng.normal(size=(7, m))
        x, u, E = mx + np.exp(lsx) * z[0], mc + np.exp(lsc) * z[1], np.exp(lt) * rng.gamma(lay.dust_shape, 1 / lay.dust_shape, m)
        o = np.array([M + D.smu[e] - al * x + be * u + R * E + np.sqrt(np.exp(2 * lsi) + D.v[i]) * z[5], x, u + E])
        if lay.other:
            kind, q = rng.random(m) >= p_ia[i] if before else two[i], rng.normal(size=(4, m))
            drift = theta[lay.i_a] * (D.sz[e] - lay.other["slope_z"]) if lay.i_a >= 0 else 0.0
            o = np.where(kind, [M2 + drift + D.smu[e] + sm * q[0] + np.sqrt(D.v[i]) * q[3], x2 + sx * q[1], c2 + sc * (rho * q[0] + np.sqrt(1 - rho ** 2) * q[2])], o)
        if lay.templates:
            o += shift[e].T
        o += np.einsum("mjk,km->jm", root[i], z[2:5])
        if D.given and extra is not None:
            o += np.einsum("mjk,km->jm", extra[e], rng.normal(size=(3, m)))
        if D.given and dy is not None:
            o -= dy[:, e]
        ok = o[0] + D.kco[i] * o[2] + np.where(np.isfinite(lim[i]), wid[i] * z[6], 0) <= lim[i]
        ok &= (o[2] >= D.windows[0][i]) & (o[2] <= D.windows[1][i]) & (o[1] >= D.windows[2][i]) & (o[1] <= D.windows[3][i])
        j = np.flatnonzero(ok)
        got, f = np.unique(i[j], return_index=True)
        y[:, got], h[:, got] = o[:, j[f]], H[:, j[f]]
        if pick is not None:
            pick[got] = D.sk[e[j[f]]]
        if lay.other and other is not None:
            other[got] = kind[j[f]]
        todo = np.setdiff1d(todo, got, assume_unique=True)
        if not len(todo):
            break
        k = min(4 * k, max(3, 400000 // len(todo)))
    return y, h


def _dress(data, selection, host_prior="normal", basis=None):
    """A _Data without supernova values: only distances, errors, hosts and selection.  basis: that of a fitted model."""
    d = {k: data[k] for k in (*INPUTS, "alt") if data.get(k) is not None}
    y = np.zeros(len(np.asarray(d["cov"])))
    return _Data(**{**d, "mB": y, "x1": y, "c": y}, selection=data.get("selection") if selection is None else selection,
                 host_prior=data.get("host_prior", host_prior), check=False, **_basis_of(data, basis))


def _basis_of(data, basis):
    """host_basis and host_names for new data: those of the fitted model, or those that a data dict brings for a dict of parameters."""
    return dict(host_basis=data.get("host_basis", "linear"), host_names=data.get("host_names")) if basis is None else dict(host_basis=basis.spec, host_names=basis.host_names)


def _group_index(lay, D, survey):
    """Which survey's own parameters each object of D takes."""
    if survey is None and lay.groups == D.groups:
        return D.gi
    if survey is None and all(u in lay.groups for u in D.groups):
        return np.array([lay.groups.index(u) for u in D.g])
    if survey is None and len(lay.groups) > 1:
        raise ValueError(f"the model has parameters for each of {lay.groups}: say with survey= which ones the new data take")
    return np.full(D.n, 0 if survey is None else lay.groups.index(str(survey)))


def _suits(lay, D, gi):
    """Raise where new data do not bring what the model needs."""
    if not lay.other and np.isfinite(D.odds).any() | (D.odds == -np.inf).any():
        raise ValueError("the data bring p_ia below 1, but the model has no second kind of supernova: fit it with p_ia or other=True, or leave p_ia out")
    if lay.other:
        if (np.isnan(D.odds) & (lay.i_q0[gi] < 0)).any():
            raise ValueError("the model has no fitted share of the second kind for these supernovae: give p_ia, the probability of each to be type Ia")
        if lay.i_a >= 0 and (D.sz is None or not np.isfinite(D.sz).all()):
            raise ValueError("the mean brightness of the second kind changes with redshift in this model: give z")
    J, have = len(lay.i_t), 0 if D.T is None else D.T.shape[2]
    if J != have:
        raise ValueError(f"the model has {J} templates, the data bring {have}: give templates of shape ({D.n}, 3, {J}), zero where one does not apply" if J else
                         "the data bring templates that the model does not have")


def _layout_of(params, D, dust_shape=1, data=None):
    """The layout that a dict of parameters describes.  Plain values beside their logarithms (tau0 beside lt0) are allowed if they agree."""
    logs = {k.replace(a, b, 1): k for k in params for a, b in PLAIN.items() if k.split("[")[0] == a}
    wrong = [f"{k} and {logs[k]}" for k in params if k in logs and not np.isclose(params[k], np.exp(params[logs[k]]), equal_nan=True)]
    if wrong:
        raise ValueError(f"{wrong} disagree: change the logarithm")
    # Like a fitted model applied to new data, the parameter dictionary supplies the population only.
    params = {k: v for k, v in params.items() if k not in logs and k.split("[")[0] not in ("m_lim", "lw")}
    word = {s: w for _, s, w in _LOCAL if w}
    split = [(k.split("[")[0], k.split("[")[1][:-1] if "[" in k else None) for k in params]
    data = data or {}
    second = _second_kind(({} if data.get("other") in (None, True) else data["other"]) | dict(calibrate="p.A" in params), D) if "other.M" in params else None
    hosts = list(dict.fromkeys(b for a, b in split if a in word and b is not None)) if D.basis.linear else D.basis.names
    lay = _Layout(D.q, D.groups, {word[a] for a, _ in split if a in word}, {a for a, b in split if a in _LOCAL_BASE and b is not None}, (), hosts or None, dust_shape, D.basis,
                  second, [k for k, v in {"all": "le", **ERRORS}.items() if v in {a for a, _ in split}], _template_spec(D, data.get("template_names"), None))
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
    data       dict with cov, mu and, where they apply, sigma_mu, host, host_err, p_low, groups, z, alt; default: the data of the fit
               host_prior defaults to the fit's choice, or "normal" for a dict of parameters.  With alternatives one of them is drawn for
               every supernova by its weight (alt_drawn), and the values are those a fit at the redshift of the table would give.
               For a dict of parameters named gamma[h] ... data also brings host_basis (and host_names)
    selection  as in fit. Replaces the selection if given. Defaults to data["selection"] or, without new data, the fitted selection.
               With new data, m_lim and width from the original fit or its parameter dict do not apply.
               Of the second kind the draw takes the share from p_ia of the data, or the fitted one (is_other marks it); fitted error scales multiply
               cov; templates must come with the data, zero where they do not apply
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
                per_row = lambda u, k: np.ndim(D.sel[u][k]) > 0                                                        # noqa: E731
                selection = {u: dict(D.sel[u], m_lim=lim if per_row(u, "m_lim") else lim[i], width=wid if per_row(u, "width") else wid[i])
                             for u, i in zip(D.groups, first)}
            D._selection(selection, check=False)
        else:
            D = _dress(data, selection, model["_data"].host_prior, lay.basis)
            if lay.q and D.q != lay.q:
                raise ValueError(f"model has {lay.q} host variables, data have {D.q}")
    elif data is None:
        raise ValueError("a dict of parameters needs data=: cov, mu and the host columns of the supernovae to draw")
    else:
        D = _dress(data, selection)
        lay, theta = _layout_of(model, D, dust_shape, data)
    pick, other, gi = np.full(D.n, -1) if D.given else None, np.zeros(D.n, bool), _group_index(lay, D, survey)
    _suits(lay, D, gi)
    y, h = _draw(theta, D, lay, np.random.default_rng(seed), gi, pick=pick, other=other)
    o = dict(mB=y[0], x1=y[1], c=y[2], cov=D.cov, mu=D.mu, sigma_mu=np.sqrt(D.v), groups=D.g, selection=D.sel)
    o |= {"p_low": D.p} if D.p is not None else {"host": D.h_obs, "host_err": D.h_obs_err} if D.q else {}
    if D.h_obs is not None and D.host_prior != "normal":
        o["host_prior"] = D.host_prior
    if D.z is not None:
        o["z"] = D.z
    if not D.basis.linear:
        o |= dict(host_basis=D.basis.spec, host_names=D.basis.host_names)
    if D.typed:
        o["p_ia"] = 1 / (1 + np.exp(-D.odds))
    if lay.other:
        o |= dict(is_other=other, other={k: v for k, v in lay.other.items() if k != "free"})
    if lay.fit_errors:
        o["fit_errors"] = lay.fit_errors
    if lay.templates:
        o |= dict(templates=D.T if D.S == D.n else _per_slot(D), template_names=lay.templates["names"])
        if lay.templates["prec"] is not None:
            o["template_prior"] = np.linalg.inv(lay.templates["prec"])
    if D.given:                                                   # what the alternatives hold is not repeated, so that fit(**inputs(sample)) takes it
        o = {k: v for k, v in o.items() if k not in D.given} | dict(alt=D.given, alt_drawn=pick)
    return o | dict(host_true=h.T, kept=np.isfinite(y[0]), SYNTHETIC=True)


def _per_slot(D):
    """The templates as (n, alternatives, 3, templates)."""
    o = np.zeros((D.n, D.K_alt, *D.T.shape[1:]))
    o[D.so, D.sk] = D.T
    return o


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
    if sample.get("alt") is not None:
        o["alt"] = {a: floats(v)[k] for a, v in sample["alt"].items() if v is not None}
    o |= {a: sample[a] for a in OPTIONS if a in sample}
    return o | {"selection": _kept_selection(sample.get("selection"), k)}


def _kept_selection(selection, k):
    """The selection for the rows k: limits given per supernova are cut with them."""
    if k.all() or not isinstance(selection, dict):
        return selection
    o = {a: _kept_selection(v, k) if isinstance(v, dict) else v for a, v in selection.items()}
    for a in {"m_lim", "width", "k_c"} & set(o):
        if np.ndim(o[a]):
            if np.shape(o[a]) != k.shape:
                raise ValueError(f"selection {a} needs one value per row of the sample")
            o[a] = floats(o[a])[k]
    return o


# ------------------------------------------------------------------ what the brightness difference is made of
NEEDS = (("alpha", "mx0", "mx"), ("beta", "mc0", "mc"), ("lt0", "lt", "R0", "r"), ("M", "gamma"))
PARTS = {"width": "narrower or wider light curves: -alpha times the change of the mean x1",
         "intrinsic colour": "bluer or redder supernovae before dust: beta times the change of the mean intrinsic colour",
         "dust": "change of the mean dimming by dust, R times the mean dust colour",
         "grey": "what is left at the same width and the same colour, seen in all colours alike"}


def decompose(fit, h1=1.0, h0=0.0, alpha=0.0, beta=0.0, boot=None, survey=None, z=None):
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
    Class fits (p_low): h1 = 1, h0 = 0.  Several host variables: h1 and h0 are sequences.  With a host_basis h1 and h0 are still host
    values (for a step at 0: h1 = -0.5, h0 = 0.5 is the step), and z is the redshift at which the two hosts are compared.
    boot: use the bootstrap covariance instead of the larger of Hessian and sandwich.
    survey: which survey, when a slope, the dust or its cost is set per survey (per_group); the default ones do not enter the parts.
    With a second kind of supernova the parts describe the type Ia ones; templates and error scales are not in them.
    A part that needs a parameter at the edge of its range is nan; the total is still given, unless the mean dust colour ran above 1 mag.
    Returns dict(table (part, value, err, meaning), cov (4, 4), notes).
    """
    lay, F = fit["_layout"], fit["_free"]
    if not lay.q:
        raise ValueError("the fit has no host variable")
    if survey is None and (np.ptp(lay.base[[1, 2, 7, 8]], axis=1) > 0).any():
        raise ValueError(f"the parts differ between {lay.groups}: say with survey= which one")
    h = [lay.basis(np.broadcast_to(np.asarray(q, float), (fit["_data"].q_raw,))[:, None], z) for q in (h1, h0)]
    g = np.array([0 if survey is None else lay.groups.index(str(survey))])
    if not lay.basis.linear and np.array_equal(*h):
        raise ValueError(f"the host values {h1} and {h0} are the same for this host_basis: say which two hosts to compare, one on each side of the step")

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


def compare_shapes(data, shapes=("linear", ("step", 0.0), ("hinge", 0.0)), h1=None, h0=None, at_z=None, **options):
    """Fit the same supernovae with several shapes of the dependence on the host (host_basis of fit) and compare them.

    data      the arguments of fit as a dict, with a continuous host variable; options go to every fit
    h1, h0    host values between which the difference is given (at_z: at this redshift, for shapes that use it).  Default: the 84th and
              16th percentile of the measured values
    Returns dict(table, fits, h1, h0, notes).  Table: nll, the number of parameters n_par, d_nll and d_aic (2 nll + 2 n_par) above the best, and
    from decompose the grey part and the total of the difference in brightness h1 minus h0, positive: fainter at h1.  "linear" is a special case
    of a hinge, so a hinge never has the larger nll: twice the difference follows chi-square with one degree of freedom per bend (five in the
    default model).  A step and a line are not nested.  If two shapes fit equally well, the spread of their grey parts is an error of its own.
    SYNTHETIC, 40 samples of 5,000 deep supernovae each, host values 9.4 and 10.7.  A step of 0.05: the line and a hinge at 0 give 0.035, and the
    line is worse by 31 to 63 in nll.  A line of 0.065: the step gives 0.074 and is worse by 63 in nll.  A smooth ramp of 0.040 (logistic, 0.3 dex
    wide): line and hinge at 0 give 0.030, the step 0.038, bends at -0.5 and 0.5 0.040; there d_aic between line and step is about 1, so the data
    do not choose.
    """
    fits, rows = [], []
    for s in shapes:
        f = fit(**{**data, **options, "host_basis": s})
        if h1 is None or h0 is None:
            x = f["_data"].h_obs
            if x is None:
                raise ValueError("compare_shapes needs a continuous host variable: host=, not p_low")
            low, high = np.quantile(x, [0.16, 0.84], axis=0)
            h1, h0 = high if h1 is None else h1, low if h0 is None else h0
        t = decompose(f, h1, h0, z=at_z)["table"].set_index("part")
        rows.append(dict(shape=s if isinstance(s, str) else " ".join(map(str, s)) if isinstance(s, tuple) else getattr(s, "__name__", "function"), nll=f["nll"], n_par=len(f["names"]),
                         converged=f["converged"], grey=t.value["grey"], err_grey=t.err["grey"], total=t.value["total"], err_total=t.err["total"]))
        fits.append(f)
    t = pd.DataFrame(rows)
    aic = 2 * (t.nll + t.n_par)
    t.insert(3, "d_nll", t.nll - t.nll.min())
    t.insert(4, "d_aic", aic - aic.min())
    near = [q for q, d in zip(t["shape"], t.d_aic) if 0 < d < 4]
    notes = [f"best for its number of parameters: {t['shape'][int(aic.argmin())]}" + (f"; these data do not tell it from {near} (d_aic below 4)" if near else "")]
    notes += [f"{q}: did not converge" for q, ok in zip(t["shape"], t.converged) if not ok]
    return dict(table=t, fits=fits, h1=h1, h0=h0, notes=notes)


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

    data_b      dict with the columns of fit (mB ... groups, z, alt, p_ia, templates), for the same kind of host variable; selection_b as in fit
                host_prior defaults to the choice made in A, host_basis is that of A.  With alternatives the residual is taken at the mean
                distance modulus of the alternatives, in the data and in the draws alike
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
    lay, F, u0, (a, b) = fit_a["_layout"], fit_a["_free"], fit_a["_u"], fit_a["_range"]
    D = _Data(**{k: data_b[k] for k in (*INPUTS, "alt") if data_b.get(k) is not None}, selection=sel, host_prior=data_b.get("host_prior", fit_a["_data"].host_prior),
              **_basis_of(data_b, lay.basis))
    if D.q != lay.q:
        raise ValueError(f"survey A was fitted with {lay.q} host variables, survey B brings {D.q}")
    gi, rng = _group_index(lay, D, survey), np.random.default_rng(seed)
    _suits(lay, D, gi)
    f = lay.local(fit_a["_theta"], gi, D.sum(D.H * np.exp(D.lw)))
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
    if lay.fit_errors:
        notes.append("the error scales found in A multiply the stated errors of B too: divide cov of B by their squares if they do not belong to B")
    if lay.other:
        notes.append("the observed rows hold both kinds of supernovae, as the predicted ones do: the share of the second kind in B follows from " +
                     ("p_ia of B" if D.typed else "the host, as fitted in A"))
    wide = t[t.err_parameters > 3 * t.err_sampling]
    if len(wide):
        notes.append(f"survey A leaves {len(wide)} of {len(t)} rows open by more than 3 times the sampling error of B: agreement there says little")
    return dict(table=t, chi2=T2, dof=K, p=p, offset=float(obs[-1] - pred[-1]), err_offset=float(tot[-1]), alpha=alpha, beta=beta, notes=notes + fit_a["notes"], n=D.n)


# ------------------------------------------------------------------ limits in observed bands
def selection_from_depth(z, band_limits, model="salt3", version=None, width=0.3, c_window=None, x1_window=None):
    """selection= for a survey whose limits hold in observed bands: the limit in mB and its colour term move with redshift.

    band_limits  {sncosmo band: AB magnitude at maximum at which half of the supernovae are kept}, e.g. {"lssti": 23.5}, corrected for the
                 Milky Way like mB.  z is the redshift at which the light curves were fitted
    The survey keeps a supernova if m_band < limit at maximum in some band, m_band = mB + D(z) + K(z) c, from the SALT model at x1 = 0, |c| = 0.05:
        m_lim = limit - D(z),  k_c = K(z)
    With several bands the one that reaches the largest m_lim is taken: the union of two is then a little too small near a crossing.
    mB is that of lightcurves.fit_salt (10.365 - 2.5 log x0); add the offset to m_lim for another zero point.  The change with x1, below
    0.06 mag per unit, is left out.  LSST i with salt3: D = 0.32, -0.28 and K = -1.7, -0.4 at z = 0.15, 0.6.
    Returns dict(selection=dict(m_lim (n,), width, k_c (n,), c_window, x1_window), band (n,), table (z, band, D, K)).
    """
    import sncosmo
    from .lightcurves import _salt_source
    z = np.atleast_1d(floats(z))
    if not np.isfinite(z).all() or (z <= 0).any() or not band_limits:
        raise ValueError("need positive finite redshifts and at least one band limit")
    m = sncosmo.Model(_salt_source(model, version))
    x0, grid = 10 ** (-0.4 * (20.0 - 10.635 + 0.27)), np.linspace(z.min(), z.max(), max(2, int(np.ceil(np.ptp(z) / 0.02)) + 1))
    days, rows = np.linspace(-10, 10, 41), []
    lim, kc, band = np.full(len(z), -np.inf), np.zeros(len(z)), np.full(len(z), "", object)

    def peak(b, q, c):
        m.set(z=q, t0=0.0, x0=x0, x1=0.0, c=c)
        f = m.bandflux(b, days * (1 + q), 0.0, "ab").max()
        return -2.5 * np.log10(f) if f > 0 else np.nan
    for name, limit in band_limits.items():
        b = sncosmo.get_bandpass(name)
        ok = [m.source.minwave() * (1 + q) <= b.minwave() and b.maxwave() <= m.source.maxwave() * (1 + q) for q in grid]
        D, K = np.array([(peak(b, q, 0.0) - 20.0, (peak(b, q, 0.05) - peak(b, q, -0.05)) / 0.1) if o else (np.nan, np.nan) for q, o in zip(grid, ok)]).T
        rows.append(pd.DataFrame(dict(z=grid, band=str(name), D=D, K=K)))
        here = float(limit) - np.interp(z, grid, D)               # nan beside a redshift where the band leaves the model
        use = here > lim
        lim[use], kc[use], band[use] = here[use], np.interp(z, grid, K)[use], str(name)
    none = ~np.isfinite(lim)
    if none.any():
        raise ValueError(f"{int(none.sum())} redshifts ({z[none].min():.2f} to {z[none].max():.2f}) at which no band lies inside {model}")
    return dict(selection=dict(m_lim=lim, width=width, k_c=kc, c_window=c_window, x1_window=x1_window), band=band.astype(str), table=pd.concat(rows, ignore_index=True))


# ------------------------------------------------------------------ a SYNTHETIC world with known truth
SURVEYS = {"near": dict(z=(0.015, 0.12), m_lim=18.6, noise=(0.04, 0.25, 0.030), m0=17.5),
           "deep": dict(z=(0.08, 0.85), m_lim=23.3, noise=(0.04, 0.35, 0.035), m0=22.0)}
TRUTH = dict(M=-19.3, gamma=0.0, alpha=0.15, beta=2.0, mx0=-0.4, mx=0.6, lsx0=np.log(0.9), mc0=-0.05, mc=0.0, lsc0=np.log(0.04),
             lt0=np.log(0.08), lt=0.0, R0=3.0, r=0.0, lsi0=np.log(0.10))


def world(n=1000, survey="near", host="class", seed=0, dust_shape=1.0, logistic=False, limit=True, width=0.35, k_c=0.0, c_window=(-0.3, 0.3),
          x1_window=(-3.0, 3.0), correlated=True, noise=1.0, sigma_v=250.0, logm_err=0.12, pairs=0.0, x1_split=0.0, bend=0.0, photo_z=None,
          dy_dz=(0.0, 2.0, -1.3), contam=None, other=(0.9, -0.3, 0.15, 0.7, 1.5, 0.15), stated=1.0, **truth):
    """A SYNTHETIC survey with known truth: hosts, dust, peculiar velocities, correlated errors that grow for faint objects, and cuts.

    n          supernovae that pass the selection, per survey
    survey     "near" (z 0.015 to 0.12, limit 18.6) or "deep" (z 0.08 to 0.85, limit 23.3), or a tuple of both
    host       "class": brightness, dust ... step at log M = 10, and p_low is given.  "linear": they follow log M - 10
    truth      any of TRUTH by name: gamma, r, lt, mx ... are the change with the host (class 1 = low mass, or per dex)
    Ways to break the model of fit: dust_shape (gamma-law dust; fit takes 1, exponential, unless told), logistic (selection), x1_split (two peaks of
    x1 this far apart), bend (extra slope of brightness with x1 below 0).  correlated=False switches off the correlations of
    the errors, limit=False the magnitude limit, pairs puts a share of the supernovae in the galaxy of another one.
    photo_z=(s0, s1): photometric redshifts that scatter by s0 (1 + z) in hosts above and s1 (1 + z) in hosts below log M = 10.  Then z and mu are
    the photometric ones, (mB, x1, c) moves by dy_dz times the redshift error, windows and limit act on the moved values, and z_true, z_err and
    dy_dz are returned too: fit it with alt=redshift_alternatives(w["z"], w["z_err"], w["dy_dz"], prior="volume") and mu=None.
    contam=(f0, f1): this share of the supernovae that pass, in hosts above and below log M = 10, is no type Ia: brighter or fainter than M by a normal
    law, x1 and c from normal laws too, other = (mean mB - mu - M, x1, c, and their scatters), drawn until they pass the same limit and windows.
    is_other (n,) marks them and share_other (n,) is f0 or f1.  stated: the errors that cov holds, as a multiple of the real ones.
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
                   logm_err, pairs, x1_split, bend, photo_z, dy_dz, contam, other, stated, **truth) for i, u in enumerate(survey)]
        o = {k: np.concatenate([q[k] for q in w]) for k in w[0] if isinstance(w[0][k], np.ndarray)}
        o["galaxy"] = np.concatenate([[f"{u}-{g}" for g in q["galaxy"]] for u, q in zip(survey, w)])
        return o | dict(selection={u: q["selection"] for u, q in zip(survey, w)}, truth=w[0]["truth"], SYNTHETIC=True)
    if host not in ("class", "linear"):
        raise ValueError("host must be 'class' or 'linear'")
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if not np.isfinite([noise, sigma_v, logm_err, width]).all() or min(noise, sigma_v, logm_err, width) < 0:
        raise ValueError("noise, sigma_v, logm_err and width must be finite and nonnegative")
    if not (np.isfinite(stated) and stated > 0) or contam is not None and not all(0 <= f < 1 for f in contam):
        raise ValueError("stated must be positive, contam two shares from 0 to below 1")
    if not np.isfinite(dust_shape) or dust_shape <= 0:
        raise ValueError("dust_shape must be positive and finite")
    c_window, x1_window = _window("c_window", c_window), _window("x1_window", x1_window)
    q, S, rng, out, have = {**TRUTH, **truth}, SURVEYS[survey], np.random.default_rng(seed), [], 0
    g = np.linspace(*S["z"], 2000)
    d = COSMO.comoving_mpc(g)
    cum = np.cumsum(d ** 2 * np.gradient(d, g) * (1 + g) ** 0.5)
    empty_batches = 0

    def passes(o):
        N = len(o["c"])
        k = np.ones(N, bool)
        if limit:
            t = rng.logistic(0, 0.6 * width, N) if logistic else rng.normal(0, width, N)
            k &= o["mB"] + k_c * o["c"] + t < S["m_lim"]
        for col, win in (("c", c_window), ("x1", x1_window)):
            if win is not None:
                k &= (o[col] > win[0]) & (o[col] < win[1])
        return k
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
        if contam is not None:
            o["share_other"] = np.where(logm < 10, contam[1], contam[0])
        k = np.ones(N, bool)
        if photo_z is not None:
            s = np.where(logm < 10, photo_z[1], photo_z[0]) * (1 + z)
            seen = z + s * rng.normal(size=N)
            k = seen > 0.01
            seen = np.where(k, seen, 0.01)
            for col, j in zip(("mB", "x1", "c"), dy_dz):
                o[col] = o[col] + j * (seen - z)
            o.update(z=seen, z_true=z, z_err=s, dy_dz=np.tile(floats(dy_dz), (N, 1)), mu=o["mu"] + COSMO.mu(seen) - mu)
        k &= passes(o)
        empty_batches = 0 if k.any() else empty_batches + 1
        if empty_batches >= 32:
            raise ValueError(f"no SYNTHETIC supernova passed selection in {empty_batches} consecutive batches. Check the cuts and model")
        out.append({a: b[k] for a, b in o.items()})
        have += int(k.sum())
    o = {a: np.concatenate([b[a] for b in out])[:n] for a in out[0]}
    if contam is not None:
        o["is_other"] = rng.random(n) < o["share_other"]
        todo, moved = np.flatnonzero(o["is_other"]), o["z"] - o["z_true"] if photo_z is not None else np.zeros(n)
        true_mu = o["mu"] - (COSMO.mu(o["z"]) - COSMO.mu(o["z_true"]) if photo_z is not None else 0.0)
        for _ in range(1000):
            if not len(todo):
                break
            i = np.repeat(todo, max(1, 4000 // len(todo)))        # many trials at once for the few that seldom pass
            y = np.array(other[:3]) + np.array(other[3:]) * rng.normal(size=(len(i), 3)) + np.outer(moved[i], dy_dz)
            y += np.einsum("nij,nj->ni", np.linalg.cholesky(o["cov"][i]) if noise else o["cov"][i], rng.normal(size=y.shape))
            y[:, 0] += q["M"] + true_mu[i] + rng.normal(size=len(i)) * o["sigma_mu"][i]
            k = np.flatnonzero(passes(dict(mB=y[:, 0], x1=y[:, 1], c=y[:, 2])))
            got, first = np.unique(i[k], return_index=True)
            for a, v in zip(("mB", "x1", "c"), y[k[first]].T):
                o[a][got] = v
            todo = np.setdiff1d(todo, got)
        if len(todo):
            raise ValueError(f"{len(todo)} supernovae of the second kind never passed the selection: check contam and other")
    o["cov"] = o["cov"] * stated ** 2
    sel = dict(m_lim=S["m_lim"] if limit else np.inf, width=width if limit else 0.0, k_c=k_c, c_window=c_window, x1_window=x1_window)
    return o | dict(selection=sel, truth=q, SYNTHETIC=True)

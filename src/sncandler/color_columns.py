"""Gaussian color plus a gamma-distributed positive column.

Analytic scores extend dustlaw.core_tail_logpdf to variable means and scales.
For a gamma with shape 2 and scale t, apply (1 + d/d log t) to the exponential
density or CDF with mean t. The formula includes errors via the *total* Gaussian
width. It describes a probability model, not an extinction law.
"""
import numpy as np
from scipy.special import erfcx, log_ndtr, ndtr

_LOG_SQRT_2PI = .5 * np.log(2 * np.pi)
_TAIL = (1., -2., 10., -74., 706., -8162., 110410., -1708394.)      # x + phi/Phi in powers of -1/x: 1/u - 2/u^3 + 10/u^5 ...


def _mills(x, z):
    """(log[phi(z)/lam], k = x + lam, dk/dx = 1 - lam k) with lam = phi(x)/Phi(x).

    x is about -width/column.  For a small column lam and -x agree to all digits, so k (about -1/x) is lost if it is taken as
    their difference; erfcx keeps lam itself, and below x = -30 the asymptotic series gives k and its slope (relative error below 1e-10)."""
    neg = x < 0
    y = np.where(neg, x, 0.)
    lam = np.where(neg, np.sqrt(2 / np.pi)/erfcx(-y/np.sqrt(2)), np.exp(-.5*x*x - _LOG_SQRT_2PI - log_ndtr(x)))
    log_a = np.where(neg, -.5*z*z - _LOG_SQRT_2PI - np.log(np.where(neg, lam, 1.)),
                     .5*x*x - .5*z*z + log_ndtr(x))
    v = 1/np.where(x < -30, -x, np.inf)
    n = np.arange(len(_TAIL))
    power = v[..., None]**(2*n)
    k = np.where(x < -30, v*(power @ _TAIL), x + lam)
    slope = np.where(x < -30, v*v*(power @ (np.array(_TAIL)*(2*n + 1))), 1. - lam*k)
    return log_a, k, slope


def column_terms(c, mean, width, column, shape=1):
    """Return log pdf, its score, CDF, and CDF derivatives in the uncut population.

    The final axis of both derivatives is (mean, log width, log column). Column
    denotes the mean of the gamma variate at shape 1 or 2, not its scale. Use
    shape 0 for a zero column, in which case the column argument is ignored.
    Broadcast the four numerical arguments. Include the color uncertainty in
    width. Renormalize externally for selection or mixture components.
    A small column goes over to the Gaussian (shifted by the column): checked against
    the convolution down to column = 1e-6 at width 0.045, density and scores to 1e-10.
    """
    if shape not in (0, 1, 2):
        raise ValueError("only a point mass, exponential, or gamma shape 2 is supported")
    if np.any(np.asarray(width) <= 0) or (shape and np.any(np.asarray(column) <= 0)):
        raise ValueError("width and positive-component mean must be positive")
    z = (np.asarray(c, float) - mean) / width
    logphi = -.5*z*z - _LOG_SQRT_2PI
    if not shape:
        pdf_z = np.exp(logphi)
        return (logphi - np.log(width),
                np.stack((z / width, z*z - 1., np.zeros_like(z)), -1),
                ndtr(z), np.stack((-pdf_z / width, -z*pdf_z, np.zeros_like(z)), -1))
    q = np.asarray(width) * shape / column
    log_a, k, slope = _mills(np.asarray(z - q), z)
    a = np.exp(log_a)
    log_p = log_a + np.log(q) - np.log(width)
    dz = k - z
    dq = -k
    if shape == 2:
        t = q*k
        tz = q*slope
        tq = k - tz
        log_p = log_p + np.log(t)
        dz = dz + tz/t
        dq = dq + tq/t
        cdf = ndtr(z) - a*(1. + t)
        cdf_q = a*(k*(1. + t) - tq)
    else:
        cdf = ndtr(z) - a
        cdf_q = a*k
    cdf_z = np.exp(log_p)*width
    return (log_p, np.stack((-dz/width, -z*dz + q*dq, -1. - q*dq), -1),
            cdf, np.stack((-cdf_z/width, -z*cdf_z + q*cdf_q, -q*cdf_q), -1))


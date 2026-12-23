"""Gaussian color plus a gamma-distributed positive column.

Analytic scores extend dustlaw.core_tail_logpdf to variable means and scales.
For a gamma with shape 2 and scale t, apply (1 + d/d log t) to the exponential
density or CDF with mean t. The formula includes errors via the *total* Gaussian
width. It describes a probability model, not an extinction law.
"""
import numpy as np
from scipy.special import log_ndtr, ndtr

_LOG_SQRT_2PI = .5 * np.log(2 * np.pi)


def column_terms(c, mean, width, column, shape=1):
    """Return log pdf, its score, CDF, and CDF derivatives in the uncut population.

    The final axis of both derivatives is (mean, log width, log column). Column
    denotes the mean of the gamma variate at shape 1 or 2, not its scale. Use
    shape 0 for a zero column, in which case the column argument is ignored.
    Broadcast the four numerical arguments. Include the color uncertainty in
    width. Renormalize externally for selection or mixture components.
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
    x = z - q
    lc = log_ndtr(x)
    lam = np.exp(-.5*x*x - _LOG_SQRT_2PI - lc)
    log_a = q*(.5*q - z) + lc
    a = np.exp(log_a)
    k = x + lam
    log_p = log_a + np.log(q) - np.log(width)
    dz = lam - q
    dq = -k
    if shape == 2:
        t = q*k
        tz = q*(1. - lam*k)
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


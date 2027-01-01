"""Photon averages of piecewise-linear throughputs and stellar f_nu."""
import numpy as np

# Six-point Gauss-Legendre integration on each interval between knots.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)
_T = .5 * (_NODES + 1.)
_W = .5 * _WEIGHTS


def support(w, r):
    """Keep one zero next to each outer positive response, including the linear wings."""
    w, r = np.asarray(w, dtype=float), np.asarray(r, dtype=float)
    on = np.flatnonzero(r > 0)
    if not len(on):
        raise ValueError("filter has no positive throughput")
    cut = slice(max(on[0] - 1, 0), on[-1] + 2)
    return w[cut], r[cut]


def _knots(w, r, x=None):
    # Bound the variation in 1/lambda on coarse filters and nonstandard template grids.
    # On the native grid all wavelength ratios are already below 1.006.
    knots = w if x is None else np.union1d(w, x[(x > w[0]) & (x < w[-1])])
    if np.any(knots[1:] > 1.1 * knots[:-1]):
        n = int(np.ceil((np.log(w[-1]) - np.log(w[0])) / np.log(1.1))) + 1
        knots = np.union1d(knots, np.geomspace(w[0], w[-1], n))
    response = np.interp(knots, w, r)
    # Integrate the two linear basis functions on each interval separately.
    # Interpolate r in the local coordinate even when adjacent knots are almost coincident.
    a, h = knots[:-1, None], np.diff(knots)[:, None]
    R = (1. - _T) * response[:-1, None] + _T * response[1:, None]
    photon = _W * h * R / (a + h * _T)
    weight = np.zeros_like(knots, dtype=float)
    weight[:-1] = photon @ (1. - _T)
    weight[1:] += photon @ _T
    return knots, weight


def pivot(w, r):
    """Photon pivot wavelength for a linearly interpolated response."""
    # Integrate lambda * R exactly on each interval.
    top = np.sum(np.diff(w) * ((2*w[:-1] + w[1:]) * r[:-1] + (w[:-1] + 2*w[1:]) * r[1:])) / 6.
    return float(np.sqrt(top / _knots(w, r)[1].sum()))


def stellar_weights(filt, x):
    """Weights for f_nu tabulated on the observed grid x. No extrapolation."""
    w, r = support(*filt)
    if w[0] < x[0] or w[-1] > x[-1]:
        raise ValueError("filter wings outside the stellar grid")
    knots, weight = _knots(w, r, x)
    # At each knot, distribute its integral between the enclosing template pixels.
    i = np.searchsorted(x, knots, side="right").clip(1, x.size - 1)
    t = (knots - x[i-1]) / (x[i] - x[i-1])
    a = np.bincount(i-1, weight * (1. - t), minlength=x.size)
    a += np.bincount(i, weight * t, minlength=x.size)
    return a / a.sum()

"""Polynomial moments with a weight on noisy observables.

For o = q + N(0, V), form an unbiased estimator of P(q) f(o) in expectation
over the noise. The polynomial P is in the latent signal, but f uses the
measured values. Do not use this as a point estimate of q for an object.

For a monomial indexed by (i,j,...), evaluate the product of the operators
o_i - V[i,:] grad on f, including derivatives of previously multiplied o_j.
The identity follows by Gaussian integration by parts conditional on q,V.
If the input has a hard measured cut, the weight extended by zero across
the cut needs sufficient boundary regularity for the order of the moment.
Selection on another noisy variable, noise dependent on a realized flux,
or an incorrectly specified V can all invalidate the identity.
"""
from functools import lru_cache

import numpy as np


def weighted_monomials(observed, covariance, axes, derivative):
    """Return a cached callable for rowwise corrected monomials.

    observed and covariance have shapes (n,d) and (n,d,d). axes lists the
    coordinates on which the weight depends. derivative(orders) returns the
    rowwise derivative for one tuple of nonnegative orders aligned with axes.
    For a constant unit weight, pass axes=() and derivative=lambda _: 1.0.
    The returned function takes a tuple with one index per polynomial factor,
    in any order. An empty tuple gives the measured weight itself. Each call
    returns a new array, so a result may be changed in place.
    """
    o, v = np.asarray(observed, float), np.asarray(covariance, float)
    if o.ndim != 2 or v.shape != (len(o), o.shape[1], o.shape[1]):
        raise ValueError("observed and covariance dimensions do not match")
    n, d = o.shape
    axes = tuple(axes)
    if len(set(axes)) != len(axes) or any(a < 0 or a >= d for a in axes):
        raise ValueError("invalid derivative axes")
    if not np.isfinite(o).all() or not np.isfinite(v).all():
        raise ValueError("inputs must be finite")
    if not np.allclose(v, v.transpose(0, 2, 1), atol=1e-11, rtol=1e-10):
        raise ValueError("covariance must be symmetric")

    @lru_cache(None)
    def moment(indices, orders):
        if not indices:
            return np.broadcast_to(np.asarray(derivative(orders), float), (n,))
        i, rest = indices[0], indices[1:]
        val = o[:, i] * moment(rest, orders)
        for k, j in enumerate(rest):
            val -= v[:, i, j] * moment(rest[:k] + rest[k+1:], orders)
        for k, j in enumerate(axes):
            more = orders[:k] + (orders[k]+1,) + orders[k+1:]
            val -= v[:, i, j] * moment(rest, more)
        return val

    def evaluate(indices=()):
        indices = tuple(sorted(indices))
        if indices and (indices[0] < 0 or indices[-1] >= d):
            raise ValueError("invalid monomial index")
        return moment(indices, (0,) * len(axes)).copy()        # the cached array itself feeds all higher moments

    evaluate.cache_clear = moment.cache_clear
    return evaluate

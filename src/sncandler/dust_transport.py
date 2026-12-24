"""Necessary restrictions from nonnegative foreground reddening in two fitted coordinates.

All inputs to these functions are in the same magnitude/color convention. The
law interval bounds effective attenuation per fitted color, not R_V. Nothing
here asserts that the latent means of two selected groups are equal.
"""
from __future__ import annotations
import numpy as np
from .samples import floats


def screen_coordinates(peak, color, lower, upper):
    """Return the two additive foreground coordinates in magnitude units."""
    if not np.isfinite([lower,upper]).all() or not lower<upper:
        raise ValueError('Finite effective law range with positive width required')
    y,c=np.broadcast_arrays(floats(peak),floats(color))
    return np.stack([y-lower*c,upper*c-y],axis=-1)


def intrinsic_limit(peak, color, lower, upper):
    """Sharp upper bound on a common mean intrinsic color from group means.

    The last dimension indexes groups, matched in the relevant controls.
    """
    a=screen_coordinates(peak,color,lower,upper)
    return np.min(a,axis=-2).sum(axis=-1)/(upper-lower)


def level_interval(peak, color, intrinsic, lower, upper):
    """Admissible intrinsic mean peak in every group at assumed intrinsic color.

    The final input axis indexes groups. A color per batch, as returned by
    intrinsic_limit, applies to all groups in that batch. To give different
    colors to the groups, include their axis explicitly.
    Infeasible intervals have a lower bound higher than their upper bound.
    """
    a=screen_coordinates(peak,color,lower,upper)
    q=floats(intrinsic)
    if q.ndim and q.shape==a.shape[:-2]:
        q=q[...,None]
    return np.stack([upper*q-a[...,1],lower*q+a[...,0]],axis=-1)


def split_monotone(values, cuts=(-.1,.1)):
    """Return increasing functions which sum pointwise to the input."""
    x=np.asarray(values,float)
    knots=np.asarray(cuts,float)
    if knots.ndim!=1 or np.any(np.diff(knots)<=0) or not np.isfinite(knots).all():
        raise ValueError('Use a sorted, strictly increasing sequence of finite cuts')
    if len(knots)==0:return x[...,None]
    # Partition in value space. Only the first term can be negative.
    u=np.maximum(x[...,None]-knots,0.)
    return np.concatenate([(x-u[...,0])[...,None],u[...,:-1]-u[...,1:],u[...,-1:]],axis=-1)


def infer_envelope(pieces, factor=1., alpha=.05):
    """Conservative upper bound for a sum of minima of expectations.

    Pieces have shape (B+1,K,J) for B bootstrap draws, K terms and J
    environments. Index zero contains the original estimates. The maximum
    over all assignments factorizes over terms. Include scale factors and
    any opposite signs in the inputs. Bootstrap validity still depends on
    the design and on the individual smooth component means.
    """
    v=floats(pieces)
    if (v.ndim!=3 or min(v.shape)<1 or v.shape[0]<3 or not np.isfinite(v).all()
        or not 0<alpha<1 or not 0<factor<np.inf):
        raise ValueError('Check shape, coverage and finiteness of bootstrap inputs')
    point=np.min(v[0],axis=1).sum()
    error=(v[0]-v[1:]).max(axis=2).sum(axis=1)
    correction=max(0.,np.quantile(error,1.-alpha))*factor
    return dict(point=float(point),penalty=float(correction),upper=float(point+correction),
                choices=np.argmin(v[0],axis=1))

def gaussian_color_tilt(peak, color, color_variance, peak_color_cov, tilt):
    """Unbiased sums of exponential weights and weighted first moments.

    Returns (weights, shifted peak, shifted color). This corrects zero-mean
    bivariate Gaussian measurement noise, conditional on known covariance,
    before selection. It does not correct a survey's imposed color window.
    """
    p,c,v,h,t=np.broadcast_arrays(*map(floats,(peak,color,color_variance,peak_color_cov,tilt)))
    if np.any(v<0.) or not all(np.isfinite(a).all() for a in (p,c,v,h,t)):
        raise ValueError('Check finite measurements, tilts and color variance')
    if np.any((v==0.)&(h!=0.)):
        raise ValueError('Exact color requires zero peak-color covariance')
    f=np.exp(-t*c-.5*t*t*v)
    if not np.isfinite(f).all():raise ValueError('Tilt exceeds available precision')
    return f,p+t*h,c+t*v

"""How much must the occurrence fractions of fixed components change?"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm
from ._covariance import check_covariance, gram_inverse, gram_scales
from .samples import floats


def endpoint_weights(exposure, control, multiplicity=None):
    """Opposite sides of a partially residualized continuous exposure.

    Return (B,2,N) weights in order lower/higher exposure and (B,N) residuals.
    Include an intercept in control. Multiplicities are nonnegative counts.
    """
    x,z=floats(control),floats(exposure)
    if x.ndim!=2 or not x.size:
        raise ValueError('Use a nonempty control matrix with an intercept')
    n,p=x.shape
    m=np.ones((1,n)) if multiplicity is None else np.atleast_2d(floats(multiplicity))
    if (z.shape!=(n,) or m.ndim!=2 or not len(m) or m.shape[1]!=n or np.any(m<0)
            or not all(np.isfinite(a).all() for a in (x,z,m))):
        raise ValueError('Check exposure, controls and multiplicity')
    h=(m@(x[:,:,None]*x[:,None,:]).reshape(n,-1)).reshape(-1,p,p)
    coef=(gram_inverse(h,rcond=1.e-11)@(m@(x*z[:,None]))[:,:,None])[:,:,0]
    r=z-coef@x.T
    e=m*r
    u=np.stack([np.maximum(-e,0.),np.maximum(e,0.)],axis=1)
    totals=u.sum(2)
    if np.any(totals.min(1)<=1.e-10*(m@abs(z))) or np.max(abs(totals[:,1]-totals[:,0])/totals.mean(1))>1.e-7:
        raise ValueError('No support for comparison, or missing intercept')
    w=u/totals[:,:,None]
    rms=gram_scales(h)/np.sqrt(m.sum(1))[:,None]
    if np.max(abs(((w[:,1]-w[:,0])@x)/rms))>2.e-7:
        raise ArithmeticError('Insufficient balance of controls')
    return w,r


def ratio_upper(est,cov,critical):
    """One-sided upper bound capped at one by inversion of linear contrasts.

    Order is numerator, denominator. The capped ratio is one for an empty
    denominator. Supports batches with leading dimensions of est and cov.
    A row with a non-finite estimate or covariance gives nan.
    """
    x,c,critical=map(floats,(est,cov,critical))
    if x.shape[-1:]!=(2,) or c.shape!=x.shape+(2,):
        raise ValueError('Need a covariance for each ratio')
    if not np.isfinite(critical).all() or np.any(critical<0.):
        raise ValueError('Critical values must be finite and nonnegative')
    bad=~(np.isfinite(x).all(-1)&np.isfinite(c).all((-2,-1)))
    check_covariance(c[~bad])
    a,b=x[...,0],x[...,1]
    def upper(t):
        var=c[...,0,0]-2*t*c[...,0,1]+t*t*c[...,1,1]
        return a-t*b+critical*np.sqrt(np.maximum(0.,var))
    hi=np.ones_like(a);lo=np.zeros_like(a)
    weak=(b<=critical*np.sqrt(np.maximum(0.,c[...,1,1])))|(upper(1.)>=0.)
    for i in range(42):
        t=(hi+lo)*.5
        accept=upper(t)>=0.
        lo=np.where(accept,t,lo)
        hi=np.where(accept,hi,t)
    return np.where(bad,np.nan,np.where(weak,1.,hi))


def binary_floor(a,b):
    """Minimum q-p implied by a pair of upper bounds on mixture ratios."""
    x=np.clip(floats(a),0.,1.);y=np.clip(floats(b),0.,1.)
    return (1.-x)*(1.-y)/np.maximum(1.-x*y,np.finfo(float).tiny)


def turnover(probability,covariance,alpha=.05):
    """Lower bounds from two endpoint distributions of three scores.

    Last axes are (lower,higher) exposure and (center CDF, bright, faint).
    Covariance ordered by exposure, then score. Input moments must include
    uncertainty in contrasts, centering and grouping as appropriate.
    """
    values=floats(probability)
    c=check_covariance(covariance)
    if values.shape[-2:]!=(2,3) or c.shape!=values.shape[:-2]+(6,6):
        raise ValueError('Expected two by three scores and their covariance')
    if not (0.<alpha<.5) or not np.isfinite(values).all():
        raise ValueError('Non-finite input or invalid confidence level')
    if values.min()< -1.e-7 or values.max()>1.+1.e-7:
        raise ValueError('Invalid probabilities')
    v=values.reshape(values.shape[:-2]+(6,))
    mid=v[...,3]-v[...,0]
    err=np.sqrt(np.maximum(0.,c[...,3,3]+c[...,0,0]-2*c[...,0,3]))
    def limits(z):
        a,b=[ratio_upper(v[...,s],c[...,s,:][...,s],z) for s in ([5,2],[1,4])]
        g=np.maximum(mid-z*err,0.)
        return dict(general=g,faint_ratio=a,bright_ratio=b,min_deep=1.-a,min_shallow=1.-b,
                    min_binary=np.maximum(g,binary_floor(a,b)),tail_only=binary_floor(a,b))
    return dict(center=mid,se=err,point=limits(0.),joint=limits(norm.isf(alpha/3.)),
               one_center=np.maximum(0.,mid-norm.isf(alpha)*err))


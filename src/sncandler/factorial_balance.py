"""Nonnegative approximate covariate balance across combinations of binary labels.

For normalized sums within each cell, minimize sum of squared weights plus
penalties for unbalanced covariate means. A feature may be allowed to differ
by one of the labels, keeping it matched only *within* levels of that label.
Multiplicity counts repeat a row. No outcome is needed.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from .samples import floats


@dataclass(frozen=True)
class Factorial:
    group:np.ndarray
    pattern:np.ndarray
    terms:tuple
    contrast:np.ndarray
    Q:np.ndarray
    design:np.ndarray
    columns:np.ndarray
    mean:np.ndarray
    scale:np.ndarray
    unrestricted:np.ndarray


def layout(bits,features,unrestricted=None):
    """bits is (n,k) in lexicographic order. -1 means match across all groups.

    Each entry of unrestricted is a zero-based label index or -1. Covariates
    are standardized in the input sample after removal of allowed differences.
    Their scalings are held fixed during resampling.
    """
    from itertools import combinations
    a=floats(bits); f=floats(features)
    if a.ndim!=2 or not np.all((a==0)|(a==1)):raise ValueError('Use binary labels')
    n,k=a.shape
    if not 1<=k<=5:raise ValueError('Choose one to five factors')
    if f.ndim!=2 or len(f)!=n or not np.isfinite(f).all():raise ValueError('Check features')
    p=f.shape[1]
    r=np.full(p,-1) if unrestricted is None else floats(unrestricted)
    if r.shape!=(p,) or not np.all(np.isin(r,np.arange(-1,k))):raise ValueError('Check allowed differences')
    r=r.astype(int)
    g=2**k
    pat=(np.arange(g)[:,None]>>(np.arange(k)[::-1]))&1
    group=a.astype(int)@(1<<np.arange(k)[::-1])
    if len(np.unique(group))!=g:raise ValueError('Empty cell')
    subsets=tuple(ids for j in range(1,k+1) for ids in combinations(range(k),j))
    sign=np.stack([np.prod(2*pat[:,ids]-1,axis=1) for ids in subsets])
    # Contrasts are differences of means, or differences of differences.
    contrast=sign*np.array([2**len(t)/g for t in subsets])[:,None]
    q=sign/np.sqrt(g)
    mu=np.broadcast_to(f.mean(0),(g,p)).copy()
    for h in range(k):
        idx=r==h
        if idx.any():
            for v in (0,1):mu[np.ix_(pat[:,h]==v,idx)]=f[np.ix_(a[:,h]==v,idx)].mean(0)
    rem=f-mu[group]
    sd=rem.std(0)
    # Compare the residual dispersion with roundoff in the original units.
    valid=sd>64*np.finfo(float).eps*np.max(np.abs(f),axis=0)
    z=rem/np.where(valid,sd,1.)
    ix,iy=np.where((r[None,:]!=np.arange(g-1)[:,None])&valid[None,:])
    G=np.eye(g)[group]
    B=z[:,iy]*q[ix][:,group].T
    return Factorial(group,pat,subsets,contrast,q,np.column_stack([G,B]),
                     np.column_stack([ix,iy]),mu,sd,r)


def fit(obj,counts=None,penalty=1.,tol=2.e-9,maxiter=65):
    """Return row weights and convergence diagnostics.

    Dual Newton steps use the Hessian on rows with positive weight. The
    primal objective is ||w/sqrt(counts)||² + penalty*||B' w||² with unit
    cell totals. The multiplier of the final term uses orthonormal contrasts.
    """
    return _solve(obj.design,obj.group,len(obj.pattern),counts,penalty,tol,maxiter)


def fit_target(features,target,counts=None,penalty=1.,tol=2.e-9,maxiter=65):
    """Find minimum dispersion weights toward a fixed vector of desired averages.

    Features and target share units. Scale columns in advance to give the
    entries comparable importance. Inspect achieved discrepancies separately.
    """
    x=floats(features)
    v=floats(target)
    if x.ndim!=2 or not len(x) or v.shape!=(x.shape[1],):
        raise ValueError('One target per feature and a nonempty sample required')
    if not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError('Nonfinite features or target')
    n=len(x)
    A=np.column_stack([np.ones(n),x-v])
    return _solve(A,np.zeros(n,int),1,counts,penalty,tol,maxiter)


def _solve(A,group,g,counts,penalty,tol,maxiter):
    n,k=A.shape
    m=np.ones(n) if counts is None else floats(counts)
    if m.shape!=(n,) or not np.isfinite(m).all() or (m<0).any():raise ValueError('Check multiplicities')
    sizes=np.bincount(group,weights=m,minlength=g)
    if sizes.min()<=0:raise ValueError('No support for one or more cells')
    if not (0<=penalty<np.inf and 0<tol<np.inf):raise ValueError('Use finite nonnegative penalty and positive tolerance')
    if penalty==0:
        return m/sizes[group],dict(it=0,error=0.,loss=0.)
    b=np.zeros(k);b[:g]=1.
    D=np.full(k,1./penalty)
    D[:g]=0.
    y=np.zeros(k);y[:g]=1./sizes
    # Weights of exactly zero are valid, so no entropy offset is needed.
    def dual(theta):
        z=A@theta
        pos=np.maximum(z,0.)
        return .5*((m*pos)@pos+theta@(D*theta))-b@theta,z,m*pos
    loss,z,w=dual(y)
    for it in range(maxiter):
        grad=w@A+D*y-b
        err=np.max(np.abs(grad))
        if err<=tol:
            return w,dict(it=it,error=err,loss=loss)
        active=m*(z>0)
        H=A.T@(active[:,None]*A)
        H.flat[::k+1]+=D
        missing=np.bincount(group,weights=active,minlength=g)==0.
        if missing.any():
            jj=np.flatnonzero(missing)
            H[jj,jj]=np.maximum(sizes[jj]*.01,1.)
        u=solve(H,-grad,assume_a='pos',check_finite=False)
        threshold=.001*(u@grad)
        step=1.
        for j in range(35):
            trial=y+step*u
            val,z2,w2=dual(trial)
            if val<=loss+step*threshold+1.e-13:
                y,loss,z,w=trial,val,z2,w2
                break
            step*=.5
        else:raise ArithmeticError('Line search failed')
    raise ArithmeticError('Balancing weights did not converge')


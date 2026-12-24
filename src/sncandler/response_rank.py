"""Profile tests for a common null direction of a matrix of mean responses.

The covariance ordering is response row followed by photometric coordinate.
Projection methods allow weakly determined ratios and arbitrary changes of units.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2
from ._covariance import check_covariance
from .samples import floats


def _waldfun(a, c, normal, grad=False):
    v = a @ normal
    w = np.einsum('ikjl,l->ijk', c, normal)
    cov = w @ normal
    sol = np.linalg.solve(cov, v)
    value = sol @ v
    if not grad:
        return value
    return value, 2 * (sol @ a - np.einsum('i,j,ijk->k', sol, sol, w))


def _certificate(b, c, normal):
    """Return a numerical lower bound on the infimum, independent of grid density.

    Whiten rows by Var(B normal) and rebase columns so transformed B has
    orthonormal columns. For every unit u, the squared length of B u is then 1.
    Its covariance has largest eigenvalue at most that of the covariance of
    vec(B). Partial transposition preserves all product-vector quadratic forms.
    Each affine combination below is therefore also a valid upper bound on
    that largest eigenvalue. A weak bound has no effect on the fitted minimum.
    """
    p, d = b.shape
    cv = np.einsum('ikjl,k,l->ij', c, normal, normal)
    left = np.linalg.inv(np.linalg.cholesky(cv))
    _, s, vh = np.linalg.svd(left @ b, full_matrices=False)
    if s[-1] <= 1.e-10 * s[0] or s[-1] <= 0:
        return 0.
    right = vh.T / s
    t = np.kron(left, right.T)
    flat = t @ c.reshape(p*d, p*d) @ t.T
    diff = flat.reshape(p, d, p, d).transpose(0, 3, 2, 1).reshape(p*d, p*d) - flat
    test = flat + np.linspace(-.5, 1.5, 17)[:, None, None] * diff
    return float(1. / np.linalg.eigvalsh(test)[:, -1].min())


def profile_null_direction(response, covariance, *, fine=True):
    """Fit a right null vector in a p-by-d matrix, d=2 or 3, p>=d.

    Fixed true direction has asymptotic chi-square(p) reference. The minimized
    statistic has a conservative reference at the same threshold. The reported
    q is the best numerical upper bound on that minimum. The certificate is a
    separate lower bound and can give a weaker but search-independent test.
    """
    b = floats(response)
    p,d = b.shape
    if d not in (2,3) or p < d:
        raise ValueError('Need at least d rows, d=2 or d=3')
    cov = check_covariance(floats(covariance).reshape(p*d, p*d))
    if not np.isfinite(b).all():
        raise ValueError('Nonfinite matrix')
    np.linalg.cholesky(cov)
    scale = np.sqrt(cov.diagonal().reshape(p,d).mean(axis=0))
    a = b / scale
    c = cov.reshape(p,d,p,d) / scale[None,:,None,None] / scale[None,None,None,:]
    grid = np.linspace(-1.,1.,15 if fine else 6)
    g = np.stack(np.meshgrid(*([grid]*(d-1))),axis=-1).reshape(-1,d-1)
    n = np.concatenate([np.insert(g,k,1.,axis=1) for k in range(d)])
    pv = n @ a.T
    cv = np.einsum('ikjl,sk,sl->sij', c, n, n)
    vals = (pv * np.linalg.solve(cv,pv[...,None])[...,0]).sum(axis=1)
    order = np.argsort(vals)
    starts = []
    q = float(vals[order[0]])
    opt = n[order[0]]
    for j in order:
        m = n[j]/np.linalg.norm(n[j])
        if any(abs(m@v)>.94 for v in starts):
            continue
        starts.append(m)
        r = minimize(lambda x: _waldfun(a,c,x,True), m, jac=True, method='BFGS',
                     options={'gtol':1.e-8, 'maxiter':90})
        if r.fun < q:
            q, opt = float(r.fun), r.x
        if len(starts) >= (6 if fine else 2):
            break
    lower = _certificate(a,c,opt)
    h = opt/scale
    h = h/np.linalg.norm(h)
    h *= 1. if h[-1]>=0 else -1.
    return dict(q=q, normal=h, n_eq=p, ref=float(chi2.sf(q,p)), lower=lower,
                upper_p=float(chi2.sf(lower,p)), grid_q=float(vals.min()))


def _intervals(score, scale, steps, limit, extra=()):
    """Refine extrema of a periodic Wald profile before bracketing crossings.

    Even a narrow *excluded* interval matters for a weak denominator. A
    grid of accepted directions can straddle a spike in the statistic.
    """
    half=np.pi/2.
    grid=np.linspace(-half,half,steps+1)
    q=score(grid[:-1])
    if np.ptp(q)<=1.e-13*np.max(abs(q)):
        val=float(q.min())
        return val,-half,None,[(None,None)] if val<=limit else [],val
    angles=list(extra)
    for sign in (1.,-1.):
        y=sign*q
        local=np.flatnonzero((y<np.roll(y,1))&(y<=np.roll(y,-1)))
        for i in local:
            if sign<0 and q[i]>limit:
                continue  # This exclusion is already bracketed.
            left,right=grid[i]-np.pi/steps,grid[i]+np.pi/steps
            t=minimize_scalar(lambda h:sign*score(h),method='bounded',bounds=(left,right),options={'xatol':1.e-12})
            angles.append((t.x+half)%np.pi-half)
    grid=np.unique(np.r_[grid,angles])
    h=score(grid)
    h[-1]=h[0]  # Same direction at the two ends.
    i=int(h.argmin())
    val,phi=float(h[i]),grid[i]
    best=None if abs(phi)==half else float(scale*np.tan(phi))
    # When the limiting statistic equals the threshold, the two finite
    # tails may have opposite decisions. Infinity itself is not a ratio.
    distinct=np.flatnonzero(abs(h-limit)>32*np.finfo(float).eps*limit)
    if len(distinct) and distinct[0]:
        span=slice(distinct[0],distinct[-1]+1)
        grid,h=grid[span],h[span]
    jumps=np.flatnonzero((h[:-1]<=limit)!=(h[1:]<=limit))
    roots=[float(scale*np.tan(brentq(lambda t:score(t)-limit,grid[j],grid[j+1]))) for j in jumps]
    if h[0]<=limit:roots.insert(0,None)
    if h[-1]<=limit:roots.append(None)
    return val,phi,best,list(zip(roots[::2],roots[1::2])),float(q.min())


def proportionality(values, covariance, *, confidence=.95, steps=1024):
    """Invert the joint Wald test of v = f e, allowing errors in both vectors.

    The two columns are v and e. Covariance follows row-major order. Intervals
    are numerical, with angular bracketing and refined crossings. An open
    endpoint at infinity is returned as None. The best ratio is None for
    a flat profile or an optimum at infinity. The p-equation reference tests
    a specified f and is conservative for the fitted minimum. 'lower' bounds
    that minimum independently of the grid. For regular positive-definite
    sampling covariance and at least two pairs of measurements.
    """
    a=floats(values)
    if a.ndim!=2 or a.shape[1]!=2 or a.shape[0]<2:
        raise ValueError("need at least two pairs")
    if not 0.<confidence<1. or steps<32:
        raise ValueError("invalid confidence or number of angle steps")
    p=len(a)
    m=profile_null_direction(a,covariance,fine=False)
    cov=floats(covariance).reshape(p,2,p,2)
    limit=chi2.ppf(confidence,p)
    scale=np.sqrt(np.trace(cov[:,0,:,0])/np.trace(cov[:,1,:,1]))
    def score(phi):
        x=np.atleast_1d(phi)
        n=np.column_stack([np.where(abs(x)==np.pi/2.,0.,np.cos(x)),-scale*np.sin(x)])
        y=n@a.T
        s=np.einsum("ikjl,bk,bl->bij",cov,n,n)
        q=(y*np.linalg.solve(s,y[...,None])[...,0]).sum(1)
        return float(q[0]) if np.ndim(phi)==0 else q
    b=m["normal"]
    extra=[np.arctan(-b[1]/b[0]/scale)] if b[0]!=0 else []
    val,phi,best,ranges,grid_q=_intervals(score,scale,steps,limit,extra)
    normal=np.array([0.,1.]) if abs(phi)==np.pi/2. else np.array([np.cos(phi),-scale*np.sin(phi)])
    normal/=np.linalg.norm(normal)
    m.update(q=val,normal=normal if normal[-1]>=0 else -normal,
             ref=float(chi2.sf(val,p)),grid_q=min(m['grid_q'],grid_q))
    return dict(**m,best=best,ranges=ranges,
                confidence=confidence,critical=float(limit),steps=steps)

def proportionality_shared(values, covariance, *, confidence=.95, steps=1024, rtol=1.e-11):
    """Like proportionality, allowing denominators that repeat exactly.

    In cov(vec([N,D])), a singular denominator block can arise by construction,
    e.g. N1=f*D, N2=f*D. Zero-variance linear combinations of D must have
    value zero, and the joint covariance of N and all independent components
    of D must be positive definite. Remove only the redundant columns.
    Even for arbitrarily large f the orthogonal contrasts in N still
    contribute to the test. No numerical lower certificate is supplied for
    singular designs. The minimum and crossings are numerical.
    """
    a=floats(values)
    if a.ndim!=2 or a.shape[1]!=2 or a.shape[0]<2 or not np.isfinite(a).all():
        raise ValueError('need at least two finite pairs')
    if not 0.<confidence<1. or steps<32 or not 0.<rtol<1.:
        raise ValueError('invalid confidence, steps or tolerance')
    p=len(a)
    V=check_covariance(floats(covariance).reshape(2*p,2*p))
    # Normalize each *pair* together. A small denominator variance in a
    # different unit is not evidence of an exactly repeated measurement.
    sd=np.sqrt(np.diag(V)[1::2])
    unit=np.where(sd>0.,sd,1.)
    a=a/unit[:,None]
    units=np.repeat(unit,2)
    V=V/units[:,None]/units[None,:]
    d,U=np.linalg.eigh(V[1::2,1::2])
    if d[-1]<=0 or d[0]<-rtol*d[-1]:
        raise ValueError('need a nonzero, positive semidefinite denominator covariance')
    zero=d<=rtol*d[-1]
    k=int(zero.sum())
    if not k:
        return proportionality(a,V,confidence=confidence,steps=steps)
    r=p-k
    U=U[:,::-1]
    b=U.T@a
    if np.linalg.norm(b[r:,1])>np.sqrt(rtol)*(np.linalg.norm(b[:r,1])+np.sqrt(d.sum())):
        raise ValueError('fixed nonzero denominator contrast')
    S=U.T@V[::2,::2]@U
    B=U.T@V[::2,1::2]@U
    if np.linalg.norm(B[:,r:])>np.sqrt(rtol*np.trace(S)*d.sum()):
        raise ValueError('nonzero covariance for redundant contrast')
    D=np.diag(d[::-1][:r])
    R=np.block([[S,B[:,:r]],[B[:,:r].T,D]])
    np.linalg.cholesky(R)
    x=np.r_[b[:,0],b[:r,1]]
    scale=np.sqrt(np.trace(S[:r,:r])/np.trace(D))
    def score(phi):
        h=np.atleast_1d(phi)
        A=np.zeros((len(h),p,p+r))
        i=np.arange(r)
        A[:,i,i]=np.where(abs(h)==np.pi/2.,0.,np.cos(h))[:,None]
        A[:,i,p+i]=-scale*np.sin(h)[:,None]
        A[:,r:,r:p]=np.eye(k)
        y=A@x
        W=A@R@A.swapaxes(-1,-2)
        q=np.sum(y*np.linalg.solve(W,y[...,None])[...,0],axis=1)
        return float(q[0]) if np.ndim(phi)==0 else q
    limit=chi2.ppf(confidence,p)
    val,_,best,ranges,grid_q=_intervals(score,scale,steps,limit)
    return dict(q=val,lower=0.,n_eq=p,ref=float(chi2.sf(val,p)),grid_q=grid_q,
                best=best,ranges=ranges,confidence=confidence,
                critical=float(limit),steps=steps,denominator_rank=r)

"""Profile tests for a common null direction of a matrix of mean responses.

The covariance ordering is response row followed by photometric coordinate.
Projection methods allow weakly determined ratios and arbitrary changes of units.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.optimize import brentq
from scipy.stats import chi2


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
    b = np.asarray(response, float)
    p,d = b.shape
    if d not in (2,3) or p < d:
        raise ValueError('Need at least d rows, d=2 or d=3')
    cov = np.asarray(covariance, float).reshape(p*d, p*d)
    if not np.isfinite(cov).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite matrix')
    if not np.allclose(cov, cov.T, atol=1.e-12):
        raise ValueError('Covariance must be symmetric')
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


def proportionality(values, covariance, *, confidence=.95, steps=1024):
    """Invert the joint Wald test of v = f e, allowing errors in both vectors.

    The two columns are v and e. Covariance follows row-major order. Intervals
    are numerical, with angular bracketing and refined crossings. An open
    endpoint at infinity is returned as None. The p-equation reference tests
    a specified f and is conservative for the fitted minimum. 'lower' bounds
    that minimum independently of the grid. For regular positive-definite
    sampling covariance and at least two pairs of measurements.
    """
    a=np.asarray(values,float)
    if a.ndim!=2 or a.shape[1]!=2 or a.shape[0]<2:
        raise ValueError("need at least two pairs")
    if not 0.<confidence<1. or steps<32:
        raise ValueError("invalid confidence or number of angle steps")
    p=len(a)
    m=profile_null_direction(a,covariance,fine=False)
    cov=np.asarray(covariance,float).reshape(p,2,p,2)
    limit=chi2.ppf(confidence,p)
    scale=np.sqrt(np.trace(cov[:,0,:,0])/np.trace(cov[:,1,:,1]))
    def score(phi):
        x=np.atleast_1d(phi)
        n=np.column_stack([np.cos(x),-scale*np.sin(x)])
        y=n@a.T
        s=np.einsum("ikjl,bk,bl->bij",cov,n,n)
        q=(y*np.linalg.solve(s,y[...,None])[...,0]).sum(1)-limit
        return float(q[0]) if np.ndim(phi)==0 else q
    b=m["normal"]
    best=float(-b[1]/b[0]) if b[0]!=0 else None
    half=np.pi/2.
    phi=np.linspace(-half,half,steps+1)
    if best is not None:
        phi=np.unique(np.append(phi,np.arctan(best/scale)))
    q=score(phi)
    # The endpoints describe the same direction. Remove roundoff disagreement.
    q[-1]=q[0]
    i=np.flatnonzero((q[:-1]<=0.)!=(q[1:]<=0.))
    roots=[float(scale*np.tan(brentq(score,phi[j],phi[j+1]))) for j in i]
    if q[0]<=0.:roots=[None,*roots,None]
    return dict(**m,best=best,ranges=list(zip(roots[::2],roots[1::2])),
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
    from scipy.optimize import minimize_scalar
    a=np.asarray(values,float)
    if a.ndim!=2 or a.shape[1]!=2 or a.shape[0]<2 or not np.isfinite(a).all():
        raise ValueError('need at least two finite pairs')
    if not 0.<confidence<1. or steps<32 or not 0.<rtol<1.:
        raise ValueError('invalid confidence, steps or tolerance')
    p=len(a)
    V=np.asarray(covariance,float).reshape(2*p,2*p)
    if not np.isfinite(V).all() or not np.allclose(V,V.T,atol=1.e-12):
        raise ValueError('invalid covariance')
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
        A[:,i,i]=np.cos(h)[:,None]
        A[:,i,p+i]=-scale*np.sin(h)[:,None]
        A[:,r:,r:p]=np.eye(k)
        y=A@x
        W=A@R@A.swapaxes(-1,-2)
        q=np.sum(y*np.linalg.solve(W,y[...,None])[...,0],axis=1)
        return float(q[0]) if np.ndim(phi)==0 else q
    half=np.pi/2.
    grid=np.linspace(-half,half,steps+1)
    q=score(grid[:-1])
    local=np.flatnonzero((q<np.roll(q,1))&(q<=np.roll(q,-1)))
    candidates=[(q.min(),grid[q.argmin()])]
    for i in local:
        left,right=grid[i]-np.pi/steps,grid[i]+np.pi/steps
        t=minimize_scalar(score,method='bounded',bounds=(left,right),options={'xatol':1.e-12})
        candidates.append((float(t.fun),float((t.x+half)%np.pi-half)))
    val,phi=min(candidates)
    limit=chi2.ppf(confidence,p)
    grid=np.unique(np.r_[grid,[t for _,t in candidates]])
    h=score(grid)-limit
    h[-1]=h[0]
    jumps=np.flatnonzero((h[:-1]<=0.)!=(h[1:]<=0.))
    roots=[float(scale*np.tan(brentq(lambda t:score(t)-limit,grid[j],grid[j+1]))) for j in jumps]
    if h[0]<=0.:roots=[None,*roots,None]
    return dict(q=val,lower=0.,n_eq=p,ref=float(chi2.sf(val,p)),grid_q=float(q.min()),
                best=None if abs(np.cos(phi))<1.e-9 else float(scale*np.tan(phi)),
                ranges=list(zip(roots[::2],roots[1::2])),confidence=confidence,
                critical=float(limit),steps=steps,denominator_rank=r)

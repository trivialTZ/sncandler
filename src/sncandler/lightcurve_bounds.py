"""Fixed-design bounds on differential photometric corrections.

Covariates are measured fit coordinates. No brightness is read when constructing
the weights or solving the transportation problem.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from .samples import floats, row_labels


def survey_blocks(group, n=None):
    """Indices for every survey. A missing label must never make a row disappear."""
    group=row_labels(group, len(group) if n is None else n, "survey")
    return [np.flatnonzero(group==k) for k in np.unique(group)]


def _design(xy, h, scale=1.):
    xy,h,scale=map(floats, (xy,h,scale))
    if xy.ndim!=2 or not xy.size or h.shape!=(len(xy),) or scale.shape not in ((),(xy.shape[1],)):
        raise ValueError("Need a matrix, one weight per row and a scale per coordinate")
    if not all(np.isfinite(v).all() for v in (xy,h,scale)) or (scale<0).any():
        raise ValueError("Need finite inputs and nonnegative scales")
    return xy,h,scale


def augmented(control, xy, group):
    """Include free per-survey offsets and affine functions of all coordinates."""
    xy,control=floats(xy),floats(control)
    if xy.ndim!=2 or not xy.size or control.ndim not in (1,2) or len(control)!=len(xy):
        raise ValueError("Need one row of controls per row of coordinates")
    group=row_labels(group, len(xy), "survey")
    cols=[control]
    t=np.column_stack([np.ones(len(xy)),xy])
    cols.extend(t*(group==k)[:,None] for k in np.unique(group))
    full=np.column_stack(cols)
    if not np.isfinite(full).all():
        raise ValueError("Need finite controls and coordinates")
    u,s,_=np.linalg.svd(full,full_matrices=False)
    return u[:,s>1.e-11*s.max()]


def graph_weights(xy, exposure, control, group, scale, bandwidth=.025):
    """Project a continuous exposure under local pair weights, then normalize."""
    xy,z,scale=_design(xy,exposure,scale)
    xyw=xy*scale
    if not np.isfinite(bandwidth) or not bandwidth>0 or (scale<=0).any():
        raise ValueError('Need positive bandwidth and coordinate scales')
    f=augmented(control,xy,group)
    m=np.column_stack([z,f])
    cross=np.zeros_like(m)
    blocks=[]
    for ids in survey_blocks(group):
        k=np.exp(-.5*cdist(xyw[ids],xyw[ids],'sqeuclidean')/bandwidth**2)
        t=np.sqrt(k.sum(axis=1))
        k=k/t[:,None]/t[None,:]
        np.fill_diagonal(k,0.)
        b=m[ids]
        cross[ids]=k.sum(1)[:,None]*b-k@b
        blocks.append((ids,k))
    gram=f.T@cross[:,1:]
    coef=np.linalg.pinv((gram+gram.T)*.5,rcond=1.e-10)@(f.T@cross[:,0])
    r=z-f@coef
    h=cross[:,0]-cross[:,1:]@coef
    norm=h@z
    if not norm>1.e-12:
        raise ValueError('No within-block exposure support')
    h/=norm
    if np.linalg.norm(f.T@h)>1.e-8:
        raise ValueError('No common support for nuisance balance')
    direct=0.
    for ids,k in blocks:
        dr=r[ids,None]-r[ids][None,:]
        d=cdist(xyw[ids],xyw[ids],'cityblock')
        direct+=.5*np.sum(k*np.abs(dr)*d)/norm
    return h,dict(direct=float(direct),norm=float(norm),balance=float(np.max(abs(f.T@h))),
                  l2=float(np.linalg.norm(h)),effective=float(np.abs(h).sum()**2/(h@h)),
                  largest=float(abs(h).max()),rank=int(f.shape[1]))


def one_dimension(x,h):
    """Supremum over unit Lipschitz functions in one coordinate, with a free intercept."""
    x,h=floats(x),floats(h)
    if x.ndim!=1 or h.shape!=x.shape or not np.isfinite(x).all() or not np.isfinite(h).all():
        raise ValueError("Need one finite weight per finite coordinate")
    if abs(h.sum())>1.e-9:
        raise ValueError("Intercept not balanced")
    order=np.argsort(x)
    return np.diff(x[order]) @ np.abs(np.cumsum(h[order])[:-1])


def _flow(u,h):
    """Exact bipartite transportation. Return feasible upper and dual lower costs."""
    q=h-h.mean()
    if np.max(abs(q))<1.e-15:
        return 0.,0.,np.zeros(len(h)),0.
    pos=np.flatnonzero(q>0)
    neg=np.flatnonzero(q<0)
    m,n=len(pos),len(neg)
    if not m*n:
        raise ValueError('Unmatched nonzero weights')
    rhs=np.r_[q[pos],-q[neg]]
    cost=cdist(u[pos],u[neg],'cityblock')
    left=sparse.kron(sparse.eye(m),np.ones((1,n)),format='csr')
    right=sparse.kron(np.ones((1,m)),sparse.eye(n),format='csr')
    a=sparse.vstack([left,right],format='csc')
    # One demand equation follows from total mass balance. Drop the largest
    # demand and rescale masses, which prevents tiny rows breaking presolve.
    use=np.ones(m+n,dtype=bool)
    use[m+np.argmax(rhs[m:])]=False
    factor=1.e3/rhs.sum()
    opt=linprog(cost.ravel(),A_eq=a[use,:],b_eq=rhs[use]*factor,bounds=(0,None),method='highs-ds',
                options={'primal_feasibility_tolerance':1.e-9,
                         'dual_feasibility_tolerance':1.e-9})
    if not opt.success:
        raise ValueError('Transport failed: '+opt.message)
    plan=np.maximum(opt.x.reshape(m,n),0.)/factor
    dual=np.zeros(m+n)
    dual[use]=opt.eqlin.marginals
    # A feasible Lipschitz dual on all rows via a lower envelope of cones.
    v=np.min(cdist(u,u[neg],'cityblock')-dual[m:][None,:],axis=1)
    v-=v.mean()
    low=float(v@q)
    # Residual signed mass can move directly at the diameter cost.
    e=np.r_[q[pos]-plan.sum(1),q[neg]+plan.sum(0)]
    rad=np.ptp(u,axis=0).sum()
    high=float((plan*cost).sum()+.5*rad*np.sum(abs(e)))
    return high,low,v,np.max(abs(e))


def cost_bound(xy,h,group,scale):
    """Sharp bound allowing arbitrary interactions within each survey."""
    xy,h,scale=_design(xy,h,scale)
    x=xy*scale
    v=np.zeros(len(x))
    additive=np.zeros(x.shape[1])
    upper=lower=err=0.
    for ids in survey_blocks(group, len(x)):
        if abs(h[ids].sum())>1.e-9:
            raise ValueError('Survey intercept not balanced')
        a,b,v[ids],r=_flow(x[ids],h[ids])
        additive+=np.array([one_dimension(t,h[ids]) for t in x[ids].T])
        upper+=a
        lower+=b
        err=max(err,r)
    if upper<lower-1.e-8 or lower<sum(additive)-1.e-7 or upper-lower>1.e-6:
        raise ArithmeticError('Primal/dual mismatch')
    return dict(upper=upper,lower=lower,gap=upper-lower,residual=err,additive=additive),v


def deleted_influence(h, design, host):
    """Map vectors of outcomes to deleted signed sums by independent host.

    Returns low-rank factors, for Y a matrix of one or more draws the residual
    sums are s @ Y - m @ (u.T @ Y). The stability flag counts high leverages.
    """
    design,h,_=_design(design,h)
    host=row_labels(host, len(h), "host")
    u,d,_=np.linalg.svd(design,full_matrices=False)
    u=u[:,d>1.e-11*d.max()]
    unique,inv,count=np.unique(host,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    val=np.zeros_like(h,float)
    leverage=(u**2).sum(1)
    affected=count[inv]==1
    ok=affected&(leverage<1.-1.e-9)
    if np.max(np.abs(h[affected&~ok]),initial=0.)>1.e-9:
        raise ValueError('Unpredictable singleton with nonzero weight')
    val[ok]=h[ok]/(1.-leverage[ok])
    for j in np.flatnonzero(count>1):
        idx=np.flatnonzero(inv==j)
        a=np.eye(len(idx))-u[idx]@u[idx].T
        # Eigenvalues are in [0,1]. A relative cutoff alone inverts roundoff
        # if this entire host block vanishes on deletion.
        eig,Q=np.linalg.eigh(a)
        keep=eig>1.e-9
        val[idx]=Q[:,keep]@((Q[:,keep].T@h[idx])/eig[keep])
        if np.max(abs(a@val[idx]-h[idx]))>1.e-8:
            raise ValueError('Unpredictable cluster with nonzero weight')
    s=sparse.csr_matrix((val,(inv,np.arange(len(h)))),shape=(len(unique),len(h)))
    return s,s@u,u,leverage


def mixed_bound(xy,h,group,pivot=(0.,0.)):
    """Cost per unit bound on the mixed derivative, or on beta'(X).

    Here the interaction is the remainder after subtracting both axis curves
    through pivot. The beta case multiplies beta(X) by the second coordinate
    minus its pivot. Integrate the absolute oriented rectangle discrepancy
    exactly using ordered grids, separately within each group.
    """
    xy,h,_=_design(xy,h)
    pivot=floats(pivot)
    if xy.shape[1]!=2 or pivot.shape!=(2,) or not np.isfinite(pivot).all():
        raise ValueError('Use a two-coordinate design and a finite pivot pair')
    data=xy-pivot
    q=beta=0.
    for ids in survey_blocks(group, len(data)):
        x,c=data[ids].T
        X=np.unique(np.r_[x,0.]);C=np.unique(np.r_[c,0.])
        a=np.searchsorted(X,x)
        b=np.searchsorted(C,c)
        r=np.searchsorted(X,0.)
        s=np.searchsorted(C,0.)
        y=np.zeros((len(X),len(C)))
        z=h[ids]
        np.add.at(y,(a,b),z)
        np.add.at(y,(a,s),-z)
        np.add.at(y,(r,b),-z)
        y[r,s]+=z.sum()
        A=np.cumsum(np.cumsum(y,axis=0),axis=1)[:-1,:-1]
        dx=np.diff(X)
        dc=np.diff(C)
        q+=dx@abs(A)@dc
        beta+=dx@abs(A@dc)
    return dict(mixed=q,beta=beta)

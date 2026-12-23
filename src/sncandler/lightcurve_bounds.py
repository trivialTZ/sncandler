"""Fixed-design bounds on differential photometric corrections.

Covariates are measured fit coordinates. No brightness is read when constructing
the weights or solving the transportation problem.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.distance import cdist


def survey_blocks(group):
    group=np.asarray(group)
    return [np.flatnonzero(group==k) for k in np.unique(group)]


def augmented(control, xy, group):
    """Include free per-survey offsets and affine functions of all coordinates."""
    cols=[np.asarray(control,float)]
    t=np.column_stack([np.ones(len(xy)),xy])
    cols.extend(t*(np.asarray(group)==k)[:,None] for k in np.unique(group))
    full=np.column_stack(cols)
    u,s,_=np.linalg.svd(full,full_matrices=False)
    return u[:,s>1.e-11*s.max()]


def graph_weights(xy, exposure, control, group, scale, bandwidth=.025):
    """Project a continuous exposure under local pair weights, then normalize."""
    xy=np.asarray(xy,float)
    z=np.asarray(exposure,float)
    xyw=xy*np.asarray(scale,float)
    if not bandwidth>0 or not np.isfinite(xyw).all():
        raise ValueError('Need a positive bandwidth and finite inputs')
    if z.shape!=(len(xy),) or np.any(np.asarray(scale)<=0):
        raise ValueError('Bad exposure or coordinate scales')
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
    """Supremum over unit Lipschitz functions in one coordinate."""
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
    x=np.asarray(xy,float)*np.asarray(scale,float)
    h=np.asarray(h,float)
    if not np.isfinite(x).all() or not np.isfinite(h).all() or np.min(scale)<0:
        raise ValueError('Invalid transportation inputs')
    v=np.zeros(len(x))
    additive=np.zeros(x.shape[1])
    upper=lower=err=0.
    for ids in survey_blocks(group):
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
    u,d,_=np.linalg.svd(np.asarray(design,float),full_matrices=False)
    u=u[:,d>1.e-11*d.max()]
    unique,inv,count=np.unique(np.asarray(host),return_inverse=True,return_counts=True)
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
        val[idx]=np.linalg.pinv(a,rcond=1.e-10)@h[idx]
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
    data=np.asarray(xy,float)-np.asarray(pivot,float)
    h=np.asarray(h,float)
    if data.ndim!=2 or data.shape[1]!=2:
        raise ValueError('Use a two-coordinate design')
    q=beta=0.
    for ids in survey_blocks(group):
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

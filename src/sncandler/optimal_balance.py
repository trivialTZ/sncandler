"""Outcome-blind optimal contrasts for two measured fit coordinates.

Requires the optional clarabel package only inside optimal_weights.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from .lightcurve_bounds import survey_blocks, augmented, cost_bound


def rect_edges(u,group):
    """Edges retaining exact L1 distances via monotone paths, per block.

    In increasing first coordinate, a later point may be skipped if a
    previous point lies between it and the current point in y as well.
    The intervening point splits the pair into two shorter index intervals.
    Induction applies even with ties and duplicate (x,y) coordinates.
    """
    u=np.asarray(u,float)
    if u.shape!=(len(group),2) or not np.isfinite(u).all():
        raise ValueError('Expected two finite coordinates for each group member')
    ids=[]; js=[]
    for block in survey_blocks(group):
        order=block[np.lexsort((u[block,1],u[block,0]))]
        for k,i in enumerate(order[:-1]):
            j=order[k+1:]
            dv=u[j,1]-u[i,1]
            keep=np.zeros(len(j),bool)
            for r in (dv,-dv):
                t=np.where(r>=0,r,np.inf)
                keep|=t<np.r_[np.inf,np.minimum.accumulate(t)[:-1]]
            ids.extend([i]*int(keep.sum()))
            js.extend(j[keep])
    return np.array(ids,int),np.array(js,int)


def optimal_weights(xy,exposure,control,group,scale,radius,*,tol=2.e-7):
    """Minimize worst-case bias + radius*norm(h) under exact balance.

    Returns contrast, diagnostics, an unrestricted flow check and its
    extremal surface. The Euclidean penalty is a design criterion only.
    Estimate the actual cluster variance separately after response read.
    """
    import clarabel as cb
    n=len(xy)
    xy=np.asarray(xy,float)
    z=np.asarray(exposure,float)
    if radius<=0 or not np.isfinite(radius) or z.shape!=(n,) or np.any(np.asarray(scale)<=0):
        raise ValueError('Specify positive radius and coordinate scales, and an exposure per row')
    u=xy*np.asarray(scale,float)
    f=augmented(control,xy,group)
    t=z-f@(f.T@z)
    sn=np.linalg.norm(t)
    if not sn>1.e-8:
        raise ValueError('No unbalanced exposure')
    t/=sn
    i,j=rect_edges(u,group)
    m=len(i)
    d=np.abs(u[i]-u[j]).sum(1)
    blocks=survey_blocks(group)
    gauge=[idx[0] for idx in blocks]
    # Variables are normalized exposure multiplier, controls, and surface.
    k=1+f.shape[1]
    a=k+n
    I=sparse.eye(n,format='csr')
    p=sparse.hstack((sparse.csc_matrix((m,k)),I[i]-I[j]))
    g=sparse.hstack((sparse.csc_matrix((len(gauge),k)),I[gauge]))
    soc=sparse.hstack((sparse.csc_matrix(np.column_stack([-t,f])),I))
    A=sparse.vstack((g,p,-p,sparse.csc_matrix((1,a)),soc),format='csc')
    b=np.r_[np.zeros(len(gauge)),d,d,radius,np.zeros(n)]
    q=np.zeros(a);q[0]=-1.
    cones=[cb.ZeroConeT(len(gauge)),cb.NonnegativeConeT(2*m),cb.SecondOrderConeT(n+1)]
    settings=cb.DefaultSettings()
    settings.verbose=False
    settings.max_threads=1
    settings.max_iter=160
    settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1.e-9
    ans=cb.DefaultSolver(sparse.csc_matrix((a,a)),q,A,b,cones,settings).solve()
    state=str(ans.status)
    if state not in ('Solved','AlmostSolved'):
        raise ArithmeticError('Optimal balancing failed: '+state)
    x=np.asarray(ans.x)
    h=-np.asarray(ans.z)[-n:]
    h-=f@(f.T@h)
    h/=h@z
    err=max(float(np.max(np.abs(f.T@h))),abs(float(z@h)-1.))
    if err>1.e-8:
        raise ArithmeticError('Dual balance failed')
    surf=x[k:]
    lip=max(float(np.max(np.abs(surf[B,None]-surf[B][None,:])-cdist(u[B],u[B],'cityblock'))) for B in blocks)
    R=np.linalg.norm(x[0]*t-f@x[1:k]-surf)
    cost,v=cost_bound(xy,h,group,scale)
    total=cost['upper']+radius*np.linalg.norm(h)
    gap=total-x[0]/sn
    if max(abs(gap),lip,abs(R-radius))>tol:
        raise ArithmeticError(f'Balance gap {gap:g}, surface violation {lip:g}, residual norm error {R-radius:g}')
    return h,dict(edges=m,primal=total,dual=x[0]/sn,gap=gap,balance=err,
                  radius=radius,solver=state,version=cb.__version__,violation=lip,resid_norm=R,
                  l2=np.linalg.norm(h),effective=abs(h).sum()**2/(h@h),rank=k-1,
                  norm_max=abs(h).max(),support=int(np.sum(abs(h)>1.e-7))),cost,v


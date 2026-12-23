"""Covariance ceilings for selected outcomes conditional on uncertain latent classes.

K has one row per object and one nonnegative probability per possible bin.
The mean model is linear in nuisance F plus an arbitrary lookup table of
the latent bin within each stratum. This module does not infer K.
"""
from __future__ import annotations
import numpy as np
from types import SimpleNamespace

def _probabilities(K,n):
    k=np.asarray(K,float)
    if k.ndim!=2 or k.shape[0]!=n or not k.shape[1]:
        raise ValueError('Need a matrix of row probabilities')
    if not np.isfinite(k).all() or k.min()<-1.e-12 or np.max(abs(k.sum(1)-1.))>1.e-6:
        raise ValueError('Incorrect probabilities')
    k=np.maximum(k,0.)
    return k/k.sum(axis=1,keepdims=True)

def _inv(q):
    return np.linalg.pinv(q,hermitian=True,rcond=1.e-10)
def prepare(f,exposure,multiplicity=None):
    """Residualize and normalize x under each vector of multiplicities.

    Returns a reusable workspace. Use chunks, e.g. 24-64 bootstrap draws
    at a time. Include an intercept in f.
    """
    x=np.asarray(exposure,float)
    F=np.asarray(f,float)
    n=len(x)
    if x.shape!=(n,) or F.ndim!=2 or F.shape[0]!=n or not n or not F.shape[1]:
        raise ValueError('Check lengths and control columns')
    m=np.ones((1,n)) if multiplicity is None else np.atleast_2d(np.asarray(multiplicity,float))
    if m.ndim!=2 or m.shape[1]!=n or (m<0).any() or (m.sum(1)<=0).any():
        raise ValueError('Empty or invalid counts')
    if not all(np.isfinite(a).all() for a in [x,F,m]):raise ValueError('Nonfinite data')
    p=m/m.sum(1,keepdims=True)
    h=p[:,None,:]*F.T
    A=h@F
    inv=_inv(A)
    z=x-((inv@(h@x)[:,:,None])[:,:,0]@F.T)
    sd=np.sqrt((z*z*p).sum(1))
    if (sd<1.e-9).any():raise ValueError('Exposure not identified')
    r=z/sd[:,None]
    pr=p*r
    if max(abs(pr@F).max(),abs(pr.sum(1)).max())>1.e-7:
        raise ValueError('Check the control span and intercept')
    scale=abs(pr).sum(1)/2.
    return SimpleNamespace(p=p,F=F,x=x,h=h,A=A,inv=inv,sd=sd,r=r,pr=pr,scale=scale)

def project(a,kernel,strata=None,return_terms=False):
    """Project the standardized host exposure onto controls and latent bins.

    g is the squared projection length, including controls. tv compares
    the latent-bin distributions in positive and negative residual arms.
    Optional terms give the projections at every object and possible bin,
    as the sum of a host term and a stratum-by-bin term.
    """
    n=len(a.x)
    K=_probabilities(kernel,n)
    lab=np.zeros(n,int) if strata is None else np.asarray(strata)
    if lab.shape!=(n,):raise ValueError('One stratum per row')
    names,ix=np.unique(lab,return_inverse=True)
    ix=ix.ravel()
    b=len(a.p);d=a.F.shape[1]
    lhs=a.A.copy()
    rhs=np.zeros((b,d))
    base=np.zeros(b);tv=np.zeros(b)
    terms=[]
    for j in range(len(names)):
        take=ix==j
        w=K[take]
        mass=a.p[:,take]@w
        t=a.pr[:,take]@w
        c=a.h[:,:,take]@w
        inv=np.divide(1.,mass,out=np.zeros_like(mass),where=(mass>0.))
        s=t*inv
        base+=np.sum(s*t,axis=1)
        tv+=np.sum(abs(t),axis=1)
        rhs-=(c@s[:,:,None])[:,:,0]
        lhs-=(c*inv[:,None,:])@c.swapaxes(1,2)
        if return_terms:terms.append((s,c,inv))
    # Use the full-design Gram norm as the tolerance reference. Residual
    # Gram matrices can vanish if the latent class reveals every control.
    ev,U=np.linalg.eigh((lhs+lhs.swapaxes(1,2))/2.)
    eps=1.e-10*np.max(np.abs(a.A),axis=(1,2))[:,None]
    if (ev < -100.*eps).any():raise ArithmeticError('Inconsistent residual gram')
    b0=(U.swapaxes(1,2)@rhs[:,:,None])[:,:,0]
    beta=(U@np.divide(b0,ev,out=np.zeros_like(b0),where=ev>eps)[:,:,None])[:,:,0]
    g=base+np.sum(rhs*beta,axis=1)
    if (g>1.+1.e-7).any():raise ArithmeticError('Projection exceeds unit norm')
    out=SimpleNamespace(g=np.clip(g,0.,1.),simple=base,tv=tv/(2.*a.scale))
    if return_terms:
        out.group=ix
        out.host=beta@a.F.T
        out.latent=np.stack([s-((beta[:,None,:]@c)[:,0]*inv) for s,c,inv in terms],axis=1)
    return out

def response(a,y):
    """Covariances and second moments. Columns of y set reference origins."""
    Y=np.asarray(y,float)
    if Y.ndim==1:Y=Y[:,None]
    if Y.ndim!=2 or Y.shape[0]!=len(a.x) or not np.isfinite(Y).all():
        raise ValueError('Use one or more finite outcome columns')
    g=a.h@Y
    coef=a.inv@g
    var=a.p@(Y*Y)
    residual=var-np.sum(g*coef,axis=1)
    return SimpleNamespace(cov=a.pr@Y,v=var,residual=np.maximum(residual,0.))

def slack(cov,second,g):
    """Measures in one outcome's units. Use unit-norm exposure covariance.

    The signed gap is positive for a negative outcome response beyond
    the ceiling. Report uncensored values and infer before truncation.
    """
    c,v,h=np.broadcast_arrays(*(np.asarray(x,float) for x in [cov,second,g]))
    if (v<=0).any() or np.any(c*c>v+1.e-7) or (h<0).any() or (h>1).any():
        raise ValueError('Check second moments and projection length')
    rho=np.abs(c)/np.sqrt(v)
    lim=np.sqrt(v*h)
    miss=abs(c)*np.sqrt(1.-h)-np.sqrt(h*np.maximum(0.,v-c*c))
    eps=np.divide(rho*rho-h,1.-h,out=np.zeros_like(rho),where=h<1.)
    return SimpleNamespace(rho=rho,limit=lim,gap=-c-lim,absolute=abs(c)-lim,
                           rms_excess=miss,replacement=eps)


def min_reweight_ratio(rho,g):
    """Signed lower limit on per-object likelihood ratios max q / min q.

    Here q = K_new / K_ref on the same support. The host distribution
    and conditional-mean hypothesis must be fixed. A value below one
    implies no requirement, and an infinite value excludes finite tilts.
    """
    t,sq=np.broadcast_arrays(np.abs(np.asarray(rho,float)),np.asarray(g,float))
    if (not np.isfinite(t).all() or not np.isfinite(sq).all() or
        np.max(t)>1.+1.e-9 or np.min(sq)<0. or np.max(sq)>1.):
        raise ValueError('Invalid absolute correlation or squared length')
    s=np.sqrt(sq);v=np.sqrt(np.maximum(0.,1.-t*t))
    top=t+np.sqrt(t*t+v*(2.*s+v))
    return np.divide(top,v+2.*s,out=np.full_like(t,np.inf),where=(v+2.*s)>0.)**2


def latent_moments(a,weights,kernel,strata=None):
    """Sufficient stats to project several contrasts simultaneously.

    weights[b,j,i] is p[b,i] times the j-th score. The Gram of scores
    need not be diagonal. Strata are observed groups that may have
    different response laws. The joint object by class table is implicit.
    """
    n=len(a.x)
    w=np.asarray(weights,float)
    if w.ndim!=3 or w.shape[0]!=len(a.p) or w.shape[2]!=n:
        raise ValueError('Expected batch by contrasts by object')
    if not np.isfinite(w).all() or np.any((a.p[:,None,:]==0.)&(w!=0.)):
        raise ValueError('Weights must vanish on omitted objects')
    K=_probabilities(kernel,n)
    lab=np.zeros(n,int) if strata is None else np.asarray(strata)
    if lab.shape!=(n,):raise ValueError('Invalid strata')
    names,ix=np.unique(lab,return_inverse=True)
    ix=ix.ravel()
    arr=np.concatenate([a.h,w],axis=1)
    r=np.divide(arr,a.p[:,None,:],out=np.zeros_like(arr),where=a.p[:,None,:]>0.)
    full=arr@r.swapaxes(1,2)
    z=[]
    for j in range(len(names)):
        on=ix==j
        k=K[on]
        z.append((a.p[:,on]@k,arr[:,:,on]@k))
    return SimpleNamespace(terms=z,full=full,d=a.F.shape[1],strata=names)

def combine_latent(moments,table=None,linear=False):
    """Aggregate joint classes, or project on survey-specific finite bases.

    For categorical classes each hidden row belongs to exactly one
    column of table, or table is None to keep the native classes.
    A linear basis uses moments E[phi phi.T] over the latent states.
    Include the constant term if survey offsets should be free.
    """
    base=np.zeros_like(moments.full)
    if table is not None:
        x=np.asarray(table,float)
        if x.ndim!=2 or x.shape[0]!=moments.terms[0][0].shape[-1] or not np.isfinite(x).all():
            raise ValueError('One row per latent state')
        if not linear and (not np.allclose(x.sum(1),1.) or not ((x==0.)|(x==1.)).all()):
            raise ValueError('Use a hard grouping table or choose linear=True')
    if linear and table is None:raise ValueError('Provide a basis for linear projection')
    for mass,arr in moments.terms:
        if linear:
            u=arr@x
            gram=(mass[:,None,:]*x.T)@x
            base+=u@_inv(gram)@u.swapaxes(1,2)
        else:
            y,w=(mass,arr) if table is None else (mass@x,arr@x)
            base+=np.divide(w,y[:,None,:],out=np.zeros_like(w),where=y[:,None,:]>0.)@w.swapaxes(1,2)
    return base

def gram_from_projection(moments,projected,add=0):
    """Gram for the joint span of F, first add weights and class basis.

    The leading add scores are promoted to controls. For example use
    weights=p*A to allow an arbitrary linear term in a population proxy.
    """
    d=moments.d+add
    left=moments.full-projected
    x=left[:,:d,:d]
    y=left[:,:d,d:]
    U=(x+x.swapaxes(1,2))*.5
    e,v=np.linalg.eigh(U)
    tol=1.e-10*np.max(np.abs(moments.full[:,:d,:d]),axis=(1,2))[:,None]
    if np.any(e < -100.*tol):raise ArithmeticError('Inconsistent latent Gram')
    t=v.swapaxes(1,2)@y
    gram=projected[:,d:,d:]+t.swapaxes(1,2)@np.divide(t,e[:,:,None],out=np.zeros_like(t),where=(e>tol)[:,:,None])
    return (gram+gram.swapaxes(1,2))*.5


def cone_length(gram,cov,tol=1.e-7):
    """Maximum c'x with x>=0 and x' gram x<=1.

    Positive definite Gram, with one or many objective rows. The returned
    upper bound uses a dual-feasible residual. A zero objective may have
    a zero maximizer. Nonzero optimizers have unit variance.
    """
    from scipy.linalg import solve_triangular
    from scipy.optimize import nnls
    a=np.asarray(gram,float)
    c=np.atleast_2d(np.asarray(cov,float))
    if a.ndim!=2 or c.ndim!=2 or a.shape!=(c.shape[1],c.shape[1]) or not np.isfinite(c).all():
        raise ValueError('Check objective and matrix dimensions')
    if a.size==0:
        z=np.zeros(len(c))
        return SimpleNamespace(lower=z,upper=z,weights=np.zeros_like(c))
    if not np.allclose(a,a.T,rtol=1.e-8,atol=1.e-11) or not np.isfinite(a).all():
        raise ValueError('Expected a symmetric matrix')
    scale=np.sqrt(np.diag(a))
    if (scale<=0.).any():raise ValueError('Nonpositive diagonal')
    mat=.5*(a+a.T)/scale[:,None]/scale
    L=np.linalg.cholesky(mat)
    g=c/scale
    y=solve_triangular(L,g.T,lower=True,check_finite=False).T
    fit=np.array([nnls(L.T,t,maxiter=20*len(mat))[0] for t in y])
    length=np.linalg.norm(fit@L,axis=1)
    slack=np.maximum(g-fit@mat,0.)
    gap=np.linalg.norm(solve_triangular(L,slack.T,lower=True,check_finite=False),axis=0)
    x=np.divide(fit/scale,length[:,None],out=np.zeros_like(fit),where=length[:,None]>0.)
    actual=(x*c).sum(1)
    upper=length+gap
    if (abs(upper-actual)>tol*(1.+length)).any():
        raise ArithmeticError('Primal-dual gap too large')
    return SimpleNamespace(lower=actual,upper=upper,weights=x)

def ordered_length(moments,selector,table,add=0):
    """Increasing step laws in each stratum. One set of controls shared.

    selector is batch by tests by number of non-control contrast rows.
    table is a state-to-bin mapping, columns from low to high.
    The design must already include stratum intercepts in controls and
    each tested contrast must be orthogonal to those controls. This
    function does not impose equal thresholds or slopes across strata.
    """
    Z=np.asarray(table,float)
    if Z.ndim!=2 or not ((Z==0.)|(Z==1.)).all() or not np.allclose(Z.sum(1),1.):
        raise ValueError('Use a hard class mapping')
    step=np.cumsum(Z[:,::-1],axis=1)[:,::-1]
    d=moments.d+add
    F=moments.full[:,:d,:d]
    inv=_inv(F)
    batch=len(F)
    which=np.asarray(selector,float)
    n=moments.full.shape[1]-d
    if which.ndim!=3 or which.shape[0]!=batch or which.shape[2]!=n:
        raise ValueError('Provide selectors per batch and contrast')
    if np.max(abs(which@moments.full[:,d:,:d]))>1.e-6:
        raise ValueError('The contrasts must balance controls')
    cum=[(p@step,h@step) for p,h in moments.terms]
    upper=[];lower=[]
    for j in range(batch):
        col=[];resp=[];grams=[]
        for p,h in cum:
            v=p[j]
            if v[0]<=0.:continue
            f=h[j,:d,0]
            if abs(v[0]-f@inv[j]@f)>1.e-7:raise ValueError('Add stratum intercepts')
            # Keep thresholds after positive cells, dropping trailing zeros.
            on=np.r_[False,np.diff(v)<0.]&(v>0.)
            if not on.any():continue
            c=h[j][:,on]
            col.append(c[:d]);resp.append(which[j]@c[d:])
            grams.append(np.minimum.outer(v[on],v[on]))
        if not col:
            lower.append(np.zeros(len(which[j])));upper.append(lower[-1])
            continue
        from scipy.linalg import block_diag
        X=np.concatenate(col,axis=1)
        G=block_diag(*grams)-X.T@inv[j]@X
        z=cone_length(G,np.concatenate(resp,axis=1))
        upper.append(z.upper);lower.append(z.lower)
    return SimpleNamespace(upper=np.array(upper),lower=np.array(lower))


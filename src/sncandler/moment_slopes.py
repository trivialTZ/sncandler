"""Linear response of a vector and of its conditional covariance.

For a fixed full-rank design, block-independent errors of zero mean,
known row noise covariances, and a correctly specified linear mean, use
the symmetric product of y with its residual from a fit to *other*
groups. Its expectation is the conditional covariance for this row.
The slope of this product after noise subtraction targets a linear
projection of the extra covariance, even when that covariance is curved.

The assumption concerns conditional means of the observed response
before projection. Selection, correlated groups, nonclassical errors or
an incorrect mean basis can invalidate the interpretation. Resampling
uncertainty does not protect against those effects.
"""
from dataclasses import dataclass
import numpy as np
from .samples import host_key

@dataclass
class MomentSlopes:
    mean: np.ndarray
    spread: np.ndarray
    ok: np.ndarray
    leverage: np.ndarray

def _groups(group,n):
    if group is None:
        return []
    if np.shape(group)!=(n,):
        raise ValueError("group must contain one key per row")
    _,iv,count=np.unique(host_key(group),return_inverse=True,return_counts=True)
    return [np.flatnonzero(iv==k) for k in np.flatnonzero(count>1)]

def slope_moments(design, response, noise, weights, coefficients, *,
                  group=None, method='deleted', block=64, rcond=1.e-10):
    """Estimate coefficients for each of several fits to the same rows.

    Parameters have dimensions (n,p), (n,d) or (b,n,d), (n,d,d),
    (b,n) and (k,), respectively. The leading dimension b runs over
    distinct weight sets or distinct realizations, with broadcasting.
    A missing group means leave one row out, also for the single rows whose
    key is missing (samples.host_key). Any copies of a row encoded
    by a frequency weight are left out together. Pass y relative to a
    fixed origin near its mean for precision.

    Returns (b,k,d) means and (b,k,d,d) symmetric covariance coefficients.
    A singular weighted design or leave-group-out equation is flagged
    and the corresponding output is NaN. Leverage is the largest
    eigenvalue of a diagonal block of the weighted hat matrix.
    'directed' returns the unsymmetrized leave-group-out product. In
    spread[...,i,j], only the mean of response i must be correctly specified
    for this entry to be unbiased. This output is not generally symmetric.
    'hc2' uses residual products and individual leverage instead of
    leave-group-out products. It is intended as a diagnostic.
    """
    F,Y,V,U=[np.asarray(x,float) for x in (design,response,noise,weights)]
    K=np.atleast_1d(coefficients)
    if F.ndim!=2 or U.ndim!=2 or Y.ndim not in (2,3):
        raise ValueError("bad dimensions")
    n,p=F.shape
    d=Y.shape[-1]
    if n<=p or Y.shape[-2]!=n or V.shape!=(n,d,d) or U.shape[-1]!=n or not len(U):
        raise ValueError("rows or noise covariance mismatch")
    if not (np.issubdtype(K.dtype,np.integer) and K.ndim==1 and len(K) and np.all((K>=0)&(K<p))):
        raise ValueError("invalid coefficient indices")
    if not all(np.isfinite(q).all() for q in (F,Y,V,U)) or np.any(U<0):
        raise ValueError("nonfinite inputs or negative weights")
    if not np.allclose(V,V.swapaxes(1,2),rtol=1.e-10,atol=1.e-13):
        raise ValueError("asymmetric covariance")
    if method not in ('deleted','hc2','directed') or block<=0 or not 0.<rcond<1.:
        raise ValueError("invalid method, block or tolerance")
    rep=_groups(group,n)
    B=np.broadcast_shapes(Y.shape[:-2],U.shape[:-1])[0]
    Z=np.broadcast_to(Y,(B,n,d))
    A=np.broadcast_to(U,(B,n))
    mean=np.empty((B,len(K),d))
    spread=np.empty((B,len(K),d,d))
    okay=np.empty(B,bool)
    lev=np.empty(B)
    cross=(F[:,:,None]*F[:,None,:]).reshape(n,-1)
    for i in range(0,B,block):
        z=slice(i,i+block)
        a=A[z]
        y=Z[z]
        g=(a@cross).reshape(len(a),p,p)
        v,Q=np.linalg.eigh(g)
        ok=v[:,0]>np.maximum(0.,rcond*v[:,-1])
        iv=(Q/np.where(ok[:,None],v,1.)[:,None,:])@Q.swapaxes(-1,-2)
        P=iv@(F.T[None,:,:]*a[:,None,:])
        b=P@y
        mean[z]=b[:,K]
        r=y-F@b
        H=np.einsum('ij,bji->bi',F,P)
        largest=H.max(1)
        den=np.maximum(1.-H,rcond)
        if method!='hc2':
            leave=r/den[:,:,None]
            for j in rep:
                h=F[j]@P[:,:,j]
                vel=np.sqrt(a[:,j])
                sym=((F[j]@iv@F[j].T)*vel[:,None,:])*vel[:,:,None]
                top=np.linalg.eigvalsh(sym)[:,-1]
                largest=np.maximum(largest,top)
                active=(top<1.-rcond)&ok
                if active.any():
                    lhs=np.eye(len(j))-h[active]
                    leave[np.ix_(active,j)]=np.linalg.solve(lhs,r[np.ix_(active,j)])
            m=leave[:,:,:,None]*y[:,:,None,:]
            if method=='deleted':
                m=.5*(m+m.swapaxes(2,3))
        else:
            m=r[:,:,:,None]*r[:,:,None,:]/den[:,:,None,None]
        s=P[:,K]@(m-V).reshape(len(a),n,-1)
        spread[z]=s.reshape(len(a),len(K),d,d)
        okay[z]=ok&(largest<1.-rcond)
        lev[z]=largest
    mean[~okay]=np.nan
    spread[~okay]=np.nan
    return MomentSlopes(mean,spread,okay,lev)

def weighted_fits(design, response, weights, *, rcond=1.e-11):
    """One multiresponse linear projection for each vector of row weights.

    The rows of the (b,n) matrix of weights need not sum to unity. A single
    (n,d) response matrix is projected in all b designs. For a (b,n,d)
    response, project each replicate separately. Singular directions in the
    normal equations are omitted, so check that coefficients of interest
    are estimable before reporting them. Select the tolerance relative to
    the normal matrix, not the design.
    """
    F,Y,U=[np.asarray(x,float) for x in (design,response,weights)]
    if F.ndim!=2 or Y.ndim not in (2,3) or U.ndim!=2:
        raise ValueError('inconsistent dimensions')
    n,p=F.shape
    if Y.shape[-2]!=n or U.shape[-1]!=n or (Y.ndim==3 and len(Y)!=len(U)):
        raise ValueError('incompatible rows or draws')
    if np.any(U<0.) or np.any(U.sum(1)<=0.) or not 0.<rcond<1.:
        raise ValueError('bad weights or tolerance')
    if not all(np.isfinite(x).all() for x in (F,Y,U)):
        raise ValueError('nonfinite input')
    gram=(U@(F[:,:,None]*F[:,None,:]).reshape(n,-1)).reshape(len(U),p,p)
    if Y.ndim==2:
        rhs=(U@(F[:,:,None]*Y[:,None,:]).reshape(n,-1)).reshape(len(U),p,Y.shape[1])
    else:
        rhs=F.T@(Y*U[:,:,None])
    return np.linalg.pinv(gram,hermitian=True,rcond=rcond)@rhs

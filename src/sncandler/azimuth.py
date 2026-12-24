"""Rotate host positions at fixed elliptical radius and compare noisy aperture fluxes."""
import numpy as np

MAG=2.5/np.log(10.)

def angular_modes(values):
    """Decompose equally spaced angular samples into real harmonics.

    The last input axis runs over a complete ring of n distinct angles.
    The last two output axes run over modes 1,...,floor(n/2) and angle.
    Summing over modes reproduces values minus their ring mean. In
    particular, for even n, twice the sum of the odd modes at an angle
    equals its difference from the diametrically opposite point. No
    replacement of missing samples or interpolation is performed.
    """
    v=np.asarray(values,float)
    if v.ndim<1 or v.shape[-1]<2 or not np.isfinite(v).all():
        raise ValueError("finite samples on a complete angular grid required")
    n=v.shape[-1]
    z=np.fft.rfft(v-v.mean(-1,keepdims=True),axis=-1)
    k=np.arange(1,n//2+1)
    phases=np.exp((2j*np.pi/n)*np.outer(k,np.arange(n)))
    a=np.where(2*k==n,1.,2.)/n
    return (z[...,1:,None]*phases).real*a[:,None]

def rotate_offsets(east,north,axis_ratio,pa_deg,angles):
    """Return (..., angle, east/north) offsets in input units.

    The PA is measured from North toward East. Rotation is in the stretched
    frame, from major toward minor. A 180 deg turn always negates the input.
    """
    x,y,q,t=np.broadcast_arrays(np.asarray(east,float),np.asarray(north,float),
                               np.asarray(axis_ratio,float),np.deg2rad(pa_deg))
    if (not np.all(np.isfinite([x,y,q,t])) or (q<=0.).any() or (q>1.).any()):
        raise ValueError('non-finite position or invalid axis ratio')
    c,s=np.cos(t)[...,None],np.sin(t)[...,None]
    u=s*x[...,None]+c*y[...,None]
    v=(c*x[...,None]-s*y[...,None])/q[...,None]
    a=np.deg2rad(np.atleast_1d(angles))
    if a.ndim!=1 or not np.all(np.isfinite(a)):
        raise ValueError('finite vector of angles required')
    p=u*np.cos(a)-v*np.sin(a)
    h=q[...,None]*(u*np.sin(a)+v*np.cos(a))
    return np.stack([p*s+h*c,p*c-h*s],-1)

def paired_flux(flux,variance,scale=1.5,cov=None):
    """Compare two aperture fluxes in common native units per band.

    Last axis = (target, comparison). Returns the antisymmetric and symmetric
    components of the softened log flux, and a 2x2 first-order covariance
    of the two components (in that order). Positive = brighter target.
    A spatially uniform multiplicative rescaling, including its uncertainty
    in flux *units*, cancels in the contrast. The symmetric component is
    expressed relative to one native flux unit. Calibration, cross-band and PSF errors are not inferred.

    scale (one per band, same for both apertures) is a noise factor: the input
    standard deviations are multiplied by it, in the softening AND in the returned
    covariance. The default 1.5 stands for correlated pixel noise that a variance map
    leaves out; pass scale=1 if the variances already hold all noise, or the factor
    measured with empty apertures.
    """
    f=np.asarray(flux,float)
    v=np.broadcast_to(np.asarray(variance,float),f.shape)
    if f.shape[-1:]!=(2,) or not np.isfinite(f).all() or not np.isfinite(v).all() or (v<=0).any():
        raise ValueError('paired finite fluxes and positive variances required')
    if cov is None:cov=0.
    fac=np.broadcast_to(np.asarray(scale,float),f.shape[:-1])
    corr=np.broadcast_to(np.asarray(cov,float),f.shape[:-1])/(np.sqrt(v[...,0])*np.sqrt(v[...,1]))
    if not np.isfinite(fac).all() or (fac<=0).any() or not np.isfinite(corr).all() or np.any(abs(corr)>1.+1.e-9):
        raise ValueError('invalid scale or covariance')
    corr=np.clip(corr,-1.,1.)   # keep round-off at perfect correlation from giving a negative variance
    b=fac*np.sqrt(v.mean(-1))
    h=MAG*(np.arcsinh(f/(2*b[...,None]))+np.log(b[...,None]))
    e=MAG*fac[...,None]*np.sqrt(v)/np.hypot(f,2*b[...,None])
    p=e[...,0]**2+e[...,1]**2
    u=2.*corr*e[...,0]*e[...,1]
    r=(e[...,0]**2-e[...,1]**2)*.5
    V=np.stack([p-u,r,r,.25*(p+u)],-1).reshape(f.shape[:-1]+(2,2))
    return h[...,0]-h[...,1],h.mean(-1),V


def pair_logit(winner_minus_other, weights=None, offset=0., maxiter=35, tol=1.e-10):
    """Fit conditional log odds of choosing a location from a pair.

    Rows of X = covariates at selected point minus the opposite point.
    The design has no intercept. Offset = prescribed log ratio in this
    same direction. One or many weight rows can represent whole-host
    resamples. Returns (coefficients, converged) with shape (draw, p)
    and (draw,). Unidentified or diverging rows are marked invalid.
    """
    from scipy.special import expit
    X=np.asarray(winner_minus_other,float)
    if X.ndim!=2 or not X.size or not np.isfinite(X).all():
        raise ValueError("use a finite, nonempty (pair, term) design")
    n,k=X.shape
    U=np.atleast_2d(np.ones(n) if weights is None else np.asarray(weights,float))
    if U.ndim!=2 or n!=U.shape[1] or not len(U) or not np.isfinite(U).all() or (U<0.).any():
        raise ValueError("use finite nonnegative weights with one column per pair")
    off=np.broadcast_to(np.asarray(offset,float),(n,))
    if not np.isfinite(off).all() or tol<=0 or maxiter<1:
        raise ValueError("invalid offset or stopping criterion")
    s=np.linalg.norm(X,axis=0)/np.sqrt(n)
    s=np.where(s>0.,s,1.)
    x=X/s
    xx=(x[:,:,None]*x[:,None,:]).reshape(n,-1)
    d=np.zeros((len(U),k))
    done=np.zeros(len(U),bool)
    idx=np.arange(len(U))
    for _ in range(maxiter):
        if not len(idx):break
        u=U[idx];p=d[idx];v=p@x.T+off
        q=expit(-v)
        score=(u*q)@x
        H=((u*q*expit(v))@xx).reshape(-1,k,k)
        ok=np.linalg.eigvalsh(H)[:,0]>1.e-10*np.maximum(u.sum(1),1.e-15)
        idx=idx[ok]
        if not len(idx):break
        step=np.linalg.solve(H[ok],score[ok,:,None])[...,0]
        # Backtrack large Newton steps, with a stable softplus objective.
        cost=(u[ok]*np.logaddexp(0.,-v[ok])).sum(1)
        large=np.max(abs(step),axis=1)>.15
        for _ in range(35):
            if not large.any():break
            j=np.flatnonzero(large)
            next_v=v[ok][j]+step[j]@x.T
            up=(u[ok][j]*np.logaddexp(0.,-next_v)).sum(1)>cost[j]+1.e-12
            large[j]=up
            step[large]*=.5
        d[idx]+=step
        done[idx]=np.max(abs(step),axis=1)<tol
        idx=idx[~done[idx]]
    d[~done]=np.nan
    return d/s,done

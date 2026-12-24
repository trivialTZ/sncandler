"""Finite-grid delay distributions and tests of a common monotone response."""
import numpy as np
from ._covariance import check_covariance
from .samples import floats, host_key


def continuity_mass(dsfr, edges_gyr, log_mass_formed):
    """Decode BAGPIPES continuity log10 SFR ratios (old to young).

    Return formed mass on ascending lookback-time bins, in the units implied
    by `log_mass_formed`. SFH fits on a pixel grid can use effective pixel
    boundaries for edges_gyr. Do not substitute surviving stellar mass.
    """
    ratios, edge, norm = map(floats, (dsfr, edges_gyr, log_mass_formed))
    if (ratios.ndim != 2 or norm.shape != (len(ratios),)
            or edge.shape != (ratios.shape[1]+2,) or edge[0] < 0
            or np.any(np.diff(edge) <= 0)
            or not all(np.isfinite(x).all() for x in (ratios, edge, norm))):
        raise ValueError("Invalid continuity history, mass or edges")
    logs = np.column_stack((np.zeros(len(ratios)), np.cumsum(ratios, axis=1)))[:, ::-1]
    mass = np.power(10., logs-logs.max(axis=1, keepdims=True))*np.diff(edge)
    return mass * (10.**norm/mass.sum(axis=1))[:, None]


def ssp_delay_mass(ages_gyr, formed_mass, edges_gyr, *, power=1., floor_gyr=.04):
    """DTD-weighted probability masses from discrete SSPs, retained as atoms.

    Bins are [left,right). A delay equal to the positive cutoff contributes.
    An empty eligible population or grid truncation is an error.
    """
    age, mass, edge = map(floats, (ages_gyr, formed_mass, edges_gyr))
    if (age.ndim != 1 or edge.ndim != 1 or len(edge)<2 or mass.ndim < 1
            or mass.shape[-1]!=len(age) or np.any(np.diff(edge) <= 0)
            or np.any(age<=0) or np.any(mass<0) or floor_gyr<=0
            or not all(np.isfinite(x).all() for x in (age,mass,edge,power,floor_gyr))):
        raise ValueError("Invalid SSP age, formed mass, grid or DTD")
    z = age>=floor_gyr
    k = np.searchsorted(edge, age[z], side="right")-1
    if np.any(k<0) or np.any(k>=len(edge)-1):
        raise ValueError("Delay grid does not include eligible ages")
    support = mass[..., z]
    log_rate = np.log(support, where=support>0, out=np.full_like(support,-np.inf)) - power*np.log(age[z])
    offset = log_rate.max(axis=-1, keepdims=True, initial=-np.inf)
    if not np.isfinite(offset).all():
        raise ValueError("Zero supported event rate")
    raw = np.exp(log_rate-offset)
    # Repeated ages add in the same bin. Avoid a dense bins-by-bins identity.
    out = np.zeros(mass.shape[:-1]+(len(edge)-1,))
    np.add.at(out,(...,k),raw)
    return out / raw.sum(axis=-1, keepdims=True)


def threshold_design(probability):
    """Host probabilities of exceeding each ordered threshold, then zero.

    The convex hull of these columns is exactly the set of host predictions
    for a common weakly increasing [0,1] response on the ordered bins.
    """
    p = floats(probability)
    if (p.ndim != 2 or 0 in p.shape or not np.isfinite(p).all() or np.min(p)<0
            or not np.allclose(p.sum(axis=1),1.,atol=1.e-6,rtol=0)):
        raise ValueError("Expected rows of probability mass")
    return np.column_stack((np.cumsum(p[:,::-1],axis=1)[:,::-1]/p.sum(axis=1)[:,None],
                            np.zeros(len(p))))


def binary_cluster_bound(operator, host, *, zero_is_missing=None):
    """Upper covariance in Loewner order for a vector of weighted binary sums.

    Between-host independence is assumed. Within-host dependence is arbitrary.
    IDs follow samples.host_key. Set zero_is_missing=False for zero-based codes.
    Var(sum u_i Y_i) <= n_host sum u_i^2/4 for each host by Cauchy–Schwarz.
    The same quadratic form gives a sub-Gaussian proxy by Hoeffding.
    """
    a = floats(operator)
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError("One host identifier per operator column required")
    h = host_key(host, a.shape[1], zero_is_missing=zero_is_missing)
    _, inv, count = np.unique(h, return_inverse=True, return_counts=True)
    return (a * count[inv.ravel()]) @ a.T / 4.


def project_hull(vertices, target, covariance=None, *, tol=1.e-10, maxiter=1000):
    """Least-squares projection onto convex hull of the *columns*.

    Optional positive-definite covariance sets the metric. Returns a feasible
    convex witness and the squared distance. The dual gap bounds the
    suboptimality of half the squared distance. A projection need not yield
    unique convex weights. Uses a minimum-norm point active-set algorithm.
    """
    v = floats(vertices)
    y = floats(target)
    if (v.ndim!=2 or 0 in v.shape or y.shape!=(len(v),) or not 0.<tol<np.inf or
            not np.isfinite(v).all() or not np.isfinite(y).all()):
        raise ValueError("Finite vertices (dimension, count) and target required")
    m = v-y[:,None]
    lower = None
    if covariance is not None:
        c = check_covariance(covariance)
        if c.shape!=(len(y),len(y)):
            raise ValueError("One covariance row per target dimension required")
        lower = np.linalg.cholesky(c)
        m = np.linalg.solve(lower,m)
    face = [int(np.argmin((m*m).sum(axis=0)))]
    w = np.ones(1)
    for iteration in range(maxiter):
        residual = m[:,face] @ w
        derivative = residual @ m
        j = int(np.argmin(derivative))
        d2 = float(residual@residual)
        gap = max(0.,d2-derivative[j])
        if gap <= tol*max(1.,d2):
            weights = np.zeros(m.shape[1])
            weights[face] = w
            sep = -residual if lower is None else np.linalg.solve(lower.T,-residual)
            return dict(weights=weights,fitted=v@weights,distance2=d2,gap=float(gap),
                        normal=sep,iterations=iteration)
        if j in face:
            raise ArithmeticError("Minimum-norm projection stalled")
        face.append(j)
        w = np.r_[w,0.]
        # Project onto the affine hull. If it leaves the simplex, walk to the
        # first boundary, drop zero weights, and solve on the smaller face.
        for _ in range(len(face)+1):
            a = m[:,face]
            t = np.linalg.lstsq(a[:,1:]-a[:,[0]],-a[:,0],rcond=1.e-13)[0]
            u = np.r_[1.-t.sum(),t]
            if u.min() >= -1.e-14:
                w = np.maximum(u,0.)
                w /= w.sum()
                break
            take = u < -1.e-14
            w += np.min(w[take]/(w[take]-u[take]))*(u-w)
            keep = w>1.e-13
            face = list(np.asarray(face)[keep])
            w = w[keep]
            w /= w.sum()
        else:
            raise ArithmeticError("Failed to reduce a projection face")
    raise ArithmeticError("Projection did not reach the requested gap")

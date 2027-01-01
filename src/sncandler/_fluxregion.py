"""Project a Gaussian stellar-flux confidence set onto living mass.

All supplied shapes and nonnegative scales are eligible. The outer
endpoints may enclose gaps. No posterior weights or distance errors enter.
"""
import numpy as np
from scipy.special import chdtri


def check(confidence):
    """Require a scalar probability with a finite positive critical value."""
    if (not isinstance(confidence, (float, int, np.floating, np.integer))
            or not 0. < confidence < 1. or 1. - confidence == 1.):
        raise ValueError("flux_confidence must be a scalar probability strictly between zero and one")
    return float(confidence)


def unavailable(confidence, df, size=0):
    return dict(status="unavailable", confidence=confidence, dof=int(df),
                chi2_max=float(chdtri(df, 1. - confidence)) if df > 0 else None,
                n_templates=int(size), n_feasible=None, logm_min=None, logm_max=None)


def _finish(out, count, low, high):
    """Use null logarithms for the physical endpoints zero and infinity."""
    out["n_feasible"] = int(count)
    if not count:
        out["status"] = "empty"
        return out
    if high == np.inf:
        out["status"] = "unbounded"
    elif high == -np.inf:
        out["status"] = "zero_only"
    else:
        out["logm_max"] = float(high)
        out["status"] = "finite" if np.isfinite(low) else "includes_zero"
    if np.isfinite(low):
        out["logm_min"] = float(low)
    return out


def union(*regions):
    """Combine grids at the same fixed distance, confidence and coverage."""
    r = regions[0]
    out = unavailable(r["confidence"], r["dof"], sum(a["n_templates"] for a in regions))
    if any(a["status"] == "unavailable" or a["confidence"] != r["confidence"] or a["dof"] != r["dof"] for a in regions):
        return out
    nonempty = [a for a in regions if a["n_feasible"]]
    count = sum(a["n_feasible"] for a in nonempty)
    low = min((-np.inf if a["logm_min"] is None else a["logm_min"] for a in nonempty), default=np.inf)
    high = max((np.inf if a["status"] == "unbounded" else -np.inf if a["status"] == "zero_only"
                else a["logm_max"] for a in nonempty), default=-np.inf)
    return _finish(out, count, low, high)


def _intervals(den, num, chi2_none, slopes, threshold, critical):
    """Log amplitude endpoints per template. Allow exact zeros and unconstrained directions.

    Work in log units for the endpoints so that even a band far more sensitive
    than the measured channels has a representable interval. Each additional
    active limit is one more term (slope * amplitude - threshold)^2. Rotate the
    projected data and the new term to update the orthogonal residual stably.
    """
    root = np.sqrt(den)
    t = np.divide(num, root, out=np.zeros_like(num), where=root > 0.)
    if not np.isfinite(t).all():
        return None
    residual = np.maximum(0., chi2_none - t*t)
    lf = np.log(root)
    log_n = np.log(threshold)
    # First piece, including templates with zero measured response. Mark an
    # empty set by [+inf,-inf]. A singleton zero instead has [-inf,-inf].
    radius = np.sqrt(np.maximum(0., critical-residual))
    lo = np.log(np.maximum(0., t-radius)) - np.where(root > 0., lf, 0.)
    hi = np.log(np.where(root > 0., np.maximum(0., t+radius), 1.)) - lf
    if len(slopes):
        hi = np.minimum(hi, log_n-slopes[0])
    valid = (residual <= critical) & (t+radius >= 0.) & (lo <= hi)
    lo[~valid], hi[~valid] = np.inf, -np.inf
    if not len(slopes):
        return lo, hi
    # Normalize by the largest response. A zero or negative limit slope
    # is never active for a nonnegative amplitude and a positive threshold.
    scale = np.maximum(lf, slopes[0])
    scale = np.where(np.isfinite(scale), scale, 0.)
    norm = np.exp(lf - scale)
    for k, log_rate in enumerate(slopes):
        active = np.isfinite(log_rate)
        if not active.any():
            break
        rate = np.exp(log_rate-scale)
        updated = np.hypot(norm, rate)
        inverse = 1. / np.where(active, updated, 1.)
        c, s = norm*inverse, rate*inverse
        residual += (s*t - c*threshold)**2
        t = c*t + s*threshold
        norm = updated
        radius = np.sqrt(np.maximum(0., critical-residual))
        offset = np.log(np.where(active, norm, 1.)) + scale
        left = np.maximum(log_n-log_rate, np.log(np.maximum(0., t-radius))-offset)
        right = np.log(np.maximum(0., t+radius))-offset
        if k+1 < len(slopes):
            right = np.minimum(right, log_n-slopes[k+1])
        keep = active & (residual <= critical) & (left <= right)
        lo[keep] = np.minimum(lo[keep], left[keep])
        hi[keep] = np.maximum(hi[keep], right[keep])
    return lo, hi


def bounds(FF, Ff, chi2_none, live, F_lim, sl, n_sigma_limit, n_bands, confidence):
    """Invert an entire flux ellipsoid, allowing any unreported flux below its threshold."""
    out = unavailable(confidence, n_bands + len(sl), FF.size)
    if not (np.isfinite(chi2_none) and chi2_none >= 0. and np.isfinite(live).all() and (live > 0.).all()
            and np.isfinite(sl).all() and np.all(np.asarray(sl) > 0.) and 0. < n_sigma_limit < np.inf):
        return out
    den, num = FF.ravel(), Ff.ravel()
    n_dust = FF.shape[1] // live.shape[1]
    logs = np.log(live).ravel()
    low, high, count = np.inf, -np.inf, 0
    for first in range(0, len(den), 32768):
        part = slice(first, first + 32768)
        ff, fy = den[part], num[part]
        if not (np.isfinite(ff).all() and np.isfinite(fy).all() and (ff >= 0.).all() and not ((ff == 0.) & (fy != 0.)).any()):
            return out
        with np.errstate(divide="ignore", under="ignore"):
            slopes = ()
            if len(F_lim):
                lim = np.stack([f[part] for f in F_lim])
                if not np.isfinite(lim).all():
                    return out
                rate = np.log(np.maximum(lim, 0.)) - np.log(sl)[:, None]
                slopes = np.sort(rate, axis=0)[::-1]
            result = _intervals(ff, fy, chi2_none, slopes, n_sigma_limit, out["chi2_max"])
        if result is None:
            return out
        left, right = result
        feasible = np.flatnonzero(left <= right)
        if len(feasible):
            norm = logs[(first+feasible)//n_dust]
            low = min(low, (left[feasible]+norm).min())
            high = max(high, (right[feasible]+norm).max())
            count += len(feasible)
    return _finish(out, count, low / np.log(10.), high / np.log(10.))

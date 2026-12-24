"""Balance observed groups on specified covariates. No outcome enters the fit."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from .samples import floats


def _separated(x, sign):
    """Does a direction improve some fitted labels without hurting any?"""
    from scipy.optimize import linprog
    margin = -sign[:, None] * x
    # Bounding the direction fixes its scale. Redundant columns alone
    # cannot give a positive objective, even with tied observations.
    result = linprog(-margin.mean(0), A_ub=-margin, b_ub=np.zeros(len(x)),
                     bounds=(-1., 1.), method="highs",
                     options={"primal_feasibility_tolerance": 1.e-10})
    if not result.success:
        raise ValueError("could not verify overlap support")
    return np.max(margin @ result.x) > 1.e-8


def overlap_weights(features, group, weights=None):
    """Logistic overlap weights, refitted for every row of bootstrap weights.

    Supply (rows, features) without an intercept, a binary group, and optional
    nonnegative (rows,) or (draws, rows) multiplicities. Return unnormalised
    weights in the same shape as the multiplicities, including those factors.
    The scores balance the group means of the supplied columns. Inspect effective
    sizes and support separately. No regularization or trimming is applied.

    Reject a missing group or separation, including quasi-separation where
    only ties keep the total overlap positive as the coefficients diverge.
    """
    f, labels = floats(features), floats(group)
    if f.ndim != 2 or labels.shape != (len(f),) or not np.isfinite(f).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("need finite 2D features and a matching binary group")
    w = np.ones_like(labels) if weights is None else floats(weights)
    if w.ndim not in (1, 2) or w.shape[-1] != len(labels) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("invalid multiplicities")
    if not len(labels) or not w.size:
        raise ValueError("empty sample")
    start = None
    out = np.zeros_like(np.atleast_2d(w))
    for j, row in enumerate(np.atleast_2d(w)):
        on = row > 0
        g, m, data = labels[on], row[on], f[on]
        if not (g == 1).any() or not (g == 0).any():
            raise ValueError(f"missing group in draw {j}")
        # An omitted extreme value must not set the tolerance for this draw.
        mean, sd = data.mean(axis=0), data.std(axis=0)
        scale = np.where(sd > 0, sd, 1.)
        x = np.column_stack([np.ones(len(g)), (data - mean) / scale])
        sign = 1 - 2 * g
        u = m / m.sum()
        b = np.zeros(x.shape[1])
        if start is not None:
            # Express the first solution in this draw's coordinates.
            intercept, origin, slope = start
            b[0] = intercept + (mean - origin) @ slope
            b[1:] = scale * slope
            if u @ np.logaddexp(0, sign * (x @ b)) > np.log(2.):
                b.fill(0.)
        for _ in range(60):
            p = expit(x @ b)
            score = x.T @ (u * (g - p))
            if np.max(abs(score)) < 1e-10:
                break
            info = (x.T * (u * p * (1 - p))) @ x
            step = np.linalg.lstsq(info, score, rcond=1e-12)[0]
            loss = u @ np.logaddexp(0, sign * (x @ b))
            for _ in range(30):
                if u @ np.logaddexp(0, sign * (x @ (b + step))) <= loss + 1e-14:
                    break
                step *= 0.5
            b += step
        else:
            raise ValueError(f"overlap fit did not converge in draw {j}")
        a = expit(sign * (x @ b))
        if u @ a < 1e-7:
            raise ValueError(f"negligible overlap in draw {j}")
        if ((a < 1.e-7).any() or (u*a < 1.e-9).any()) and _separated(x, sign):
            raise ValueError(f"separated groups in draw {j}")
        out[j, on] = m * a
        if j == 0:
            start = b[0], mean, b[1:] / scale
    return out.reshape(w.shape)


class CommonBalance:
    """Align covariate means across two or more samples by entropy tilting.

    Each sample contributes one KL divergence relative to its own normalized
    base weights. No sample is privileged as a target. All weight vectors
    returned by fit sum to one. Reuse this object for resampled multiplicities
    on the same rows. Check effective sizes in the original clustering units.
    """
    def __init__(self, groups):
        f = tuple(floats(z) for z in groups)
        if (len(f) < 2 or any(z.ndim != 2 or not z.size or
                              z.shape[1] != f[0].shape[1] or not np.isfinite(z).all()
                              for z in f)):
            raise ValueError("need nonempty finite matrices with common columns")
        matrix = np.vstack(f)
        mu = matrix.mean(0)
        sd = matrix.std(0)
        _, s, rot = np.linalg.svd((matrix-mu) / np.where(sd > 0., sd, 1.), full_matrices=False)
        use = s > s[0]*1.e-11
        self.size = len(f)
        self.k = int(use.sum())
        a = rot[use].T / np.where(sd > 0., sd, 1.)[:, None]
        a *= np.sqrt(len(matrix)) / s[use]
        self.x = tuple(np.ascontiguousarray((z-mu) @ a) for z in f)

    def fit(self, base=None, start=None, max_iter=45):
        """Return a tuple of probability vectors and a reusable dual solution."""
        if base is None:
            base = [np.ones(len(x)) for x in self.x]
        if len(base) != self.size:
            raise ValueError("one base vector per group required")
        ls = []
        for x, w in zip(self.x, base):
            w = floats(w)
            if (w.shape != (len(x),) or not np.isfinite(w).all() or
                    (w < 0.).any() or not 0. < w.sum() < np.inf):
                raise ValueError("invalid base weights or empty group")
            ls.append(np.log(w/w.sum(), where=w>0., out=np.full(len(w), -np.inf)))
        n, k = self.size-1, self.k
        v = np.zeros((n, k)) if start is None else np.array(start, float, copy=True)
        if v.shape != (n, k) or not np.isfinite(v).all():
            raise ValueError("bad dual start")

        def state(b):
            loss = 0.
            weights = []
            for z, x, l in zip(np.vstack([b, -b.sum(0)]), self.x, ls):
                y = x @ z + l
                m = y.max()
                a = np.exp(y-m)
                p = a.sum()
                weights.append(a/p)
                loss += m+np.log(p)
            return loss, tuple(weights)

        cost, w = state(v)
        for _ in range(max_iter):
            m = np.array([u @ x for u, x in zip(w, self.x)])
            g = (m[:-1]-m[-1]).ravel()
            if not k or abs(g).max() < 2.e-9:
                return w, v
            cov = [(x.T*u) @ x - np.outer(t, t) for x, u, t in zip(self.x, w, m)]
            h = np.tile(cov[-1], (n, n))
            for j in range(n):
                a = slice(k*j, k*j+k)
                h[a, a] += cov[j]
            try:
                direction = np.linalg.solve(h, g)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(h, g, rcond=1.e-12)[0]
            step = direction.reshape(n, k)
            scale = min(1., 10./max(1., abs(direction).max()))
            for _ in range(30):
                new, ww = state(v-scale*step)
                if new <= cost-1.e-4*scale*(g @ direction)+1.e-13:
                    break
                scale *= .5
            else:
                break
            v -= scale*step
            cost, w = new, ww
        raise ValueError("no converged common balance, inspect support")

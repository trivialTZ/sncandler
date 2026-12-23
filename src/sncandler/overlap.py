"""Balance observed groups on specified covariates. No outcome enters the fit."""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def overlap_weights(features, group, weights=None):
    """Logistic overlap weights, refitted for every row of bootstrap weights.

    Supply (rows, features) without an intercept, a binary group, and optional
    nonnegative (rows,) or (draws, rows) multiplicities. Return unnormalised
    weights in the same shape as the multiplicities, including those factors.
    The scores balance the group means of the supplied columns. Inspect effective
    sizes and support separately. No regularization or trimming is applied.

    Reject a missing group or
    separation instead of returning a spurious comparison with vanishing overlap.
    """
    f, g = np.asarray(features, float), np.asarray(group, float)
    if f.ndim != 2 or g.shape != (len(f),) or not np.isfinite(f).all() or not np.isin(g, [0, 1]).all():
        raise ValueError("need finite 2D features and a matching binary group")
    w = np.ones_like(g) if weights is None else np.asarray(weights, float)
    if w.ndim not in (1, 2) or w.shape[-1] != len(g) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("invalid multiplicities")
    if not len(g) or not w.size:
        raise ValueError("empty sample")
    sd = f.std(axis=0)
    x = np.column_stack([np.ones(len(g)), (f - f.mean(axis=0)) / np.where(sd > 0, sd, 1)])
    sign = 1 - 2 * g
    start = np.zeros(x.shape[1])
    out = np.empty_like(np.atleast_2d(w))
    for j, m in enumerate(np.atleast_2d(w)):
        if m @ g <= 0 or m @ (1 - g) <= 0:
            raise ValueError(f"missing group in draw {j}")
        u = m / m.sum()
        b = start.copy()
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
        out[j] = m * a
        if j == 0:
            start = b
    return out.reshape(w.shape)


class CommonBalance:
    """Align covariate means across two or more samples by entropy tilting.

    Each sample contributes one KL divergence relative to its own normalized
    base weights. No sample is privileged as a target. All weight vectors
    returned by fit sum to one. Reuse this object for resampled multiplicities
    on the same rows. Check effective sizes in the original clustering units.
    """
    def __init__(self, groups):
        f = tuple(np.asarray(z, float) for z in groups)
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
            w = np.asarray(w, float)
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

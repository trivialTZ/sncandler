"""Standardise SN Ia brightness and measure a step or slope with the host, with honest errors.

Sign convention everywhere: y = mB - mu(z).  A positive step means hosts with p_low = 1 (low mass) are FAINTER.
Papers differ on this sign; check it before comparing.

Lessons built in:
  * fitting beta by ordinary least squares lets colour noise dilute it, and the host step shrinks
    with it.  fit_tripp treats x1 and c as noisy.
  * a hard cut at log M = 10 scatters hosts across the edge.  Pass probabilities from measure.prob_above.
  * the formula error is too small.  se() returns 1.10 x max(bootstrap, sandwich), resampling whole hosts.
  * show the per-survey rows before a pooled number: by_group and leave_one_out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import eiv

FACTOR = 1.10


# ------------------------------------------------------------------ robust small statistics
def nmad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def weighted_quantile(x, w, q):
    """Quantile on the mid-point weighted CDF."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    k = np.isfinite(x) & np.isfinite(w) & (w > 0)
    o = np.argsort(x[k])
    x, w = x[k][o], w[k][o]
    return np.interp(q, (np.cumsum(w) - 0.5 * w) / w.sum(), x)


def effective_n(w):
    """Rows a weighted cell is really worth.  Below about 3 the bootstrap error is too small as well."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if (w > 0).any() else 0.0


def binned(x, y, edges, n_boot=400, seed=0, min_n=5):
    """Median of y in bins of x with bootstrap errors: columns x, y, err, n."""
    rng, rows = np.random.default_rng(seed), []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (x >= a) & (x < b) & np.isfinite(y)
        if k.sum() >= min_n:
            v = np.asarray(y)[k]
            rows.append((np.median(np.asarray(x)[k]), np.median(v), np.std(np.median(rng.choice(v, (n_boot, len(v))), axis=1)), int(k.sum())))
    return pd.DataFrame(rows, columns=["x", "y", "err", "n"])


def reliability(p, truth, edges=(0, .05, .1, .25, .5, .75, .9, .95, 1.0001)):
    """Is a stated probability right?  Mean stated p against the true fraction, with binomial error."""
    p, t, rows = np.asarray(p, float), np.asarray(truth, float), []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (p >= a) & (p < b) & np.isfinite(t)
        if k.any():
            f = t[k].mean()
            rows.append((p[k].mean(), f, np.sqrt(max(f * (1 - f), 0.25 / k.sum()) / k.sum()), int(k.sum())))
    return pd.DataFrame(rows, columns=["stated", "true", "err", "n"])


# ------------------------------------------------------------------ linear fits with per-survey terms
def design(groups, z=None, width=None, hinge=True, min_n=12):
    """Nuisance columns: one level per survey, a quadratic in z inside each survey with enough rows, and width.

    hinge adds slope changes at x1 = -1, 0, 1 (a broken alpha), so a width effect is not booked to the host.
    """
    g, cols = np.asarray(groups).astype(str), []
    for u in sorted(set(g)):
        k = g == u
        cols.append(k.astype(float))
        if z is not None and k.sum() > min_n:
            d = np.where(k, np.asarray(z, float) - np.median(np.asarray(z, float)[k]), 0.0)
            cols += [d, d ** 2]
    if width is not None:
        x = np.asarray(width, float)
        cols += [x] + ([np.maximum(x + 1, 0), np.maximum(x, 0), np.maximum(x - 1, 0)] if hinge else [])
    return np.column_stack(cols)


def ols(X, y, w=None):
    s = 1.0 if w is None else np.sqrt(w)[:, None]
    return np.linalg.lstsq(X * s, (np.asarray(y, float)[:, None] * s), rcond=1e-10)[0][:, 0]


def sandwich(X, y, cluster):
    """Cluster-robust covariance of the least-squares coefficients."""
    XtX = np.linalg.pinv(X.T @ X)
    e = y - X @ (XtX @ X.T @ y)
    _, gi = np.unique(np.asarray(cluster).astype(str), return_inverse=True)
    S = np.zeros((gi.max() + 1, X.shape[1]))
    np.add.at(S, gi, X * e[:, None])
    G = len(S)
    return XtX @ (S.T @ S) @ XtX * G / max(G - 1, 1)


def bootstrap_weights(cluster, n, seed=0):
    """(n, rows) weights resampling whole hosts, so two supernovae in one galaxy stay together.  Share one set between
    fits whose difference you want."""
    _, gi = np.unique(np.asarray(cluster).astype(str), return_inverse=True)
    G = gi.max() + 1
    return np.random.default_rng(seed).multinomial(G, np.ones(G) / G, size=n)[:, gi].astype(float)


def se(draws, *formula):
    """1.10 x the largest of the bootstrap SD and any formula errors given."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    c = [np.std(d, ddof=1)] if len(d) > 5 else []
    c += [float(f) for f in formula if f is not None and np.isfinite(f)]
    return FACTOR * max(c) if c else np.nan


def effect(y, x, nuisance, cluster=None, n_boot=500, seed=0):
    """Coefficient of y on x (a 0/1 label, a probability, or a continuous host property) beside the nuisance columns.

    Returns dict(value, se, se_boot, se_sandwich, n, n_eff_low, draws).
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    cluster = np.arange(len(y)) if cluster is None else cluster
    X = np.column_stack([x, nuisance])
    b = ols(X, y)[0]
    d = np.array([ols(X, y, w)[0] for w in bootstrap_weights(cluster, n_boot, seed)])
    s = float(np.sqrt(sandwich(X, y, cluster)[0, 0]))
    return dict(value=float(b), se=se(d, s), se_boot=float(np.std(d, ddof=1)), se_sandwich=s, n=len(y),
                n_eff_low=effective_n(np.clip(x, 0, 1)) if x.min() >= 0 and x.max() <= 1 else np.nan, draws=d)


def by_group(y, x, groups, z=None, width=None, cluster=None, min_n=20, **kw):
    """The same effect in each survey on its own: look here before the pooled number."""
    g, rows = np.asarray(groups).astype(str), []
    cl = np.arange(len(g)) if cluster is None else np.asarray(cluster)
    for u in sorted(set(g)):
        k = g == u
        if k.sum() >= min_n:
            r = effect(np.asarray(y)[k], np.asarray(x)[k], design(g[k], None if z is None else np.asarray(z)[k], None if width is None else np.asarray(width)[k]), cl[k], **kw)
            rows.append(dict(group=u, **{a: r[a] for a in ("value", "se", "n", "n_eff_low")}))
    return pd.DataFrame(rows)


def leave_one_out(y, x, groups, z=None, width=None, cluster=None, **kw):
    """The pooled effect with each survey removed in turn.  One survey carrying the answer shows here."""
    g, rows = np.asarray(groups).astype(str), []
    cl = np.arange(len(g)) if cluster is None else np.asarray(cluster)
    for u in ["(none)"] + sorted(set(g)):
        k = g != u
        r = effect(np.asarray(y)[k], np.asarray(x)[k], design(g[k], None if z is None else np.asarray(z)[k], None if width is None else np.asarray(width)[k]), cl[k], **kw)
        rows.append(dict(left_out=u, **{a: r[a] for a in ("value", "se", "n")}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Tripp with noisy x1 and c
def fit_tripp(mB, x1, c, cov, mu, p_low=None, sigma_mu=0.0, c_window=None):
    """alpha, beta, host step and intrinsic scatter, with x1 and c treated as noisy.

    cov        (n, 3, 3) covariance of (mB, x1, c) from the light-curve fit.  Not only the diagonal.
    mu         cosmology distance modulus from z_cmb (and z_hel)
    p_low      probability that the host is low mass, or 0/1; None drops the step
    sigma_mu   distance error from peculiar velocities, mag
    c_window   (lo, hi) if the sample was cut on colour: the cut is then part of the likelihood
    Returns a dict with values and formula errors.  Bootstrap over hosts for the error you quote (bootstrap_tripp).
    """
    n = len(mB)
    cov = np.asarray(cov, float).reshape(n, 3, 3)
    d = np.sqrt(np.einsum("nii->ni", cov))
    r = np.abs(cov / (d[:, :, None] * d[:, None, :]))
    if np.nanmax(r) > 1 + 1e-6:
        raise ValueError(f"{int((r.max(axis=(1, 2)) > 1 + 1e-6).sum())} rows have a correlation above 1: released tables do; drop or repair them")
    L = np.zeros(n) if p_low is None else np.asarray(p_low, float)
    D = eiv.EIVData(np.column_stack([mB, x1, c]), cov, None, mu, np.broadcast_to(np.asarray(sigma_mu, float) ** 2, (n,)), L, trunc=c_window)
    f = eiv.fit(D)
    if f["failed"]:
        raise RuntimeError("fit_tripp: " + f["reason"])
    e, p = eiv.wald(f["theta"], D), f["params"]
    o = {"alpha": p["alpha"], "beta": p["beta"], "step": p["gamma"] if p_low is not None else 0.0, "M": p["M"], "sigma_int": f["sigma_int"],
         "err_alpha": e["alpha"], "err_beta": e["beta"], "err_step": e["gamma"], "nll": f["nll"], "at_bound": f["at_bound"], "n": n, "_theta": f["theta"], "_data": D}
    if p_low is None:
        o["err_step"] = np.nan
    return o


def bootstrap_tripp(fit, cluster, n_boot=100, seed=0):
    """Host-cluster bootstrap of fit_tripp.  Returns {name: 1.10 x max(bootstrap, formula)} for alpha, beta, step."""
    D, rng = fit["_data"], np.random.default_rng(seed)
    _, gi = np.unique(np.asarray(cluster).astype(str), return_inverse=True)
    mem = [np.flatnonzero(gi == k) for k in range(gi.max() + 1)]
    out = {"alpha": [], "beta": [], "gamma": []}
    for _ in range(n_boot):
        idx = np.concatenate([mem[k] for k in rng.integers(0, len(mem), len(mem))])
        r = eiv.fit(D.subset(idx), starts=[fit["_theta"]])
        if not r["failed"]:
            for k in out:
                out[k].append(r["params"][k])
    return {n: se(out[k], fit["err_" + n]) for n, k in (("alpha", "alpha"), ("beta", "beta"), ("step", "gamma"))}


def residual(mB, x1, c, mu, alpha, beta, M=0.0):
    """Standardised residual.  Quote (alpha, beta) beside any number made from it."""
    return np.asarray(mB, float) - np.asarray(mu, float) + alpha * np.asarray(x1, float) - beta * np.asarray(c, float) - M


# ------------------------------------------------------------------ does the estimator return what was put in?
def synthetic_sample(n=800, step=0.0, alpha=0.15, beta=3.1, sigma_int=0.08, seed=0, sig=(0.05, 0.3, 0.035), dx=0.6, dc=-0.01, logm_err=0.12):
    """SYNTHETIC supernovae with a known step.  Low-mass hosts also get wider, bluer supernovae (dx, dc)."""
    r = np.random.default_rng(seed)
    z = r.uniform(0.02, 0.1, n)
    m = np.where(r.random(n) < 0.45, r.normal(9.4, 0.5, n), r.normal(10.7, 0.4, n))
    low = (m < 10).astype(float)
    x, c = r.normal(-0.4 + dx * low, 0.9), r.normal(dc * low, 0.04) + r.exponential(0.05, n)
    C = np.zeros((n, 3, 3))
    C[:, [0, 1, 2], [0, 1, 2]] = np.square(sig)
    C[:, 0, 2] = C[:, 2, 0] = 0.6 * sig[0] * sig[2]
    e = np.einsum("ij,nj->ni", np.linalg.cholesky(C[0]), r.normal(size=(n, 3)))
    mu = 5 * np.log10(z * 299792.458 / 70 * (1 + 0.775 * z)) + 25
    mB = -19.3 + mu - alpha * x + beta * c + step * low + r.normal(0, sigma_int, n)
    return dict(mB=mB + e[:, 0], x1=x + e[:, 1], c=c + e[:, 2], cov=C, mu=mu, z=z, low=low, logm=m + r.normal(0, logm_err, n), logm_err=np.full(n, logm_err), SYNTHETIC=True)


def recovery(estimator, worlds, n_rep=50, seed=0):
    """Run estimator(world) -> (value, error) on SYNTHETIC worlds and report bias, scatter and coverage.

    worlds: {name: (truth, make)} with make(seed) returning a sample.  Always include a null world, and one whose errors
    or populations differ from what the estimator assumes.
    """
    rows = []
    for name, (truth, make) in worlds.items():
        v = np.array([estimator(make(seed + k)) for k in range(n_rep)], float)
        sd = v[:, 0].std(ddof=1)
        rows.append(dict(world=name, truth=truth, mean=v[:, 0].mean(), bias=v[:, 0].mean() - truth, bias_err=sd / np.sqrt(n_rep), scatter=sd,
                         mean_error=v[:, 1].mean(), within_1se=float(np.mean(np.abs(v[:, 0] - truth) <= v[:, 1])), n_rep=n_rep))
    return pd.DataFrame(rows)

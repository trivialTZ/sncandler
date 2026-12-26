"""Standardise SN Ia brightness and measure a step or slope with the host, with honest errors.

Sign convention everywhere: y = mB - mu(z).  A positive step means hosts with p_low = 1 (low mass) are FAINTER.
Papers differ on this sign; check it before comparing.

Lessons built in:
  * least squares on a measured width or colour dilutes its slope, and the lost part goes to the host wherever hosts differ
    in width or colour.  Order of the false step: -alpha (1 - reliability of x1) (difference in x1).  It grows with the noise,
    so two surveys with the same physics disagree.  fit_tripp treats x1 and c as noisy.
  * show the per-survey rows before a pooled number: tripp_by_group and tripp_leave_one_out for a step.  by_group and
    leave_one_out are least squares: use them for a score without a noisy width or colour column, e.g. residual() made with
    the alpha and beta of fit_tripp.  SYNTHETIC, true step 0.050 in two surveys with x1 errors of 0.18 and 0.65: least squares with a
    width column 0.047 and 0.021, fit_tripp 0.050 and 0.050, least squares on that residual 0.050 and 0.050 (100 pairs of 900,
    errors 0.001).
  * a hard cut at log M = 10 scatters hosts across the edge.  Pass probabilities from measure.prob_above.
  * the formula error is too small.  se() returns 1.10 x max(bootstrap, sandwich), resampling whole hosts.  A supernova without
    a host id is a host of its own (samples.host_key).
  * what the rows cannot tell is nan with a reason, never a number: the step in a survey with one kind of host only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import eiv
from .samples import _grouped_host_key, floats, host_key, row_labels

FACTOR = 1.10


# ------------------------------------------------------------------ robust small statistics
def nmad(x):
    x = floats(x)
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def _paired(x, y):
    x, y = _vector("first column", floats(x)), _vector("second column", floats(y))
    if x.shape != y.shape:
        raise ValueError("need the same number of rows in both columns")
    return x, y


def _edges(edges):
    e = _vector("edges", floats(edges))
    if len(e) < 2 or not np.all(e[1:] > e[:-1]):
        raise ValueError("give at least two strictly increasing edges")
    return e


def weighted_quantile(x, w, q):
    """Quantile on the mid-point weighted CDF. Missing rows are omitted. With no positive weight return nan."""
    x, w = _paired(x, w)
    q = floats(q)
    if np.any((q < 0) | (q > 1)) or np.any(w < 0):
        raise ValueError("need quantiles in [0, 1] and nonnegative weights")
    k = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not k.any():
        return np.full_like(q, np.nan) if q.ndim else np.nan
    o = np.argsort(x[k])
    x, w = x[k][o], w[k][o]
    w = w / w.max()
    result = np.interp(q, (np.cumsum(w) - 0.5 * w) / w.sum(), x)
    return np.where(np.isfinite(q), result, np.nan)[()]


def effective_n(w):
    """Rows a weighted cell is really worth.  Below about 3 the bootstrap error is too small as well."""
    w = floats(w)
    if np.any(w < 0):
        raise ValueError("need nonnegative weights")
    w = w[np.isfinite(w) & (w > 0)]
    if not len(w):
        return 0.
    w = w / w.max()
    return float(w.sum() ** 2 / (w @ w))


def binned(x, y, edges, n_boot=400, seed=0, min_n=5):
    """Median of y in bins of x with bootstrap errors: columns x, y, err, n.  The last bin holds its upper edge, as np.histogram."""
    rng, rows = np.random.default_rng(seed), []
    x, y = _paired(x, y)
    edges = _edges(edges)
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 0 or min_n < 1:
        raise ValueError("need n_boot >= 0 and min_n >= 1")
    for a, b in zip(edges[:-1], edges[1:]):
        k = (x >= a) & ((x < b) | ((x == b) & (b == edges[-1]))) & np.isfinite(x) & np.isfinite(y)
        if k.sum() >= min_n:
            v = y[k]
            err = np.std(np.median(rng.choice(v, (n_boot, len(v))), axis=1)) if n_boot > 1 and len(v) > 1 else np.nan
            rows.append((np.median(x[k]), np.median(v), err, int(k.sum())))
    return pd.DataFrame(rows, columns=["x", "y", "err", "n"])


def reliability(p, truth, edges=(0, .05, .1, .25, .5, .75, .9, .95, 1.0001)):
    """Mean stated p against the observed fraction, with binomial error. The final interval includes its upper edge."""
    p, t = _paired(p, truth)
    edges, rows = _edges(edges), []
    if np.any((p < 0) | (p > 1) | (t < 0) | (t > 1)):
        raise ValueError("probabilities and outcomes must lie in [0, 1]")
    for a, b in zip(edges[:-1], edges[1:]):
        k = (p >= a) & ((p < b) | ((p == b) & (b == edges[-1]))) & np.isfinite(t)
        if k.any():
            f = t[k].mean()
            rows.append((p[k].mean(), f, np.sqrt(max(f * (1 - f), 0.25 / k.sum()) / k.sum()), int(k.sum())))
    return pd.DataFrame(rows, columns=["stated", "true", "err", "n"])


# ------------------------------------------------------------------ linear fits with per-survey terms
def _vector(name, a, *, scalar=False):
    """Accept a single column without broadcasting (n, 1) against (n,) into (n, n)."""
    if a.ndim == 2 and a.shape[1] == 1:
        return a[:, 0]
    if a.ndim == 1 or (scalar and a.ndim == 0):
        return a
    raise ValueError(f"{name} has shape {a.shape}, need a single value per row")


def _noisy_width(width, width_err, stacklevel):
    x = _vector("width", floats(width))
    if width_err is None:
        noise = 1.
    else:
        err = _vector("width_err", floats(width_err), scalar=True)
        if np.any(~np.isfinite(err) | (err < 0)) or (err.ndim and err.shape != x.shape):
            raise ValueError("width_err must be a finite nonnegative scalar or one value per width")
        noise = float(np.mean(np.broadcast_to(err, x.shape) ** 2) / max(np.var(x), 1e-300))
    if noise > 0.05:
        size = "" if width_err is None else f" ({noise:.0%} of its variance is noise)"
        warnings.warn(f"a measured width is used as an exact column{size}: hosts that differ in width then get a false step.  "
                      "Use fit_tripp or tripp_by_group for a step; width_err=0 says that the width is exact", stacklevel=stacklevel + 1)


def design(groups, z=None, width=None, hinge=True, min_n=12, width_err=None):
    """Nuisance columns: one level per survey, a quadratic in z inside each survey with enough rows, and width.

    hinge adds slope changes at x1 = -1, 0, 1 (a broken alpha), so that a bend in the width relation is not booked to the host.
    It does not cure noise: width enters as if it were exact, its slope is diluted and the rest goes to the host.  A warning
    says so unless width_err (1 sigma, a number or one per row) shows that the noise is below 5 % of the variance of width.
    """
    g, cols = row_labels(groups, len(groups), "survey").astype(str), []
    if z is not None:
        z, = _finite(z=z)
        if len(z) != len(g):
            raise ValueError(f"z has {len(z)} rows, surveys have {len(g)}")
    for u in sorted(set(g)):
        k = g == u
        cols.append(k.astype(float))
        if z is not None and k.sum() > min_n:
            d = np.where(k, z - np.median(z[k]), 0.0)
            cols += [d, d ** 2]
    if width is not None:
        x, = _finite(width=width)
        _noisy_width(x, width_err, 2)
        cols += [x] + ([np.maximum(x + 1, 0), np.maximum(x, 0), np.maximum(x - 1, 0)] if hinge else [])
    return np.column_stack(cols)


def _normalized(X):
    """Scale each design column to unit norm before deciding which directions are estimable."""
    scale = np.sqrt(np.einsum("ij,ij->j", X, X))
    scale[scale == 0] = 1.
    return X / scale, scale


def _scaled_lstsq(X, y, rcond=1e-10):
    Z, scale = _normalized(X)
    c, _, rank, _ = np.linalg.lstsq(Z, y, rcond=rcond)
    return c / (scale if y.ndim == 1 else scale[:, None]), rank


def ols(X, y, w=None):
    X, y = _finite(matrix="X", X=X, y=y)
    if w is not None:
        w, = _finite(w=w)
        if len(w) != len(y) or np.any(w < 0):
            raise ValueError("need one nonnegative weight per row")
        s = np.sqrt(w)
        X, y = X * s[:, None], y * s
    return _scaled_lstsq(X, y)[0]


def sandwich(X, y, cluster):
    """Cluster-robust covariance of the least-squares coefficients, nan with fewer than two clusters or no residual
    degrees of freedom. A column that the others contain has no coefficient of its own:
    pinv then gives a small number for it, not a warning (effect checks this first)."""
    # The columns can be in very different units. Forming X.T @ X squares the condition number
    # and can silently remove an intercept. Sum the row influences of the direct inverse by host.
    X, y = _finite(matrix="X", X=X, y=y)
    hosts, gi = np.unique(host_key(cluster, len(X)), return_inverse=True)
    G = len(hosts)
    Z, scale = _normalized(X)
    if G < 2 or (len(y) <= X.shape[1] and np.linalg.matrix_rank(Z) >= len(y)):
        return np.full((X.shape[1], X.shape[1]), np.nan)
    inv = np.linalg.pinv(Z, rcond=1e-10) / scale[:, None]
    e = y - X @ (inv @ y)
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, gi, inv.T * e[:, None])
    return S.T @ S * G / (G - 1)


def bootstrap_weights(cluster, n, seed=0):
    """(n, rows) weights resampling whole hosts, so two supernovae in one galaxy stay together.  Share one set between
    fits whose difference you want."""
    _, gi = np.unique(host_key(cluster), return_inverse=True)
    G = gi.max() + 1
    return np.random.default_rng(seed).multinomial(G, np.ones(G) / G, size=n)[:, gi].astype(float)


def se(draws, *formula):
    """1.10 x the largest of the bootstrap SD and any formula errors given."""
    d = floats(draws)
    d = d[np.isfinite(d)]
    c = [np.std(d, ddof=1)] if len(d) > 5 else []
    c += [float(f) for f in formula if f is not None and np.isfinite(f)]
    return FACTOR * max(c) if c else np.nan


def _coef(y, x, nuisance, w=None):
    """Coefficient of y on x beside the nuisance columns (Frisch-Waugh); nan when x is a combination of them."""
    w = np.ones(len(y)) if w is None else w
    s = np.sqrt(w)[:, None]
    N, xy = nuisance * s, np.column_stack([x, y]) * s
    r = xy - N @ _scaled_lstsq(N, xy)[0]
    own = r[:, 0] @ r[:, 0]
    return float(r[:, 0] @ r[:, 1] / own) if own > 1e-16 * (xy[:, 0] @ xy[:, 0]) else np.nan


def hosts_carrying(own, cluster):
    """Effective number of hosts that carry a coefficient: about 2 for a step with 2 low-mass hosts among 100.  own is its column with the
    other columns taken out.  Below 10 the bootstrap and the sandwich give errors that are too small."""
    a = np.bincount(np.unique(cluster, return_inverse=True)[1], own * own)
    return float(a.sum() ** 2 / (a ** 2).sum())


def _few_hosts_error(y, x, nuisance, cluster):
    """Textbook error of the coefficient of x (one scatter for all rows) when fewer than 10 hosts carry it, else None.  Resampling cannot
    tell the scatter of a class of 1 to 3 hosts: SYNTHETIC, 1 low-mass host among 100, bootstrap 0.012 for a true error of 0.12."""
    own = x - nuisance @ _scaled_lstsq(nuisance, x)[0]
    X = np.column_stack([x, nuisance])
    free = len(y) - np.linalg.matrix_rank(_normalized(X)[0])
    if free < 1 or hosts_carrying(own, cluster) >= 10:
        return None
    return float(np.sqrt(np.sum((y - X @ ols(X, y)) ** 2) / free / (own @ own)))


def _finite(*, matrix=None, **arrays):
    """Return finite vectors and an optional design matrix. A second response column must never become a predictor."""
    v = {k: floats(a) for k, a in arrays.items()}
    for k, a in v.items():
        if k == matrix:
            if a.ndim == 1:
                v[k] = a[:, None]
            elif a.ndim != 2:
                raise ValueError(f"{k} has shape {a.shape}, need (n,) or (n, p)")
        else:
            v[k] = _vector(k, a)
    n = {len(a) for a in v.values()}
    if len(n) > 1:
        raise ValueError(f"the inputs have different lengths: { {k: len(a) for k, a in v.items()} }")
    for k, a in v.items():
        eiv._refuse(~np.isfinite(a.reshape(len(a), int(np.prod(a.shape[1:])))).all(1), f"have nan or masked values in {k}")
    return tuple(v.values())


def _kinds(x, cluster=None):
    """(expected number of hosts with x = 1, with x = 0) for labels or probabilities; nan for a continuous x."""
    if not len(x) or x.min() < 0 or x.max() > 1:
        return np.nan, np.nan
    p = pd.Series(x).groupby(host_key(cluster) if cluster is not None else np.arange(len(x))).mean()
    return float(p.sum()), float((1 - p).sum())


def effect(y, x, nuisance, cluster=None, n_boot=500, seed=0):
    """Coefficient of y on x (a 0/1 label, a probability, or a continuous host property) beside the nuisance columns.

    Least squares: every nuisance column counts as exact.  With a measured x1 or c among them and hosts that differ in it, a true
    step of 0 came back as -0.011 / -0.035 / -0.058 mag for x1 errors 0.3 / 0.6 / 0.9 (SYNTHETIC, x1 differs by 0.8).  Use fit_tripp
    for that, or give y = residual(...) with its alpha and beta and no such column.  design() warns; hand-made columns cannot be seen.
    Returns dict(value, se, se_boot, se_sandwich, n, n_eff_low, draws, hosts_1, hosts_0, n_lost, reason).  value and se are nan when x
    is a combination of the nuisance columns, e.g. one kind of host in a survey.  hosts_1 / hosts_0: (expected) number of hosts with x =
    1 / 0.  n_lost: draws in which that happened; they are left out of se.  Where fewer than 10 hosts carry the coefficient, se is at
    least the textbook error with one scatter for all rows: resampling so few hosts gives errors that are far too small.
    """
    y, x, nuisance = _finite(matrix="nuisance", y=y, x=x, nuisance=nuisance)
    cluster = np.arange(len(y)) if cluster is None else host_key(cluster, len(y))
    one, zero = _kinds(x, cluster)
    out = dict(value=_coef(y, x, nuisance), se=np.nan, se_boot=np.nan, se_sandwich=np.nan, n=len(y),
               n_eff_low=effective_n(x) if np.isfinite(one) else np.nan, draws=np.full(n_boot, np.nan),
               hosts_1=one, hosts_0=zero, n_lost=0, reason="")
    if not np.isfinite(out["value"]):
        return dict(out, reason="x does not vary beside the nuisance columns (one kind of host?): no coefficient can be measured")
    X = np.column_stack([x, nuisance])
    if len(y) <= X.shape[1] and np.linalg.matrix_rank(_normalized(X)[0]) >= len(y):
        return dict(out, reason="no residual degrees of freedom to estimate the error")
    if len(np.unique(cluster)) == 1:
        return dict(out, se=se([], _few_hosts_error(y, x, nuisance, cluster)),
                    reason="only one host, formula error only. A cluster error cannot be measured")
    d = np.array([_coef(y, x, nuisance, w) for w in bootstrap_weights(cluster, n_boot, seed)])
    s = float(np.sqrt(sandwich(X, y, cluster)[0, 0]))
    ok = d[np.isfinite(d)]
    lost = len(d) - len(ok)
    return dict(out, se=se(d, s, _few_hosts_error(y, x, nuisance, cluster)), se_boot=float(np.std(ok, ddof=1)) if len(ok) > 1 else np.nan,
                se_sandwich=s, draws=d, n_lost=lost,
                reason=f"{lost} of {n_boot} draws hold one kind of host only: few hosts carry this number" if lost else "")


def _rows(y, x, groups, z, width, cluster, width_err):
    y, x = _finite(y=y, x=x)
    cl = np.arange(len(y)) if cluster is None else _grouped_host_key(cluster, len(y))
    g = row_labels(groups, len(y), "survey").astype(str)
    if width is not None:
        _noisy_width(width, width_err, 3)                          # once, for all surveys

    def nuisance(k):
        return design(g[k], None if z is None else floats(z)[k], None if width is None else floats(width)[k], width_err=0)
    return y, x, g, nuisance, cl


def by_group(y, x, groups, z=None, width=None, cluster=None, min_n=20, width_err=None, **kw):
    """The same effect in each survey on its own: look here before the pooled number.  Surveys below min_n rows are left out.

    Least squares.  With width = a measured x1 the result depends on the noise of the survey (see effect; a warning says so):
    take tripp_by_group for a step.  value is nan, with the reason, for a survey with one kind of host."""
    y, x, g, nuisance, cl = _rows(y, x, groups, z, width, cluster, width_err)
    rows = []
    for u in sorted(set(g)):
        k = g == u
        if k.sum() >= min_n:
            r = effect(y[k], x[k], nuisance(k), cl[k], **kw)
            rows.append(dict(group=u, **{a: r[a] for a in ("value", "se", "n", "n_eff_low", "hosts_1", "hosts_0", "reason")}))
    return pd.DataFrame(rows)


def leave_one_out(y, x, groups, z=None, width=None, cluster=None, width_err=None, **kw):
    """The pooled effect with each survey removed in turn.  One survey carrying the answer shows here.  Least squares, with the
    same warning about a measured width as by_group: take tripp_leave_one_out for a step."""
    y, x, g, nuisance, cl = _rows(y, x, groups, z, width, cluster, width_err)
    rows = []
    for u in ["(none)"] + sorted(set(g)):
        k = g != u
        if not k.any():
            continue
        r = effect(y[k], x[k], nuisance(k), cl[k], **kw)
        rows.append(dict(left_out=u, **{a: r[a] for a in ("value", "se", "n", "hosts_1", "hosts_0", "reason")}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Tripp with noisy x1 and c
def _tripp_data(mB, x1, c, cov, mu, p_low, sigma_mu, c_window, groups, x1_window=None):
    """The inputs as eiv.EIVData.  Missing and impossible rows are refused by number, here for all functions."""
    mB, x1, c, mu, L = _finite(mB=mB, x1=x1, c=c, mu=mu, p_low=np.zeros(len(mB)) if p_low is None else p_low)
    n, cov = len(mB), floats(cov)
    if cov.shape not in ((n, 3, 3), (n, 9)):
        raise ValueError(f"cov has shape {cov.shape}, need ({n}, 3, 3): one covariance of (mB, x1, c) per supernova")
    sigma_mu = np.broadcast_to(floats(sigma_mu), (n,))
    eiv._refuse(sigma_mu < 0, "have negative sigma_mu")
    return eiv.EIVData(np.column_stack([mB, x1, c]), cov.reshape(n, 3, 3), None, mu, sigma_mu ** 2, L,
                       trunc=c_window, survey=groups, trunc_x=x1_window)


def fit_tripp(mB, x1, c, cov, mu, p_low=None, sigma_mu=0.0, c_window=None, groups=None, x1_window=None):
    """alpha, beta, host step and intrinsic scatter, with x1 and c treated as noisy.

    cov        (n, 3, 3) covariance of (mB, x1, c) from the light-curve fit.  Not only the diagonal.
    mu         cosmology distance modulus from z_cmb (and z_hel).  mB may have any zero point: only M follows it
    p_low      probability that the host is low mass, 0/1, or a continuous host variable in any unit; None drops the step.  A probability
               enters the means, not a mixture of two classes: with unsure labels and hosts that differ in x1 a real step comes out
               low, and a step of 0 stays 0 (SYNTHETIC, x1 differs by 0.8, true step 0.080: 0.073 +- 0.001 for masses with errors
               of 0.5 dex, 0.069 +- 0.002 with most p between 0.15 and 0.75).  popfit.fit averages over the two classes
    sigma_mu   distance error from peculiar velocities, mag
    c_window   (lo, hi) if the sample WAS cut on this c. Use -np.inf or np.inf for an open end. Rows outside raise ValueError
    x1_window  the same for a cut on x1, e.g. (-3, 3).  Left out, the cut passes for a narrow spread of x1, so that too much of the measured
               spread is called noise and alpha comes out too large.  SYNTHETIC, |x1| < 3, true alpha 0.150, true step 0.030: 0.150, 0.152
               and 0.177 for x1 errors of 0.3, 0.6 and 1.0, the last with a step of 0.039
    groups     survey per row: one magnitude zero point, mean x1 and mean c each, also right for many surveys of 5 to 10 rows.
               Without it an offset between surveys with different host mixes goes into the step, offset x cov(survey, p_low) /
               var(p_low), and no error shows it (0.05 mag with 20 % and 60 % low-mass hosts: a step of 0.060 comes back as 0.080, with
               groups as 0.061 +- 0.001; 100 SYNTHETIC samples of 1,000).  The scatter in brightness, x1 and c is common to all: surveys
               that differ in it by 30 % and in x1 error (0.3 and 0.9) moved the step by 0.003 to 0.005, but not that of tripp_by_group
    Returns a dict: alpha, beta, step, M, sigma_int, delta_x and delta_c (mean x1 and c of low minus high mass, inside a survey), err_*
    of these (formula errors), cov (DataFrame: covariance of all free parameters; dM_, dmu_x_ and dmu_c_<survey> are differences from
    the first survey), zero_points ({survey: M}; M is the first), n, n_low, n_high (sums of p_low and 1 - p_low), converged, at_bound,
    reason.  Bootstrap over hosts for the error you quote (bootstrap_tripp).

    nan means not measurable, and reason says why: the step when all hosts are alike (alpha and beta stay good), everything when
    a parameter stopped at a bound or the likelihood has no proper minimum.  Rows with nan, masked or impossible values raise ValueError with their numbers.

    What the step is.  The fit has ONE colour slope and one Gaussian colour distribution per host class.  The step is a grey brightness
    difference only if both kinds of host share the slope and the dust.  SYNTHETIC, 100 samples of 1,000, true grey step 0: a dust cost
    dmB/dc of 3.9 in low-mass and 2.8 in massive hosts (intrinsic slope 2) returns a step of 0.06 (with a magnitude limit) to 0.09 mag;
    equal costs of 4 with mean dust colours of 0.06 and 0.11 return -0.015; the stated error is 0.011.  popfit.fit has the dust of
    each class in the likelihood.  A magnitude limit alone, with one slope for all, moves the step by less than 0.005 mag.
    The covariances are taken as right.  Errors that are 1.3 times too small lower the step by 0.021 mag where x1 differs by 0.6, and alpha by
    0.025 (SYNTHETIC, 8 samples of 150,000); 1 to 4 % of other types lower it by 0.004 to 0.009 and widen sigma_int from 0.11 to 0.14 to 0.20.
    """
    D = _tripp_data(mB, x1, c, cov, mu, p_low, sigma_mu, c_window, groups, x1_window)
    f = eiv.fit(D)
    if f["failed"]:
        raise RuntimeError("fit_tripp: " + f["reason"])
    names, C = eiv.covariance(f["theta"], D)
    p, names = f["params"], ["step" if a == "gamma" else a for a in names]
    C = pd.DataFrame(C, index=names, columns=names)
    e = dict(zip(names, map(float, np.sqrt(np.diag(C)))))
    o = {"alpha": p["alpha"], "beta": p["beta"], "step": p["gamma"], "M": p["M"], "sigma_int": f["sigma_int"],
         "delta_x": p["delta_x"], "delta_c": p["delta_c"]}
    o.update({"err_" + a: e[a] for a in ("alpha", "beta", "step", "M", "delta_x", "delta_c")})
    reason = ["step: " + f["cannot"]["gamma"]] if "gamma" in f["cannot"] and p_low is not None else []
    issue = eiv._fit_issue(f)
    if issue or not np.isfinite(e["alpha"]):
        reason.append(issue or "the likelihood has no proper minimum where the fit stopped")
        o = dict.fromkeys(o, np.nan)
        C[:] = np.nan
        warnings.warn("fit_tripp: " + reason[-1], stacklevel=2)
    if p_low is None:
        o["step"] = 0.0
    low, high = _kinds(D.L) if p_low is not None else (np.nan, np.nan)
    o.update(nll=f["nll"], at_bound=f["at_bound"], converged=bool(not issue and np.isfinite(e["alpha"])),
             optimizer_success=f["converged"], n=D.n, n_low=low, n_high=high, cov=C,
             zero_points={u: o["M"] + (p["dM_" + u] if k else 0.0) for k, u in enumerate(D.surveys)}, reason="; ".join(reason),
             _theta=f["theta"], _data=D)
    return o


def bootstrap_tripp(fit, cluster, n_boot=100, seed=0):
    """Host-cluster bootstrap of fit_tripp.  Returns {name: 1.10 x max(bootstrap, formula)} for alpha, beta, step, delta_x, delta_c,
    and n_draws, n_lost (draws that failed, stopped at a bound or held one kind of host; they are left out, with a warning above 5 %).
    nan where fit_tripp has nan or all requested draws failed. With n_boot=0 the error is formula-only.
    A cluster bootstrap requires at least two different hosts."""
    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, bool) or n_boot < 0:
        raise ValueError("n_boot must be a non-negative integer")
    D, rng = fit["_data"], np.random.default_rng(seed)
    hosts, gi = np.unique(host_key(cluster, D.n), return_inverse=True)
    if n_boot and len(hosts) < 2:
        raise ValueError("a cluster bootstrap requires at least two different hosts")
    names = {"alpha": "alpha", "beta": "beta", "step": "gamma", "delta_x": "delta_x", "delta_c": "delta_c"}
    dead = {a for a in names if not np.isfinite(fit["err_" + a])}
    out, lost = {a: [] for a in names}, 0
    n_draws = n_boot if len(dead) < len(names) else 0
    if n_draws:
        # Group once, preserving the input order within a host. Scanning all
        # rows for each host takes quadratic time when most hosts occur once.
        order = np.argsort(gi, kind="stable")
        counts = np.bincount(gi)
        starts = np.cumsum(counts) - counts
    for _ in range(n_draws):
        draw = rng.integers(0, len(hosts), len(hosts))
        sizes = counts[draw]
        # Shift each block of output positions to its host's block in order.
        offsets = starts[draw] - (np.cumsum(sizes) - sizes)
        idx = order[np.arange(sizes.sum()) + np.repeat(offsets, sizes)]
        r = eiv.fit(D.subset(idx), starts=[fit["_theta"]])
        bad = eiv._fit_issue(r) or any(names[a] in r["cannot"] for a in names if a not in dead)
        lost += bool(bad)
        if not bad:
            for a, k in names.items():
                out[a].append(r["params"][k])
    if lost > 0.05 * n_boot:
        warnings.warn(f"bootstrap_tripp: {lost} of {n_boot} draws gave no fit and are left out: few hosts carry the result", stacklevel=2)
    return dict({a: np.nan if a in dead or (n_draws and lost == n_draws) else se(out[a], fit["err_" + a]) for a in names},
                n_draws=n_draws, n_lost=lost)


def _tripp_row(D, cl, n_boot, seed, k):
    """One line of the two tables below, for the rows k of D.  A survey that cannot be fitted is a line of nan with the reason; what
    fit_tripp and bootstrap_tripp would warn of stands in the line too, not on the screen once per survey."""
    keys, out = ("alpha", "beta", "delta_x", "delta_c"), dict(value=np.nan, se=np.nan, n=int(k.sum()))
    if n_boot and len(np.unique(cl[k])) < 2:
        return dict(out, reason="a cluster bootstrap requires at least two different hosts")
    q = [getattr(D, a)[k] for a in ("Sig", "mu", "L", "vpec")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            f = fit_tripp(*D.y[k].T, q[0][:, 0], *q[1:3], np.sqrt(q[3]), D.trunc, np.array(D.surveys)[D.sv[k]] if D.surveys else None, D.trunc_x)
        except RuntimeError as err:
            return dict(out, reason=str(err))
        e = bootstrap_tripp(f, cl[k], n_boot, seed)
    few = f"{e['n_lost']} of {n_boot} draws gave no fit: few hosts carry this number" if e["n_lost"] > 0.05 * n_boot else ""
    out.update(value=f["step"], se=e["step"], n_low=f["n_low"], n_high=f["n_high"])
    for a in keys:
        out.update({a: f[a], "se_" + a: e[a]})
    return dict(out, sigma_int=f["sigma_int"], n_lost=e["n_lost"], reason="; ".join(filter(None, (f["reason"], few))))


def tripp_by_group(mB, x1, c, cov, mu, p_low, groups, cluster=None, sigma_mu=0.0, c_window=None, n_boot=100, seed=0, min_n=20,
                  x1_window=None):
    """The step of fit_tripp in each survey on its own: look here before the pooled number.  The noise of x1 and c is in the fit, so
    surveys of different depth can be compared.  Columns group, value (the step), se (bootstrap_tripp over cluster), n, n_low, n_high,
    alpha, beta, delta_x, delta_c with se_*, sigma_int, n_lost, reason.  A survey below min_n rows is a line of nan."""
    D = _tripp_data(mB, x1, c, cov, mu, p_low, sigma_mu, c_window, None, x1_window)
    g = row_labels(groups, D.n, "survey").astype(str)
    cl, rows = np.arange(D.n) if cluster is None else _grouped_host_key(cluster, D.n), []
    for u in sorted(set(g)):
        k = g == u
        few = dict(value=np.nan, se=np.nan, n=int(k.sum()), reason=f"fewer than {min_n} rows")
        rows.append(dict(group=u, **(few if k.sum() < min_n else _tripp_row(D, cl, n_boot, seed, k))))
    return pd.DataFrame(rows)


def tripp_leave_one_out(mB, x1, c, cov, mu, p_low, groups, cluster=None, sigma_mu=0.0, c_window=None, n_boot=100, seed=0, x1_window=None):
    """The pooled step of fit_tripp(groups=...), one zero point and one mean x1 and c per survey, with each survey removed in turn.  First line: all.
    Columns as tripp_by_group.  One survey carrying the answer shows here."""
    D = _tripp_data(mB, x1, c, cov, mu, p_low, sigma_mu, c_window, groups, x1_window)
    g, cl = np.array(D.surveys)[D.sv], np.arange(D.n) if cluster is None else _grouped_host_key(cluster, D.n)
    left = [u for u in ("(none)",) + D.surveys if (g != u).any()]
    return pd.DataFrame([dict(left_out=u, **_tripp_row(D, cl, n_boot, seed, g != u)) for u in left])


def residual(mB, x1, c, mu, alpha, beta, M=0.0):
    """Standardised residual.  Quote (alpha, beta) beside any number made from it."""
    args = dict(mB=mB, x1=x1, c=c, mu=mu, alpha=alpha, beta=beta, M=M)
    mB, x1, c, mu, alpha, beta, M = (_vector(k, floats(a), scalar=True) for k, a in args.items())
    return mB - mu + alpha * x1 - beta * c - M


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

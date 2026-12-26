"""Does a new host term or correction really help?  Held-out comparison of two standardisation models.

    gain = RMSE(A) - RMSE(B) on supernovae the fits never saw.  Positive: model B predicts better.  Units are those of y
    (pass y in mmag to read mmag).  dMSE = MSE(B) - MSE(A) has the opposite sign.

What is done, and why:
  * folds never split a host galaxy (samples.host_folds); two supernovae in one galaxy are not two independent tests.
  * both models are refitted in every fold on the training rows only, nuisance columns included.  Anything estimated from
    the data (alpha, beta, sigma_int, a threshold, a clipping rule) must be inside the fold, or the held-out score leaks.
  * the error is a PAIRED bootstrap over hosts WITH refitting: each draw resamples hosts (within each survey when strata
    is given), keeps the fold partition, refits both models on the reweighted training rows and rescores.  Holding the
    predictions fixed and resampling only the scores ('se_fixed') came out 30-50 % too small on real samples.  The quoted
    se is 1.10 x the bootstrap SD (standardize.se).
  * per-survey rows come from the same pooled fits, scored on that survey's held-out rows; look at them before the
    pooled number.
  * null test: the new columns of B are shuffled among hosts (within strata), everything else unchanged.  It calibrates
    ONE pre-chosen variable.  It does not correct for having tried many variables and kept the best one.

What a gain means when width or colour is noisy (read before writing "the host changes the brightness"):
  * where hosts differ in width or colour and x1 is noisy, the host label also tells what the true x1 probably is, so a model with
    the label predicts mB better although the brightness at fixed width does not depend on the host.  The gain of cv_gain and
    of leave_one_group_out, and gain_total of cv_eiv, mix this with a real brightness term.  A step that makes the class with the wider
    supernovae fainter cancels it, so that a real step can show no gain at all.
  * the test of brightness alone is gain_brightness of cv_eiv: the host shapes the mean width and colour in BOTH models, and the step is fixed to
    0 in one and free in the other (eiv.lr_test is the same question on the full sample).
  * SYNTHETIC, 36 samples of 1,000, mean x1 differs by 0.8, x1 errors 0.3 / 0.6 / 0.9.  True step 0: cv_gain and gain_total 0.05 / 1.0 /
    2.7 mmag, gain_brightness -0.07 / -0.09 / -0.09.  True step 0.06 mag: 1.8 / 0.3 / -0.1 against 2.4 / 1.7 / 1.0.  In 400 samples of 500
    without a step eiv.lr_test gave p < 0.05 in 4.5 %.

Errors in variables and intrinsic scatter (read before choosing a score):
  * the least-squares prediction of y from NOISY width and colour is the attenuated regression, not the physical slope.
    A model fitted with errors in variables (standardize.fit_tripp) therefore has a LARGER held-out RMSE of y - (M - alpha
    x1 + beta c) than least squares even when it is the correct physical model.  Do not compare an EIV fit with a least-
    squares fit by that RMSE.
  * the consistent score for an EIV fit is its own predictive distribution of the held-out brightness GIVEN the measured
    width and colour (cv_eiv): the conditional mean E[mB | x1_obs, c_obs] shrinks the noisy x1, c towards their host-
    dependent population means, and the conditional variance carries sigma_int, the measurement covariance and the
    latent spread.  A cut on c or x1 (c_window, x1_window) leaves this conditional density unchanged.  Score it by RMSE of the conditional
    residual and by the log predictive density (lpd, nats per supernova; positive gain: B better).
  * with per-object errors and a fitted sigma_int (cv_gain(err=...)), each training fit is weighted least squares with
    sigma_int profiled by maximum likelihood; the lpd then rewards a model that explains scatter, the unweighted RMSE does
    not weight by precision.  Report both; they can disagree when the gain sits in low-precision objects.
  * information criteria (information) use the full-sample likelihood: AIC / BIC / likelihood ratio assume independent
    rows (rows in one host are not), Gaussian residuals (outliers inflate the ratio) and, for the chi-square p value,
    nested models.  Treat them as a summary beside the held-out gain, never instead of it.

Checked (tests/test_compare.py, docs/VALIDATION.md):
  * SYNTHETIC coverage, 150 replicates of 1,200 (tanh host effect, Student-t noise, shared host offsets): gain 8.08
    against expected truth 8.35 mmag (bias -0.27 +- 0.10), SD 1.28, mean se 1.51, coverage 75 % / 98 % for 1 / 1.96 se.
    Zero-gain worlds: bias +0.002 and -0.013 mmag, but se is about twice the true scatter (0.22 against 0.11): the
    error is conservative when there is nothing to find.
  * cv_eiv, 40 SYNTHETIC replicates of 800 (step 0.06 mag, exponential colour tail): gain_brightness 2.47 against truth
    2.66 mmag, se_refit 0.92 against SD 0.77, coverage 70 % / 95 %; gain_total 1.72 against 1.88, 0.83 against 0.69, 80 % / 97 %.  The EIV
    conditional prediction scored 121.2 mmag held out, the same as least squares; the plain residual with the EIV alpha, beta
    scored 127.1 even in-sample.
"""
from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import eiv
from .samples import _grouped_host_key, floats, host_folds, host_key, row_labels
from .standardize import FACTOR, _finite, _normalized, _scaled_lstsq, se as _se


# ------------------------------------------------------------------ resampling
def _host_strata(host, strata):
    """Rows by host and survey, and sets of hosts with identical survey membership."""
    st = np.zeros(len(host), int) if strata is None else row_labels(strata, len(host), "stratum").astype(str)
    rows, blocks = {}, {}
    for i, (h, s) in enumerate(zip(host, st)):
        rows.setdefault(h, {}).setdefault(s, []).append(i)
    for h, by_survey in rows.items():
        blocks.setdefault(tuple(sorted(by_survey)), []).append(h)
    return rows, [blocks[k] for k in sorted(blocks)]


def host_weights(host, n, seed=0, strata=None):
    """(n, rows) bootstrap multiplicities resampling whole hosts; with strata, within each stratum (survey), so every
    survey keeps its number of hosts. A host spanning surveys is resampled among hosts in the same set of surveys."""
    hosts, gi = np.unique(host_key(host), return_inverse=True)
    blocks = [range(len(hosts))] if strata is None else _host_strata(gi, strata)[1]
    if n and not any(len(block) > 1 for block in blocks):
        raise ValueError("host bootstrap needs at least one stratum with two different hosts")
    rng, W = np.random.default_rng(seed), np.zeros((n, len(hosts)))
    for block in blocks:
        m = sorted(block)
        W[:, m] = rng.multinomial(len(m), np.ones(len(m)) / len(m), size=n)
    return W[:, gi]


def _cols(v, n, name="columns"):
    v = np.zeros((n, 0)) if v is None else _finite(matrix=name, **{name: v})[0]
    if len(v) != n:
        raise ValueError(f"{name} has {len(v)} rows, y has {n}")
    return v


def shuffle_among_hosts(v, host, seed=0, strata=None):
    """Reassign v between hosts with the same survey membership. In each survey, the k-th supernova takes the
    k-th row of the donor host in that survey (its last one if the donor has fewer)."""
    if np.ma.is_masked(v) or pd.isna(np.asarray(v)).any():
        raise ValueError("cannot shuffle missing or masked values among hosts")
    v = np.asarray(v)
    rows, blocks = _host_strata(host_key(host, len(v)), strata)
    rng, out = np.random.default_rng(seed), v.copy()
    for block in blocks:
        for a, b in zip(block, rng.permutation(block)):
            for s, ra in rows[a].items():
                rb = rows[b][s]
                for j, i in enumerate(ra):
                    out[i] = v[rb[min(j, len(rb) - 1)]]
    return out


# ------------------------------------------------------------------ fits
def _lstsq(X, Y, w):
    s = np.sqrt(w)[:, None]
    return _scaled_lstsq(X * s, Y * s if Y.ndim == 2 else Y * s[:, 0], rcond=None)


def _support(X, w, min_support):
    return (w[:, None] * (X != 0)).sum(0) >= min_support


def _rank(X):
    return np.linalg.matrix_rank(_normalized(X)[0]) if X.size else 0


def _exact(y, residual):
    """Does the fitted model reproduce the data to working precision?"""
    return np.linalg.norm(residual) <= np.finfo(float).eps * len(y) * np.linalg.norm(y)


def _own(B, H, w):
    """Which columns of H are not combinations of the shared columns B on these rows.  The others have no coefficient of their own."""
    s = np.sqrt(w)[:, None]
    R = H * s - (B * s) @ _lstsq(B, H, w)[0]
    return (R ** 2).sum(0) > 1e-18 * ((H * s) ** 2).sum(0)


class _UnboundedGaussian(ValueError):
    """A zero-error subset can be fitted exactly at zero intrinsic scatter."""


def fit_sigma_int(y, X, err, w=None, bounds=None):
    """Weighted least squares with an intrinsic scatter profiled by maximum likelihood.

    Var(y_i) = err_i^2 + sigma_int^2.  Returns (coef, sigma_int, lnL).  w are row multiplicities (bootstrap), not
    precisions. sigma_int is in the units of y. For unequal errors, compare peaks bracketed on a logarithmic variance
    grid and both endpoints, including zero for positive measurement errors. bounds=(lo, hi) restricts sigma_int
    in the units of y. A fit that stops at a supplied hi gives a warning.
    """
    y, X = _finite(matrix="X", y=y, X=X)
    return _profile_sigma(y, X, _errors(err, len(y)), _weights(w, len(y)), bounds)


def _profile_sigma(y, X, err, w, bounds=None):
    given = bounds is not None
    if given and not (len(bounds) == 2 and 0 <= bounds[0] < bounds[1] < np.inf):
        raise ValueError("bounds must be two finite limits with 0 <= lo < hi")
    if err is None:
        err = np.zeros(len(y))
    keep = w > 0
    if not keep.all():
        y, X, err, w = y[keep], X[keep], err[keep], w[keep]
    e2 = err ** 2
    c = _lstsq(X, y, w)[0]
    resid = y - X @ c
    rms2 = (w @ (resid * resid)) / w.sum()
    # At variance t the weighted residual sum of squares is at most sum(w)*rms2/t.
    # Thus above max(2*rms2, max(e2)) the negative log likelihood increases.
    lo, hi = np.square(bounds) if given else (0., max(2*rms2, e2.max()))
    exact = e2 == 0
    if lo == 0 and exact.any():
        ye, Xe = y[exact], X[exact]
        re = resid if exact.all() else ye - Xe @ _lstsq(Xe, ye, w[exact])[0]
        if _exact(ye, re):
            raise _UnboundedGaussian("Gaussian likelihood unbounded: zero-error observations fit exactly")
        # Below this variance the exact rows alone force the negative log likelihood to decrease.
        lo = min(hi, (w[exact] @ (re * re)) / w.sum())

    if e2.min() == e2.max():
        t = np.clip(rms2 - e2[0], lo, hi)
        v = e2[0] + t
        nll = .5 * w.sum() * (rms2 / v + np.log(2 * np.pi * v))
    else:
        # The profile may have separate maxima at the scales of distinct error populations.
        # At the least-squares optimum the derivative needs no derivative of the coefficients.
        @cache
        def profile(t):
            v = e2 + t
            c = _lstsq(X, y, w / v)[0]
            q = (y - X @ c)**2 / v
            return (w / v) @ (1 - q), .5 * (w @ (q + np.log(2 * np.pi * v))), c

        start = min(hi, max(lo, e2.min() / 4))
        steps = int(np.ceil(np.log2(hi / start)))
        grid = np.unique(np.r_[lo, np.geomspace(start, hi, steps + 1)])
        scores = [profile(t)[0] for t in grid]
        candidates = [lo, hi]
        for a, b, sa, sb in zip(grid, grid[1:], scores, scores[1:]):
            if sa <= 0 <= sb:
                candidates.append(optimize.brentq(lambda t: profile(t)[0], a, b, xtol=np.finfo(float).tiny, rtol=1e-8))
        t = min(candidates, key=lambda t: profile(t)[1])
        _, nll, c = profile(t)
    if given and t >= .998 * hi:
        warnings.warn(f"fit_sigma_int: sigma_int stopped at the upper bound {bounds[1]:g}: bounds are in the units of y", stacklevel=3)
    return c, float(np.sqrt(t)), -float(nll)


def _models(base, a, b, n):
    return _cols(base, n, "base"), _cols(a, n, "a"), _cols(b, n, "b")


def _whole(folds, n, host=None):
    folds = row_labels(folds, n, "fold")
    if len(np.unique(folds)) < 2:
        raise ValueError("cross-validation needs at least two folds")
    if host is not None and pd.Series(folds).groupby(host).nunique().max() > 1:
        raise ValueError("a host is split between folds: pass one fold per row, made from the host ids (samples.host_folds)")
    return folds


def _errors(err, n):
    if err is None:
        return None
    e, = _finite(err=np.broadcast_to(floats(err), (n,)))
    eiv._refuse(e < 0, "have a negative measurement error")
    return e


def _weights(w, n):
    if w is None:
        return np.ones(n)
    w = floats(w)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0) or not w.any():
        raise ValueError("need finite nonnegative weights and at least one row with positive weight")
    return w


def _sd(draws):
    d = draws[np.isfinite(draws)]
    return float(np.std(d, ddof=1)) if len(d) > 1 else np.nan


def _fold_scores(y, B, A, Bn, tr, te, w, min_support, err):
    """Held-out residuals of A and B for one fold and one weight vector.  Returns (eA, eB, vA, vB, shared columns dropped for lack of
    support, host columns dropped because the shared ones contain them)."""
    wt = w[tr]
    good = _support(B[tr], wt, min_support)
    if err is None:
        # Frisch-Waugh: partial the shared columns out of y and every host column once, then two small fits.
        Y = np.column_stack([y, A, Bn])
        coef, _ = _lstsq(B[tr][:, good], Y[tr], wt)
        rtr, rte = Y[tr] - B[tr][:, good] @ coef, Y[te] - B[te][:, good] @ coef
        own = (wt[:, None] * rtr ** 2).sum(0) > 1e-18 * (wt[:, None] * Y[tr] ** 2).sum(0)      # as _own: rounding noise is no column
        out = []
        for ix in (np.arange(1, 1 + A.shape[1]), np.arange(1 + A.shape[1], Y.shape[1])):
            ix = ix[own[ix]]
            if len(ix):
                th, _ = _lstsq(rtr[:, ix], rtr[:, 0], wt)
                out.append(rte[:, 0] - rte[:, ix] @ th)
            else:
                out.append(rte[:, 0])
        return out[0], out[1], None, None, int((~good).sum()), int((~own[1:]).sum())
    res, lost = [], 0
    for H in (A, Bn):
        own = _own(B[tr][:, good], H[tr], wt)
        lost += int((~own).sum())
        X = np.column_stack([B[:, good], H[:, own]])
        c, s, _ = _profile_sigma(y[tr], X[tr], err[tr], wt)
        res.append((y[te] - X[te] @ c, err[te] ** 2 + s * s))
    return res[0][0], res[1][0], res[0][1], res[1][1], int((~good).sum()), lost


def cv_residuals(y, base, a, b, folds, w=None, min_support=5, err=None):
    """Held-out residuals of models A and B for every row (each predicted by fits on the other folds).

    Returns dict(eA, eB, vA, vB) where v are predictive variances (only with err)."""
    y, = _finite(y=y)
    n = len(y)
    B, A, Bn = _models(base, a, b, n)
    err = _errors(err, n)
    w = _weights(w, n)
    eA, eB, vA, vB = (np.full(n, np.nan) for _ in range(4))
    folds = _whole(folds, n)
    for f in np.unique(folds):
        te = folds == f
        if not w[~te].any():
            raise ValueError("no training rows with positive weight for a fold")
        r = _fold_scores(y, B, A, Bn, ~te, te, w, min_support, err)
        eA[te], eB[te] = r[0], r[1]
        if err is not None:
            vA[te], vB[te] = r[2], r[3]
    return dict(eA=eA, eB=eB, vA=vA, vB=vB)


def _lpd(e, v):
    # At zero variance the predictive measure has no Gaussian density. Do not invent a noise floor.
    v = np.where(v > 0, v, np.nan)
    return -0.5 * (e * e / v + np.log(2 * np.pi * v))


def _summ(w, eA, eB, vA=None, vB=None):
    sw = w.sum(axis=-1)
    sw = np.where(sw > 0, sw, np.nan)                # a draw may hold no host from this survey
    ra = np.sqrt((w * eA ** 2).sum(-1) / sw)
    rb = np.sqrt((w * eB ** 2).sum(-1) / sw)
    o = dict(rmse_a=ra, rmse_b=rb, gain=ra - rb, dmse=rb ** 2 - ra ** 2)
    if vA is not None:
        delta = _lpd(eB, vB) - _lpd(eA, vA)
        o["lpd_gain"] = (w * np.where(w > 0, delta, 0.)).sum(-1) / sw
    return o


def cv_gain(y, base, a, b, host, groups=None, folds=None, n_folds=10, fold_seed=0, n_boot=200, seed=0, weights=None,
            strata="groups", min_support=5, err=None, n_null=0, shuffle=None, null_seed=1):
    """Cross-validated reduction of the Hubble-diagram scatter by model B over model A.

    With a NOISY width or colour in base (or inside y) the gain mixes two things: the host term in the brightness, and what the host tells
    about the true width and colour.  It can be positive without a brightness term and zero with one: see the module header, and use
    cv_eiv to ask about brightness.
    y        (n,) the score to predict: e.g. 1000 (mB - mu - beta c) with a FIXED beta (mmag), or mu_obs - mu(z).
             If alpha or beta are to be fitted, put x1 and c (or the hinge columns) in base, so they are refitted per fold.
    base     (n, p) columns both models share: survey levels, redshift terms, width (standardize.design builds them).
    a, b     (n,) or (n, k) host columns of model A and model B; a may be None (no host term).  b may contain a's
             columns too (A nested in B).
    host     host id per row: folds and draws keep a host's supernovae together.
    groups   survey per row: per-group rows; with strata="groups" hosts are resampled within each survey.
    folds    fold label per row (default samples.host_folds(host, n_folds, fold_seed)).
    weights  (n_boot, n) precomputed draws, one weight per host repeated on each of its rows; else host_weights.
    min_support  a shared column with fewer non-zero training rows (counting bootstrap copies) is dropped in that fit.
    err      per-row measurement error of y (same units): fits become weighted with sigma_int profiled in every
             fold and draw, and the log predictive density gain is added.  The unit does not matter (mag and mmag agree).
             Slower (about 20 fits per fold and draw).
    n_null   number of null shuffles of b's new columns (shuffle: their indices; default the columns of b that are not
             also in a).
    Returns dict(table, null, draws, settings).  table: one row 'pooled' plus one per group, columns n, n_host, rmse_a,
    rmse_b, gain, se, se_fixed, sd_boot, dmse, dmse_se, n_lost (draws with no training rows, an unbounded likelihood
    or no hosts of that group). With err, lpd_gain and lpd_se are nan for zero predictive variance (lpd_reason).
    n_lpd_lost also counts draws with an undefined log score. bootstrap_reason explains errors omitted
    when weights never vary for a group. null: observed gain against the shuffled
    gains (mean, sd, p = (1 + #null >= observed) / (1 + n_null)).
    """
    y, = _finite(y=y)
    n = len(y)
    host = host_key(host, n)
    err = _errors(err, n)
    B, A, Bn = _models(base, a, b, n)
    g = np.full(n, "all") if groups is None else row_labels(groups, n, "survey").astype(str)
    folds = _whole(host_folds(host, n_folds, fold_seed) if folds is None else folds, n, host)
    sv = g if isinstance(strata, str) and strata == "groups" else strata
    if weights is None:
        W = host_weights(host, n_boot, seed, sv)
    else:
        W = floats(weights)
        if W.ndim != 2 or W.shape[1] != n or not np.isfinite(W).all() or np.any(W < 0):
            raise ValueError(f"weights must be nonnegative and finite, with shape (n_boot, {n})")
        _, first, gi = np.unique(host, return_index=True, return_inverse=True)
        if len(first) < n and not np.array_equal(W, W[:, first[gi]]):
            raise ValueError("weights split a host: repeat its weight on all its rows")
    Wall = np.vstack([np.ones(n), W])
    EA, EB = np.zeros((len(Wall), n)), np.zeros((len(Wall), n))
    VA, VB = (np.zeros((len(Wall), n)), np.zeros((len(Wall), n))) if err is not None else (None, None)
    dropped = same = 0
    lost = np.zeros(len(Wall), bool)
    for f in np.unique(folds):
        te = folds == f
        for j, w in enumerate(Wall):
            if not w[~te].any():
                lost[j] = True
                continue
            try:
                r = _fold_scores(y, B, A, Bn, ~te, te, w, min_support, err)
            except _UnboundedGaussian:
                if j == 0:
                    raise
                lost[j] = True
                continue
            EA[j, te], EB[j, te] = r[0], r[1]
            if err is not None:
                VA[j, te], VB[j, te] = r[2], r[3]
            dropped += r[4] > 0
            same += r[5] > 0
    EA[lost] = EB[lost] = np.nan
    if err is not None:
        VA[lost] = VB[lost] = np.nan
    rows = []
    for name, m in [("pooled", np.ones(n, bool))] + [(u, g == u) for u in sorted(set(g))] * (groups is not None):
        s = _summ(Wall[:, m], EA[:, m], EB[:, m], None if VA is None else VA[:, m], None if VB is None else VB[:, m])
        fx = _summ(W[:, m], EA[0, m][None], EB[0, m][None], None if VA is None else VA[0, m][None], None if VB is None else VB[0, m][None])
        row = dict(group=name, n=int(m.sum()), n_host=int(len(np.unique(host[m]))), rmse_a=float(s["rmse_a"][0]),
                   rmse_b=float(s["rmse_b"][0]), gain=float(s["gain"][0]), se=_se(s["gain"][1:]),
                   se_fixed=FACTOR * _sd(fx["gain"]), sd_boot=_sd(s["gain"][1:]), n_lost=int(np.isnan(s["gain"][1:]).sum()),
                   dmse=float(s["dmse"][0]), dmse_se=_se(s["dmse"][1:]))
        if err is not None:
            lpd, draws = s["lpd_gain"][0], s["lpd_gain"][1:]
            row.update(lpd_gain=float(lpd), lpd_se=_se(draws) if np.isfinite(lpd) else np.nan,
                       lpd_reason="" if np.isfinite(lpd) else "zero predictive variance on held-out rows",
                       n_lpd_lost=int((~np.isfinite(draws)).sum()))
        row["bootstrap_reason"] = ""
        if len(W) > 1 and not np.any(np.ptp(W[:, m], axis=0)):
            row["bootstrap_reason"] = "host weights never change in this group"
            for key in ("se", "se_fixed", "sd_boot", "dmse_se", "lpd_se"):
                if key in row:
                    row[key] = np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    null = None
    if n_null:
        if shuffle is None:
            shuffle = [j for j in range(Bn.shape[1]) if not any(np.array_equal(Bn[:, j], A[:, k]) for k in range(A.shape[1]))]
        nulls = []
        for k in range(n_null):
            Bs = Bn.copy()
            Bs[:, shuffle] = shuffle_among_hosts(Bn[:, shuffle], host, null_seed + k, sv)
            r = cv_residuals(y, B, A, Bs, folds, None, min_support, err)
            nulls.append(np.sqrt(np.mean(r["eA"] ** 2)) - np.sqrt(np.mean(r["eB"] ** 2)))
        nulls = np.array(nulls)
        obs = table.gain.iloc[0]
        null = dict(observed=obs, mean=float(nulls.mean()), sd=float(nulls.std(ddof=1)) if n_null > 1 else np.nan,
                    p=float((1 + np.sum(nulls >= obs)) / (1 + n_null)), n_null=n_null, columns=list(shuffle), gains=nulls)
    settings = dict(n=n, n_folds=int(len(np.unique(folds))), n_boot=len(W), seed=seed, strata=None if sv is None else "given",
                    min_support=min_support, fits_with_dropped_columns=int(dropped), fits_with_contained_host_columns=int(same),
                    weighted=err is not None,
                    sign="gain = RMSE(A) - RMSE(B) > 0 favours B; dmse = MSE(B) - MSE(A) < 0 favours B")
    return dict(table=table, null=null, draws=dict(gain=_summ(Wall, EA, EB)["gain"][1:]), settings=settings,
                residuals=dict(eA=EA[0], eB=EB[0], folds=folds))


# ------------------------------------------------------------------ leave one survey out
def leave_one_group_out(y, base, a, b, groups, host, n_folds=5, fold_seed=0, n_boot=200, seed=0, min_support=5):
    """Transfer test: the host coefficients of A and B are fitted on other surveys, excluding every host in the left-out
    survey, and FROZEN. Only the shared columns (level, redshift, width) are refitted by host-fold cross-validation
    inside the left-out survey. n_train counts the outer training rows after removing overlapping hosts.

    Columns of base that are zero outside the left-out survey get no training support and are dropped from the outer fit
    automatically.  Returns a DataFrame per left-out group: n, rmse_a, rmse_b, gain, se, and gain_inside (the same
    comparison with the host coefficients refitted inside that survey, by ordinary cross-validation): a transfer gain far
    below gain_inside means the coefficient does not carry over.  b_coef_out / b_coef_in: first column of b.  gain is nan when the other
    surveys cannot give the coefficient (one kind of host). Groups with fewer than n_folds hosts
    stay in the table with a reason. n_lost and n_inside_lost count unusable draws for each gain.

    With a noisy width or colour in base the coefficients depend on the noise of each survey, and the gain mixes a brightness term with
    what the host tells about the true width (module header): the same physics then fails to transfer between a shallow and a deep
    survey.  standardize.tripp_by_group compares the step itself.
    """
    y, = _finite(y=y)
    n = len(y)
    B, A, Bn = _models(base, a, b, n)
    g, host = row_labels(groups, n, "survey").astype(str), _grouped_host_key(host, n)
    if n_folds < 2:
        raise ValueError("cross-validation needs at least two folds")
    W = np.vstack([np.ones(n), host_weights(host, n_boot, seed, g)])
    rows = []
    for u in sorted(set(g)):
        s = g == u
        train = ~np.isin(host, host[s])
        size = dict(left_out=u, n=int(s.sum()), n_train=int(train.sum()), n_host=len(np.unique(host[s])))
        if size["n_host"] < n_folds:
            rows.append(dict(**size, rmse_a=np.nan, rmse_b=np.nan, gain=np.nan, se=np.nan, gain_inside=np.nan, se_inside=np.nan,
                             b_coef_out=np.nan, b_coef_in=np.nan, n_draws=0, n_lost=0, n_inside_lost=0,
                             reason=f"fewer than {n_folds} hosts in the test survey"))
            continue
        inner = host_folds(host[s], n_folds, fold_seed)
        Bs = B[s][:, np.any(B[s] != 0, axis=0)]
        gains, ins, coefs = [], [], []
        for j, w in enumerate(W):
            ws = w[s]
            if len(np.unique(inner[ws > 0])) < 2:
                gains.append(np.nan)
                ins.append(np.nan)
                continue
            th, wt = [], w[train]
            base_out = B[train][:, _support(B[train], wt, min_support)]
            for H in (A, Bn):
                if not wt.any():
                    th.append(np.full(H.shape[1], np.nan))
                    continue
                X = np.column_stack([base_out, H[train]])
                c, rank = _lstsq(X, y[train], wt)
                own = _own(base_out, H[train], wt)
                if H.shape[1] > 1 and rank < _rank(base_out * np.sqrt(wt)[:, None]) + H.shape[1]:
                    own[:] = False   # the host columns constrain only a combination, not each coefficient
                th.append(np.where(own, c[-H.shape[1]:], np.nan) if H.shape[1] else np.zeros(0))
            rA, rB = y[s] - A[s] @ th[0], y[s] - Bn[s] @ th[1]
            r, q = (cv_residuals(v, Bs, None, None, inner, ws, min_support)["eA"] if np.isfinite(v).all() else v for v in (rA, rB))
            gains.append(np.sqrt(np.sum(ws * r ** 2) / ws.sum()) - np.sqrt(np.sum(ws * q ** 2) / ws.sum()))
            o = cv_residuals(y[s], Bs, A[s], Bn[s], inner, ws, min_support)
            ins.append(np.sqrt(np.sum(ws * o["eA"] ** 2) / ws.sum()) - np.sqrt(np.sum(ws * o["eB"] ** 2) / ws.sum()))
            if j == 0:
                rmse = (np.sqrt(np.mean(r ** 2)), np.sqrt(np.mean(q ** 2)))
                X = np.column_stack([Bs, Bn[s]])
                cin, _ = _lstsq(X, y[s], np.ones(s.sum()))
                inside = Bn.shape[1] and _own(np.column_stack([Bs, Bn[s, 1:]]), Bn[s, :1], np.ones(s.sum()))[0]
                coefs = (float(th[1][0]) if len(th[1]) else np.nan, float(cin[Bs.shape[1]]) if inside else np.nan)
        gains, ins = np.array(gains), np.array(ins)
        why = "" if np.isfinite(gains[0]) else ("no training hosts after excluding shared hosts" if not train.any() else
                                                 "training surveys cannot identify the host coefficients")
        rows.append(dict(**size, rmse_a=float(rmse[0]), rmse_b=float(rmse[1]), gain=float(gains[0]), reason=why,
                         n_draws=n_boot, n_lost=int((~np.isfinite(gains[1:])).sum()), n_inside_lost=int((~np.isfinite(ins[1:])).sum()),
                         se=_se(gains[1:]) if not why else np.nan, gain_inside=float(ins[0]), se_inside=_se(ins[1:]),
                         b_coef_out=coefs[0], b_coef_in=coefs[1]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ likelihood ratio and information criteria
def _gauss_fit(y, X, err=None):
    if err is None:
        c, _ = _lstsq(X, y, np.ones(len(y)))
        r = y - X @ c
        if _exact(y, r):
            raise ValueError("Gaussian likelihood unbounded: exact fit without measurement errors")
        s2 = float(np.mean(r * r))
        return c, -0.5 * len(y) * (np.log(2 * np.pi * s2) + 1), np.sqrt(s2)
    c, s, lnl = fit_sigma_int(y, X, err)
    return c, lnl, s


def information(y, base, a, b, err=None, host=None):
    """Likelihood ratio, AIC and BIC of B against A on the full sample (no held-out rows).

    Gaussian likelihood: without err, one free scatter; with err, Var = err^2 + sigma_int^2 with sigma_int fitted.  k counts
    regression columns (rank) plus the scatter.  Signs: dAIC = AIC_A - AIC_B and dBIC likewise, positive favours B.
    BIC is given with n = rows and with n = hosts (rows in one host are not independent; the truth is in between).
    If A is nested in B (column space), lr = 2 (lnL_B - lnL_A) with a chi-square p value and, with host, a cluster-
    robust Wald test of the extra directions (standardize.sandwich), which survives non-Gaussian and correlated rows.  The Wald
    test is nan where fewer than 10 hosts carry an extra direction: with 2 low-mass hosts among 200 it gave p < 0.05 in 38 % of
    400 SYNTHETIC samples without any effect.
    Limits: rows assumed independent for lr and AIC; outliers inflate lr; non-nested models have no chi-square p value
    (Vuong-type tests are not given); none of this measures prediction on new supernovae: use cv_gain for that.
    """
    from .standardize import hosts_carrying, sandwich
    y, = _finite(y=y)
    n = len(y)
    err = _errors(err, n)
    B, A, Bn = _models(base, a, b, n)
    XA, XB = np.column_stack([B, A]), np.column_stack([B, Bn])
    rA, rB = _rank(XA), _rank(XB)
    nested = rB > rA and _rank(np.column_stack([XA, XB])) == rB
    _, lA, sA = _gauss_fit(y, XA, err)
    _, lB, sB = _gauss_fit(y, XB, err)
    kA, kB = rA + 1, rB + 1
    host = None if host is None else host_key(host, n)
    nh = len(np.unique(host)) if host is not None else n
    o = dict(n=n, n_host=nh, k_a=kA, k_b=kB, lnL_a=lA, lnL_b=lB, scatter_a=sA, scatter_b=sB,
             dAIC=float((2 * kA - 2 * lA) - (2 * kB - 2 * lB)), dBIC=float((kA * np.log(n) - 2 * lA) - (kB * np.log(n) - 2 * lB)),
             dBIC_hosts=float((kA * np.log(nh) - 2 * lA) - (kB * np.log(nh) - 2 * lB)), nested=bool(nested),
             lr=np.nan, df=kB - kA, p_lr=np.nan, wald_robust=np.nan, p_wald_robust=np.nan)
    if nested:
        o["lr"] = float(2 * (lB - lA))
        o["p_lr"] = float(stats.chi2.sf(o["lr"], kB - kA))
        if host is not None:
            # Project out only the column space of A. Unpivoted QR also removes arbitrary
            # directions for a redundant or identically zero nuisance column.
            w = np.ones(n) if err is None else 1 / np.sqrt(err ** 2 + sB ** 2)
            Q = np.linalg.svd(_normalized(w[:, None] * XA)[0], full_matrices=False)[0][:, :rA]
            Z = _normalized(w[:, None] * XB)[0]
            k = rB - rA
            extra = np.linalg.svd(Z - Q @ (Q.T @ Z), full_matrices=False)[0][:, :k]
            Xw, yw = np.column_stack([extra, Q]), w * y
            c, _ = _lstsq(Xw, yw, np.ones(n))
            if _exact(yw, yw - Xw @ c):
                return o
            V = sandwich(Xw, yw, host)[:k, :k]
            if np.isfinite(V).all() and min(hosts_carrying(q, host) for q in extra.T) >= 10 and np.linalg.matrix_rank(V) == k:
                o["wald_robust"] = float(c[:k] @ np.linalg.solve(V, c[:k]))
                o["p_wald_robust"] = float(stats.chi2.sf(o["wald_robust"], k))
    return o


# ------------------------------------------------------------------ errors in variables: the Tripp likelihood held out
def eiv_conditional(theta, D):
    """Conditional mean and variance of the observed mB given the observed (x1, c) under eiv's latent model.

    Single measurement state only.  Returns (mean, var) per row of D (an eiv.EIVData).  The truncation in c or x1, if any,
    does not change this conditional density (the cut acts on the conditioning variable)."""
    (M, al, be, ga, lsi, mux, dx, lsx, muc, dc, lsc), rho = eiv.unpack(theta, len(theta) - 3 * max(len(D.surveys) - 1, 0) == 12)
    if D.K != 1:
        raise ValueError("eiv_conditional: single measurement state only")
    sx2, sc2, si2 = np.exp(2 * lsx), np.exp(2 * lsc), np.exp(2 * lsi)
    sxc = rho * np.sqrt(sx2 * sc2)
    L, (oM, ox, oc) = D.L, eiv.survey_terms(theta, D)
    mx, mc = mux + ox + dx * L, muc + oc + dc * L
    m1 = M + oM + D.mu + ga * L - al * mx + be * mc
    A = np.array([[-al, be], [1., 0.], [0., 1.]])
    Vl = A @ np.array([[sx2, sxc], [sxc, sc2]]) @ A.T
    S = D.Sig[:, 0]
    V = Vl[None] + S
    V[:, 0, 0] += si2 + D.vpec
    V12, V22 = V[:, 0, 1:], V[:, 1:, 1:]
    d = np.column_stack([D.y[:, 1] - mx, D.y[:, 2] - mc])
    k = np.linalg.solve(V22, V12[:, :, None])[:, :, 0]
    return m1 + np.einsum("ni,ni->n", k, d), V[:, 0, 0] - np.einsum("ni,ni->n", k, V12)


def cv_eiv(mB, x1, c, cov, mu, la, lb, host, folds=None, n_folds=10, fold_seed=0, sigma_mu=0.0, c_window=None,
           n_boot=500, seed=0, n_refit=0, strata=None, groups=None, x1_window=None):
    """Does the brightness depend on the host variable lb?  Held-out test with errors in variables (the likelihood of fit_tripp).

    la, lb   the host variable of model A and of model B (eiv allows ONE per model: a 0/1 step, a probability, or a
             continuous variable); zeros or None for 'no host term'.  Scores per held-out supernova: the conditional residual
             mB - E[mB | x1, c] and its log predictive density.  Three comparisons, each with gain_*, lpd_gain_*, se_fixed_*, lpd_se_fixed_*:
    gain_brightness    THE BRIGHTNESS TEST of lb: lb in the mean width and colour of both models, its step fixed to 0 against free.
                       la plays no part in it: it says that lb matters, not that lb is better than la.
    gain_total         model A (la everywhere) against model B (lb everywhere: brightness, mean width and mean colour).  With noisy x1 or
                       c it also rewards a variable that only tells the width: no evidence for a brightness term (module header).
    gain_brightness_a  the same test of la, when la varies.  Beside gain_brightness it shows which of the two carries more; their
                       difference has no error here.
    se_fixed is from a host bootstrap of the per-object scores (fixed predictions; too small by 30-50 % in the linear
    case); n_refit > 0 adds that many refit draws (about 30 fits each) and se_refit, which is the one to quote (n_refit_lost: draws in
    which a fit failed, stopped at a bound or saw one kind of host).
    c_window, x1_window  the cuts the sample went through, as in fit_tripp.
    groups   survey per row: one zero point, mean x1 and mean c each, as in fit_tripp.  Without it pass one survey, or mu with per-survey offsets removed.
    Returns a dict: also rmse_a, rmse_b, rmse_nostep (gain_brightness = rmse_nostep - rmse_b, gain_total = rmse_a - rmse_b), fit_a, fit_b,
    residuals, variances, reason.  gain_brightness is nan, with the reason, when lb does not vary.
    """
    from .standardize import fit_tripp
    n = len(mB)
    host = host_key(host, n)
    folds = _whole(host_folds(host, n_folds, fold_seed) if folds is None else folds, n, host)

    def label(v, name):
        if v is None:
            return None
        values, = _finite(**{name: v})
        if len(values) != n:
            raise ValueError(f"{name} has {len(values)} rows, need {n}")
        return None if np.ptp(values) == 0 else values

    la, lb = label(la, "la"), label(lb, "lb")
    fits, models = {}, {}                                            # models: name -> (rows, held parameters)
    for k, v in (("a", la), ("b", lb)):
        f = fits[k] = fit_tripp(mB, x1, c, cov, mu, v, sigma_mu, c_window, groups, x1_window)
        models[k] = (f["_data"], {})
        if "gamma" not in eiv.cannot_tell(f["_data"]):
            models["nostep" + "_a" * (k == "a")] = (f["_data"], {"gamma": 0.0})
    pairs = {t: (a, b) for t, a, b in (("_total", "a", "b"), ("_brightness", "nostep", "b"), ("_brightness_a", "nostep_a", "a")) if a in models}

    starts = {}       # bootstrap starts use only the corresponding training fit, never held-out magnitudes

    def run(w=None):
        e, v = {k: np.zeros(n) for k in models}, {k: np.ones(n) for k in models}
        for f in np.unique(folds):
            te, tr = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
            if w is not None:
                te, tr = te[w[te] > 0], np.repeat(tr, w[tr].astype(int))
            if not len(te):
                continue
            if not len(tr):
                raise RuntimeError("cv_eiv: no training rows in a fold")
            for k, (D, held) in models.items():
                r = eiv.fit(D.subset(tr), starts=None if w is None else [starts[f, k]], fixed=held)
                if issue := eiv._fit_issue(r):
                    raise RuntimeError(f"cv_eiv: a fold fit failed: {issue}")
                if {"gamma", "delta_x"} & (set(r["cannot"]) - set(eiv.cannot_tell(D))) or not np.isin(D.sv[te], D.sv[tr]).all():
                    raise RuntimeError("cv_eiv: a training fold holds one kind of host only, or misses a survey: use fewer folds")
                if w is None:
                    starts[f, k] = r["theta"]
                m, v[k][te] = eiv_conditional(r["theta"], D.subset(te))
                if not np.all(np.isfinite(m) & np.isfinite(v[k][te]) & (v[k][te] > 0)):
                    raise RuntimeError("cv_eiv: invalid predictive mean or variance")
                e[k][te] = D.y[te, 0] - m
        return e, v

    def score(w, e, v):
        return {k: _summ(w, e[a], e[b], v[a], v[b]) for k, (a, b) in pairs.items()}
    e, v = run()
    s0, sb = score(np.ones((1, n)), e, v), score(host_weights(host, n_boot, seed, strata), e, v)
    keys = ("gain", "se_fixed", "lpd_gain", "lpd_se_fixed") + ("se_refit", "lpd_se_refit") * bool(n_refit)
    out = dict({k + "_brightness": np.nan for k in keys}, reason=eiv.cannot_tell(models["b"][0]).get("gamma", ""))
    for k in pairs:
        out.update({"gain" + k: float(s0[k]["gain"][0]), "se_fixed" + k: FACTOR * _sd(sb[k]["gain"]),
                    "lpd_gain" + k: float(s0[k]["lpd_gain"][0]), "lpd_se_fixed" + k: FACTOR * _sd(sb[k]["lpd_gain"])})
    out.update({"rmse_" + k: float(np.sqrt(np.mean(e[k] ** 2))) for k in models})
    out.update({"fit_" + k: {q: fits[k][q] for q in ("alpha", "beta", "step", "sigma_int")} for k in ("a", "b")})
    out.update(n=n, n_host=int(len(np.unique(host))), residuals=e, variances=v)
    if n_refit:
        draws = {k: [] for k in pairs}
        for w in host_weights(host, n_refit, seed + 7, strata):
            try:
                o = score(w[None], *run(w))
            except RuntimeError:
                continue
            for k in pairs:
                draws[k].append((o[k]["gain"][0], o[k]["lpd_gain"][0]))
        out["n_refit_lost"] = n_refit - len(draws["_total"])
        for k, d in draws.items():
            d = np.array(d).reshape(-1, 2)
            out.update({"se_refit" + k: _se(d[:, 0]), "lpd_se_refit" + k: _se(d[:, 1])})
    return out

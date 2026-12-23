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

Errors in variables and intrinsic scatter (read before choosing a score):
  * the least-squares prediction of y from NOISY width and colour is the attenuated regression, not the physical slope.
    A model fitted with errors in variables (standardize.fit_tripp) therefore has a LARGER held-out RMSE of y - (M - alpha
    x1 + beta c) than least squares even when it is the correct physical model.  Do not compare an EIV fit with a least-
    squares fit by that RMSE.
  * the consistent score for an EIV fit is its own predictive distribution of the held-out brightness GIVEN the measured
    width and colour (cv_eiv): the conditional mean E[mB | x1_obs, c_obs] shrinks the noisy x1, c towards their host-
    dependent population means, and the conditional variance carries sigma_int, the measurement covariance and the
    latent spread.  A colour cut (c_window) leaves this conditional density unchanged.  Score it by RMSE of the conditional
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
  * cv_eiv, 40 SYNTHETIC replicates of 800 (step 0.06 mag, exponential colour tail): gain 1.72 against truth 1.88 mmag,
    se_refit 0.83 against SD 0.69, coverage 80 % / 97 %.  The EIV conditional prediction scored 121.2 mmag held out, the
    same as least squares; the plain residual with the EIV alpha, beta scored 127.1 even in-sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .samples import host_folds
from .standardize import FACTOR, se as _se


# ------------------------------------------------------------------ resampling
def host_weights(host, n, seed=0, strata=None):
    """(n, rows) bootstrap multiplicities resampling whole hosts; with strata, within each stratum (survey), so every
    survey keeps its number of hosts.  A host spanning two strata is drawn in the stratum of its first row."""
    _, first, gi = np.unique(np.asarray(host).astype(str), return_index=True, return_inverse=True)
    G = len(first)
    st = np.zeros(G, int) if strata is None else np.unique(np.asarray(strata).astype(str)[first], return_inverse=True)[1]
    rng, W = np.random.default_rng(seed), np.zeros((n, G))
    for s in np.unique(st):
        m = np.flatnonzero(st == s)
        W[:, m] = rng.multinomial(len(m), np.ones(len(m)) / len(m), size=n)
    return W[:, gi]


def _cols(v, n):
    v = np.zeros((n, 0)) if v is None else np.asarray(v, float)
    return v[:, None] if v.ndim == 1 else v


def shuffle_among_hosts(v, host, seed=0, strata=None):
    """Rows of v reassigned host by host: host h receives the values of another host (same stratum).  Within a host,
    the k-th supernova takes the k-th row of the donor host (its last one if the donor has fewer)."""
    v = np.asarray(v)
    h = np.asarray(host).astype(str)
    st = np.zeros(len(h), int) if strata is None else np.unique(np.asarray(strata).astype(str), return_inverse=True)[1]
    rows = {}
    for i, k in enumerate(h):
        rows.setdefault(k, []).append(i)
    keys = list(rows)
    kst = np.array([st[rows[k][0]] for k in keys])
    rng, out = np.random.default_rng(seed), v.copy()
    for s in np.unique(kst):
        m = np.flatnonzero(kst == s)
        donor = m[rng.permutation(len(m))]
        for a, b in zip(m, donor):
            ra, rb = rows[keys[a]], rows[keys[b]]
            for j, i in enumerate(ra):
                out[i] = v[rb[min(j, len(rb) - 1)]]
    return out


# ------------------------------------------------------------------ fits
def _lstsq(X, Y, w):
    s = np.sqrt(w)[:, None]
    c, _, rank, _ = np.linalg.lstsq(X * s, Y * s if Y.ndim == 2 else Y * s[:, 0], rcond=None)
    return c, rank


def _support(X, w, min_support):
    return (w[:, None] * (X != 0)).sum(0) >= min_support


def fit_sigma_int(y, X, err, w=None, bounds=(1e-4, 2.0)):
    """Weighted least squares with an intrinsic scatter profiled by maximum likelihood.

    Var(y_i) = err_i^2 + sigma_int^2.  Returns (coef, sigma_int, lnL).  w are row multiplicities (bootstrap), not
    precisions.  sigma_int in the units of y; bounds in the same units (pass mmag-scale bounds for mmag).
    """
    y, err = np.asarray(y, float), np.asarray(err, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)

    def prof(ls):
        v = err ** 2 + np.exp(2 * ls)
        c, _ = _lstsq(X, y, w / v)
        r = y - X @ c
        return 0.5 * float(np.sum(w * (r * r / v + np.log(2 * np.pi * v)))), c
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    r = optimize.minimize_scalar(lambda t: prof(t)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    nll, c = prof(r.x)
    return c, float(np.exp(r.x)), -nll


def _models(base, a, b, n):
    B = _cols(base, n)
    return B, _cols(a, n), _cols(b, n)


def _fold_scores(y, B, A, Bn, tr, te, w, min_support, err):
    """Held-out residuals of A and B for one fold and one weight vector.  Returns (eA, eB, vA, vB, dropped)."""
    wt = w[tr]
    good = _support(B[tr], wt, min_support)
    if err is None:
        # Frisch-Waugh: partial the shared columns out of y and every host column once, then two small fits.
        Y = np.column_stack([y, A, Bn])
        coef, _ = _lstsq(B[tr][:, good], Y[tr], wt)
        rtr, rte = Y[tr] - B[tr][:, good] @ coef, Y[te] - B[te][:, good] @ coef
        out = []
        for ix in (np.arange(1, 1 + A.shape[1]), np.arange(1 + A.shape[1], Y.shape[1])):
            if len(ix):
                th, _ = _lstsq(rtr[:, ix], rtr[:, 0], wt)
                out.append(rte[:, 0] - rte[:, ix] @ th)
            else:
                out.append(rte[:, 0])
        return out[0], out[1], None, None, int((~good).sum())
    res = []
    for H in (A, Bn):
        X = np.column_stack([B[:, good], H])
        c, s, _ = fit_sigma_int(y[tr], X[tr], err[tr], wt)
        res.append((y[te] - X[te] @ c, err[te] ** 2 + s * s))
    return res[0][0], res[1][0], res[0][1], res[1][1], int((~good).sum())


def cv_residuals(y, base, a, b, folds, w=None, min_support=5, err=None):
    """Held-out residuals of models A and B for every row (each predicted by fits on the other folds).

    Returns dict(eA, eB, vA, vB) where v are predictive variances (only with err)."""
    y = np.asarray(y, float)
    n = len(y)
    B, A, Bn = _models(base, a, b, n)
    w = np.ones(n) if w is None else np.asarray(w, float)
    eA, eB, vA, vB = (np.full(n, np.nan) for _ in range(4))
    folds = np.asarray(folds)
    for f in np.unique(folds):
        te = folds == f
        r = _fold_scores(y, B, A, Bn, ~te, te, w, min_support, err)
        eA[te], eB[te] = r[0], r[1]
        if err is not None:
            vA[te], vB[te] = r[2], r[3]
    return dict(eA=eA, eB=eB, vA=vA, vB=vB)


def _lpd(e, v):
    return -0.5 * (e * e / v + np.log(2 * np.pi * v))


def _summ(w, eA, eB, vA=None, vB=None):
    sw = w.sum(axis=-1)
    ra = np.sqrt((w * eA ** 2).sum(-1) / sw)
    rb = np.sqrt((w * eB ** 2).sum(-1) / sw)
    o = dict(rmse_a=ra, rmse_b=rb, gain=ra - rb, dmse=rb ** 2 - ra ** 2)
    if vA is not None:
        o["lpd_gain"] = (w * (_lpd(eB, vB) - _lpd(eA, vA))).sum(-1) / sw
    return o


def cv_gain(y, base, a, b, host, groups=None, folds=None, n_folds=10, fold_seed=0, n_boot=200, seed=0, weights=None,
            strata="groups", min_support=5, err=None, n_null=0, shuffle=None, null_seed=1):
    """Cross-validated reduction of the Hubble-diagram scatter by model B over model A.

    y        (n,) the score to predict: e.g. 1000 (mB - mu - beta c) with a FIXED beta (mmag), or mu_obs - mu(z).
             If alpha or beta are to be fitted, put x1 and c (or the hinge columns) in base, so they are refitted per fold.
    base     (n, p) columns both models share: survey levels, redshift terms, width (standardize.design builds them).
    a, b     (n,) or (n, k) host columns of model A and model B; a may be None (no host term).  b may contain a's
             columns too (A nested in B).
    host     host id per row: folds and draws keep a host's supernovae together.
    groups   survey per row: per-group rows; with strata="groups" hosts are resampled within each survey.
    folds    fold label per row (default samples.host_folds(host, n_folds, fold_seed)).
    weights  (n_boot, n) precomputed draws (e.g. to share between several comparisons); else host_weights.
    min_support  a shared column with fewer non-zero training rows (counting bootstrap copies) is dropped in that fit.
    err      per-row measurement error of y (same units): fits become weighted with sigma_int profiled in every
             fold and draw, and the log predictive density gain is added.  Slower (about 20 fits per fold and draw).
    n_null   number of null shuffles of b's new columns (shuffle: their indices; default the columns of b that are not
             also in a).
    Returns dict(table, null, draws, settings).  table: one row 'pooled' plus one per group, columns n, n_host, rmse_a,
    rmse_b, gain, se, se_fixed, sd_boot, dmse, dmse_se[, lpd_gain, lpd_se].  null: observed gain against the shuffled
    gains (mean, sd, p = (1 + #null >= observed) / (1 + n_null)).
    """
    y = np.asarray(y, float)
    n = len(y)
    host = np.asarray(host).astype(str)
    B, A, Bn = _models(base, a, b, n)
    g = np.full(n, "all") if groups is None else np.asarray(groups).astype(str)
    folds = host_folds(host, n_folds, fold_seed) if folds is None else np.asarray(folds)
    if any(len(set(folds[host == h])) > 1 for h in np.unique(host)):
        raise ValueError("a host is split between folds: pass folds made from the host ids (samples.host_folds)")
    sv = None if strata is None else (g if isinstance(strata, str) and strata == "groups" else np.asarray(strata))
    W = host_weights(host, n_boot, seed, sv) if weights is None else np.asarray(weights, float)
    Wall = np.vstack([np.ones(n), W])
    EA, EB = np.zeros((len(Wall), n)), np.zeros((len(Wall), n))
    VA, VB = (np.zeros((len(Wall), n)), np.zeros((len(Wall), n))) if err is not None else (None, None)
    dropped = 0
    for f in np.unique(folds):
        te = folds == f
        for j, w in enumerate(Wall):
            r = _fold_scores(y, B, A, Bn, ~te, te, w, min_support, err)
            EA[j, te], EB[j, te] = r[0], r[1]
            if err is not None:
                VA[j, te], VB[j, te] = r[2], r[3]
            dropped += r[4] > 0
    rows = []
    for name, m in [("pooled", np.ones(n, bool))] + [(u, g == u) for u in sorted(set(g))] * (groups is not None):
        s = _summ(Wall[:, m], EA[:, m], EB[:, m], None if VA is None else VA[:, m], None if VB is None else VB[:, m])
        fx = _summ(W[:, m], EA[0, m][None], EB[0, m][None], None if VA is None else VA[0, m][None], None if VB is None else VB[0, m][None])
        row = dict(group=name, n=int(m.sum()), n_host=int(len(np.unique(host[m]))), rmse_a=float(s["rmse_a"][0]),
                   rmse_b=float(s["rmse_b"][0]), gain=float(s["gain"][0]), se=_se(s["gain"][1:]),
                   se_fixed=FACTOR * float(np.std(fx["gain"], ddof=1)), sd_boot=float(np.std(s["gain"][1:], ddof=1)),
                   dmse=float(s["dmse"][0]), dmse_se=_se(s["dmse"][1:]))
        if err is not None:
            row.update(lpd_gain=float(s["lpd_gain"][0]), lpd_se=_se(s["lpd_gain"][1:]))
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
                    min_support=min_support, fits_with_dropped_columns=int(dropped), weighted=err is not None,
                    sign="gain = RMSE(A) - RMSE(B) > 0 favours B; dmse = MSE(B) - MSE(A) < 0 favours B")
    return dict(table=table, null=null, draws=dict(gain=(np.sqrt((Wall * EA ** 2).sum(1) / Wall.sum(1)) - np.sqrt((Wall * EB ** 2).sum(1) / Wall.sum(1)))[1:]),
                settings=settings, residuals=dict(eA=EA[0], eB=EB[0], folds=folds))


# ------------------------------------------------------------------ leave one survey out
def leave_one_group_out(y, base, a, b, groups, host, n_folds=5, fold_seed=0, n_boot=200, seed=0, min_support=5):
    """Transfer test: the host coefficients of A and B are fitted on all other surveys and FROZEN; on the left-out survey
    only its own shared columns (level, redshift, width) are refitted, by host-fold cross-validation inside that survey.

    Columns of base that are zero outside the left-out survey get no training support and are dropped from the outer fit
    automatically.  Returns a DataFrame per left-out group: n, rmse_a, rmse_b, gain, se, and gain_inside (the same
    comparison with the host coefficients refitted inside that survey, by ordinary cross-validation): a transfer gain far
    below gain_inside means the coefficient does not carry over.  b_coef_out / b_coef_in: first column of b.
    """
    y = np.asarray(y, float)
    n = len(y)
    B, A, Bn = _models(base, a, b, n)
    g, host = np.asarray(groups).astype(str), np.asarray(host).astype(str)
    W = np.vstack([np.ones(n), host_weights(host, n_boot, seed, g)])
    rows = []
    for u in sorted(set(g)):
        s = g == u
        if len(np.unique(host[s])) < n_folds:
            continue
        inner = host_folds(host[s], n_folds, fold_seed)
        gains, ins, coefs = [], [], []
        for j, w in enumerate(W):
            th = []
            for H in (A, Bn):
                X = np.column_stack([B, H])
                good = _support(X[~s], w[~s], min_support)
                good[B.shape[1]:] = True
                c, _ = _lstsq(X[~s][:, good], y[~s], w[~s])
                th.append(c[-H.shape[1]:] if H.shape[1] else np.zeros(0))
            rA, rB = y[s] - A[s] @ th[0], y[s] - Bn[s] @ th[1]
            Bs = B[s][:, np.any(B[s] != 0, axis=0)]
            ws = w[s]
            r = cv_residuals(rA, Bs, None, None, inner, ws, min_support)["eA"]
            q = cv_residuals(rB, Bs, None, None, inner, ws, min_support)["eA"]
            gains.append(np.sqrt(np.sum(ws * r ** 2) / ws.sum()) - np.sqrt(np.sum(ws * q ** 2) / ws.sum()))
            o = cv_residuals(y[s], Bs, A[s], Bn[s], inner, ws, min_support)
            ins.append(np.sqrt(np.sum(ws * o["eA"] ** 2) / ws.sum()) - np.sqrt(np.sum(ws * o["eB"] ** 2) / ws.sum()))
            if j == 0:
                rmse = (np.sqrt(np.mean(r ** 2)), np.sqrt(np.mean(q ** 2)))
                X = np.column_stack([Bs, Bn[s]])
                cin, _ = _lstsq(X, y[s], np.ones(s.sum()))
                coefs = (float(th[1][0]) if len(th[1]) else np.nan, float(cin[Bs.shape[1]]) if Bn.shape[1] else np.nan)
        gains, ins = np.array(gains), np.array(ins)
        rows.append(dict(left_out=u, n=int(s.sum()), rmse_a=float(rmse[0]), rmse_b=float(rmse[1]), gain=float(gains[0]),
                         se=_se(gains[1:]), gain_inside=float(ins[0]), se_inside=_se(ins[1:]), b_coef_out=coefs[0], b_coef_in=coefs[1]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ likelihood ratio and information criteria
def _gauss_fit(y, X, err=None):
    if err is None:
        c, _ = _lstsq(X, y, np.ones(len(y)))
        r = y - X @ c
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
    robust Wald test of the extra directions (standardize.sandwich), which survives non-Gaussian and correlated rows.
    Limits: rows assumed independent for lr and AIC; outliers inflate lr; non-nested models have no chi-square p value
    (Vuong-type tests are not given); none of this measures prediction on new supernovae: use cv_gain for that.
    """
    from .standardize import sandwich
    y = np.asarray(y, float)
    n = len(y)
    B, A, Bn = _models(base, a, b, n)
    XA, XB = np.column_stack([B, A]), np.column_stack([B, Bn])
    rA, rB = np.linalg.matrix_rank(XA), np.linalg.matrix_rank(XB)
    nested = np.linalg.matrix_rank(np.column_stack([XA, XB])) == rB and rB > rA
    _, lA, sA = _gauss_fit(y, XA, err)
    _, lB, sB = _gauss_fit(y, XB, err)
    kA, kB = rA + 1, rB + 1
    nh = len(np.unique(np.asarray(host).astype(str))) if host is not None else n
    o = dict(n=n, n_host=nh, k_a=kA, k_b=kB, lnL_a=lA, lnL_b=lB, scatter_a=sA, scatter_b=sB,
             dAIC=float((2 * kA - 2 * lA) - (2 * kB - 2 * lB)), dBIC=float((kA * np.log(n) - 2 * lA) - (kB * np.log(n) - 2 * lB)),
             dBIC_hosts=float((kA * np.log(nh) - 2 * lA) - (kB * np.log(nh) - 2 * lB)), nested=bool(nested),
             lr=np.nan, df=kB - kA, p_lr=np.nan, wald_robust=np.nan, p_wald_robust=np.nan)
    if nested:
        o["lr"] = float(2 * (lB - lA))
        o["p_lr"] = float(stats.chi2.sf(o["lr"], kB - kA))
        if host is not None:
            Q, _ = np.linalg.qr(XA)
            E = XB - Q @ (Q.T @ XB)
            u, sv, _ = np.linalg.svd(E, full_matrices=False)
            extra = u[:, sv > sv.max() * 1e-8] * 1.0
            X = np.column_stack([extra, XA])
            k = extra.shape[1]
            wt = None if err is None else 1 / (np.asarray(err, float) ** 2 + sB ** 2)
            Xw, yw = (X, y) if wt is None else (X * np.sqrt(wt)[:, None], y * np.sqrt(wt))
            c, _ = _lstsq(Xw, yw, np.ones(n))
            V = sandwich(Xw, yw, host)[:k, :k]
            o["wald_robust"] = float(c[:k] @ np.linalg.solve(V, c[:k]))
            o["p_wald_robust"] = float(stats.chi2.sf(o["wald_robust"], k))
    return o


# ------------------------------------------------------------------ errors in variables: the Tripp likelihood held out
def eiv_conditional(theta, D):
    """Conditional mean and variance of the observed mB given the observed (x1, c) under eiv's latent model.

    Single measurement state only.  Returns (mean, var) per row of D (an eiv.EIVData).  The truncation in c, if any,
    does not change this conditional density (the cut acts on the conditioning variable)."""
    from . import eiv
    (M, al, be, ga, lsi, mux, dx, lsx, muc, dc, lsc), rho = eiv.unpack(theta, len(theta) == 12)
    if D.K != 1:
        raise ValueError("eiv_conditional: single measurement state only")
    sx2, sc2, si2 = np.exp(2 * lsx), np.exp(2 * lsc), np.exp(2 * lsi)
    sxc = rho * np.sqrt(sx2 * sc2)
    L = D.L
    mx, mc = mux + dx * L, muc + dc * L
    m1 = M + D.mu + ga * L - al * mx + be * mc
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
           n_boot=500, seed=0, n_refit=0, strata=None):
    """Held-out comparison of two Tripp fits with errors in variables (the likelihood of standardize.fit_tripp).

    la, lb   the host variable of model A and of model B (eiv allows ONE per model: a 0/1 step, a probability, or a
             continuous variable); zeros for 'no host term'.  It enters the
             brightness (gamma L) and the latent width and colour means, as in fit_tripp.
    Scores per held-out supernova: the conditional residual mB - E[mB | x1, c] and its log predictive density.
    se from a host bootstrap of the per-object scores (fixed predictions; too small by 30-50 % in linear
    case); n_refit > 0 adds that many refit draws (about 20 fits each) and se_refit, which is the one to quote.
    No per-survey nuisance: pass one survey, or mu with per-survey offsets already removed.  Returns a dict.
    """
    from . import eiv
    from .standardize import fit_tripp
    host = np.asarray(host).astype(str)
    n = len(mB)
    folds = host_folds(host, n_folds, fold_seed) if folds is None else np.asarray(folds)
    full = {k: fit_tripp(mB, x1, c, cov, mu, L, sigma_mu, c_window) for k, L in (("a", la), ("b", lb))}

    def run(w=None):
        e, v = {"a": np.zeros(n), "b": np.zeros(n)}, {"a": np.zeros(n), "b": np.zeros(n)}
        for f in np.unique(folds):
            te = np.flatnonzero(folds == f)
            tr = np.flatnonzero(folds != f)
            if w is not None:
                tr = np.repeat(tr, w[tr].astype(int))
            for k in ("a", "b"):
                D = full[k]["_data"]
                r = eiv.fit(D.subset(tr), starts=[full[k]["_theta"]])
                if r["failed"]:
                    raise RuntimeError("cv_eiv: a fold fit failed: " + r["reason"])
                m, s2 = eiv_conditional(r["theta"], D.subset(te))
                e[k][te], v[k][te] = D.y[te, 0] - m, s2
        return e, v
    e, v = run()
    W = host_weights(host, n_boot, seed, strata)

    def score(w, e, v):
        o = _summ(w, e["a"], e["b"], v["a"], v["b"])
        return o["gain"], o["lpd_gain"]
    g0, l0 = score(np.ones((1, n)), e, v)
    gb, lb_ = score(W, e, v)
    out = dict(rmse_a=float(np.sqrt(np.mean(e["a"] ** 2))), rmse_b=float(np.sqrt(np.mean(e["b"] ** 2))), gain=float(g0[0]),
               se_fixed=FACTOR * float(np.std(gb, ddof=1)), lpd_gain=float(l0[0]), lpd_se_fixed=FACTOR * float(np.std(lb_, ddof=1)),
               n=n, n_host=int(len(np.unique(host))), fit_a={k: full["a"][k] for k in ("alpha", "beta", "step", "sigma_int")},
               fit_b={k: full["b"][k] for k in ("alpha", "beta", "step", "sigma_int")}, residuals=e, variances=v)
    if n_refit:
        gr, lr = [], []
        for w in host_weights(host, n_refit, seed + 7, strata):
            e2, v2 = run(w)
            a, b = score(w[None], e2, v2)
            gr.append(a[0]); lr.append(b[0])
        out.update(se_refit=_se(gr), lpd_se_refit=_se(lr))
    return out

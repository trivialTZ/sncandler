"""Stable summaries of the photometry on a host card, independent of the distance."""
import hashlib
import json

import numpy as np
import pandas as pd

# Do not include free-form notes, sky coordinates or timings. These fields
# control the adopted flux, error, upper limit, optional detection, or transfer.
_NUMERIC = ("flux", "err", "err_total", "limit", "floor", "mw_mag", "ab_offset")
_PROFILE = ("anchor", "colour_denominator", "objid", "ggoid")
_TRANSFER = ("anchor_flux", "anchor_err", "anchor_err_frac", "anchor_transmission",
             "anchor_ab_offset", "model_r_err_frac", "transfer_factor")


def _number(value):
    if value is None or pd.isna(value):
        return None
    x = float(value)
    return (x or 0.).hex() if np.isfinite(x) else None


def _text(value):
    return "" if value is None or pd.isna(value) else str(value).strip()


def digest(kind, data):
    body = json.dumps([kind, data], separators=(",", ":"), sort_keys=True, allow_nan=False)
    return "ph1:" + hashlib.sha256(body.encode("utf-8")).hexdigest()


def photometry_hash(phot):
    """Summarise assembled SED photometry for change detection, or None without measurements.

    Accept a Photometry object or its table. Include all bands in the input
    (including upper limits, status, and IR checks), source and aperture, fit
    and detection switches, uncertainties and the shared colour transfer.
    Exclude target name, position, runtime, redshift, distance, templates,
    prior, and fit results. Band order and the DataFrame index do not matter.
    A different digest calls for inspecting the rows. It cannot say which
    result is preferable or whether a mass was actually recomputed.
    """
    table = phot if isinstance(phot, pd.DataFrame) else getattr(phot, "table", None)
    if not isinstance(table, pd.DataFrame):
        raise ValueError("photometry_hash needs a Photometry or a DataFrame")
    if not len(table):
        return None
    if table.columns.has_duplicates or "band" not in table or table.band.isna().any() or table.band.duplicated().any():
        raise ValueError("need a band on each row without duplicate bands or columns")
    if "status" not in table:
        raise ValueError("photometry_hash needs a status column")
    if not table.status.isin(["ok", "limit"]).any():
        return None
    values = {}
    for row in table.to_dict("records"):
        key = _text(row["band"])
        if not key or key in values:
            raise ValueError("empty or duplicate band")
        flags = row.get("flags")
        if isinstance(flags, str) and flags.strip():
            flags = json.loads(flags)
        if not isinstance(flags, dict):
            flags = {}
        item = {k: _number(row.get(k)) for k in _NUMERIC}
        item.update({k: _text(row.get(k)) for k in ("source", "aperture", "status")})
        for k in ("fit", "detected"):
            if k in row:
                item[k] = bool(pd.notna(row[k]) and row[k] in (True, "True", "true", "1"))
        item.update({k: _text(flags.get(k)) for k in _PROFILE})
        item.update({k: _number(flags.get(k)) for k in _TRANSFER})
        # Keep hashes of tables without this provenance field unchanged.
        if "model_r_flux" in flags:
            item["model_r_flux"] = _number(flags["model_r_flux"])
        values[key] = item
    return digest("sed", values)


def supplied_covariance(table, detections, flux_cov):
    """Validate a total signed-flux covariance and select a marginal block."""
    from ._covariance import check_covariance

    if (not isinstance(flux_cov, pd.DataFrame) or flux_cov.empty
            or not flux_cov.index.is_unique or not flux_cov.columns.is_unique
            or not all(isinstance(b, str) for b in flux_cov.index)
            or set(flux_cov.index) != set(flux_cov.columns)):
        raise ValueError("flux_cov needs a DataFrame with the same unique band names on both axes")
    names = list(flux_cov.index)
    if not set(detections.band) <= set(names):
        raise ValueError("flux_cov must cover every fitted measured band")
    rows = table[table.band.isin(names) & table.status.eq("ok")]
    if len(rows) != len(names) or set(rows.band) != set(names):
        raise ValueError("each flux_cov label must identify one measured flux, excluding limits")
    if any(getattr(t, "kind", "") not in ("f", "i", "u") for t in flux_cov.dtypes):
        raise ValueError("flux_cov must be real numeric")
    c = flux_cov.loc[names, names].to_numpy(dtype=float, na_value=np.nan)
    err = rows.set_index("band").loc[names, "err_total"].to_numpy(dtype=float, na_value=np.nan)
    c = check_covariance(c, "flux_cov")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        scale = np.sqrt(c.diagonal()) / err
    if not np.allclose(scale, 1., rtol=1.e-7, atol=0.):
        raise ValueError("flux_cov diagonal must match the squared total measurement errors in microJy")
    c = .5*c + .5*c.T
    np.fill_diagonal(c, err**2)
    bands = list(detections.band)
    return pd.DataFrame(c, index=names, columns=names).loc[bands, bands]


def _conditioning(covariance):
    """Regression on the retained fluxes and remaining independent noise SD."""
    sd = np.sqrt(covariance.diagonal())
    L = np.linalg.cholesky(covariance/sd[:, None]/sd[None, :])
    coeff = np.linalg.solve(L[:-1, :-1].T, L[-1, :-1])
    return coeff*(sd[-1]/sd[:-1]), sd[-1]*L[-1, -1]


def conditional_flux(observed, covariance, models):
    """Predict the last measurement given the rest and posterior model draws.

    Order the held-out flux last in the Cholesky factor. Conditional on
    the fitted bands, only the last independent noise term is unknown.
    Use the posterior mixture directly for tail areas, including far tails.
    """
    from scipy.special import log_ndtr, logsumexp

    if not (np.isfinite(observed).all() and np.isfinite(covariance).all()
            and len(models) and np.isfinite(models).all()):
        raise ValueError("conditional flux requires finite data, covariance and model draws")
    with np.errstate(invalid="raise", divide="raise", over="raise", under="ignore"):
        coeff, noise = _conditioning(covariance)
        centre = models[:, -1]+(observed[:-1]-models[:, :-1]) @ coeff
        mean = centre.mean()
        total = np.hypot(noise, centre.std())
        z = (observed[-1]-centre)/noise
        log_n = np.log(len(z))
        left = logsumexp(log_ndtr(z))-log_n
        right = logsumexp(log_ndtr(-z))-log_n
        tail = min(0., np.log(2.)+min(left, right))
        return dict(conditional_mean=float(mean), conditional_noise_sd=float(noise),
                    predictive_sd=float(total), conditional_pull=float((observed[-1]-mean)/total),
                    predictive_cdf=float(np.exp(min(0., left))), predictive_p=float(np.exp(tail)),
                    log_predictive_p=float(tail))


def _pool(weight, mean, variance, left, right):
    """Normalize one mixture, centring its variance before summation."""
    from scipy.special import logsumexp

    w = weight/weight.sum()
    centre = w @ mean
    total = w @ (variance+(mean-centre)**2)
    log_w = np.log(w)
    return centre, total, logsumexp(left+log_w), logsumexp(right+log_w)


def _summary(observed, noise, weights, parts):
    mean, variance, left, right = _pool(np.asarray(weights), *np.asarray(parts).T)
    if not (np.isfinite(mean) and 0. < variance < np.inf and abs(np.logaddexp(left, right)) < 1.e-8):
        raise ValueError("invalid predictive distribution")
    tail = min(0., np.log(2.)+min(left, right))
    return dict(observed_flux=float(observed), conditional_mean=float(mean),
                conditional_noise_sd=float(noise), predictive_sd=float(np.sqrt(variance)),
                conditional_pull=float((observed-mean)/np.sqrt(variance)),
                log_predictive_cdf=float(left), log_predictive_sf=float(right),
                predictive_cdf=float(np.exp(min(0., left))), predictive_p=float(np.exp(tail)),
                log_predictive_p=float(tail))


def grid_prediction(observed, covariance, chunks):
    """Conditional measurement given a mixture of signed amplitude likelihoods.

    A fitted shape has amplitude (t + Z 1[Z > -t]) / sqrt(FF),
    where Z is standard normal. Condition the measurement on retained
    fluxes before integrating over Z and then over the template weights.
    """
    from scipy.special import ndtr

    from ._massgrid import predictive_logcdf

    with np.errstate(invalid="raise", divide="raise", over="raise", under="ignore"):
        beta, noise = _conditioning(covariance)
        base = observed[:-1] @ beta
        threshold = (observed[-1]-base)/noise
        parts, totals = [], []
        for weight, t, slope in chunks(beta):
            pdf = np.exp(-.5*t**2)/np.sqrt(2.*np.pi)
            mean = base+slope*(t+pdf)
            var = noise**2+slope**2*(ndtr(t)-t*pdf-pdf**2)
            rate = slope/noise
            left = predictive_logcdf(t, rate, threshold)
            right = predictive_logcdf(t, -rate, -threshold)
            parts.append(_pool(weight, mean, var, left, right))
            totals.append(weight.sum())
        return _summary(observed[-1], noise, totals, parts)


def mix_predictions(components):
    """Include differences between conditional means, mixing both tails before folding."""
    rows = [(f, row) for f, row in components if f > 0.]
    source = rows[0][1].get("conditional_covariance")
    if source not in ("assembled", "supplied") or any(r.get("conditional_covariance") != source for _, r in rows):
        return dict(conditional_covariance="incomplete")
    weights = np.array([w for w, _ in rows])
    parts = [(r["conditional_mean"], r["predictive_sd"]**2, r["log_predictive_cdf"], r["log_predictive_sf"])
             for _, r in rows]
    noise = np.sqrt(np.average([r["conditional_noise_sd"]**2 for _, r in rows], weights=weights))
    result = _summary(rows[0][1]["observed_flux"], noise, weights, parts)
    return dict(conditional_covariance=source, **result)


def _joint_moments(weights, means, covariances):
    """Total covariance including differences between component predictions."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    means = np.asarray(means, float)
    centre = w @ means
    delta = means - centre
    cov = np.tensordot(w, covariances, axes=1) + (delta.T * w) @ delta
    return centre, cov


def _joint_result(bands, source, observed, mean, noise, covariance):
    if not all(np.all(np.isfinite(v)) for v in (observed, mean, noise, covariance)):
        raise ValueError("non-finite held-out flux moments")
    return dict(bands=list(bands), conditional_covariance=source, observed_flux=observed.tolist(),
                conditional_mean=mean.tolist(), conditional_noise_cov=(.5*noise + .5*noise.T).tolist(),
                predictive_cov=(.5*covariance + .5*covariance.T).tolist())


def grid_joint(bands, source, observed, covariance, chunks):
    """Conditional covariance over a grid of templates, each with a common amplitude."""
    from scipy.special import ndtr

    n = len(observed) - len(bands)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        sd = np.sqrt(covariance.diagonal())
        L = np.linalg.cholesky(covariance / sd[:, None] / sd[None, :])
        beta = np.linalg.solve(L[:n, :n].T, L[n:, :n].T) * (sd[None, n:] / sd[:n, None])
        residual = sd[n:, None] * L[n:, n:]
        noise = residual @ residual.T
        base = observed[:n] @ beta
        weights, means, covs = [], [], []
        for weight, t, slope in chunks(beta):
            # The scalar normal variate for the amplitude is common to
            # all filters. Preserve its atom at the mode for negative draws.
            pdf = np.exp(-.5*t**2) / np.sqrt(2.*np.pi)
            variance = ndtr(t) - t*pdf - pdf**2
            centre = slope * (t+pdf)[:, None]
            w = weight / weight.sum()
            mu = w @ centre
            delta = centre - mu
            weights.append(weight.sum())
            means.append(mu)
            covs.append((delta.T * w) @ delta + (slope.T * (w*variance)) @ slope)
        if not weights:
            raise ValueError("no positive predictive weights")
        mean, cov = _joint_moments(weights, means, covs)
        return _joint_result(bands, source, observed[n:], base + mean, noise, noise + cov)


def mix_joint(components):
    """Mix the noise covariance and the full predictive covariance over the same components."""
    rows = [(p, item) for p, item in components if p > 0.]
    weights = np.array([p for p, _ in rows])
    parts = [q for _, q in rows]
    bands = parts[0].get("bands")
    source = parts[0].get("conditional_covariance")
    if (source not in ("assembled", "supplied") or
            any(r.get("bands") != bands or r.get("conditional_covariance") != source
                or r.get("observed_flux") != parts[0]["observed_flux"] for r in parts)):
        return dict(conditional_covariance="incomplete")
    mean, cov = _joint_moments(weights, [q["conditional_mean"] for q in parts], [q["predictive_cov"] for q in parts])
    noise = np.average([q["conditional_noise_cov"] for q in parts], axis=0, weights=weights)
    return _joint_result(bands, source, np.asarray(parts[0]["observed_flux"]), mean, noise, cov)

"""Threshold probabilities for a fitted grid of positive normalizations."""
from functools import lru_cache

import numpy as np
from scipy.special import erfcx, log_ndtr, ndtr, owens_t, roots_hermitenorm, roots_legendre


_LN10 = np.log(10.)
_PHI = 1. / np.sqrt(2. * np.pi)


@lru_cache(None)
def _normal(n):
    x, w = roots_hermitenorm(n)
    return x, w * _PHI


@lru_cache(None)
def _finite(n):
    return roots_legendre(n)


def _weak_tail(delta, t, sd):
    """Integrate over the log scatter, splitting at changes of flux significance."""
    x, weights = _finite(20)
    lt = np.log(t)
    # Outside these ranges, replacing a normal tail by its endpoint costs less
    # than 1e-13. Split in log amplitude, and keep the normal weight resolved.
    def edge(value):
        return np.clip(((value - lt) / _LN10 - delta) / sd, -8.5, 8.5)

    left = edge(-30.)
    out = ndtr(t) * ndtr(left)
    last = np.log(t + 8.5)
    for mark in (-8., -4., -1., 0., 1., 1.6, 2., 2.4, 3.):
        right = edge(np.minimum(last, mark))
        here = right > left
        if np.any(here):
            a, width = left[here], right[here] - left[here]
            steps = int(np.ceil(width.max() / 5.))
            half = width[:, None] / (2. * steps)
            for j in range(steps):
                z = a[:, None] + half * (2 * j + 1 + x)
                v = np.exp(lt[here, None] + _LN10 * (delta[here, None] + sd * z))
                p = ndtr(t[here, None] - v) * np.exp(-.5 * z * z)
                out[here] += (p @ weights) * half[:, 0] * _PHI
        left = right
    return out + ndtr(-t) * ndtr(-delta / sd)


def _conditional(delta, t, sd):
    """P(log M > cut) per template. delta = cut - log10(mode), t = mode / error.

    The sampler replaces a nonpositive Gaussian draw by the model amplitude.
    Preserve this point mass, including strict inequality at a cut. For nonzero
    independent scatter in dex integrate over the smoother Gaussian coordinate.
    """
    if sd == 0.:
        with np.errstate(over="ignore"):
            return ndtr(-t * np.expm1(_LN10 * delta)) + ndtr(-t) * (delta < 0.)
    out = np.empty_like(t, dtype=float)
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        small = (t < 8.) & (sd > .04)
        wide = ~small & (sd * _LN10 * t >= 1.)
        for mode, sel in (("amplitude", wide), ("scatter", ~(small | wide))):
            if not np.any(sel):
                continue
            d, ratio = delta[sel, None], t[sel, None]
            z, weights = _normal(32)
            if mode == "amplitude":
                u = z / ratio
                shift = np.log1p(np.where(u > -1., u, 0.)) / _LN10
                out[sel] = ndtr((shift - d) / sd) @ weights
            else:
                point = ndtr(-ratio[:, 0]) * ndtr(-d[:, 0] / sd)
                out[sel] = ndtr(-ratio * np.expm1(_LN10 * (d + z * sd))) @ weights + point
        if np.any(small):
            out[small] = _weak_tail(delta[small], t[small], sd)
    return np.clip(out, 0., 1.)


def nondetection(t, rate, threshold):
    """Held-out P(Y <= threshold), with Y = rate * X + independent N(0,1).

    X is N(t,1) with nonpositive draws replaced by t, as in fit. The
    positive part is a bivariate normal probability for t-X and Y-rate*t,
    both standardized. Owen's T arguments simplify to threshold/t and
    (t + rate*threshold)/(threshold-rate*t). Preserve the atom separately.
    """
    t, rate = np.broadcast_arrays(np.asarray(t, float), np.asarray(rate, float))
    if not (np.isfinite(t).all() and np.all(t > 0.) and not np.isnan(rate).any() and 0. < threshold < np.inf):
        raise ValueError("invalid predictive amplitude or limit")
    return _signed_probability(t, rate, threshold)


def _signed_probability(t, rate, threshold):
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        inv = 1. / np.hypot(1., rate)
        slope = np.where(np.isinf(rate), np.sign(rate), rate * inv)
        delta = threshold - t * rate
        h = np.where(np.isfinite(delta), delta * inv, threshold * inv - slope * t)
        # On the negative branch avoid subtracting two numbers near one.
        first = np.where(h < 0., .5 * (ndtr(h) - ndtr(-t)), .5 * (ndtr(t) + ndtr(h)))
        second = owens_t(h, (t * inv + slope * threshold) / h)
        positive = first - owens_t(t, threshold / t) - second
        positive = np.where(h == 0., .5 * ndtr(t) - owens_t(t, rate), positive)
        point = ndtr(-t) * ndtr(delta)
        # Constrain rounding by the full, unmodified Gaussian CDF. Replacing
        # negative amplitudes only decreases this probability for rate >= 0.
        upper = np.where(rate >= 0., ndtr(h), 1.)
        lower = np.where(rate >= 0., point, ndtr(h))
    return np.minimum(upper, np.maximum(lower, positive + point))


def _weighted_interval(low, high, slope, offset):
    """Log integral of phi(z) erfcx(|slope*z-offset|/sqrt(2))/2.

    Split at zero and measure from the endpoint of larger Gaussian
    density. Stop after a log-density drop of 48. The remaining factor
    varies smoothly here since abs(slope) <= 1 and each interval lies
    on just one side of the cusp.
    """
    total = np.full_like(low, -np.inf)
    nodes, w = _finite(40)
    for sign, a, b in ((1., low, high), (-1., -high, -low)):
        a = np.maximum(a, 0.)
        active = np.flatnonzero(a < b)
        for start in range(0, len(active), 2048):
            i = active[start:start+2048]
            edge = a[i]
            width = np.minimum(b[i]-edge, 96./(np.hypot(edge, np.sqrt(96.))+edge))
            u = width[:, None]*(.5*nodes+.5)
            v = slope[i, None]*(edge[:, None]+u)*sign-offset[i, None]
            f = np.exp(-u*(edge[:, None]+.5*u))*erfcx(np.abs(v)/np.sqrt(2.))
            piece = np.log(width)+np.log((.25*_PHI)*(f@w))-.5*edge**2
            total[i] = np.logaddexp(total[i], piece)
    return total


def _rare_flux(t, r, a, inv, slope, h):
    """Evaluate small probabilities without differences of Owen T values.

    For X ~ N(t,1) integrate phi(X-t) Phi(a-rX) over positive X.
    On rX > a use erfcx and complete the square. On rX <= a use
    the full Gaussian interval minus a correction at most half its
    size. Finally add the discrete contribution from X <= 0.
    """
    # z is the standardized variable after completing the square.
    base = -.5*h*h+np.log(inv)
    origin = -(t*inv+slope*a)
    split = np.maximum(origin, h/r)
    offset = h*inv
    right = _weighted_interval(split, np.full_like(t, np.inf), slope, offset)
    left = _weighted_interval(origin, split, slope, offset)
    active = base+np.where(r > 0., right, left)
    correction = base+np.where(r > 0., left, right)
    # Gaussian probability of X > 0 and rX <= a. For an arbitrarily
    # narrow interval starting at zero, retain its width explicitly.
    width = np.maximum(a/r, 0.)
    # Reflect the interval when both ends would be positive.
    flip = width < t
    hi = log_ndtr(np.where(flip, width-t, t))
    lo = log_ndtr(np.where(flip, -t, t-width))
    area = hi+np.log(-np.expm1(lo-hi))
    small = width*(1.+t) < 1.e-5
    approx = np.log(_PHI)+np.log(width)-.5*(.5*width-t)**2
    area = np.where(r > 0., np.where(small, approx, area), log_ndtr(t-width))
    rest = area+np.log1p(-np.minimum(.5, np.exp(correction-area)))
    rest = np.where(np.isneginf(area), -np.inf, rest)
    point = log_ndtr(-t)+log_ndtr(a-r*t)
    return np.logaddexp(np.logaddexp(active, rest), point)


def predictive_logcdf(t, rate, threshold):
    """Log Gaussian measurement CDF for the sampler, allowing any signed cutoff."""
    t, r = np.broadcast_arrays(np.asarray(t, float), np.asarray(rate, float))
    if not (np.isfinite(t).all() and (t > 0.).all() and not np.isnan(r).any() and np.isfinite(threshold)):
        raise ValueError("invalid predictive amplitude, rate or threshold")
    shape = t.shape
    t, r = t.ravel(), r.ravel()
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        inv = 1./np.hypot(1., r)
        slope = np.where(np.isinf(r), np.sign(r), r*inv)
        h = threshold*inv-slope*t
        result = log_ndtr(h)
        # The amplitude reset changes the CDF by at most Phi(-t).
        use = np.flatnonzero((r != 0.) & np.isfinite(r) & (log_ndtr(-t) >= result-32.))
        if len(use):
            p = _signed_probability(t[use], r[use], threshold)
            result[use] = np.log(p)
            k = use[p < 1.e-5]
            if len(k):
                result[k] = _rare_flux(t[k], r[k], threshold, inv[k], slope[k], h[k])
        result[np.isposinf(r)] = -np.inf
        result[np.isneginf(r)] = 0.
    return np.minimum(result, 0.).reshape(shape)


class Grid:
    """Internal compact record for one redshift. Never exposed in a serialized fit."""

    def __init__(self, levels=(), thresholds=True):
        self.parts = []
        self.levels = levels
        self.thresholds = thresholds

    def add(self, w, kept, FF, Ff, live, parts):
        # Drop at most 1e-13 probability in total. Keep the final weights after
        # any ESS adjustment, before sampling the reported posterior.
        use = w > 1.e-13 / len(w)
        k = kept[use]
        weight = w[use]
        weight /= weight.sum()
        i, j, _ = parts(k)
        den, num = FF.ravel()[k], Ff.ravel()[k]
        t = num / np.sqrt(den)
        logm = np.log10(num / den) + np.log10(live[i, j])
        if not (np.isfinite(logm).all() and np.isfinite(t).all() and (t > 0.).all()):
            raise ValueError("invalid amplitude in the fitted grid")
        self.parts.append((1., weight, logm, t))

    def include(self, source, fraction):
        self.parts.extend((fraction * p, w, m, t) for p, w, m, t in source.parts)

    def above(self, cut, sd):
        """Use blocks for the quadrature, including on large low-S/N grids."""
        total = 0.
        for p, w, logm, t in self.parts:
            value = 0.
            for i in range(0, len(w), 8192):
                sl = slice(i, i + 8192)
                value += w[sl] @ _conditional(cut - logm[sl], t[sl], sd)
            total += p * value
        return float(np.clip(total, 0., 1.))

    def quantiles(self, out, distance_sd=0.):
        """Invert the statistical survival function without changing any sampled fields.

        The inverse CDF is ill-conditioned between well-separated modes. If
        moving the probability by 1e-10 allows a shift over 1e-4 dex, report
        that numerical ambiguity instead of an arbitrary value in the gap.
        """
        from scipy.optimize import brentq

        if (not self.levels or not self.parts or out.get("grade_logm") not in ("ok", "weak")
                or out.get("limit_only") or out.get("norm_unresolved")):
            return {}
        sd = np.hypot(out.get("mass_norm_logsd", 0.), distance_sd)
        # A positive amplitude less than 1e-18 times its mode has negligible
        # probability for every Gaussian S/N. Include the replacement atom.
        lo = min(m.min() for _, _, m, _ in self.parts) - 18. - 10.*sd
        hi = max(m.max() + np.logaddexp(0., np.log(12.)-np.log(t.min())) / _LN10
                 for _, _, m, t in self.parts) + 1. + 10.*sd
        values, ambiguous = {}, {}

        cache = {}

        # Solvers can keep a reference cycle around the callback. Pass the
        # potentially large grid as an argument, never capture it in a closure.
        def residual(x, grid, target):
            if x not in cache:
                cache[x] = grid.above(x, sd)
            return cache[x] - target

        def survival(x):
            return residual(x, self, 0.)

        def root(target):
            return float(brentq(residual, lo, hi, args=(self, target), xtol=1.e-11))

        for level in self.levels:
            target = 1. - level
            x = root(target)
            if sd == 0.:
                # A nonpositive amplitude draw is replaced by the model
                # amplitude. Preserve this exact tie at a jump of the CDF.
                for _, _, m, _ in self.parts:
                    point = float(m[np.argmin(abs(m - x))])
                    if (abs(point-x) < 2.e-11 and survival(point) <= target
                            and survival(np.nextafter(point, -np.inf)) >= target):
                        x = point
                        break
            eps = 1.e-10
            if survival(x-1.e-4) <= target+eps or survival(x+1.e-4) >= target-eps:
                ambiguous[level] = [root(target+eps), root(target-eps)]
                values[level] = None
            else:
                values[level] = x
        return dict(logm_grid_quantiles=values, logm_grid_ambiguous=ambiguous)

    def evaluate(self, out, cuts, distance_sd=0.):
        """All thresholds at one set of independent, common scatters."""
        if not self.parts:
            raise ValueError("no fitted models for grid integration")
        values = {}
        for key, sys in (("p_logm_above", 0.), ("p_logm_above_sys", out.get("logm_sys"))):
            if sys is None:
                continue
            sd = np.hypot(np.hypot(out.get("mass_norm_logsd", 0.), distance_sd), sys)
            values[key] = {cut: self.above(cut, sd) for cut in cuts}
        return values


def request(method, cuts, grid_quantiles=()):
    if isinstance(method, Grid):
        return method
    if not isinstance(method, str) or method not in ("draws", "grid"):
        raise ValueError("threshold_method must be 'draws' or 'grid'")
    from .measure import _thresholds
    try:
        levels = _thresholds(grid_quantiles)
        if not all(1.e-8 <= p <= 1.-1.e-8 for p in levels):
            raise ValueError
    except ValueError:
        raise ValueError("grid_quantiles needs distinct numeric probabilities in [1e-8, 1-1e-8]") from None
    thresholds = method == "grid" and bool(cuts)
    return Grid(levels, thresholds) if thresholds or levels else None

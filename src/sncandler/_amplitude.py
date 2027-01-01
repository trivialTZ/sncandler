"""Independent finite-range stellar mass integrations, conditional on a fixed flux grid.

Integrate each stellar shape in living mass using the same measured
fluxes and limits as hostsed. No fitted posterior weights, demographic
priors, normalization approximation or effective model count floor.
"""
from copy import copy
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, roots_legendre

_MAX_PANELS = 4096
_LN10 = np.log(10.)


def check(bounds):
    """Validate a pair of finite bounds in log10 solar masses."""
    v = np.asarray(bounds)
    if v.shape != (2,) or v.dtype.kind not in "fiu" or not np.isfinite(v).all() or not v[0] < v[1]:
        raise ValueError("amplitude_bounds must be a finite increasing pair in log10 solar masses")
    return tuple(map(float, v))


@lru_cache(maxsize=2)
def _rule(order):
    x, w = roots_legendre(order)
    return (x+1.)*.5, w*.5


def _logcdf(x):
    """Fast log Phi on the central range and stable logs in both tails."""
    tail = (x < -34.) | (x > 5.)
    if tail.all():
        return log_ndtr(x)
    y = ndtr(x)
    if tail.any():
        y[tail] = 1.
        np.log(y, out=y)
        y[tail] = log_ndtr(x[tail])
        return y
    return np.log(y, out=y)


class _Grid:
    """Likelihood coefficients for a vector of equally weighted stellar shapes."""

    def __init__(self, rates, t, chi2, ceilings, nsigma):
        self.rates = rates
        self.positive = np.maximum(t, 0.)
        self.negative = np.minimum(t, 0.)
        self.peak = -.5*np.maximum(0., chi2-self.positive**2)
        self.ceilings = ceilings
        self.nsigma = nsigma

    def _envelope(self, rows, bounds):
        """Bound each shape above in likelihood and below in integrated weight."""
        lo, hi = bounds
        r = self.rates[rows]
        t = self.positive[rows]
        u = self.negative[rows]
        peak = self.peak[rows]
        n = self.nsigma
        limits = [c[rows] for c in self.ceilings]
        # Choose a useful trial mass using a quadratic penalty for each
        # exceeded limit. Visit the most restrictive positive limit first.
        # Neither bound requires an exact optimum.
        num, den = t*r, r*r
        ordered = np.sort(limits, axis=0)[::-1] if limits else ()
        for c in ordered:
            c = np.where(c*num > n*den, c, 0.)
            num += n*c
            den += c*c
        mass = np.divide(num, den, out=np.zeros_like(num), where=den > 0.)
        mass = np.clip(mass, 10.**lo, 10.**hi)
        upper = peak
        if limits:
            # For ANY h >= 0, log Phi(n-c*M) <= h*(n-c*M)+h**2/2.
            # Choose h at the trial mass, then maximize this quadratic
            # envelope of the joint likelihood over all M >= 0.
            slope = np.zeros_like(r)
            const = np.zeros_like(r)
            for c in limits:
                h = np.maximum(c*mass-n, 0.)
                slope += h*c
                const += h*(n+.5*h)
            step = np.minimum(t, np.divide(slope, r, out=np.zeros_like(r), where=r > 0.))
            loss = step*(t-.5*step)
            margin = 1.e-12*(1.+loss+const)
            upper = peak+np.minimum(0., const-loss+margin)
        # Take a short interval near the trial mass. The measured
        # Gaussian is bounded below by its smaller endpoint value, and
        # each limit by the value at its least favourable endpoint.
        width = np.minimum(.25/(1.+t), hi-lo)
        a = np.clip(np.log10(mass)-width*.5, lo, hi-width)
        b = np.minimum(a+width, hi)
        left, right = 10.**a, 10.**b
        x, y = left*r, right*r
        floor = peak+np.minimum(u*x-.5*(x-t)**2, u*y-.5*(y-t)**2)
        for c in limits:
            floor += log_ndtr(n-np.maximum(left*c, right*c))
        # Both log and linear priors have density >= 10**(a-hi) in
        # the scaled log-mass coordinates used by panel().
        return upper, floor+np.log(b-a)+(a-hi)*_LN10

    def prune(self, bounds):
        """Skip shapes whose combined weight is negligible under BOTH priors."""
        size = self.rates.size
        if size < 64:
            return self
        try:
            upper = np.empty(size)
            floor = -np.inf
            for start in range(0, size, 65536):
                rows = slice(start, start+65536)
                upper[rows], lower = self._envelope(rows, bounds)
                floor = np.logaddexp(floor, logsumexp(lower))
            # At most N discarded shapes, each contributing at most
            # exp(-32)/N times a lower bound on the total integral.
            cut = floor-32.-np.log(size)-np.log(bounds[1]-bounds[0])
            keep = ~(upper < cut)
            if not np.isfinite(cut) or keep.all() or not keep.any():
                return self
        except FloatingPointError:
            return self
        grid = copy(self)
        for key in ("rates", "positive", "negative", "peak"):
            setattr(grid, key, getattr(self, key)[keep])
        grid.ceilings = [c[keep] for c in self.ceilings]
        return grid

    def upper(self, low, high):
        """Log upper bound on each shape over a closed interval of mass.

        Maximize the measured Gaussian on the interval, then bound each
        limit factor at whichever endpoint gives it the largest value.
        """
        a, b = 10.**low, 10.**high
        x = np.clip(self.positive, a*self.rates, b*self.rates)
        value = self.peak-.5*(x-self.positive)**2+self.negative*x
        for c in self.ceilings:
            value += _logcdf(self.nsigma-np.minimum(a*c, b*c))
        return value

    def density(self, rows, mass):
        """Log likelihood at a vector of linear living masses."""
        x = self.rates[rows, None]*mass
        z = self.peak[rows, None]-.5*(x-self.positive[rows, None])**2+self.negative[rows, None]*x
        for c in self.ceilings:
            z += _logcdf(self.nsigma-c[rows, None]*mass)
        return z

    def panel(self, low, high, end, upper):
        """Compare two Gauss rules, checking each shape for an unseen peak."""
        lead = upper.argmax()
        peak = upper[lead]
        if not np.isfinite(peak):
            return None
        # A trial spanning many Gaussian widths will usually have to
        # split. Try its children directly. No weight is discarded.
        if self.positive[lead] > 3. and (10.**high-10.**low)*self.rates[lead] > 5.:
            return None
        active = np.flatnonzero(upper >= peak-48.-np.log(upper.size))
        x0, w0 = _rule(10)
        x, w = _rule(20)
        nodes = low+(high-low)*np.r_[x0, x]
        mass = np.power(10., nodes)
        # Scale the linear-mass prior locally to keep the two rules comparable.
        relative = np.power(10., nodes-high)
        c = np.column_stack([w0, w0*relative[:len(w0)]])
        f = np.column_stack([w, w*relative[len(w0):]])
        error, ambiguous = np.zeros(2), np.zeros(2)
        marginal = np.zeros(len(nodes))
        for start in range(0, len(active), 8192):
            k = active[start:start+8192]
            z = np.exp(self.density(k, mass)-peak)
            marginal += z.sum(axis=0)
            basic = z[:, :len(w0)] @ c
            fine = z[:, len(w0):] @ f
            error += np.abs(fine-basic).sum(axis=0)
            # Both rules could miss a peak much narrower than their
            # node spacing. Split if such terms might affect the sum.
            ceiling = np.exp(upper[k, None]-peak)
            ambiguous += np.where(ceiling > 32.*fine, ceiling, 0.).sum(axis=0)
        weights = marginal[len(w0):, None]*f
        total = weights.sum(axis=0)
        if not np.all(total > 0.) or np.any((error+ambiguous) > 2.e-10*total):
            return None
        scale = peak+np.log(high-low)+np.array([0., (high-end)*_LN10])
        return nodes[len(w0):], weights, scale

    def integrate(self, bounds, thresholds):
        """Refine the intervals with the largest possible contribution first."""
        left, end = bounds
        queue, accepted = [], []
        log_norm = np.full(2, -np.inf)
        omit = np.log(1.e-12/_MAX_PANELS)

        def add(low, high):
            ceiling = self.upper(low, high)
            log_area = logsumexp(ceiling)+np.log(high-low)
            if np.isfinite(log_area):
                heappush(queue, (-float(log_area), low, high))
            elif log_area != -np.inf:
                raise FloatingPointError("nonfinite likelihood envelope")

        breaks = sorted({left, end, *(cut for cut in thresholds if left < cut < end)})
        for lo, hi in zip(breaks, breaks[1:]):
            add(lo, hi)
        count = 0
        while queue:
            count += 1
            if count > _MAX_PANELS:
                return None
            negative, lo, hi = heappop(queue)
            ceiling = -negative+np.array([0., (hi-end)*_LN10])
            if np.all(ceiling < log_norm+omit):
                continue
            piece = self.panel(lo, hi, end, self.upper(lo, hi))
            if piece is None:
                mid = .5*(lo+hi)
                if not lo < mid < hi:
                    return None
                add(lo, mid)
                add(mid, hi)
                continue
            nodes, weights, scale = piece
            accepted.append((lo, nodes, weights, scale))
            log_norm = np.logaddexp(log_norm, scale+np.log(weights.sum(axis=0)))
        if not np.isfinite(log_norm).all():
            return None
        summaries = {}
        for k, name in enumerate(("log", "linear")):
            base = max(s[k] for _, _, _, s in accepted)
            samples = np.concatenate([x for _, x, _, _ in accepted])
            weight = np.array([w[:, k]*np.exp(s[k]-base) for _, _, w, s in accepted])
            weight /= weight.sum()
            mean = float(weight.ravel() @ samples)
            sd = float(np.sqrt(weight.ravel() @ (samples-mean)**2))
            low = np.array([a[0] for a in accepted])
            cuts = {v: (1. if v <= left else 0. if v >= end else
                        float(np.clip(weight[low >= v].sum(), 0., 1.))) for v in thresholds}
            summaries[name] = dict(mean_logm=mean, sd_logm=sd, p_above=cuts)
        return summaries, log_norm, count


def integrate(FF, Ff, chi2_none, live, F_lim, sl, n_sigma_limit, bounds, thresholds):
    """Evaluate the two mass priors on one uniform stellar grid.

    FF and Ff are the whitened flux normal equations per formed mass.
    Convert to living mass before integrating. Zero response gives a
    constant likelihood for the measured fluxes. Negative projections
    contribute a decreasing likelihood over positive mass.
    """
    bounds = check(bounds)
    cuts = tuple(map(float, thresholds))
    ff, f = np.asarray(FF, float).ravel(), np.asarray(Ff, float).ravel()
    live = np.asarray(live, float).ravel()
    out = dict(status="unavailable", bounds=list(bounds), n_models=ff.size, n_limits=len(sl),
               shape_weights="uniform", distance="fixed")
    if not (ff.size and live.size and ff.size % live.size == 0 and ff.shape == f.shape
            and np.isfinite(ff).all() and np.isfinite(f).all() and np.all(ff >= 0.)
            and not np.any((ff == 0.) & (f != 0.)) and np.isfinite(live).all() and np.all(live > 0.)
            and np.isfinite(chi2_none) and chi2_none >= 0. and len(sl) == len(F_lim)
            and np.isfinite(n_sigma_limit) and n_sigma_limit > 0.):
        return out
    if bounds[0] < -300. or bounds[1] > 300.:
        return out
    survival = np.repeat(live, ff.size//live.size)
    root = np.sqrt(ff)
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise", under="ignore"):
            t = np.divide(f, root, out=np.zeros_like(f), where=root > 0.)
            rates = root/survival
            ceilings = []
            for response, sigma in zip(F_lim, sl):
                v = np.asarray(response, float).ravel()
                if not (v.shape == ff.shape and np.isfinite(v).all() and 0. < sigma < np.inf):
                    return out
                ceilings.append(v/survival/sigma)
            measured = _Grid(rates, t, chi2_none, [], n_sigma_limit).prune(bounds)
            joint = _Grid(rates, t, chi2_none, ceilings, n_sigma_limit).prune(bounds) if ceilings else measured
            base = measured.integrate(bounds, cuts)
            full = joint.integrate(bounds, cuts) if ceilings else base
    except (OverflowError, FloatingPointError):
        return out
    if base is None or full is None:
        return dict(out, status="unresolved")
    if np.any(full[1]-base[1] > 1.e-7):
        return dict(out, status="unresolved")
    for k, name in enumerate(("log", "linear")):
        out[name] = dict(measured=base[0][name], joint=full[0][name],
                         log_p_limits=float(min(0., full[1][k]-base[1][k])))
    return dict(out, status="finite", panels_measured=base[2], panels_joint=full[2],
                models_measured=measured.rates.size, models_joint=joint.rates.size)

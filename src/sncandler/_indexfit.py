"""Likelihood of fibre indices with one shared stellar velocity dispersion."""

from functools import lru_cache

import numpy as np
from scipy.special import erf


@lru_cache(maxsize=1)
def _legendre():
    return np.polynomial.legendre.leggauss(10)


def _dispersion_nodes(centre, error, knots):
    """Normal distribution conditional on the library. Split at every interpolation knot."""
    if not knots[0] <= centre <= knots[-1]:
        raise ValueError("sigma_kms with uncertainty must lie inside the index grid")
    with np.errstate(over="ignore"):
        x = (knots - centre) / error
    support = .5 * (erf(x[-1] / np.sqrt(2.)) - erf(x[0] / np.sqrt(2.)))
    # Integrate in standard deviations even for very small errors. Beyond
    # ten standard deviations the omitted prior mass is below 2e-23.
    cuts = np.unique(np.clip(x, -10., 10.))
    g, w = _legendre()
    nodes, weights = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        edges = np.linspace(a, b, 1 + int(np.ceil((b - a) / 3.)))
        half = .5 * np.diff(edges)[:, None]
        t = edges[:-1, None] + half * (g + 1.)
        nodes.append(t.ravel())
        weights.append((half * w * np.exp(-.5 * t**2)).ravel())
    sigma = np.clip(centre + error * np.concatenate(nodes), knots[0], knots[-1])
    p = np.concatenate(weights)
    return sigma, p / p.sum(), float(support)


class IndexLikelihood:
    """A fixed dispersion, a linearized common prior, or a measured dispersion with error.

    Each prediction has shape (number of indices, number of templates). Evaluate one
    dispersion at a time so the whole grid of predictions need not fit in memory.
    """

    def __init__(self, terms, measurement, floors, grid, sigma_kms, sigma_kms_err, flags):
        self.names = [k for k, _, _ in terms]
        self.obs = np.array([v for _, v, _ in terms])[:, None]
        self.err = np.array([e for _, _, e in terms])[:, None]
        self.whiten = None
        if measurement is None:
            self.noise = np.diag(self.err[:, 0]**2)
        else:
            raw = measurement.loc[self.names, self.names].to_numpy()
            self.noise = raw + np.diag([floors[k]**2 for k in self.names])
            try:
                self.whiten = np.linalg.solve(np.linalg.cholesky(self.noise), np.eye(len(terms)))
            except np.linalg.LinAlgError as exc:
                raise ValueError("index_cov is numerically singular even with model floors") from exc

        knots = np.asarray(getattr(grid, "sigma", (0., 75., 150., 225., 300.)), float)
        error = 0. if sigma_kms_err is None else float(sigma_kms_err)
        if not 0. <= error < np.inf:
            raise ValueError("sigma_kms_err must be finite and nonnegative")
        centre = np.nan if sigma_kms is None else float(sigma_kms)
        self.support = None
        if error > 0.:
            self.method = "truncated_normal"
            self.nodes, self.prob, self.support = _dispersion_nodes(centre, error, knots)
            if self.support < .975:
                flags.append(dict(code="sigma_grid_edge", text=f"The index grid covers {self.support:.1%} of the dispersion distribution. "
                                  "The fit is conditional on that range.", level="check"))
        elif 0. <= centre < np.inf:
            self.method = "fixed"
            self.nodes, self.prob = np.array([np.clip(centre, knots[0], knots[-1])]), np.ones(1)
            if self.nodes[0] != centre:
                flags.append(dict(code="sigma_grid_edge", text=f"Stellar dispersion clipped to {self.nodes[0]:g} km/s at the library edge.", level="check"))
        else:
            if not np.isnan(centre):
                flags.append(dict(code="invalid_sigma_kms", text="Invalid stellar dispersion. Using the unknown-dispersion prior.", level="check"))
            self.method = "linear_prior"
            self.nodes, self.prob = np.array([75., 225.]), np.array([.5, .5])

    def _white(self, values):
        return values / self.err if self.whiten is None else self.whiten @ values

    def loglike(self, predictions):
        """Log likelihood relative to the common measurement and floor normalization."""
        if self.method == "linear_prior":
            # A single Gaussian nuisance gives I + u u^T after whitening.
            lo, hi = predictions
            r, u = self._white(self.obs - .5 * (lo + hi)), self._white(.5 * (hi - lo))
            rr, ru, uu = (np.sum(x, axis=0) for x in (r * r, r * u, u * u))
            return -.5 * (rr - ru**2 / (1. + uu) + np.log1p(uu))
        if self.method == "fixed":
            model, = predictions
            return -.5 * np.sum(self._white(self.obs - model)**2, axis=0)
        total = -np.inf
        for p, model in zip(self.prob, predictions, strict=True):
            lw = -.5 * np.sum(self._white(self.obs - model)**2, axis=0)
            total = np.logaddexp(total, np.log(p) + lw)
        return total

    def diagnostics(self, predictions):
        """Predictive moments at the best template. The likelihood uses the full mixture."""
        pred = np.stack(list(predictions))
        values = pred[:, :, 0]
        mean = self.prob @ values
        delta = values - mean
        total = self.noise + (delta.T * self.prob) @ delta
        residual = self.obs[:, 0] - mean
        pull = residual / np.sqrt(np.diag(total))
        out = dict(index_model_best=dict(zip(self.names, mean.tolist())), index_pull_best=dict(zip(self.names, pull.tolist())),
                   index_cov_order=self.names, index_cov_best=total.tolist(), index_loglike_best=float(self.loglike(pred)[0]),
                   index_chi2_best=float(residual @ np.linalg.solve(total, residual)), index_sigma_method=self.method)
        if self.support is not None:
            out["index_sigma_support"] = self.support
        return out

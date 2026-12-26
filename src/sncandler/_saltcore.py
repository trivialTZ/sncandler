"""Band fluxes of a SALT2 or SALT3 surface with their derivatives and model errors, and the least squares on them.

A surface is two tables, M0 and M1, over rest phase and wavelength:  F = x0 (M0 + x1 M1) 10^(-0.4 c CL).  Between its nodes snfit, sncosmo and SNANA's
SALT2 code use a cubic convolution over four nodes in each direction, and plain linear interpolation in both when either lies in the outermost cell.
The interpolation is linear in the table, so the integral over a passband can be done first, on the nodes in phase: one vector of 71 numbers per band
and table.  Date, amplitude and width then cost four products per point, and only the colour needs a new integral.  The numbers are those of
sncosmo.Model.bandflux to round-off (tests/test_saltcore.py), with exact derivatives.  Nothing here imports sncosmo.
"""
from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

HC = 1.9864458571489286e-08      # erg A, as in sncosmo
SPACING = 5.0                    # A, observer frame, step of the integrals over a passband
_LN = 0.4 * np.log(10)


def _cell(nodes, v):
    """(cell, position in it from 0 to 1, whether the cell takes the cubic kernel, whether v lies on the table)."""
    i = np.clip(np.searchsorted(nodes, v, side="right") - 1, 0, len(nodes) - 2)
    return i, (v - nodes[i]) / (nodes[i + 1] - nodes[i]), (i > 0) & (i < len(nodes) - 2), (v >= nodes[0]) & (v <= nodes[-1])


def _cubic(u):
    """Weights of the nodes i-1, i, i+1, i+2 (last axis)."""
    return np.stack([u * (u * (1 - 0.5 * u) - 0.5), u * u * (1.5 * u - 2.5) + 1, u * (u * (2 - 1.5 * u) + 0.5), u * u * (0.5 * u - 0.5)], -1)


def _cubic_slope(u):
    return np.stack([u * (2 - 1.5 * u) - 0.5, u * (4.5 * u - 5), u * (4 - 4.5 * u) + 0.5, u * (1.5 * u - 1)], -1)


def _linear(u):
    o = np.zeros_like(u)
    return np.stack([o, 1 - u, u, o], -1)


class _Table:
    """Tables over one grid of phase and wavelength, for the errors: values at one wavelength per band, then along phase.  values: (tables, phases, wavelengths)."""

    def __init__(self, phase, wave, values):
        self.phase, self.wave, self.values = phase, wave, values

    def at_wave(self, wave):
        i, u, cubic, on = _cell(self.wave, np.asarray(wave, float))
        j = np.clip(i[:, None] + np.arange(-1, 3), 0, len(self.wave) - 1)
        full, line = (np.einsum("tpbk,bk->tbp", self.values[:, :, j], w(u) * on[:, None]) for w in (_cubic, _linear))
        return full, line, cubic

    def along(self, cut, band, phase):
        """(tables, points) from the result of at_wave."""
        full, flat, cubic = cut
        i, u, k, on = _cell(self.phase, phase)
        k = k & cubic[band]
        j = np.clip(i[:, None] + np.arange(-1, 3), 0, len(self.phase) - 1)
        out = np.sum(full[:, band[:, None], j] * _cubic(u), 2)
        if not k.all():
            out = np.where(k, out, np.sum(flat[:, band[:, None], j] * _linear(u), 2))
        return out * on


class Surface:
    """Tables of a SALT2 or SALT3 surface.

    m0, m1, v00, v11, v01, scale     (phase, wave, values); scale is None for SALT3, whose variances are in squared flux instead of relative
    colour_law, dispersion           functions of the rest wavelength in A
    """

    def __init__(self, m0, m1, v00, v11, v01, scale, colour_law, dispersion):
        if not all(np.array_equal(a, b) for a, b in zip(m0[:2], m1[:2])):
            raise ValueError("the two tables M0 and M1 of the surface must share their phases and wavelengths")
        self.phase, self.wave = m0[:2]
        self.both = np.vstack([m0[2], m1[2]])                         # M0 over M1: (2 phases, wavelengths)
        if not all(np.array_equal(a, b) and np.array_equal(a, c) for a, b, c in zip(v00[:2], v11[:2], v01[:2])):
            raise ValueError("the three tables of variances of the surface must share their phases and wavelengths")
        self.variance = _Table(*v00[:2], np.stack([v00[2], v11[2], v01[2]]))
        self.scale = None if scale is None else _Table(*scale[:2], scale[2][None])
        self.colour_law, self.dispersion = colour_law, dispersion
        self._curves, self._settings = OrderedDict(), OrderedDict()

    def _curve(self, band, dust):
        """Observed wavelengths of a passband, transmission times wavelength, and Milky Way extinction in mag for E(B-V) = 1."""
        key = (band, dust[0])
        if key not in self._curves:
            lo, hi = band.minwave(), band.maxwave()
            step = (hi - lo) / int(np.ceil((hi - lo) / SPACING))
            wave = np.arange(lo + 0.5 * step, hi, step)
            self._curves[key] = wave, wave * band(wave) * step, dust[1](wave), float(band.wave_eff), lo, hi
            if len(self._curves) > 400:
                self._curves.popitem(last=False)
        return self._curves[key]

    def at(self, bands, z, ebv, dust):
        """Everything that does not depend on the supernova: bands (a tuple of passbands) at redshift z behind E(B-V) = ebv.
        dust = (key, function): extinction in mag at observed wavelengths for E(B-V) = 1."""
        key = (bands, float(z), float(ebv), dust[0])
        s = self._settings.get(key)
        if s is None:
            s = self._settings[key] = _Setting(self, [self._curve(b, dust) for b in bands], float(z), float(ebv), bands)
            if len(self._settings) > 64:
                self._settings.popitem(last=False)
        return s


class _Setting:
    def __init__(self, surface, curves, z, ebv, bands):
        self.surface, self.z = surface, z
        for c, b in zip(curves, bands):
            if c[4] < surface.wave[0] * (1 + z) or c[5] > surface.wave[-1] * (1 + z):
                raise ValueError(f"bandpass {b.name!r} [{c[4]:.6g}, .., {c[5]:.6g}] outside spectral range [{surface.wave[0] * (1 + z):.6g}, .., {surface.wave[-1] * (1 + z):.6g}]")
        n = [len(c[0]) for c in curves]
        band, rest = np.repeat(np.arange(len(curves)), n), np.concatenate([c[0] for c in curves]) / (1 + z)
        light = np.concatenate([c[1] for c in curves])
        self.law = -_LN * surface.colour_law(rest)
        self.weight = light * 10 ** (-0.4 * ebv * np.concatenate([c[2] for c in curves])) / (HC * (1 + z))
        i, u, cubic, _ = _cell(surface.wave, rest)
        j = np.clip(i[:, None] + np.arange(-1, 3), 0, len(surface.wave) - 1)
        self._size = len(curves), len(surface.wave)
        self._node = (band[:, None] * len(surface.wave) + j).ravel()
        self._full, self._line, self._edge = _cubic(u) * cubic[:, None], _linear(u), None if cubic.all() else _linear(u) * ~cubic[:, None]
        self._span = [(j[band == b].min(), j[band == b].max() + 1) for b in range(len(curves))]
        self._last, self._spot = (None, False, False), (None, None)
        self._light, self._of, self._wave_eff, self._errors = light, band, np.array([c[3] for c in curves]) / (1 + z), None

    def _integrals(self, q, w):
        """Integral of q times M0 and M1 over each band on the nodes in phase: (bands, 2 phases)."""
        W = np.bincount(self._node, (q[:, None] * w).ravel(), self._size[0] * self._size[1]).reshape(self._size)
        return np.array([self.surface.both[:, a:b] @ W[k, a:b] for k, (a, b) in enumerate(self._span)])

    def _tables(self, c, slope, outer):
        """Integrals at colour c.  First axis: value, then derivative in c if slope.  Second: cubic, wavelengths of the outer cells, all linear (if outer)."""
        key, last = (c, slope, outer), self._last                             # one local pair: another thread may put its own colour there meanwhile
        if last[0] != key:
            q = self.weight * np.exp(c * self.law)
            kinds = [self._full, self._edge, self._line if outer else None]
            self._last = last = key, [[None if w is None else self._integrals(x, w) for w in kinds] for x in ((q, q * self.law) if slope else (q,))]
        return last[1]

    def _place(self, phase):
        spot = self._spot
        if spot[0] is not phase:                                       # the flux, its errors and the next colour are asked at the same phases
            i, u, cubic, on = _cell(self.surface.phase, phase)
            n = len(self.surface.phase)
            self._spot = spot = phase, (np.clip(i[:, None] + np.arange(-1, 3), 0, n - 1), u, cubic, on, self.surface.phase[i + 1] - self.surface.phase[i], (_cubic(u), _linear(u)))
        return spot[1]

    @staticmethod
    def _read(tables, band, at, cubic, w_cubic, w_line, n):
        """(M0, M1) integrals at the points: the three kinds of tables put together along phase."""
        full, edge, line = tables
        out = []
        for shift in (0, n):
            j = at + shift
            v = np.sum(full[band, j] * w_cubic, 1)
            if edge is not None:
                v += np.sum(edge[band, j] * w_line, 1)
            out.append(v if line is None else np.where(cubic, v, np.sum(line[band, j] * w_line, 1)))
        return out

    def flux(self, band, phase, x0, x1, c, slopes=False):
        """Photons / s / cm2 in the bands with numbers `band` at rest phases; with slopes also the derivatives in phase, x0, x1 and c."""
        at, u, cubic, on, step, w = self._place(phase)
        n, band = len(self.surface.phase), band[:, None]
        tables = self._tables(float(c), slopes, not cubic.all())
        f0, f1 = self._read(tables[0], band, at, cubic, *w, n)
        shape = (f0 + x1 * f1) * on
        if not slopes:
            return x0 * shape
        o = np.zeros_like(u)
        d0, d1 = self._read(tables[0], band, at, cubic, _cubic_slope(u), np.stack([o, o - 1, o + 1, o], -1), n)
        c0, c1 = self._read(tables[1], band, at, cubic, *w, n)
        return x0 * shape, x0 * (d0 + x1 * d1) * on / step, shape, x0 * f1 * on, x0 * (c0 + x1 * c1) * on

    def errors(self, band, phase, x1):
        """(v, k): relative model error of each point that follows the phase, as a variance, and the relative error constant in phase.
        SALT2: variance of the tables times the scale and (F0 / F)^2; a negative variance is 1e-4, as in snfit.  SALT3: the variance is in squared flux and
        is divided by the mean flux of the band; where the kernel makes it negative beside a jump of the table it is taken linearly between the two days,
        with a floor of 1 per cent of the flux.  A band without positive flux gets 10000."""
        s = self.surface
        if self._errors is None:
            grey = self._light / np.bincount(self._of, self._light)[self._of]
            kinds = [self._full, self._edge, self._line]
            self._errors = ([None if w is None else self._integrals(grey, w) for w in kinds], s.variance.at_wave(self._wave_eff),
                            None if s.scale is None else s.scale.at_wave(self._wave_eff), np.array([float(s.dispersion(w)) for w in self._wave_eff]))
        tables, cut, scale, k = self._errors
        at, u, cubic, on, _, w = self._place(phase)
        f0, f1 = self._read(tables, band[:, None], at, cubic, *w, len(s.phase))
        total, mix = (f0 + x1 * f1) * on, np.array([1, x1 * x1, 2 * x1])
        v = mix @ s.variance.along(cut, band, phase)
        with np.errstate(divide="ignore", invalid="ignore"):
            if scale is not None:
                v = np.where(v < 0, 1e-4, v) * (f0 / total) ** 2 * s.scale.along(scale, band, phase)[0] ** 2
            else:
                bad, v = v < 0, v / total ** 2
                if bad.any():
                    i, w, _, _ = _cell(s.variance.phase, phase)
                    a, b = (np.clip(mix @ s.variance.along(cut, band, s.variance.phase[j]), 0, None) for j in (i, i + 1))
                    v = np.where(bad, np.maximum(((1 - w) * a + w * b) / total ** 2, 1e-4), v)
        return np.where(total > 0, v, 1e4), k[band]


class Light:
    """The points of one light curve: model flux, derivatives and model covariance for parameters (t0, x0, x1, c).

    filters, nights   numbers per point: points of one filter share the error constant in phase, points of one filter and night all of it"""

    def __init__(self, setting, band, time, scale, filters, nights):
        self.setting, self.band, self.time, self.scale = setting, band, time, scale
        self._filters, self._nights, self._shared, self._when = filters, nights, None, (None, None)

    def _phase(self, t0):
        when = self._when
        if when[0] != t0:
            self._when = when = t0, (self.time - t0) / (1 + self.setting.z)
        return when[1]

    def flux(self, p):
        return self.scale * self.setting.flux(self.band, self._phase(p[0]), *p[1:])

    def slopes(self, p):
        """(flux, matrix of its derivatives in t0, x0, x1, c)."""
        f, dp, *rest = self.setting.flux(self.band, self._phase(p[0]), *p[1:], slopes=True)
        return self.scale * f, self.scale[:, None] * np.stack([-dp / (1 + self.setting.z), *rest], 1)

    def relative(self, p):
        """Relative covariance of the model errors."""
        v, k = self.setting.errors(self.band, self._phase(p[0]), p[2])
        if self._shared is None:                                            # made once, and only for a covariance: 3,000 visits have 9 million pairs
            same = np.equal.outer(self._filters, self._filters)
            self._shared = same, same & np.equal.outer(self._nights, self._nights)
        v = np.sqrt(v)
        return self._shared[0] * np.outer(k, k) + self._shared[1] * np.outer(v, v)

    def covariance(self, p, flux=None):
        f = self.flux(p) if flux is None else flux
        return self.relative(p) * np.outer(f, f)


def inverse(C):
    """Inverse of a covariance matrix, scaled to a unit diagonal first: fluxes of two surveys can differ by 1e10."""
    s = 1 / np.sqrt(np.diag(C))
    R = C * np.outer(s, s)
    try:
        W = np.linalg.inv(R)
        if not np.isfinite(W).all() or (np.diag(W) <= 0).any():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        W = np.linalg.pinv(R, hermitian=True)
    return 0.5 * (W + W.T) * np.outer(s, s)


def least_squares(slopes, y, W, p, low, high, reach, tol=0.01, n=60):
    """Minimum of (y - f)' W (y - f) within limits, from p: Levenberg-Marquardt with derivatives, a parameter on its limit is held while it pushes outwards.

    slopes(p) gives f and df/dp.  reach: largest step per parameter.  Ends when a full step is below tol of the errors, and takes that step.
    Returns (p, chi2, information matrix, converged)."""
    p = np.clip(p, low, high)
    f, J = slopes(p)
    r, damp = y - f, 0.0
    c2 = float(r @ W @ r)
    for _ in range(n):
        WJ = W @ J
        A, g = J.T @ WJ, WJ.T @ r
        if not (np.isfinite(A).all() and np.isfinite(g).all()):
            return p, c2, A, False
        d = np.diag(A)
        free = ~((p <= low) & (g < 0) | (p >= high) & (g > 0)) & (d > 0)
        if not free.any():
            return p, c2, A, True
        s = np.sqrt(d[free])
        B, h, step = (A[np.ix_(free, free)] / np.outer(s, s)), g[free] / s, np.zeros(len(p))
        try:
            V = np.linalg.inv(B)
            step[free] = V @ h / s
            if (np.abs(step[free]) <= tol * np.sqrt(np.abs(np.diag(V))) / s).all():
                return np.clip(p + step, low, high), c2 - float(g @ step), A, True
        except np.linalg.LinAlgError:
            damp = max(damp, 1e-3)
        while True:
            if damp:
                step[free] = np.linalg.solve(B + damp * np.eye(len(h)), h) / s
            step *= min(1.0, float(np.min(reach / np.maximum(np.abs(step), 1e-300))))
            q = np.clip(p + step, low, high)
            f, J = slopes(q)
            rq = y - f
            new = float(rq @ W @ rq)
            if new <= c2:
                break
            damp = max(10 * damp, 1e-3)
            if not damp < 1e8:                                               # no step lowers chi2: p is the minimum to round-off
                return p, c2, A, True
        p, r, c2, damp = q, rq, new, 0.0 if damp < 1e-4 else 0.1 * damp
    return p, c2, A, False


def curvature(slopes, y, W, p, A, step):
    """Half the second derivatives of chi2 at p with W fixed, from differences of the exact gradient over +-step.  Against the information matrix A it
    has the curvature of the model times the residuals.  A itself where that is not positive definite."""
    def gradient(q):
        f, J = slopes(q)
        return -J.T @ (W @ (y - f))
    H = np.array([(gradient(p + e) - gradient(p - e)) / (2 * h) for e, h in zip(np.diag(step), step)])
    H = 0.5 * (H + H.T)
    s = np.sqrt(np.maximum(np.diag(A), 1e-300))
    if not np.isfinite(H).all() or np.linalg.eigvalsh(H / np.outer(s, s))[0] <= 1e-3 * np.linalg.eigvalsh(A / np.outer(s, s))[0]:
        return A
    return H


def fit(slopes, covariance, y, noise, p, low, high, reach, bare=True, tol=0.01):
    """Least squares with a covariance that depends on the solution: noise + covariance(p), held fixed in each pass and taken again until the solution
    moves by less than tol of its errors.  bare: a first pass without the model's errors, which reaches the right minimum from far away.
    Returns SimpleNamespace(p, cov, info, chi2, ok, message); a parameter on its limit has no row in cov (zeros), and the others are for it fixed.
    info: the information matrix of all parameters."""
    low, high, reach = (np.asarray(v, float) for v in (low, high, reach))
    if bare:
        p, _, _, _ = least_squares(slopes, y, inverse(noise), p, low, high, reach, 0.1)
    ok, tail, moved, share = False, 0.0, np.inf, 1.0
    for i in range(60):
        W = inverse(noise + covariance(p))
        q, c2, A, found = least_squares(slopes, y, W, p, low, high, reach, tol)
        free = (q > low) & (q < high) & (np.diag(A) > 0)
        s = np.sqrt(np.where(free, np.diag(A), 1.0))
        try:
            e = np.sqrt(np.diag(np.linalg.inv((A / np.outer(s, s))[np.ix_(free, free)]))) / s[free]
        except np.linalg.LinAlgError:
            return SimpleNamespace(p=q, cov=None, info=A, chi2=c2, ok=False, message="the points do not fix all parameters")
        tail, moved = moved, float(np.max(np.abs(q - p)[free] / e, initial=0.0)) if np.isfinite(e).all() else np.inf
        if found and moved < 2 * tol:
            ok, p = True, q
            break
        if i > 6 and moved > 0.5 * tail:                                     # solutions that take turns, as when the error of a point rises steeply with phase
            share = max(0.7 * share, 0.05)
        p = p + share * (q - p)
    if not ok and not (found and moved < 0.5):
        return SimpleNamespace(p=q, cov=None, info=A, chi2=c2, ok=False, message="the solution and its model errors did not settle")
    info, A = A, curvature(slopes, y, W, p, A, 0.3 * e) if free.all() else A
    cov = np.zeros((len(p), len(p)))
    cov[np.ix_(free, free)] = np.linalg.inv((A / np.outer(s, s))[np.ix_(free, free)]) / np.outer(s[free], s[free])
    return SimpleNamespace(p=p, cov=0.5 * (cov + cov.T), info=info, chi2=c2, ok=True, message="")

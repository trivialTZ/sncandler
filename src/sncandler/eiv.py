"""Tripp standardisation with errors in variables: the likelihood behind standardize.fit_tripp.

An injected step of .050 came back as .0509 on 200 SYNTHETIC replicates, where the naive fit returned .013.

    D = EIVData(y, Sig, None, mu, vpec, L)      # y = (mB, x1, c) per row, L = 0/1 label, probability or continuous host variable
    f = fit(D); e = wald(f["theta"], D)         # values and formula errors
    lr_test(D, "gamma")                         # is there a brightness term, with the host free in the width and colour means?

What the fit does by itself: it moves the bounds on M with the data, so that any magnitude zero point gives the same step; it
works with a standardised L when L is not a 0/1 label or a probability, so that the unit of L does not matter (both checked in
tests/test_eiv.py); it holds what the rows cannot tell (all hosts alike, or alike inside every survey: gamma, delta_x, delta_c) and
returns nan for it, with the reason in 'cannot'.  A parameter that stops at a bound is listed in 'stuck': the numbers of that fit mean nothing.
"""
from __future__ import annotations

_MODEL = """
Per object i (standard Tripp signs, alpha, beta > 0):
    latent   x1*_i ~ N(mu_x + delta_x L_i, sigma_x^2),   c*_i ~ N(mu_c + delta_c L_i, sigma_c^2)   [corr rho, default 0]
    mB_true  = M + mu_th,i - alpha x1*_i + beta c*_i + gamma L_i + eps_i,  eps_i ~ N(0, sigma_int^2 + v_pec,i)
    observed (mB, x1, c)_i = (mB_true, x1*, c*)_i + n_i,  n_i ~ N(0, Sigma_ik) in measurement state k (prob pi_ik)
L_i = 1[logM_i < 10]; gamma > 0 = low-mass hosts fainter at fixed latent (x1, c).
Marginal over the latent pair (closed form, no sampling):
    y_i ~ sum_k pi_ik N(m_i, V_ik),
    m_i  = (M + mu_th,i + gamma L_i - alpha mx_i + beta mc_i,  mx_i,  mc_i),  mx_i = mu_x + delta_x L_i, mc_i = mu_c + delta_c L_i
    V_ik = A S A^T + diag(sigma_int^2 + v_pec,i, 0, 0) + Sigma_ik,  A = [[-alpha, beta], [1, 0], [0, 1]],
           S = [[sigma_x^2, rho sigma_x sigma_c], [rho sigma_x sigma_c, sigma_c^2]].
Optional truncation (single state only): the likelihood is conditioned on lo < c_obs < hi, on lo < x1_obs < hi, or on both,
    nll += sum_i log P_i,  P_i = Phi((hi - mc_i)/t_i) - Phi((lo - mc_i)/t_i),  t_i^2 = sigma_c^2 + Sigma_i[c, c],  the same for x1.
With both, the fraction inside is the product of the two: the correlation of the errors of x1 and c is left out of it.
Analytic gradient; 3 x 3 inverses in closed form. Free parameters (11, or 12 with rho):
    M, alpha, beta, gamma, log sigma_int, mu_x, delta_x, log sigma_x, mu_c, delta_c, log sigma_c [, atanh rho].
With survey= every survey has its own zero point, mean width and mean colour: M, mu_x, mu_c are those of the first survey (sorted),
dM_<survey>, dmu_x_<survey>, dmu_c_<survey> the differences of each other one.  One common mean would not do: with noisy x1 or c the
difference between the surveys then enters delta_x and delta_c, and from there gamma (tests/test_eiv.py).  The likelihood is then the
restricted one, integrated over these means:
    nll += 1/2 sum_s ln det J_s,  J_s = sum of V_i^-1 over survey s;
Under a cut, the inverse covariance B of the measured (x1, c), which is one part of V_i^-1, enters J_s as D B D with
D^2 = variance inside the window / variance, and nll -= sum_s ln Q_s with Q_s = mean of D^2 over survey s, for x1 and for c.
Q_s = d(mean inside the window) / d(mean before the cut): the prior is flat in the mean of the values that were kept.
A prior flat in the mean before the cut has no finite integral.  Without a cut Q_s = 1 and the integral is exact, else Laplace's.
This is done because maximising over three means per survey makes the scatters too small and alpha, beta and gamma too large when surveys are small
(SYNTHETIC, 120 surveys of 5: a step of .050 came back as .068 and alpha .150 as .169, integrated as .049 and .150).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp, ndtr
from scipy.stats import chi2

from .samples import floats, host_key, row_labels

LOG2PI = np.log(2 * np.pi)
NAMES = ('M', 'alpha', 'beta', 'gamma', 'log_sigma_int', 'mu_x', 'delta_x', 'log_sigma_x', 'mu_c', 'delta_c',
         'log_sigma_c')
NAMES_RHO = NAMES + ('atanh_rho',)
BOUNDS = [(-25., -15.), (-1., 1.), (0., 8.), (-1., 1.), (np.log(1e-4), np.log(1.5)), (-5., 5.), (-5., 5.),
          (np.log(1e-2), np.log(5.)), (-1., 1.), (-1., 1.), (np.log(1e-3), np.log(1.))]
BOUND_RHO = (-3., 3.)
BIG = 1e30
EIG_TOL = 1e-4          # room for rounding; the 15 impossible rows of Pantheon+ (4 with no correlation above 1) lie below -1e-3
_TRI = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])          # where element (a, b) stands in the list 11 12 13 22 23 33
PAIRS = ((0, 3), (5, 6), (8, 9))          # (value at L = 0, change with L) for brightness, width, colour


class EIVData:
    """y (n, 3) observed (mB, x1, c); Sig (n, K, 3, 3) measurement covariance per state; logw (n, K) log state
    weights (normalised per row, equal if None); mu (n,) mu_th; vpec (n,) distance variance in mag²; L (n,) low-mass
    indicator; groups (n,) bootstrap groups; trunc (lo, hi) the colour
    window the rows WERE cut to, trunc_x the same for x1; survey (n,) label: one zero point, mean x1 and mean c each.  Rows with nan, with an impossible
    covariance or outside the window are refused by number. For multiple surveys and K > 1, the correction for nuisance
    means uses the state-averaged precision, an approximation to the integral over a mixture."""

    def __init__(self, y, Sig, logw, mu, vpec, L, groups=None, trunc=None, survey=None, trunc_x=None):
        self.y = floats(y)
        Sig = floats(Sig)
        if Sig.ndim == 3:
            Sig = Sig[:, None]
        if Sig.ndim != 4 or Sig.shape[2:] != (3, 3) or not all(Sig.shape[:2]):
            raise ValueError(f'Sig has shape {Sig.shape}, need (n, 3, 3) or (n, K, 3, 3) with rows and measurement states')
        self.Sig = Sig
        self.n, self.K = Sig.shape[:2]
        self.logw = np.full((self.n, self.K), -np.log(self.K))
        if logw is not None:
            lw = floats(logw)
            if lw.shape == (self.n,) and self.K == 1:
                lw = lw[:, None]
            if lw.shape != self.logw.shape:
                raise ValueError(f'logw has shape {lw.shape}, need {self.logw.shape}')
            norm = logsumexp(lw, axis=1)
            _refuse(~np.isfinite(norm), 'have invalid or all-zero measurement-state weights')
            self.logw = lw - norm[:, None]
        self.mu, self.vpec, self.L = floats(mu), floats(vpec), floats(L)
        self.groups = np.arange(self.n).astype(str) if groups is None else host_key(groups, self.n)
        if self.y.shape != (self.n, 3) or any(a.shape != (self.n,) for a in (self.mu, self.vpec, self.L)):
            raise ValueError(f'need y of shape ({self.n}, 3) and mu, vpec, L each of shape ({self.n},)')
        self.surveys, self.sv = (), np.zeros(self.n, int)
        if survey is not None:
            u, self.sv = np.unique(row_labels(survey, self.n, 'survey').astype(str), return_inverse=True)
            self.surveys = tuple(map(str, u))
        ok = np.isfinite(self.y).all(1) & np.isfinite(self.mu) & np.isfinite(self.vpec) & np.isfinite(self.L)
        _refuse(~ok, 'have nan or masked values in mB, x1, c, mu, sigma_mu or the host variable')
        _refuse(self.vpec < 0, 'have negative distance variance')
        check_covariance(Sig)
        self.trunc = self._window(trunc, 2, 'colour')
        self.trunc_x = self._window(trunc_x, 1, 'x1')

    def _window(self, limits, j, name):
        if limits is None:
            return None
        window = floats(limits)
        if window.shape != (2,) or not window[0] < window[1]:
            raise ValueError(f'the {name} window must have two limits with lo < hi')
        if tuple(window) == (-np.inf, np.inf):
            return None
        if self.K != 1:
            raise ValueError('truncation is implemented for the single-state likelihood only')
        _refuse((self.y[:, j] < window[0]) | (self.y[:, j] > window[1]),
                f'have {"a colour" if j == 2 else "an x1"} outside the window {tuple(window)}: the window describes a cut, it does not make it; drop them first')
        return tuple(window)

    def subset(self, idx):
        o = object.__new__(EIVData)
        o.__dict__.update(self.__dict__)
        for a in ('y', 'Sig', 'logw', 'mu', 'vpec', 'L', 'groups', 'sv'):
            setattr(o, a, getattr(self, a)[idx])
        o.n = len(o.mu)
        return o

    def with_host(self, L):
        """The same rows with another host variable."""
        o = object.__new__(EIVData)
        o.__dict__.update(self.__dict__)
        o.L = floats(L)
        if o.L.shape != (self.n,):
            raise ValueError(f'L has shape {o.L.shape}, need ({self.n},)')
        _refuse(~np.isfinite(o.L), 'have nan or masked values in the host variable')
        return o


def _refuse(bad, why):
    if np.any(bad):
        k = np.flatnonzero(bad)
        raise ValueError(f"{len(k)} of {len(bad)} rows {why} (rows {', '.join(map(str, k[:8]))}{', ...' if len(k) > 8 else ''})")


def check_covariance(Sig):
    """Raise ValueError with the row numbers unless every (..., 3, 3) covariance is possible: no negative variance, no correlation
    above 1, no negative eigenvalue (three correlations below 1 can still contradict each other)."""
    Sig = floats(Sig)
    if Sig.shape[-2:] != (3, 3):
        raise ValueError(f'covariance has shape {Sig.shape}, need (..., 3, 3)')
    if Sig.ndim == 2:
        Sig = Sig[None]
    d2 = np.einsum('...ii->...i', Sig)
    over = lambda q: q.any(tuple(range(1, q.ndim)))  # noqa: E731
    _refuse(over(~np.isfinite(Sig)), 'have a non-finite or masked covariance')
    _refuse(over(d2 < 0), 'have a negative variance')
    d = np.sqrt(d2)
    dd = d[..., :, None] * d[..., None, :]
    r = np.where(dd > 0, Sig / np.where(dd > 0, dd, 1.), np.where(np.abs(Sig) > 0, np.inf, 0.))
    _refuse(over(np.abs(r) > 1 + 1e-6), 'have a correlation above 1: released tables do; drop or repair them')
    # The likelihood reads the upper triangle.  Never certify a different matrix by averaging inconsistent triangles.
    _refuse(over(~np.isclose(r, np.swapaxes(r, -1, -2), rtol=1e-7, atol=1e-10)), 'have a covariance that is not symmetric')
    _refuse(over(np.linalg.eigvalsh(.5 * (r + np.swapaxes(r, -1, -2))) < -EIG_TOL),
            'have a covariance that is not positive definite (its correlations contradict each other); drop or repair them')


def _inv3(a11, a12, a13, a22, a23, a33):
    c11 = a22 * a33 - a23 * a23
    c12 = a13 * a23 - a12 * a33
    c13 = a12 * a23 - a13 * a22
    c22 = a11 * a33 - a13 * a13
    c23 = a12 * a13 - a11 * a23
    c33 = a11 * a22 - a12 * a12
    det = a11 * c11 + a12 * c12 + a13 * c13
    return det, c33, (c11, c12, c13, c22, c23, c33)


def _log_window(a, b):
    """log[Phi(b) - Phi(a)] for a < b, stable in both tails."""
    out = np.empty_like(a)
    lo_side = b <= 0
    hi_side = a >= 0
    mid = ~(lo_side | hi_side)
    if np.any(lo_side):
        lb, la = log_ndtr(b[lo_side]), log_ndtr(a[lo_side])
        out[lo_side] = lb + np.log1p(-np.exp(la - lb))
    if np.any(hi_side):
        la, lb = log_ndtr(-a[hi_side]), log_ndtr(-b[hi_side])
        out[hi_side] = la + np.log1p(-np.exp(lb - la))
    if np.any(mid):
        out[mid] = np.log1p(-ndtr(a[mid]) - ndtr(-b[mid]))
    return out


class _Cut:
    """ln of the fraction of a normal law (mean m, variance v) inside a window, for observed x1 (j = 1) or c (j = 2), and what the
    gradient needs.  1 + K = variance inside the window / v; s2 is the latent part of v."""

    def __init__(self, j, window, m, v, s2):
        self.j, self.v, self.t, self.dlt = j, v, np.sqrt(v), s2 / v                       # dlt = d ln t / d ln(latent sigma)
        a, b = (window[0] - m) / self.t, (window[1] - m) / self.t
        self.logP = _log_window(a, b)
        # phi(x) / P evaluated in log space (no underflow far from the window)
        self.ra, self.rb = (np.exp(-.5 * x * x - .5 * LOG2PI - self.logP) for x in (a, b))
        self.a, self.b = np.where(np.isfinite(a), a, 0.), np.where(np.isfinite(b), b, 0.)      # open end of a one-sided cut: lim x phi(x) = 0
        self.dm, self.dls = (self.ra - self.rb) / self.t, (self.a * self.ra - self.b * self.rb) * self.dlt
        self.K = np.maximum(self.a * self.ra - self.b * self.rb - (self.ra - self.rb) ** 2, 1e-12 - 1)          # v d^2 ln P / d m^2

    def _dK(self, da, db, dlp):
        a, b, ra, rb = self.a, self.b, self.ra, self.rb
        dra, drb = -ra * (a * da + dlp), -rb * (b * db + dlp)
        return da * ra + a * dra - db * rb - b * drb - 2 * (ra - rb) * (dra - drb)

    def slopes(self, weight):
        """Derivatives with respect to m and ln(latent sigma), with those of the integral over the survey means: weight times dK."""
        return (self.dm + weight * self._dK(-1 / self.t, -1 / self.t, self.dm),
                self.dls + weight * self._dK(-self.a * self.dlt, -self.b * self.dlt, self.dls))


def unpack(theta, rho_free):
    th = np.asarray(theta, float)
    rho = float(np.tanh(th[11])) if rho_free else 0.
    return th[:11], rho


def param_names(D, rho_free=False):
    return (NAMES_RHO if rho_free else NAMES) + tuple(f'{q}_{u}' for q in ('dM', 'dmu_x', 'dmu_c') for u in D.surveys[1:])


def survey_terms(theta, D):
    """(zero point, mean x1, mean c) of the survey of every row, relative to M, mu_x, mu_c (zeros without survey=)."""
    k = max(len(D.surveys) - 1, 0)
    t = np.asarray(theta, float)[len(theta) - 3 * k:].reshape(3, k)
    return np.column_stack([np.zeros(3), t])[:, D.sv]


def nll_grad(theta, D, rho_free=False, want_grad=True):
    (M, al, be, ga, lsi, mux, dx, lsx, muc, dc, lsc), rho = unpack(theta, rho_free)
    sx2, sc2, si2 = np.exp(2 * lsx), np.exp(2 * lsc), np.exp(2 * lsi)
    sxc = rho * np.sqrt(sx2 * sc2)
    L, (oM, ox, oc) = D.L, survey_terms(theta, D)
    mx = mux + ox + dx * L
    mc = muc + oc + dc * L
    m1 = M + oM + D.mu + ga * L - al * mx + be * mc
    # latent block A S A^T (identical for all objects)
    A = np.array([[-al, be], [1., 0.], [0., 1.]])
    S = np.array([[sx2, sxc], [sxc, sc2]])
    Vl = A @ S @ A.T
    r = np.stack([D.y[:, 0] - m1, D.y[:, 1] - mx, D.y[:, 2] - mc], axis=1)            # (n, 3)
    Sg = D.Sig                                                                       # (n, K, 3, 3)
    a11 = Vl[0, 0] + si2 + D.vpec[:, None] + Sg[:, :, 0, 0]
    a12 = Vl[0, 1] + Sg[:, :, 0, 1]
    a13 = Vl[0, 2] + Sg[:, :, 0, 2]
    a22 = Vl[1, 1] + Sg[:, :, 1, 1]
    a23 = Vl[1, 2] + Sg[:, :, 1, 2]
    a33 = Vl[2, 2] + Sg[:, :, 2, 2]
    det, m2, (c11, c12, c13, c22, c23, c33) = _inv3(a11, a12, a13, a22, a23, a33)
    if np.any(a11 <= 0) or np.any(m2 <= 0) or np.any(det <= 0) or not np.all(np.isfinite(det)):
        return (BIG, np.zeros(len(theta))) if want_grad else BIG
    r1, r2, r3 = r[:, 0:1], r[:, 1:2], r[:, 2:3]
    u1 = (c11 * r1 + c12 * r2 + c13 * r3) / det
    u2 = (c12 * r1 + c22 * r2 + c23 * r3) / det
    u3 = (c13 * r1 + c23 * r2 + c33 * r3) / det
    q = r1 * u1 + r2 * u2 + r3 * u3
    ll = D.logw - .5 * (np.log(det) + q + 3 * LOG2PI)                                # (n, K)
    lmax = ll.max(axis=1, keepdims=True)
    lse = lmax[:, 0] + np.log(np.exp(ll - lmax).sum(axis=1))
    nll = -float(np.sum(lse))
    cuts = [_Cut(j, window, m, v[:, 0], s2) for j, window, m, v, s2 in ((1, D.trunc_x, mx, a22, sx2), (2, D.trunc, mc, a33, sc2)) if window is not None]
    if len(cuts) == 2 and rho_free:
        raise ValueError('a free correlation of x1 and c is not implemented together with cuts in both')
    nll += sum(float(q.logP.sum()) for q in cuts)
    if len(D.surveys) > 1:                                                           # integrate over the means of each survey
        there, w = np.bincount(D.sv) > 0, np.exp(D.logw)                             # a resampled set may lack a survey
        sv = (np.cumsum(there) - 1)[D.sv]
        Vi = [q / det for q in (c11, c12, c13, c22, c23, c33)]                       # upper triangles of the inverse covariances: _TRI
        J = np.array([np.bincount(sv, (q * w).sum(1)) for q in Vi])
        if cuts:
            Si = np.array([[a33, -a23], [-a23, a22]])[..., 0] / (a22 * a33 - a23 ** 2)[:, 0]          # inverse covariance of (x1, c)
            root = np.ones((2, D.n))
            for q in cuts:
                root[q.j - 1] = np.sqrt(1 + q.K)
                q.each = 1 / np.bincount(sv, 1 + q.K)
                nll += float(np.sum(np.log(q.each * np.bincount(sv))))
            root = root[:, None] * root
            more = Si * (root - 1)                                                   # J stays positive definite whatever the cuts are
            J[3:] += [np.bincount(sv, q) for q in (more[0, 0], more[0, 1], more[1, 1])]
        J = np.moveaxis(J[_TRI], 2, 0)
        logdet = np.linalg.slogdet(J)[1]
        nll += .5 * float(logdet.sum())
    if not want_grad:
        return nll
    R = np.exp(ll - lse[:, None])                                                    # responsibilities (n, K)
    ub1, ub2, ub3 = (R * u1).sum(1), (R * u2).sum(1), (R * u3).sum(1)
    # W = V^-1 - u u^T summed over objects and states with responsibilities
    def wsum(cij, ui, uj):
        return float(np.sum(R * (cij / det - ui * uj)))
    W = np.empty((3, 3))
    W[0, 0] = wsum(c11, u1, u1)
    W[0, 1] = W[1, 0] = wsum(c12, u1, u2)
    W[0, 2] = W[2, 0] = wsum(c13, u1, u3)
    W[1, 1] = wsum(c22, u2, u2)
    W[1, 2] = W[2, 1] = wsum(c23, u2, u3)
    W[2, 2] = wsum(c33, u3, u3)
    if len(D.surveys) > 1:
        Jinv = np.moveaxis(np.linalg.inv(J), 0, 2)[:, :, sv]
        for a in range(3):                                                           # sum over rows and states of w V^-1 J^-1 V^-1
            ViJ = [w * sum(Vi[_TRI[a, b]] * Jinv[b, c, :, None] for b in range(3)) for c in range(3)]
            W[a] -= [sum(np.vdot(ViJ[c], Vi[_TRI[c, d]]) for c in range(3)) for d in range(3)]
        if cuts:
            part = Jinv[1:, 1:]
            W[1:, 1:] -= np.einsum('abi,bci,cdi->ad', Si, part * (root - 1), Si)
            half = .5 * (part * Si * root).sum(1)

    def tr(dV):
        return .5 * float(np.sum(W * dV))

    g = np.zeros(len(theta))
    g[0] = -np.sum(ub1)
    dAa = np.array([[-1., 0.], [0., 0.], [0., 0.]])
    dAb = np.array([[0., 1.], [0., 0.], [0., 0.]])
    g[1] = np.sum(mx * ub1) + tr(dAa @ S @ A.T + A @ S @ dAa.T)
    g[2] = -np.sum(mc * ub1) + tr(dAb @ S @ A.T + A @ S @ dAb.T)
    g[3] = -np.sum(L * ub1)
    g[4] = tr(np.diag([2 * si2, 0., 0.]))
    gx = -(-al * ub1 + ub2)
    g[5] = np.sum(gx)
    g[6] = np.sum(L * gx)
    g[7] = tr(A @ np.array([[2 * sx2, sxc], [sxc, 0.]]) @ A.T)
    gc = -(be * ub1 + ub3)
    g[8] = np.sum(gc)
    g[9] = np.sum(L * gc)
    g[10] = tr(A @ np.array([[0., sxc], [sxc, 2 * sc2]]) @ A.T)
    if rho_free:
        s = np.sqrt(sx2 * sc2) * (1 - rho * rho)
        g[11] = tr(A @ np.array([[0., s], [s, 0.]]) @ A.T)
    for q in cuts:
        dm, dls = q.slopes(half[q.j - 1] / (1 + q.K) - q.each[sv]) if len(D.surveys) > 1 else (q.dm, q.dls)
        if q.j == 1:
            gx = gx + dm
            g[5], g[6], g[7] = np.sum(gx), np.sum(L * gx), g[7] + np.sum(dls)
        else:
            gc = gc + dm
            g[8], g[9], g[10] = np.sum(gc), np.sum(L * gc), g[10] + np.sum(dls)
    if len(D.surveys) > 1:
        g[len(g) - 3 * len(D.surveys) + 3:] = np.concatenate([np.bincount(D.sv, q, len(D.surveys))[1:] for q in (-ub1, gx, gc)])
    return nll, g


def moment_start(D):
    """Data-moment starting values for the latent block (no Hubble residual enters)."""
    out, l, vl = {}, D.L - D.L.mean(), float(np.var(D.L))
    for j, nm in ((1, 'x'), (2, 'c')):
        v = D.y[:, j]
        de = float(np.mean(l * v)) / vl if vl > 0 else 0.          # for a 0/1 label the difference of the two means
        ev = float(np.mean(D.Sig[:, 0, j, j]))
        var = max(float(np.var(v)) - ev, (.2 if j == 1 else .02) ** 2)
        out[nm] = (float(np.mean(v)) - de * float(D.L.mean()), de, .5 * np.log(var))
    return out


def starts_for(D, warm=None, rho_free=False):
    ms = moment_start(D)
    base = []
    for al, be, si in ((.15, 3.1, .1), (.12, 2.5, .15), (.14, 3.5, .07)):
        base.append([-19.3, al, be, .03, np.log(si), ms['x'][0], ms['x'][1], ms['x'][2],
                     ms['c'][0], ms['c'][1], ms['c'][2]] + ([0.] if rho_free else []) + [0.] * (3 * max(len(D.surveys) - 1, 0)))
    if warm is not None:
        base = [list(warm)] + base
    return base


def cannot_tell(D):
    """{parameter: reason} for what these rows hold no information on."""
    out, host = {}, ('gamma', 'delta_x', 'delta_c')
    if np.ptp(D.L) == 0:
        out = dict.fromkeys(host, 'every host has the same value of the host variable')
    elif len(D.surveys) > 1 and all(np.ptp(D.L[D.sv == k]) == 0 for k in np.unique(D.sv)):
        out = dict.fromkeys(host, 'the host variable does not vary inside any survey, and each survey has its own zero point and means')
    for k, u in enumerate(D.surveys):
        if not (D.sv == k).any():
            out.update(dict.fromkeys([q + u for q in ('dM_', 'dmu_x_', 'dmu_c_')] if k else ['M', 'mu_x', 'mu_c'], 'no row of survey ' + u))
    return out


def _frame(D, fixed, k):
    """The fit works with (L - a) / s: L in km/s, m/s or years then converges to the same answer.  Returns those rows and the matrix T
    with theta = T theta_frame.  A 0/1 label or a probability is left as it is."""
    span, T = np.ptp(D.L), np.eye(k)
    if span == 0 or (span > .5 and D.L.min() >= 0 and D.L.max() <= 1):
        return D, T
    a, s = 0. if {'M', 'mu_x', 'mu_c'} & set(fixed) else float(D.L.mean()), float(D.L.std())
    for i, j in PAIRS:
        T[j, j], T[i, j] = 1 / s, -a / s
    return D.with_host((D.L - a) / s), T


def _bounds(D, rho_free):
    """Bounds in the working frame.  Those of the zero points follow the data: a constant in mB must not change the step."""
    z = D.y[:, 0] - D.mu
    m = [float(np.median(z[D.sv == k])) if (D.sv == k).any() else float(np.median(z)) for k in range(max(len(D.surveys), 1))]
    b = [(m[0] - 5.7, m[0] + 4.3)] + BOUNDS[1:] + ([BOUND_RHO] if rho_free else []) + [(q - m[0] - 5., q - m[0] + 5.) for q in m[1:]]
    b += [(-10., 10.)] * len(m[1:]) + [(-2., 2.)] * len(m[1:])
    return np.array(b, float).T


def _at_bound(th, lo, hi, names):
    """(all names at a bound, those that spoil the fit).  A scatter of zero is a fair answer."""
    low, high = th - lo < 1e-4, hi - th < 1e-4
    zero = np.array([n.startswith('log_sigma') for n in names])
    return [n for n, q in zip(names, low | high) if q], [n for n, q in zip(names, high | (low & ~zero)) if q]


def fit(D, rho_free=False, warm=None, starts=None, maxiter=3000, fixed=None):
    """Maximum likelihood.  fixed = {name: value} holds parameters (names as in param_names), e.g. {'gamma': 0.}.

    Returns a dict: failed (then only reason), nll, theta (all numbers, as nll_grad takes them), params ({name: value}, nan for what
    cannot be told), cannot ({name: reason}), stuck (parameters at a bound that make the fit worthless), at_bound (also a scatter of
    zero), converged, nit, sigma_int, sigma_x, sigma_c[, rho]."""
    names, fixed = param_names(D, rho_free), dict(fixed or {})
    if set(fixed) - set(names):
        raise ValueError(f'fixed: unknown {sorted(set(fixed) - set(names))}; the parameters are {names}')
    cannot = {n: w for n, w in cannot_tell(D).items() if n not in fixed}
    F, T = _frame(D, fixed, len(names))
    lo, hi = _bounds(F, rho_free)
    # What the rows cannot tell is held: zero for the host terms, the start for the zero point of an absent survey.
    held = dict({n: 0. for n in cannot if n in ('gamma', 'delta_x', 'delta_c')}, **fixed)
    first, more = F.sv == 0 if (F.sv == 0).any() else np.ones(F.n, bool), len(names) - 3 * max(len(F.surveys) - 1, 0)
    keep = np.array([n not in held and n not in cannot for n in names])
    free = np.flatnonzero(keep)
    sel = [D.sv == k for k in range(1, len(D.surveys))]
    # M start: median of mB - mu_th - beta c + alpha x1 at the start (a location, not a residual tuning)
    best = None
    cand = [(np.linalg.solve(T, np.array(s, float)), False) for s in starts] if starts is not None else \
        [(np.linalg.solve(T, np.array(s, float)) if warm is not None and j == 0 else np.array(s, float), warm is not None and j == 0)
         for j, s in enumerate(starts_for(F, warm, rho_free))]
    for s, keep_M in cand:
        if not keep_M:
            z = F.y[:, 0] - F.mu + s[1] * F.y[:, 1] - s[2] * F.y[:, 2] - s[3] * F.L.mean()
            s[0] = float(np.median(z[first]))
            for i, k in enumerate(sel):
                if k.any():
                    s[more + i::len(sel)] = np.median(z[k]) - s[0], *(F.y[k, 1:].mean(0) - F.y[first, 1:].mean(0))
        s = np.clip(s, lo + 1e-6, hi - 1e-6)
        for n, v in held.items():
            i = names.index(n)
            s[i] = v / T[i, i]

        def obj(q, s=s):
            t = s.copy()
            t[free] = q
            f, g = nll_grad(t, F, rho_free)
            return f, g[free]
        r = minimize(obj, s[free], jac=True, method='L-BFGS-B', bounds=list(zip(lo[free], hi[free])),
                     options={'maxiter': maxiter, 'ftol': 1e-13, 'gtol': 1e-7, 'maxcor': 30})
        moved = r.nit > 1 or np.max(np.abs(r.jac), initial=0.) < .01        # a start the optimizer never left is not a fit
        if np.isfinite(r.fun) and r.fun < BIG / 10 and moved and (best is None or r.fun < best[0].fun - 1e-9):
            t = s.copy()
            t[free] = r.x
            best = r, t
    if best is None:
        return {'failed': True, 'reason': 'no start moved or all starts non-finite'}
    r, t = best
    at, stuck = _at_bound(t[free], lo[free], hi[free], [names[i] for i in free])
    inside = (t[free] - lo[free] > 1e-4) & (hi[free] - t[free] > 1e-4)
    th = T @ t
    p = {n: (np.nan if n in cannot else float(v)) for n, v in zip(names, th)}
    out = {'failed': False, 'nll': float(r.fun), 'theta': th.tolist(), 'params': p, 'cannot': cannot, 'fixed': fixed,
           'converged': bool(r.success or np.max(np.abs(r.jac[inside]), initial=0.) < .01),     # the line search may stop at the minimum
           'nit': int(r.nit),
           'at_bound': at, 'stuck': stuck, 'sigma_int': float(np.exp(p['log_sigma_int'])),
           'sigma_x': float(np.exp(p['log_sigma_x'])), 'sigma_c': float(np.exp(p['log_sigma_c']))}
    if rho_free:
        out['rho'] = float(np.tanh(p['atanh_rho']))
    return out


def _fit_issue(f):
    """When a fit is unusable, give the same reason in the estimator, resampling and tests."""
    if f['failed']:
        return f['reason']
    if f['stuck']:
        return f"{', '.join(f['stuck'])} stopped at a bound"
    return '' if f['converged'] else 'the fit did not converge'


def lr_test(D, names='gamma', value=0., rho_free=False, fixed=None):
    """Likelihood ratio of names free against names held at value (one name or several).

    The default asks for a brightness step with the host free in the mean width and colour of BOTH models, so a host variable that only
    changes the light-curve width does not pass for a step.  Rows count as independent and the model as true: beside it, resample hosts.
    SYNTHETIC, no step but x1 differs by 0.8: p < 0.05 in 4.5 % of 400 samples of 500, and in 6.0 % of 2,500 samples of 600 that include
    unsure labels and skewed colours.
    Returns dict(lr, df, p, free, held, reason); lr and p are nan, with the reason, when the rows cannot tell or a fit went wrong.
    """
    names = [names] if isinstance(names, str) else list(names)
    if not names or len(set(names)) != len(names) or set(names).intersection(fixed or {}):
        raise ValueError('lr_test requires one or more distinct free parameters')
    f0 = fit(D, rho_free, fixed=dict(fixed or {}, **dict.fromkeys(names, float(value))))
    f1 = f0 if f0['failed'] else fit(D, rho_free, warm=f0['theta'], fixed=fixed)
    why = list(filter(None, map(_fit_issue, (f0, f1))))
    why += [f"{n}: {f1['cannot'][n]}" for n in names if n in f1.get('cannot', {})]
    lr = np.nan if why else max(2 * (f0['nll'] - f1['nll']), 0.)
    return dict(lr=lr, df=len(names), p=float(chi2.sf(lr, len(names))), free=f1, held=f0, reason='; '.join(why))


def hessian(theta, D, rho_free=False, h=1e-5):
    """Second derivatives of the negative log likelihood, by central differences of the gradient in the working frame."""
    k = len(theta)
    F, T = _frame(D, (), k)
    back = np.linalg.inv(T)
    th = back @ np.asarray(theta, float)
    H = np.zeros((k, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = h * max(1., abs(th[i]))
        gp = nll_grad(th + e, F, rho_free)[1]
        gm = nll_grad(th - e, F, rho_free)[1]
        H[i] = (gp - gm) / (2 * e[i])
    return back.T @ (.5 * (H + H.T)) @ back


def covariance(theta, D, rho_free=False, fixed=()):
    """(names, matrix) of the errors of all parameters: the inverse of the Hessian over the free ones.

    nan for a parameter that is fixed, that the rows cannot tell or that sits at a bound; the others are then conditional on it.
    All nan when the Hessian is not positive definite: the point is no minimum."""
    names, k = param_names(D, rho_free), len(theta)
    F, T = _frame(D, fixed, k)
    t = np.linalg.solve(T, np.asarray(theta, float))
    H = T.T @ hessian(theta, D, rho_free) @ T
    lo, hi = _bounds(F, rho_free)
    out = set(fixed) | set(cannot_tell(D)) | set(_at_bound(t, lo, hi, names)[0])
    out |= {n for i, n in enumerate(names) if n.startswith('log_sigma') and H[i, i] < .01}      # flat: this scatter is zero
    f = np.array([i for i, n in enumerate(names) if n not in out], int)
    C = np.zeros((k, k))
    try:
        np.linalg.cholesky(H[np.ix_(f, f)])
        C[np.ix_(f, f)] = np.linalg.inv(H[np.ix_(f, f)])
    except np.linalg.LinAlgError:
        C[:] = np.nan
    C = T @ C @ T.T
    gone = [i for i in range(k) if i not in f]
    C[gone], C[:, gone] = np.nan, np.nan
    return names, C


def wald(theta, D, rho_free=False, fixed=()):
    """{name: formula error} from covariance(); nan where that is nan."""
    names, C = covariance(theta, D, rho_free, fixed)
    return dict(zip(names, map(float, np.sqrt(np.diag(C)))))


def numgrad(theta, D, rho_free=False, h=1e-6):
    th = np.asarray(theta, float)
    g = np.zeros_like(th)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = h
        g[i] = (nll_grad(th + e, D, rho_free, False) - nll_grad(th - e, D, rho_free, False)) / (2 * h)
    return g

"""Tripp standardisation with errors in variables: the likelihood behind standardize.fit_tripp.

An injected step of .050 came back as .0509 on 200 SYNTHETIC replicates, where the naive fit returned .013.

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
Optional truncation (single state only): the likelihood is conditioned on lo < c_obs < hi,
    nll += sum_i log P_i,  P_i = Phi((hi - mc_i)/t_i) - Phi((lo - mc_i)/t_i),  t_i^2 = sigma_c^2 + Sigma_i[c, c].
Analytic gradient; 3 x 3 inverses in closed form. Free parameters (11, or 12 with rho):
    M, alpha, beta, gamma, log sigma_int, mu_x, delta_x, log sigma_x, mu_c, delta_c, log sigma_c [, atanh rho].
"""


import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr

LOG2PI = np.log(2 * np.pi)
NAMES = ('M', 'alpha', 'beta', 'gamma', 'log_sigma_int', 'mu_x', 'delta_x', 'log_sigma_x', 'mu_c', 'delta_c',
         'log_sigma_c')
NAMES_RHO = NAMES + ('atanh_rho',)
BOUNDS = [(-25., -15.), (-1., 1.), (0., 8.), (-1., 1.), (np.log(1e-4), np.log(1.5)), (-5., 5.), (-5., 5.),
          (np.log(1e-2), np.log(5.)), (-1., 1.), (-1., 1.), (np.log(1e-3), np.log(1.))]
BOUND_RHO = (-3., 3.)
BIG = 1e30


class EIVData:
    """y (n, 3) observed (mB, x1, c); Sig (n, K, 3, 3) measurement covariance per state; logw (n, K) log state
    probabilities; mu (n,) mu_th; vpec (n,); L (n,) low-mass indicator; groups (n,) bootstrap groups."""

    def __init__(self, y, Sig, logw, mu, vpec, L, groups=None, trunc=None):
        self.y = np.asarray(y, float)
        Sig = np.asarray(Sig, float)
        if Sig.ndim == 3:
            Sig = Sig[:, None]
        self.Sig = Sig
        self.logw = np.zeros(Sig.shape[:2]) if logw is None else np.asarray(logw, float).reshape(Sig.shape[:2])
        self.mu, self.vpec = np.asarray(mu, float), np.asarray(vpec, float)
        self.L = np.asarray(L, float)
        self.groups = np.arange(len(self.mu)).astype(str) if groups is None else np.asarray(groups).astype(str)
        self.trunc = trunc
        self.n, self.K = Sig.shape[0], Sig.shape[1]
        if trunc is not None and self.K != 1:
            raise ValueError('truncation is implemented for the single-state likelihood only')

    def subset(self, idx):
        o = object.__new__(EIVData)
        o.__dict__.update(self.__dict__)
        for a in ('y', 'Sig', 'logw', 'mu', 'vpec', 'L', 'groups'):
            setattr(o, a, getattr(self, a)[idx])
        o.n = len(idx)
        return o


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


def unpack(theta, rho_free):
    th = np.asarray(theta, float)
    rho = float(np.tanh(th[11])) if rho_free else 0.
    return th[:11], rho


def nll_grad(theta, D, rho_free=False, want_grad=True):
    (M, al, be, ga, lsi, mux, dx, lsx, muc, dc, lsc), rho = unpack(theta, rho_free)
    sx2, sc2, si2 = np.exp(2 * lsx), np.exp(2 * lsc), np.exp(2 * lsi)
    sxc = rho * np.sqrt(sx2 * sc2)
    L = D.L
    mx = mux + dx * L
    mc = muc + dc * L
    m1 = M + D.mu + ga * L - al * mx + be * mc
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
    P = None
    if D.trunc is not None:
        lo, hi = D.trunc
        t = np.sqrt(a33[:, 0])
        a_, b_ = (lo - mc) / t, (hi - mc) / t
        logP = _log_window(a_, b_)
        P = True
        nll += float(np.sum(logP))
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

    def tr(dV):
        return .5 * float(np.sum(W * dV))

    g = np.zeros(12 if rho_free else 11)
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
    if P is not None:
        # phi(x) / P evaluated in log space (no underflow far from the window)
        ra = np.exp(-.5 * a_ * a_ - .5 * np.log(2 * np.pi) - logP)
        rb = np.exp(-.5 * b_ * b_ - .5 * np.log(2 * np.pi) - logP)
        dlp_dmc = -(rb - ra) / t
        dlp_dlsc = -(b_ * rb - a_ * ra) * sc2 / (t * t)
        g[8] += np.sum(dlp_dmc)
        g[9] += np.sum(L * dlp_dmc)
        g[10] += np.sum(dlp_dlsc)
    return nll, g


def moment_start(D):
    """Data-moment starting values for the latent block (no Hubble residual enters)."""
    L = D.L.astype(bool)
    out = {}
    for j, nm in ((1, 'x'), (2, 'c')):
        v = D.y[:, j]
        hi_, lo_ = v[~L], v[L]
        mu = float(np.mean(hi_)) if hi_.size else float(np.mean(v))
        de = (float(np.mean(lo_)) - mu) if (lo_.size and hi_.size) else 0.
        ev = float(np.mean(D.Sig[:, 0, j, j]))
        var = max(float(np.var(v)) - ev, (.2 if j == 1 else .02) ** 2)
        out[nm] = (mu, de, .5 * np.log(var))
    return out


def starts_for(D, warm=None, rho_free=False):
    ms = moment_start(D)
    base = []
    for al, be, si in ((.15, 3.1, .1), (.12, 2.5, .15), (.14, 3.5, .07)):
        base.append([-19.3, al, be, .03, np.log(si), ms['x'][0], ms['x'][1], ms['x'][2],
                     ms['c'][0], ms['c'][1], ms['c'][2]] + ([0.] if rho_free else []))
    if warm is not None:
        base = [list(warm)] + base
    return base


def fit(D, rho_free=False, warm=None, starts=None, maxiter=3000):
    bounds = BOUNDS + ([BOUND_RHO] if rho_free else [])
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    # M start: median of mB - mu_th - beta c + alpha x1 at the start (a location, not a residual tuning)
    best = None
    cand = [(np.array(s, float), False) for s in starts] if starts is not None else \
        [(np.array(s, float), warm is not None and j == 0) for j, s in enumerate(starts_for(D, warm, rho_free))]
    for s, keep_M in cand:
        if not keep_M:
            s[0] = float(np.median(D.y[:, 0] - D.mu + s[1] * D.y[:, 1] - s[2] * D.y[:, 2])) - s[3] * float(np.mean(D.L))
        s = np.clip(s, lo + 1e-6, hi - 1e-6)
        r = minimize(nll_grad, s, args=(D, rho_free), jac=True, method='L-BFGS-B', bounds=bounds,
                     options={'maxiter': maxiter, 'ftol': 1e-13, 'gtol': 1e-7, 'maxcor': 30})
        if np.isfinite(r.fun) and r.fun < BIG / 10 and r.nit > 1 and (best is None or r.fun < best.fun - 1e-9):
            best = r        # a start the optimizer never left (nit <= 1) is not a fit
    if best is None:
        return {'failed': True, 'reason': 'no start moved or all starts non-finite'}
    th = best.x
    names = NAMES_RHO if rho_free else NAMES
    at_bound = [n for n, v, (l, h) in zip(names, th, bounds) if (v - l) < 1e-4 or (h - v) < 1e-4]
    p = dict(zip(names, map(float, th)))
    out = {'failed': False, 'nll': float(best.fun), 'theta': th.tolist(), 'params': p, 'converged': bool(best.success),
           'nit': int(best.nit),
           'at_bound': at_bound, 'sigma_int': float(np.exp(p['log_sigma_int'])),
           'sigma_x': float(np.exp(p['log_sigma_x'])), 'sigma_c': float(np.exp(p['log_sigma_c']))}
    if rho_free:
        out['rho'] = float(np.tanh(p['atanh_rho']))
    return out


def hessian(theta, D, rho_free=False, h=1e-5):
    th = np.asarray(theta, float)
    k = len(th)
    H = np.zeros((k, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = h * max(1., abs(th[i]))
        gp = nll_grad(th + e, D, rho_free)[1]
        gm = nll_grad(th - e, D, rho_free)[1]
        H[i] = (gp - gm) / (2 * e[i])
    return .5 * (H + H.T)


def wald(theta, D, rho_free=False):
    names = NAMES_RHO if rho_free else NAMES
    H = hessian(theta, D, rho_free)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))
    except np.linalg.LinAlgError:
        se = np.full(len(names), np.nan)
    return dict(zip(names, map(float, se)))


def numgrad(theta, D, rho_free=False, h=1e-6):
    th = np.asarray(theta, float)
    g = np.zeros_like(th)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = h
        g[i] = (nll_grad(th + e, D, rho_free, False) - nll_grad(th - e, D, rho_free, False)) / (2 * h)
    return g

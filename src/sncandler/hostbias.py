"""From a fitted model of hosts and dust to the distance error it leaves at each redshift, and so to w0 and wa.

    fit = popfit.fit(**d)                                             # grey step, dust, width and colour of each kind of host
    b = hostbias.distance_bias(fit, z=t.zCMB, edges=edges, alpha=0.15, beta=3.0, host_term=0.04)
    b["dmu"], b["err"]                                                # mag per redshift bin, positive = too far
    b["table"]                                                        # which part is grey, width, colour, dust, selection
    cosmoshift.shift(b["dmu"], sn, cmb, bao, edges=edges, cov_dmu=b["cov"])      # what it does to w0 and wa

A Hubble diagram uses one rule for every supernova, mu = mB - M + alpha x1 - beta c - host term.  Where that rule does not follow the
supernovae, their mean distance is wrong.  A mean that is wrong by the same amount at every redshift goes into M.  What moves the
cosmology is the change with redshift: another mix of hosts, or another part of the population above the magnitude limit.
"""
from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd

from . import popfit
from .samples import floats

PARTS = ("grey", "width", "intrinsic colour", "dust", "selection")


def _residual_parts(theta, D, lay, gi, alpha, beta):
    """Expected parts (5, n) of mB - mu - M + alpha x1 - beta c for supernovae that pass their own selection.

    The mean of the latent values under the selection comes from the derivatives of the selected fraction P: with y the observed values,
    m + E r their mean at dust colour E and V their covariance, E[V^-1 (y - m - E r) | selected] = d ln P / dm and
    E[E | selected] = tau (1 + (d ln P / d ln tau) / shape).  No random numbers, so a bias of 0.0001 mag is not lost in noise."""
    f = lay.local(theta, gi[D.obj], D.H)
    M, a, b, mx, lsx, mc, lsc, lt, R, lsi = f
    C = D.Cr
    if lay.fit_errors:
        s = popfit._error_scale(theta, lay, gi)[:, D.obj]
        C = C * np.array([s[i] * s[j] for i, j in popfit.SIX])
    m, V = popfit._moments(f, C, D.vr)
    if D.T is not None:
        m = m + popfit._shift(theta, D, lay)                       # moves what the survey keeps; it is no part of the residual
    lp, G = popfit._log_selected(D, m, V, R, lt, lay.dust_shape) if D.any_sel else (np.zeros(D.N), np.zeros((11, D.N)))
    g, sx2, sc2 = G[:3], np.exp(2 * lsx), np.exp(2 * lsc)
    noise = [C[i] * g[0] + C[j] * g[1] + C[k] * g[2] for i, j, k in ((0, 1, 2), (1, 3, 4), (2, 4, 5))]
    parts = np.array([M - theta[lay.base[0, gi]][D.obj],
                      (alpha - a) * (mx + sx2 * (g[1] - a * g[0])),
                      (b - beta) * (mc + sc2 * (g[2] + b * g[0])),
                      (R - beta) * np.exp(lt) * (1 + G[10] / lay.dust_shape),
                      noise[0] + alpha * noise[1] - beta * noise[2] + (np.exp(2 * lsi) + D.vr) * g[0]])
    if D.N == D.n:
        return parts
    l = D.lw + lp                                                  # host nodes count as often as their supernovae are kept
    w = np.exp(l - np.maximum.reduceat(l, D.start)[D.obj])
    return D.sum(w * parts) / D.sum(w)


def distance_bias(model, data=None, z=None, edges=None, alpha=None, beta=None, host_term=None, reference=0, counterfactual=None,
                  boot=None, survey=None, dust_shape=1):
    """Mean error of standardised distances per redshift bin that the fitted hosts and dust produce, with its covariance.

    dmu(bin) = mean of E[mB - mu + alpha x1 - beta c - host term | host, errors and selection of that supernova], minus the same in the
    reference bin.  Positive: the supernovae look too faint, too far.  Give it to cosmoshift.shift with the same edges.

    model       popfit.fit, or a dict of its parameters as popfit.simulate takes it (a forecast; there is then no covariance)
    data        cov, mu, host columns and selection of the supernovae of the Hubble diagram; default: those of the fit
    z, edges    redshift of every supernova (default data["z"]) and the k + 1 edges of the bins.  Every z has to lie in a bin
    alpha, beta slopes of the standardisation.  Default: alpha of the model, and the slope with colour over both kinds of colour.  Give those
                of your Hubble diagram
    host_term   what the standardisation already subtracts: a number (times p_low, or times the first host variable), or one value in mag
                per supernova.  None: no host term
    counterfactual  {parameter: value}, for example {"r": 0} or {"gamma": 0}.  dmu is then the bias minus the bias with these values.
                Two uses: one cause alone; and the error of an analysis whose simulated bias correction leaves this cause out
    boot        popfit.bootstrap of the fit: its covariance instead of the larger of Hessian and sandwich
    survey      which survey's own parameters new data take; dust_shape for a dict of parameters: both as in popfit.simulate

    Returns a dict:
      dmu, err, cov   mag per bin, and the covariance from the errors of the fit (None for a dict of parameters)
      table           per bin: z range, n, mean host value, dmu, err, and dmu split into grey (the step minus the host term), width,
                      intrinsic colour, dust, selection (noise and scatter that a limit does not cut evenly).  The parts add up to dmu
      per_sn          the same expectation for every supernova.  cosmoshift.shift(per_sn, sn) gives each its own weight; a bin does not
      alpha, beta, edges, notes

    What it assumes: the model of popfit holds at every redshift, and hosts and selection are as stated.  The covariance has the errors of the
    fit alone: no error of alpha, beta, the host term or the selection, and no sampling error of the supernovae, which is in the Hubble
    diagram already.  Every survey keeps its own M: an offset between surveys is calibration, not a matter of hosts.

    A limit alone makes a trend, also without any host effect (-0.015 mag at the faint end of the deep world of popfit).  A Hubble diagram with
    simulated bias corrections has that trend removed: use counterfactual for what the simulation leaves out.

    Tested on SYNTHETIC data:
      * no limit, a low-mass share that falls from 0.6 to 0.3, a step of 0.05: 0.05 times the change of the share, and nothing once host_term
        removes the step, both to 1e-12
      * against popfit.simulate, 48 supernovae with eight kinds of selection, 150,000 draws each: differences as large as the errors of these
        means (0.0006 mag, rms pull 1.02)
      * against popfit.world, which draws hosts, noise and cuts with its own code: six set-ups of 240,000 supernovae in six bins agree within the
        error of the test, 0.001 to 0.002 mag, where the bias reaches 0.05
      * the covariance against 60 draws of the parameters: errors equal within 10 %, the precision of the draws
    Time: 0.1 s for 3,000 supernovae with a magnitude limit and both windows; the covariance takes two such steps per free parameter.
    """
    if "_data" in model:
        if not model["converged"]:
            raise ValueError("the fit did not converge")
        lay, F, u0, notes = model["_layout"], model["_free"], model["_u"], list(model["notes"])
        D = copy(model["_data"]) if data is None else popfit._dress(data, None, model["_data"].host_prior, lay.basis)
        if D.q != lay.q:
            raise ValueError(f"the model has {lay.q} host variables, the data have {D.q}")
    elif data is None:
        raise ValueError("a dict of parameters needs data=: cov, mu and the host columns of the supernovae")
    else:
        D, notes = popfit._dress(data, None), []
        lay, u0 = popfit._layout_of(model, D, dust_shape)
        F = popfit._Free(lay)
    if D.given:
        raise ValueError("these data hold alternatives (alt=) for each supernova: give one redshift and one host, with sigma_mu and cov that hold their errors")
    if lay.fit_errors:
        notes.append("the stated light-curve errors are multiplied by the fitted scales")
    if lay.templates:
        notes.append("the fitted templates (distance scale, calibration) are no part of dmu" + ("; they only shift what the survey keeps" if D.T is not None else ""))
    if lay.other:
        notes.append("dmu holds for type Ia supernovae alone: what other types leave in a Hubble diagram comes on top")
    gi, own_limit = popfit._group_index(lay, D, survey), data is None and bool(lay.fit_selection)
    z = data.get("z") if z is None and data is not None else z
    if z is None or edges is None:
        raise ValueError("give the redshift z of every supernova and the edges of the redshift bins")
    z, edges = floats(z), floats(edges)
    if z.shape != (D.n,) or edges.ndim != 1 or len(edges) < 2 or not (np.diff(edges) > 0).all() or not ((z >= edges[0]) & (z <= edges[-1])).all():
        raise ValueError(f"z needs {D.n} finite values inside edges that increase")
    k = len(edges) - 1
    j = np.minimum(np.searchsorted(edges, z, side="right") - 1, k - 1)
    n = np.bincount(j, minlength=k)
    if (n == 0).any():
        raise ValueError(f"no supernovae in the redshift bins {np.flatnonzero(n == 0).tolist()}: join bins")
    if not -k <= reference < k:
        raise ValueError(f"reference is the number of a bin, 0 to {k - 1}")
    other = dict(counterfactual or {})
    wrong = [q for q in other if q not in lay.names]
    if wrong:
        raise ValueError(f"counterfactual: {wrong} unknown; this model has {lay.names}")
    where, value = [lay.names.index(q) for q in other], np.array([float(q) for q in other.values()])

    f, share = lay.local(F.full(u0), gi[D.obj], D.H), np.exp(D.lw) / D.n              # every host a supernova may have, with its probability
    s2, t2 = np.exp(2 * f[6]), np.exp(2 * f[7]) / lay.dust_shape
    alpha = float(f[1] @ share if alpha is None else alpha)
    beta = float((f[2] * s2 + f[8] * t2) / (s2 + t2) @ share if beta is None else beta)
    host = np.zeros(D.n) if not D.q else D.p if D.p is not None else D.h_obs[:, 0]
    if host_term is None:
        host_term = 0.0
    elif np.ndim(host_term) == 0 and not D.q:
        raise ValueError("the model has no host variable for this host_term: give one value per supernova")
    host_term = floats(host_term)
    if host_term.shape not in ((), (D.n,)) or not np.isfinite(host_term).all():
        raise ValueError(f"host_term is one number or {D.n} finite values")
    host_term = host_term if host_term.ndim else host_term * host
    if data is not None and D.any_sel:                             # without measured x1 _Data cannot tell which width windows are tight: the model can
        half = popfit.TIGHT * np.sqrt(np.exp(2 * f[4]) + D.Cr[3])
        D.tight = D.has_x & ((f[3] - D.xlo < half) | (D.xhi - f[3] < half))

    def expected(u):
        out, theta = np.zeros((5, D.n)), F.full(u)
        if own_limit:
            D.limit(*popfit._limits(theta, D, lay))
        out += _residual_parts(theta, D, lay, gi, alpha, beta)
        if other:
            theta = theta.copy()
            theta[where] = value
            if own_limit:
                D.limit(*popfit._limits(theta, D, lay))
            out -= _residual_parts(theta, D, lay, gi, alpha, beta)
        else:
            out[0] -= host_term
        return out

    def bins(a):
        o = np.array([np.bincount(j, q, minlength=k) for q in np.atleast_2d(a)]) / n
        return o - o[:, [reference]]

    parts = expected(u0)
    if not np.isfinite(parts).all():
        raise ValueError("the expected residual is not finite: a supernova far outside the stated selection?")
    split = bins(parts)
    dmu, cov, err = split.sum(0), None, np.full(k, np.nan)
    if "_data" in model:
        C, s = popfit._spread(model, boot), model["_scale"]
        J = np.zeros((k, len(u0)))
        for i in np.flatnonzero(np.diag(C) > 0):
            e = np.zeros(len(u0))
            e[i] = 0.02 * s[i]
            J[:, i] = (bins(expected(u0 + e).sum(0)) - bins(expected(u0 - e).sum(0)))[0] / (2 * e[i])
        cov = J @ C @ J.T
        cov = 0.5 * (cov + cov.T)
        err = np.sqrt(np.maximum(np.diag(cov), 0))
    else:
        notes.append("the parameters were given, not fitted: no covariance")
    per_sn = parts.sum(0)
    per_sn = per_sn - per_sn[j == reference % k].mean()
    t = pd.DataFrame(dict(z_low=edges[:-1], z_high=edges[1:], n=n, host=np.bincount(j, host, minlength=k) / n if D.q else np.nan, dmu=dmu, err=err,
                          **dict(zip(PARTS, split))))
    return dict(dmu=dmu, err=err, cov=cov, table=t, per_sn=per_sn, alpha=alpha, beta=beta, edges=edges, notes=notes)

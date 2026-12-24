"""Long SYNTHETIC runs behind the numbers of popfit's other= / p_ia=, fit_errors= and templates= (docs/VALIDATION.md).  Each is one sample of
the deep world (z 0.08 to 0.85), step 0.04 and dust cost 0.8 apart, fitted in several ways.

    python tests/validate_popfit_kinds.py NAME SEED N OUTDIR           one sample, one json; 5,000 take 1 to 15 minutes
    python tests/validate_popfit_kinds.py --summary OUTDIR             mean of fit - truth, error of that mean, coverage

NAME      contam            2 % of the massive and 6 % of the low-mass rows are 0.9 +- 0.7 mag fainter and red;   contam_equal  4 % in both
          contam_two        two other kinds, one faint and broad, one red and narrow
          contam_none       pure sample
          contam_before     the shares hold before the survey selects
          classifier        a classifier with a separation of 3 sigma, once calibrated and once with true logit = 0.5 + 0.7 logit
          classifier_blind  a classifier that is right on average but does not know that the share differs between hosts
          classifier_lc     a classifier that has already used (mB, x1, c)
          errors, errors_none, errors_faint            real errors 1.2 times the stated ones; right errors; too small for faint rows only
          errors_by_distance  as errors, but the size of the errors follows from the distance alone, not from the brightness of that supernova
          trend, trend_curved, trend_none              mu off by 0.015 mag per 0.2 in z, or by a parabola; the host mix changes with redshift
          trend_by_distance   as trend_none, with errors that follow from the distance alone
          all               photometric redshifts, 2 % and 6 % of other types, errors stated 10 % too small, at once
          all_by_distance     the same, with errors that follow from the distance alone; 4 % and 12 % of other types before the selection
"""
import collections
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.special import expit, logit

from sncandler import popfit as P
from sncandler.sky import COSMO

TRUE, ERR = dict(gamma=0.04, r=0.8), ("mB", "x1", "c")


def take(w, k):
    return {a: (b[k] if isinstance(b, np.ndarray) and len(b) == len(w["mB"]) else b) for a, b in w.items()}


def select(w, N, rng):
    """The first N supernovae that pass the limit and the windows of the deep world."""
    k = (w["mB"] + rng.normal(0, 0.35, len(w["mB"])) < 23.3) & (np.abs(w["c"]) < 0.3) & (np.abs(w["x1"]) < 3)
    return take(w, np.flatnonzero(k)[:N]) | dict(selection=dict(m_lim=23.3, width=0.35, c_window=(-0.3, 0.3), x1_window=(-3, 3)))


def by_distance(n, size, rng, **kw):
    """The world without a selection, with errors that grow with the mean magnitude at that distance; stated errors are 1 / size of the real ones."""
    w = P.world(n, noise=1e-6, limit=False, c_window=None, x1_window=None, **kw)
    s = np.array([0.04, 0.35, 0.035]) * (1 + 0.35 * np.maximum(w["mu"] - 19.1 - 22, 0))[:, None]
    C = s[:, :, None] * s[:, None, :] * np.array([[1, 0.2, 0.6], [0.2, 1, 0.1], [0.6, 0.1, 1]])
    e = size * np.einsum("nij,nj->ni", np.linalg.cholesky(C), rng.normal(size=(n, 3)))
    return w | dict(mB=w["mB"] + e[:, 0], x1=w["x1"] + e[:, 1], c=w["c"] + e[:, 2], cov=C)


def make(name, seed, N):
    """(sample, {name: options of fit}, truth)"""
    rng, kw, truth = np.random.default_rng(100000 + seed), dict(survey="deep", seed=seed, **TRUE), dict(TRUE)
    kind = {"other.M": -18.4, "other.x1": -0.3, "other.c": 0.15, "other.sm": 0.7, "other.sx": 1.5, "other.sc": 0.15, "other.rho": 0.0}
    if name.startswith("contam"):
        f = {"contam_equal": (0.04, 0.04), "contam_none": None}.get(name, (0.02, 0.06))
        if name == "contam_before":                               # drawn before the selection: a mixture of two worlds without a limit
            w = P.world(6 * N, limit=False, c_window=None, x1_window=None, **kw)
            two = rng.random(6 * N) < np.where(w["host_true"] > 0.5, 0.12, 0.04)
            y = np.array([0.9, -0.3, 0.15]) + np.array([0.7, 1.5, 0.15]) * rng.normal(size=(6 * N, 3))
            y += np.einsum("nij,nj->ni", np.linalg.cholesky(w["cov"]), rng.normal(size=y.shape))
            for j, k in enumerate(("mB", "x1", "c")):
                w[k] = np.where(two, y[:, j] + (w["mu"] - 19.3 if k == "mB" else 0), w[k])
            w |= dict(is_other=two, share_other=np.where(w["host_true"] > 0.5, 0.12, 0.04))
            w = select(w, N, rng)
            low = np.average(w["share_other"][w["p_low"] > 0.5])
            return w, {"plain": {}, "before": dict(p_ia=1 - w["share_other"], other=dict(prior="before")), "before_free": dict(other=dict(prior="before")), "selected_free": dict(other=True)}, \
                truth | kind | {"other.q0": logit(0.04), "other.q": logit(low) - logit(0.04)}
        w = P.world(N, contam=f, **kw)
        if name == "contam_two":
            a, b = (P.world(N, contam=f, other=o, **kw) for o in ((1.2, -0.5, 0.05, 0.6, 1.2, 0.12), (0.4, -1.0, 0.22, 0.2, 0.8, 0.06)))
            first = rng.random(N) < 0.5                           # the same rows are marked in both
            w = a | {k: np.where(first, a[k], b[k]) for k in ("mB", "x1", "c")}
            kind = {}
        how = {"plain": {}, "free": dict(other=True)}
        if f is None:
            how |= {"p_ia_98": dict(p_ia=np.full(N, 0.98))}
            w["is_other"] = np.zeros(N, bool)
            kind = {}
        else:
            how |= {"p_ia": dict(p_ia=1 - w["share_other"]), "p_ia_half": dict(p_ia=1 - 0.5 * w["share_other"])}          # the second one claims half the true shares
            truth |= {"other.q0": logit(f[0]), "other.q": logit(f[1]) - logit(f[0])}
        return w, how, truth | kind
    if name.startswith("classifier"):
        w = P.world(N, contam=(0.02, 0.06), **kw)
        f, ia = w["share_other"], ~w["is_other"]
        if name == "classifier_blind":
            p = expit(logit(1 - f.mean()) + 3 * (rng.normal(size=N) + 3 * ia) - 4.5)
            return w, {"as_given": dict(p_ia=p), "calibrate": dict(p_ia=p, other=dict(calibrate=True))}, truth | kind | {"other.q": logit(0.06) - logit(0.02), "p.B": 1.0}
        if name == "classifier":
            t = rng.normal(size=N) + 3 * ia
            l = logit(1 - f) + 3 * t - 4.5                        # ln of the odds, exactly
            off = (l - 0.5) / 0.7
            return w, {"right": dict(p_ia=expit(l)), "off": dict(p_ia=expit(off)), "off_calibrate": dict(p_ia=expit(off), other=dict(calibrate=True)),
                       "cut": dict(rows=expit(l) > 0.5)}, truth | kind | {"p.A": 0.5, "p.B": 0.7, "other.q": 0.0}
        s = {**P.TRUTH, **TRUE, **{k: v for k, v in kind.items() if k in ("other.M", "other.x1", "other.c", "other.rho")},
             **{f"other.ls{a}": np.log(v) for a, v in zip("mxc", (0.7, 1.5, 0.15))}}
        D = P._Data(**P.inputs(w), p_ia=1 - f)
        lay, t = P._layout_of(s, D)
        p = np.clip(P._evaluate(t, D, lay, scores=True)[2], 1e-12, 1 - 1e-12)
        return w, {"used_twice": dict(p_ia=p), "used_twice_calibrate": dict(p_ia=p, other=dict(calibrate=True)), "share_only": dict(p_ia=1 - f)}, truth | kind
    if name.startswith("errors"):
        size = 1.2 if name in ("errors", "errors_by_distance") else 1.0
        w = select(by_distance(8 * N, size, rng, **kw), N, rng) if name == "errors_by_distance" else P.world((4 if name == "errors_faint" else 1) * N, noise=size, stated=1 / size, limit=name != "errors_faint", **kw)
        if name == "errors_faint":                                # the noise is larger than stated by 1 + 0.3 (mB - 22) for faint rows
            k = 1 + 0.3 * np.maximum(w["mB"] - 22, 0)
            e = np.einsum("nij,nj->ni", np.linalg.cholesky(w["cov"]), rng.normal(size=(len(k), 3))) * np.sqrt(k ** 2 - 1)[:, None]
            w |= dict(mB=w["mB"] + e[:, 0], x1=w["x1"] + e[:, 1], c=w["c"] + e[:, 2])
            w = select(w, N, rng)
        return w, {"plain": {}, "one_scale": dict(fit_errors="all"), "two_scales": dict(fit_errors=("x1", "c")), "three_scales": dict(fit_errors=ERR)}, \
            truth | {f"err_scale{a}": size for a in ("", "_m", "_x", "_c")}
    if name.startswith("trend"):
        w = select(by_distance(25 * N, 1.0, rng, **kw), 4 * N, rng) if name == "trend_by_distance" else P.world(4 * N, **kw)
        z = w["z"]
        g = np.clip((z - 0.15) / 0.55, 0, 1)
        w = take(w, np.flatnonzero(rng.random(4 * N) < np.where(w["host_true"] > 0.5, 1 - 0.75 * g, 0.25 + 0.75 * g))[:N])
        z = w["z"]
        w["mu"] = w["mu"] + {"trend": 0.015 * (z - 0.43) / 0.2, "trend_curved": 0.03 * (z - 0.43) ** 2 / 0.04, "trend_none": 0 * z}.get(name, 0)
        T, names = P.distance_templates(z, (0.08, 0.3, 0.38, 0.44, 0.5, 0.57, 0.85))
        off = z * 0 + {"trend": -0.015 * (z - 0.43) / 0.2, "trend_curved": -0.03 * (z - 0.43) ** 2 / 0.04, "trend_none": 0 * z}.get(name, 0)
        j = T[:, 0].argmax(1) + T[:, 0].any(1)
        mean = np.array([off[j == i].mean() for i in range(6)])
        return w, {"plain": {}, "templates": dict(templates=T, template_names=names), "templates_prior": dict(templates=T, template_names=names, template_prior=0.02)}, \
            truth | {f"t[{a}]": m - mean[0] for a, m in zip(names, mean[1:])}
    if name == "all_by_distance":
        w = select(by_distance(8 * N, 1.1, rng, photo_z=(0.02, 0.04), contam=(0.04, 0.12), **kw), N, rng)
        alt = P.redshift_alternatives(w["z"], w["z_err"], w["dy_dz"], 9, prior="volume")
        return w, {"all_on": dict(mu=None, alt=alt, p_ia=1 - w["share_other"], other=dict(prior="before"), fit_errors="all")}, truth | kind | dict(err_scale=1.1)
    if name == "all":
        w = P.world(N, photo_z=(0.02, 0.04), contam=(0.02, 0.06), noise=1.1, stated=1 / 1.1, **kw)
        z, s = w["z"], w["z_err"]
        slope = (COSMO.mu(z + 1e-3) - COSMO.mu(z - 1e-3)) / 2e-3
        alt = dict(mu=None, alt=P.redshift_alternatives(z, s, w["dy_dz"], 9, prior="volume"))
        p = dict(p_ia=1 - w["share_other"])
        return w, {"all_off": dict(sigma_mu=np.hypot(w["sigma_mu"], slope * s)), "all_on": alt | p | dict(fit_errors="all"), "all_on_free": alt | dict(other=True, fit_errors="all"),
                   "only_redshifts": alt, "no_errors": alt | p, "no_kinds": alt | dict(fit_errors="all")}, truth | kind | dict(err_scale=1.1)
    raise SystemExit(__doc__)


def summary(folder):
    rows = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{folder}/*.json")):
        r = json.load(open(f))
        for k, q in r["fits"].items():
            rows[r["name"], r["n"], k].append((q, r["truth"], r["share"]))
    for key, R in rows.items():
        good = [q for q in R if q[0]["converged"]]
        line = f"{len(good)} of {len(R)} converged"
        if good and good[0][0]["other_share"] is not None:
            line += f"   share of the second kind {np.mean([q['other_share'] for q, _, _ in good]):.4f}, true {np.mean([s for _, _, s in good]):.4f}"
        print(*key, line, "  notes:", dict(collections.Counter(n[:60] for q, _, _ in R for n in q["notes"]).most_common(4)))
        for k in R[0][0]["params"]:
            d = np.array([(q["params"][k] - t[k], q["err"][k]) for q, t, _ in good if k in t and np.isfinite(q["err"][k])], float).T
            if d.size > 2 and d[1].any():
                print(f"    {k:14s} {d[0].mean():+.4f} +- {d[0].std(ddof=1) / np.sqrt(len(d[0])):.4f}   quoted {d[1].mean():.4f}   inside 1.96 err {np.mean(abs(d[0]) < 1.96 * d[1]):.2f}   ({len(d[0])})")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        summary(sys.argv[2])
        raise SystemExit
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    name, seed, N, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    w, how, truth = make(name, seed, N)
    truth = {k: float(v) for k, v in (P.TRUTH | truth).items()} | dict(tau0=0.08, sigma_int=0.1)
    share = float(w["is_other"].mean()) if "is_other" in w else 0.0
    fits = {}
    for label, options in how.items():
        if len(sys.argv) == 6 and label not in sys.argv[5].split(","):
            continue
        start, options = time.time(), dict(options)
        d = P.inputs(take(w, options.pop("rows")) if "rows" in options else w) | options
        f = P.fit(**d, n_start=1)
        fits[label] = {k: f[k] for k in ("params", "err", "nll", "converged", "notes")} | dict(other_share=f.get("other_share"), sec=time.time() - start)
        json.dump(dict(name=name, seed=seed, n=N, fits=fits, truth=truth, share=share, SYNTHETIC=True), open(f"{out}/{name}_{N}_{seed}.json", "w"))

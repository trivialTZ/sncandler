"""Long SYNTHETIC runs behind the numbers of popfit's alt=, host_basis= and limits per supernova (docs/VALIDATION.md).  Each is one sample
of the deep world (z 0.08 to 0.85), step 0.04 and dust cost 0.8 apart unless the name says otherwise.

    python tests/validate_popfit_alternatives.py NAME SEED N OUTDIR           one sample, one json; 5,000 take 1 to 4 minutes
    python tests/validate_popfit_alternatives.py --summary OUTDIR             mean of fit - truth, error of that mean, coverage

NAME      photoz, photoz_no_prior, photoz_sigma_mu     redshift errors 0.02 and 0.04 (1 + z) in the two classes, response (0, 2, -1.3)
          photoz_outlier    5 % scattered by 0.15 (1 + z);    photoz_bias    a mean error of 0.003 (1 + z) in class 1
          photoz_self       drawn by simulate from the likelihood itself
          response_table, response_slope               the response of SALT3 in LSST bands, integrated from the true redshift
          host_swapped, host_unseen                    wrong labels for 2 % + 8 % z of the rows; 8 % of class 1 replaced by a massive neighbour
          band_limit, band_limit_two                   detection in i, or in r or i;  the fits "one" (a single m_lim) and "arrays"
          shape_step, shape_line, shape_ramp           compare_shapes on a step, a line, and a logistic ramp 0.3 dex wide
          with_z                                       a slope 0.04 per dex that changes by -0.05 per unit z
"""
import collections
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.special import expit, ndtr

from sncandler import popfit as P
from sncandler.sky import COSMO

WIN, JZ, TRUE = dict(c_window=(-0.3, 0.3), x1_window=(-3.0, 3.0)), (0.0, 2.0, -1.3), dict(gamma=0.04, r=0.8)
# d(mB, x1, c)/dz of SALT3 fits to noise-free LSST grizy curves at z: x1 = c = 0, redshift moved by 0.01 (1 + z)
ZJ, LSST = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1]), np.array([[0.96, 1.70, -0.78], [-0.24, -5.72, -1.42], [0.29, 2.93, -1.32],
    [0.08, 3.65, -2.00], [-0.09, -3.00, -1.06], [-0.19, 1.11, -1.36], [0.14, 5.69, -1.02], [0.49, 9.83, -1.37], [1.06, 3.84, -1.64]])
# m_band (AB) at maximum - rest-frame B (AB), and its change with c, from SALT3
ZB, BANDS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]), {
    "lssti": np.array([[0.54, -1.88], [0.33, -1.77], [0.18, -1.68], [-0.01, -1.56], [-0.16, -1.41], [-0.17, -1.26], [-0.28, -1.11], [-0.31, -0.96],
                       [-0.28, -0.81], [-0.30, -0.65], [-0.41, -0.50], [-0.42, -0.36], [-0.46, -0.23], [-0.58, -0.10], [-0.66, 0.03], [-0.68, 0.16],
                       [-0.61, 0.28], [-0.59, 0.40]]),
    "lsstr": np.array([[0.06, -1.33], [-0.01, -1.14], [-0.07, -0.98], [-0.10, -0.78], [-0.15, -0.58], [-0.20, -0.42], [-0.27, -0.24],
                       [-0.36, -0.07], [-0.42, 0.07], [-0.39, 0.20], [-0.35, 0.38], [-0.36, 0.57], [-0.33, 0.77], [-0.23, 1.02], [-0.11, 1.33],
                       [0.00, 1.68], [0.04, 2.02], [0.07, 2.33]])}


def take(w, keep, n):
    k = np.flatnonzero(keep)[:n]
    return {a: (b[k] if isinstance(b, np.ndarray) and len(b) == len(w["mB"]) else b) for a, b in w.items()}


def inside(w):
    return (np.abs(w["c"]) < 0.3) & (np.abs(w["x1"]) < 3.0)


def add_redshift_error(w, s, rng, bias=0.0, table=None):
    """Photometric redshifts z + bias + s N(0, 1): mu is taken there, and the light-curve fit moves with it."""
    z = w["z"]
    zp = np.maximum(z + bias + s * rng.normal(size=len(z)), 0.0101)
    g = np.linspace(0, 2, 4001)
    d = np.outer(JZ, zp - z) if table is None else np.array([(lambda Y: np.interp(zp, g, Y) - np.interp(z, g, Y))(np.cumsum(np.interp(g, ZJ, j)) * (g[1] - g[0])) for j in table.T])
    return w | dict(mu=w["mu"] + COSMO.mu(zp) - COSMO.mu(z), mB=w["mB"] + d[0], x1=w["x1"] + d[1], c=w["c"] + d[2], z=zp, z_err=s)


def make(name, seed, N):
    """(sample, {name: options of fit}, truth)"""
    rng, kw, truth = np.random.default_rng(100000 + seed), dict(seed=seed), dict(TRUE)
    if name.startswith(("photoz", "response")):
        w = P.world(int(2.2 * N), "deep", c_window=None, x1_window=None, limit=not name.startswith("response"), **kw, **truth)
        low = w["host_true"] > 0.5
        s = np.where(low, 0.04, 0.02) * (1 + w["z"])
        seen = np.where(rng.random(len(s)) < 0.05, 0.15 * (1 + w["z"]), s) if name == "photoz_outlier" else s
        detected = w["mB"] + rng.normal(0, 0.35, len(s)) < 23.3 if name.startswith("response") else np.ones(len(s), bool)
        w = add_redshift_error(w, seen, rng, 0.003 * low * (1 + w["z"]) if name == "photoz_bias" else 0.0, LSST if name.startswith("response") else None) | dict(z_err=s)
        w = take(w, inside(w) & detected & (w["z"] > 0.0102), N)
        w["selection"] = dict(m_lim=23.3, width=0.35, **WIN)
        z, s = w["z"], w["z_err"]
        if name == "photoz_sigma_mu":
            slope = (COSMO.mu(z + 1e-3) - COSMO.mu(z - 1e-3)) / 2e-3
            return w, {"fit": dict(sigma_mu=np.hypot(w["sigma_mu"], slope * s))}, truth
        response = {"response_table": (ZJ, LSST), "response_slope": np.array([np.interp(z, ZJ, j) for j in LSST.T]).T}.get(name, JZ)
        o = dict(mu=None, alt=P.redshift_alternatives(z, s, response, 15 if name == "photoz_outlier" else 9, prior=None if name == "photoz_no_prior" else "volume",
                                                      outlier=(0.05, 0.15) if name == "photoz_outlier" else None))
        if name == "photoz_self":
            w = P.simulate(P.TRUTH | truth, data=P.inputs(w) | o, seed=seed)
            o = {}
        return w, {"fit": o}, truth
    if name.startswith("host"):
        w = P.world(N, "deep", **kw, **truth)
        p, z, share = w["p_low"].copy(), w["z"], 0.45 * ndtr(0.6 / 0.5) + 0.55 * ndtr(-0.7 / 0.4)                 # share of class 1 before the selection
        if name == "host_swapped":
            f = 0.02 + 0.08 * z
            k = np.flatnonzero(rng.random(N) < f)
            w["p_low"][k] = p[rng.integers(0, N, len(k))]
            alt = dict(weight=np.column_stack([1 - f, f]), p_low=np.column_stack([w["p_low"], np.full(N, share)]))
        else:
            k = np.flatnonzero((w["host_true"] > 0.5) & (rng.random(N) < 0.08))
            w["p_low"][k] = p[rng.choice(np.flatnonzero(w["host_true"] < 0.5), len(k))]
            q = 0.08 * share / (1 - share + 0.08 * share) * (1 - w["p_low"])
            alt = dict(weight=np.column_stack([1 - q, q]), p_low=np.column_stack([np.clip(w["p_low"] / (1 - q), 0, 1), np.ones(N)]))
        return w, {"label": {}, "alternatives": dict(p_low=None, alt=alt)}, truth
    if name.startswith("band_limit"):
        w = P.world(6 * N, "deep", limit=False, **kw, **truth)
        z, e = w["z"], rng.normal(0, 0.35, 6 * N)
        DK = {b: [np.interp(z, ZB, q) for q in v.T] for b, v in BANDS.items()}
        lim = {"lssti": 23.02, "lsstr": 22.92} if name.endswith("two") else {"lssti": 23.02}
        room = np.array([lim[b] - DK[b][0] for b in lim])
        w = take(w | dict(m_lim=room.max(0), k_c=np.choose(room.argmax(0), [DK[b][1] for b in lim])),
                 np.any([w["mB"] + DK[b][0] + DK[b][1] * w["c"] + e < lim[b] for b in lim], 0), N)
        return w, {"arrays": dict(selection=dict(m_lim=w["m_lim"], k_c=w["k_c"], width=0.35, **WIN)), "one": dict(selection=dict(m_lim=23.3, width=0.35, **WIN))}, truth
    if name == "shape_step":
        w = P.world(N, "deep", gamma=0.05, **kw)
        return w, {"shapes": dict(p_low=None, host=w["logm"] - 10, host_err=w["logm_err"])}, dict(gamma=0.05)
    if name == "shape_line":
        return P.world(N, "deep", "linear", gamma=-0.05, mx=-0.4, **kw), {"shapes": {}}, dict(gamma=-0.05 * -1.3)
    if name == "shape_ramp":
        w = P.world(5 * N, "deep", "linear", limit=False, mx=0.0, **kw)
        w["mB"] = w["mB"] + 0.05 * expit(-w["host_true"] / 0.3)
        w = take(w, w["mB"] + rng.normal(0, 0.35, 5 * N) < 23.3, N) | dict(selection=dict(m_lim=23.3, width=0.35, **WIN))
        return w, {"shapes": {}}, dict(gamma=0.05 * float(expit(2) - expit(-7 / 3)))
    if name == "with_z":
        t = {k: v for k, v in P.TRUTH.items() if k not in ("gamma", "mx", "mc", "lt", "r")} | {f"{a}[{b}]": 0.0 for a in ("gamma", "mx", "mc", "lt", "r") for b in ("h", "z", "h z")}
        t |= {"gamma[h]": 0.04, "gamma[h z]": -0.05, "mx[h]": -0.4, "mx[z]": 0.3}
        w = P.world(N, "deep", "linear", limit=False, **kw) | dict(host_basis=("with_z", 0.4))
        return P.simulate(t, data=w, selection=dict(m_lim=23.8, width=0.35, **WIN), seed=1000 + seed), {"fit": {}}, t
    raise SystemExit(__doc__)


def summary(folder):
    rows = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{folder}/*.json")):
        r = json.load(open(f))
        for k, q in r["fits"].items():
            rows[r["name"], r["n"], k].append((q, r["truth"]))
    for key, R in rows.items():
        good = [q for q in R if q[0]["converged"]]
        print(*key, f"{len(good)} of {len(R)} converged")
        for k in R[0][0]["params"]:
            d = np.array([(q["params"][k] - t[k], q["err"][k]) for q, t in good if k in t], float).T
            if d.size > 2 and np.isfinite(d).all() and d[1].any():
                print(f"    {k:12s} {d[0].mean():+.4f} +- {d[0].std(ddof=1) / np.sqrt(len(d[0])):.4f}   quoted {d[1].mean():.4f}   inside 1.96 err {np.mean(abs(d[0]) < 1.96 * d[1]):.2f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        summary(sys.argv[2])
        raise SystemExit
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    name, seed, N, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    start = time.time()
    w, how, truth = make(name, seed, N)
    fits = {}
    for label, options in how.items():
        d = P.inputs(w) | options
        if label == "shapes":
            shapes = ("linear", ("step", 0.0), ("hinge", 0.0), ("hinge", -0.5, 0.5))
            t = P.compare_shapes(d, shapes, h1=-0.6, h0=0.7, n_start=1)["table"]
            fits |= {r["shape"]: dict(params=dict(gamma=r["grey"]), err=dict(gamma=r["err_grey"]), nll=r["nll"], converged=bool(r["converged"])) for r in t.to_dict("records")}
        else:
            f = P.fit(**d, n_start=1)
            fits[label] = {k: f[k] for k in ("params", "err", "nll", "converged", "notes")}
    truth = {k: float(v) for k, v in (P.TRUTH | truth).items()} | dict(tau0=0.08, sigma_int=0.1)
    json.dump(dict(name=name, seed=seed, n=N, fits=fits, truth=truth, sec=time.time() - start, SYNTHETIC=True), open(f"{out}/{name}_{N}_{seed}.json", "w"))

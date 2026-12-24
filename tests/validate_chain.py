"""From SYNTHETIC light curves with photometric redshifts to the brightness step between two kinds of host: does the whole chain hold?

python tests/validate_chain.py curves SEED PART PARTS OUTDIR [--n 5000]     simulate and fit one part of sample SEED
python tests/validate_chain.py scans SEED PART PARTS OUTDIR [--n 5000]      lightcurves.salt_redshift_scan for the supernovae of that sample that pass
python tests/validate_chain.py fits SEED OUTDIR                             the population fits of that sample, printed as one line of JSON
python tests/validate_chain.py summary OUTDIR                               means over the samples (files fit_*.json)

popfit.world draws hosts, dust, x1 and colour with a known answer: supernovae in low-mass hosts are 0.04 mag fainter, and their dust costs
0.8 less per mag of colour... see TRUTH.  Every supernova becomes an LSST light curve (SALT3 with one draw of its model error per band and night,
photon noise of single visits, one visit per band every 5 days).  The photometric redshift scatters by 0.02 (1 + z) in massive hosts and
by 0.04 (1 + z) in the others.  The same curves are then fitted
  true      at the true redshift
  naive     at the photometric redshift, with its error given to popfit as a distance error only
  response  at the photometric redshift, with lightcurves.salt_z_response and popfit.redshift_alternatives
  photoz    with lightcurves.fit_salt_photoz and popfit.redshift_alternatives
  scan      at the photometric redshift, with lightcurves.salt_redshift_scan and popfit.redshift_alternatives
In these five the class of the host is known.  Then the host mass, too, is computed at the photometric redshift (0.12 dex error besides), and with it
the class:
  mass      as scan, with the class from that mass
  joint     with popfit.photoz_alternatives, which knows the mass at every redshift
and cut on the fitted values: a soft limit in mB, |c| < 0.3, |x1| < 3.  No real data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sncandler import lightcurves as L, popfit as P, sky

TRUTH = dict(gamma=0.04, r=0.8, R0=2.8, lt=0.2)
S_Z = (0.02, 0.04)
LIMIT, WIDTH, STEP, NODES = 23.3, 0.35, 5.0, 60
WINDOWS = dict(c_window=(-0.3, 0.3), x1_window=(-3.0, 3.0))


def draw(seed, n):
    w = P.world(int(3.2 * n), survey="deep", limit=False, noise=1e-6, sigma_v=0.0, c_window=None, x1_window=None, seed=seed, **TRUTH)
    rng = np.random.default_rng([seed, 77])
    keep = np.flatnonzero(w["mB"] < LIMIT + 4 * WIDTH)[:n]             # fainter ones never pass
    w = {k: v[keep] for k, v in w.items() if isinstance(v, np.ndarray) and len(v) == int(3.2 * n)}
    s = np.where(w["logm"] >= 10, *S_Z) * (1 + w["z"])
    w["z_err"], w["z_phot"] = s, w["z"] + s * rng.normal(size=len(keep))
    w["p"] = w["host_true"] if set(np.unique(w["host_true"])) <= {0, 1} else (w["logm"] < 10).astype(float)
    w["u"] = rng.uniform(size=len(keep))                                # one draw for the soft limit, the same in every analysis
    return w


def row(r):
    good = r.get("converged") and not any(q in str(r.get("quality")) for q in ("at_bound", "t0_ambiguous")) and np.isfinite(r["cov"]).all()
    return np.r_[r["mB"], r["x1"], r["c"], np.asarray(r["cov"]).ravel()] if good else np.full(12, np.nan)


def curves(seed, part, parts, n):
    from validate_rubin_roman import WIDE, curve
    w = draw(seed, n)
    out = {k: [] for k in ("i", "true", "phot", "response", "photoz")}
    for i in range(part, len(w["z"]), parts):
        rng = np.random.default_rng([seed, i])
        t, _ = curve(rng, w["z"][i], WIDE, STEP, mb_x1_c=(w["mB"][i], w["x1"][i], w["c"][i]))
        zp, e = w["z_phot"][i], w["z_err"][i]
        out["i"].append(i)
        out["true"].append(row(L.fit_salt(t, w["z"][i], 0.0)))
        try:
            r = L.salt_z_response(t, zp, 0.0) if zp > 0.01 else {}
        except Exception as x:                                         # one curve must not stop the run; it is counted as missing
            r = dict(reason=repr(x))
        out["phot"].append(row(r["fit"]) if r.get("ok") else np.full(12, np.nan))
        out["response"].append(np.r_[r["dy_dz"], r["z_lc"], r["z_lc_err"]] if r.get("ok") else np.full(5, np.nan))
        r = L.fit_salt_photoz(t, zp, e, 0.0) if zp > 0.01 else {}
        ok = r.get("converged") and "z_prior" not in str(r["quality"]) and np.isfinite(r["cov_z"]).all()
        out["photoz"].append(np.r_[row(r), r["z"], r["cov_z"].ravel()] if ok else np.full(29, np.nan))
    return {k: np.array(v) for k, v in out.items()}


def scans(seed, part, parts, n, outdir):
    from validate_rubin_roman import WIDE, curve
    w, f = draw(seed, n), [dict(np.load(x)) for x in sorted(Path(outdir).glob(f"curves_{seed}_*.npz"))]
    i, y = (np.concatenate([x[k] for x in f]) for k in ("i", "phot"))
    out = {k: [] for k in ("i", "z", "lnl", "y")}
    for i in np.sort(i[passes(y, w["u"][i])])[part::parts]:
        rng = np.random.default_rng([seed, i])                         # the same curve as in curves()
        t, _ = curve(rng, w["z"][i], WIDE, STEP, mb_x1_c=(w["mB"][i], w["x1"][i], w["c"][i]))
        s = L.salt_redshift_scan(t, w["z_phot"][i], S_Z[1] * (1 + w["z_phot"][i]), 0.0)                  # the class is not known yet: the larger error
        k = len(s["z"]) if s["ok"] else 0
        out["i"].append(i)
        for q, shape in (("z", (NODES,)), ("lnl", (NODES,)), ("y", (NODES, 3))):
            v = np.full(shape, np.nan)
            v[:k] = s[q] if k else np.nan
            out[q].append(v)
    return {k: np.array(v) for k, v in out.items()}


def passes(y, u):
    with np.errstate(invalid="ignore"):
        return (np.isfinite(y).all(1) & (u < ndtr((LIMIT - y[:, 0]) / WIDTH)) & (np.abs(y[:, 2]) < 0.3) & (np.abs(y[:, 1]) < 3))


def fits(seed, outdir, n):
    w, f = draw(seed, n), [dict(np.load(x)) for x in sorted(Path(outdir).glob(f"curves_{seed}_*.npz"))]
    f = {k: np.concatenate([x[k] for x in f]) for k in f[0]}
    w = {k: v[f["i"]] for k, v in w.items()}
    sel = dict(m_lim=LIMIT, width=WIDTH, k_c=0.0, **WINDOWS)
    res = dict(seed=seed, n=len(f["i"]), truth=TRUTH)

    def go(name, k, y, cov, **o):
        o = {"p_low": w["p"], **o}
        if "p_low" in o.get("alt", ()):
            o.pop("p_low")
        r = P.fit(y[k, 0], y[k, 1], y[k, 2], cov[k], selection=sel, **{a: ({b: v[k] for b, v in o[a].items()} if a == "alt" else o[a][k]) for a in o})
        res[name] = dict(n=int(k.sum()), converged=bool(r["converged"]), notes=r["notes"], **{q: [float(r[k].get(q, np.nan)) for k in ("params", "err")] for q in ("gamma", "r", "R0", "lt", "beta", "alpha", "sigma_int")})

    y = f["true"]
    go("true", passes(y, w["u"]), y, y[:, 3:12].reshape(-1, 3, 3), mu=sky.COSMO.mu(w["z"]))
    y, z, e = f["phot"], w["z_phot"], w["z_err"]
    k = passes(y, w["u"]) & np.isfinite(f["response"]).all(1)
    h = 1e-3
    slope = lambda z: (sky.COSMO.mu(z + h) - sky.COSMO.mu(z - h)) / (2 * h)          # noqa: E731
    zz = np.maximum(z, 0.02)
    go("naive", k, y, y[:, 3:12].reshape(-1, 3, 3), mu=sky.COSMO.mu(zz), sigma_mu=slope(zz) * e)
    dy, zl, el = f["response"][:, :3], f["response"][:, 3], f["response"][:, 4]
    v = 1 / (1 / e ** 2 + 1 / el ** 2)
    zc = v * (z / e ** 2 + zl / el ** 2)
    k &= zc > 0.02
    alt = lambda z, s, d, k, **o: {a: _full(b, k) for a, b in P.redshift_alternatives(z[k], s[k], d[k], prior="volume", **o).items()}          # noqa: E731
    go("response", k, y, y[:, 3:12].reshape(-1, 3, 3), alt=alt(zc, np.sqrt(v), dy, k, z_fit=z[k]))
    q = [dict(np.load(x)) for x in sorted(Path(outdir).glob(f"scans_{seed}_*.npz"))]
    if q:
        q = {a: np.concatenate([x[a] for x in q]) for a in q[0]}
        table = {i: dict(z=x[np.isfinite(x)], lnl=l[np.isfinite(x)], y=v[np.isfinite(x)]) for i, x, l, v in zip(q["i"], q["z"], q["lnl"], q["y"]) if np.isfinite(x).sum() > 4}
        k = passes(y, w["u"]) & np.isin(f["i"], list(table)) & (z > 0.02)
        cut, cov = [table[i] for i in f["i"][k]], y[:, 3:12].reshape(-1, 3, 3)
        put = lambda a: {c: _full(b, k) for c, b in a.items()}                                            # noqa: E731
        go("scan", k, y, cov, alt=put(P.redshift_alternatives(z[k], e[k], scan=cut, prior="volume")))
        m_err = np.broadcast_to(w["logm_err"], len(z))
        logm = w["logm"] + 0.4 * (sky.COSMO.mu(np.maximum(z, 0.011)) - sky.COSMO.mu(w["z"]))
        ez = np.where(logm < 10, S_Z[1], S_Z[0]) * (1 + z)               # what a user knows: the error for the class as measured
        go("mass", k, y, cov, alt=put(P.redshift_alternatives(z[k], ez[k], scan=cut, prior="volume")), p_low=ndtr((10 - logm) / m_err))
        go("joint", k, y, cov, alt=put(P.photoz_alternatives(z[k], np.array(S_Z) * (1 + z[k, None]), logm[k], m_err[k], scan=cut, prior="volume")))
    g = f["photoz"]
    y, z, cz = g[:, :12], g[:, 12], g[:, 13:].reshape(-1, 4, 4)
    k = passes(y, w["u"]) & (z > 0.02) & np.isfinite(g).all(1)
    ez, dy = np.sqrt(cz[:, 0, 0]), cz[:, 1:, 0] / cz[:, :1, 0]
    cov = cz[:, 1:, 1:] - dy[:, :, None] * dy[:, None, :] * cz[:, :1, :1]
    go("photoz", k, y, cov, alt=alt(z, ez, dy, k))
    q = f["true"]
    res["scatter"] = dict(photoz=[float(np.nanstd((g[:, 12] - w["z"]) / np.sqrt(g[:, 13])))], z_combined=[float(np.nanstd((zc - w["z"]) / np.sqrt(v)))], median_error_ratio=float(np.nanmedian(np.sqrt(v) / e)),
                          mB=float(np.nanmedian(q[:, 0] - w["mB"])), x1=float(np.nanmedian(q[:, 1] - w["x1"])), c=float(np.nanmedian(q[:, 2] - w["c"])))
    return res


def _full(a, k):
    out = np.full((len(k),) + a.shape[1:], np.nan)
    out[k] = a
    return out


def summary(outdir):
    rows = [json.loads(p.read_text()) for p in sorted(Path(outdir).glob("fit_*.json"))]
    truth = {**P.TRUTH, **rows[0]["truth"]}
    print(f"SYNTHETIC, {len(rows)} samples; fit minus truth, error of the mean; in brackets the same minus the fit at true redshifts")
    for name in ("true", "naive", "response", "photoz", "scan", "mass", "joint"):
        if name not in rows[0]:
            continue
        for q in ("gamma", "r", "R0", "lt", "beta", "alpha", "sigma_int"):
            t = truth[q] if q in truth else float(np.exp(truth["lsi0"]))
            v, e = (np.array([r[name][q][i] if len(r[name][q]) > i else np.nan for r in rows]) for i in (0, 1))
            d = v - np.array([r["true"][q][0] for r in rows])
            m = np.sqrt(len(rows))
            print(f"{name:9s} {q:9s} {np.mean(v) - t:+.4f} +- {np.std(v, ddof=1) / m:.4f}   [{np.mean(d):+.4f} +- {np.std(d, ddof=1) / m:.4f}]   mean error {np.nanmean(e):.4f}, "
                  f"inside 1.96 errors {np.mean(np.abs(v - t) < 1.96 * e):.2f}, supernovae {np.mean([r[name]['n'] for r in rows]):.0f}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("curves", "scans", "fits", "summary"))
    a.add_argument("rest", nargs="+")
    a.add_argument("--n", type=int, default=5000)
    o = a.parse_args()
    warnings.simplefilter("ignore")
    if o.what == "summary":
        return summary(o.rest[0])
    seed, out = int(o.rest[0]), Path(o.rest[-1])
    out.mkdir(parents=True, exist_ok=True)
    if o.what == "curves":
        part, parts = int(o.rest[1]), int(o.rest[2])
        np.savez(out / f"curves_{seed}_{part}.npz", **curves(seed, part, parts, o.n))
    elif o.what == "scans":
        part, parts = int(o.rest[1]), int(o.rest[2])
        np.savez(out / f"scans_{seed}_{part}.npz", **scans(seed, part, parts, o.n, out))
    else:
        r = fits(seed, out, o.n)
        (out / f"fit_{seed}.json").write_text(json.dumps(r))
        print(json.dumps(r))


if __name__ == "__main__":
    main()

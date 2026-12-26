"""Host step when every route keeps the supernovae that pass its own cuts, as a user would have them; the error of the difference from a jackknife over 25 groups of supernovae.

python own_samples.py DATA_DIR FITS_DIR OUT.json SAMPLE MODEL
Routes: spec  cuts on the fit at the spectroscopic redshift
        alt   cuts on the fit at the photometric redshift (docs/rubin-roman.md)
        best  cuts on the fit at the redshift that the scan likes best (z_best), which is then z_fit of photoz_alternatives"""
import json, sys
import numpy as np
import population as Q, compare
from sncandler import popfit as P
data, fits, out, sample, model = sys.argv[1:]
from pathlib import Path
t, R, M = compare.load(Path(data), Path(fits)); T = compare.table(t, R); by = {r["SNID"]: r for r in R}
has = np.array([i in M and M[i].get("grid") is not None and np.isfinite(M[i]["logm"]).sum() > 3 and np.isfinite(M[i]["spec"][0]) for i in T.index]) & T.snn.notna() & T.z_phot.between(.03, 1.3)
if sample == "ia":
    has &= T.snn > 0.5
yb = {}
for i in T.index[has & T.scan_ok]:
    s = by[i]["scan"]; yb[i] = np.array([np.interp(s["z_best"], s["z"], s["y"][:, j]) for j in range(3)])
b_ok = np.array([i in yb and abs(yb[i][1]) < 3 and abs(yb[i][2]) < .3 and by[i]["phot"].get("t0_err", 9) < 3 and by[i]["phot"]["cov"][1, 1] < 2.25 and "t0_ambiguous" not in by[i]["phot"]["quality"] for i in T.index])
sets = dict(spec=has & T.good_spec, alt=has & T.good_phot & T.scan_ok, best=has & b_ok)
group = {i: g for i, g in zip(T.index, np.random.default_rng(1).integers(0, 25, len(T)))}


def part(y, C, o, k):
    n = len(y); cut = lambda v: v[k] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else {a: cut(b) for a, b in v.items()} if isinstance(v, dict) else v          # noqa: E731
    return y[k], C[k], {a: cut(b) for a, b in o.items()}


res = {}
for r, k in sets.items():
    S = T[k]; y, C, o = Q.build(S, by, M, sample, "alt" if r == "best" else r)
    if r == "best":
        ids = list(S.index); zf = np.array([by[i]["scan"]["z_best"] for i in ids]); y = np.array([yb[i] for i in ids]); table, me, *_ = Q.mass_table(M, ids)
        o["alt"] = P.photoz_alternatives(S.z_phot.to_numpy(float), S.z_phot_err.to_numpy(float), (Q.ZG, table), np.hypot(me, .05), scan=[by[i]["scan"] for i in ids], prior=None, mass_function=None, z_fit=zf)
        o["templates"], o["template_names"] = P.distance_templates(o["alt"]["z"], 5)
    if model == "one":
        o |= dict(shared={"R0": "beta"}, depends=("width", "colour", "dust", "brightness"))
    f = P.fit(*y.T, C, **o); g = np.array([group[i] for i in S.index]); J = []
    for j in range(25):
        a, b, c = part(y, C, o, g != j); q = P.fit(*a.T, b, **c, warm=f); J.append({v: q["params"].get(v, np.nan) for v in ("gamma", "alpha", "beta")} | dict(converged=bool(q["converged"])))
    lm = Q.mass_table(M, list(S.index))[2]
    res[r] = dict(n=int(k.sum()), low_mass_share=float((lm < 10).mean()), converged=bool(f["converged"]), notes=f["notes"], **{v: [f["params"][v], f["err"][v]] for v in ("gamma", "alpha", "beta")}, jack=J)
    print(r, {v: res[r][v] for v in ("n", "low_mass_share", "converged", "gamma", "alpha", "beta")}, flush=True)
for r in ("alt", "best"):
    for v in ("gamma", "alpha", "beta"):
        d = np.array([x[v] - z[v] for x, z in zip(res[r]["jack"], res["spec"]["jack"])]); e = np.sqrt(24 / 25 * ((d - d.mean()) ** 2).sum()); res[f"{r}-spec {v}"] = [res[r][v][0] - res["spec"][v][0], e]; print(f"{r} - spec {v}: {res[r][v][0] - res['spec'][v][0]:+.4f} +- {e:.4f}")
json.dump(res, open(out, "w"), indent=1)

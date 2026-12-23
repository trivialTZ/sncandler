"""SYNTHETIC: does fit_tripp return the step that was put in, and does plain least squares?"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sncandler import standardize as S, measure as M
def eiv(d, soft=True):
    p = 1 - M.prob_above(d["logm"], d["logm_err"]) if soft else (d["logm"] < 10).astype(float)
    f = S.fit_tripp(d["mB"], d["x1"], d["c"], d["cov"], d["mu"], p); return f["step"], S.FACTOR * f["err_step"]
def hard(d): return eiv(d, False)
def naive(d):
    X = np.column_stack([(d["logm"] < 10).astype(float), np.ones(len(d["z"])), d["x1"], d["c"]]); y = d["mB"] - d["mu"]
    return S.ols(X, y)[0], S.FACTOR * np.sqrt(S.sandwich(X, y, np.arange(len(y)))[0, 0])
W = {"null": (0.0, dict(step=0.0)), "step .05": (0.05, dict(step=0.05)), "step .05, colour noise x1.6": (0.05, dict(step=0.05, sig=(0.05, 0.3, 0.056))),
     "step .05, no population shift": (0.05, dict(step=0.05, dx=0.0, dc=0.0)), "step .05, mass error .25": (0.05, dict(step=0.05, logm_err=0.25))}
def job(a):
    nm, w, k = a; t, kw = W[w]; e = {"EIV, soft label": eiv, "EIV, hard label": hard, "least squares, hard label": naive}[nm]
    return nm, w, t, *e(S.synthetic_sample(1500, seed=1000 + k, **kw))
if __name__ == "__main__":
    J = [(e, w, k) for e in ("EIV, soft label", "EIV, hard label", "least squares, hard label") for w in W for k in range(60)]
    with ProcessPoolExecutor(8) as ex: r = pd.DataFrame(ex.map(job, J, chunksize=4), columns="estimator world truth value err".split())
    r["inside"] = (r.value - r.truth).abs() <= r.err
    g = r.groupby(["world", "estimator"], sort=False).agg(truth=("truth", "first"), mean=("value", "mean"), scatter=("value", "std"), stated=("err", "mean"), inside=("inside", "mean"))
    print("SYNTHETIC, 60 samples of 1,500 per row"); print(g.round(4).to_string())

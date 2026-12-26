"""Photometric minus spectroscopic route, from the files of run_population.sh.  python summary.py POP_DIR OUT.csv"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
d, rows = Path(sys.argv[1]), []
for m in ("one", "full"):
    for s in ("ia", "full", "none"):
        f = {r: d / f"fit_{s}_{r}_{m}.json" for r in ("spec", "naive", "m_only", "z_only", "alt", "vol")}; f = {r: json.loads(p.read_text()) for r, p in f.items() if p.exists()}
        if "spec" not in f:
            continue
        b = {r: d / f"boot_{s}_{r}_{m}_0.csv" for r in f}; b = {r: pd.read_csv(p).set_index("seed") for r, p in b.items() if p.exists()}
        for r in f:
            if r == "spec":
                continue
            for q in ("gamma", "alpha", "beta") + (("R0", "r", "lt", "tripp_total") if m == "full" else ()):
                v = f[r]["values"][q] - f["spec"]["values"][q]; e, n = np.nan, 0
                if r in b and "spec" in b:
                    x = (b[r][q] - b["spec"][q]).replace([np.inf, -np.inf], np.nan).dropna(); n = len(x); e = float(np.subtract(*x.quantile([.8413, .1587])) / 2)
                rows.append(dict(model=m, sample=s, route=r, n=f[r]["n"], quantity=q, difference=v, error_of_difference=e, draws=n, error_spec_alone=f["spec"]["err"].get(q, np.nan), converged=f[r]["converged"] and f["spec"]["converged"]))
t = pd.DataFrame(rows); t.to_csv(sys.argv[2], index=False); print(t.round(4).to_string(index=False))

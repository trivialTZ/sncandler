"""P(Ia) after the population fit, spectroscopic against photometric route, against spectroscopic types and against BEAMS of the release.  python check_types.py DATA FITS POP"""
import pickle, sys
from pathlib import Path
import numpy as np
import population as Q
data, fits, pop = map(Path, sys.argv[1:4]); T, by, M = Q.prepare(data, fits, "full"); s = T.SNTYPE.to_numpy(); ia, non = np.isin(s, [1, 101]), (s > 1) & ~np.isin(s, [1, 101])
snn, c = T.snn.to_numpy(float), 1 - T.beams_cc.to_numpy(float); k = np.isfinite(c); print(len(T), "supernovae; typed Ia", ia.sum(), "typed other", non.sum(), "| SuperNNova alone: mean", snn.mean().round(3), "Ia above .5", (snn[ia] > .5).sum(), "other above .5", (snn[non] > .5).sum())
for n in ("full", "none"):
    f = {r: pop / f"fit_{n}_{r}_one.pkl" for r in ("spec", "alt")}
    if not all(p.exists() for p in f.values()):
        continue
    p = {r: pickle.load(open(q, "rb"))["p_ia_post"] for r, q in f.items()}
    print({"full": "with the classifier", "none": "without a classifier"}[n], {r: dict(mean=round(float(q.mean()), 3), typed_ia_above=int((q[ia] > .5).sum()), other_above=int((q[non] > .5).sum()), differs_from_BEAMS=int(((q > .5) != (c > .5))[k].sum()), of=int(k.sum())) for r, q in p.items()}, "on different sides of .5 in the two routes", int(((p["spec"] > .5) != (p["alt"] > .5)).sum()))

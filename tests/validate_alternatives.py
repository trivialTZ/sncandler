"""SYNTHETIC supernova positions planted in REAL deep-field galaxies: does the average over candidate hosts repair a host step?

Galaxies, surveys and positions as in validate_hosts_deep.py.  Every candidate gets the catalogue's log mass with an error of 0.15 dex; the
hosts that nobody saw get the prior hosts.unseen_logm.  The SYNTHETIC residual of a supernova is STEP mag when its true host is below
10^10 solar masses, else 0.  Fits of the step:
  named  the class of the named galaxy, taken as true (what a sample without this step does)
  firm   the same for hosts of class 'firm' only
  prob   regression on the probability of class 1 of the named galaxy alone (its mass error, no doubt about the host)
  mix    regression on the probability of class 1 from hosts.alternatives(below=10)
  best   regression on the probability of class 1 when the right galaxy is known (its mass error only)
Printed too: the mean log mass of true hosts, named hosts and the average over candidates, and the calibration of the class probability.

Usage: python tests/validate_alternatives.py SURVEY [N=400] [SEED=1] [MODE=spec|photo|none_zu] [OUT.csv]
MODE with _deep behind it: with Rules.deep_unseen.                                                                          N supernovae per redshift bin
"""
import dataclasses
import sys
import warnings

import numpy as np
import pandas as pd
import validate_hosts_deep as V
from sncandler import hosts as H, measure

STEP, ERR = 0.04, 0.15


def slope(x, low):
    """Step that a straight fit on x finds when only the true class makes one."""
    x = x - x.mean()
    return STEP * (x * low).sum() / (x ** 2).sum()


def run(survey, n=400, seed=1, mode="spec"):
    rng = np.random.default_rng(seed)
    mode, _, deep = mode.partition("_deep") if mode.endswith("_deep") else (mode, "", None)
    rules = dataclasses.replace(V.DEEP if mode == "none_zu" else H.NEARBY, deep_unseen=deep is not None)
    err = {"spec": 0.001, "photo": 0.08, "none_zu": np.nan}[mode]
    F = [V.observe(V.galaxies(*v), survey, rng) for v in V.FIELDS.values()]
    out = []
    for lo, hi in V.ZBINS:
        P = pd.concat([a[a.z.between(lo, hi)].assign(field=k, row=lambda d: d.index) for k, (a, _, _) in enumerate(F)], ignore_index=True)
        w = V.A_RATE * 10 ** P.logM + V.B_RATE * 10 ** V.sfms(P.logM, P.z)
        S = P.iloc[rng.choice(len(P), n, p=w / w.sum())].reset_index(drop=True)
        S["ra_sn"], S["dec_sn"] = np.transpose([V.plant(g.re, g.q, g.pa, g.n, g.ra, g.dec, rng) for g in S.itertuples()])
        S["z_sn"] = np.maximum(S.z + rng.normal(0, err, n), 0.02) if np.isfinite(err) else np.nan
        for k, (a, c, spec) in enumerate(F):
            s = S[S.field == k].reset_index(drop=True)
            t = pd.DataFrame(dict(ra=s.ra_sn, dec=s.dec_sn, z=s.z_sn, z_err=err))
            d = H.decide_many(t, c, spec, rules=rules)
            q = H.candidate_table(d.assign(z=t.z), p_review=0.75)
            ids = pd.to_numeric(q.source_id, errors="coerce").to_numpy(float)
            truth = a.logM.reindex(ids).to_numpy()
            q["logm"], q["logm_err"] = truth + rng.normal(0, ERR, len(q)), np.where(np.isfinite(truth), ERR, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = H.alternatives(q, "logm", "logm_err", unseen="mass")
                p = H.alternatives(q, "logm", "logm_err", unseen="mass", below=10)
            wt = np.nan_to_num(p["weight"])
            wt = wt / np.where(wt.sum(1) > 0, wt.sum(1), np.nan)[:, None]
            own = np.where(s.seen, s.owner, -1)
            named = q[q.kind == "named"].set_index("sn").logm.reindex(range(len(s))).to_numpy()
            best = a.logM.reindex(np.where(s.seen, s.owner, s.row)).to_numpy() + rng.normal(0, ERR, len(s))
            out.append(pd.DataFrame(dict(zbin=f"{lo}-{hi}", logM=s.logM, named=named, right=(d.host_source_id.astype("float").to_numpy() == own), klass=d.host_class, p_host=d.p_host, p_none=d.p_none, seen=s.seen,
                                         p_low=(wt * np.nan_to_num(p["p_low"])).sum(1), mean=(wt * np.nan_to_num(m["host"])).sum(1), used=np.isfinite(wt.sum(1)),
                                         prob=1 - measure.prob_above(named, np.full(len(s), ERR), 10.0),
                                         best=1 - measure.prob_above(best, np.full(len(s), ERR), 10.0))))
    return pd.concat(out, ignore_index=True)


def report(D, seed=0, draws=300):
    rng = np.random.default_rng(seed)
    low = (D.logM < 10).to_numpy()
    ok = (D.used & D.named.notna()).to_numpy()
    print(f"{len(D)} planted, {ok.sum()} with a named host and weights; right host {D.right[ok].mean():.3f}; mean log M true {D.logM[ok].mean():.3f} named {D.named[ok].mean():.3f} mixture {D['mean'][ok].mean():.3f}")
    print(f"below 10: true {low[ok].mean():.3f} named {(D.named[ok] < 10).mean():.3f} mixture {D.p_low[ok].mean():.3f}")
    print(D[ok].assign(low=low[ok]).groupby(pd.cut(D.p_low[ok], [-0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 1.01]), observed=True).agg(n=("low", "size"), predicted=("p_low", "mean"), true=("low", "mean")).round(3).to_string())
    print("P(host) of all with a named host:")
    g = D[D.named.notna() & D.p_host.notna()]
    print(g.groupby(pd.cut(g.p_host, [-0.01, 0.2, 0.5, 0.8, 0.95, 1.0]), observed=True).agg(n=("right", "size"), predicted=("p_host", "mean"), true=("right", "mean")).round(3).to_string())
    print(f"hosts that no catalogue holds {1 - D.seen.mean():.3f}, mean p_none {D.p_none.mean():.3f}")
    al = D.used.to_numpy()
    print(f"all {al.sum()} with weights, named host or not: below 10 true {low[al].mean():.3f} mixture {D.p_low[al].mean():.3f}, step {slope(D.p_low[al].to_numpy(float), low[al]):.4f}")
    for name, k, x in (("named", ok, (D.named < 10).to_numpy(float)), ("firm", ok & (D.klass == "firm").to_numpy(), (D.named < 10).to_numpy(float)),
                       ("prob", ok, D.prob.to_numpy(float)), ("mix", ok, D.p_low.to_numpy(float)), ("best", ok, D.best.to_numpy(float))):
        i = np.flatnonzero(k)
        boot = [slope(x[j], low[j]) for j in (rng.choice(i, len(i)) for _ in range(draws))]
        print(f"{name:6s} step {slope(x[i], low[i]):.4f} +- {np.std(boot):.4f}  (truth {STEP}, {len(i)} supernovae)")


if __name__ == "__main__":
    D = run(sys.argv[1], *(int(v) for v in sys.argv[2:4]), *sys.argv[4:5])
    if len(sys.argv) > 5:
        D.to_csv(sys.argv[5], index=False)
    report(D)

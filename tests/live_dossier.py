"""REAL public data, live archives: `sncandler sn` from the NAME ONLY for random ZTF DR2 supernovae, compared with DR2's own
table (position, redshift, host, SALT2 x1, c, t0, coverage flag, host mass).  DR2's values are never given to the dossier.

DR2 fitted SALT2.4 to forced photometry; here SALT2 version 2.4 (sncosmo 'salt2' 2.4) is fitted to ALeRCE ALERT photometry,
so differences mix the photometry and the fit.  Seed fixed before looking: 20261217.
Usage: python tests/live_dossier.py [N] [OUTDIR] [SEED] [DR2_TABLES_DIR or -] [K/M]   (resumable: a JSON already in OUTDIR is reused;
K/M builds only rows K, K+M, ... so M processes can share the list; rerun without K/M for the summary of all)
Without DR2_TABLES_DIR the two public DR2 tables (1.5 MB and 0.3 MB) are fetched once from ztfcosmo.in2p3.fr into the sncandler cache.
"""
import io, json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from sncandler import dossier as D, query, sky

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "live_dossier_out")
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20261217
PART = tuple(int(x) for x in sys.argv[5].split("/")) if len(sys.argv) > 5 else None
OUT.mkdir(parents=True, exist_ok=True)


def dr2(name):
    if len(sys.argv) > 4 and sys.argv[4] != "-":
        return pd.read_csv(Path(sys.argv[4]) / f"{name}.csv")
    return pd.read_csv(io.BytesIO(query.fetch(f"https://ztfcosmo.in2p3.fr/download/tables__{name}.csv", None, lambda b: "" if b[:200].count(b",") > 3 else "not a table", timeout=120, suffix="csv")))


T = dr2("snia_data").merge(dr2("globalhost_data"), on="ztfname", how="left")
S = T[T.iau_name.notna()].sample(N, random_state=SEED).reset_index(drop=True)


def nmad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.median(x)), float(1.4826 * np.median(np.abs(x - np.median(x)))), len(x)) if len(x) else (np.nan, np.nan, 0)


rows = []
for k, r in S.iterrows():
    js = OUT / (D._safe(r.iau_name) + ".json")
    if PART and k % PART[1] != PART[0] - 1 and not js.exists():
        continue
    if js.exists():
        d = json.loads(js.read_text())
    else:
        try:
            d = D.build(str(r.iau_name), salt=("salt2", "2.4")).as_dict()
        except Exception as e:                       # the dossier should never raise; record it if it does
            print(k, r.iau_name, "RAISED", type(e).__name__, e, flush=True)
            continue
        js.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    V = {a: b["value"] for a, b in d["values"].items()}
    E = {a: b["err"] for a, b in d["values"].items()}
    o = dict(name=r.iau_name, ztf=r.ztfname, dr2_type=f"{r.sn_type}/{r.sub_type}", dr2_zsource=r.source, **{f"step_{s}": v for s, v in d["steps"].items()},
             failed="|".join(sorted({a["service"] for a in d["asked"] if a["status"] == D.FAILED})))
    if V.get("ra") is not None:
        o["pos_off"] = float(sky.separation(V["ra"], V["dec"], r.ra, r.dec))
        o["pos_src"] = d["values"]["ra"]["source"]
    if V.get("z") is not None:
        o.update(dz=V["z"] - r.redshift, z_src=d["values"]["z"]["source"])
    o["host_class"] = V.get("host_class")
    if V.get("host_ra") is not None and np.isfinite(r.ra_host):
        o["host_off_dr2"] = float(sky.separation(V["host_ra"], V["host_dec"], r.ra_host, r.dec_host))
    if V.get("host_logm") is not None and np.isfinite(r.mass):
        o["dlogm"] = V["host_logm"] - r.mass
    o["ztf_found"] = V.get("ztf_name")
    o["ztf_match"] = V.get("ztf_name") == r.ztfname
    o["cov_ours"], o["cov_dr2"], o["fitq_dr2"] = V.get("lc_coverage_pass"), r.lccoverage_flag, r.fitquality_flag
    o["salt_reason"] = next((a["note"] for a in d["asked"] if a["service"] == "SALT fit" and a["status"] != D.FOUND), "")
    if V.get("salt_x1") is not None:
        o.update(dx1=V["salt_x1"] - r.x1, dc=V["salt_c"] - r.c, dt0=V["salt_t0"] - r.t0, x1=V["salt_x1"], c=V["salt_c"],
                 px1=(V["salt_x1"] - r.x1) / np.hypot(E["salt_x1"], r.x1_err), pc=(V["salt_c"] - r.c) / np.hypot(E["salt_c"], r.c_err),
                 at_bound=V.get("salt_quality", "ok") != "ok")                    # a fit that is not usable has no salt_x1 at all
    rows.append(o)
    print(k, r.iau_name, {s: v for s, v in d["steps"].items()}, f"off {o.get('pos_off', np.nan):.2f}\" dz {o.get('dz', np.nan):+.4f} "
          f"dx1 {o.get('dx1', np.nan):+.2f} dc {o.get('dc', np.nan):+.3f}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(OUT / "compare_dr2.csv", index=False)
print(f"\n{len(R)} of {N} supernovae; DR2 SALT2.4 (forced photometry) against dossier SALT2 2.4 (ALeRCE alert photometry)")
print("position offset (arcsec) median %.2f NMAD %.2f n %d; > 1\": %d; sources %s" % (*nmad(R.pos_off), (R.pos_off > 1).sum(), R.pos_src.value_counts().to_dict()))
print("z - DR2: median %+.5f NMAD %.5f n %d; |dz| > 0.005: %d" % (*nmad(R.dz), (R.dz.abs() > 0.005).sum()))
print("  adopted z source vs DR2 z source:\n" + pd.crosstab(R.z_src.fillna("none"), R.dr2_zsource).to_string())
h = R.dropna(subset=["host_off_dr2"])
print(f"host within 1\" of DR2's: {(h.host_off_dr2 <= 1).sum()} of {len(h)} with both; by class: "
      + str(h.assign(ok=h.host_off_dr2 <= 1).groupby("host_class").ok.agg(["sum", "count"]).to_dict("index")))
print("log M (Taylor+11, ours) - DR2: median %+.3f NMAD %.3f n %d" % nmad(R.get("dlogm", pd.Series(dtype=float))))
print(f"ZTF name found from the IAU name: {R.ztf_match.sum()} of {len(R)}")
f = R[R.dx1.notna()] if "dx1" in R else R.iloc[:0]
print(f"SALT fit converged: {len(f)} of {len(R)}; failed: " + str(R[R.get('dx1', pd.Series(np.nan, index=R.index)).isna()].salt_reason.value_counts().to_dict()))
for lab, g in (("all converged", f), ("ours coverage pass, salt_quality ok", f[(f.cov_ours == True) & (~f.at_bound)]),       # noqa: E712
               ("and DR2 coverage + fit flags 1", f[(f.cov_ours == True) & (~f.at_bound) & (f.cov_dr2 == 1) & (f.fitq_dr2 == 1)])):      # noqa: E712
    print(f"  {lab}: n {len(g)}; dx1 %+.3f NMAD %.3f; dc %+.4f NMAD %.4f; dt0 %+.2f d NMAD %.2f; pull x1 NMAD %.2f, c NMAD %.2f"
          % (nmad(g.dx1)[0], nmad(g.dx1)[1], nmad(g.dc)[0], nmad(g.dc)[1], nmad(g.dt0)[0], nmad(g.dt0)[1], nmad(g.px1)[1], nmad(g.pc)[1]))
print("coverage, ours (rows) vs DR2 lccoverage_flag (columns):\n" + pd.crosstab(R.cov_ours.astype(str), R.cov_dr2).to_string())
print("services that failed on some row: " + str(pd.Series([x for s in R.failed for x in s.split("|") if x]).value_counts().to_dict()))

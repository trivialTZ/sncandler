"""REAL public data, live archives: hosts of nearby SNe Ia named in the Asiago catalogue (VizieR B/sn/sncat), against find_host.

Truth set: Ia, host velocity 0-9000 km/s, discovered 1990 or later; 300 drawn with seed 20261217 and split once into 'dev' and
'test' halves.  The named host is placed by CDS Sesame; Asiago's own galaxy position is rounded (1 s in RA), so it is used only
for anonymous or unresolvable hosts (then 10" counts as agreement, otherwise 5").  Rows whose resolved host lies more than
15" from Asiago's own position are dropped (the name and the position disagree).  The transient redshift given to the rule is
Asiago's host velocity / c with z_err = .001; the host itself is never given.  Both rules run on the same replies (query.gather):
'before' = find_host(nearby=False), 'previous' = the default before p_host (PREVIOUS), 'after' = find_host() with p_host.
Disagreements still need a look (look.montage): the list has errors.
Usage: python tests/live_nearby_hosts.py [dev|test|all] [OUT.csv] [WORKERS]
"""
import io, re, sys, time, urllib.parse, warnings
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from sncandler import query as Q, hosts as H, sky
import dataclasses
PREVIOUS = dataclasses.replace(H.NEARBY, calibrated=False, light_tiebreak=False, extras=False, dlr_light=False, star_snr=0.0)   # find_host's default before


def truth_set():
    b = Q.fetch("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", [("-source", "B/sn/sncat"), ("-out.max", "unlimited"), ("-out.all", "")],
                lambda x: "" if b"\n#Table" in x else "no table", suffix="tsv", timeout=120)
    L = [x for x in b.decode().splitlines(keepends=True) if not x.startswith("#") and x.strip()]
    t = pd.read_csv(io.StringIO("".join([L[0]] + L[3:])), sep="\t", dtype=str).apply(lambda s: s.str.strip())
    t["HRV"], t["yr"] = pd.to_numeric(t.HRV, errors="coerce"), pd.to_numeric(t.SN.str[:4], errors="coerce")
    s = t[t.Type.str.startswith("Ia", na=False) & (t.HRV < 9000) & (t.HRV > 0) & (t.yr >= 1990) & t.RAJ2000.str.len().gt(5)]
    s = s.sample(300, random_state=20261217).reset_index(drop=True)
    s["half"] = np.where(np.random.default_rng(20261217).permutation(len(s)) < 150, "dev", "test")

    def deg(r, d):
        h, m, x = (float(v) for v in r.split())
        a, b_, c = (abs(float(v)) for v in d.split())
        return 15 * (h + m / 60 + x / 3600), (-1 if d.strip().startswith("-") else 1) * (a + b_ / 60 + c / 3600)
    s[["sn_ra", "sn_dec"]] = [deg(a, b_) for a, b_ in zip(s.RAJ2000, s.DEJ2000)]
    s[["ra_asiago", "dec_asiago"]] = [deg(a, b_) for a, b_ in zip(s.RAG, s.DEG)]
    Q.MIN_GAP["cds.unistra.fr"], Q.DOWN_AFTER = 1.5, 1000
    pos = [sesame(g) for g in s.Galaxy]
    s["g_ra"], s["g_dec"], s["approx"] = [p[0] for p in pos], [p[1] for p in pos], [p[2] for p in pos]
    s.loc[s.approx, "g_ra"], s.loc[s.approx, "g_dec"] = s.ra_asiago[s.approx], s.dec_asiago[s.approx]
    s["z"] = s.HRV / sky.C_KMS
    keep = s.approx | (sky.separation(s.g_ra, s.g_dec, s.ra_asiago, s.dec_asiago) <= 15)
    return s[keep].reset_index(drop=True)


def sesame(g):
    """(ra, dec, approximate) of an Asiago host name; approximate = anonymous or not resolved (Asiago's rounded position)."""
    pats = ((r"^NGC\s*(\d+)(.*)$", lambda m: f"NGC {int(m[1])}{m[2]}"), (r"^IC\s*(\d+)(.*)$", lambda m: f"IC {int(m[1])}{m[2]}"),
            (r"^UGC\s*(\d+)(.*)$", lambda m: f"UGC {int(m[1])}{m[2]}"), (r"^PGC0*(\d+)$", lambda m: f"PGC {int(m[1])}"),
            (r"^M([+-]\d+)-(\d+)-(\d+)(.*)$", lambda m: f"MCG{m[1]}-{m[2]}-{int(m[3]):03d}{m[4]}"), (r"^E(\d+)-G?(\d+)(.*)$", lambda m: f"ESO {m[1]}-{int(m[2])}{m[3]}"),
            (r"^CGCG\s*(\d+)-(\d+)$", lambda m: f"CGCG {int(m[1]):03d}-{int(m[2]):03d}"), (r"^IRAS(.*)$", lambda m: f"IRAS {m[1]}"))
    name = next((f(m) for p, f in pats if (m := re.match(p, g))), "")
    if not name or re.match(r"^A\d{6}[+-]\d{4}$", g):
        return np.nan, np.nan, True
    for _ in range(3):
        try:
            x = Q.fetch("https://cds.unistra.fr/cgi-bin/nph-sesame/-ox/SNV?" + urllib.parse.quote(name), check=lambda b: "" if b"<Sesame" in b else "not Sesame",
                        suffix="xml").decode("utf-8", "replace")
            m = re.search(r"<jradeg>([-0-9.eE+]+)</jradeg>\s*<jdedeg>([-0-9.eE+]+)</jdedeg>", x)
            return (float(m[1]), float(m[2]), False) if m else (np.nan, np.nan, True)
        except Q.SourceDown:
            time.sleep(20)
    raise SystemExit(f"Sesame did not answer for {name}: rerun later (replies are cached)")


def one(r):
    o = dict(SN=r["SN"])
    t0 = time.time()
    try:
        T, bad = Q.gather(r["sn_ra"], r["sn_dec"], r["z"], 1e-3)
    except Exception as e:
        return dict(o, before_class="error", after_class="error", note=f"{type(e).__name__}: {e}"[:150])
    o["after_secs"], o["after_down"] = time.time() - t0, "|".join(sorted(bad))
    for tag, rules in (("before", H.RULES), ("previous", PREVIOUS), ("after", H.NEARBY)):
        d = Q.decide_tables(r["sn_ra"], r["sn_dec"], r["z"], T, 1e-3, nearby=rules.near_zmax > 0, rules=rules)
        o.update({f"{tag}_class": d.klass, f"{tag}_p_host": d.p_host, f"{tag}_p_none": d.p_none, f"{tag}_d_dlr": d.d_dlr, f"{tag}_reasons": "; ".join(f"{w} ({p:+g})" for w, p in d.reasons)})
        for k, g in (("host", d.host), ("alt", d.runner_up)):
            if g is not None:
                o[f"{tag}_{k}_sep"] = float(sky.separation(g.ra, g.dec, r["g_ra"], r["g_dec"]))
                o[f"{tag}_{k}_name"], o[f"{tag}_{k}_ra"], o[f"{tag}_{k}_dec"] = g.name, g.ra, g.dec
    return o


if __name__ == "__main__":
    S = truth_set()
    half = sys.argv[1] if len(sys.argv) > 1 else "dev"
    S = S if half == "all" else S[S.half == half]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as p:
        R = pd.DataFrame(p.map(one, [r._asdict() for r in S.itertuples(index=False)], chunksize=1))
    R = R.merge(S[["SN", "Galaxy", "approx", "z", "half", "sn_ra", "sn_dec", "g_ra", "g_dec"]], on="SN")
    if len(sys.argv) > 2:
        R.to_csv(sys.argv[2], index=False)
    tol = np.where(R.approx, 10.0, 5.0)
    for tag in ("before", "previous", "after"):
        R["right"] = (R[f"{tag}_host_sep"] <= tol) & (R[f"{tag}_class"] != "no_host")
        R["alt_right"] = R.get(f"{tag}_alt_sep", pd.Series(np.nan, index=R.index)) <= tol
        print(tag, "right / all by class:", {k: f"{int(g.right.sum())}/{len(g)}" for k, g in R.groupby(f"{tag}_class")},
              f"| all {int(R.right.sum())}/{len(R)} | runner-up right when host wrong: {int((~R.right & R.alt_right).sum())}")
    R["pbin"] = pd.cut(R.after_p_host, [0, 0.5, 0.8, 0.95, 1.0])
    R["right"] = (R.after_host_sep <= tol) & (R.after_class != "no_host")
    print("after: mean p_host against agreement:", R.groupby("pbin", observed=True).agg(n=("right", "size"), p=("after_p_host", "mean"), right=("right", "mean")).round(3).to_dict("index"))
    print("seconds per SN (this run; cached replies are fast):", round(R.after_secs.median(), 1))

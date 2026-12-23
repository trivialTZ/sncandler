"""End-to-end check of the host tools against published host tables (network; nothing is shipped: the tables come from VizieR).

From SUPERNOVA positions (Childress+13: host positions) through dossier.build(parts=dust, host, hostspec), then against
  Neill+09 (J/ApJ/707/1449: mass, sSFR, age), Jones+18 (J/ApJ/867/108: mass), Pan+14 (J/MNRAS/438/1391: mass, photometric and
  spectroscopic SFR, age, O/H), Childress+13 (J/ApJ/770/107: mass, sSFR, EW(Halpha), class), Hakobyan+20 (J/MNRAS/499/1424: age),
and against two third opinions that are not supernova papers: z0MGS (Leroy+19; nearby galaxies) and MPA-JHU DR8 (galSpecExtra).
Published tables differ among themselves; the script prints that baseline beside ours.  No supernova brightness, width or colour is read.

usage (in a work folder WORK; results of 2026-12-17 are in docs/VALIDATION.md section 6):
  python tests/validate_hostcard.py truth  WORK          # fetch the published tables -> WORK/truth.csv
  python tests/validate_hostcard.py run    WORK [N]      # 148 positions, N processes (default 4; the image service refuses more than ~5); resumable
  python tests/validate_hostcard.py score  WORK          # tables: host found, mass, SFR, age, spectra; baseline between published tables
  python tests/validate_hostcard.py third  WORK          # ours and each published table against z0MGS and MPA-JHU
"""
import glob, io, json, sys, time, traceback, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
SEED = 20261220
NAMED = [("SN 2011fe", 210.7742, 54.2737, 0.000804), ("SN 2014J", 148.9256, 69.6739, 0.000677), ("SN 2007af", 215.5876, -0.3938, 0.005464),
         ("SN 2012fr", 53.4006, -36.1268, 0.005457), ("SN 1994D", 188.5097, 7.7016, 0.002058), ("SN 2006dd", 50.6730, -37.2040, 0.00587),
         ("SN 2011by", 178.9396, 55.3261, 0.002843), ("SN 2005df", 64.4077, -62.7693, 0.004350)]
TABLES = dict(neill1="J/ApJ/707/1449/table1", neill2="J/ApJ/707/1449/table2", child="J/ApJ/770/107/galaxies", pan="J/MNRAS/438/1391/sample",
              pan2="J/MNRAS/438/1391/table2", hak="J/MNRAS/499/1424/table13", jones="J/ApJ/867/108/localsn")


def nmad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def line(name, x, extra=""):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(float)
    print(f"  {name:<50s} n {len(x):3d}" + (f"  median {np.median(x):+.2f}  NMAD {nmad(x):.2f}  beyond 0.5 dex of the median: {np.mean(np.abs(x - np.median(x)) > 0.5):.0%} {extra}" if len(x) else ""))


def truth(work):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from sncandler import query as q

    def vt(src):
        b = q.fetch("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", [("-source", src), ("-out.max", "5000"), ("-out", "**"), ("-out.add", "_RAJ,_DEJ")],
                    lambda x: "" if b"\n#Table" in x else "bad", suffix="tsv", timeout=60, tries=5).decode("utf8", "replace")
        L = [l for l in b.splitlines() if l.strip() and not l.startswith("#")]
        n = L[0].split("\t")
        t = pd.DataFrame([[v.strip() for v in r.split("\t")] for r in L[3:] if len(r.split("\t")) == len(n)], columns=n)
        t = t.loc[:, ~t.columns.duplicated()]
        for c in t:
            v = pd.to_numeric(t[c], errors="coerce")
            if v.notna().sum() == (t[c] != "").sum():
                t[c] = v
        return t
    n1, n2, ch, pan, p2, hak, jo = (vt(TABLES[k]) for k in ("neill1", "neill2", "child", "pan", "pan2", "hak", "jones"))
    f = lambda t, c: pd.to_numeric(t[c], errors="coerce")
    m = n1.merge(n2[["Host", "Age", "b_M*", "M*", "B_M*", "sSFR", "_RA", "_DE"]].rename(columns={"_RA": "hra", "_DE": "hdec"}), on="Host", how="inner")
    R = [pd.DataFrame(dict(src="Neill+09", sn="SN " + m.SN.astype(str), ra=f(m, "_RA"), dec=f(m, "_DE"), z=10 ** f(m, "cz") / 299792.458, host=m.Host, hra=f(m, "hra"), hdec=f(m, "hdec"),
                           logm=f(m, "M*"), ssfr=f(m, "sSFR"), age=10 ** f(m, "Age") / 1e9)),
         pd.DataFrame(dict(src="Childress+13", sn=ch.SN, z=f(ch, "z"), hra=f(ch, "_RAJ2000"), hdec=f(ch, "_DEJ2000"), logm=f(ch, "logM*"), ssfr=f(ch, "sSFR"), oh=f(ch, "ZT04"),
                           ewha=f(ch, "EWHa"), cls=ch.Class))]
    p = pan.merge(p2[["SN", "zh"]], on="SN", how="left")
    R.append(pd.DataFrame(dict(src="Pan+14", sn=p.SN, ra=f(p, "_RAJ2000"), dec=f(p, "_DEJ2000"), z=f(p, "zh"), logm=f(p, "M*"), sfr=f(p, "logSFRp"), sfr_spec=f(p, "logSFRs"),
                               oh=f(p, "e(O)"), age=10 ** f(p, "logAge"))))
    R.append(pd.DataFrame(dict(src="Hakobyan+20", sn="SN " + hak.SN.astype(str), ra=f(hak, "_RA"), dec=f(hak, "_DE"), host=hak.Gal, dist=f(hak, "Dist"), rmag=f(hak, "rmag"), age=f(hak, "Age"))))
    c = SkyCoord(jo.RAH.astype(str).tolist(), jo.DEH.astype(str).tolist(), unit=(u.hourangle, u.deg))
    R.append(pd.DataFrame(dict(src="Jones+18", sn="SN " + jo.SN.astype(str), ra=f(jo, "_RAJ2000"), dec=f(jo, "_DEJ2000"), z=f(jo, "z"), hra=c.ra.deg, hdec=c.dec.deg, logm=f(jo, "Mass"))))
    t = pd.concat(R, ignore_index=True)
    t.to_csv(work / "truth.csv", index=False)
    print(t.groupby("src").agg({"sn": "size", "ra": "count", "logm": "count", "ssfr": "count", "age": "count"}))


def sample(work):
    t = pd.read_csv(work / "truth.csv")
    rng = np.random.default_rng(SEED)
    pick = lambda q, n: q.iloc[rng.permutation(len(q))[:n]]
    ne = pick(t[t.src.str.startswith("Neill") & t.logm.notna() & t.ra.notna()], 36)
    jo = t[t.src.str.startswith("Jones") & t.logm.notna() & t.ra.notna()]
    jo = pick(jo[~jo.sn.isin(ne.sn)], 30)
    pa = t[t.src.str.startswith("Pan") & t.logm.notna()]
    pa = pd.concat([pick(pa[pa.sfr_spec.notna()], 30), pick(pa[pa.sfr_spec.isna()], 6)])
    ha = pick(t[t.src.str.startswith("Hak") & t.rmag.notna()], 20)
    ch = pick(t[t.src.str.startswith("Child") & t.logm.notna() & t.ewha.notna() & (t.hdec > -30)], 24)
    rows = []
    for tag, q, at in (("N", ne, False), ("J", jo, False), ("P", pa, False), ("H", ha, False), ("C", ch, True)):
        for r in q.itertuples():
            z = r.z if np.isfinite(r.z) else (r.dist * 73.0 / 299792.458 if np.isfinite(r.dist) else None)        # Hakobyan+20 gives distances (H0 73)
            rows.append(dict(label=f"{tag}_{str(r.sn).replace(' ', '')}", sn=r.sn, src=r.src, ra=float(r.hra if at else r.ra), dec=float(r.hdec if at else r.dec), z=z, at_host=at))
    rows += [dict(label="B_" + n.replace(" ", ""), sn=n, src="named", ra=ra, dec=dec, z=z, at_host=False) for n, ra, dec, z in NAMED]
    s = pd.DataFrame(rows)
    s.to_csv(work / "sample.csv", index=False)
    return s


def _one(a):
    r, out = a
    from sncandler import dossier as D
    js = Path(out) / (r["label"] + ".json")
    if js.exists():
        return r["label"], "have"
    t0 = time.time()
    try:
        d = D.build(r["sn"], r["ra"], r["dec"], r["z"], parts=("dust", "host", "hostspec"), host_mode="standard", at_host=bool(r["at_host"]))
        o = d.as_dict()
        o.update(seconds=round(time.time() - t0, 1), label=r["label"])
        js.write_text(json.dumps(o, ensure_ascii=False))
        return r["label"], f"ok {o['seconds']} s"
    except Exception as e:
        js.with_suffix(".err").write_text(traceback.format_exc())
        return r["label"], f"ERROR {type(e).__name__}: {e}"[:200]


def run(work, n=4):
    from multiprocessing import Pool
    (work / "json").mkdir(exist_ok=True)
    with Pool(n) as p:
        for lab, st in p.imap_unordered(_one, [(r, str(work / "json")) for r in sample(work).to_dict("records")]):
            print(time.strftime("%H:%M:%S"), lab, st, flush=True)


def merged(work):
    from sncandler import sky
    T, S, rows = pd.read_csv(work / "truth.csv"), pd.read_csv(work / "sample.csv"), []
    for f in sorted(glob.glob(str(work / "json" / "*.json"))):
        d = json.load(open(f))
        val = d["values"]
        g = lambda k: val.get(k, {}).get("value")
        V = lambda k: g(k) if isinstance(g(k), (int, float)) else np.nan
        E = lambda k: val.get(k, {}).get("err") if isinstance(val.get(k, {}).get("err"), (int, float)) else np.nan
        s = S[S.label == d["label"]].iloc[0]
        t = T[(T.sn == s.sn) & (T.src == s.src)]
        t = t.iloc[0] if len(t) else pd.Series(dtype=float)
        ew = [V("hostspec_ew_halpha"), V("hostspec_ew_halpha_off")]
        r = dict(label=d["label"], src=s.src, sn=s.sn, z=s.z, sec=d.get("seconds"), klass=g("host_class"), hra=V("host_ra"), hdec=V("host_dec"), phot=g("host_photometry"),
                 dist=V("host_distance_mpc"), z_cmb=V("z_cmb"), logm=V("host_logm"), logm_err=E("host_logm"), logm_rej=V("host_logm_rejected"), g_m=g("host_logm_grade"),
                 colour=V("host_logm_colour"), sfr=V("host_log_sfr"), g_s=g("host_log_sfr_grade"), ssfr=V("host_log_ssfr"), ppass=V("host_p_passive"), uvir=V("host_log_sfr_uvir"),
                 sfr_ha=V("host_log_sfr_halpha"), age=V("host_log_age_lw"), g_a=g("host_log_age_lw_grade"), age_fib=V("hostspec_log_age_lw_fibre"), re=V("host_re_arcsec"),
                 nspec=len(g("hostspec_list") or []), klass_spec=g("hostspec_class"), ew=np.nanmax(ew) if np.isfinite(ew).any() else np.nan, oh=V("hostspec_oh_pp04_o3n2"),
                 failed="|".join(sorted({a["service"] for a in d["asked"] if a["status"] == "service_failed"})),
                 **{"t_" + k: t.get(k) for k in ("logm", "ssfr", "sfr", "sfr_spec", "age", "oh", "ewha", "cls", "hra", "hdec")})
        if np.isfinite(r["hra"]) and pd.notna(r["t_hra"]) and s.src != "Childress+13":
            r["host_off"] = float(sky.separation(r["hra"], r["hdec"], r["t_hra"], r["t_hdec"]))
        rows.append(r)
    M = pd.DataFrame(rows)
    M.to_csv(work / "merged.csv", index=False)
    return M, T


def score(work):
    from scipy.stats import spearmanr
    M, T = merged(work)
    print(f"rows: {len(M)};  seconds median {M.sec.median():.0f}, 90 % below {M.sec.quantile(.9):.0f}")
    print("services that failed (rows):", pd.Series([x for f in M.failed for x in f.split("|") if x]).value_counts().head(8).to_dict())
    print("\nhost found")
    for src, g in M.groupby("src"):
        o = g[g.get("host_off", pd.Series(np.nan, g.index)).notna()] if "host_off" in g else g.iloc[:0]
        fm = o[o.klass == "firm"]
        print(f"  {src:<14s} n {len(g):3d}  class {g.klass.value_counts().to_dict()}" + (f"   within 10\" of the published host {int((o.host_off <= 10).sum())}/{len(o)}; firm {int((fm.host_off <= 10).sum())}/{len(fm)}" if len(o) else ""))
    print("\nroute and mass grade\n", M.groupby("src").phot.value_counts(dropna=False).unstack(fill_value=0).join(M.groupby("src").g_m.value_counts(dropna=False).unstack(fill_value=0)).to_string())
    T["key"] = T.sn.str.replace(" ", "").str.upper().str.replace("^SN", "", regex=True)
    print("\nmass: published tables against each other (same supernova)")
    srcs = ["Neill+09", "Jones+18", "Pan+14", "Childress+13"]
    for i, a in enumerate(srcs):
        for b in srcs[i + 1:]:
            x = T[T.src == a][["key", "logm"]].merge(T[T.src == b][["key", "logm"]], on="key")
            if len(x) > 5:
                line(f"{a} - {b}", x.logm_x - x.logm_y)
    print("mass: ours - published (same galaxy: host within 10\" where a host position is published)")
    same = M[~(M.get("host_off", pd.Series(0.0, M.index)).fillna(0) > 10)]
    for src in srcs:
        line(src, same[same.src == src].logm - same[same.src == src].t_logm)
        line(src + ", catalogue colour mass (0.3 way)", same[same.src == src].colour - same[same.src == src].t_logm)
    print("\nstar formation")
    P = M[M.src == "Pan+14"]
    line("Pan+14: their photometric - their spectroscopic", T[T.src == "Pan+14"].sfr - T[T.src == "Pan+14"].sfr_spec, "(published, all rows)")
    line("ours (fit) - Pan+14 spectroscopic", P.sfr - P.t_sfr_spec)
    line("ours (fit) - Pan+14 photometric", P.sfr - P.t_sfr)
    for src in ("Neill+09", "Childress+13"):
        g = M[M.src == src]
        line(f"ours sSFR - {src}", g.ssfr - g.t_ssfr)
        a = g[g.ppass.notna() & g.t_ssfr.notna()]
        print(f"     passive (ours P > 0.5, theirs sSFR < -11) same: {np.mean((a.ppass > 0.5) == (a.t_ssfr < -11)):.0%} of {len(a)}")
    print("\nage: ours (log10 Gyr, light-weighted) against theirs")
    for src in ("Neill+09", "Pan+14", "Hakobyan+20"):
        g = M[(M.src == src) & M.age.notna() & M.t_age.notna() & (M.t_age > 0)]
        if len(g) > 4:
            line(src, g.age - np.log10(g.t_age), f" rank correlation {spearmanr(g.age, np.log10(g.t_age)).statistic:+.2f}")
    print("\nspectra: hosts with a public spectrum", {k: f"{int((g.nspec > 0).sum())}/{len(g)}" for k, g in M.groupby("src")})
    line("O/H ours (PP04 O3N2) - Pan+14", P.oh - P.t_oh)
    print("\nnamed hosts\n", M[M.src == "named"][["sn", "klass", "phot", "logm", "logm_err", "g_m", "sfr", "uvir", "g_s", "age", "re", "nspec", "sec"]].round(2).to_string(index=False))


def third(work):
    from sncandler import bigphot, query, sky
    M, _ = merged(work)
    M = M[M.hra.notna() & (M.klass != "doubtful")]
    dist = lambda r: r.dist if np.isfinite(r.dist) else float(sky.COSMO.luminosity_mpc(r.z_cmb if np.isfinite(r.z_cmb) else r.z, r.z))
    rows = []
    for r in M[M.z < 0.02].itertuples():
        try:
            z = bigphot.z0mgs(r.hra, r.hdec, 30.0)
        except query.SourceDown:
            continue
        if len(z):
            sh = 2 * np.log10(dist(r) / float(z.dist_mpc.iloc[0]))
            rows.append(dict(src=r.src, ours=r.logm, pub=r.t_logm, ref=float(z.logmass.iloc[0]) + sh, sfr=r.sfr, uvir=r.uvir, ref_sfr=float(z.logsfr.iloc[0]) + sh,
                             pub_sfr=r.t_ssfr + r.t_logm if pd.notna(r.t_ssfr) else np.nan))
    Z = pd.DataFrame(rows).apply(pd.to_numeric, errors="coerce").assign(src=[x["src"] for x in rows])
    print(f"z0MGS (Leroy+19), moved to our distance: {len(Z)} hosts")
    line("mass ours - z0MGS", Z.ours - Z.ref)
    n = Z[Z.src == "Neill+09"]
    line("mass ours - z0MGS, Neill+09 hosts", n.ours - n.ref)
    line("mass Neill+09 - z0MGS, same hosts", n["pub"] - n.ref)
    sf = Z[Z.ref_sfr - Z.ref > -11]
    line("SFR ours (fit) - z0MGS, star-forming", sf.sfr - sf.ref_sfr)
    line("SFR ours (UV + IR) - z0MGS (same images, like recipe)", sf.uvir - sf.ref_sfr)
    line("SFR Neill+09 - z0MGS", sf.pub_sfr - sf.ref_sfr)
    rows = []
    for r in M.itertuples():
        a, b, c, e = query._box(r.hra, r.hdec, 3.0)
        sql = ("SELECT TOP 3 s.z, e.lgm_tot_p50, e.lgm_tot_p16, e.lgm_tot_p84, e.sfr_tot_p50, e.specsfr_tot_p50 FROM SpecObj s JOIN galSpecExtra e ON s.specObjID = e.specObjID "
               f"WHERE s.ra BETWEEN {a:.6f} AND {b:.6f} AND s.dec BETWEEN {c:.6f} AND {e:.6f}")
        try:
            t = pd.read_csv(io.BytesIO(query.fetch("https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch", {"format": "csv", "cmd": sql},
                                                   lambda x: "" if x[:6] == b"#Table" else "not a table", suffix="csv")), comment="#")
        except query.SourceDown:
            continue
        if len(t) and "lgm_tot_p50" in t and (t.lgm_tot_p50 > 0).any():
            m = t[t.lgm_tot_p50 > 0].iloc[0]
            sh = 2 * np.log10(dist(r) / float(sky.COSMO.luminosity_mpc(float(m.z), float(m.z))))
            rows.append(dict(src=r.src, ours=r.logm, err=np.hypot(r.logm_err, 0.5 * (m.lgm_tot_p84 - m.lgm_tot_p16)), pub=r.t_logm, ref=float(m.lgm_tot_p50) + sh, ssfr=r.ssfr,
                             ref_ssfr=float(m.specsfr_tot_p50) if m.specsfr_tot_p50 > -90 else np.nan))
    Q = pd.DataFrame(rows)
    print(f"\nMPA-JHU DR8 total masses (Kroupa), moved to our distance: {len(Q)} hosts with an SDSS spectrum")
    line("mass ours - MPA-JHU", Q.ours - Q.ref)
    for src in ("Neill+09", "Jones+18", "Pan+14", "Childress+13"):
        k = Q[Q.src == src]
        line(f"mass ours - MPA-JHU, {src} hosts", k.ours - k.ref)
        line(f"mass {src} - MPA-JHU, same hosts", k["pub"] - k.ref)
    pull = ((Q.ours - Q.ref) - np.nanmedian(Q.ours - Q.ref)) / Q.err
    print(f"  pulls (offset removed): {np.nanmean(np.abs(pull.dropna()) < 1):.0%} within 1 sigma, {np.nanmean(np.abs(pull.dropna()) < 2):.0%} within 2 (n {pull.notna().sum()})")
    a = Q[Q.ssfr.notna() & Q.ref_ssfr.notna()]
    print(f"  passive (sSFR < -11) same as MPA-JHU: {np.mean((a.ssfr < -11) == (a.ref_ssfr < -11)):.0%} of {len(a)}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("truth", "run", "score", "third"):
        sys.exit(__doc__)
    W = Path(sys.argv[2])
    W.mkdir(parents=True, exist_ok=True)
    {"truth": truth, "run": lambda w: run(w, int(sys.argv[3]) if len(sys.argv) > 3 else 4), "score": score, "third": third}[sys.argv[1]](W)

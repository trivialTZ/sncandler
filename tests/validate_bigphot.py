"""bigphot (large galaxies measured on images) against independent published totals, masses and SFRs; and the catalogue
route (hostsed.assemble) on the same galaxies as the 'before'.

Run from the package folder (network; every reply cached by query.fetch; images can take 1-2 GB of cache: run it on a
cluster with SNCANDLER_CACHE pointing to scratch space):
  python tests/validate_bigphot.py sample [--work DIR]          draw the sample (seed 20261217), write DIR/sample.csv
  python tests/validate_bigphot.py extend [--work DIR]          append 85 galaxies with independent totals (DustPedia, Brown+14, LVL)
  python tests/validate_bigphot.py run I0 I1 [--reverse] [--work DIR]  measure rows I0..I1-1 (images and catalogue route), DIR/gal/<i>.json
  python tests/validate_bigphot.py fit [--work DIR]             hostsed.fit on both photometries (offline, seconds per galaxy)
  python tests/validate_bigphot.py score [--work DIR]           tables printed as: check | data | N | result
  python tests/validate_bigphot.py threshold [--work DIR]       Tractor total against the image total by size (10"-600")
  python tests/validate_bigphot.py inject [--test] [--work DIR] SYNTHETIC discs added to 12 real empty fields: bias of the sky convention
                                                                (default fields chose the sky error; --test: 12 other fields, quoted)

Sample: z0MGS DR1 (Leroy+19, IRSA) galaxies with a HyperLEDA D25 from S4G (IRSA, D25 > 1') or SGA-2020 (Data Lab, 0.5'-1'),
stratified in D25 (0.5-1, 1-2, 2-4, 4-8, 8-16'), 24 per bin, both hemispheres, by a seeded random draw; every second one
(seeded order) is 'dev' (used to look at outliers and choose settings), the rest 'test' (quoted).  Plus 15 named SN hosts
(not used to choose anything) and, for the size threshold, 30 SGA galaxies with D25 0.33-1' (a25 10-30").

Truths and what they share with the measurement (say it with every number):
- DustPedia (Clark+18, J/A+A/609/A37): aperture-matched GALEX, SDSS, WISE totals, own images and pipeline (WISE: AllWISE
  atlas, not unWISE).  Its fluxes are corrected for Milky Way dust (checked: the difference to ours rises with E(B-V) at
  A/E(B-V) in FUV, NUV and g): A is put back.  Flagged values are not used.  SDSS -> DECam colour terms (DES DR1) applied.
- GALEX Ultraviolet Atlas (Gil de Paz+07): asymptotic FUV NUV, observed (no dust correction): same GALEX data, older pipeline.
- Brown+14 SED atlas: matched-aperture photometry with apertures matched to drift-scan spectra: totals only for a25 < 45".
- LVL (Cook+14): ugriz totals of nearby dwarfs and spirals from SDSS; masses from 3.6 micron (Cook+14b).
- z0MGS FUV NUV W1-W4 totals: SAME GALEX and unWISE images, own masks, background and apertures (Leroy+19).  UV fluxes are
  Milky Way corrected there by afuv / anuv: put back before comparing raw totals.
- S4G IRAC 3.6 micron asymptotic magnitude (Spitzer: independent instrument; W1 - [3.6] colour of galaxies ~ 0 to +0.1 AB).
- HyperLEDA total B (bt) and I (it) magnitudes through S4G (independent photographic / CCD literature, heterogeneous, 0.1-0.2
  mag): compared with B = g + 0.313 (g - r) + 0.227 and I(Vega) = i - 0.378 (i - z) - 0.397 (Lupton 2005, SDSS-calibrated).
- SGA-2020 g r z curve-of-growth totals and r half-light semi-major axis: SAME Legacy Surveys images, different masks
  (SGA masks Tractor sources on the galaxy, so knotty spirals come out fainter there).
- 2MASS Large Galaxy Atlas J half-light radius (independent images; J radii are smaller than r radii in discs).
- Masses: z0MGS (W1 with an SFR-dependent mass-to-light ratio, Chabrier-like) and S4G (3.6 micron) at THEIR distances: ours
  are refitted at the same distance, so the distance cancels.  Kroupa (ours) is ~0.03-0.05 dex above Chabrier.
- SFR: z0MGS (FUV+W4, NUV+W4 or W4 alone): same GALEX / unWISE images.
"""
import json, os, sys, time, traceback, warnings
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from sncandler import bigphot as BP, hostsed as HS, query as Q, sky
warnings.filterwarnings("ignore")
Q.MIN_GAP["www.legacysurvey.org"] = 3.0          # two to three parallel runs share the viewer politely (six drew HTTP 429)
ARGS = sys.argv[1:]
WORK = Path(ARGS[ARGS.index("--work") + 1]) if "--work" in ARGS else Q.cache_dir() / "validate_bigphot"
(WORK / "gal").mkdir(parents=True, exist_ok=True)
SEED = 20261217
IRSA = "https://irsa.ipac.caltech.edu/TAP/sync"
HOSTS = [("M101", 210.8023, 54.3488, 0.000804, "SN 2011fe"), ("NGC5584", 215.5993, -0.3877, 0.005464, "SN 2007af"),
         ("NGC1365", 53.4016, -36.1404, 0.005457, "SN 2012fr"), ("NGC1316", 50.6738, -37.2082, 0.005871, "SN 2006dd"),
         ("NGC3370", 161.7667, 17.2737, 0.004266, "SN 1994ae"), ("NGC4526", 188.5125, 7.6994, 0.002058, "SN 1994D"),
         ("M82", 148.9685, 69.6797, 0.000677, "SN 2014J"), ("NGC4424", 186.7984, 9.4206, 0.001458, "SN 2012cg"),
         ("NGC1448", 56.1328, -44.6444, 0.003896, "SN 2001el"), ("NGC3021", 147.7392, 33.5536, 0.005140, "SN 1995al"),
         ("NGC5643", 218.1697, -44.1745, 0.003999, "SN 2017cbv"), ("NGC4536", 188.6128, 2.1882, 0.006031, "SN 1981B"),
         ("NGC7250", 334.5668, 40.5604, 0.003889, "SN 2013dy"), ("NGC2525", 121.4083, -11.4272, 0.005264, "SN 2018gv"),
         ("NGC1015", 39.5486, -1.3190, 0.008763, "SN 2009ig")]


def say(check, data, n, result):
    print(f"{check} | {data} | {n} | {result}", flush=True)


def nmad(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def stat(d, e=None):
    d = np.asarray(d, float); ok = np.isfinite(d)
    if not ok.any():
        return "n 0"
    s = f"median {np.median(d[ok]):+.3f}, NMAD {nmad(d[ok]):.3f}, |d|>0.3: {np.mean(np.abs(d[ok]) > 0.3):.0%}, n {ok.sum()}"
    if e is not None:
        e = np.asarray(e, float); k = ok & np.isfinite(e) & (e > 0)
        if k.any():
            p = np.abs(d[k] - np.median(d[k])) / e[k]
            s += f"; errors cover {np.mean(np.abs(d[k]) / e[k] <= 1):.0%} (68 %), {np.mean(np.abs(d[k]) / e[k] <= 2):.0%} (95 %); offset-removed {np.mean(p <= 1):.0%}"
    return s


def tap_all(url, q, must):
    return Q.tap(url, q, must, timeout=300)


# ------------------------------------------------------------------ sample
def sample():
    z = tap_all(IRSA, "SELECT pgc_name, pgc, ra, dec, gb_deg, afuv, anuv, flux_fuv, std_flux_fuv, flux_nuv, std_flux_nuv, flux_wise1, std_flux_wise1, "
                      "flux_wise2, std_flux_wise2, flux_wise3, std_flux_wise3, flux_wise4, std_flux_wise4, dist_mpc, e_dist_dex, mtol, logmass, e_logmass, "
                      "logsfr, e_logsfr, method_sfr, galaxy_overlap_flag, star_flag_nuv, star_flag_wise1 FROM z0mgsdr1index", "pgc_name")
    s = tap_all(IRSA, "SELECT object, ra, dec, logd25, logr25, pa, mag1, emag1, mag2, mstar, dmean, dstd, t, type, v, bt, e_bt, it, e_it, ag FROM s4gcat", "object")
    s = s[pd.to_numeric(s.logd25, errors="coerce").notna()]
    m = _match(z, s, 10.0)
    m["a25"] = 3.0 * 10 ** m.logd25; m["q"] = 10 ** -m.logr25.fillna(0); m["pa_deg"] = m.pa
    m["z"] = m.v / sky.C_KMS; m["size_src"] = "S4G"
    small = tap_all("noirlab", "SELECT galaxy, ra, dec, d25_leda, ba_leda, pa_leda, z_leda, r_cog_params_mtot, r_sma50 FROM sga2020.ellipse "
                               "WHERE d25_leda BETWEEN 0.5 AND 1.0 AND z_leda > 0 AND z_leda < 0.0117", "galaxy")
    ms = _match(z, small, 10.0)
    ms["a25"] = ms.d25_leda * 30.0; ms["q"] = ms.ba_leda; ms["pa_deg"] = ms.pa_leda; ms["z"] = ms.z_leda; ms["object"] = ms.galaxy; ms["size_src"] = "SGA"
    pool = pd.concat([m, ms], ignore_index=True).rename(columns={"dist_mpc": "z0_dist", "logmass": "z0_logm", "logsfr": "z0_logsfr"})
    pool = pool[(pool.z > 0) & pool.a25.notna()]
    rng = np.random.default_rng(SEED)
    rows = []
    for lo, hi in ((0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16)):
        b = pool[(pool.a25 * 2 / 60 >= lo) & (pool.a25 * 2 / 60 < hi)]
        for hemi in (b[b.dec >= 0], b[b.dec < 0]):
            k = rng.choice(len(hemi), min(12, len(hemi)), replace=False)
            rows.append(hemi.iloc[np.sort(k)].assign(bin=f"{lo}-{hi}'"))
    S = pd.concat(rows, ignore_index=True)
    S["split"] = np.where(rng.permutation(len(S)) % 2 == 0, "dev", "test")
    S["kind"] = "random"
    H = pd.DataFrame([dict(object=n, ra=r, dec=d, z=zz, kind="sn_host", split="host", note=sn) for n, r, d, zz, sn in HOSTS])
    # threshold study: small SGA galaxies (a25 10-30"), no z0MGS needed
    t = tap_all("noirlab", "SELECT galaxy, ra, dec, d25_leda, ba_leda, pa_leda, z_leda, r_cog_params_mtot, r_sma50 FROM sga2020.ellipse "
                           "WHERE d25_leda BETWEEN 0.333 AND 0.5 AND z_leda > 0.003 AND z_leda < 0.03 AND r_cog_params_mtot > 0 AND random_id < 2", "galaxy")
    t = t.iloc[np.sort(rng.choice(len(t), min(30, len(t)), replace=False))]
    T = pd.DataFrame(dict(object=t.galaxy, ra=t.ra, dec=t.dec, z=t.z_leda, a25=t.d25_leda * 30, kind="threshold", split="threshold"))
    out = pd.concat([S, H, T], ignore_index=True)
    out.to_csv(WORK / "sample.csv", index=False, float_format="%.7g")
    say("sample", "z0MGS x S4G / SGA", len(S), f"per bin {S.groupby('bin').size().to_dict()}; dev {np.sum(S.split == 'dev')}, test {np.sum(S.split == 'test')}; "
        f"+{len(H)} SN hosts, +{len(T)} small SGA galaxies")


def _match(a, b, r):
    from scipy.spatial import cKDTree
    A, B = sky.unit_vectors(a.ra, a.dec), sky.unit_vectors(b.ra, b.dec)
    d, i = cKDTree(B).query(A, distance_upper_bound=sky.chord(r))
    ok = np.isfinite(d)
    return pd.concat([a[ok].reset_index(drop=True), b.iloc[i[ok]].drop(columns=["ra", "dec"]).reset_index(drop=True)], axis=1)


# ------------------------------------------------------------------ independent published totals (whole VizieR tables, cached)
VIZIER = ("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", "https://vizier.cds.unistra.fr/viz-bin/asu-tsv")


def _tsv_tables(txt):
    """{table name: DataFrame} from a VizieR asu-tsv reply (several tables, each: header, units, dashes, rows)."""
    import io
    out, name, block = {}, None, []
    def flush():
        rows = [l for l in block if l.strip() and not l.startswith("#")]
        if name and len(rows) > 3:
            out[name] = pd.read_csv(io.StringIO("\n".join([rows[0]] + rows[3:])), sep="\t", dtype=str).apply(lambda c: c.str.strip())
    for line in txt.split("\n"):
        if line.startswith("#Table"):
            flush()
            name, block = line.split("\t")[1].rstrip(":"), []
        else:
            block.append(line)
    flush()
    return out


def viz(source):
    """Whole VizieR catalogue as {table: DataFrame}; mirrors tried in turn; replies cached by query.fetch."""
    ok = lambda b: "" if b"#Table" in b[:30000] and b"QUERY_STATUS=ERROR" not in b[:30000] else "not a VizieR table: " + b[:80].decode("utf-8", "replace")
    last = None
    for u in VIZIER:
        try:
            b = Q.fetch(u, {"-source": source, "-out.max": "unlimited", "-out": "**", "-out.add": "_RAJ,_DEJ"}, ok, suffix="tsv", timeout=300)
            return _tsv_tables(b.decode("utf-8", "replace"))
        except Q.SourceDown as e:
            last = e
    raise last


def num(t, c):
    return pd.to_numeric(t[c], errors="coerce") if c in t else pd.Series(np.nan, index=t.index)


def truths():
    """Independent published totals on one footing: raw AB magnitudes (no Milky Way or internal dust correction), errors,
    positions.  {name: DataFrame(ra, dec, <band>, e_<band>, ...)}.  What each shares with us is in the module docstring."""
    T = {}
    d = viz("J/A+A/609/A37")
    smp, ap = d["J_A_A_609_A37_sample"], d["J_A_A_609_A37_apphot"]
    ap = ap.merge(smp[["Name", "D25", "HV", "MType"]], on="Name", how="left")
    out = pd.DataFrame(dict(name=ap.Name, ra=num(ap, "_RAJ2000"), dec=num(ap, "_DEJ2000"), d25_arcmin=num(ap, "D25"), hv=num(ap, "HV"), mtype=ap.MType,
                            ap_a=num(ap, "amaj"), flag=ap.Flag.fillna("")))
    for b, c in (("fuv", "FFUV"), ("nuv", "FNUV"), ("u", "Fu"), ("g", "Fg"), ("r", "Fr"), ("i", "Fi"), ("z", "Fz"), ("w1", "F3.4"), ("w2", "F4.6"),
                 ("w3", "F12"), ("w4", "F22"), ("irac1", "F3.6")):
        f, e, fl = num(ap, c), num(ap, "e_" + c), ap["f_" + c].fillna("") if "f_" + c in ap else ""
        good = (f > 0) & (fl == "")                     # Clark+18 flags (artefact, contamination, no coverage): not used
        out[b] = np.where(good, -2.5 * np.log10(f.where(f > 0) / 3631.0), np.nan)
        out["e_" + b] = np.where(good, 1.0857 * e / f.where(f > 0), np.nan)
    T["DustPedia"] = out
    g = viz("J/ApJS/173/185")["J_ApJS_173_185_galex"]
    T["GALEX Atlas"] = pd.DataFrame(dict(name=g.Name, ra=num(g, "_RAJ2000"), dec=num(g, "_DEJ2000"), fuv=num(g, "asyFUV"), e_fuv=num(g, "e_asyFUV"),
                                         nuv=num(g, "asyNUV"), e_nuv=num(g, "e_asyNUV"), d25_arcmin=num(g, "MajAxis")))
    b = viz("J/ApJS/212/18/sample")["J_ApJS_212_18_sample"]
    o = pd.DataFrame(dict(name=b.Name, ra=num(b, "_RAJ2000"), dec=num(b, "_DEJ2000"), cz=num(b, "cz"), dist=num(b, "Dist"), mtype=b.MType))
    for k, c in (("fuv", "FUV"), ("nuv", "NUV"), ("u", "umag"), ("g", "gmag"), ("r", "rmag"), ("i", "imag"), ("z", "zmag"), ("w1", "W1mag"), ("w2", "W2mag"),
                 ("w3", "W3mag"), ("w4", "W4mag"), ("irac1", "[3.6]")):
        o[k], o["e_" + k] = num(b, c), num(b, "e_" + c)
    T["Brown+14"] = o
    l = list(viz("J/MNRAS/445/881").values())[0]
    m = list(viz("J/MNRAS/445/899").values())[0]
    l = l.merge(m[["Name", "logM*"]], on="Name", how="left")
    o = pd.DataFrame(dict(name=l.Name, ra=num(l, "_RAJ2000"), dec=num(l, "_DEJ2000"), dist=num(l, "Dist"), tt=num(l, "TT"), ebv=num(l, "E(B-V)"), logm=num(l, "logM*"),
                          ap_a=num(l, "a"), removed=l.n_Name.fillna("")))
    for k in "ugriz":
        o[k], o["e_" + k] = num(l, k + "mag"), num(l, "e_" + k + "mag")
    T["LVL (Cook+14)"] = o
    return T


def _near(R, t, r=30.0):
    """Index into t of the nearest entry within r arcsec of each row of R (-1 if none)."""
    from scipy.spatial import cKDTree
    ok = t.ra.notna() & t.dec.notna()
    tt = t[ok]
    d, i = cKDTree(sky.unit_vectors(tt.ra, tt.dec)).query(sky.unit_vectors(R.ra, R.dec), distance_upper_bound=sky.chord(r))
    return np.where(np.isfinite(d), tt.index.to_numpy()[np.minimum(i, len(tt) - 1)], -1)


def extend():
    """Append galaxies with independent totals (DustPedia 40, stratified in D25; Brown+14 25; LVL 20) to sample.csv, seeded."""
    S = pd.read_csv(WORK / "sample.csv")
    if (S.kind.isin(["dustpedia", "brown", "lvl"])).any():
        say("extend", "sample.csv", len(S), "already extended")
        return
    T = truths()
    rng = np.random.default_rng(SEED + 1)
    add = []
    dp = T["DustPedia"]
    dp = dp[_near(dp, S) < 0]
    for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 40)):
        b = dp[(dp.d25_arcmin >= lo) & (dp.d25_arcmin < hi) & dp.hv.notna()]
        k = np.sort(rng.choice(len(b), min(8, len(b)), replace=False))
        add.append(pd.DataFrame(dict(object=b.name.iloc[k].values, ra=b.ra.iloc[k].values, dec=b.dec.iloc[k].values, z=np.maximum(b.hv.iloc[k].values, 30) / sky.C_KMS,
                                     kind="dustpedia", bin=f"{lo}-{hi}'")))
    br = T["Brown+14"]
    br = br[(_near(br, S) < 0) & br.cz.notna()]
    k = np.sort(rng.choice(len(br), min(25, len(br)), replace=False))
    add.append(pd.DataFrame(dict(object=br.name.iloc[k].values, ra=br.ra.iloc[k].values, dec=br.dec.iloc[k].values, z=br.cz.iloc[k].values / sky.C_KMS, kind="brown")))
    lv = T["LVL (Cook+14)"]
    lv = lv[(_near(lv, S) < 0) & (lv.dist >= 2) & lv.g.notna() & (lv.removed == "")]
    k = np.sort(rng.choice(len(lv), min(20, len(lv)), replace=False))
    add.append(pd.DataFrame(dict(object=lv.name.iloc[k].values, ra=lv.ra.iloc[k].values, dec=lv.dec.iloc[k].values, z=70.0 * lv.dist.iloc[k].values / sky.C_KMS,
                                 kind="lvl", note="z = 70 km/s/Mpc x LVL distance (rest-frame shift only)")))
    A = pd.concat(add, ignore_index=True)
    A["split"] = np.where(rng.permutation(len(A)) % 2 == 0, "dev", "test")
    out = pd.concat([S, A], ignore_index=True)
    out.to_csv(WORK / "sample.csv", index=False, float_format="%.7g")
    say("extend", "DustPedia / Brown+14 / LVL", len(A), f"rows {len(S)}-{len(out) - 1}: {A.kind.value_counts().to_dict()}; dev {np.sum(A.split == 'dev')}, test {np.sum(A.split == 'test')}")


# ------------------------------------------------------------------ run
def run(i0, i1, reverse=False):
    S = pd.read_csv(WORK / "sample.csv")
    rows = range(i0, min(i1, len(S)))
    for i in (reversed(rows) if reverse else rows):          # a second job can take a chunk from its end: done rows are skipped
        f = WORK / "gal" / f"{i}.json"
        if f.exists():
            continue
        r = S.iloc[i]
        out = dict(i=i, object=r.object, ra=r.ra, dec=r.dec, z=r.z)
        t0 = time.time()
        try:
            p = BP.assemble(r.ra, r.dec, r.z)
            out["big"] = json.loads(p.to_json())
        except Exception as e:
            out["big_error"] = f"{type(e).__name__}: {e}"; out["big_tb"] = traceback.format_exc()[-1500:]
        out["big_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        try:
            ra, dec = r.ra, r.dec
            if "big" in out and out["big"]["host"].get("ra"):
                ra, dec = out["big"]["host"]["ra"], out["big"]["host"]["dec"]
            c = HS.assemble(ra, dec, r.z)
            out["cat"] = json.loads(c.to_json())
        except Exception as e:
            out["cat_error"] = f"{type(e).__name__}: {e}"
        out["cat_s"] = round(time.time() - t0, 1)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(out, default=HS._jsonable))
        os.replace(tmp, f)                      # atomic: two runs on one row never leave a broken file
        print(i, r.object, out.get("big_error", "ok"), out.get("cat_error", "ok"), out["big_s"], out["cat_s"], flush=True)


# ------------------------------------------------------------------ fit
def fit():
    S = pd.read_csv(WORK / "sample.csv")
    rows = []
    for i in range(len(S)):
        f = WORK / "gal" / f"{i}.json"
        if not f.exists():
            continue
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            say("fit", f"row {i}", 0, "unreadable result file (two runs wrote it at once): run the row again")
            continue
        r = S.iloc[i]
        zh = max(float(r.z), 1e-4)
        row = dict(i=i, object=r.object, kind=r.kind, split=r.split)
        dist = None
        if "big" in d:
            P = HS.Photometry.from_json(json.dumps(d["big"]))
            dist = P.host.get("distance")
            row.update(dist_mpc=dist["mpc"] if dist else np.nan, dist_src=dist["source"] if dist else "", dist_mu_err=dist["mu_err"] if dist else np.nan,
                       big_bad=bool(P.checks.get("bad")), big_flags=";".join(sorted({x["code"] for x in P.checks.get("flags", []) if x["level"] in ("check", "bad")})))
            try:
                o = BP.fit(P, zh, dist)
                row.update({f"big_{k}": o.get(k) for k in ("logm_p16", "logm_p50", "logm_p84", "log_sfr_p16", "log_sfr_p50", "log_sfr_p84", "chi2_min", "n_bands", "dust",
                                                           "logm_p16_nodist", "logm_p84_nodist")})
                row.update({f"big_uvir_{k}": v for k, v in HS.sfr_uv_ir(P, BP.z_cmb_for_distance(dist["mpc"], zh) if dist else zh, zh).items()})
            except Exception as e:
                row["big_fit_error"] = str(e)[:200]
        if "cat" in d:
            C = HS.Photometry.from_json(json.dumps(d["cat"]))
            try:
                o = HS.fit(C, zh, zh)
                row.update({f"cat_{k}": o.get(k) for k in ("logm_p16", "logm_p50", "logm_p84", "log_sfr_p16", "log_sfr_p50", "log_sfr_p84", "chi2_min", "n_bands")})
                row["cat_dist_mpc"] = float(sky.COSMO.luminosity_mpc(zh, zh))
                row["cat_warn"] = len(C.checks.get("warnings", []))
            except Exception as e:
                row["cat_fit_error"] = str(e)[:200]
        rows.append(row)
    F = pd.DataFrame(rows)
    F.to_csv(WORK / "fits.csv", index=False, float_format="%.6g")
    say("fit", "both routes", len(F), f"written {WORK / 'fits.csv'}")


# ------------------------------------------------------------------ score
def _table(d, which):
    if which not in d:
        return None
    return pd.DataFrame(d[which]["table"])


def _mag(T, band):
    if T is None:
        return np.nan, np.nan, "", np.nan
    r = T[(T.band == band) & (T.status == "ok")]
    if not len(r) or not r.flux.iloc[0] > 0:
        return np.nan, np.nan, "", np.nan
    if str(r.source.iloc[0]).startswith(("z0MGS", "2MASS")):
        return np.nan, np.nan, str(r.source.iloc[0]), np.nan      # a fallback value (z0MGS, 2MASS) is not an image measurement: not scored
    f, e = float(r.flux.iloc[0]), float(r.err_total.iloc[0])          # with hostsed's floors: the error the fit uses
    mw = float(r.mw_mag.iloc[0]) if np.isfinite(r.mw_mag.iloc[0]) else 0.0
    return -2.5 * np.log10(f / 3631e6) + mw, 1.0857 * e / f, str(r.source.iloc[0]), mw      # raw AB (Milky Way put back), error, source, A_band


def score():
    S = pd.read_csv(WORK / "sample.csv")
    F = pd.read_csv(WORK / "fits.csv") if (WORK / "fits.csv").exists() else pd.DataFrame()
    rows = []
    for i in range(len(S)):
        f = WORK / "gal" / f"{i}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        r = S.iloc[i].to_dict()
        B, C = _table(d, "big"), _table(d, "cat")
        host = d.get("big", {}).get("host", {})
        chk = d.get("big", {}).get("checks", {})
        row = dict(i=i, object=r["object"], kind=r["kind"], split=r["split"], a25=host.get("a25_arcsec", r.get("a25")), dec=r["dec"], bad=bool(chk.get("bad")),
                   ap_a25=chk.get("aperture_a25"), r50_r=host.get("r50_r_arcsec"), r50_r_err=host.get("r50_r_err"), r50_sga=host.get("r50_r_sga_arcsec"))
        for b in ("galex_fuv", "galex_nuv", "decam_g", "bass_g", "decam_r", "bass_r", "decam_i", "decam_z", "mzls_z", "wise_w1", "wise_w2", "wise_w3", "wise_w4"):
            m, e, src, mw = _mag(B, b)
            mc, ec, _, _ = _mag(C, b)
            k = b.split("_")[1]
            if f"big_{k}" not in row or np.isfinite(m):
                row[f"big_{k}"], row[f"big_{k}_err"], row[f"big_{k}_src"], row[f"big_{k}_A"] = m, e, src, mw
            if f"cat_{k}" not in row or np.isfinite(mc):
                row[f"cat_{k}"] = mc
        rows.append(row)
    R = pd.DataFrame(rows).merge(S.drop(columns=["object", "kind", "split", "dec"]), left_on="i", right_index=True, how="left", suffixes=("", "_s"))
    if len(F):
        R = R.merge(F.drop(columns=["object", "kind", "split"]), on="i", how="left")
    R.to_csv(WORK / "scored.csv", index=False, float_format="%.6g")
    zm = lambda c: -2.5 * np.log10(pd.to_numeric(R[f"flux_{c}"], errors="coerce") / 3631)
    raw = {"fuv": zm("fuv") + R.afuv, "nuv": zm("nuv") + R.anuv, "w1": zm("wise1"), "w2": zm("wise2"), "w3": zm("wise3"), "w4": zm("wise4")}
    for part in ("test", "dev", "host"):
        P = R[R.split == part]
        if not len(P):
            continue
        say("=== split", part, len(P), "images (after) and catalogue route (before), magnitudes ours - truth")
        for key, b, c in (("fuv", "fuv", "fuv"), ("nuv", "nuv", "nuv"), ("w1", "w1", "wise1"), ("w2", "w2", "wise2"), ("w3", "w3", "wise3"), ("w4", "w4", "wise4")):
            t = raw[key][P.index]
            et = 1.0857 * pd.to_numeric(P[f"std_flux_{c}"], errors="coerce") / pd.to_numeric(P[f"flux_{c}"], errors="coerce")
            say(f"{b} vs z0MGS (same images)", part, int(np.isfinite(P[f'big_{b}'] - t).sum()),
                f"after: {stat(P[f'big_{b}'] - t, np.hypot(P[f'big_{b}_err'], et.fillna(0)))} || before: {stat(P[f'cat_{b}'] - t)}")
        if "mag1" in P:
            say("w1 vs S4G 3.6um (Spitzer)", part, int(np.isfinite(P.big_w1 - P.mag1).sum()), f"after: {stat(P.big_w1 - P.mag1)} || before: {stat(P.cat_w1 - P.mag1)}")
        if "bt" in P:
            Bs = P.big_g + 0.313 * (P.big_g - P.big_r) + 0.227
            Bc = P.cat_g + 0.313 * (P.cat_g - P.cat_r) + 0.227
            ag = pd.to_numeric(P.ag, errors="coerce").fillna(0)            # HyperLEDA bt is not corrected for Galactic dust; ours are raw too
            say("B from g,r vs HyperLEDA bt", part, int(np.isfinite(Bs - P.bt).sum()), f"after: {stat(Bs - P.bt)} || before: {stat(Bc - P.bt)}")
            Is = P.big_i - 0.378 * (P.big_i - P.big_z) - 0.397
            say("I from i,z vs HyperLEDA it (south only)", part, int(np.isfinite(Is - P.it).sum()), f"after: {stat(Is - P.it)}")
        for b, c in (("g", "g_cog_params_mtot"), ("r", "r_cog_params_mtot")):
            if c in P:
                t = pd.to_numeric(P[c], errors="coerce").where(lambda x: x > 0)
                say(f"{b} vs SGA-2020 curve of growth (same images)", part, int(np.isfinite(P[f'big_{b}'] - t).sum()), f"after: {stat(P[f'big_{b}'] - t)} || before: {stat(P[f'cat_{b}'] - t)}")
        if "r_sma50" in P:
            t = pd.to_numeric(P.r_sma50, errors="coerce").where(lambda x: x > 0)
            say("r50 vs SGA (dex)", part, int(np.isfinite(np.log10(P.r50_r / t)).sum()), stat(np.log10(P.r50_r / t)))
    _masses(R)
    _independent(R)
    _bins(R)


def _masses(R):
    if "big_logm_p50" not in R:
        return
    for part in ("test", "dev", "host"):
        P = R[R.split == part]
        if not len(P):
            continue
        # put ours on the truth's distance: + 2 log10(d_truth / d_used)
        for tname, tm, td in (("z0MGS", P.get("z0_logm"), P.get("z0_dist")), ("S4G", pd.to_numeric(P.get("mstar"), errors="coerce"), P.get("dmean"))):
            if tm is None or td is None:
                continue
            a = P.big_logm_p50 + 2 * np.log10(td / P.dist_mpc)
            b = P.cat_logm_p50 + 2 * np.log10(td / P.cat_dist_mpc)
            ea = 0.5 * (P.big_logm_p84_nodist - P.big_logm_p16_nodist) if "big_logm_p84_nodist" in P else 0.5 * (P.big_logm_p84 - P.big_logm_p16)
            say(f"log M* vs {tname} (same distance)", part, int(np.isfinite(a - tm).sum()), f"after: {stat(a - tm, ea)} || before: {stat(b - tm)}")
        if "z0_logsfr" in P:
            a = P.big_log_sfr_p50 + 2 * np.log10(P.z0_dist / P.dist_mpc)
            b = P.cat_log_sfr_p50 + 2 * np.log10(P.z0_dist / P.cat_dist_mpc)
            h = P.big_uvir_log_sfr_fuv_w4 + 2 * np.log10(P.z0_dist / P.dist_mpc)
            say("log SFR (SED fit) vs z0MGS", part, int(np.isfinite(a - P.z0_logsfr).sum()), f"after: {stat(a - P.z0_logsfr)} || before: {stat(b - P.z0_logsfr)}")
            say("log SFR (FUV+W4, sfr_uv_ir) vs z0MGS", part, int(np.isfinite(h - P.z0_logsfr).sum()), f"after: {stat(h - P.z0_logsfr)}")


# SDSS -> DECam (DES DR1, Abbott+18 appendix; fitted on stars, ~0.02 mag for galaxies).  BASS / MzLS rows get no term.
DES_TERMS = {"g": ("g", "r", -0.104, 0.01), "r": ("g", "r", -0.102, 0.02), "i": ("i", "z", -0.256, 0.02), "z": ("i", "z", -0.086, 0.01)}


def _independent(R):
    """Ours (raw AB, Milky Way put back) against published totals measured on other images or with other methods."""
    try:
        T = truths()
    except Q.SourceDown as e:
        say("independent totals", "VizieR", 0, f"not reachable: {e}")
        return
    rows = []
    for name, t in T.items():
        k = _near(R, t)
        if name == "Brown+14":          # apertures matched to drift-scan spectra: totals only where the galaxy is small
            k = np.where(R.a25.to_numpy(float) < 45, k, -1)
        hit = k >= 0
        for b in ("fuv", "nuv", "g", "r", "i", "z", "w1", "w2", "w3", "w4"):
            if b not in t or f"big_{b}" not in R:
                continue
            tv = pd.Series(np.nan, index=R.index); te = tv.copy()
            tv[hit] = t[b].to_numpy()[k[hit]]; te[hit] = t.get("e_" + b, pd.Series(np.nan, index=t.index)).to_numpy()[k[hit]]
            if b in DES_TERMS:
                c1, c2, a, z0 = DES_TERMS[b]
                col = pd.Series(np.nan, index=R.index)
                col[hit] = t[c1].to_numpy()[k[hit]] - t[c2].to_numpy()[k[hit]]
                south = R[f"big_{b}_src"].astype(str).str.contains("ls-dr10")
                tv = tv + np.where(south, a * col + z0, 0.0)
            if name == "DustPedia":      # its fluxes are corrected for Milky Way dust (the difference rises with E(B-V) at A/E(B-V)): put it back
                tv = tv + R[f"big_{b}_A"].fillna(0.0)
            d = R[f"big_{b}"] - tv
            e = np.hypot(R[f"big_{b}_err"], te.fillna(0.0))
            dc = R[f"cat_{b}"] - tv
            for part in ("test", "dev", "host"):
                m = (R.split == part) | ((part == "test") & (R.split == "threshold"))
                m &= np.isfinite(d) | np.isfinite(dc)
                if m.sum():
                    say(f"{b} vs {name}", part, int(np.isfinite(d[m]).sum()), f"after: {stat(d[m], e[m])} || before: {stat(dc[m])}")
            R[f"ind_{name}_{b}"] = d
    if "LVL (Cook+14)" in T and "big_logm_p50" in R:
        t = T["LVL (Cook+14)"]
        k = _near(R, t); hit = k >= 0
        tm = pd.Series(np.nan, index=R.index); td = tm.copy()
        tm[hit] = t.logm.to_numpy()[k[hit]]; td[hit] = t.dist.to_numpy()[k[hit]]
        a = R.big_logm_p50 + 2 * np.log10(td / R.dist_mpc)
        b = R.cat_logm_p50 + 2 * np.log10(td / R.cat_dist_mpc)
        say("log M* vs LVL (Cook+14, 3.6 um, same distance)", "all", int(np.isfinite(a - tm).sum()), f"after: {stat(a - tm, 0.5 * (R.get('big_logm_p84_nodist', R.big_logm_p84) - R.get('big_logm_p16_nodist', R.big_logm_p16)))} || before: {stat(b - tm)}")
    R.to_csv(WORK / "scored.csv", index=False, float_format="%.6g")


def _bins(R):
    """W1 and r against independent totals, and log M* against z0MGS, in bins: size, star formation, UV present, layer, distance."""
    R = R.copy()
    R["abin"] = pd.cut(R.a25, [0, 30, 60, 120, 240, 480, 1e4]).astype(str)
    ssfr = R.get("z0_logsfr", pd.Series(np.nan, index=R.index)) - R.get("z0_logm", pd.Series(np.nan, index=R.index))
    R["sf"] = np.where(ssfr < -11, "passive (z0MGS sSFR < 1e-11/yr)", np.where(ssfr >= -11, "star-forming", "no z0MGS sSFR"))
    R["uv"] = np.where(R.big_nuv.notna() & R.big_nuv_src.astype(str).str.startswith("IMG"), "UV measured", "no UV image")
    R["layer"] = np.where(R.big_r_src.astype(str).str.contains("north"), "north (BASS)", np.where(R.big_r_src.astype(str).str.contains("dr10"), "south (DECam)", "no optical"))
    R["dist_kind"] = R.get("dist_src", pd.Series("", index=R.index)).astype(str).str.split(" ").str[0]
    zw1 = -2.5 * np.log10(pd.to_numeric(R.get("flux_wise1"), errors="coerce") / 3631)
    m_z0 = R.big_logm_p50 + 2 * np.log10(R.z0_dist / R.dist_mpc) - R.z0_logm if "big_logm_p50" in R else pd.Series(np.nan, index=R.index)
    dp_r = R.get("ind_DustPedia_r", pd.Series(np.nan, index=R.index))
    for col in ("abin", "sf", "uv", "layer", "dist_kind"):
        for k, g in R[R.split.isin(["dev", "test", "host"])].groupby(col):
            say(f"by {col}", k, len(g), f"W1 - z0MGS {stat(g.big_w1 - zw1[g.index])} | r - DustPedia {stat(dp_r[g.index])} | log M* - z0MGS {stat(m_z0[g.index])}")


def inject(n_fields=12, seed=SEED + 2):
    """SYNTHETIC exponential discs (known totals) added to real empty fields (seeded positions, |b| > 30 deg) in W1, r and NUV,
    measured with bigphot's sky and fill, and with a source-clipped sky (the usual convention) for comparison."""
    from scipy.ndimage import binary_dilation
    rng = np.random.default_rng(seed)
    def clipped(img, good, R, r_in, r_out, TH):
        ann = good & (R >= r_in) & (R < r_out); v = img[ann]
        m, s_ = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
        for _ in range(6):
            k = np.abs(v - m) < 2.5 * s_; m, s_ = np.median(v[k]), 1.4826 * np.median(np.abs(v[k] - np.median(v[k])))
        use = ann & ~binary_dilation(ann & (img > m + 2.5 * s_), iterations=1) & (img > m - 5 * s_)
        sec = np.floor((TH % (2 * np.pi)) / (2 * np.pi) * 16).astype(int)
        return float(np.median([np.mean(img[use & (sec == j)]) for j in range(16) if (use & (sec == j)).sum() > 10]))
    fields = []
    while len(fields) < n_fields:
        ra, dec = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(-0.95, 0.5)))
        if abs(BP._galactic_b(ra, dec)) > 30:
            fields.append((ra, dec))
    # layer, band, viewer band, pixscale, npix, scale length (arcsec), total (native units: Vega nmgy W1, AB nmgy r, counts/s NUV)
    setups = (("unwise-neo7", "W1", "1", 2.75, 400, 20.0, 10 ** (-0.4 * (12.0 - 2.699 - 22.5))), ("ls-dr10", "r", "r", 1.0, 600, 20.0, 10 ** (-0.4 * (12.5 - 22.5))),
              ("galex", "NUV", "n", 1.5, 500, 20.0, 10 ** (-0.4 * (15.5 - 20.08))))
    for layer, band, letter, ps, npix, h, total in setups:
        rows = []
        for ra, dec in fields:
            try:
                c = BP.cutout(ra, dec, layer, letter, ps, npix)
            except Q.SourceDown:
                continue
            img = c["image"][0]
            cov = img != 0
            if cov.mean() < 0.95:
                continue
            n = img.shape[0]; yy, xx = np.mgrid[0:n, 0:n]; cc = (n - 1) / 2
            dx, dy = -(xx - cc) * ps, (yy - cc) * ps
            q, pa = 0.6, rng.uniform(0, 180)
            R = sky.ellipse_radius(dx, dy, 1.0, q, np.radians(pa)); TH = np.arctan2(dy, dx)
            model = np.exp(-R / h); model *= total / model.sum()
            a25 = 4 * h
            g = dict(ra=ra, dec=dec, a25=a25, q=q, pa_deg=pa)
            mask = BP._mask(c["wcs"], img.shape, R, dx, dy, g, BP.gaia_stars(ra, dec, 0.75 * n * ps), None, band, ps, a25)
            im = img + model
            r_in, r_out = BP.SKY_IN * a25, 0.98 * cc * ps
            sk = BP.sky_level(im, cov & ~mask, R, r_in, r_out, TH)
            if sk is None:
                continue
            out = []
            for sk_ in (sk, dict(sk, level=clipped(im, cov & ~mask, R, r_in, r_out, TH))):
                fa = BP.flux_at(BP.measure_band(im, cov, mask, R, sk_, ps, a25, r_in, centre=(cc, cc)), BP.MAX_APERTURE * a25)
                out.append((fa["flux"] - total) / total)
            rows.append((out[0], out[1], fa["err"] / total))
        if rows:
            d, dc, e = (np.array(x) for x in zip(*rows))
            say(f"SYNTHETIC injection {band}", f"{len(rows)} empty fields", len(rows), f"bigphot: median {np.median(d):+.3f}, scatter {nmad(d):.3f}, quoted error {np.median(e):.3f}, "
                f"within 1 error {np.mean(np.abs(d) <= e):.0%} || source-clipped sky: median {np.median(dc):+.3f} (fraction of the injected total)")


def threshold():
    S = pd.read_csv(WORK / "sample.csv")
    rows = []
    for i in range(len(S)):
        f = WORK / "gal" / f"{i}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        B, C = _table(d, "big"), _table(d, "cat")
        a25 = d.get("big", {}).get("host", {}).get("a25_arcsec", np.nan)
        for b in ("decam_r", "bass_r"):
            m, e, _, _ = _mag(B, b); mc, _, _, _ = _mag(C, b)
            if np.isfinite(m):
                rows.append(dict(a25=a25, d=mc - m, e=e, name=S.object[i]))
    T = pd.DataFrame(rows)
    for lo, hi in ((10, 20), (20, 30), (30, 45), (45, 60), (60, 120), (120, 240), (240, 600), (600, 1e4)):
        g = T[(T.a25 >= lo) & (T.a25 < hi)]
        if len(g):
            say("Tractor r - image r", f"a25 {lo}-{hi}\"", len(g), f"median {np.nanmedian(g.d):+.3f}, NMAD {nmad(g.d):.3f}, worse than 0.1 mag fainter: {np.mean(g.d > 0.1):.0%}, "
                f"worse than 0.3: {np.mean(g.d > 0.3):.0%}, missing: {g.d.isna().mean():.0%}")


if __name__ == "__main__":
    cmd = ARGS[0] if ARGS else "score"
    if cmd == "sample":
        sample()
    elif cmd == "run":
        run(int(ARGS[1]), int(ARGS[2]), reverse="--reverse" in ARGS)
    elif cmd == "fit":
        fit()
    elif cmd == "threshold":
        threshold()
    elif cmd == "extend":
        extend()
    elif cmd == "inject":
        inject(seed=SEED + 2 if "--test" not in ARGS else SEED + 3)
    else:
        score()

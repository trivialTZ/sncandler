"""SYNTHETIC supernova positions planted in REAL public galaxies with spectroscopic redshifts: does find_host name the planted galaxy,
and are p_host / p_none honest?  Live archives (cached).  Nothing here reads a supernova's brightness.

Hosts (all with a catalogued spectroscopic redshift):
  desi  DESI DR1 galaxies (stellar-mass and emission-line catalogue joined to the redshift catalogue: ZWARN 0, DELTACHI2 > 40), nine
        bins from z .01 to 1; sources inside a Siena-atlas galaxy or a cluster mask (maskbits 12, 13) are left out: they may be knots.
  sga   Siena Galaxy Atlas 2020 galaxies with a HyperLEDA redshift below .03 (big nearby galaxies).
  mrs   2MASS Redshift Survey galaxies at low Galactic latitude (5 < |b| < 15) or south of dec -30 with |b| < 20: few image catalogues.
Within each source and bin a host is drawn with probability proportional to a type Ia rate A M + B SFR (Sullivan et al. 2006:
A = 5.3e-14 per year per solar mass, B = 3.9e-4 per solar mass formed).  DESI: M and SFR from the catalogue's CIGALE fit.  SGA and
2MRS: M from g - r (Bell et al. 2003) or K light (M/L_K = .6); SFR on the main sequence (Speagle et al. 2014) for blue or late
types, 1/30 of it otherwise.  The pools are spectroscopic samples, so faint hosts are under-represented: see the 'unseen' version.
Position: the galaxy's light, a Sersic profile (index at most 4, cut at 8 half-light radii) with the catalogue's half-light radius,
axis ratio and angle (perturbed by 0.1 dex, 0.05 dex and 10 degrees: real light is not the catalogue model), and in 10 % of cases
an exponential 2.5 times wider (the observed tail of supernovae at large radii).  PSF-like DESI galaxies get a 0.3" half-light radius.
Transient redshift: 'host' (the host's own, error .001), 'template' (host + N(0, .005), error .005), 'none'.
Evidence versions, all from one set of replies:
  spectrum      everything the archives hold                                               redshift: host, template, none
  no_spectrum   every redshift within the host's extent at the host's z removed             redshift: template, none
  unseen        the host removed from every catalogue (DESI hosts only): right = no host     redshift: template, none
  random        random positions (no planted host; the true host is below every catalogue)  redshift: template, none
Pairs: two planted DESI hosts of the same half at z .03-.3 side by side.  The rows of the second in every table are moved to 0.7-5
half-light radii (at least 2.5") from the first; half of them also to its redshift (150 km/s scatter), the others lie behind it.  The host
is drawn by the rate among the galaxies at the redshift, the position as above, and kept if each galaxy holds at least 2 % of the light there.
  pair          every spectrum in place                                                     redshift: host, none (if both are at it)
  pair_hidden   each of the two galaxies loses its spectrum with chance 1/2                 redshift: template
Halves: 'choose' (settings and the probability fit) and 'quote' (the numbers to quote), drawn once with the seed.

Usage (from the package folder; OUT defaults to ./planted_hosts):
  python tests/validate_hosts_planted.py sample [OUT]          draw hosts and positions (about 60 archive queries)
  python tests/validate_hosts_planted.py fetch  [OUT] [WORKERS] [reverse]  gather the replies for every position (cached; resumable)
  python tests/validate_hosts_planted.py score  [OUT] [RULES]   decide every version offline -> OUT/decisions_<RULES>.csv
  python tests/validate_hosts_planted.py pairs  [OUT] [RULES] [WORKERS] [SPREAD]  plant in pairs, from the same replies, and decide
                                              -> OUT/pairs_<RULES>.csv; SPREAD 2 doubles how far the light may differ from the catalogue
  python tests/validate_hosts_planted.py fit    [OUT] [RULES] DEEP.csv ...  fit hosts.MODEL on the 'choose' half and on two of the three deep fields
                                              (the files of validate_hosts_deep.py); reliability on 'quote' and in COSMOS.
                                              Without the stage 'pairs' the terms host and rivals stay as they are in hosts.MODEL
  python tests/validate_hosts_planted.py report [OUT] [RULES]   tables by class, redshift, mass, distance, version
"""
import json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from scipy.special import gammaincinv
from sncandler import query as Q, hosts as H, sky

SEED = 20261217
A_RATE, B_RATE = 5.3e-14, 3.9e-4
ZBINS = [(0.01, 0.03), (0.03, 0.06), (0.06, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 1.0)]
N_DESI, N_SGA, N_MRS, N_RANDOM, N_RANDOM_LOW = 70, 110, 70, 150, 30
N_NEIGHBOURS, N_PER_PAIR, W_PAIR = 24, 3, 0.05        # pairs per host, positions per pair, weight of a pair decision in the fit (they are rare)


def sfms(logm, z):
    """Speagle et al. 2014 main sequence, log SFR (solar masses per year)."""
    from astropy.cosmology import FlatLambdaCDM
    t = FlatLambdaCDM(70, 0.3).age(z).value
    return (0.84 - 0.026 * t) * logm - (6.51 - 0.11 * t)


def draw(pool, n, rng):
    w = A_RATE * 10 ** pool.logm + B_RATE * 10 ** pool.logsfr
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    k = min(n, int((w > 0).sum()))
    return pool.iloc[rng.choice(len(pool), k, replace=False, p=w / w.sum())].reset_index(drop=True)


def desi_pool(lo, hi, frac=0.2):
    q = ("SELECT s.targetid, s.target_ra AS ra, s.target_dec AS dec, s.z, s.mass_cg, s.sfr_cg, s.morphtype, s.shape_r, s.shape_e1, s.shape_e2, "
         "s.sersic, s.flux_g, s.flux_r, s.flux_z, s.maskbits, s.program FROM desi_dr1.stellar_mass_emline AS s JOIN desi_dr1.zpix AS p "
         f"ON p.targetid = s.targetid WHERE s.random_id < {frac} AND s.z BETWEEN {lo} AND {hi} AND s.zcat_primary = 't' AND s.objtype = 'TGT' "
         "AND p.zcat_primary = 't' AND p.zwarn = 0 AND p.deltachi2 > 40 AND p.spectype = 'GALAXY'")
    t = Q.tap("noirlab", q, "targetid", timeout=180)
    t = t[(t.mass_cg > 1e6) & (t.morphtype != "DUP") & ((t.maskbits.astype(int) & (4096 | 8192)) == 0)].reset_index(drop=True)
    return t.assign(logm=np.log10(t.mass_cg), logsfr=np.log10(np.maximum(t.sfr_cg, 1e-4)), src="desi", rmag=22.5 - 2.5 * np.log10(np.maximum(t.flux_r, 1e-3)))


def sga_pool():
    t = Q.tap("noirlab", "SELECT sga_id, galaxy, ra, dec, d26, ba, pa, z_leda, r_sma50, g_mag_sb26, r_mag_sb26, morphtype FROM sga2020.ellipse "
              "WHERE z_leda BETWEEN 0.001 AND 0.03 AND random_id < 40", "sga_id", timeout=180)
    t = t[(t.g_mag_sb26 > 0) & (t.r_mag_sb26 > 0) & (t.d26 > 0)].reset_index(drop=True)
    gr = (t.g_mag_sb26 - t.r_mag_sb26).clip(-0.2, 1.2)
    logm = -0.306 + 1.097 * gr - 0.15 - 0.4 * (t.r_mag_sb26 - sky.COSMO.mu(t.z_leda) - 4.67)
    blue = gr < 0.65
    return t.assign(z=t.z_leda, logm=logm, logsfr=np.where(blue, sfms(logm, t.z_leda), sfms(logm, t.z_leda) - 1.5), src="sga", rmag=t.r_mag_sb26)


def mrs_pool():
    b = Q.fetch("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", [("-source", "J/ApJS/199/26/table3"), ("-out.max", "unlimited"),
                ("-out", "ID"), ("-out", "RAJ2000"), ("-out", "DEJ2000"), ("-out", "Kcmag"), ("-out", "Riso"), ("-out", "b/a"), ("-out", "type"), ("-out", "cz"),
                ("-out.add", "_Glon,_Glat")], lambda x: "" if b"\n#Table" in x else "no table", suffix="tsv", timeout=180)
    L = [x for x in b.decode().splitlines() if x.strip() and not x.startswith("#")]
    t = pd.DataFrame([r.split("\t") for r in L[3:]], columns=L[0].split("\t")).apply(lambda s: s.str.strip())
    for c in ("RAJ2000", "DEJ2000", "Kcmag", "Riso", "b/a", "cz", "_Glon", "_Glat"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t.rename(columns={"RAJ2000": "ra", "DEJ2000": "dec", "_Glat": "glat", "b/a": "ba"})
    t["z"] = t.cz / sky.C_KMS
    t = t[(t.z > 0.003) & (t.z < 0.08) & (((t.glat.abs() > 5) & (t.glat.abs() < 15)) | ((t.dec < -30) & (t.glat.abs() < 20) & (t.glat.abs() > 5)))].reset_index(drop=True)
    logm = -0.4 * (t.Kcmag - sky.COSMO.mu(t.z) - 3.28) + np.log10(0.6)
    early = t.type.astype(str).str.startswith("-")
    return t.assign(logm=logm, logsfr=np.where(early, sfms(logm, t.z) - 1.5, sfms(logm, t.z)), src="mrs", rmag=t.Kcmag + 2.7)


def xsc_shapes(t):
    """PA, axis ratio and J half-light radius of 2MRS galaxies from the 2MASS extended-source catalogue."""
    ids = ",".join(f"'{i}'" for i in t.ID)
    x = Q.tap("noirlab", f"SELECT designation, sup_ba, sup_phi, j_r_eff, r_k20fe FROM twomass.xsc WHERE designation IN ({ids})", "designation", timeout=180)
    return t.merge(x.rename(columns={"designation": "ID"}), on="ID", how="left")


def plant(a, q, pa_rad, n, ra0, dec0, rng, spread=1.0):
    """One position following a Sersic light profile: (ra, dec).  spread scales how far the real light may differ from the catalogue."""
    a, q, pa = (a * 10 ** rng.normal(0, 0.1 * spread), float(np.clip(q * 10 ** rng.normal(0, 0.05 * spread), 0.1, 1.0)),
                pa_rad + np.radians(rng.normal(0, 10 * spread)))
    if rng.random() < 0.1 * spread:
        a, n = 2.5 * a, 1.0
    n = float(np.clip(n, 0.5, 4.0))
    bn = 2 * n - 1 / 3 + 4 / (405 * n)
    x = np.inf
    while x > 8.0:                  # real light is truncated; a Sersic law is not
        x = (gammaincinv(2 * n, rng.random()) / bn) ** n
    th = rng.uniform(0, 2 * np.pi)
    u, v = x * a * np.cos(th), x * a * q * np.sin(th)
    dx, dy = u * np.sin(pa) - v * np.cos(pa), u * np.cos(pa) + v * np.sin(pa)
    return ra0 + dx / 3600 / np.cos(np.radians(dec0)), dec0 + dy / 3600


def stage_sample(out):
    rng = np.random.default_rng(SEED)
    rows = []
    for lo, hi in ZBINS:
        pool = desi_pool(lo, hi, 2.0 if hi <= 0.06 else 0.5 if hi <= 0.1 else 0.2)
        print(f"desi {lo}-{hi}: pool {len(pool)}", flush=True)
        for r in draw(pool, N_DESI, rng).itertuples():
            typ = str(r.morphtype).strip()
            if typ == "PSF":
                a, q, pa, n = 0.3 * 10 ** rng.normal(0, 0.15), 1.0, 0.0, 1.0
            else:
                a, q, pa, _ = (float(np.atleast_1d(v)[0]) for v in sky.tractor_ellipse([typ], [r.shape_r], [r.shape_e1], [r.shape_e2], floor=0.3))
                n = 4.0 if typ == "DEV" else r.sersic if typ == "SER" and r.sersic > 0 else 1.0
            rows.append(dict(src="desi", host_id=str(r.targetid), host_ra=r.ra, host_dec=r.dec, z=r.z, logm=r.logm, logsfr=r.logsfr, rmag=r.rmag, a_half=a, q=q,
                             pa=pa, n=n, morph=typ))
    sga = draw(sga_pool(), N_SGA, rng)
    print("sga", len(sga), flush=True)
    for r in sga.itertuples():
        a = r.r_sma50 if np.isfinite(r.r_sma50) and r.r_sma50 > 0 else r.d26 * 30 / 2.5
        rows.append(dict(src="sga", host_id=str(r.galaxy), host_ra=r.ra, host_dec=r.dec, z=r.z, logm=r.logm, logsfr=r.logsfr, rmag=r.rmag, a_half=a,
                         q=r.ba if r.ba > 0 else 1.0, pa=np.radians(r.pa if np.isfinite(r.pa) else 0.0), n=4.0 if str(r.morphtype).startswith("E") else 1.0,
                         morph=str(r.morphtype), a_d26=r.d26 * 30))
    mrs = xsc_shapes(draw(mrs_pool(), N_MRS, rng))
    print("mrs", len(mrs), flush=True)
    for r in mrs.itertuples():
        a = r.j_r_eff if r.j_r_eff > 0 else 0.5 * 10 ** r.Riso
        rows.append(dict(src="mrs", host_id=str(r.ID), host_ra=r.ra, host_dec=r.dec, z=r.z, logm=r.logm, logsfr=r.logsfr, rmag=r.rmag, a_half=a,
                         q=r.sup_ba if r.sup_ba > 0 else (r.ba if r.ba > 0 else 1.0), pa=np.radians(r.sup_phi if np.isfinite(r.sup_phi) else 0.0),
                         n=4.0 if str(r.type).startswith("-") else 1.0, morph=str(r.type), glat=r.glat))
    P = pd.DataFrame(rows)
    pos = [plant(r.a_half, r.q, r.pa, r.n, r.host_ra, r.host_dec, rng) for r in P.itertuples()]
    P["ra"], P["dec"] = [p[0] for p in pos], [p[1] for p in pos]
    P["sep_true"] = sky.separation(P.ra, P.dec, P.host_ra, P.host_dec)
    P["x_true"] = [float(sky.ellipse_radius(*sky.offsets(r.ra, r.dec, r.host_ra, r.host_dec), r.a_half, r.q, r.pa)) for r in P.itertuples()]
    zt = P.z.to_numpy(float)
    R = []
    for k in range(N_RANDOM + N_RANDOM_LOW):           # random sky, z drawn from the planted list
        while True:
            ra, dec = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(-1, 1)))
            from sncandler import frames
            b = float(np.atleast_1d(frames.galactic(ra, dec)[1])[0])
            if (k < N_RANDOM and abs(b) > 20 and -60 < dec < 80) or (k >= N_RANDOM and 5 < abs(b) < 15):
                break
        R.append(dict(src="random" if k < N_RANDOM else "random_low", host_id="", host_ra=np.nan, host_dec=np.nan, z=float(rng.choice(zt)), ra=ra, dec=dec))
    P = pd.concat([P, pd.DataFrame(R)], ignore_index=True)
    P["z_tmpl"] = np.abs(P.z + rng.normal(0, 0.005, len(P))).clip(lower=5e-4)
    P["half"] = np.where(rng.permutation(len(P)) % 2 == 0, "choose", "quote")
    P.insert(0, "case", [f"c{i:04d}" for i in range(len(P))])
    P.to_csv(out / "planted.csv", index=False, float_format="%.8f")
    print(P.groupby(["src", "half"]).size().unstack(), flush=True)


# ------------------------------------------------------------------ fetch and decide
def gather_case(r):
    return Q.gather(r["ra"], r["dec"], r["z"], z_err=0.005, z_also=(r["z_tmpl"], np.nan))


def _fetch_one(r):
    t0 = time.time()
    try:
        T, bad = gather_case(r)
        return dict(case=r["case"], secs=time.time() - t0, down="|".join(sorted(bad)), n_ls=len(T["ls"]) if T["ls"] is not None else -1)
    except Exception as e:
        return dict(case=r["case"], secs=time.time() - t0, down=f"error {type(e).__name__}: {e}"[:200], n_ls=-2)


SPARE = {"glade"}     # a position whose only silent archive is GLADE+ (VizieR) is kept: decided without it, as in use, and listed


def stage_fetch(out, workers, reverse=False):
    """Gather replies for every position not yet in fetch_log.jsonl (a position whose archives all answered).  reverse: last first,
    so that a second process can start from the other end."""
    P = pd.read_csv(out / "planted.csv")
    log = out / "fetch_log.jsonl"
    done = {json.loads(x)["case"] for x in open(log)} if log.exists() else set()
    todo = [r for r in P.to_dict("records") if r["case"] not in done][::-1 if reverse else 1]
    print(f"{len(todo)} to fetch of {len(P)}", flush=True)
    with Pool(workers) as p, open(log, "a") as f:
        for k, o in enumerate(p.imap_unordered(_fetch_one, todo, chunksize=1)):
            if not o["down"] or set(o["down"].split("|")) <= SPARE:
                f.write(json.dumps(o) + "\n")
                f.flush()
            if k % 25 == 0:
                print(k, o, flush=True)


def extent(r):
    """Radius (arcsec) inside which a catalogue entry is taken to be the planted host itself."""
    return max(2.0, 0.3 * r["a_half"]) if r["src"] == "desi" else max(3.0, 0.2 * r["a_half"])


def mutate(T, r, version):
    """Tables as they would be if the host had no spectrum ('no_spectrum') or were in no catalogue ('unseen')."""
    if version in ("spectrum", "random"):
        return T
    T = dict(T)
    hr, hd, z = r["host_ra"], r["host_dec"], r["z"]
    big = 2.5 * r["a_half"] if r["src"] != "desi" else 2.5 * max(r["a_half"], 0.5)

    def near(t, rad):
        return sky.separation(hr, hd, t.ra.to_numpy(float), t.dec.to_numpy(float)) <= rad
    for k in ("desi", "sdss", "ned", "glade"):
        t = T.get(k)
        if t is not None and len(t):
            T[k] = t[~(near(t, big) & (np.abs(t.z.to_numpy(float) - z) < 0.003)) & ~near(t, extent(r))]
    if T.get("ls") is not None and len(T["ls"]) and "z_spec" in T["ls"]:
        ls = T["ls"].copy()
        ls.loc[near(ls, big), "z_spec"] = np.nan
        T["ls"] = ls
    if T.get("leda") is not None and len(T["leda"]):
        ld = T["leda"].copy()
        m = near(ld, max(5.0, extent(r)))
        ld.loc[m, ["z", "z_kind", "z_src"]] = np.nan, "", ""
        ld.attrs = T["leda"].attrs
        T["leda"] = ld
    if version == "unseen":
        for k, rad in (("ls", 1.0), ("ps1", 1.5), ("nsc", 1.5), ("xsc", 3.0), ("sga", 5.0), ("glade", 3.0), ("ned", 3.0)):
            t = T.get(k)
            if t is not None and len(t):
                T[k] = t[~near(t, rad)]
        if T.get("leda") is not None and len(T["leda"]):
            T["leda"] = T["leda"][~near(T["leda"], 5.0)]
    return T


VERSIONS = {"spectrum": ("host", "template", "none"), "no_spectrum": ("template", "none"), "unseen": ("template", "none"), "random": ("template", "none")}


def truth_flag(T, r):
    """'' for a clean DESI host; 'piece' if it lies within 2 half-light radii of a source 10 times brighter (a knot or a satellite on a
    bigger galaxy: the catalogues cannot tell which, so it is scored apart); 'badphot' if Legacy Surveys has no positive r flux for it."""
    if r["src"] != "desi":
        return ""
    if T.get("ls") is None or not len(T["ls"]) or not r["rmag"] < 29:
        return "badphot"
    c = H.candidates_from_tractor(T["ls"])
    s = sky.separation(r["host_ra"], r["host_dec"], c.ra.to_numpy(float), c.dec.to_numpy(float))
    j = int(np.argmin(s))
    if s[j] > 1.0 or not c.flux_r.iat[j] > 0:
        return "badphot"
    x = sky.ellipse_radius(*sky.offsets(r["host_ra"], r["host_dec"], c.ra.to_numpy(float), c.dec.to_numpy(float)), c.a.to_numpy(float), c.q.to_numpy(float), c.pa.to_numpy(float))
    return "piece" if ((x <= 2.0) & (c.flux_r.to_numpy(float) >= 10 * c.flux_r.iat[j]) & (s > 1.0)).any() else ""


def rules_of(name):
    """'NEARBY' or a variant such as 'NEARBY+light_tiebreak=0+zw_unknown=0.5'; '-glade' (see without()) is ignored here."""
    import dataclasses
    base, *mods = name.split("-")[0].split("+")
    kw = {}
    for m in mods:
        k, v = m.split("=")
        t = type(getattr(H.RULES, k))
        kw[k] = bool(int(v)) if t is bool else t(v)
    return dataclasses.replace(getattr(H, base), **kw)


def without(T, name):
    """The tables minus those named after '-' in a rule name ('NEARBY-glade-ned'): what a source adds is what is lost without it."""
    drop = name.split("-")[1:]
    return {k: (None if k in drop else v) for k, v in T.items()} if drop else T


def decide_case(r, names=("NEARBY",)):
    """Every version and redshift mode of one position under each rule set named; one gathering serves them all."""
    T, bad = gather_case(r)
    rnd = r["src"].startswith("random")
    flag = truth_flag(T, r)
    out = []
    for version, zmodes in VERSIONS.items():
        if (version == "random") != rnd or (version == "unseen" and r["src"] != "desi"):
            continue
        Tv = mutate(T, r, version)
        for zm in zmodes:
            z, ze = {"host": (r["z"], 1e-3), "template": (r["z_tmpl"], 0.005), "none": (np.nan, np.nan)}[zm]
            for name in names:
                rules = rules_of(name)
                d = Q.decide_tables(r["ra"], r["dec"], z, without(Tv, name), ze, nearby=rules.near_zmax > 0, rules=rules)
                o = dict(rules=name, case=r["case"], version=version, zmode=zm, klass=d.klass, score=d.score, down="|".join(sorted(bad)), truth_flag=flag)
                o.update({f"f_{k}": v for k, v in d.evidence.items()})
                o["p_host"], o["p_none"] = d.p_host, d.p_none
                for tag, g in (("named", d.host), ("alt", d.runner_up)):
                    o[f"{tag}_ra"], o[f"{tag}_dec"] = (g.ra, g.dec) if g is not None else (np.nan, np.nan)
                    o[f"{tag}_sep_true"] = float(sky.separation(g.ra, g.dec, r["host_ra"], r["host_dec"])) if g is not None and not rnd else np.nan
                o["named_type"] = d.host.type if d.host is not None else ""
                o["truth"] = "unseen" if version in ("unseen", "random") else "catalogued"
                o["right"] = bool(d.host is None) if o["truth"] == "unseen" else bool(o["named_sep_true"] <= extent(r))
                o["alt_right"] = bool(o["alt_sep_true"] <= extent(r)) if not rnd else False
                out.append(o)
    return out


def _decide_one(args):
    r, names = args
    try:
        return decide_case(r, names)
    except Exception as e:
        import traceback
        return [dict(rules=n, case=r["case"], version="error", note=f"{type(e).__name__}: {e} {traceback.format_exc()[-300:]}"[:600]) for n in names]


def stage_score(out, names, workers=4):
    P = pd.read_csv(out / "planted.csv", dtype={"host_id": str})
    done = {json.loads(x)["case"] for x in open(out / "fetch_log.jsonl")}
    print(f"{len(P)} positions; {len(done)} with every archive answering are scored")
    P = P[P.case.isin(done)]
    names = tuple(names.split(","))
    with Pool(workers) as p:
        res = p.map(_decide_one, [(r, names) for r in P.to_dict("records")], chunksize=4)
    D = pd.DataFrame([o for rr in res for o in rr]).merge(P, on="case", how="left")
    for n, g in D.groupby("rules"):
        g.drop(columns="rules").to_csv(out / f"decisions_{n}.csv", index=False, float_format="%.6g")
        print(f"{n}: {len(g)} decisions; errors {int((g.version == 'error').sum())}")


# ------------------------------------------------------------------ pairs
def light_of(r, ra, dec):
    """Catalogue light of a planted host at a position (r flux per arcsec^2)."""
    x = sky.ellipse_radius(*sky.offsets(ra, dec, r["host_ra"], r["host_dec"]), r["a_half"], r["q"], r["pa"])
    return float(sky.sersic_light(10 ** (-0.4 * (r["rmag"] - 22.5)), max(r["a_half"], 0.3), r["q"], r["n"], x))


def side_by_side(T, a, rows, b, new):
    """Tables of a's field with the rows of galaxy b moved to where `new` (b at its new place and redshift) is.  fracflux, the light of
    neighbours inside each profile, grows by the light of one galaxy at the centre of the other."""
    T = {k: v for k, v in T.items() if k not in ("radii", "ls_centres")}
    for k, t in rows.items():
        t = t.assign(ra=t.ra.astype(float) + new["host_ra"] - b["host_ra"], dec=t.dec.astype(float) + new["host_dec"] - b["host_dec"])
        for c in ("z", "z_spec", "z_phot_l95", "z_phot_median", "z_phot_u95"):
            if c in t:
                v = pd.to_numeric(t[c], errors="coerce")
                t[c] = v.where(~(v > 0), v + new["z"] - b["z"])
        T[k] = pd.concat([T[k], t], ignore_index=True) if Q._rows(T.get(k)) else t.reset_index(drop=True)
    for g, o in ((a, new), (new, a)):
        j = int(np.argmin(sky.separation(g["host_ra"], g["host_dec"], T["ls"].ra.to_numpy(float), T["ls"].dec.to_numpy(float))))
        more = light_of(o, g["host_ra"], g["host_dec"]) * 2 * np.pi * g["a_half"] ** 2 * g["q"] / 10 ** (-0.4 * (g["rmag"] - 22.5))
        for c in ("fracflux_r", "fracflux_z"):
            if c in T["ls"]:
                T["ls"].loc[j, c] = float(T["ls"].loc[j, c]) + more
    return T


def host_rows(r):
    """The rows of a planted host in every table of its field, or None if it is no clean host with a source and a spectrum."""
    T, _ = gather_case(r)
    if truth_flag(T, r):
        return None
    rows = {k: T[k][sky.separation(r["host_ra"], r["host_dec"], T[k].ra.to_numpy(float), T[k].dec.to_numpy(float)) <= rad]
            for k, rad in (("ls", 0.5), ("ps1", 1.5), ("sdss", 1.5), ("desi", 1.5), ("ned", 3.0), ("glade", 3.0)) if Q._rows(T.get(k))}
    return rows if len(rows.get("ls", ())) == 1 and len(rows.get("desi", ())) else None


def pair_case(args):
    a, others, names, spread = args
    rng = np.random.default_rng([SEED, int(a["case"][1:]), int(10 * spread)])
    T0, _ = gather_case(a)
    near = [b for b in others if abs(b[0]["z"] - a["z"]) < 0.15 * a["z"] + 0.003]
    far = [b for b in others if b[0]["z"] > a["z"] + 0.03]
    rate = lambda r: A_RATE * 10 ** r["logm"] + B_RATE * 10 ** r["logsfr"]      # noqa: E731
    out = []
    for k in range(N_NEIGHBOURS):
        same = k % 2 == 0
        if not (near if same else far):
            continue
        b, rows = (near if same else far)[rng.integers(len(near if same else far))]
        x, t = rng.uniform(0.7, 5.0), rng.uniform(0, 2 * np.pi)
        u, v = x * a["a_half"] * np.cos(t), x * a["a_half"] * a["q"] * np.sin(t)
        dx, dy = u * np.sin(a["pa"]) - v * np.cos(a["pa"]), u * np.cos(a["pa"]) + v * np.sin(a["pa"])
        new = dict(b, host_ra=a["host_ra"] + dx / 3600 / np.cos(np.radians(a["host_dec"])), host_dec=a["host_dec"] + dy / 3600,
                   z=a["z"] + rng.normal(0, 5e-4) if same else b["z"])
        xb = float(sky.ellipse_radius(dx, dy, b["a_half"], b["q"], b["pa"]))
        if not 2.5 < np.hypot(dx, dy) < 35 or (x <= 2 and b["rmag"] > a["rmag"] + 2.5) or (xb <= 2 and a["rmag"] > b["rmag"] + 2.5):
            continue                            # one source, or a piece of a ten times brighter one, to the catalogues
        T = side_by_side(T0, a, rows, b, new)
        kept = 0
        for _ in range(60):
            h = new if same and rng.random() < rate(new) / (rate(new) + rate(a)) else a
            ra, dec = plant(h["a_half"], h["q"], h["pa"], h["n"], h["host_ra"], h["host_dec"], rng, spread)
            la, lb = light_of(a, ra, dec), light_of(new, ra, dec)
            if min(la, lb) < 0.02 * (la + lb):
                continue
            Th = T
            for g in (a, new):
                if rng.random() < 0.5:
                    Th = mutate(Th, g, "no_spectrum")
            zt = abs(a["z"] + rng.normal(0, 0.005))
            for version, zm, z, ze, Tv in (("pair", "host", a["z"], 1e-3, T), ("pair", "none", np.nan, np.nan, T), ("pair_hidden", "template", zt, 0.005, Th)):
                if zm == "none" and not same:
                    continue
                for name in names:
                    d = Q.decide_tables(ra, dec, z, Tv, ze, rules=rules_of(name))
                    s = float(sky.separation(d.host.ra, d.host.dec, h["host_ra"], h["host_dec"])) if d.host is not None else np.nan
                    out.append(dict(rules=name, case=a["case"], half=a["half"], pair=k, same=same, version=version, zmode=zm, z=a["z"], z_tmpl=zt, ra=ra, dec=dec, klass=d.klass,
                                    p_host=d.p_host, p_none=d.p_none, named_ra=d.host.ra if d.host is not None else np.nan, named_sep_true=s, truth="catalogued",
                                    right=bool(s <= extent(h)), other_light_share=d.other_light_share, **{f"f_{k}": v for k, v in d.evidence.items()}))
            kept += 1
            if kept == N_PER_PAIR:
                break
    return out


def stage_pairs(out, names, workers=4, spread=1.0):
    P = pd.read_csv(out / "planted.csv", dtype={"host_id": str})
    done = {json.loads(x)["case"] for x in open(out / "fetch_log.jsonl")}
    R = P[P.case.isin(done) & (P.src == "desi") & P.z.between(0.03, 0.3) & (P.rmag < 21.5)].to_dict("records")
    with Pool(workers) as p:
        L = [(r, t) for r, t in zip(R, p.map(host_rows, R, chunksize=4)) if t is not None]
        res = p.map(pair_case, [(r, [o for o in L if o[0]["half"] == r["half"] and o[0]["case"] != r["case"]], tuple(names.split(",")), spread) for r, _ in L], chunksize=2)
    D = pd.DataFrame([o for rr in res for o in rr])
    for n, g in D.groupby("rules"):
        g.drop(columns="rules").to_csv(out / f"pairs_{n}{'' if spread == 1 else f'_spread{spread:g}'}.csv", index=False, float_format="%.6g")
        print(f"{n}: {len(g)} decisions in {g.groupby(['case', 'pair']).ngroups} pairs of {len(L)} hosts")


def cells(D, p, by):
    """Predicted against observed, with errors from the scatter between fields."""
    def one(g):
        e = (g.right - g.p).groupby(g.case).sum()
        return pd.Series(dict(n=len(g), fields=len(e), firm=(g.klass == "firm").mean(), predicted=g.p.mean(), observed=g.right.mean(), err=np.sqrt(((e - e.sum() * g.groupby("case").size() / len(g)) ** 2).sum()) / len(g)))
    return D.assign(p=p, right=D.right.astype(float), others=pd.cut(D.other_light_share, [-1, 0.02, 0.1, 0.3, 0.5, 1.0]))[np.isfinite(p)].groupby(by, observed=True).apply(one, include_groups=False).round(3)


# ------------------------------------------------------------------ the probability model
# chosen by two-fold validation inside the choose half (log loss; more terms did no better: the catalogued host is
# missed at few places, so few terms can be fitted)
HOST_TERMS = ["1", "log_d_dlr", "spec_yes", "log_p_chance", "not_ls"]    # not_ls: low latitude taught it (log loss .111 -> .096)
# p_none: photo-z terms help where photo-z are good (COSMOS, log loss .054 -> .049) and do no harm here; log_ratio, no_z, log_z and far add nothing
NONE_TERMS = ["1", "log_d_dlr", "spec_yes", "log_p_chance", "phot_ok", "phot_no"]
EMPTY_TERMS = ["1"]
R_HIDDEN = 21.0            # a host brighter than this is in every catalogue.  Taken away, it leaves its own pieces and satellites: they were 61 % of
                           # the galaxies then named, so close to the position that p_none learned to ignore the distance
HELD_OUT = "COSMOS"        # deep field kept for the test: hosts.unseen_share does not use it either


def terms_frame(D):
    return pd.DataFrame([H._terms(e) for e in evidence(D)], index=D.index)


def logistic(X, y, offset=None, w=None, ridge=0.1):
    """Maximum-likelihood logistic coefficients (small ridge, not on the constant) and their errors."""
    from scipy.optimize import minimize
    X, y = np.asarray(X, float), np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    pen = np.r_[0.0, np.full(X.shape[1] - 1, ridge)]

    def f(c):
        eta = X @ c + off
        nll = np.sum(w * (np.logaddexp(0, eta) - y * eta)) + np.sum(pen * c * c)
        p = 1 / (1 + np.exp(-eta))
        return nll, X.T @ (w * (p - y)) + 2 * pen * c
    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    p = 1 / (1 + np.exp(-(X @ r.x + off)))
    hess = X.T @ (X * (w * p * (1 - p))[:, None]) + 2 * np.diag(pen)
    return r.x, np.sqrt(np.diag(np.linalg.pinv(hess)))


def with_rivals(X, R, y, w, ridge=0.1):
    """Fit P = 1 / (1 + exp(-X c) + k R), R the light of the other galaxies over that of the named one: (c, k, their errors)."""
    from scipy.optimize import minimize
    X, R, y, w = (np.asarray(v, float) for v in (X, R, y, w))


    def f(c):
        p = np.clip(1 / (1 + np.exp(-np.clip(X @ c[1:], -30, 30)) + np.exp(c[0]) * R), 1e-9, 1 - 1e-9)
        return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) + ridge * np.sum(c[2:] ** 2)
    c = minimize(f, np.zeros(X.shape[1] + 1), method="L-BFGS-B").x
    odds, k = np.exp(-np.clip(X @ c[1:], -30, 30)), float(np.exp(c[0]))
    p = 1 / (1 + odds + k * R)
    J = np.column_stack([-(p ** 2) * k * R, (p ** 2 * odds)[:, None] * X])             # dp / d(ln k, c)
    e = np.sqrt(np.diag(np.linalg.inv(J.T @ (J * (w / np.clip(p * (1 - p), 1e-9, None))[:, None]) + 2 * ridge * np.diag([0.0, 0.0] + [1.0] * (X.shape[1] - 1)))))
    return c[1:], k, e[1:], k * e[0]


def _given_z(A):
    """The redshift the rule was given (nan without one), as find_host's evidence records it."""
    return np.where(A.zmode == "host", A.z, np.where(A.zmode == "template", A.z_tmpl, np.nan))


def _prior(A):
    zg = _given_z(A)
    dp = A.f_depth_r.to_numpy(float) if "f_depth_r" in A else np.full(len(A), np.nan)
    return np.array([H.unseen_share(z, d) for z, d in zip(zg, dp)])


def load_pairs(out, rules_name):
    f = out / f"pairs_{rules_name}.csv"
    if not f.exists():
        raise SystemExit(f"{f} is missing: run the stage 'pairs' first")
    D = pd.read_csv(f, low_memory=False)
    return D[D.named_ra.notna() & D.p_host.notna()].reset_index(drop=True)


def own_odds(hidden, by):
    """Log odds of a hidden host in each cell of a test: how often it hides one, not how often the sky does."""
    r = hidden.astype(float).groupby(by).transform("mean").clip(0.005, 0.995)
    return np.log(r / (1 - r))


def load_deep(files):
    """The deep-field decisions with evidence, one third of the weight for each redshift mode of a position."""
    D = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    D = D[(D["mode"] != "none_zu") & ~(D.named & D.p_host.isna())].reset_index(drop=True)          # none_zu: the evidence of none
    return D.assign(truth=np.where(D.seen, "catalogued", "unseen"), off=own_odds(~D.seen, [D.field, D.survey, D.zbin]), w=1 / 3)


def load_fit_sample(out, rules_name):
    """Clean decisions, hidden hosts fainter than R_HIDDEN only, with z bins and each half's own share of hidden hosts per bin (the fit's offset
    and the weights)."""
    A = pd.read_csv(out / f"decisions_{rules_name}.csv", low_memory=False)
    A = A[(A.version != "error") & (A.truth_flag.fillna("") == "") & ((A.version != "unseen") | (A.rmag > R_HIDDEN))].copy()
    A["zbin"] = pd.cut(A.z.fillna(0.1), [0, 0.03, 0.1, 0.3, 0.6, 1.1], labels=False)
    A["off"] = own_odds(A.truth == "unseen", [A.half, A.zbin])
    A["prior"] = _prior(A)
    A["w"] = np.where(A.truth == "catalogued", 1.0, A.prior / (1 - A.prior) / np.exp(A.off))   # hidden-host cases weighted to the prior share
    return A


def stage_fit(out, rules_name, deep_files):
    """Fit MODEL.  host and rivals: P(right | named, host catalogued), from single positions and pairs of the choose half.  none and no_host: log
    likelihood ratios of a hidden host, from the choose half and the deep fields but HELD_OUT, fitted with each test's own odds as offset, so that
    in use the prior odds (unseen_share) take the offset's place."""
    if not deep_files:
        raise SystemExit("give the files of validate_hosts_deep.py: the planted set alone holds too few realistic hidden hosts")
    A, G = load_fit_sample(out, rules_name), load_deep(deep_files)
    model = {k: H.MODEL[k] for k in ("host", "rivals")}
    pairs = (out / f"pairs_{rules_name}.csv").exists()
    if pairs:
        m = (A.half == "choose") & A.named_ra.notna() & (A.truth == "catalogued") & A.p_host.notna()       # answers under review carry no probability
        B = load_pairs(out, rules_name)
        F = pd.concat([A[m].assign(w=1.0), B[B.half == "choose"].assign(w=W_PAIR)], ignore_index=True)
        c, k, e, ek = with_rivals(terms_frame(F)[HOST_TERMS], F.f_rivals.fillna(0), F.right, F.w)
        model["host"], model["rivals"] = {k: round(float(v), 3) for k, v in zip(HOST_TERMS, c)}, round(k, 3)
        print("host:", "  ".join(f"{k} {v:+.2f}+-{s:.2f}" for k, v, s in zip(HOST_TERMS, c, e)), f" rivals {k:.2f}+-{ek:.2f}")
    C = A[(A.half == "choose") & ~(A.named_ra.notna() & A.p_host.isna())].assign(named=lambda d: d.named_ra.notna())
    C["w"] = 1 / C.groupby(["case", "truth"]).case.transform("size")
    T = pd.concat([C, G[G.field != HELD_OUT]], ignore_index=True)
    for name, terms, D in (("none", NONE_TERMS, T[T.named]), ("no_host", EMPTY_TERMS, T[~T.named])):
        c, e = logistic(terms_frame(D)[terms], (D.truth == "unseen").astype(float), offset=D.off, w=D.w)
        model[name] = {k: round(float(v), 3) for k, v in zip(terms, c)}
        print(f"{name} ({(D.truth == 'unseen').sum()} hidden, {(D.truth != 'unseen').sum()} seen):", "  ".join(f"{k} {v:+.2f}+-{s:.2f}" for k, v, s in zip(terms, c, e)))
    print("MODEL =", json.dumps(model))
    (out / f"model_{rules_name}.json").write_text(json.dumps(model, indent=1))
    reliability(A, model)
    deep_reliability(G[G.field == HELD_OUT], model)
    if pairs:
        B = B[B.half == "quote"]
        print("\npairs, quote half: p_host against right by the light share of the other galaxies")
        print(cells(B, np.array([H.probability(e, model)[0] for e in evidence(B)]), ["version", "same", "zmode", "others"]).to_string())


def evidence(D):
    """The evidence dicts of a table of decisions, from its columns f_*."""
    return [{k[2:]: v for k, v in r.items() if k.startswith("f_")} for r in D.to_dict("records")]


def deep_reliability(G, model):
    """p_host and p_none in the held-out deep field, each hidden host counted as often as it occurs there."""
    G = G[G["mode"] != "none"]
    P = np.array([H.probability(e, model) for e in evidence(G)])
    for s in [*G.survey.unique(), None]:
        m = (G.survey == s).to_numpy() if s else np.ones(len(G), bool)
        n = m & G.named.to_numpy(bool)
        print(f"\n{HELD_OUT}, {s or 'all surveys'}: p_host of answers naming a galaxy, then p_none of all")
        print(pd.concat([_rel(P[n, 0], G.right[n]), _rel(P[m, 1], ~G.seen[m])], axis=1).to_string())


def reliability(A, model, half="quote"):
    """Predicted against observed on the half not used for the fit; hidden-host cases weighted so that their share is the prior."""
    q, named = A.half == half, A.named_ra.notna()
    D = A[q & named & A.p_host.notna()]
    ev = evidence(D)
    for e, zg in zip(ev, _given_z(D)):
        e["z"] = zg
    P = np.array([H.probability(e, model) for e in ev])
    ph_cat = P[:, 0] / (1 - P[:, 1])
    m = (D.truth == "catalogued").to_numpy()
    print(f"\nP(right | host catalogued), {half} half, catalogued cases ({m.sum()}):")
    print(_rel(ph_cat[m], D.right[m]).to_string())
    print(f"\np_host, {half} half, every answer naming a galaxy; hidden-host cases weighted to the prior share:")
    print(_rel(P[:, 0], D.right, D.w).to_string())
    print(f"\np_none, {half} half, same:")
    print(_rel(P[:, 1], D.truth != "catalogued", D.w).to_string())
    E = A[q & ~named]
    pe = [H.probability({"z": zg, "depth_r": dp, "empty": True}, model)[1] for zg, dp in zip(_given_z(E), E.get("f_depth_r", pd.Series(np.nan, index=E.index)))]
    print(f"\np_none when no galaxy is named, {half} half, same weights ({len(E)}):")
    print(_rel(pe, E.truth != "catalogued", E.w).to_string())


def _rel(p, y, w=None, edges=(0, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0)):
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    b = np.digitize(p, edges[1:-1])
    rows = []
    for k in range(len(edges) - 1):
        m = b == k
        if m.any():
            n_eff = w[m].sum() ** 2 / (w[m] ** 2).sum()
            obs = np.average(y[m], weights=w[m])
            rows.append(dict(p_range=f"{edges[k]:.2f}-{edges[k + 1]:.2f}", n=int(m.sum()), n_eff=round(n_eff, 1), predicted=round(np.average(p[m], weights=w[m]), 3),
                             observed=round(obs, 3), err=round(np.sqrt(max(obs * (1 - obs), 1e-4) / n_eff), 3)))
    return pd.DataFrame(rows)


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    p, z = k / n, 1.0
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def table(D, by):
    g = D.groupby(by, observed=True)
    t = pd.DataFrame({"n": g.size(), "right": g.right.mean(), "firm": g.apply(lambda x: (x.klass == "firm").mean()),
                      "right_if_firm": g.apply(lambda x: x[x.klass == "firm"].right.mean()), "wrong_firm": g.apply(lambda x: ((x.klass == "firm") & ~x.right).mean()),
                      "no_host": g.apply(lambda x: (x.klass == "no_host").mean()), "mean_p_host": g.p_host.mean()})
    return t.round(3)


def stage_report(out, rules_name, half="quote"):
    D = pd.read_csv(out / f"decisions_{rules_name}.csv", low_memory=False)
    D = D[D.version != "error"]
    if half != "all":
        D = D[D.half == half]
    print(f"rules {rules_name}, half {half}: {D.case.nunique()} positions, {len(D)} decisions")
    F = D[D.truth_flag.fillna("") != ""]
    print("hosts set apart (not in the tables below):", F.drop_duplicates("case").truth_flag.value_counts().to_dict())
    print(table(F[F.version != "unseen"], ["truth_flag"]).to_string())
    D = D[D.truth_flag.fillna("") == ""]
    print(table(D, ["version", "zmode"]).to_string())
    C = D[D.truth == "catalogued"].copy()
    C["zbin"] = pd.cut(C.z, [0, 0.01, 0.03, 0.06, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])
    C["mbin"] = pd.cut(C.logm, [0, 8.5, 9.5, 10, 10.5, 11, 13])
    C["xbin"] = pd.cut(C.x_true, [0, 0.5, 1, 2, 3, 5, 100])
    for by in ("src", "klass", "zbin", "mbin", "xbin"):
        print(table(C, [by]).to_string())
    U = D[D.truth == "unseen"]
    print("unseen hosts: right = no host named")
    print(table(U, ["version", "klass"]).to_string())
    A = load_fit_sample(out, rules_name)
    A = A[A.half == half] if half != "all" else A
    N, E = A[A.named_ra.notna()], A[A.named_ra.isna()]
    print(f"\np_host as find_host gives it, {half} half, answers naming a galaxy; hidden-host cases weighted to the prior share:")
    print(_rel(N.p_host, N.right, N.w).to_string())
    print("p_none, same:")
    print(_rel(N.p_none, N.truth != "catalogued", N.w).to_string())
    print("p_none of answers naming no galaxy, same weights:")
    print(_rel(E.p_none, E.truth != "catalogued", E.w).to_string())
    print("class against right, same weights:", {k: (len(g), round(np.average(g.right, weights=g.w), 3)) for k, g in A.groupby("klass")})


if __name__ == "__main__":
    stage = sys.argv[1]
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "planted_hosts")
    out.mkdir(parents=True, exist_ok=True)
    if stage == "sample":
        stage_sample(out)
    elif stage == "fetch":
        stage_fetch(out, int(sys.argv[3]) if len(sys.argv) > 3 else 4, reverse=len(sys.argv) > 4 and sys.argv[4] == "reverse")
    elif stage == "score":
        stage_score(out, sys.argv[3] if len(sys.argv) > 3 else "NEARBY")
    elif stage == "pairs":
        stage_pairs(out, sys.argv[3] if len(sys.argv) > 3 else "NEARBY", int(sys.argv[4]) if len(sys.argv) > 4 else 4, float(sys.argv[5]) if len(sys.argv) > 5 else 1.0)
    elif stage == "fit":
        stage_fit(out, sys.argv[3] if len(sys.argv) > 3 else "NEARBY", sys.argv[4:])
    elif stage == "report":
        stage_report(out, sys.argv[3] if len(sys.argv) > 3 else "NEARBY", sys.argv[4] if len(sys.argv) > 4 else "quote")

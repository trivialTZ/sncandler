"""SYNTHETIC supernova positions planted in REAL deep-field galaxies: does the host decision hold at the depth of Rubin and Roman?

Galaxies: 3D-HST (Skelton et al. 2014, VizieR J/ApJS/214/24: positions, redshifts, masses, F606W and F160W light) with the Sersic
fits of van der Wel et al. 2012 (J/ApJS/203/24) in COSMOS, GOODS-S and UDS; 6 requests to VizieR, cached.  A galaxy without a good
fit gets a typical size for its magnitude.  Redshifts are spectroscopic where known, else photometric.
Survey: galaxies closer than `blend` arcsec become one source, the rest is cut at `depth`; sizes, redshifts and neighbours' light
get errors.  Photometric redshifts scatter by 0.04 (1 + z) with 7 % outliers.  Half of the galaxies brighter than r = 23.5 have a spectrum.
Host: drawn in five redshift bins with the rate A M + B SFR (Sullivan et al. 2006; SFR on the main sequence of Speagle et al. 2014).
Position: the galaxy's light, as in validate_hosts_planted.py.
Redshift of the supernova: 'spec' (error .001), 'photo' (error .08), 'none', and 'none_zu' (none, with Rules.z_unknown set to the bins).
right: the named source is the one that holds the host.  A host below the depth, or lost in a brighter one, makes 'seen' False.
What this does not test: shredded large galaxies, real deblenders, artefacts, stars, and hosts fainter than 3D-HST.

Usage: python tests/validate_hosts_deep.py SURVEY [N=400] [SEED=1] [OUT.csv]       SURVEY: lsst10, lsst1, legacy or roman; N per redshift bin
OUT.csv also holds the evidence of every decision (columns f_*), from which 'validate_hosts_planted.py fit' fits p_none.
"""
import dataclasses
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sncandler import hosts as H, query as Q, sky
from validate_hosts_planted import A_RATE, B_RATE, plant, sfms

FIELDS = {"COSMOS": (150.12, 2.33, 840.0), "GOODS-S": (53.12, -27.80, 720.0), "UDS": (34.37, -5.20, 900.0)}
# band of the galaxy table, 5 sigma depth for a small galaxy, separation below which two galaxies are one source, radius below which one is a point
SURVEYS = {"lsst10": ("r", 26.6, 0.7, 0.12), "lsst1": ("r", 25.4, 0.8, 0.15), "legacy": ("r", 23.5, 1.2, 0.25), "roman": ("H", 26.2, 0.2, 0.03)}
ZBINS = [(0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.5)]
DEEP = dataclasses.replace(H.NEARBY, z_unknown=tuple(np.mean(b) for b in ZBINS))


def galaxies(ra, dec, radius):
    a = Q.vizier("J/ApJS/214/24/3dhstall", ra, dec, radius, ("ID", "Field", "RAJ2000", "DEJ2000", "zsp", "zpk", "F606W", "F814W", "F125W", "F160W", "S/G", "Use", "N160",
                 "logM", "SFR", "logSFR", "lSFR", "Av"), row_limit=80000)
    b = Q.vizier("J/ApJS/203/24/table2", ra, dec, radius, ("Fld", "F", "ID", "RAJ2000", "DEJ2000", "Q", "mag", "r", "n", "q", "PA", "S/N"), row_limit=80000, where=(("F", "H"),))
    a, b = (t.assign(**{c: pd.to_numeric(t[c], errors="coerce") for c in t.columns.difference(["Field", "Fld", "F"])}) for t in (a, b))
    a = a[(a["S/G"] != 1) & (a.Use == 1) & a.zpk.gt(0.01) & a.logM.between(5, 12.5) & a.F160W.gt(0) & a.F606W.notna()].reset_index(drop=True)
    d, j = cKDTree(sky.unit_vectors(b.ra, b.dec)).query(sky.unit_vectors(a.ra, a.dec))
    g = b.iloc[j].reset_index(drop=True)
    ok = (sky.chord_to_arcsec(d) < 0.3) & ((g.Q <= 1) & g.r.between(0.001, 10) & g.n.gt(0) & g.q.gt(0)).to_numpy()
    rng = np.random.default_rng(1)
    mag = 25 - 2.5 * np.log10(a.F160W)
    typical = 10 ** (np.interp(mag, [18, 20, 22, 24, 26], [0.1, -0.1, -0.3, -0.5, -0.65]) + rng.normal(0, 0.15, len(a)))
    return pd.DataFrame(dict(ra=a.ra, dec=a.dec, z=a.zsp.where(a.zsp > 0.005, a.zpk), logM=a.logM, H=mag, r=(25 - 2.5 * np.log10(a.F606W.where(a.F606W > 0))).fillna(99.0),
                             re=np.where(ok, g.r, typical), n=np.where(ok, g.n.clip(0.5, 6), 1.0), q=np.where(ok, g.q.clip(0.1, 1), rng.uniform(0.3, 1, len(a))),
                             pa=np.radians(np.where(ok, g.PA, rng.uniform(0, 180, len(a))))))


def observe(a, survey, rng):
    """The galaxies with `owner` (the source that holds each) and `seen`, the survey's table in the common schema, and its spectra."""
    band, depth, blend, point = SURVEYS[survey]
    m, x = a[band].to_numpy(float), sky.unit_vectors(a.ra, a.dec)
    f, owner, near = 10 ** (0.4 * (31.4 - m)), np.arange(len(a)), cKDTree(x)
    for i in np.argsort(m):
        if owner[i] == i and m[i] < 28:
            for j in near.query_ball_point(x[i], sky.chord(blend)):
                if j != i and owner[j] == j and m[j] >= m[i]:
                    owner[j], f[i] = i, f[i] + f[j]
    listed = (owner == np.arange(len(a))) & (31.4 - 2.5 * np.log10(f) < depth)
    a = a.assign(owner=owner, seen=listed[owner])
    c, fc = a[listed], f[listed]
    size = c.re * 10 ** rng.normal(0, np.hypot(0.05, np.minimum(fc.min() / fc / 5, 0.2) * (1 + 0.2 / c.re)))
    zp = c.z + rng.normal(0, 0.04, len(c)) * (1 + c.z)
    zp = np.where(rng.random(len(c)) < 0.07, rng.uniform(0.05, 3, len(c)), zp).clip(0.02)
    xc, r = x[listed], np.maximum(size.to_numpy(float), 0.35)
    light = [sum(fc[j] / fc[i] * np.exp(-sky.chord_to_arcsec(np.linalg.norm(xc[i] - xc[j])) ** 2 / 2.4 / (r[i] ** 2 + r[j] ** 2)) for j in js if j != i)
             for i, js in enumerate(cKDTree(xc).query_ball_point(xc, sky.chord(4.0)))]
    t = pd.DataFrame(dict(ra=c.ra, dec=c.dec, a_arcsec=size, q=c.q, pa_deg=np.degrees(c.pa), sersic=c.n, flux=fc, point=size < point, blend=light,
                          zphot=zp, zphot_lo=zp - 0.08 * (1 + zp), zphot_hi=zp + 0.08 * (1 + zp), source_id=c.index))
    s = c[(c.r < 23.5) & (rng.random(len(c)) < 0.5)]
    return a, H.candidates_from_profiles(t, 31.4, catalog=survey, depth_r=depth), H.SpecZ(pd.DataFrame(dict(ra=s.ra, dec=s.dec, z=s.z, src="DESI", rank=0)))


def decide_all(t, cands, spec, rules):
    """hosts.decide_many with the evidence of each decision in columns f_*."""
    kept, row = [], H.HostDecision.row

    def keep(self):
        kept.append({f"f_{k}": v for k, v in self.evidence.items() if k != "z_unknown"})
        return row(self)
    H.HostDecision.row = keep
    try:
        d = H.decide_many(t, cands, spec, rules=rules)
    finally:
        H.HostDecision.row = row
    return d, pd.DataFrame(kept, index=d.index)


def run(survey, n=400, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    F = [observe(galaxies(*v), survey, rng) for v in FIELDS.values()]
    for lo, hi in ZBINS:
        P = pd.concat([a[a.z.between(lo, hi)].assign(field=k, row=lambda d: d.index) for k, (a, _, _) in enumerate(F)], ignore_index=True)
        w = A_RATE * 10 ** P.logM + B_RATE * 10 ** sfms(P.logM, P.z)
        S = P.iloc[rng.choice(len(P), n, p=w / w.sum())].reset_index(drop=True)
        S["ra_sn"], S["dec_sn"] = np.transpose([plant(g.re, g.q, g.pa, g.n, g.ra, g.dec, rng) for g in S.itertuples()])
        for mode, err in (("spec", 0.001), ("photo", 0.08), ("none", np.nan), ("none_zu", np.nan)):
            z = np.maximum(S.z + rng.normal(0, err, n), 0.02) if np.isfinite(err) else np.full(n, np.nan)
            for k, (a, c, spec) in enumerate(F):
                s = S[S.field == k]
                t = pd.DataFrame(dict(ra=s.ra_sn, dec=s.dec_sn, z=z[s.index], z_err=err))
                d, ev = decide_all(t, c, spec, DEEP if mode == "none_zu" else H.NEARBY)
                own = a.loc[s.owner]
                right = s.seen.to_numpy() & (sky.separation(d.host_ra.astype(float), d.host_dec.astype(float), own.ra, own.dec) < 0.05)
                out.append(pd.DataFrame(dict(survey=survey, field=list(FIELDS)[k], mode=mode, zbin=f"{lo}-{hi}", z=s.z, logM=s.logM, seen=s.seen, right=right,
                                             named=d.host_ra.notna(), klass=d.host_class, p_host=d.p_host, p_none=d.p_none,
                                             sep_true=sky.separation(s.ra_sn, s.dec_sn, s.ra, s.dec), re=s.re)).join(ev))
    return pd.concat(out, ignore_index=True)


def report(D):
    D = D.assign(firm=D.klass == "firm", wrong_firm=(D.klass == "firm") & ~D.right, hidden=~D.seen)
    print(D.groupby(["mode", "zbin"]).agg(n=("right", "size"), hidden=("hidden", "mean"), p_none=("p_none", "mean"), right=("right", "mean"), firm=("firm", "mean"),
                                         wrong_firm=("wrong_firm", "sum")).round(3).to_string())
    D = D[D.named & D.p_host.notna()]
    print(D.groupby(["mode", pd.cut(D.p_host, [0, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 1])], observed=True).agg(n=("right", "size"), predicted=("p_host", "mean"),
                                                                                                    observed=("right", "mean")).round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    D = run(sys.argv[1], *(int(v) for v in sys.argv[2:4]))
    if len(sys.argv) > 4:
        D.to_csv(sys.argv[4], index=False)
    report(D)

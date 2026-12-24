"""A second generator of SYNTHETIC samples for popfit, which shares no code with it: Rubin-like samples with everything that is not known.

python tests/validate_second_world.py run WORLD FIT SEED N OUTDIR [--jobs 1]
python tests/validate_second_world.py summary OUTDIR [--what gamma r]

Two surveys of different depth with a limit in an observed band (70 % to z about 0.8, 30 % to 1.6), hosts with one broad mass function, class limit log M = 10,
supernovae in light hosts 0.04 mag fainter with a dust cost 0.8 higher.  Worlds:
  exact       redshifts, types and errors known
  control     photometric redshifts (0.02 and 0.04 (1 + z) in the two classes), other types, errors 1.15 times too small in one survey;
              the host mass does NOT follow the redshift error
  coupled     the same, and the host mass is computed at the photometric redshift
  all         non-Gaussian redshift errors with catastrophic ones and some spectra, three other kinds and a classifier with a prior of its own, a mass
              function that evolves, hosts that must be seen, mass errors of 0.1 to 0.4 dex, light-curve errors that follow the supernova's own flux,
              two-peaked x1 that follows the mass, dust that changes smoothly with mass
  ..._null    no grey step and no difference of the dust cost
  all_trend   the step shrinks by 0.04 mag per unit redshift
Fits:
  plain       popfit.fit as for exact data, the redshift error only as a distance error
  redshift    redshift_alternatives, the host class from the measured mass
  joint       photoz_alternatives: the mass and the mass function at every redshift
  joint_z     the same with a step that may change with redshift (host_basis=("with_z", 0.45))
All but plain also fit other types (p_ia), a scale of the errors and five redshift bins of the distance scale.  No real data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncandler import popfit as P

LAM = np.array([3000., 3500, 4290, 4690, 5170, 5770, 6520, 8000, 10000])        # rest wavelength, A
KTAB = np.array([1.5, 0.9, 0.03, -0.36, -0.81, -1.26, -1.68, -2.1, -2.5])        # d(m_band - mB)/dc
D0TAB = np.array([0.9, 0.45, -0.05, 0.09, 0.12, 0.11, 0.33, 0.75, 1.1])          # m_band - mB without the 2.5 log(1 + z) term
SURVEYS = {"wide": dict(lam=7500., m_lim=23.2, zmax=1.2, host_lim=24.5, sm=(0.10, 0.25), share=0.7, factor=1.15),
           "deep": dict(lam=10600., m_lim=24.6, zmax=2.0, host_lim=26.0, sm=(0.08, 0.12), share=0.3, factor=1.0)}
WIDTH, RATE, LENS = 0.25, (0.05, 0.18), 0.055           # of the limit; other types per type Ia in heavy and light hosts; distance scatter x z
TRUTH = dict(M=-19.30, alpha=0.15, beta=2.3, gamma=0.04, R0=3.1, r=0.8, sigma_int=0.10)
CLEAN = dict(photoz=False, contam=False, wrong=False)
REAL = dict(tails=True, kinds=True, host=True, flux=True, two=True)
WORLDS = {"exact": CLEAN, "control": {}, "coupled": dict(coupled=True), "all": REAL, "all_trend": {**REAL, "slope": -0.04}}
WORLDS |= {k + "_null": {**v, "null": True} for k, v in WORLDS.items() if k != "all_trend"}
OFF = dict(photoz=True, contam=True, wrong=True, coupled=False, tails=False, kinds=False, host=False, flux=False, two=False, null=False, slope=0.0)
ZG = np.linspace(0, 2.5, 5001)


class Cosmology:
    """Flat LCDM, own integration."""

    def __init__(self, om=0.315, h0=70.0):
        self.zg = np.linspace(0, 6, 60001)
        ez = np.sqrt(om * (1 + self.zg) ** 3 + 1 - om)
        self.dc = np.concatenate([[0.0], np.cumsum(0.5 * (1 / ez[1:] + 1 / ez[:-1]) * np.diff(self.zg))]) * 299792.458 / h0
        self.ddc = np.gradient(self.dc, self.zg)

    def mu(self, z, *_):
        z = np.asarray(z, float)
        return 5 * np.log10(np.maximum((1 + z) * np.interp(z, self.zg, self.dc), 1e-12)) + 25

    def volume(self, z):
        return np.interp(z, self.zg, self.dc) ** 2 * np.interp(z, self.zg, self.ddc)


COS = Cosmology()


def band(z, lam):
    """m_band - mB at colour 0, and its change with colour."""
    rest = lam / (1 + z)
    return np.interp(rest, LAM, D0TAB) - 2.5 * np.log10(1 + z), np.interp(rest, LAM, KTAB)


def slopes(lam):
    """d(mB, x1, c)/dz of a fit at fixed photometry, on ZG: what a user would tabulate from salt_z_response."""
    D, K = band(ZG, lam)
    jc = -1.3 - 0.5 * np.sin(2 * np.pi * ZG / 0.6)
    return np.column_stack([-np.gradient(D, ZG) - K * jc, -2 + 4 * np.cos(2 * np.pi * (ZG - 0.1) / 0.3), jc])


def moved(lam, j, z_to, z_from):
    f = slopes(lam)[:, j]
    s = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(ZG))])
    return np.interp(z_to, ZG, s) - np.interp(z_from, ZG, s)


def world(n, seed, **flags):
    f, rng, out = {**OFF, **flags}, np.random.default_rng(seed), []
    for name, sv in SURVEYS.items():
        need, got = int(round(n * sv["share"])), []
        while sum(len(q["z"]) for q in got) < need:
            got.append(_batch(rng, sv, f, 6 * need))
        out.append({k: np.concatenate([g[k] for g in got])[:need] for k in got[0]} | dict(survey=np.full(need, name)))
    return {k: np.concatenate([q[k] for q in out]) for k in out[0]} | dict(flags=f)


def _batch(rng, sv, f, m):
    T = {**TRUTH, **(dict(gamma=0.0, r=0.0) if f["null"] else {})}
    zg = np.linspace(0.03, sv["zmax"], 4000)
    # this rate times the photo-z law, as a function of the true z, is the comoving volume times (1 + z)^0.5 in every world
    w = COS.volume(zg) * (1 + zg) ** (0.5 if not f["photoz"] else 1.5 if f["tails"] else -0.5)
    z = np.interp(rng.random(m), np.cumsum(w) / w.sum(), zg)
    mu = COS.mu(z)
    logm = 11.1 - rng.gamma(3.0, 0.32, m) + rng.normal(0, 0.2, m) - (0.3 * (z - 0.4) if f["host"] else 0.0)
    low = (logm < 10).astype(float)
    m_host = mu - 19.5 - 2.2 * (logm - 10) + rng.normal(0, 0.4, m)
    keep = rng.random(m) < ndtr((sv["host_lim"] - m_host) / 0.4) if f["host"] else np.ones(m, bool)
    if not f["contam"]:
        rate = np.zeros((3, m))
    elif f["kinds"]:                                              # stripped, hydrogen-rich, and faint fast type Ia
        rate = np.array([0.12 * expit((10.3 - logm) / 0.5), 0.3 * expit((10.3 - logm) / 0.5), 0.04 * expit((logm - 10.3) / 0.4)])
    else:
        rate = np.array([np.where(low > 0, RATE[1], RATE[0]), 0 * z, 0 * z])
    p = np.concatenate([np.ones((1, m)), rate]) / (1 + rate.sum(0))
    kind = (rng.random(m)[None] > np.cumsum(p, 0)).sum(0)
    if f["two"]:
        old = rng.random(m) < 0.1 + 0.7 * expit((logm - 10) / 0.5)
        x = np.where(old, rng.normal(-1.2, 0.7, m), rng.normal(0.4, 0.6, m))
        tau = 0.10 * np.exp(0.25 * np.clip(10 - logm, -1.5, 1.5))
    else:
        x, tau = rng.normal(-0.4 + 0.6 * low, 0.9), np.where(low > 0, 0.11, 0.09)
    u, E = rng.normal(-0.06, 0.045, m), tau * rng.exponential(1.0, m)
    res = (T["gamma"] + f["slope"] * (z - 0.45)) * low - T["alpha"] * x + T["beta"] * u + (T["R0"] + T["r"] * low) * E + rng.normal(0, T["sigma_int"], m)
    c = u + E
    for k, (dm, s_m, mx, sx, mc, sc, rho) in enumerate([(1.0, 0.7, -0.5, 1.6, 0.20, 0.18, 0.5), (1.9, 0.9, 0.8, 2.0, 0.05, 0.20, 0.3), (0.6, 0.4, -2.3, 0.4, 0.25, 0.12, 0.6)], 1):
        j = kind == k
        q = rng.normal(size=(3, j.sum()))
        res[j], x[j], c[j] = dm + s_m * q[0], mx + sx * q[1], mc + sc * (rho * q[0] + np.sqrt(1 - rho ** 2) * q[2])
    mb = T["M"] + mu + res + rng.normal(0, 1, m) * LENS * z
    D, K = band(z, sv["lam"])
    s = 0.1 * 10 ** (0.4 * ((mb + D + K * c if f["flux"] else mu + T["M"] + D) - sv["m_lim"]))
    sig = np.array([np.hypot(0.02, 0.3 * s), np.hypot(0.1, 6 * s), np.hypot(0.015, 0.35 * s)])
    cov = sig.T[:, :, None] * sig.T[:, None, :] * np.array([[1, 0.2, 0.5], [0.2, 1, 0.1], [0.5, 0.1, 1]])
    y = np.array([mb, x, c]) + np.einsum("mjk,km->jm", np.linalg.cholesky(cov), rng.normal(size=(3, m)))
    sm, mass_noise, spec, zf = np.full(m, 0.05), rng.normal(size=m), np.ones(m, bool), z.copy()
    if f["photoz"]:
        follows = f["host"] or f["coupled"]                       # the scatter of the photo-z is that of the true class; in control that of the class as measured
        s0 = np.where(low > 0 if follows else logm + mass_noise * sm < 10, 0.04, 0.02)
        if f["tails"]:
            zf = z + s0 * (1 + z) * rng.standard_t(4, m) / np.sqrt(2.0)
            zf = np.where(rng.random(m) < np.where(low > 0, 0.08, 0.03), rng.uniform(0.03, sv["zmax"], m), zf)
            spec = (m_host < 21.5) & (rng.random(m) < 0.3)
            zf = np.where(spec, z, zf)
        else:
            e, spec = s0 * rng.normal(size=m), np.zeros(m, bool)
            zf = (z + e) / (1 - e)
        keep &= (zf > 0.02) & (zf < 2.4)
        zf = np.clip(zf, 0.02, 2.4)
    Df, Kf = band(zf, sv["lam"])
    cf, xf = y[2] + moved(sv["lam"], 2, zf, z), y[1] + moved(sv["lam"], 1, zf, z)
    mf = y[0] + D - Df + K * y[2] - Kf * cf if f["flux"] else y[0] + moved(sv["lam"], 0, zf, z)        # the first: the flux in the detection band stays
    keep &= (mf + Df + Kf * cf + WIDTH * rng.normal(size=m) < sv["m_lim"]) & (np.abs(cf) < 0.3) & (np.abs(xf) < 3)
    if f["host"]:
        sm = sv["sm"][0] + sv["sm"][1] * zf
    logm_obs = logm + mass_noise * sm + (0.4 * (COS.mu(zf) - mu) if f["host"] or f["coupled"] else 0.0)
    ratio = 3.0 * rng.normal(np.where(kind == 0, 1.5, np.where(kind == 3, 0.0, -1.5)), 1.0)               # ln of the ratio a classifier finds; it does not know mB, x1, c
    light = ndtr((10 - logm_obs) / sm)
    share = light / (1 + RATE[1]) + (1 - light) / (1 + RATE[0])
    prior = 0.9 if f["kinds"] else share if f["contam"] else np.full(m, 1 - 1e-12)
    o = dict(z=z, z_fit=zf, spec=spec, mB=mf, x1=xf, c=cf, cov=cov / (sv["factor"] if f["wrong"] else 1.0) ** 2, logm=logm_obs, logm_err=sm, p_low=light,
             other=kind, p_ia=expit(np.log(prior / (1 - prior)) + ratio), m_lim=sv["m_lim"] - Df, k_c=Kf)
    return {k: v[keep] for k, v in o.items()}


def alternatives(s, joint):
    """One set per survey, because the light-curve response is that of its bands."""
    f, out, zf = s["flags"], None, s["z_fit"]
    follows = f["host"] or f["coupled"]
    for u, sv in SURVEYS.items():
        k = np.flatnonzero(s["survey"] == u)
        both = np.where(s["spec"][k], 0.0, 1.0)[:, None] * np.array([0.02, 0.04]) * (1 + zf[k, None])                # heavy, light
        o = dict(n=13 if f["tails"] else 9, prior="volume", outlier=(0.05, 0.15) if f["tails"] else None, cosmo=COS)
        d = (ZG, slopes(sv["lam"]))
        a = P.photoz_alternatives(zf[k], both, s["logm"][k], s["logm_err"][k], d, **o) if joint else P.redshift_alternatives(
            zf[k], np.where(s["logm"][k] < 10, both[:, 1], both[:, 0]), d, **o)
        if out is None:
            out = {q: np.full((len(zf), *v.shape[1:]), np.nan) for q, v in a.items()}
        for q, v in a.items():
            out[q][k] = v
    assert follows or not joint, "in this world the measured mass does not follow the redshift: use the fit called redshift"
    return out


def fit(s, how, n_jobs=1):
    f, zf = s["flags"], s["z_fit"]
    sel = {u: dict(m_lim=s["m_lim"][s["survey"] == u], width=WIDTH, k_c=s["k_c"][s["survey"] == u], c_window=(-0.3, 0.3), x1_window=(-3, 3)) for u in SURVEYS}
    d = dict(mB=s["mB"], x1=s["x1"], c=s["c"], cov=s["cov"], groups=s["survey"], selection=sel, n_jobs=n_jobs)
    if how == "plain":
        dmu = (COS.mu(zf + 1e-4) - COS.mu(zf - 1e-4)) / 2e-4 * np.where(s["spec"], 0.0, np.where(s["logm"] < 10, 0.04, 0.02) * (1 + zf))
        return P.fit(**d, mu=COS.mu(zf), sigma_mu=np.hypot(LENS * zf, dmu), p_low=s["p_low"])
    alt = alternatives(s, how.startswith("joint"))
    T, names = P.distance_templates(alt["z"], 5)
    d |= dict(alt=alt, templates=T, template_names=names, fit_errors="all", sigma_mu=LENS * zf)
    if f["contam"]:
        d |= dict(p_ia=s["p_ia"], other=dict(calibrate=f["kinds"], prior="before"))
    if how == "redshift":
        d["p_low"] = s["p_low"]
    if how == "joint_z":
        d |= dict(host_basis=("with_z", 0.45), fixed={"gamma[z]": 0.0})
    return P.fit(**d)


def true_value(name, flags):
    b = name.split("[")[0]
    if name.endswith("[h z]"):
        return flags["slope"] if b == "gamma" else 0.0
    if name.endswith("[z]"):
        return None if b == "gamma" else 0.0                      # gamma[z] is held at 0 in the fit
    if b in ("gamma", "r"):
        return 0.0 if flags["null"] else TRUTH[b]
    if b == "err_scale":
        return SURVEYS[name.split("[")[1][:-1]]["factor"] if flags["wrong"] else 1.0
    return TRUTH.get(b) if "[" not in name else None


def summary(outdir, what):
    rows = {}
    for p in sorted(Path(outdir).glob("*.json")):
        o = json.loads(p.read_text())
        rows.setdefault((o["world"], o["fit"], o["n"]), []).append(o)
    print("SYNTHETIC.  fit minus truth +- error of the mean | scatter, quoted error | share of samples inside 1.96 errors | converged of all | minutes")
    for (w, how, n), R in rows.items():
        good = [o for o in R if o["converged"]]
        for q in good[0]["params"] if good else ():
            t = true_value(q, {**OFF, **WORLDS[w]})
            if q.split("[")[0] not in what or t is None:
                continue
            v, e = (np.array([o[k][q] for o in good], float) for k in ("params", "err"))
            v = v - t
            print(f"{w:13s} {how:9s} {n:7d} {q:15s} {v.mean():+.4f} +- {v.std(ddof=1) / len(v) ** 0.5 if len(v) > 1 else np.nan:.4f} | {v.std(ddof=1) if len(v) > 1 else np.nan:.4f} {np.median(e):.4f} "
                  f"| {np.mean(np.abs(v) < 1.96 * e):.2f} | {len(good)} of {len(R)} | {np.median([o['seconds'] for o in R]) / 60:.0f}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("do", choices=("run", "summary"))
    a.add_argument("rest", nargs="+")
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--what", nargs="+", default=["gamma", "r"])
    o = a.parse_args()
    if o.do == "summary":
        return summary(o.rest[0], o.what)
    w, how, seed, n, out = o.rest[0], o.rest[1], int(o.rest[2]), int(o.rest[3]), Path(o.rest[4])
    s, t0 = world(n, 1000 + seed, **WORLDS[w]), time.time()
    r = fit(s, how, o.jobs)
    res = dict(world=w, fit=how, seed=seed, n=n, seconds=time.time() - t0, converged=bool(r["converged"]), nll=float(r["nll"]), notes=r["notes"], params={k: float(v) for k, v in r["params"].items()},
               err={k: float(v) for k, v in r["err"].items()}, other_share=float(r["other_share"]) if "other_share" in r else None, other_true=float((s["other"] > 0).mean()))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{w}_{how}_{n}_{seed:03d}.json").write_text(json.dumps(res))
    print(w, how, seed, n, f"{res['seconds']:.0f} s", res["converged"], {k: round(v, 4) for k, v in res["params"].items() if k.split("[")[0] in ("gamma", "r")}, *r["notes"], sep="\n  ", flush=True)


if __name__ == "__main__":
    main()

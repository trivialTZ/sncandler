"""Light curves of Rubin and Roman cadence through lightcurves: are mB, x1, colour and redshift right within their errors?

python tests/validate_rubin_roman.py nights N        SYNTHETIC deep fields with 1, 5 and 20 visits a night: shared, independent and nightly errors
python tests/validate_rubin_roman.py redshift N      SYNTHETIC LSST and Roman curves at a photometric redshift: salt_z_response against refits and fit_salt_photoz
python tests/validate_rubin_roman.py template N      SYNTHETIC supernova light in the reference image: template_light
python tests/validate_rubin_roman.py faint N         SYNTHETIC curves without a point above 5 sigma, and noise alone
python tests/validate_rubin_roman.py snana HEAD.FITS.gz N     public SIMULATIONS in SNANA format (ELAsTiCC2; OpenUniverse2024 ROMAN+LSST, whose true
                                                     magnitudes get noise here)
N curves per case; --part I/K does every K-th from I (for an array job); needs the salt extra and the network once, for models and passbands.
The SYNTHETIC curves hold SALT3 itself with one draw of its model error per band and night, one of its colour error per band, and photon noise.
No real data. The numbers in the docstrings of fit_salt, salt_z_response and template_light come from such runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncandler import lightcurves as L

# 5 sigma depth of one visit, AB: LSST deep and wide fields (Table 3 of arXiv:2506.04402), Roman roughly between its wide and deep tier
DEEP = dict(lsstu=23.79, lsstg=25.04, lsstr=24.74, lssti=24.31, lsstz=23.79, lssty=22.80)
WIDE = dict(lsstu=23.20, lsstg=24.47, lsstr=24.12, lssti=23.61, lsstz=23.00, lssty=22.20)
ROMAN = dict(f062=26.4, f087=25.6, f106=25.5, f129=25.4, f158=25.4, f184=25.8)
SNANA_BANDS = dict(ELASTICC2={b: "lsst" + b.lower() for b in "ugrizY"},
                   ROMAN={"R": "f062", "Z": "f087", "Y": "f106", "J": "f129", "H": "f158", "F": "f184"})
PARS = ("mB", "x1", "c")


def curve(rng, z, depth, step, visits=1, model="salt3", first=-15, last=42, floor=0.003, mb_x1_c=None):
    """SYNTHETIC flux table and its truth, for a supernova drawn at random or with the given (mB, x1, c)."""
    import sncosmo
    mb, x1, c = mb_x1_c or (None, rng.normal(0, 1), rng.normal(0, 0.08))
    m = L._salt_model(model, None, z, 0.0, "f99", 3.1)
    m.set(t0=60000.0, x1=x1, c=c)
    if mb is None:
        m.set_source_peakabsmag(-19.3 + rng.normal(0, 0.1) - 0.15 * x1 + 3.1 * c, "bessellb", "ab")
    else:
        m.set(x0=10 ** (-0.4 * (mb - 10.635 + 0.27)))
    out = []
    for b, d in depth.items():
        q = sncosmo.get_bandpass(b)
        if not m.bandoverlap(q):
            continue
        nights = np.arange(first * (1 + z), last * (1 + z), step)
        nights = 60000 + nights + rng.uniform(0, step) + rng.uniform(0, 0.2, len(nights))
        R = sncosmo.Model._bandflux_rcov(m, np.array([q] * len(nights), object), nights)
        shift = 1 + rng.normal() * np.sqrt(R[0, 1]) + rng.normal(size=len(nights)) * np.sqrt(np.clip(np.diag(R) - R[0, 1], 0, 1))
        t = nights[:, None] + np.arange(visits) * 40 / 86400
        f = (m.bandflux(b, t.ravel(), 31.4, "ab").reshape(t.shape) * shift[:, None]).ravel()
        e = np.hypot(10 ** (-0.4 * (d - 31.4)) / 5, floor * np.abs(f))
        out.append(pd.DataFrame(dict(mjd=t.ravel(), band=b, flux=f + rng.normal(size=f.size) * e, flux_err=e, zp=31.4)))
    return pd.concat(out, ignore_index=True), dict(t0=60000.0, z=z, x1=x1, c=c, mB=10.635 - 2.5 * np.log10(m.get("x0")) - 0.27, model=m)


def pulls(r, truth):
    e = np.sqrt(np.diag(r["cov"]))
    return {k: (r[k] - truth[k]) / e[i] for i, k in enumerate(PARS)} | {"err_" + k: e[i] for i, k in enumerate(PARS)}


def nights(i, rng):
    for z in (0.1, 0.3, 0.6, 0.9):
        for visits in (1, 5, 20):
            t, truth = curve(rng, z, DEEP, 3.0, visits)
            for how, x, kw in (("shared", t, {}), ("independent", t, dict(night=0)), ("nightly", L.nightly(t), {})):
                if how == "independent" and visits == 20:
                    continue                                   # 1500 rows in one covariance
                r = L.fit_salt(x, z, 0.0, t0=60000.0, **kw)
                if r["quality"] == "ok":
                    yield dict(case=f"{visits:2d} visits, {how}", z=z, **pulls(r, truth))


def redshift(i, rng):
    for name, depth, step, model, lo, hi in (("LSST deep", DEEP, 5.0, "salt3", 0.2, 0.8), ("LSST wide", WIDE, 12.0, "salt3", 0.1, 0.4), ("Roman", ROMAN, 5.0, "salt3-nir", 0.6, 1.7)):
        for scatter in (0.02, 0.05):
            z = rng.uniform(lo, hi)
            t, truth = curve(rng, z, depth, step, model=model)
            s = scatter * (1 + z)
            guess = max(z + rng.normal() * s, 0.03)
            fixed = L.salt_z_response(t, z, 0.0, dz=0.01 * (1 + z), model=model)
            row = dict(case=f"{name}, z_err {scatter}(1+z)", z=z)
            if fixed["ok"]:
                row |= {f"J_{k}": fixed["dy_dz"][j] for j, k in enumerate(PARS)} | {f"J-refit_{k}": fixed["dy_dz"][j] - fixed["dy_dz_refit"][j] for j, k in enumerate(PARS)}
                row["z_lc"] = (fixed["z_lc"] - z) / fixed["z_lc_err"]
            fast, full = L.salt_z_response(t, guess, 0.0, z_err=s, model=model)["photoz"], L.fit_salt_photoz(t, guess, s, 0.0, model=model)
            if fast and full["converged"]:
                for how, p in (("fast", fast), ("full", full)):
                    e = np.sqrt(np.diag(p["cov_z"]))
                    row |= {f"{how}_{k}": (p[k] - truth[k]) / e[j] for j, k in enumerate(("z", *PARS))}
                row["fast-full_z"] = (fast["z"] - full["z"]) / full["z_err"]
            yield row


def template(i, rng):
    z = 0.1
    for k, name in enumerate(("before", "first light", "rise", "decline")):
        hi = [-100.0, rng.uniform(-19, -8), rng.uniform(-17, 5), rng.uniform(25, 48)][k]
        lo = hi - [50.0, rng.uniform(3, 60), rng.uniform(1, 5), rng.uniform(1, 20)][k]
        t, truth = curve(rng, z, WIDE, 6.0, first=-14, floor=0.01)
        clean, m, y, share = L.fit_salt(t, z, 0.0), truth["model"], t.copy(), 0.0
        for b in t.band.unique():
            when = 60000 + rng.uniform(lo, hi, 20) * (1 + z)
            light, rows = m.bandflux(b, when, 31.4, "ab").mean(), y.band == b
            share = max(share, light / m.bandflux(b, 60000 + np.arange(-10.0, 20), 31.4, "ab").max())
            y.loc[rows, "flux"] -= light
            y.loc[rows, ["template_mjd_min", "template_mjd_mean", "template_mjd_max"]] = when.min(), when.mean(), when.max()
        r = L.fit_salt(y, z, 0.0)
        q = L.template_light(y, r)
        if q["corrected"] and clean["converged"]:
            cut = "none" if share < 1e-4 else "0-1 %" if share < 0.01 else "1-5 %" if share < 0.05 else "5-15 %" if share < 0.15 else "15-40 %" if share < 0.4 else "above 40 %"
            yield dict(case=f"share {cut}", z=z, word="template_light" in r["quality"], found=q["share"], share=share,
                       **{f"moved_{k}": r[k] - clean[k] for k in PARS}, **{f"left_{k}": q["corrected"][k] - clean[k] for k in PARS})


def faint(i, rng):
    z = 0.7
    for weak in (None, 0.35, 0.5, 0.7):
        t, truth = curve(rng, z, {b: DEEP[b] - 1.2 for b in ("lsstr", "lssti", "lsstz")}, 4.0, first=-60, last=120)
        t["flux"] = rng.normal(0, t.flux_err) if weak is None else t.flux + rng.normal(size=len(t)) * t.flux_err * np.sqrt(weak ** -2 - 1)
        t["flux_err"] /= weak or 1
        if (t.flux > 5 * t.flux_err).any():
            continue
        r = L.fit_salt(t, z, 0.0, faint=True)
        good = r["converged"] and not any(w in r["quality"] for w in ("at_bound", "t0_ambiguous"))
        yield dict(case="noise alone" if weak is None else f"noise x {1 / weak:.1f}", z=z, signal=r["start_snr"], fitted=r["converged"], usable=good, off=bool(good and abs(r["t0"] - 60000) > 5 * (1 + z)))


def snana(head, n, part):
    s = L.SnanaFits(head)
    roman, done = "FLUXCAL" not in s.phot, 0
    names = SNANA_BANDS["ROMAN" if roman else "ELASTICC2"]
    for i in range(part[0], len(s), part[1]):
        h = s.header(i)
        z, rng = float(h["SIM_REDSHIFT_HELIO"]), np.random.default_rng([5, i])
        if roman:                                              # true magnitudes: every band each fifth day, with noise
            a, b = int(h["PTROBS_MIN"]) - 1, int(h["PTROBS_MAX"])
            t = pd.DataFrame(dict(mjd=s.phot["MJD"][a:b].astype(float), band=s.phot["BAND"][a:b], mag=s.phot["SIM_MAGOBS"][a:b].astype(float)))
            t = t[t.band.isin(list(names))]
            t = t[np.floor(t.mjd).astype(int) % 5 == t.band.map({b: k % 5 for k, b in enumerate(names)})].assign(band=lambda q: q.band.map(names))
            f = 10 ** (-0.4 * (t.mag.clip(upper=60) - 31.4))
            e = np.hypot(10 ** (-0.4 * (t.band.map(ROMAN) - 31.4)) / 5, 0.003 * f)
            t = t.assign(flux=f + rng.normal(size=len(t)) * e, flux_err=e, zp=31.4).reset_index(drop=True)
        else:
            t = s.lightcurve(i)
            t["band"] = t.band.map(names)
        p, seen = (t.mjd - float(h["SIM_PEAKMJD"])) / (1 + z), t.flux > 5 * t.flux_err
        if z > (2.0 if roman else 0.8) or (seen & p.between(-10, 0)).sum() < 2 or (seen & p.between(0, 40)).sum() < 6 or t.band[seen & p.between(-10, 40)].nunique() < 3:
            continue
        r = L.fit_salt(t, z, float(h["SIM_MWEBV"]), model="salt3-nir")
        if r["quality"] == "ok":
            truth = dict(mB=float(h["SIM_SALT2mB"] + h["SIM_MAGSMEAR_COH"]), x1=float(h["SIM_SALT2x1"]), c=float(h["SIM_SALT2c"]))
            yield dict(case=f"z {np.floor(z / 0.4) * 0.4:.1f}", z=z, **{f"d{k}": r[k] - truth[k] for k in PARS}, **pulls(r, truth))
        done += 1
        if done >= n:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["nights", "redshift", "template", "faint", "snana"])
    p.add_argument("args", nargs="+", help="N, or for snana: HEAD file and N")
    p.add_argument("--part", default="0/1", help="I/K: every K-th curve from I")
    p.add_argument("--output", type=Path, help="write one row per fit to this csv")
    a = p.parse_args()
    part, n = tuple(map(int, a.part.split("/"))), int(a.args[-1])
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if a.mode == "snana":
        rows = list(snana(a.args[0], n, part))
    else:
        run = dict(nights=nights, redshift=redshift, template=template, faint=faint)[a.mode]
        rows = [r for i in range(part[0], n, part[1]) for r in run(i, np.random.default_rng([20261224, len(a.mode), i]))]
    t = pd.DataFrame(rows)
    if a.output:
        t.to_csv(a.output, index=False)
    if not len(t):
        print("no fits")
        return 1
    pd.set_option("display.width", 250, "display.max_columns", 50)
    x = t.drop(columns="z").groupby("case")
    print("curves\n" + x.size().to_string())
    print("\nmean\n" + x.mean().round(3).to_string())
    print("\nrms\n" + x.agg(lambda v: np.sqrt(np.mean(np.square(v.astype(float))))).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

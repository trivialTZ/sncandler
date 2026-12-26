"""The photometric and the spectroscopic route of the package on the same REAL DES supernovae: light-curve fits and host masses.

PYTHONPATH=<package>/src python run_fits.py DATA_DIR OUT_DIR PART PARTS [--ids list.txt] [--what fits,masses]

DATA_DIR holds curves.npz, targets.csv and SALT3.DOVEKIE.  Every PART writes fits_PART.pkl (a list of dicts of plain numbers and arrays) and
masses_PART.pkl.  Per supernova: fit_salt at the spectroscopic redshift, salt_redshift_scan (whose fit is fit_salt at the photometric one),
fit_salt_photoz, each with its time.  masses: log M of the host from griz with hostsed.fit at the spectroscopic redshift and at seven redshifts
around the photometric one."""
import argparse, pickle, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
a = argparse.ArgumentParser(); a.add_argument("data"); a.add_argument("out"); a.add_argument("part", type=int); a.add_argument("parts", type=int)
a.add_argument("--ids"); a.add_argument("--what", default="fits,masses"); a.add_argument("--rest", default="2800,8700"); o = a.parse_args()
import sncosmo, sncandler
from sncandler import lightcurves as L
print(sncandler.__version__, sncandler.__file__, flush=True)
data, out = Path(o.data), Path(o.out); out.mkdir(parents=True, exist_ok=True)
t = pd.read_csv(data / "targets.csv")
if o.ids:
    t = t[t.SNID.isin([int(x) for x in open(o.ids).read().split()])]
t = t.iloc[o.part::o.parts]
C = np.load(data / "curves.npz", allow_pickle=False); at = np.r_[0, np.cumsum(C["n"])]; where = {int(s): i for i, s in enumerate(C["snid"])}
C = {k: C[k] for k in C.files}
for b, y in zip(C["names"], C["trans"]):
    sncosmo.register(sncosmo.Bandpass(C["wave"], y, name="k" + b, trim_level=1e-4), "k" + b, force=True)
name, zp = np.array(["k" + b for b in C["names"]]), 27.5 - C["zpoff"]
model = str(data.resolve() / "SALT3.DOVEKIE")
kw = dict(model=model, rest_wave=tuple(map(float, o.rest.split(",")))) if o.rest != "none" else dict(model=model)
KEEP = ("converged", "quality", "reason", "t0", "t0_err", "mB", "x1", "c", "chi2", "ndof", "chi2_prob", "n", "n_nights", "first_phase", "last_phase", "at_bound", "z", "z_err", "z_other", "z_pull", "bands", "bands_dropped")


def curve(s):
    i = where[int(s)]; k = slice(at[i], at[i + 1]); b = C["band"][k]
    return pd.DataFrame(dict(mjd=C["mjd"][k], band=name[b], flux=C["flux"][k].astype(float), flux_err=C["err"][k].astype(float), zp=zp[b], zpsys="ab"))


def small(r):
    return {k: r[k] for k in KEEP if k in r} | {k: np.asarray(r[k]) for k in ("cov", "cov_z") if r.get(k) is not None}


def timed(f, *x, **y):
    s = time.perf_counter()
    try:
        r = f(*x, **y)
    except Exception as e:                                       # one supernova must not stop the run; it is counted
        r = dict(error=repr(e)[:300], converged=False)
    return r, time.perf_counter() - s


if "fits" in o.what:
    R = []
    for r in t.itertuples():
        q, d = curve(r.SNID), dict(SNID=int(r.SNID))
        g, d["time_spec"] = timed(L.fit_salt, q, r.z_spec, r.MWEBV, **kw); d["spec"] = small(g) | {k: g[k] for k in ("error",) if k in g}
        if np.isfinite(r.z_phot) and np.isfinite(r.z_phot_err):
            g, d["time_scan"] = timed(L.salt_redshift_scan, q, r.z_phot, r.z_phot_err, r.MWEBV, **kw)
            f = g.get("fit"); d["phot"] = small(f) if f else {}
            d["scan"] = {k: g[k] for k in ("ok", "reason", "z", "lnl", "y", "z_best", "z_low", "z_high", "share_far", "bands", "n", "error") if k in g}
            g, d["time_free"] = timed(L.fit_salt_photoz, q, r.z_phot, r.z_phot_err, r.MWEBV, **kw); d["free"] = small(g) | {k: g[k] for k in ("error",) if k in g}
        R.append(d)
        if len(R) % 20 == 0:
            print(len(R), "of", len(t), {k: round(float(np.nanmean([x.get(k, np.nan) for x in R])), 2) for k in ("time_spec", "time_scan", "time_free")}, flush=True)
    pickle.dump(R, open(out / f"fits_{o.part}.pkl", "wb"))
if "masses" in o.what:
    from sncandler import hostsed as S
    R = []
    for r in t.itertuples():
        d, s = dict(SNID=int(r.SNID)), time.perf_counter()
        try:
            m = []
            for b in "griz":
                mag, e = getattr(r, "mag_" + b), getattr(r, "magerr_" + b)
                if np.isfinite(mag) and np.isfinite(e) and 0 < mag < 35 and 0 < e < 5:
                    f = 10 ** (-0.4 * (mag - 23.9)); m.append(S.Measurement("decam_" + b, f, max(f * e / 1.0857, 1e-9), "DES_coadd", "total"))
            T, _ = S.combine(m, r.MWEBV / 0.86); d["n_bands"] = len(m)
            g = S.fit(T, r.z_spec, n_draws=500, systematics="table"); d["spec"] = (g["logm_p50"], g["logm_p16"], g["logm_p84"], [x["code"] for x in g["flags"] if x["level"] == "bad"])
            if np.isfinite(r.z_phot) and np.isfinite(r.z_phot_err):
                lo, hi = max(0.2 * r.z_phot, r.z_phot - 4 * r.z_phot_err, 0.01), min(r.z_phot + 4 * r.z_phot_err, 2.5)
                z = np.unique(np.r_[np.linspace(lo, r.z_phot, 5), np.linspace(r.z_phot, hi, 5)])
                g = [S.fit(T, x, n_draws=500, systematics="table") for x in z]
                d["grid"], d["logm"], d["logm_err"] = z, np.array([x["logm_p50"] for x in g]), np.array([(x["logm_p84"] - x["logm_p16"]) / 2 for x in g])
                d["log_evidence"] = np.array([x["log_evidence"] for x in g])
        except Exception as e:
            d["error"] = repr(e)[:300]
        d["time"] = time.perf_counter() - s
        R.append(d)
        if len(R) % 20 == 0:
            print(len(R), "masses", round(np.mean([x["time"] for x in R]), 2), flush=True)
    pickle.dump(R, open(out / f"masses_{o.part}.pkl", "wb"))
print("done", len(t))

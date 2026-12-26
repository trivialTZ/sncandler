"""Redshifts and light-curve parameters: photometric route against the spectroscopic answer for the same supernovae.  python compare.py DATA_DIR FITS_DIR [OUT.json]"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd


def load(data, out):
    t = pd.read_csv(data / "targets.csv").set_index("SNID")
    R = [r for f in sorted(out.glob("fits_*.pkl")) for r in pickle.load(open(f, "rb"))]
    M = {m["SNID"]: m for f in sorted(out.glob("masses_*.pkl")) for m in pickle.load(open(f, "rb"))}
    return t, R, M


def good(r):
    """The cut of a user on one fit: converged, not on a limit, date known, |x1| < 3, |c| < 0.3, errors of x1 below 1.5 and of the date below 3 days."""
    if not r or not r.get("converged") or "cov" not in r or not np.isfinite(r["cov"]).all():
        return False
    q = str(r["quality"])
    return not any(w in q for w in ("at_bound", "t0_ambiguous", "poor_fit")) and abs(r["x1"]) < 3 and abs(r["c"]) < 0.3 and r["cov"][1, 1] < 1.5 ** 2 and r["t0_err"] < 3


def posterior(s, z, e):
    """Mean, 68 % half width and mode of the redshift from the scan times the Gaussian prior."""
    from scipy.interpolate import Akima1DInterpolator
    q = np.linspace(s["z"][0], s["z"][-1], 1501); l = Akima1DInterpolator(s["z"], s["lnl"])(q) - 0.5 * ((q - z) / e) ** 2
    p = np.exp(l - l.max()); p /= p.sum(); c = np.cumsum(p)
    return (p * q).sum(), np.sqrt((p * (q - (p * q).sum()) ** 2).sum()), q[np.argmax(p)], q, p, c


def table(t, R):
    rows = []
    for r in R:
        x, a, s, f, h = t.loc[r["SNID"]], r["spec"], r.get("scan", {}), r.get("free", {}), r.get("phot", {})
        d = dict(SNID=r["SNID"], good_spec=good(a), good_phot=good(h), scan_ok=bool(s.get("ok")), scan_reason=str(s.get("reason") or s.get("error") or ""), free_ok=bool(f.get("converged")), free_quality=str(f.get("quality") or f.get("error") or ""),
                 q_spec=str(a.get("quality") or a.get("error") or ""), q_phot=str(h.get("quality") or ""), **{k: r.get(k, np.nan) for k in ("time_spec", "time_scan", "time_free")})
        for n, g in (("s", a), ("p", h), ("f", f)):
            if g.get("converged"):
                d |= {k + "_" + n: g[k] for k in ("mB", "x1", "c", "t0", "chi2_prob")}
                if "cov" in g:
                    d |= {"e" + k + "_" + n: np.sqrt(max(g["cov"][i, i], 0)) for i, k in enumerate(("mB", "x1", "c"))}
        if f.get("converged"):
            d |= dict(z_f=f["z"], ez_f=f["z_err"])
            if "cov_z" in f and f["cov_z"][0, 0] > 0:
                d |= {"dz" + k + "_f": abs(f["cov_z"][0, i + 1]) / np.sqrt(f["cov_z"][0, 0]) for i, k in enumerate(("mB", "x1", "c"))}
        if s.get("ok"):
            m, e, b, q, p, c = posterior(s, x.z_phot, x.z_phot_err)
            d |= dict(z_m=m, ez_m=e, z_b=b, z_lo=q[np.searchsorted(c, .1587)], z_hi=q[np.searchsorted(c, .8413)], pit=np.interp(x.z_spec, q, c), covered=q[0] < x.z_spec < q[-1], n_scan=len(s["z"]))
            y = np.array([np.interp(q, s["z"], s["y"][:, i]) for i in range(3)])
            mean = (y * p).sum(1); d |= {k + "_m": v for k, v in zip(("mB", "x1", "c"), mean)}
            C = np.cov(y, aweights=p, ddof=0); d |= {"dz" + k + "_m": np.sqrt(C[i, i]) for i, k in enumerate(("mB", "x1", "c"))}          # the part of the error that comes from the redshift
            y0 = np.array([np.interp(x.z_spec, s["z"], s["y"][:, i]) for i in range(3)]); d |= {k + "_at": v for k, v in zip(("mB", "x1", "c"), y0)}
        rows.append(d)
    T = t.join(pd.DataFrame(rows).set_index("SNID"))
    for c in ("good_spec", "good_phot", "scan_ok", "free_ok", "covered"):
        T[c] = T[c].map(lambda v: v is True or v is np.True_ or v == 1)
    for c in ("scan_reason", "free_quality", "q_spec", "q_phot"):
        T[c] = T[c].fillna("")
    return T


def line(d, e, scale=1.0):
    d, e = np.asarray(d, float), np.asarray(e, float); k = np.isfinite(d) & np.isfinite(e); d, e = d[k], e[k]; u = d / e
    return dict(n=int(k.sum()), median=float(np.median(d / scale)) if np.ndim(scale) == 0 else np.nan, nmad=float(1.4826 * np.median(np.abs(d - np.median(d)))), rms=float(np.sqrt(np.mean(d ** 2))), pull_width=float(np.subtract(*np.quantile(u, [.8413, .1587])) / 2),
                pull_mean=float(np.median(u)), beyond3=float((np.abs(u) > 3).mean()), beyond5=float((np.abs(u) > 5).mean()), median_err=float(np.median(e)))


if __name__ == "__main__":
    data, out = map(Path, sys.argv[1:3])
    t, R, M = load(data, out); T = table(t, R); res = {}
    show = lambda n, r: print(f"{n:44s}", " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    print(len(R), "fitted; time", T[["time_spec", "time_scan", "time_free"]].agg(["mean", "median", "max"]).round(2).to_dict())
    ia = T.in_hd & (T.snn > 0.5)
    for name, S in (("likely Ia (P > 0.5, DES Hubble diagram)", ia), ("typed Ia by a spectrum", T.SNTYPE.isin([1, 101])), ("all other candidates", ~T.in_hd)):
        k = S & T.good_phot & T.scan_ok
        print("\n==", name, "| all", S.sum(), "with photo-z", (S & T.z_phot.notna()).sum(), "good at z_spec", (S & T.good_spec).sum(), "good at z_phot", (S & T.good_phot).sum(), "scan ok too", k.sum(), "both", (k & T.good_spec).sum())
        print("   lost, scan reasons:", T[S & T.good_phot & ~T.scan_ok].scan_reason.value_counts().to_dict(), "| z_ambiguous", (T.free_quality[k].str.contains("z_ambiguous")).sum(), "| z_spec outside the scan", (~T.covered[k]).sum())
        u = 1 + T.z_spec; res[name] = {}
        for n, z, e in (("z host alone", T.z_phot, T.z_phot_err), ("z scan, mean", T.z_m, T.ez_m), ("z scan, mode", T.z_b, (T.z_hi - T.z_lo) / 2), ("z fit_salt_photoz", T.z_f, T.ez_f)):
            r = line(((z - T.z_spec) / u)[k], (e / u)[k]); d = ((z - T.z_spec) / u)[k].abs(); r |= dict(out05=float((d > .05).mean()), out10=float((d > .10).mean()), out15=float((d > .15).mean())); res[name][n] = r; show(n, r)
        for n, s in (("fit at z_phot", "p"), ("scan, mean over z", "m"), ("fit_salt_photoz", "f")):
            for q in ("mB", "x1", "c"):
                e = np.hypot(T[f"dz{q}_{s}"], 0.1 * T[f"e{q}_s"]) if s != "p" else T[f"e{q}_p"]          # a tenth of the photometric error: the two fits do not use quite the same points
                g = k & T.good_spec; r = line((T[f"{q}_{s}"] - T[f"{q}_s"])[g], e[g]); res[name][f"{q} {n}"] = r; show(f"{q} {n} - spec", r)
    T.to_csv(out / "compare.csv.gz")
    if len(sys.argv) > 3:
        json.dump(res, open(sys.argv[3], "w"), indent=1)

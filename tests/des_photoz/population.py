"""Host step, alpha and beta: photometric route minus spectroscopic route on the same supernovae, with a paired bootstrap.

python population.py DATA_DIR FITS_DIR OUT_DIR SAMPLE ROUTE MODEL [SEED0 N_BOOT]
SAMPLE  ia     DES Hubble diagram or not, P(Ia) > 0.5, taken as certain
        full   every candidate that passes the light-curve cuts, with its P(Ia); a second kind of supernova is fitted
        none   as full, but nobody tells the types (other=True)
        typed  as full, with P = 1 or 0 for those typed by a spectrum
ROUTE   spec   fit_salt at the spectroscopic redshift, log M there
        naive  fit_salt at the photometric redshift, log M there, the redshift error as a distance error
        alt    salt_redshift_scan and photoz_alternatives, prior=None, mass_function=None (the catalogue gives a probability of the redshift)
        vol    the same with prior="volume", mass_function="sample" (the estimate scatters around the truth)
        z_only as alt, with the class from the spectroscopic redshift; m_only: spectroscopic light curves with the class of the naive route
MODEL   one    one colour slope, as in a Tripp fit: R0 = beta, no host dependence of the dust cost; gamma is the step
        full   the model of popfit: intrinsic colour and dust, both may depend on the host
Without SEED0 the fit itself is written, with it N_BOOT paired resamplings (the same SEED draws the same supernovae in every route)."""
import json, pickle, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare
from scipy.special import ndtr
from sncandler import popfit as P, sky
ZG = np.r_[np.arange(0.01, 1.0, 0.01), np.arange(1.0, 2.52, 0.04)]


def mass_table(M, ids):
    """log M of every host on the grid ZG (between its own nodes a line, beyond them the distance term), its error, and log M at the spectroscopic redshift."""
    mu, T, e, s, es = sky.COSMO.mu(ZG), [], [], [], []
    for i in ids:
        m = M[i]; z, l = np.asarray(m["grid"], float), np.asarray(m["logm"], float); k = np.isfinite(l); z, l = z[k], l[k]
        v = np.interp(ZG, z, l - 0.4 * sky.COSMO.mu(z)) + 0.4 * mu
        T.append(v); e.append(np.nanmedian(m["logm_err"])); s.append(m["spec"][0]); es.append((m["spec"][2] - m["spec"][1]) / 2)
    return np.array(T), np.array(e), np.array(s, float), np.array(es, float)


def prepare(data, out, sample, both=True):
    t, R, M = compare.load(data, out); T = compare.table(t, R); by = {r["SNID"]: r for r in R}
    ok = lambda i: i in M and M[i].get("grid") is not None and np.isfinite(M[i]["logm"]).sum() > 3 and np.isfinite(M[i]["spec"][0])          # noqa: E731
    k = T.good_phot.fillna(False).astype(bool) & T.scan_ok.fillna(False).astype(bool) & T.snn.notna() & np.array([ok(i) for i in T.index]) & (T.z_phot > 0.03) & (T.z_phot < 1.3)
    if both:
        k &= T.good_spec.fillna(False).astype(bool)
    if sample == "ia":
        k &= T.snn > 0.5
    return T[k], by, M


def build(T, by, M, sample, route):
    ids = list(T.index)
    pick = lambda q: (np.array([[by[i][q][v] for v in ("mB", "x1", "c")] for i in ids], float), np.array([by[i][q]["cov"] for i in ids], float))          # noqa: E731
    table, me, ms, mse = mass_table(M, ids); zs, zp, ze = (T[q].to_numpy(float) for q in ("z_spec", "z_phot", "z_phot_err")); mu = sky.COSMO.mu
    at = np.array([np.interp(z, ZG, v - 0.4 * mu(ZG)) + 0.4 * mu(z) for z, v in zip(zp, table)])
    low_s, low_p = ndtr((10 - ms) / np.hypot(mse, .05)), ndtr((10 - at) / np.hypot(me, .05))
    y, C = pick("spec" if route in ("spec", "m_only") else "phot"); o = {}
    if route in ("spec", "m_only"):
        o, z = dict(mu=mu(zs), p_low=low_s if route == "spec" else low_p), zs
    elif route == "naive":
        o, z = dict(mu=mu(zp), sigma_mu=(mu(zp + 1e-3) - mu(zp - 1e-3)) / 2e-3 * ze, p_low=low_p), zp
    else:
        scan = [by[i]["scan"] for i in ids]
        if route == "z_only":
            a = P.redshift_alternatives(zp, ze, scan=scan, prior=None); o["p_low"] = low_s
        else:
            v = route == "vol"
            a = P.photoz_alternatives(zp, ze, (ZG, table), np.hypot(me, .05), scan=scan, prior="volume" if v else None, mass_function="sample" if v else None)
        o["alt"], z = a, a["z"]
    X, names = P.distance_templates(z, 5)
    o |= dict(templates=X, template_names=names, selection=dict(m_lim=24.2, width=0.35, k_c=0.0, c_window=(-0.3, 0.3), x1_window=(-3.0, 3.0)), fit_selection=("m_lim",))
    if sample in ("full", "typed"):
        p = T.snn.to_numpy(float).copy()
        if sample == "typed":
            p[T.SNTYPE.isin([1, 101])] = 1.0; p[(T.SNTYPE > 1) & (T.SNTYPE != 101)] = 0.0
        o |= dict(p_ia=p, other=dict(calibrate=True))
    elif sample == "none":
        o |= dict(other=True)
    return y, C, o


def numbers(f, u=None):
    g = f if u is None else {**f, "_u": np.asarray(u, float)}
    d = dict(zip(f["names"], np.asarray(g["_u"], float))); q = {k: d.get(k, np.nan) for k in ("gamma", "alpha", "beta", "R0", "r", "lt")} | {k: v for k, v in d.items() if k not in ("gamma", "alpha", "beta", "R0", "r", "lt")}
    for n, kw in (("total", {}), ("tripp", dict(alpha=0.15, beta=3.0))):
        try:
            v = P.decompose(g, **kw)["table"].set_index("part").value; q |= {f"{n}_{k.replace(' ', '_')}": float(x) for k, x in v.items()}
        except Exception as e:
            q[n + "_error"] = repr(e)[:80]
    return {k: (float(v) if not isinstance(v, str) else v) for k, v in q.items()}


if __name__ == "__main__":
    data, fits, out = map(Path, sys.argv[1:4]); sample, route, model = sys.argv[4:7]; out.mkdir(parents=True, exist_ok=True)
    f0 = out / f"fit_{sample}_{route}_{model}.pkl"
    if len(sys.argv) < 8:
        s = time.time(); T, by, M = prepare(data, fits, sample); y, C, o = build(T, by, M, sample, route); o |= dict(shared={"R0": "beta"}, depends=("width", "colour", "dust", "brightness")) if model == "one" else {}; a = time.time() - s
        f = P.fit(*y.T, C, **o); b = time.time() - s - a
        pickle.dump(f, open(f0, "wb"))
        r = dict(sample=sample, route=route, model=model, n=len(T), converged=bool(f["converged"]), prepare_s=a, fit_s=b, notes=f["notes"], at_bound=list(f["at_bound"]), other_share=float(np.mean(f["other_share"])) if "other_share" in f else 0.0,
                 values=numbers(f), err={k: float(v) for k, v in f["err"].items()}, params={k: float(v) for k, v in f["params"].items()})
        json.dump(r, open(out / f"fit_{sample}_{route}_{model}.json", "w"), indent=1)
        print(json.dumps({k: v for k, v in r.items() if k not in ("values", "err", "params")}), {k: (round(r["params"].get(k, np.nan), 4), round(r["err"].get(k, np.nan), 4)) for k in ("gamma", "alpha", "beta", "R0", "r", "lt", "sigma_int", "m_lim")}, {k: round(v, 4) for k, v in r["values"].items() if k.startswith("tripp") and not isinstance(v, str)})
    else:
        f, s0, n = pickle.load(open(f0, "rb")), int(sys.argv[7]), int(sys.argv[8]); rows = []
        for s in range(s0, s0 + n):
            w = time.time(); b = P.bootstrap(f, n_boot=1, seed=s)
            rows.append(dict(seed=s, failed=b["n_failed"], s=time.time() - w) | (numbers(f, b["draws"].iloc[0].to_numpy()) if len(b["draws"]) else {}))
        pd.DataFrame(rows).to_csv(out / f"boot_{sample}_{route}_{model}_{s0}.csv", index=False); print("done", len(rows), np.mean([r["s"] for r in rows]))

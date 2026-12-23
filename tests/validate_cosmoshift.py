"""REAL public data: sncandler.cosmoshift against published best fits and posteriors and itself.

    python tests/validate_cosmoshift.py --des-legacy DIR [--dovekie DIR] [--pantheon DIR]

DIR holds the public files: DES-SN5YR tag 1.3 4_DISTANCES_COVMAT (DES-SN5YR_HD.csv, STAT+SYS.txt.gz; github.com/
des-science/DES-SN5YR), DES-Dovekie (DES-Dovekie_HD.csv, STAT+SYS.npz), Pantheon+ (Pantheon+SH0ES.dat,
Pantheon+SH0ES_STAT+SYS.cov; github.com/PantheonPlusSH0ES/DataRelease).

Tolerances (fixed before the DR2, Pantheon+ and Dovekie rows were run; the DR1 and DES rows were seen while writing):
  * against a published MAP / best fit, or a near-Gaussian posterior (LCDM, BAO alone): 0.2 published sigma;
  * against posterior medians of curved posteriors (SN-only wCDM, SN + CMB wCDM, CPL means): 0.5 sigma, because a best fit
    is not a median, and the compressed CMB prior is not the full Planck likelihood.
Published values (68 % intervals; medians unless 'MAP'):
  DES 2024 (arXiv:2401.02929) Table 2: SN LCDM Om 0.352 +- 0.017; SN wCDM Om 0.264 +0.074 -0.096, w -0.80 +0.14 -0.16;
      SN + Planck wCDM w -0.955 +0.032 -0.037.
  Popovic+26 (arXiv:2511.07517) DES-Dovekie SN LCDM Om 0.330 +- 0.015.   Brout+22 (arXiv:2202.04077) Pantheon+ LCDM Om
      0.334 +- 0.018, wCDM Om 0.309 +0.063 -0.069, w -0.90 +- 0.14.
  DESI 2024 VI (arXiv:2404.03002): DESI DR1 BAO LCDM Om 0.295 +- 0.015; DESI + CMB + DESY5 CPL MAP (Om, w0, wa) =
      (0.316, -0.733, -1.010) (sigma 0.0065, 0.067, 0.29), Delta chi2_MAP against LCDM -18.1.
  DESI DR2 II (arXiv:2503.14738): DESI DR2 BAO LCDM Om 0.2975 +- 0.0086; DESI + CMB + DESY5 wCDM MAP Om 0.310, w -0.971;
      CPL w0 -0.752 +- 0.057, wa -0.86 +0.23 -0.20 (means); Delta chi2_MAP against LCDM -21.0.
DESI's CMB is the full Planck PR3 (DR1) or PR4 (DR2) likelihood with lensing; here it is the compressed Planck 2018 prior.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import cosmoshift as cs

A = sys.argv[1:]
arg = lambda k: Path(A[A.index(k) + 1]) if k in A else None  # noqa: E731
ROWS = []


def check(name, ours, pub, sig, tol, kind):
    s = sig if np.isscalar(sig) else (sig[0] if ours > pub else sig[1])
    ROWS.append(dict(check=name, ours=round(float(ours), 4), published=pub, pull=round((ours - pub) / s, 2), tol=tol, kind=kind,
                     ok=abs(ours - pub) / s <= tol))


def main():
    cmb, b1, b2 = cs.planck18_distance_prior(), cs.desi_bao("dr1"), cs.desi_bao("dr2")
    print("CMB prior pull at the Planck 2018 reference (R, lA, ob): calibrated", cmb.pull_at_reference().round(2),
          " HS96", cs.planck18_distance_prior("hs96").pull_at_reference().round(2), " r_d(Planck) =", round(cs.rd_mpc(cs.PLANCK18), 2), "Mpc (Planck 147.05)")
    d = arg("--des-legacy")
    des = cs.read_des_sn5yr(d / "DES-SN5YR_HD.csv", d / "STAT+SYS.txt.gz")
    fit = lambda m, sn=None, c=None, b=None: cs.Likelihood(m, sn, c, b).fit()  # noqa: E731
    f = fit("lcdm", des); check("DES-SN5YR SN LCDM Om", f["params"]["Om"], 0.352, 0.017, 0.2, "median, near-Gaussian")
    f = fit("wcdm", des); check("DES-SN5YR SN wCDM Om", f["params"]["Om"], 0.264, (0.074, 0.096), 0.5, "median, banana")
    check("DES-SN5YR SN wCDM w", f["params"]["w0"], -0.80, (0.14, 0.16), 0.5, "median, banana")
    f = fit("wcdm", des, cmb); check("DES-SN5YR + CMB wCDM w", f["params"]["w0"], -0.955, (0.032, 0.037), 0.5, "median, full Planck")
    f = fit("lcdm", None, None, b1); check("DESI DR1 BAO LCDM Om", f["params"]["Om"], 0.295, 0.015, 0.2, "mean, near-Gaussian")
    f = fit("lcdm", None, None, b2); check("DESI DR2 BAO LCDM Om", f["params"]["Om"], 0.2975, 0.0086, 0.2, "mean, near-Gaussian")
    for b, tag in ((b1, "DR1"), (b2, "DR2")):
        fw = fit("w0wa", des, cmb, b)
        fl = fit("lcdm", des, cmb, b)
        p = fw["params"]
        if tag == "DR1":
            check("DESI DR1+CMB+DESY5 CPL Om (MAP)", p["Om"], 0.316, 0.0065, 0.2, "MAP")
            check("DESI DR1+CMB+DESY5 CPL w0 (MAP)", p["w0"], -0.733, 0.067, 0.2, "MAP")
            check("DESI DR1+CMB+DESY5 CPL wa (MAP)", p["wa"], -1.010, 0.29, 0.2, "MAP")
            check("DESI DR1+CMB+DESY5 dchi2 CPL-LCDM", fw["chi2"] - fl["chi2"], -18.1, 2.0, 1.0, "MAP; sigma 2 = rough MAP noise")
        else:
            fwc = fit("wcdm", des, cmb, b)
            check("DESI DR2+CMB+DESY5 wCDM Om (MAP)", fwc["params"]["Om"], 0.310, 0.0065, 0.2, "MAP, sigma from DR1 table")
            check("DESI DR2+CMB+DESY5 wCDM w (MAP)", fwc["params"]["w0"], -0.971, 0.024, 0.2, "MAP, sigma from DR1 table")
            check("DESI DR2+CMB+DESY5 CPL w0", p["w0"], -0.752, 0.057, 0.5, "mean")
            check("DESI DR2+CMB+DESY5 CPL wa", p["wa"], -0.86, (0.23, 0.20), 0.5, "mean")
            check("DESI DR2+CMB+DESY5 dchi2 CPL-LCDM", fw["chi2"] - fl["chi2"], -21.0, 2.0, 1.0, "MAP; sigma 2 = rough MAP noise")
    if arg("--dovekie"):
        d = arg("--dovekie")
        dov = cs.read_des_sn5yr(d / "DES-Dovekie_HD.csv", d / "STAT+SYS.npz")
        check("DES-Dovekie SN LCDM Om", fit("lcdm", dov)["params"]["Om"], 0.330, 0.015, 0.2, "median, near-Gaussian")
    if arg("--pantheon"):
        d = arg("--pantheon")
        pp = cs.read_pantheon(d / "Pantheon+SH0ES.dat", d / "Pantheon+SH0ES_STAT+SYS.cov")
        check("Pantheon+ SN LCDM Om", fit("lcdm", pp)["params"]["Om"], 0.334, 0.018, 0.2, "median, near-Gaussian")
        f = fit("wcdm", pp)
        check("Pantheon+ SN wCDM Om", f["params"]["Om"], 0.309, (0.063, 0.069), 0.5, "median, banana")
        check("Pantheon+ SN wCDM w", f["params"]["w0"], -0.90, 0.14, 0.5, "median, banana")
    t = pd.DataFrame(ROWS)
    print("\nA. published values\n" + t.to_string(index=False) + f"\n{int(t.ok.sum())} of {len(t)} within tolerance")

    z = des.zhd

    # B. linear against refit on the real Hubble diagram (three shapes, 10 and 30 mmag)
    shapes = {"z<0.1": z < 0.1, "linear z": z / z.max(), "z>0.5": z > 0.5}
    out = []
    for amp in (0.01, 0.03):
        for k, v in shapes.items():
            r = cs.shift(amp * np.asarray(v, float), des, cmb, b2, models=("lcdm", "wcdm", "w0wa"), combos=["SN", "SN+BAO+CMB"])
            r = r[~r.param.str.startswith("ellipse")]
            i = r.linear_minus_refit_over_sigma.abs().idxmax()
            out.append(dict(shape=k, amp_mmag=1000 * amp, worst=f"{r.data[i]} {r.model[i]} {r.param[i]}",
                            refit_over_sigma=round(r.shift_over_sigma[i], 3), linear_minus_refit=round(r.linear_minus_refit_over_sigma[i], 3),
                            flagged=int(r.flag.sum()), of=len(r)))
    print("\nB. linear (observed Hessian) against refit, DES-SN5YR + Planck18 prior + DESI DR2, in parameter sigma\n" + pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()

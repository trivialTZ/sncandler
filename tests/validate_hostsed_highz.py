"""hostsed at z 0.2-2.5 on REAL galaxies: masses with u to y alone (as LSST) and with four near-infrared bands added (as Roman).

COSMOS2020 Classic (Weaver+22) from IRSA: 2,819 galaxies of a 0.15 x 0.15 deg box, HSC i < 25, 0.2 < LePhare z < 2.5.  Bands: CFHT u,
HSC grizy, UltraVISTA YJHKs, 2" apertures with the catalogue's offset to total.  Filter curves: speclite (installed) and the SVO service.
Needs the network once (replies are cached) and about 1 CPU hour for the whole sample (the ultraviolet slope is free at these redshifts).

    python tests/validate_hostsed_highz.py OUT.csv [PART PARTS]     fit (run the parts side by side)
    python tests/validate_hostsed_highz.py --summary OUT.csv ...    the table of docs/limits.md, P(log M > 10), and hostsed.same_footing
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sncandler import frames, hostsed as HS, measure as ME, query as Q

A = dict(cfht_u=4.1, hsc_g=3.24, hsc_r=2.27, hsc_i=1.68, hsc_z=1.32, hsc_y=1.09, uvista_y=1.05, uvista_j=0.71, uvista_h=0.45, uvista_ks=0.30)
OPTICAL, NIR = [b for b in A if not b.startswith("uvista")], [b for b in A if b.startswith("uvista")]
FLAT, JH = dict(prior="flat"), OPTICAL + ["uvista_j", "uvista_h"]
SETS = {"optical": (OPTICAL, FLAT), "optical_auto": (OPTICAL, {}), "optical_delayed": (OPTICAL, dict(family="delayed")), "plus_j": (OPTICAL + ["uvista_j"], FLAT),
        "plus_jh": (JH, FLAT), "plus_jh_auto": (JH, {}), "all": (OPTICAL + NIR, FLAT), "all_calzetti": (OPTICAL + NIR, dict(dust="calzetti", **FLAT))}
WITH_SYS = ("optical", "optical_auto", "plus_jh", "all")                               # these with the second history family and logm_sys


def filters():
    import speclite
    d = Path(speclite.__file__).parent / "data" / "filters"
    names = dict(cfht_u="cfht_megacam-u", hsc_g="hsc2017-g", hsc_r="hsc2017-r2", hsc_i="hsc2017-i2", hsc_z="hsc2017-z", hsc_y="hsc2017-y")
    for b, n in names.items():
        HS.add_band(b, *ME.load_filter(d / f"{n}.ecsv"), unit="Angstrom", mw=A[b], floor=0.10 if b == "cfht_u" else 0.05)
    for b in NIR:
        raw = Q.fetch("https://svo2.cab.inta-csic.es/svo/theory/fps/getdata.php", {"format": "ascii", "id": "Paranal/VISTA." + b[7:].capitalize()},
                      lambda x: "not a filter curve" if b"<" in x[:200] or not x.strip() else "", suffix="dat")
        w, r = np.array([line.split()[:2] for line in raw.decode().splitlines() if line.strip()], float).T
        HS.add_band(b, w, r, unit="Angstrom", mw=A[b])


def sample():
    cols = "id,ra,dec,ebv_mw,total_off2,lp_zbest,lp_mass_med,lp_sfr_med,ez_z_phot,ez_mass_p500," + ",".join(f"{b}_flux_aper2,{b}_fluxerr_aper2" for b in A)
    return Q.tap("https://irsa.ipac.caltech.edu/TAP/sync", f"SELECT {cols} FROM cosmos2020c WHERE ra BETWEEN 150.05 AND 150.20 AND dec BETWEEN 2.10 AND 2.25 "
                 "AND lp_type=0 AND flag_combined=0 AND hsc_i_mag_auto<25 AND lp_zbest BETWEEN 0.2 AND 2.5", "lp_zbest", timeout=300)


def one(r):
    s, z = 10 ** (-0.4 * r["total_off2"]), r["lp_zbest"]
    T, _ = HS.combine([HS.Measurement(b, r[b + "_flux_aper2"] * s, r[b + "_fluxerr_aper2"] * s, "COSMOS2020", "total") for b in A], r["ebv_mw"])
    out = {k: r[k] for k in ("id", "lp_zbest", "lp_mass_med", "lp_sfr_med", "ez_z_phot", "ez_mass_p500")}
    for name, (bands, kw) in SETS.items():
        o, D = HS.fit(T, z, frames.zcmb(z, r["ra"], r["dec"]), bands=bands, systematics=name in WITH_SYS, ml_check=False, return_draws=True, **kw)
        out.update({f"{name}_{q}": o.get(f"logm_{q}") for q in ("p16", "p50", "p84", "p16_tot", "p84_tot", "sys")})
        out.update({f"{name}_{q}": o.get(q) for q in ("rest_red_um", "rest_blue_um", "prior", "flat_share")}, **{name + "_above10": float((D.logm > 10).mean())})
        out[name + "_young"] = any(f["code"] == "young_light" for f in o["flags"])
    return out


def summary(files):
    c = pd.concat([pd.read_csv(f) for f in files])
    c = c[(c.ez_z_phot - c.lp_zbest).abs() < 0.1 * (1 + c.lp_zbest)]                    # both codes agree on the redshift
    print(f"{len(c)} REAL galaxies.  Median (NMAD) in dex; [share of galaxies whose mass with all bands lies inside the 68 % interval]")
    for lo, hi in ((0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0), (2.0, 2.5)):
        q = c[(c.lp_zbest >= lo) & (c.lp_zbest < hi)]
        stat = lambda d: f"{d.median():+.2f} ({1.4826 * (d - d.median()).abs().median():.2f})"  # noqa: E731
        print(f"z {lo}-{hi}, {len(q)}:  all - LePhare {stat(q.all_p50 - 0.034 - q.lp_mass_med)}, EAZY - LePhare {stat(q.ez_mass_p500 - q.lp_mass_med)};  minus all bands: "
              + ", ".join(f"{k} {stat(q[k + '_p50'] - q.all_p50)} [{((q.all_p50 > q[k + '_p16']) & (q.all_p50 < q[k + '_p84'])).mean():.2f}]" for k in SETS if k != "all")
              + f";  young_light {q.all_young.mean():.2f}")
    true = (c.all_p50 > 10).to_numpy(float)
    for k in ("optical", "optical_auto", "plus_jh", "plus_jh_auto"):
        P, inside = c[k + "_above10"], (c.all_p50 > c[k + "_p16_tot"]) & (c.all_p50 < c[k + "_p84_tot"])
        print(f"{k}: mean P(log M > 10) {P.mean():.3f}, share above 10 with all bands {true.mean():.3f}; mass with all bands inside the 68 % interval with systematic terms {inside.mean():.2f}; "
              + ", ".join(f"P {P[q].mean():.2f}: {true[q].mean():.2f} ({q.sum()})" for a, b in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)) for q in [(P >= a) & (P < b)] if q.any()))
        f = HS.same_footing(c.rename(columns={k + "_p50": "logm_p50", k + "_rest_red_um": "rest_red_um", k + "_rest_blue_um": "rest_blue_um", k + "_prior": "prior", k + "_flat_share": "flat_share"}), z=c.lp_zbest,
                            edges=[0.2, 0.5, 0.8, 1.1, 1.5, 2.0, 2.5])
        print(f["table"].round(2).to_string(), *f["notes"], sep="\n")


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary(sys.argv[2:])
    else:
        part, parts = (int(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1)
        filters()
        pd.DataFrame([one(r) for r in sample().iloc[part::parts].to_dict("records")]).to_csv(sys.argv[1], index=False)

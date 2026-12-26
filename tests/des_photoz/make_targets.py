"""targets.csv: one row per supernova, with the spectroscopic redshift, the photometric one of its host and what the classifiers say.

Photometric redshift: Legacy Surveys DR10 (public), the source within 2 arcsec of the DES host position that is nearest.  The estimate with the i band where
there is one, else without.  z_phot the median, z_phot_err half of the 68 % interval.  Nothing is chosen with the help of the spectroscopic redshift."""
from pathlib import Path
import numpy as np, pandas as pd
here = Path(__file__).resolve().parent; D = here / "data"
h = pd.read_csv(D / "des_head_all.csv.gz").set_index("SNID"); p = pd.read_csv(D / "legacy_dr10_photoz.csv"); l = pd.read_csv(D / "hosts_list.csv").SNID
m = pd.read_csv(D / "des_dovekie_metadata.csv.gz").set_index("CIDint")
g = h.loc[p.SNID]
p["sep"] = 3600 * np.hypot((p.RA.to_numpy() - g.HOSTGAL_RA.to_numpy()) * np.cos(np.radians(g.HOSTGAL_DEC.to_numpy())), p.DEC.to_numpy() - g.HOSTGAL_DEC.to_numpy())
p["r_ls"] = 22.5 - 2.5 * np.log10(np.clip(p.FLUX_R / p.MW_TRANSMISSION_R, 1e-3, None))
p = p.sort_values(["SNID", "sep"]).drop_duplicates("SNID").set_index("SNID").reindex(l)
i = p.P_Z_PHOT_MEDIAN_I > 0; o = p.P_Z_PHOT_MEDIAN > 0
t = pd.DataFrame(index=l)
t["z_phot"] = np.where(i, p.P_Z_PHOT_MEDIAN_I, np.where(o, p.P_Z_PHOT_MEDIAN, np.nan))
t["z_phot_err"] = np.where(i, (p.P_Z_PHOT_U68_I - p.P_Z_PHOT_L68_I) / 2, np.where(o, (p.P_Z_PHOT_U68 - p.P_Z_PHOT_L68) / 2, np.nan))
t["z_phot_lo95"], t["z_phot_hi95"] = (np.where(i, p[f"P_Z_PHOT_{q}95_I"], np.where(o, p[f"P_Z_PHOT_{q}95"], np.nan)) for q in "LU")
t["with_i"], t["ls_sep"], t["ls_r"], t["ls_type"], t["ls_training"] = i, p.sep, p.r_ls, p.TYPE, p.P_TRAINING_I if "P_TRAINING_I" in p else p.P_TRAINING
g = h.loc[l]
t["z_spec"], t["z_cmb"], t["MWEBV"], t["SNTYPE"], t["in_hd"] = g.REDSHIFT_HELIO, g.REDSHIFT_FINAL, g.MWEBV, g.SNTYPE, g.in_hd
t["snn"] = pd.read_csv(D / "des_snn.csv.gz").set_index("SNID").snn.reindex(l)
t["logm_des"], t["logm_des_err"], t["ddlr"], t["n_match"] = g.HOSTGAL_LOGMASS, g.HOSTGAL_LOGMASS_ERR, g.HOSTGAL_DDLR, g.HOSTGAL_NMATCH
for b in "griz":
    t["mag_" + b], t["magerr_" + b] = g["HOSTGAL_MAG_" + b], g["HOSTGAL_MAGERR_" + b]
for a, b in dict(PROB_SCONE="scone", PROB_SNIRFV19="snirf", PROB_SNNDESCC="snn_descc", PROB_SNNJ17="snn_j17", PROBCC_BEAMS="beams_cc", mB="mB_rel", x1="x1_rel", c="c_rel", FIELD="field").items():
    t[b] = m[a].reindex(l)
t.reset_index().to_csv(D / "targets.csv", index=False)
k = t.z_phot.notna(); dz = (t.z_phot - t.z_spec) / (1 + t.z_spec); u = (t.z_phot - t.z_spec) / t.z_phot_err
print(len(t), "supernovae", k.sum(), "with a photometric redshift,", (k & t.in_hd).sum(), "of", t.in_hd.sum(), "of the Hubble diagram")
f = lambda s: f"n {s.sum():5d} bias {dz[s].median():+.4f} NMAD {1.4826 * (dz[s] - dz[s].median()).abs().median():.4f} |dz|>.15 {(dz[s].abs() > .15).mean():.3f} median error/(1+z) {(t.z_phot_err / (1 + t.z_phot))[s].median():.4f} pull rms(16-84) {np.subtract(*u[s].quantile([.84, .16])) / 2:.2f} |pull|>3 {(u[s].abs() > 3).mean():.3f}"
print("Hubble diagram ", f(k & t.in_hd)); print("others         ", f(k & ~t.in_hd))
tr = t.ls_training.astype(str).str.lower().isin(["true", "1", "t"])
for n, s in (("in the training set", tr), ("not in it", ~tr), ("r < 21", t.ls_r < 21), ("21-22.5", t.ls_r.between(21, 22.5)), ("22.5-24", t.ls_r.between(22.5, 24)), ("r > 24", t.ls_r > 24),
             ("z<.3", t.z_spec < .3), (".3-.6", t.z_spec.between(.3, .6)), (".6-.8", t.z_spec.between(.6, .8)), (">.8", t.z_spec > .8), ("logm<10", t.logm_des < 10), ("logm>10", t.logm_des > 10)):
    print(f"{n:20s}", f(k & t.in_hd & s))

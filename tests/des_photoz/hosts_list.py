"""The supernovae of the test: a spectroscopic host redshift of 0.01 to 1.3, and in the DES Hubble diagram, or P(Ia) of SuperNNova above 0.001, or typed by a spectrum (no AGN, no star)."""
from pathlib import Path
import pandas as pd
here = Path(__file__).resolve().parent
h = pd.read_csv(here / "data/des_head_all.csv.gz"); h["snn"] = pd.read_csv(here / "data/des_snn.csv.gz").set_index("SNID").snn.reindex(h.SNID).to_numpy()
k = h.REDSHIFT_HELIO.between(0.01, 1.3) & (h.REDSHIFT_HELIO_ERR < 0.01) & (h.HOSTGAL_RA > -90) & (h.in_hd | (h.snn > 0.001) | (h.SNTYPE > 0)) & ~h.SNTYPE.isin([80, 180, 82])
h[k][["SNID", "HOSTGAL_RA", "HOSTGAL_DEC"]].set_axis(["SNID", "ra", "dec"], axis=1).to_csv(here / "data/hosts_list.csv", index=False); print(k.sum())

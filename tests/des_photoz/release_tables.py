"""The columns that the test needs from the public DES-SN5YR release: python release_tables.py HEAD.FITS.gz CLASSIFICATION.csv METADATA.csv DATA_DIR

HEAD           0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz
CLASSIFICATION the table of the first release with SuperNNova's probability for 17,733 candidates (3_CLASSIFICATION)
METADATA       4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv, SNANA text with VARNAMES and SN lines"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from astropy.io import fits
head, snn, meta, out = sys.argv[1:]; out = Path(out)
rows = []
for line in open(meta):
    if line.startswith("VARNAMES:"):
        names = line.split()[1:]
    elif line.startswith("SN:"):
        rows.append(line.split()[1:][:len(names)])
m = pd.DataFrame(rows, columns=names); m = m[m.IDSURVEY == "10"]                      # 10: the supernovae of DES itself
keep = "CIDint zHEL zCMB zHD MWEBV HOST_LOGMASS HOST_LOGMASS_ERR PKMJD x1 x1ERR c cERR mB mBERR FITPROB PROB_SCONE PROB_SNIRFV19 PROB_SNNDESCC PROB_SNNJ17 PROB_SNNV19 PROBCC_BEAMS FIELD".split()
m[keep].to_csv(out / "des_dovekie_metadata.csv.gz", index=False)
c = pd.read_csv(snn, comment="#"); c.columns = ["SNID", "snn"]; c.to_csv(out / "des_snn.csv.gz", index=False)
H = fits.open(head)[1].data
want = ("SNID RA DEC SNTYPE NOBS MWEBV REDSHIFT_HELIO REDSHIFT_HELIO_ERR REDSHIFT_FINAL HOSTGAL_NMATCH HOSTGAL_OBJID HOSTGAL_SPECZ HOSTGAL_RA HOSTGAL_DEC HOSTGAL_SNSEP HOSTGAL_DDLR "
        "HOSTGAL_LOGMASS HOSTGAL_LOGMASS_ERR HOSTGAL_COLOR PEAKMJD").split() + [f"HOSTGAL_{k}_{b}" for k in ("MAG", "MAGERR") for b in "griz"]
h = pd.DataFrame({q: np.asarray(H[q]).astype(str) if H[q].dtype.kind in "SU" else np.asarray(H[q]).astype(float if H[q].dtype.kind == "f" else int) for q in want})
h["SNID"] = h.SNID.str.strip().astype(int); h["in_hd"] = h.SNID.isin(m.CIDint.astype(int)); h.to_csv(out / "des_head_all.csv.gz", index=False)
print(len(h), "candidates", h.in_hd.sum(), "in the Hubble diagram", len(c), "with a probability")

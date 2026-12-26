"""One compact file with the light curves of the supernovae in hosts_list.csv, from the public DES-SN5YR FITS pair (epochs that DES rejects, PHOTFLAG & 1016, are left out).
python extract_curves.py HEAD.FITS.gz KCOR.fits.gz hosts_list.csv OUT.npz"""
import sys
import numpy as np, pandas as pd
from astropy.io import fits
head, kcor, hosts, out = sys.argv[1:]
want = set(pd.read_csv(hosts).SNID.astype(int))
H, P = fits.open(head)[1].data, fits.open(head.replace("_HEAD", "_PHOT"))[1].data
sid = np.array([int(str(s)) for s in H["SNID"]]); a, b = np.asarray(H["PTROBS_MIN"], int) - 1, np.asarray(H["PTROBS_MAX"], int)
mjd, flux, err, flag = np.asarray(P["MJD"], float), np.asarray(P["FLUXCAL"], np.float32), np.asarray(P["FLUXCALERR"], np.float32), np.asarray(P["PHOTFLAG"], int)
band = np.char.strip(np.asarray(P["BAND"], str)); names = sorted(set(band) - {"-", ""}); code = np.array([names.index(x) if x in names else -1 for x in band], np.int8)
pick, ids, n = [], [], []
for i in np.flatnonzero(np.isin(sid, list(want))):
    k = np.arange(a[i], b[i]); k = k[(mjd[k] > 0) & (code[k] >= 0) & ((flag[k] & 1016) == 0) & np.isfinite(flux[k]) & (err[k] > 0)]
    pick.append(k); ids.append(sid[i]); n.append(len(k))
k = np.concatenate(pick)
c = fits.open(kcor); T = c["FilterTrans"].data; Z = {r[0]: float(r[2]) for r in c["ZPoff"].data}
print(len(ids), "curves", len(k), "epochs", names, Z)
np.savez_compressed(out, snid=ids, n=n, mjd=mjd[k], band=code[k], flux=flux[k], err=err[k], names=names, wave=np.asarray(T[T.names[0]], float), zpoff=[Z[b] for b in names],
                    trans=np.array([np.clip(np.asarray(T[b], float), 0, None) for b in names]))

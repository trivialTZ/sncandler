"""Photometric redshifts of the hosts from the public Legacy Surveys DR10.1 sweep files (Zhou et al.), matched by position within 2 arcsec.

NOIRLab's query service (table ls_dr10.photo_z) holds the same numbers, but did not answer 100 positions in five minutes on the day of the test,
so the files are read where they are mounted.  Usage: python get_photoz.py HOSTS.csv SWEEP_DIR PHOTOZ_DIR OUT.csv; HOSTS has SNID, ra, dec."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd, fitsio
from scipy.spatial import cKDTree

h = pd.read_csv(sys.argv[1]); sw, pz, out = map(Path, sys.argv[2:])
xyz = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
want = "RELEASE BRICKID OBJID RA DEC TYPE MASKBITS FRACFLUX_R FLUX_G FLUX_R FLUX_I FLUX_Z FLUX_W1 FLUX_W2 FLUX_IVAR_G FLUX_IVAR_R FLUX_IVAR_I FLUX_IVAR_Z MW_TRANSMISSION_G MW_TRANSMISSION_R MW_TRANSMISSION_I MW_TRANSMISSION_Z".split()
R = []
for f in sorted(sw.glob("sweep-*.fits")):
    a, s, b, c, t, d = re.match(r"sweep-(\d+)([mp])(\d+)-(\d+)([mp])(\d+)", f.name).groups()
    r0, r1, d0, d1 = int(a), int(c), int(b) * (-1 if s == "m" else 1), int(d) * (-1 if t == "m" else 1)
    k = h[h.ra.between(r0 - .001, r1 + .001) & h.dec.between(d0 - .001, d1 + .001)]
    if not len(k):
        continue
    g = pz / f.name.replace(".fits", "-pz.fits")
    F, G = fitsio.FITS(str(f))[1], fitsio.FITS(str(g))[1]
    rd = F.read(columns=["RA", "DEC"]); assert G.get_nrows() == len(rd)
    near = np.flatnonzero((np.abs(rd["RA"][:, None] - k.ra.to_numpy()[None, ::40]).min(1) < 3) & (rd["DEC"] > k.dec.min() - .01) & (rd["DEC"] < k.dec.max() + .01))
    T = cKDTree(xyz(rd["RA"][near], rd["DEC"][near])); hits = T.query_ball_point(xyz(k.ra.to_numpy(), k.dec.to_numpy()), 2 / 206265)
    i = [(s, near[j]) for s, q in zip(k.SNID, hits) for j in q]
    rows = np.unique([j for _, j in i]); at = {j: n for n, j in enumerate(rows)}
    A, B = F.read(rows=rows, columns=want), G.read(rows=rows)
    take = [at[j] for _, j in i]
    d = pd.DataFrame({"SNID": [s for s, _ in i]} | {q: A[q][take].byteswap().view(A[q].dtype.newbyteorder("=")) if A[q].dtype.byteorder == ">" else A[q][take] for q in want}
                     | {"P_" + q: B[q][take] for q in B.dtype.names if B[q].ndim == 1})
    R.append(d); print(f.name, len(rd), "rows", len(k), "hosts", d.SNID.nunique(), "with a source", flush=True)
pd.concat(R).to_csv(out, index=False)

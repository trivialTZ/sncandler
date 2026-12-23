"""One physical supernova appears in several releases under several names.  Merge before pooling or cross-validating."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .sky import chord, separation, unit_vectors


def normal_name(s):
    """'SN 2011fe', 'sn2011fe', 'AT2011fe' -> '2011fe'.  Purely a string rule; survey ids pass through in lower case."""
    return re.sub(r"^(sn|at)[-_ ]?(?=\d{4})", "", str(s).strip().lower())


def merge_supernovae(t, names=("name",), ra="ra", dec="dec", z="z", radius=2.0, dz=0.02, peak=None, dt=35.0, survey=None):
    """Give every row an sn_id, shared by rows of the same physical supernova.

    Rows join on a shared normalised name (bare numbers only within one survey, since '1234' means different objects
    in two surveys) or on position within radius arcsec, provided the redshifts agree to dz and, if a peak date
    column is given, the dates to dt days: one galaxy can host two supernovae.
    Returns (table with sn_id, report).  report['conflicts'] lists groups whose members disagree: read them by hand.
    """
    t = t.reset_index(drop=True).copy()
    n = len(t)
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        if a != b:
            par[max(a, b)] = min(a, b)
        return a != b
    seen, by = {}, {"name": 0, "position": 0}
    sv = t[survey].astype(str).to_numpy() if survey else np.array([""] * n)
    for col in names:
        for i, v in enumerate(t[col]):
            if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) or not str(v).strip() or str(v).strip().lower() in ("nan", "none", "-"):
                continue
            k = normal_name(v)
            k = f"{sv[i]}:{k}" if re.fullmatch(r"\d+(\.0)?", k) else k
            if k in seen:
                by["name"] += join(seen[k], i)
            else:
                seen[k] = i
    zz = t[z].to_numpy(float) if z in t else np.full(n, np.nan)
    tt = t[peak].to_numpy(float) if peak else np.full(n, np.nan)
    ok = np.flatnonzero(np.isfinite(t[ra].to_numpy(float)) & np.isfinite(t[dec].to_numpy(float)))
    refused = []
    if len(ok):
        tree = cKDTree(unit_vectors(t[ra].to_numpy(float)[ok], t[dec].to_numpy(float)[ok]))
        for a, b in sorted(tree.query_pairs(chord(radius))):
            i, j = int(ok[a]), int(ok[b])
            if abs(zz[i] - zz[j]) > dz or abs(tt[i] - tt[j]) > dt:          # nan compares False: unknown does not refuse
                refused.append((i, j))
                continue
            by["position"] += join(i, j)
    root = np.array([find(i) for i in range(n)])
    t["sn_id"] = pd.factorize(root, sort=True)[0]
    bad = []
    for k, g in t.groupby("sn_id"):
        if len(g) > 1:
            s = separation(g[ra].iloc[0], g[dec].iloc[0], g[ra].to_numpy(float), g[dec].to_numpy(float))
            w = np.nanmax(g[z]) - np.nanmin(g[z]) if z in g and g[z].notna().any() else 0.0
            if np.nanmax(np.append(s, 0)) > 5 or w > 0.01:
                bad.append(dict(sn_id=int(k), rows=list(g.index), max_sep=float(np.nanmax(np.append(s, 0))), dz=float(w)))
    return t, dict(rows=n, supernovae=int(t.sn_id.nunique()), joined=by, refused_pairs=refused, conflicts=pd.DataFrame(bad))


def crossmatch(a, b, radius=1.0, ra="ra", dec="dec"):
    """Nearest row of b for each row of a.  Returns (index into b or -1, separation in arcsec, number of b rows inside radius)."""
    if not len(b) or not len(a):
        return np.full(len(a), -1), np.full(len(a), np.nan), np.zeros(len(a), int)
    tree = cKDTree(unit_vectors(b[ra], b[dec]))
    u = unit_vectors(a[ra], a[dec])
    d, j = tree.query(u)
    s = np.degrees(2 * np.arcsin(np.clip(d / 2, 0, 1))) * 3600
    k = np.array([len(x) for x in tree.query_ball_point(u, chord(radius))])
    return np.where(s <= radius, j, -1), np.where(s <= radius, s, np.nan), k


def host_folds(host, n_folds=5, seed=0):
    """Cross-validation folds that never split a host galaxy between training and test."""
    u, gi = np.unique(np.asarray(host).astype(str), return_inverse=True)
    f = np.arange(len(u)) % n_folds
    np.random.default_rng(seed).shuffle(f)
    return f[gi]

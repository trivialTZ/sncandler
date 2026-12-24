"""One physical supernova appears in several releases under several names.  Merge before pooling or cross-validating.

Also here, because every resampling needs it: host_key, the one rule for host ids.  A supernova without a host id is its own
host, never a member of one large galaxy called 'nan'.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .sky import chord, chord_to_arcsec, unit_vectors

NO_NAME = {"nan", "none", "null", "n/a", "na", "<na>", "nat", "unknown", "anonymous", "anon", "-1", "-9", "-99", "-999", "-9999"}


def is_missing(name):
    """True for what tables write when there is no name or id: empty, nan, None, N/A, unknown, dashes, and the codes -1, -9, -99 ..."""
    k = re.sub(r"\.0*$", "", str(name).strip().lower())
    return k in NO_NAME or not k.strip("-\u2013\u2014.?* ")


def floats(v):
    """v as a float array in which masked, pd.NA and None entries are nan.  np.asarray would use the value under a mask as data."""
    if isinstance(v, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(v.astype(float), np.nan))          # an astropy column stays a column otherwise
    if isinstance(v, (pd.Series, pd.DataFrame, pd.Index, pd.api.extensions.ExtensionArray)):
        return v.to_numpy(float, na_value=np.nan)
    return np.asarray(v, float)


def host_key(host, n=None):
    """Host ids as text, with a name of its own for every row whose id is missing (is_missing, or masked), and a warning with their
    number.  Every fold, bootstrap and cluster error of the package goes through this.  n: rows there must be.

    0 is an id, unless at least 5 rows have it, more than 3 times as many as any other id (which then has at most 10): that is a
    table that writes 0 for "no host", as SNANA files do in HOSTGAL_OBJID."""
    m = np.ma.getmaskarray(host) if isinstance(host, np.ma.MaskedArray) else None
    h = np.asarray(host).astype(str)
    if h.ndim != 1 or (n is not None and len(h) != n):
        raise ValueError(f"host ids have shape {h.shape}, the sample has {n if n is not None else 'one id per'} rows")
    u, gi, count = np.unique(h, return_inverse=True, return_counts=True)
    none, zero = np.array([is_missing(k) for k in u], bool), np.isin(u, ("0", "0.0"))
    most = count[~none & ~zero].max(initial=0)
    zero &= (count >= 5) & (count > 3 * most) & (most <= 10)
    miss = (none | zero)[gi] if m is None else (none | zero)[gi] | m
    if miss.any():
        warnings.warn(f"{int(miss.sum())} of {len(h)} rows have no host id{' (0 is read as none)' if zero.any() else ''}: "
                      "each is treated as a host of its own", stacklevel=3)
        h = h.astype(object)
        h[miss] = [f"~no id, row {i}" for i in np.flatnonzero(miss)]        # sorts last, so the order of real ids is unchanged
        h = h.astype(str)
    return h


def normal_name(s):
    """'SN 2011fe', 'sn2011fe', 'AT  2011fe' -> '2011fe'; '1234.0' -> '1234'.  Purely a string rule; survey ids pass through in
    lower case."""
    k = re.sub(r"\s+", " ", str(s).strip().lower())
    return re.sub(r"^(\d+)\.0+$", r"\1", re.sub(r"^(sn|at)[-_ ]?(?=\d{4})", "", k))


def merge_supernovae(t, names=("name",), ra="ra", dec="dec", z="z", radius=2.0, dz=0.02, peak=None, dt=35.0, survey=None):
    """Give every row an sn_id, shared by rows of the same physical supernova.

    Rows join on a shared normalised name (bare numbers only within one survey, since '1234' means different objects
    in two surveys; placeholders such as N/A never) or on position within radius arcsec, nearest pairs first, provided the
    redshifts agree to dz and, if a peak date column is given, the dates to dt days: one galaxy can host two supernovae.  The
    two whole groups must agree, so a row without a date cannot link two supernovae whose dates differ.
    Returns (table with sn_id, report).  report['refused_pairs'] are neighbours kept apart.  report['conflicts'] lists the
    groups to read by hand, with the reason: members that disagree in position (5 arcsec), redshift (0.01) or date (dt),
    and rows without redshift or date that match two different supernovae.
    """
    t = t.reset_index(drop=True).copy()
    n = len(t)
    par, members = list(range(n)), {i: [i] for i in range(n)}
    nan = np.full(n, np.nan)
    zz, tt = floats(t[z]) if z in t else nan, floats(t[peak]) if peak else nan
    alpha, delta = floats(t[ra]), floats(t[dec])

    def span(v, rows):
        v = v[rows][np.isfinite(v[rows])]
        return float(np.ptp(v)) if len(v) else 0.0

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    def join(i, j):
        a, b = sorted((find(i), find(j)))
        if a != b:
            par[b] = a
            members[a] += members.pop(b)
        return a != b

    def disagree(i, j):          # an unknown value refuses nothing; a spread that one group already has is not held against the other
        a, b = members[find(i)], members[find(j)]
        return any(abs(v[i] - v[j]) > tol or span(v, a + b) > max(tol, span(v, a), span(v, b)) for v, tol in ((zz, dz), (tt, dt)))
    seen, by = {}, {"name": 0, "position": 0}
    sv = t[survey].astype(str).to_numpy() if survey else np.array([""] * n)
    for col in names:
        for i, v in enumerate(t[col]):
            if is_missing(v):
                continue
            k = normal_name(v)
            k = f"{sv[i]}:{k}" if k.isdigit() else k
            if k in seen:
                by["name"] += join(seen[k], i)
            else:
                seen[k] = i
    ok = np.flatnonzero(np.isfinite(alpha) & np.isfinite(delta))
    refused, xyz = [], np.full((n, 3), np.nan)
    if len(ok):
        xyz[ok] = unit_vectors(alpha[ok], delta[ok])
        near = cKDTree(xyz[ok]).query_pairs(chord(radius))
        for _, i, j in sorted((float(np.linalg.norm(xyz[ok[a]] - xyz[ok[b]])), int(ok[a]), int(ok[b])) for a, b in near):
            if find(i) != find(j) and disagree(i, j):
                refused.append((i, j))
            else:
                by["position"] += join(i, j)
    root = np.array([find(i) for i in range(n)])
    t["sn_id"] = pd.factorize(root, sort=True)[0]
    # refused only because of the rest of the two groups: one of the two rows has no redshift or date and could belong to either
    torn = {find(k) for i, j in refused if not any(abs(v[i] - v[j]) > tol for v, tol in ((zz, dz), (tt, dt))) for k in (i, j)}
    bad = []
    for r, m in sorted(members.items()):
        x = xyz[m][np.isfinite(xyz[m][:, 0])]
        s = max((float(chord_to_arcsec(np.linalg.norm(x - q, axis=1).max())) for q in x), default=0.0)
        w, d = span(zz, m), span(tt, m)
        why = [k for k, hit in (("position", s > 5), ("redshift", w > 0.01), ("date", d > dt),
                                ("a row also matches another supernova", r in torn)) if hit]
        if why:
            bad.append(dict(sn_id=int(t.sn_id[r]), rows=sorted(m), max_sep=s, dz=w, dt=d, reason=", ".join(why)))
    return t, dict(rows=n, supernovae=int(t.sn_id.nunique()), joined=by, refused_pairs=sorted(refused),
                   conflicts=pd.DataFrame(bad, columns=["sn_id", "rows", "max_sep", "dz", "dt", "reason"]))


def crossmatch(a, b, radius=1.0, ra="ra", dec="dec"):
    """Nearest row of b for each row of a.  Returns (index into b or -1, separation in arcsec, number of b rows inside radius).
    A row without a position matches nothing: -1, nan, 0."""
    out = np.full(len(a), -1), np.full(len(a), np.nan), np.zeros(len(a), int)
    (ax, ay), (bx, by) = ((floats(t[ra]), floats(t[dec])) for t in (a, b))
    p, q = np.flatnonzero(np.isfinite(ax) & np.isfinite(ay)), np.flatnonzero(np.isfinite(bx) & np.isfinite(by))
    if not len(p) or not len(q):
        return out
    tree, u = cKDTree(unit_vectors(bx[q], by[q])), unit_vectors(ax[p], ay[p])
    d, j = tree.query(u)
    s = np.degrees(2 * np.arcsin(np.clip(d / 2, 0, 1))) * 3600
    out[0][p], out[1][p] = np.where(s <= radius, q[j], -1), np.where(s <= radius, s, np.nan)
    out[2][p] = [len(x) for x in tree.query_ball_point(u, chord(radius))]
    return out


def host_folds(host, n_folds=5, seed=0):
    """Cross-validation folds that never split a host galaxy between training and test.  Host ids go through host_key."""
    u, gi = np.unique(host_key(host), return_inverse=True)
    f = np.arange(len(u)) % n_folds
    np.random.default_rng(seed).shuffle(f)
    return f[gi]

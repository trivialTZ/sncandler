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

from ._arrays import check_float_ids, floats, unsafe_float_id
from .sky import chord, chord_to_arcsec, unit_vectors

NO_NAME = {"nan", "none", "null", "n/a", "na", "<na>", "nat", "unknown", "anonymous", "anon", "-1", "-9", "-99", "-999", "-9999"}


def _text(x):
    # One catalogue may have cast integer IDs to float to accommodate missing
    # cells. Keep leading zeroes and all other characters in textual IDs.
    if isinstance(x, (float, np.floating)) and np.isfinite(x) and x.is_integer():
        if unsafe_float_id(x):     # neighbouring ids can already be the same number
            raise ValueError(f"id {x:.17g} is a floating-point number too large to be exact. Read ids as strings or integers "
                             "(in pandas a missing cell turns an integer column into floats: use dtype 'string' or 'Int64')")
        return str(int(x))
    return (x.decode() if isinstance(x, bytes) else str(x)).strip()


def is_missing(name):
    """True for what tables write when there is no name or id: empty, nan, None, N/A, unknown, dashes, and the codes -1, -9, -99 ..."""
    k = re.sub(r"\.0*$", "", _text(name).lower())
    return k in NO_NAME or not k.strip("-\u2013\u2014.?* ")


def row_labels(labels, n, name):
    """Check one survey or fold label per row before casting labels to text."""
    check_float_ids(labels, name)
    raw = np.asarray(labels, object)
    if raw.shape != (n,):
        raise ValueError(f"{name} has shape {raw.shape}, need ({n},)")
    bad = np.ma.getmask(labels) | pd.isna(raw)
    bad |= np.array([not _text(x) for x in raw], dtype=bool)
    if np.any(bad):
        k = np.flatnonzero(bad)
        rows = ", ".join(map(str, k[:8])) + (", ..." if len(k) > 8 else "")
        raise ValueError(f"{len(k)} of {n} rows have no {name} label (rows {rows})")
    return np.asarray(labels)


def host_key(host, n=None, *, zero_is_missing=None):
    """Host ids as text, with a name of its own for every row whose id is missing (is_missing, or masked), and a warning with their
    number.  Every fold, bootstrap and cluster error of the package goes through this.  n: rows there must be.

    0 is an id, unless at least 5 rows have it, more than 3 times as many as any other id (which then has at most 10): that is a
    table that writes 0 for "no host", as SNANA files do in HOSTGAL_OBJID.  Set zero_is_missing explicitly
    if the catalogue convention is known. With False a zero ID gets a reserved group label so that a later
    resampling step cannot mistake it for missing. Pass large IDs as strings or integers to preserve every digit: a
    float of magnitude 2^24 (float32) or 2^53 (float64) or larger raises ValueError."""
    # Converting pandas nullable Int64 or [int, nan] to a plain numpy array first rounds long IDs.
    check_float_ids(host, "host id")
    h = np.asarray(host, dtype=object)
    if h.ndim != 1 or (n is not None and len(h) != n):
        raise ValueError(f"host ids have shape {h.shape}, the sample has {n if n is not None else 'one id per'} rows")
    h = np.where(np.ma.getmask(host), None, h)
    h = np.array([_text(x) for x in h], dtype=str)
    u, gi, count = np.unique(h, return_inverse=True, return_counts=True)
    none, zero = np.array([is_missing(k) for k in u], bool), np.isin(u, ("0", "0.0"))
    most = count[~none & ~zero].max(initial=0)
    zero &= (count >= 5) & (count > 3 * most) & (most <= 10) if zero_is_missing is None else zero_is_missing
    miss = (none | zero)[gi]
    if miss.any():
        warnings.warn(f"{int(miss.sum())} of {len(h)} rows have no host id{' (0 is read as none)' if zero.any() else ''}: "
                      "each is treated as a host of its own", stacklevel=3)
        h = h.astype(object)
        prefix = "~no id, row "
        while any(k.startswith(prefix) for k in u):
            prefix = "~" + prefix
        h[miss] = [f"{prefix}{i}" for i in np.flatnonzero(miss)]
        h = h.astype(str)
    if zero_is_missing is not None and not zero_is_missing:
        for value in ("0", "0.0"):
            if value in u:
                alias = f"~host id {value}"
                while alias in u:
                    alias = "~" + alias
                h = np.where(h == value, alias, h)
    return h


def _grouped_host_key(host, n):
    """Decide whether zero is missing once, before splitting a catalogue into subsets."""
    h = host_key(host, n)
    # A real host 0 can look like a missing ID in one survey alone. Prefix every
    # key together so a later host_key call keeps the original bootstrap ordering.
    return np.char.add("host ", h) if "0" in h or "0.0" in h else h


def normal_name(s):
    """'SN 2011fe', 'sn2011fe', 'AT  2011fe' -> '2011fe'; '1234.0' -> '1234'.  Purely a string rule; survey ids pass through in
    lower case."""
    k = re.sub(r"\s+", " ", _text(s).lower())
    return re.sub(r"^(\d+)\.0+$", r"\1", re.sub(r"^(sn|at)[-_ ]?(?=\d{4})", "", k))


def _positions(ra, dec, radius):
    """Rows with a position on the sky.  RA may be written 0 to 360 or -180 to 180; (0, 0) and equal negative values (-9, -9)
    are codes for none."""
    if not 0 <= radius <= 180 * 3600:
        raise ValueError("radius must be in arcsec between 0 and 648000")
    return np.flatnonzero((ra >= -180) & (ra <= 360) & (np.abs(dec) <= 90) & ~((ra <= 0) & (ra == dec)))


def merge_supernovae(t, names=("name",), ra="ra", dec="dec", z="z", radius=2.0, dz=0.02, peak=None, dt=35.0, survey=None, z_err=None):
    """Give every row an sn_id, shared by rows of the same physical supernova.

    Rows join on a shared normalised name (give survey= for multiple surveys so numeric ids stay local to one survey),
    even when other columns disagree. Inspect conflicts before using those matches. Position matches require
    valid degrees (RA 0 to 360 or -180 to 180, Dec -90 to 90) within radius arcsec, nearest pairs first, provided the
    redshifts agree to dz and, if a peak date column is given, the dates to dt days: one galaxy can host two supernovae.  The
    two whole groups must agree, so a row without a date cannot link two supernovae whose dates differ.
    z_err names a column of redshift errors. Ignore nonpositive and nonfinite errors. For redshifts with 3 z_err above dz,
    compare every pair across the two groups within max(dz, 3 times the joint error). The more precise redshifts also
    have to agree as a group within dz. Give peak too: two supernovae of one distant galaxy can lie within the radius.
    Returns (table with sn_id, report). report['refused_pairs'] are neighbours kept apart. report['refused_details'] gives
    their zero-based row numbers, separation, absolute differences, pairwise redshift limit and reason. A 'group' reason
    means another member prevented the join. report['conflicts'] lists groups to review for position (5 arcsec), redshift
    (0.01 for precise redshifts or a failed pairwise test for uncertain ones), date (dt) or an ambiguous match.
    """
    if "sn_id" in t:
        raise ValueError("rename the original sn_id column before assigning merged sn_id values")
    if not (dz >= 0 and dt >= 0):
        raise ValueError("dz and dt must be non-negative")
    t = t.reset_index(drop=True).copy()
    n = len(t)
    par, members = list(range(n)), {i: [i] for i in range(n)}
    nan = np.full(n, np.nan)
    zz, tt = floats(t[z]) if z in t else nan, floats(t[peak]) if peak else nan
    ez = floats(t[z_err]) if z_err else np.zeros(n)
    ez = np.where(np.isfinite(ez) & (ez > 0), ez, 0.0)
    uncertain = 3 * ez > dz
    exact = np.where(uncertain, np.nan, zz)
    photo = uncertain.any()
    alpha, delta = floats(t[ra]), floats(t[dec])

    def span(v, rows):
        v = v[rows]
        v = v[np.isfinite(v)]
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

    def z_limit(i, j):
        return max(dz, 3 * np.hypot(ez[i], ez[j])) if uncertain[i] or uncertain[j] else dz

    def photo_conflict(i, j):
        return (uncertain[i] or uncertain[j]) and abs(zz[i] - zz[j]) > z_limit(i, j)

    def grows(v, a, b, tol):
        # A spread already present in a named group is flagged for review separately.
        return span(v, a + b) > max(tol, span(v, a), span(v, b))

    def refusal(i, j, a, b):
        bad_z = abs(zz[i] - zz[j]) > z_limit(i, j)
        bad_date = abs(tt[i] - tt[j]) > dt
        if bad_z or bad_date or len(a) == len(b) == 1:
            return bad_z, bad_date, False
        # A very uncertain match can otherwise join two incompatible photometric redshifts.
        bad_z = grows(exact, a, b, dz) or (photo and any(photo_conflict(p, q) for p in a for q in b))
        bad_date = peak and grows(tt, a, b, dt)
        return bad_z, bad_date, True

    seen, by = {}, {"name": 0, "position": 0}
    sv = t[survey] if survey else None
    if sv is not None:
        check_float_ids(sv, "survey")
    for col in ((names,) if isinstance(names, str) else names):
        check_float_ids(t[col], col)
        for i, v in enumerate(t[col]):
            if is_missing(v):
                continue
            k = normal_name(v)
            if k.isdigit() and sv is not None:
                if is_missing(sv[i]):
                    continue
                k = (_text(sv[i]), k)
            if k in seen:
                by["name"] += join(seen[k], i)
            else:
                seen[k] = i
    ok = _positions(alpha, delta, radius)
    refused, ambiguous, xyz = {}, set(), np.full((n, 3), np.nan)
    if len(ok):
        xyz[ok] = unit_vectors(alpha[ok], delta[ok])
        pairs = ok[cKDTree(xyz[ok]).query_pairs(chord(radius), output_type="ndarray")]
        left, right = pairs.T
        dist = np.linalg.norm(xyz[left] - xyz[right], axis=1)
        for k in np.lexsort((right, left, dist)):
            i, j = int(left[k]), int(right[k])
            a, b = find(i), find(j)
            if a == b:
                continue
            bad_z, bad_date, group = refusal(i, j, members[a], members[b])
            if bad_z or bad_date:
                if group:
                    ambiguous.update((i, j))
                prefix = "group " if group else ""
                why = ", ".join(prefix + key for key, hit in (("redshift", bad_z), ("date", bad_date)) if hit)
                refused[i, j] = (float(chord_to_arcsec(dist[k])), abs(zz[i] - zz[j]), z_limit(i, j), abs(tt[i] - tt[j]), why)
            else:
                by["position"] += join(a, b)
    root = np.array([find(i) for i in range(n)])
    t["sn_id"] = pd.factorize(root, sort=True)[0]
    torn = {find(k) for k in ambiguous}
    refused_pairs = sorted(refused)
    details = pd.DataFrame([(i, j, *refused[i, j]) for i, j in refused_pairs],
                           columns=["i", "j", "sep_arcsec", "delta_z", "z_limit", "delta_days", "reason"])
    bad = []
    for r, m in members.items():   # roots retain their original row order
        if len(m) == 1 and r not in torn:
            continue
        x = xyz[m]
        x = x[np.isfinite(x[:, 0])]
        s = max((float(chord_to_arcsec(np.linalg.norm(x - q, axis=1).max())) for q in x), default=0.0)
        w, d = span(exact, m), span(tt, m)
        mismatch = max((abs(zz[i] - zz[j]) for i in m for j in m if i < j and photo_conflict(i, j)), default=0.) if photo else 0.
        why = [k for k, hit in (("position", s > 5), ("redshift", w > 0.01 or mismatch > 0), ("date", d > dt),
                                ("a row also matches another supernova", r in torn)) if hit]
        if why:
            bad.append(dict(sn_id=int(t.sn_id[r]), rows=sorted(m), max_sep=s, dz=max(w, mismatch), dt=d, reason=", ".join(why)))
    return t, dict(rows=n, supernovae=int(t.sn_id.nunique()), joined=by, refused_pairs=refused_pairs, refused_details=details,
                   conflicts=pd.DataFrame(bad, columns=["sn_id", "rows", "max_sep", "dz", "dt", "reason"]))


def crossmatch(a, b, radius=1.0, ra="ra", dec="dec"):
    """Nearest row of b for each row of a.  Returns (index into b or -1, separation in arcsec, number of b rows inside radius).
    A missing position, also one written (0, 0), or one out of range (RA 0 to 360 or -180 to 180, Dec -90 to 90 degrees) matches
    nothing: -1, nan, 0."""
    out = np.full(len(a), -1), np.full(len(a), np.nan), np.zeros(len(a), int)
    (ax, ay), (bx, by) = ((floats(t[ra]), floats(t[dec])) for t in (a, b))
    p, q = _positions(ax, ay, radius), _positions(bx, by, radius)
    if not len(p) or not len(q):
        return out
    tree, u = cKDTree(unit_vectors(bx[q], by[q])), unit_vectors(ax[p], ay[p])
    d, j = tree.query(u)
    limit = chord(radius)
    out[0][p], out[1][p] = np.where(d <= limit, q[j], -1), np.where(d <= limit, chord_to_arcsec(d), np.nan)
    out[2][p] = tree.query_ball_point(u, limit, return_length=True)
    return out


def validation_groups(sn_id, host, *, zero_is_missing=None):
    """Link repeated records of one physical SN and all SNe in one galaxy for resampling.

    Use reviewed sn_id from merge_supernovae and a common host ID system. Conflicting
    assignments keep both hosts together. Missing IDs create no links. Zero is a valid
    sn_id. This does not remove the extra weight of duplicate measurements in a fit.
    """
    check_float_ids(sn_id, "sn_id")
    sn = np.asarray(sn_id, dtype=object)
    if sn.ndim != 1:
        raise ValueError("give one sn_id per row")
    sn = np.where(np.ma.getmask(sn_id), None, sn)
    h = host_key(host, len(sn), zero_is_missing=zero_is_missing)
    parent = list(range(len(h)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ids in (sn, h):
        first = {}
        for i, value in enumerate(ids):
            if not is_missing(value):
                j = first.setdefault(_text(value), i)
                parent[root(i)] = root(j)
    return np.array([f"group:{root(i)}" for i in range(len(h))], dtype=str)


def host_folds(host, n_folds=5, seed=0):
    """Keep hosts together, using at most n_folds folds. For multiple releases pass validation_groups as host."""
    if not isinstance(n_folds, (int, np.integer)) or n_folds < 2:
        raise ValueError("n_folds must be an integer of at least two")
    u, gi = np.unique(host_key(host), return_inverse=True)
    if len(u) < 2:
        raise ValueError("cross-validation needs at least two independent groups")
    f = np.arange(len(u)) % n_folds
    np.random.default_rng(seed).shuffle(f)
    return f[gi]

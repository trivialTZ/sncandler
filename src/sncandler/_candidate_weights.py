"""Ordering and probability accounting for the exported host alternatives."""

import json
import math

import numpy as np
import pandas as pd

from ._arrays import floats


SAVED = 4
# Allow a round trip through single-precision probabilities in an input table.
_ROUND = 2 * np.finfo(np.float32).eps


def ranked(pairs):
    """A named runner-up from another catalogue may have been appended last."""
    return sorted(pairs, key=lambda pair: -pair[0])


def probability(x, name):
    try:
        if np.ndim(x):
            raise ValueError
        x = float(x)
        if 0 <= x <= 1:
            return x
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{name} must be a probability in [0, 1]")


def options(n_other, p_review, allocation):
    if isinstance(n_other, bool) or not isinstance(n_other, (int, np.integer)) or not 0 <= n_other < np.iinfo(np.intp).max:
        raise ValueError("n_other must be a nonnegative integer")
    if allocation not in ("all", "selected"):
        raise ValueError("allocation must be 'all' or 'selected'")
    if p_review is not None:
        probability(p_review, "p_review")
    return int(n_other)


def _entries(raw):
    if not isinstance(raw, str):
        if raw is None or raw is pd.NA or isinstance(raw, (float, np.floating)) and np.isnan(raw):
            return []
        raise ValueError("others must contain a JSON list")
    try:
        rows = json.loads(raw) if raw.strip() else []
        if not isinstance(rows, list):
            raise ValueError
        pairs = [(float(o["light"]), o) for o in rows]
        if any(not math.isfinite(w) or w < 0 for w, o in pairs):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("others must be a list of galaxies with finite nonnegative light") from exc
    return ranked(pairs)


def distribute(raw, tail, n_other, allocation, ph, pn):
    """Return displayed alternatives, weights, and probability outside the list before redistribution."""
    if not np.isnan(ph):
        probability(ph, "p_host")
    if not np.isnan(pn):
        probability(pn, "p_none")
    if ph + pn > 1 + _ROUND:
        raise ValueError("p_host and p_none cannot add up to more than one")
    pairs = _entries(raw)
    known = True
    if tail is None or tail is pd.NA or isinstance(tail, (float, np.floating)) and np.isnan(tail):
        known = len(pairs) < SAVED
        if not known and allocation == "all":
            raise ValueError("missing other_light_tail for a possibly truncated list. Recompute the decisions")
        tail = 0.
    tail = float(tail)
    if not np.isfinite(tail) or tail < 0:
        raise ValueError("other_light_tail must be finite and nonnegative")
    selected = pairs[:n_other]
    lights = np.array([w for w, _ in selected], float)
    try:
        kept = math.fsum(lights)
        omitted = math.fsum([tail, *(w for w, _ in pairs[n_other:])])
        total = math.fsum((kept, omitted))
    except OverflowError as exc:
        raise ValueError("total candidate light must be finite") from exc
    rest = max(1. - ph - pn, 0.)
    outside = rest * (omitted / total if total else 1.) if known else np.nan
    norm = total if allocation == "all" else kept
    weights = (lights / norm if norm else np.zeros_like(lights)) * rest
    return [o for _, o in selected], weights, outside


def _indices(column):
    try:
        v = floats(column)
        if (v.ndim == 1 and np.isfinite(v).all() and (v >= 0).all() and
                (v < min(2**53, np.iinfo(np.intp).max)).all() and (v == np.floor(v)).all()):
            return v.astype(np.intp)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError("sn and slot must be nonnegative integer indices")


def slots(c):
    """Reject bad subscripts before conversion or assignment to a dense weight array."""
    i, k = _indices(c.sn), _indices(c.slot)
    if not c.kind.isin(("named", "other", "unseen")).all():
        raise ValueError("invalid candidate kind")
    if len(set(zip(i, k))) != len(i):
        raise ValueError("two rows for one slot of a supernova")
    if not np.array_equal(k == 0, c.kind.eq("named").to_numpy(bool)):
        raise ValueError("slot zero is reserved for the named galaxy")
    hidden = c.kind.eq("unseen").to_numpy(bool)
    if np.unique(i[hidden]).size != hidden.sum():
        raise ValueError("multiple unseen slots for one supernova")
    p = floats(c.p)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("candidate probabilities must lie in [0, 1] or be withheld")
    # Group by the validated indices. A filtered table may have gaps.
    if (pd.Series(p).groupby(i).sum() > 1 + _ROUND).any():
        raise ValueError("candidate probabilities cannot add up to more than one")
    return i, k, hidden, p

"""Row quality, probability support and tied-redshift bins for hostsed.same_footing."""
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from ._arrays import floats


def _text(v):
    return "" if v is None or v is pd.NA or (np.isscalar(v) and pd.isna(v)) else str(v).strip().lower()


def _flag(v):
    return _text(v) not in ("", "false", "0", "0.0")


def quality(table):
    """Conservative union of both grade representations in individual fit summaries."""
    def fields(row):
        g = row.get("grade")
        nested = g.get("logm") if isinstance(g, Mapping) else None
        grades = {_text(nested), _text(row.get("grade_logm"))} - {""}
        bad = bool(grades - {"weak", "ok"})
        limit = _flag(row.get("limit_only")) or _flag(row.get("norm_unresolved"))
        nodes = row.get("n_z")
        mixture = _text(row.get("distance_method")) == "redshift_mixture" or (_text(nodes) != "" and float(nodes) != 1.)
        return bad, limit, mixture, "weak" in grades, not grades

    keys = ["grade", "grade_logm", "limit_only", "norm_unresolved", "n_z", "distance_method"]
    records = table.reindex(columns=keys).to_dict("records")
    bad, limit, mixture, weak, ungraded = np.asarray([fields(row) for row in records], bool).reshape(-1, 5).T
    if not ungraded.all():
        bad = bad | ungraded
    return bad, limit, mixture, weak, ungraded


def shares(table):
    """Only the calibrated history and optical fits (or a known mixture) support the diagnostic."""
    def column(name):
        if name not in table:
            return np.full(len(table), "", dtype=object)
        return np.asarray([_text(v) for v in table[name]], dtype=object)

    prior, family = column("prior"), column("family")
    optical = prior == "optical"
    delayed = (family == "delayed") & ~optical
    ok = np.isin(prior, ["", "flat", "optical", "mixed", "auto"])
    ok &= np.isin(family, ["", "continuity", "delayed", "mixed"])
    given = floats(table.flat_share) if "flat_share" in table else np.full(len(table), np.nan)
    unknown = np.isnan(given)
    ok &= ~(unknown & (np.isin(prior, ["mixed", "auto"]) | (family == "mixed")))
    flat = np.where(unknown, (~optical).astype(float), given)
    ok &= (flat >= 0.) & (flat <= 1.) & (~optical | (flat == 0.)) & ((prior != "flat") | (flat == 1.))
    return np.where(ok, flat, np.nan), delayed


def probabilities(table, key, threshold, use):
    """Recognise both Python float and JSON string keys. Missing values have no substitute."""
    ans = np.full(len(table), np.nan)
    if key not in table:
        return ans
    for i in np.flatnonzero(use):
        mapping = table[key].iloc[i]
        if not isinstance(mapping, Mapping):
            continue
        for name, value in mapping.items():
            try:
                matches = not isinstance(name, (bool, np.bool_)) and float(name) == threshold
            except (TypeError, ValueError, OverflowError):
                matches = False
            if not matches or value is None or value is pd.NA:
                continue
            if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
                raise ValueError(f"invalid probability in {key} for row {i}")
            if np.isnan(value):
                continue
            if not 0. <= value <= 1. or (np.isfinite(ans[i]) and ans[i] != value):
                raise ValueError(f"invalid or conflicting probability in {key} for row {i}")
            ans[i] = value
    return ans


def automatic_edges(z, maximum, minimum):
    """Prefer balanced counts, never split equal redshifts or leave a bin below the stated minimum."""
    unique, sizes = np.unique(z, return_counts=True)
    if len(unique) < 2:
        return None
    cumulative = np.cumsum(sizes)
    for k in range(min(maximum, len(z) // minimum, len(unique)), 1, -1):
        # Last feasible cut at each rank, reserving enough rows for all later bins.
        last = []
        end = len(z)
        for _ in range(k - 1):
            j = np.searchsorted(cumulative, end - minimum, side="right") - 1
            if j < 0:
                break
            end = cumulative[j]
            last.append(j)
        if len(last) != k - 1 or end < minimum:
            continue
        start = 0
        edges = [unique[0]]
        for rank, stop in enumerate(reversed(last), 1):
            first = np.searchsorted(cumulative, start + minimum)
            j = first + np.argmin(abs(cumulative[first:stop+1] - len(z)*rank/k))
            start = cumulative[j]
            # The new bin includes its lower edge. Avoid midpoint rounding back to the left value.
            mid = .5 * unique[j] + .5 * unique[j+1]
            edges.append(mid if mid > unique[j] else unique[j+1])
        # Two distinct redshifts can be consecutive floating-point values.
        edges.append(unique[-1] if edges[-1] < unique[-1] else np.nextafter(unique[-1], np.inf))
        if np.all(np.diff(edges) > 0):
            return np.asarray(edges)
    return None

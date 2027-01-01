"""Read selected columns from local survey cutouts, preserving masks and exact identifiers."""
import numpy as np
import pandas as pd


def columns(rows, names, label, optional=()):
    """Accept pandas, Astropy and FITS record arrays. Convert only the requested fields."""
    if isinstance(rows, pd.DataFrame):
        keys = rows.columns
    elif hasattr(rows, "colnames"):
        keys = rows.colnames
    elif getattr(getattr(rows, "dtype", None), "names", None):
        keys = rows.dtype.names
    else:
        raise ValueError(f"{label} needs a local table with named columns")
    requested = set(names) | set(optional)
    selected = {}
    for name in keys:
        k = str(name).strip().lower()
        if k not in requested:
            continue
        if k in selected:
            raise ValueError(f"{label} has ambiguous column {k}")
        selected[k] = name
    missing = set(names) - selected.keys()
    if missing:
        raise ValueError(f"{label} needs {', '.join(sorted(missing))}")
    out = {}
    for key, name in selected.items():
        v = rows[name]
        if v.ndim != 1:
            raise ValueError(f"{label} needs a single value per row for {key}")
        if isinstance(v, pd.Series):
            if not isinstance(v.dtype, np.dtype) or v.dtype.isnative:
                out[key] = v.reset_index(drop=True)
                continue
        a = np.asarray(v)
        if not a.dtype.isnative:
            a = a.astype(a.dtype.newbyteorder("="))
        if np.ma.is_masked(v):
            a = np.where(np.ma.getmaskarray(v), None, a.astype(object))
        out[key] = a
    return pd.DataFrame(out)


def text(column):
    """Normalise padded ASCII from FITS without turning missing entries into labels."""
    if column.dtype.kind in "OS":
        column = column.map(lambda v: v.decode("ascii") if isinstance(v, bytes) else v)
    return column.astype("string").str.strip().fillna("")


def exact_ids(column, name):
    """Preserve digit strings. In particular do not guess the precision of CSV floats."""
    if column.dtype.kind == "f" and column.notna().any():
        raise ValueError(f"read {name} as text or integers")
    if column.dtype.kind == "O" and any(isinstance(x, (float, np.floating)) for x in column.dropna()):
        raise ValueError(f"read {name} as text or integers")
    ids = text(column)
    return ids.where(ids.str.fullmatch("[0-9]+") & ids.str.contains("[1-9]"), "")

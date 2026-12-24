"""Numeric inputs shared by geometry, measurement and inference."""
import numpy as np


def floats(v):
    """Return floats with nan for masked, pd.NA and None entries, including Astropy masks."""
    if hasattr(v, "to_numpy"):  # pandas nullable series, index, data frame or extension array
        return v.to_numpy(float, na_value=np.nan)
    mask = np.ma.getmask(v)
    if mask is not np.ma.nomask:
        a = np.asarray(v)
        v = np.where(mask, np.nan, a.astype(object) if a.dtype.kind in "SU" else a)
    try:
        return np.asarray(v, float)
    except TypeError:          # a list containing pd.NA
        import pandas as pd
        a = np.asarray(v, object)
        return np.where(pd.isna(a), np.nan, a).astype(float)


def strings(v):
    """Trim a catalogue text column and blank its masked or missing entries."""
    import pandas as pd
    a = np.asarray(v)
    return np.char.strip(np.where(np.ma.getmask(v) | pd.isna(a), "", a.astype(str)))


def column(v):
    """Coerce an (N, 1) table column to a vector, leaving scalars and explicit grids alone."""
    a = floats(v)
    return a[:, 0] if a.ndim == 2 and a.shape[1] == 1 else a


def median_nearest(values, size):
    """Median filter with edge replication, also when a dimension is shorter than the kernel."""
    from scipy.ndimage import median_filter
    if min(values.shape) >= size:
        return median_filter(values, size=size, mode="nearest")
    # Some SciPy versions return zeros when the window extends beyond both array ends.
    pad = size // 2
    extended = np.pad(values, pad, mode="edge")
    return median_filter(extended, size=size, mode="nearest")[(slice(pad, -pad),) * values.ndim]

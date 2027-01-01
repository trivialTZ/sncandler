"""One interpretation of PS1 DR2 Stack rows for catalogue searches and photometry."""
import numpy as np
import pandas as pd

from ._redshifts import positive_flag

BANDS = "grizy"
PHOT = [b + k for b in BANDS for k in ("KronMag", "KronMagErr", "PSFMag")]
COLUMNS = ["objID", "raStack", "decStack", "primaryDetection", "rKronRad", *PHOT]


def _ids(values):
    """Never use a float to recover a lost 64-bit object identifier."""
    try:
        # Require decimal strings here. Nullable integers and unlabelled rows are both fine.
        if pd.api.types.is_integer_dtype(values):
            return pd.array(values, dtype="Int64")
        s = values.astype("string").str.strip()
        if not (s.isna() | s.str.fullmatch("[0-9]+")).all():
            raise ValueError
        return pd.array(s, dtype="Int64")
    except (ValueError, OverflowError, TypeError):
        raise ValueError("PS1 objID must be an integer or a string of digits. Read the column as text.") from None


def _numbers(col):
    return pd.to_numeric(col, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def valid_magnitude(value):
    # Broad sanity limits only. Excludes missing codes and prevents overflow in the AB conversion.
    return (value > 0.) & (value < 40.)


def valid_error(value):
    return (value > 0.) & (value < 10.)


def truncated(t):
    return t is not None and (t.attrs.get("ps1_truncated", False)
                              or ("ps1_truncated" in t and positive_flag(t.ps1_truncated).any()))


def stack(t):
    """Geometric primaries at valid positions. Preserve conflicting entries for local review.

    Use the stack coordinates even when mean coordinates are also available. DR2 bestDetection
    is unreliable. Collapse exact repetitions of the fields we use only for an identified object.
    A conflict remains visible if a later spatial cut removes one of the rows.
    """
    if not isinstance(t, pd.DataFrame) or t.columns.has_duplicates:
        raise ValueError("ps1 needs a DataFrame with unique columns")
    if t.empty:
        return t.copy()
    if "primaryDetection" in t:
        t = t.loc[positive_flag(t.primaryDetection)]
    t = t.reset_index(drop=True).copy()
    x, y = ("raStack", "decStack") if {"raStack", "decStack"} & set(t) else ("ra", "dec")
    if x not in t or y not in t:
        raise ValueError("ps1 needs raStack and decStack or ra and dec in degrees")
    t["ra"], t["dec"] = _numbers(t[x]), _numbers(t[y])
    t = t[(t.ra >= 0.) & (t.ra < 360.) & (t.dec.abs() <= 90.)].copy()
    for key in PHOT:
        if key in t:
            a = _numbers(t[key])
            ok = valid_error(a) if key.endswith("Err") else valid_magnitude(a)
            t[key] = np.where(ok, a, np.nan)
    def r_column(key):
        k = "r" + key if "r" + key in t else key
        return _numbers(t[k]) if k in t else np.full(len(t), np.nan)

    mag, rad = r_column("KronMag"), r_column("KronRad")
    t["KronMag"] = np.where(valid_magnitude(mag), mag, np.nan)
    t["KronRad"] = np.where((rad > 0.) & np.isfinite(rad), rad, np.nan)
    if "is_star" in t:
        t["is_star"] = positive_flag(t.is_star)
    else:
        t["is_star"] = (t.KronMag < 21.) & (t.get("rPSFMag", np.nan) - t.KronMag < .05)
    t["ps1_conflict"] = positive_flag(t.ps1_conflict) if "ps1_conflict" in t else False
    if "objID" in t:
        t["objID"] = _ids(t.objID)
        t["objID"] = t.objID.where(t.objID > 0)
        if t.objID.duplicated().any():
            keys = ["objID", "ra", "dec", "KronMag", "KronRad", "is_star", *(k for k in PHOT if k in t)]
            # Retain a previously recorded conflict even if the corresponding pair has been sliced.
            t["ps1_conflict"] |= t.groupby("objID").ps1_conflict.transform("any").eq(True)
            t = t[t.objID.isna() | ~t.duplicated(keys)].copy()
            t["ps1_conflict"] |= t.objID.notna() & t.objID.duplicated(keep=False)
    return t.reset_index(drop=True)


def profiles(t):
    """Which rows can define a circular r-band profile."""
    if not len(t):
        return t
    return t[t.KronMag.notna() & t.KronRad.notna() & ~t.ps1_conflict].reset_index(drop=True)

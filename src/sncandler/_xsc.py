"""2MASS All-Sky XSC source flags shared by association and photometry.

https://irsa.ipac.caltech.edu/data/2MASS/docs/releases/allsky/doc/sec1_6c.html
https://irsa.ipac.caltech.edu/2MASS/download/allsky/format_xsc.html
"""
import re

import numpy as np
import pandas as pd


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("ascii", "replace")
    return str(value).strip()


def _bad_flag(value):
    return _text(value) in ("a", "z")


def rejected(cc, vc):
    """Reject fragments (lowercase z), artifacts and visually classified non-extended objects. Keep Z."""
    if np.ndim(cc) == 0:
        try:
            nonextended = float(vc) == 2.
        except (TypeError, ValueError):
            nonextended = False
        return _bad_flag(cc) or nonextended
    bad = pd.Series(cc, copy=False).map(_bad_flag).to_numpy(bool)
    return bad | pd.to_numeric(pd.Series(vc), errors="coerce").eq(2).fillna(False).to_numpy(bool)


def valid_mag(m):
    """XSC nulls may be zero in FITS or blank in a web catalogue."""
    return (m > 0.) & (m < 50.)


def photometry_match(frame, ra, dec, radius, match_arcsec):
    """Match a complete XSC cone around a measured galaxy before reading its total flux."""
    from . import sky
    from ._arrays import floats

    if not isinstance(frame, pd.DataFrame):
        raise ValueError("xsc needs a local DataFrame, possibly empty")
    if not len(frame):
        return None, "no_match", 0
    t = frame.rename(columns=lambda key: "dec" if str(key).lower() == "decl" else str(key).lower())
    if t.columns.has_duplicates:
        raise ValueError("duplicate XSC columns after normalising names")
    if not {"ra", "dec", "vc"} <= set(t) or not {"cc_flg", "cc"}.intersection(t):
        raise ValueError("XSC photometry needs ra, dec, vc and cc_flg or cc")
    ids = [k for k in ("designation", "2masx") if k in t]
    if len(ids) != 1:
        raise ValueError("XSC photometry needs one designation or 2MASX column")
    x, y = floats(t.ra), floats(t.dec)
    if not np.all((x >= 0.) & (x <= 360.) & (np.abs(y) <= 90.)):
        raise ValueError("invalid XSC coordinates")
    sep = sky.separation(ra, dec, x, y)
    # Include fragments and flagged objects when establishing uniqueness.
    # Excluding one could silently replace a rejected source by a neighbour.
    near = np.flatnonzero(sep <= radius)
    if len(near) != 1:
        return None, "xsc_ambiguous" if len(near) else "no_match", len(near)
    i = near[0]
    if sep[i] > match_arcsec:
        return None, "xsc_offset", 1
    name = _text(t[ids[0]].iloc[i])
    if not re.fullmatch(r"[0-9]{8}[+-][0-9]{7}[A-Z]*", name):
        raise ValueError("invalid XSC designation")
    row = {k: t[k].iloc[i] for k in t}
    try:
        vc = float(row["vc"])
    except (ValueError, TypeError):
        vc = np.nan
    flags = {_text(row[k]) for k in ("cc", "cc_flg") if k in row}
    if vc not in (-2, -1, 1, 2) or not flags <= {"0", "0.0", "a", "z", "Z"}:
        return None, "xsc_quality_unknown", 1
    row.update(designation=name, sep=float(sep[i]))
    return row, "ok", 1

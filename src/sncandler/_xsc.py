"""2MASS All-Sky XSC source flags shared by association and photometry.

https://irsa.ipac.caltech.edu/data/2MASS/docs/releases/allsky/doc/sec1_6c.html
https://irsa.ipac.caltech.edu/2MASS/download/allsky/format_xsc.html
"""
import numpy as np
import pandas as pd


def _bad_flag(value):
    if isinstance(value, bytes):
        value = value.decode("ascii", "replace")
    return str(value).strip() in ("a", "z")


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

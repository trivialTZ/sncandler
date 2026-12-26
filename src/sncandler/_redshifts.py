"""Which catalogue redshifts can serve as independent host spectra?"""
import numpy as np
import pandas as pd


# Keep nearby blueshifts, reject missing-value codes such as -9 and -99.
Z_MIN = -0.005
Z_MAX = 20            # and above it 99, 999 and 9999
DESI_DELTACHI2_MIN = 40


# Below this limit GLADE+ zhelio can track a flow-corrected distance even for flag 3.
# Of 38 nearby hosts, 10 differed from SIMBAD by more than 300 km/s, versus 0 of 13
# above 3000 km/s (checked 2026-12-17).
GLADE_ZMIN = 0.01


def positive_flag(values):
    """Recognize explicit true values in a boolean, numeric or CSV column."""
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
        return values.eq(1).fillna(False).astype(bool)
    return values.astype("string").str.strip().str.lower().isin(["true", "t", "1", "1.0"])


def ned_spectroscopic(flags, *, host=False):
    """The first character encodes the technique. The next two encode the method.

    https://ned.ipac.caltech.edu/Documents/Guides/Database
    """
    codes = flags.astype("string").str.strip().str.upper()
    spec = codes.str.startswith("S", na=False)
    if host:
        # SSN is inferred from supernova expansion. A trailing '?' marks a tentative measurement.
        spec &= ~codes.str.startswith("SSN", na=False) & ~codes.str.endswith("?", na=False)
    return spec.astype(bool)


def glade_spectroscopic(flags, z):
    """GLADE+ column 35 distinguishes spectroscopy (3) from distance (2) and photometry (1)."""
    mask = pd.to_numeric(flags, errors="coerce").eq(3) & pd.to_numeric(z, errors="coerce").ge(GLADE_ZMIN)
    return mask.fillna(False).astype(bool)


def host_spec_mask(table, *, default=False):
    """Select host spectra, including saved replies from older versions.

    A native flag can veto an old is_spec=True. An explicit False always stays False.
    Only a table known to contain spectra exclusively should default to True.
    """
    src = table.src.astype("string").str.strip().str.upper() if "src" in table else None
    if "is_spec" in table:
        use = positive_flag(table.is_spec)
        if default and src is not None:
            # Concatenating a compilation with a direct survey creates empty
            # is_spec cells on the direct rows. Preserve an explicit opt-out.
            use |= table.is_spec.isna() & src.isin(["SDSS", "DESI"])
    else:
        use = pd.Series(default or "zflag" in table or "f_dL" in table, index=table.index, dtype=bool)
    if "z" in table:
        z = pd.to_numeric(table.z, errors="coerce")
        use &= (np.isfinite(z) & z.gt(Z_MIN) & z.lt(Z_MAX)).fillna(False)
    # Saved or externally supplied survey rows may predate the online SQL cuts.
    for col in table:
        key = str(col).lower()
        if key in ("spectype", "class"):
            use &= ~table[col].astype("string").str.strip().str.upper().eq("STAR").fillna(False)
        elif key in ("zwarn", "zwarning"):
            use &= table[col].isna() | pd.to_numeric(table[col], errors="coerce").eq(0).fillna(False)
        elif src is not None and key in ("deltachi2", "zcat_primary"):
            ok = (positive_flag(table[col]) if key == "zcat_primary" else
                  pd.to_numeric(table[col], errors="coerce").gt(DESI_DELTACHI2_MIN).fillna(False))
            use &= ~src.eq("DESI").fillna(False) | table[col].isna() | ok
    # Direct SpecZ input can combine several archives. A native flag applies to its own rows.
    if "zflag" in table:
        ok = ned_spectroscopic(table.zflag, host=True)
        if src is not None:
            ok |= table.zflag.isna() & src.isin(["SDSS", "DESI", "GLADE", "GLADE+"])
        use &= ok
    if "f_dL" in table:
        ok = glade_spectroscopic(table.f_dL, table.z)
        if src is not None:
            ok |= table.f_dL.isna() & src.isin(["SDSS", "DESI", "NED"])
        use &= ok
    return use

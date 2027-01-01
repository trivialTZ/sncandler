"""Which catalogue redshifts can serve as independent host spectra?"""
import numpy as np
import pandas as pd


# Keep nearby blueshifts, reject missing-value codes such as -9 and -99.
Z_MIN = -0.005
Z_MAX = 20            # and above it 99, 999 and 9999
DESI_DELTACHI2_MIN = 40
SOUTHERN_LOCAL_Z = .002


# Below this limit GLADE+ zhelio can track a flow-corrected distance even for flag 3.
# Of 38 nearby hosts, 10 differed from SIMBAD by more than 300 km/s, versus 0 of 13
# above 3000 km/s (checked 2026-12-17).
GLADE_ZMIN = 0.01


def spectrum_review(z, source, state, recorded="", *, flags=()):
    """Why a recorded spectrum must not become an automatic redshift. Accept earlier CSV rows."""
    def text(value):
        return "" if pd.isna(value) else str(value).strip()

    if text(recorded):
        return text(recorded)
    src = text(source).lower()
    if "sn_pedigree" in src or src.startswith("sn_"):
        return "sn_pedigree"
    if src in ("2mrs/6", "2mrs/6dfgs"):
        return "unverified_6df"
    if "discordant_spectra" in flags:
        return "discordant_spectra"
    # Q4 includes genuine nearby galaxies. Preserve the spectrum and position,
    # but do not take this single very low velocity as the distance redshift.
    if src.startswith("6dfgs") and pd.notna(z) and Z_MIN < float(z) < SOUTHERN_LOCAL_Z:
        return "nearby_6df"
    for key in ("ambiguous", "inconsistent", "uncertain"):
        if text(state) == key or "z_" + key in flags:
            return "z_" + key
    return ""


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


# Huchra et al. 2012, Table 3 column 27. The catalogue includes measurements from other surveys.
MRS_CODES = frozenset("CDFNMOS6")


def mrs_origin(values):
    """Recover the single-character origin code after a CSV inferred 6 or 6.0 as numeric."""
    code = values.astype("string").fillna("").str.strip().str.upper()
    return code.mask(pd.to_numeric(code, errors="coerce").eq(6).fillna(False), "6")


def mrs_spectrum(code):
    """A 6dFGS copy has no native quality fields. Use the checked direct entry where available."""
    return code.isin(MRS_CODES - {"6"})


def mrs_error(values):
    """2MRS e_cz is in km/s. Leave the three-digit field maximum unassigned for review."""
    from .sky import C_KMS
    e = pd.to_numeric(values, errors="coerce").astype(float)
    return e.where((e > 0.) & (e < 999.)) / C_KMS


# These labels refer specifically to the two VizieR best-redshift catalogues.
# Keep the native columns so a stale is_spec flag cannot override catalogue quality.
SOUTHERN_FIELDS = {"6dFGS": ("cz", "e_cz", "r_cz", "q_cz", "Nz", "f_cz"), "2dFGRS": ("q_z",)}
DIRECT_SURVEYS = ("DESI", "SDSS", "6DFGS", "2DFGRS")


def southern_quality(table, survey, *, review_only=False):
    """Recheck native quality. An otherwise valid Q3 measurement is for inspection only."""
    from .sky import C_KMS

    if not {"ra", "dec", "z", *SOUTHERN_FIELDS[survey]} <= set(table):
        return pd.Series(False, index=table.index)

    def number(key):
        return pd.to_numeric(table[key], errors="coerce").astype(float)

    position = number("ra").between(0., 360.) & number("dec").between(-90., 90.)
    z = number("z")
    if survey == "2dFGRS":
        # Quality alone also selects stars. Withhold the near-zero region for inspection.
        quality = number("q_z").isin([3] if review_only else [4, 5])
        return position & quality & (z >= SOUTHERN_LOCAL_Z) & (z < Z_MAX)
    count, error = number("Nz"), number("e_cz")
    consistent = np.isclose(z, number("cz") / C_KMS, rtol=0, atol=1.e-12)
    # The low four f_cz bits mark disagreements. Repeated observations can
    # still be useful, but accepting them calls for inspecting the spectra.
    flags = number("f_cz").isin(range(0, 128, 16))
    return (position & number("r_cz").eq(126) & number("q_cz").eq(3 if review_only else 4) & flags
            & np.isfinite(count) & (count >= 1) & (count == np.floor(count))
            & np.isfinite(error) & (error > 0) & (z > Z_MIN) & (z < Z_MAX) & consistent)


def spectrum_columns(table):
    """Preserve native DESI and SDSS classes and redshift errors in normalised rows.

    Mixed tables can have both CLASS and SPECTYPE, or both Z_ERR and
    ZERR. Resolve each row independently. A QSO cannot supply the
    galaxy-only evidence that moves a host to a different nucleus.
    """
    fields = {}
    for col in table:
        key = str(col).strip().lower()
        if key in ("class", "spectype") and col != "spectype":
            s = table[col].astype("string").str.strip().str.upper()
            old = fields.get("spectype", table.get("spectype"))
            if old is not None:
                s = old.astype("string").fillna(s).mask(s.eq("QSO").fillna(False), "QSO")
            fields["spectype"] = s
        elif key in ("zerr", "z_err") and col != "z_err":
            e = pd.to_numeric(table[col], errors="coerce").astype(float)
            old = fields.get("z_err", table.get("z_err"))
            fields["z_err"] = e if old is None else pd.to_numeric(old, errors="coerce").astype(float).fillna(e)
    return table.assign(**fields) if fields else table


def host_spec_mask(table, *, default=False):
    """Select host spectra, including saved replies from older versions.

    A native flag can veto an old is_spec=True. An explicit False always stays False.
    Only a table known to contain spectra exclusively should default to True.
    An omitted native quality column is allowed in preselected tables.
    A null flag in a supplied native column fails that survey's cut.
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
    # A union may contain both the FITS and SQL spellings of a flag.
    # At least one spelling must be filled for the relevant survey, and
    # any explicit failure vetoes the row even when another spelling passes.
    supplied = {}
    for col in table:
        key = str(col).strip().lower()
        v = table[col]
        if key in ("spectype", "class"):
            kind = v.astype("string").str.strip().str.upper()
            use &= ~kind.eq("STAR").fillna(False)
            if src is not None:
                use &= ~src.isin(["DESI", "SDSS"]) | kind.isna() | kind.isin(["GALAXY", "QSO"])
            continue
        if key in ("zwarn", "zwarning"):
            survey = "DESI" if key == "zwarn" else "SDSS"
            use &= v.isna() | pd.to_numeric(v, errors="coerce").eq(0).fillna(False)
        elif src is not None and key in ("specprimary", "scienceprimary"):
            survey, key = "SDSS", "specprimary"
            use &= ~src.eq(survey).fillna(False) | v.isna() | positive_flag(v)
        elif src is not None and key in ("deltachi2", "zcat_primary", "objtype"):
            survey = "DESI"
            if key == "deltachi2":
                delta = pd.to_numeric(v, errors="coerce")
                ok = np.isfinite(delta) & delta.gt(DESI_DELTACHI2_MIN)
            elif key == "objtype":
                ok = v.astype("string").str.strip().str.upper().eq("TGT")
            else:
                ok = positive_flag(v)
            use &= ~src.eq(survey).fillna(False) | v.isna() | ok.fillna(False)
        else:
            continue
        if src is not None:
            supplied[survey, key] = supplied.get((survey, key), False) | v.notna()
    for (survey, _), present in supplied.items():
        use &= ~src.eq(survey).fillna(False) | present
    # Direct SpecZ input can combine several archives. A native flag applies to its own rows.
    if src is not None:
        use &= ~src.isin(["2MRS/6", "2MRS/6DFGS"])
        if "mrs_code" in table:
            use &= ~src.eq("2MRS").fillna(False) | mrs_spectrum(mrs_origin(table.mrs_code))
        for label in SOUTHERN_FIELDS:
            native = src.eq(label.upper()).fillna(False)
            if native.any():
                use &= ~native | southern_quality(table, label)
    if "zflag" in table:
        ok = ned_spectroscopic(table.zflag, host=True)
        if src is not None:
            ok |= table.zflag.isna() & src.isin([*DIRECT_SURVEYS, "GLADE", "GLADE+"])
        use &= ok
    if "f_dL" in table:
        ok = glade_spectroscopic(table.f_dL, table.z)
        if src is not None:
            ok |= table.f_dL.isna() & src.isin([*DIRECT_SURVEYS, "NED"])
        use &= ok
    return use

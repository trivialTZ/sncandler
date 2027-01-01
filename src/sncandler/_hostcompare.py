"""Paired host decisions on the same targets. No archive access or probability updates."""
import numpy as np
import pandas as pd

from . import sky
from ._arrays import check_float_ids
from ._redshifts import Z_MAX, Z_MIN, positive_flag


def _keys(t, key):
    if not isinstance(t, pd.DataFrame) or t.columns.has_duplicates or key not in t:
        raise ValueError("each table needs unique columns and a common key")
    v = t[key]
    if v.isna().any() or v.astype("string").str.strip().eq("").any() or not v.is_unique:
        raise ValueError("the key must identify each transient exactly once, without blanks")
    if any(isinstance(x, (bool, np.bool_, np.timedelta64)) or not isinstance(x, (str, int, np.integer)) for x in v.array):
        raise ValueError("use a text or integer key to align the two reductions")
    # Combining signed and unsigned indices can promote both to float64,
    # even during membership tests. Keep integer keys exact and distinct
    # from their textual representations throughout both alignments.
    return pd.Index([x if isinstance(x, str) else int(x) for x in v.array], dtype=object, name=key)


def _text(t, name):
    if name in t:
        return t[name].astype("string").fillna("").str.strip()
    return pd.Series("", dtype="string", index=t.index)


_NON_MEASUREMENTS = (bool, np.bool_, np.timedelta64, complex, np.complexfloating, np.datetime64, pd.Timestamp, pd.Timedelta)


def _number(t, name):
    """Do not interpret a flag, timestamp or the real part of a complex number as a measurement."""
    if name not in t:
        return np.full(len(t), np.nan)
    series = t[name]
    if series.dtype.kind in "bcmM":
        return np.full(len(t), np.nan)
    if series.dtype.kind == "O":
        bad = np.fromiter((isinstance(v, _NON_MEASUREMENTS) for v in series.array), bool, count=len(series))
        if bad.any():
            series = series.mask(bad)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _ids(t):
    # A JavaScript number or a floating CSV column may already have lost the low bits.
    ids = []
    if "host_source_id" in t:
        check_float_ids(t.host_source_id, "host_source_id")
    for x in t["host_source_id"].array if "host_source_id" in t else [None] * len(t):
        if pd.isna(x) or not str(x).strip():
            ids.append(pd.NA)
        elif isinstance(x, (float, np.floating)):
            if not np.isfinite(x) or x != int(x):
                raise ValueError("read host_source_id as text to preserve the exact profile")
            ids.append(str(int(x)))
        else:
            ids.append(str(x).strip())
    return pd.Series(ids, index=t.index, dtype="string")


def _same_inputs(a, b):
    if {"ra", "dec"} & (set(a) | set(b)):
        if not {"ra", "dec"} <= set(a) & set(b):
            raise ValueError("supply transient ra and dec in both reductions")
        sep = sky.separation(_number(a, "ra"), _number(a, "dec"), _number(b, "ra"), _number(b, "dec"))
        if not np.all(np.isfinite(sep) & (sep <= .001)):
            raise ValueError("transient positions differ by more than 0.001 arcsec or are invalid")
    for k in ("z", "z_err"):
        for t in (a, b):
            if (_text(t, k).ne("") & ~np.isfinite(_number(t, k))).any():
                raise ValueError(f"invalid transient {k}")
        if not np.allclose(_number(a, k), _number(b, k), rtol=0., atol=1.e-10, equal_nan=True):
            raise ValueError(f"transient {k} differs between reductions")


def _side(t, out, tag):
    status = _text(t, "status")
    if not status.isin(["ok", "no_host", "incomplete", "error"]).all():
        raise ValueError("expected a find_hosts status in each row")
    named = status.eq("ok")
    ra, dec = _number(t, "host_ra"), _number(t, "host_dec")
    if (named & ~(np.isfinite(ra) & (np.abs(dec) <= 90))).any():
        raise ValueError("a selected host needs a valid position")
    out[tag + "_status"] = status
    out[tag + "_layer"] = _text(t, "ls_layer")
    out[tag + "_source_id"] = _ids(t).where(named)
    out[tag + "_class"] = _text(t, "host_class")
    out[tag + "_review"] = _text(t, "review_flags")
    gap = status.isin(["incomplete", "error"]) | _text(t, "down").str.contains(r"(?:^|\|)(?:ls|ls_centre|error)(?:\||$)")
    return named, ra, dec, gap


def _mag(t, band):
    if "host_r_proxy" not in t:
        return np.full(len(t), np.nan)
    raw = _number(t, "host_flux_" + band)
    valid = _text(t, "host_r_proxy").eq("").to_numpy(bool) & np.isfinite(raw) & (raw > 0)
    return -2.5 * np.log10(np.where(valid, raw, np.nan))


def _size_comparison(a, b, out, eligible, limit):
    """Compare measured Tractor radii. The association ellipse may have a size floor."""
    profiles = []
    for tag, side in (("primary", a), ("alternate", b)):
        kind = _text(side, "host_type")
        extended = kind.isin(["EXP", "DEV", "REX", "SER"])
        measured = extended & out[tag + "_status"].eq("ok") & _text(side, "host_catalog").eq("LS")
        radius = _number(side, "host_r_half")
        out[tag + "_r_half"] = np.where(measured & np.isfinite(radius) & (radius > 0), radius, np.nan)
        profiles.append(extended.astype("boolean").where(extended | kind.eq("PSF")))
    out["resolution_changed"] = profiles[0].ne(profiles[1]).where(eligible)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        ratio = out.primary_r_half / out.alternate_r_half
        factor = np.maximum(ratio, 1. / ratio)
    out["r_half_ratio"] = ratio.where(eligible & np.isfinite(ratio) & ratio.gt(0))
    return eligible & factor.gt(limit * (1. + 1.e-12))


def _wise_comparison(a, b, out, eligible, limit):
    """Signed flux differences on distinct, positionally matched profiles, including non-detections."""
    large = np.zeros(len(out), dtype=bool)
    overlap = pd.Series(pd.NA, index=out.index, dtype="boolean")
    count = np.zeros(len(out), dtype=int)
    for band in ("w1", "w2"):
        key = "host_flux_" + band
        x, y = _number(a, key), _number(b, key)
        ex, ey = _number(a, key + "_err"), _number(b, key + "_err")
        ok = eligible & np.isfinite(x) & np.isfinite(y) & np.isfinite(ex) & np.isfinite(ey) & (ex > 0) & (ey > 0)
        # The same 5% floor as the default SED fit, once per quoted measurement.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scale = np.hypot(np.hypot(ex, .05 * x), np.hypot(ey, .05 * y))
            delta = (x - y) / scale
        ok &= np.isfinite(delta) & np.isfinite(scale)
        out[band + "_pull"] = np.where(ok, delta, np.nan)
        count += ok
        large |= ok & (np.abs(delta) > limit)
        for t in (a, b):
            frac = _number(t, "host_fracflux_" + band)
            valid = ok & np.isfinite(frac) & (frac >= 0.)
            overlap.loc[valid & overlap.isna().to_numpy()] = False
            overlap.loc[valid & (frac > .5)] = True
    out["wise_bands"] = count
    out["wise_overlap"] = overlap
    return large


def compare_reductions(primary, alternate, *, key="name", match_arcsec=1.5, mag_limit=.5, z_limit=.001, wise_limit=3., size_limit=2.):
    """Compare two find_hosts DataFrames. Return a review table in primary order.

    Use the same transient inputs and rules for each run. Choose different Legacy Surveys layers.
    The key must be unique in each table and identify exactly the same targets. If provided, transient
    positions must agree to 0.001 arcsec. Read IDs as text. Failed searches stay distinct from no_host.
    No result is promoted or reweighted. The reductions can use the same exposures.

    centre describes the selected positions, even if an identification is doubtful. When both are
    LS profiles at most match_arcsec apart, compare positive measured extinction-corrected light.
    Blank r proxies are required in both tables. A repeated LS profile cannot supply a second flux.
    Differences are primary minus alternate, in magnitudes and raw spectroscopic redshift respectively.
    A magnitude change >= mag_limit in r or g-r, or a redshift difference > z_limit, is a reason
    to inspect the inputs. factor_three refers to r light alone. Missing measurements stay NaN.

    For two close LS profiles with distinct catalogue IDs, compare measured half-light
    radii for extended fits. r_half_ratio is primary divided by alternate. A factor
    above size_limit in either direction prompts review. resolution_changed marks a
    switch between an extended profile and a PSF. Unknown types stay unclassified.

    For each measured W1 and W2 band on two distinct identified profiles, w1_pull and w2_pull
    divide the signed flux difference by the quadrature sum of statistical errors and a 5% floor
    per side. |pull| > wise_limit flags a difference for inspection. Shared exposures prevent a
    significance interpretation. wise_bands counts comparable bands. wise_overlap reports whether
    any reported FRACFLUX in those bands exceeds 0.5, missing if no comparison has that diagnostic.
    """
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a column name")
    for k, v in (("match_arcsec", match_arcsec), ("mag_limit", mag_limit), ("z_limit", z_limit), ("wise_limit", wise_limit)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be a finite positive number")
    if (isinstance(size_limit, (bool, np.bool_, np.timedelta64))
            or not isinstance(size_limit, (int, float, np.integer, np.floating))
            or not 1 < size_limit < np.inf):
        raise ValueError("size_limit must be a finite factor greater than one")
    left, right = _keys(primary, key), _keys(alternate, key)
    order = right.get_indexer(left)
    if len(left) != len(right) or (order < 0).any():
        raise ValueError("the two tables must contain the same transient keys")
    a, b = primary.reset_index(drop=True), alternate.iloc[order].reset_index(drop=True)
    _same_inputs(a, b)
    out = pd.DataFrame(index=a.index)
    x, ra, dec, lost_x = _side(a, out, "primary")
    y, rb, db, lost_y = _side(b, out, "alternate")
    both = x & y
    sep = np.where(both, sky.separation(ra, dec, rb, db), np.nan)
    close = both & (sep <= match_arcsec)
    out["centre"] = np.select([close.to_numpy(bool), both.to_numpy(bool), x.to_numpy(bool), y.to_numpy(bool)],
                              ["close", "separated", "primary_only", "alternate_only"], default="neither")
    out["separation_arcsec"] = sep
    good = ["firm", "fair"]
    out["both_credible"] = both & out.primary_class.isin(good) & out.alternate_class.isin(good)
    out["both_ls"] = both & _text(a, "host_catalog").eq("LS") & _text(b, "host_catalog").eq("LS")
    first, second = out.primary_source_id, out.alternate_source_id
    numeric = first.str.fullmatch(r"[0-9]+", na=False) & second.str.fullmatch(r"[0-9]+", na=False)
    # LS IDs are integers. Preserve the supplied strings but compare any
    # zero-padded aliases exactly, without converting through floating point.
    same = first.eq(second).where(~numeric, first.str.lstrip("0").eq(second.str.lstrip("0")))
    out["same_profile"] = out.both_ls & same.fillna(False)
    compare = close & out.both_ls & ~out.same_profile
    dr = np.where(compare, _mag(a, "r") - _mag(b, "r"), np.nan)
    out["delta_r_mag"] = dr
    out["delta_gr_mag"] = _mag(a, "g") - _mag(b, "g") - dr
    out["factor_three"] = np.abs(dr) >= 2.5 * np.log10(3.) - 1.e-12
    identified = (compare & numeric).to_numpy(bool)
    size = _size_comparison(a, b, out, identified, size_limit)
    wise = _wise_comparison(a, b, out, identified, wise_limit)
    za, zb = _number(a, "host_zspec"), _number(b, "host_zspec")
    valid = (za > Z_MIN) & (za < Z_MAX) & (zb > Z_MIN) & (zb < Z_MAX)
    out["delta_zspec"] = np.where(close & valid, za - zb, np.nan)
    zr = _text(a, "host_zspec_review").ne("") | _text(b, "host_zspec_review").ne("")
    flags = pd.Series("", index=out.index, dtype="string")
    # Decimal equality at the limits should not depend on subtraction roundoff.
    mag_cut, z_cut = mag_limit * (1. - 1.e-12), z_limit * (1. + 1.e-12)
    for condition, reason in [(lost_x | lost_y, "coverage"), (x ^ y, "one_sided"), (both & ~close, "centre_difference"),
                              (out.same_profile, "same_profile"), (np.abs(dr) >= mag_cut, "r_difference"),
                              (out.delta_gr_mag.abs() >= mag_cut, "colour_difference"), (wise, "wise_difference"),
                              (size, "size_difference"), (out.resolution_changed, "resolution_change"),
                              (out.delta_zspec.abs() > z_cut, "spectrum_difference"), (zr, "spectrum_review")]:
        flags.loc[condition] += "|" + reason
    out["comparison_flags"] = flags.str.lstrip("|")
    if key in out:
        raise ValueError("key conflicts with a comparison output, please rename it")
    out.insert(0, key, a[key])
    return out

def _mass_bounds(t, key="host_logm"):
    """Limits supersede any point columns left over in an updated table."""
    bounds = []
    for suffix in ("_upper", "_upper_tot", "_grid_upper"):
        b = _number(t, key + suffix)
        bounds.append(np.where((b > 0) & (b < 20), b, np.nan))
    if key.endswith("_pz"):
        bounds[2].fill(np.nan)
    unresolved = positive_flag(_text(t, key + "_norm_unresolved")).to_numpy(bool)
    bounds[0][unresolved] = bounds[1][unresolved] = np.nan
    limited = unresolved | np.isfinite(bounds[0]) | np.isfinite(bounds[1]) | np.isfinite(bounds[2])
    if key + "_limit_only" in t:
        limited |= positive_flag(t[key + "_limit_only"]).to_numpy(bool)
    return limited, unresolved, *bounds


def _mass_rows(t, key, index, order):
    """Convert exact profile IDs before adding empty rows, which could force them through float."""
    from .hostsed import _exact_ls_id, _exact_ps1_id

    if not any("host_logm" + suffix in t for suffix in ("", "_limit_only", "_upper", "_upper_tot", "_norm_unresolved", "_grid_upper")):
        raise ValueError("both tables require host_logm or mass limits")
    for col in ("host_ra", "host_dec"):
        if col not in t:
            raise ValueError(f"both tables require {col}")
    x = t.drop(columns=[key])
    x.index = index
    for cat, parse in (("ls", _exact_ls_id), ("ps1", _exact_ps1_id)):
        for prefix in ("host_", "host_requested_"):
            col = prefix + cat + "_id"
            if col in x:
                x[col] = pd.array([str(parse(v)) if pd.notna(v) and str(v).strip() else "" for v in x[col].array], dtype="string")
    return x.reindex(order)


def _positions(t, prefix):
    a, b = _number(t, prefix + "ra"), _number(t, prefix + "dec")
    good = (a >= 0.) & (a <= 360.) & (np.abs(b) <= 90.)
    return np.where(good, a, np.nan), np.where(good, b, np.nan)


def _z_values(t, key):
    v = _number(t, key)
    return np.where((v > Z_MIN) & (v < Z_MAX), v, np.nan)


def _mass_values(side):
    values = _number(side, "host_logm")
    if "host_logm" in side and not pd.api.types.is_numeric_dtype(side["host_logm"]):
        # pd.to_numeric can round a correctly written decimal onto the cut.
        # Keep the usual missing-data handling, but round-trip numeric text.
        values = values.copy()
        for i, value in enumerate(side["host_logm"].array):
            if isinstance(value, str) and np.isfinite(values[i]):
                values[i] = float(value)
    return values


def _check_mass_threshold(cut, digits, *frames):
    if cut is None:
        if digits is not None:
            raise ValueError("export_digits requires mass_threshold")
        return
    if (isinstance(cut, (bool, np.bool_, np.timedelta64))
            or not isinstance(cut, (float, int, np.integer, np.floating))
            or not 0 < cut < 20 or not 0 < float(cut) < 20):
        raise ValueError("mass_threshold must be a finite number between 0 and 20 dex")
    if digits is not None and (isinstance(digits, (bool, np.bool_, np.timedelta64))
                               or not isinstance(digits, (int, np.integer)) or not 1 <= digits <= 17):
        raise ValueError("export_digits must be an integer from 1 to 17")
    for frame in frames:
        if "host_logm" in frame:
            for m in frame["host_logm"].dropna().array:
                if isinstance(m, _NON_MEASUREMENTS):
                    raise ValueError("expected a real measurement for host_logm")


def _mass_sides(out, a, b, cut, digits, scale_changed, flags):
    """Compare point estimates at their supplied precision, independent of mass_atol."""
    out["mass_threshold"] = cut
    rounded = []
    for label, side in (("old", a), ("new", b)):
        m = out[label + "_logm"]
        grade = _text(side, "host_logm_grade").str.lower()
        out[label + "_logm_grade"] = grade
        excluded = ~grade.isin(["", "ok", "weak"])
        usable = m.notna() & ~excluded
        above = m.gt(cut).astype("boolean").where(usable)
        tie = m.eq(cut).astype("boolean").where(usable)
        out[label + "_logm_above"] = above
        out[label + "_logm_at_threshold"] = tie
        flags.loc[excluded] += "|mass_grade_excluded_" + label
        flags.loc[grade.eq("weak")] += "|weak_mass_" + label
        if digits is not None:
            formatted = m.map(lambda x: float(format(x, f".{digits}g"))).gt(cut).astype("boolean").where(usable)
            out[label + "_rounding_flip"] = formatted.ne(above)
            rounded.append(formatted)

    out["crosses_threshold"] = out.old_logm_above.ne(out.new_logm_above).mask(scale_changed)
    old_ge = out.old_logm_above | out.old_logm_at_threshold
    new_ge = out.new_logm_above | out.new_logm_at_threshold
    out["crosses_inclusive"] = old_ge.ne(new_ge).mask(scale_changed)
    flags.loc[out.old_logm_at_threshold | out.new_logm_at_threshold] += "|mass_at_threshold"
    flags.loc[out.crosses_threshold] += "|mass_crossing"
    if digits is not None:
        out["crosses_after_rounding"] = rounded[0].ne(rounded[1]).mask(scale_changed)
        flags.loc[out.old_rounding_flip | out.new_rounding_flip] += "|mass_rounding"


def compare_mass_tables(previous, current, *, key="name", match_arcsec=2., z_limit=.001, mass_atol=.001,
                        distance_rtol=.01, mass_threshold=None, export_digits=None):
    """Audit two host-mass exports without fitting, editing or deciding which measurement is correct.

    Give one row per unique text or integer key, with host_ra and host_dec in degrees and
    host_logm in dex (0 < log M < 20, use NaN for missing values). Optional z is heliocentric.
    host_logm_upper, host_logm_upper_tot or a true host_logm_limit_only supersede point
    estimates. A censored mass cannot establish that two reductions report the same mass.
    Pass measured host_ls_id and host_ps1_id as text or integers, never floats. The current
    rows come first, followed by removed rows. Signed differences are current minus previous.
    delta_z compares input redshifts and delta_z_used compares the reported host_logm_z_hel
    fields. fit_delta_z and old_fit_delta_z give fitted minus input redshift within each table.
    distance_term_dex is twice log10 of the new over old fitted luminosity distance.
    It isolates the geometric term at fixed rest frame and population weights. Changes
    in those assumptions or in the input data can shift the inferred mass independently.

    possible_stale flags a repeated mass within mass_atol when comparable inputs changed.
    This includes a centre shift > match_arcsec, a z change > z_limit, a fractional change
    of host_logm_dl_mpc > distance_rtol, a change of fitted redshift > z_limit, or a change of profile, scale, method or input
    photometry. Compare host_logm_photometry_hash only across matching formats. A rounded
    value can legitimately repeat. Missing metadata cannot establish a change. A row can
    also need review on its own, for example if host_logm_z_hel disagrees with z. A clear
    row does not establish a correct identification. Photo-z distributions stay separate.

    Set mass_threshold in dex to audit both > and >= at point precision. Missing or
    censored values and grades outside ok, weak and blank have unknown sides. Unequal
    known scales preclude a crossing comparison. Optional export_digits simulates a
    general-format text export to 1..17 significant digits and checks the strict cut.
    """
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a column name")
    for name, value in (("match_arcsec", match_arcsec), ("z_limit", z_limit),
                        ("mass_atol", mass_atol), ("distance_rtol", distance_rtol)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value < 0 or (name == "match_arcsec" and value == 0)):
            raise ValueError(f"invalid {name}")
    left, right = _keys(previous, key), _keys(current, key)
    _check_mass_threshold(mass_threshold, export_digits, previous, current)
    order = right.append(left[~left.isin(right)])
    a, b = _mass_rows(previous, key, left, order), _mass_rows(current, key, right, order)
    out = pd.DataFrame(index=order)
    old, new = order.isin(left), order.isin(right)
    paired = old & new
    out["row_status"] = np.where(paired, "paired", np.where(new, "added", "removed"))
    for label, side in (("old", a), ("new", b)):
        m = _mass_values(side)
        limited, unresolved, upper, total, grid = _mass_bounds(side)
        out[label + "_logm_norm_unresolved"] = unresolved
        out[label + "_logm_grid_upper"] = grid
        out[label + "_logm_limit_only"] = limited
        out[label + "_logm_upper"] = upper
        out[label + "_logm_upper_tot"] = total
        out[label + "_logm"] = np.where((m > 0) & (m < 20) & ~limited, m, np.nan)
    out["delta_logm"] = out.new_logm - out.old_logm
    out["same_mass"] = out.delta_logm.abs().le(mass_atol * (1. + 1.e-10))
    p, q = _positions(a, "host_"), _positions(b, "host_")
    u, v = _positions(a, "host_phot_"), _positions(b, "host_phot_")
    out["shift_arcsec"] = sky.separation(*p, *q)
    out["phot_shift_arcsec"] = sky.separation(*u, *v)
    out["phot_offset_arcsec"] = sky.separation(*v, *q)
    za, zb = (_z_values(t, "z") for t in (a, b))
    ua, ub = (_z_values(t, "host_logm_z_hel") for t in (a, b))
    out["delta_z"] = zb - za
    out["delta_z_used"] = ub - ua
    out["old_fit_delta_z"] = ua - za
    out["fit_delta_z"] = ub - zb
    da, db = (_number(t, "host_logm_dl_mpc") for t in (a, b))
    measured = (da > 0) & (db > 0) & np.isfinite(da) & np.isfinite(db)
    out["delta_dl_fraction"] = np.divide(db, da, where=measured, out=np.full(len(order), np.nan)) - 1.
    term = np.full(len(order), np.nan)
    term[measured] = 2. * (np.log10(db[measured]) - np.log10(da[measured]))
    out["distance_term_dex"] = term

    def differs(x, y):
        return x.ne("") & y.ne("") & x.ne(y)

    def changed(*keys):
        result = pd.Series(False, index=order)
        for column in keys:
            result |= differs(_text(a, column), _text(b, column))
        return result

    hash_a, hash_b = (_text(t, "host_logm_photometry_hash") for t in (a, b))
    versions = [v.str.extract(r"^(ph[0-9]+):[a-f0-9]{64}$", expand=False).fillna("") for v in (hash_a, hash_b)]
    invalid = (hash_a.ne("") & versions[0].eq("")) | (hash_b.ne("") & versions[1].eq(""))
    missing = hash_a.eq("") | hash_b.eq("")
    incompatible = differs(*versions)
    status = pd.Series("same", index=order, dtype="string")
    status.loc[hash_a.ne(hash_b)] = "changed"
    status.loc[missing] = "missing"
    status.loc[incompatible] = "incompatible"
    status.loc[invalid] = "invalid"
    status.loc[~paired] = "unpaired"
    out["photometry_hash_status"] = status

    radius = match_arcsec * (1. + 1.e-10)
    z_cut = z_limit * (1. + 1.e-10)
    flags = pd.Series("", index=order, dtype="string")
    reasons = [
        (out.shift_arcsec > radius, "centre_changed"),
        (out.delta_z.abs() > z_cut, "redshift_changed"),
        (out.delta_z_used.abs() > z_cut, "fit_redshift_changed"),
        (changed("host_ls_id", "host_ps1_id"), "profile_changed"),
        (changed("host_ls_layer"), "layer_changed"),
        (changed("host_logm_scale"), "scale_changed"),
        (changed("host_logm_photometry") | (out.phot_shift_arcsec > radius) | status.eq("changed"), "photometry_changed"),
        (changed("host_logm_distance_kind") | (out.delta_dl_fraction.abs() > distance_rtol * (1. + 1.e-10)), "distance_changed"),
    ]
    for condition, label in reasons:
        flags.loc[condition] += "|" + label
    out["inputs_changed"] = flags.ne("")
    out["possible_stale"] = out.same_mass & out.inputs_changed
    if mass_threshold is not None:
        _mass_sides(out, a, b, float(mass_threshold), export_digits, changed("host_logm_scale"), flags)
    mismatch = pd.Series(False, index=order)
    unverified = pd.Series(False, index=order)
    method = _text(b, "host_logm_photometry")
    for cat in ("ls", "ps1"):
        request, actual = _text(b, f"host_requested_{cat}_id"), _text(b, f"host_{cat}_id")
        mismatch |= differs(request, actual)
        unverified |= request.ne("") & actual.eq("") & method.isin(["colour", "catalogues"])
    distance = _number(b, "host_distance_mpc")
    check_distance = method.isin(["catalogues", "images"]) & (distance > 0) & np.isfinite(distance) & (db > 0) & np.isfinite(db)
    distance_offset = ~np.isclose(db, distance, rtol=distance_rtol * (1. + 1.e-10), atol=0.)
    for condition, label in [
        (~paired, "unpaired"),
        ((old & ~np.isfinite(p[0])) | (new & ~np.isfinite(q[0])), "invalid_position"),
        (out.possible_stale, "possible_stale"),
        (status.isin(["invalid", "incompatible"]), "unverified_photometry_hash"),
        (out.fit_delta_z.abs() > z_cut, "fit_redshift_mismatch"),
        (check_distance & distance_offset, "fit_distance_mismatch"),
        (out.phot_offset_arcsec > radius, "photometry_offset"),
        (mismatch, "profile_mismatch"),
        (unverified, "unverified_profile"),
        (new & out.new_logm_limit_only, "upper_limit"),
        (new & out.new_logm.isna() & out.new_logm_upper.isna() & out.new_logm_upper_tot.isna() & out.new_logm_grid_upper.isna(), "missing_mass"),
        (_text(b, "host_logm_grade").str.lower().eq("bad"), "bad_mass"),
    ]:
        flags.loc[condition] += "|" + label
    out["comparison_flags"] = flags.str.lstrip("|")
    out["needs_review"] = flags.ne("")
    if key in out:
        raise ValueError("key conflicts with a mass comparison column")
    return out.reset_index()

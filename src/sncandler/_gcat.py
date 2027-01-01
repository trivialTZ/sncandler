"""GALEX GR6 primary photometry from local MAST GCAT cutouts.

https://archive.stsci.edu/prepds/gcat/gcat_dataproducts.html
"""
import numpy as np
import pandas as pd

from . import _native, sky

_FIELDS = ("ggoid tilenum ra dec fov_radius extended flux_nuv fluxerr_nuv flux_fuv fluxerr_fuv "
           "eff_exptime_nuv eff_exptime_fuv artifact_nuv artifact_fuv flags_nuv flags_fuv").split()


def _survey(tab):
    tags = None
    if "survey" in tab:
        tags = _native.text(tab.survey).str.upper().replace({"ASC": "GASC", "MSC": "GMSC"})
    if "name" in tab:
        name = _native.text(tab.name).str.upper()
        other = name.str.extract(r"^GALEX(ASC|MSC)J", expand=False).map({"ASC": "GASC", "MSC": "GMSC"})
        if tags is not None and (other.isna() | other.ne(tags)).any():
            raise ValueError("GCAT survey disagrees with NAME")
        tags = other
    if tags is None or not tags.isin(["GASC", "GMSC"]).all():
        raise ValueError("GCAT needs a GASC or GMSC survey column or native NAME")
    return tags.to_numpy(str)


def _identifiers(tab):
    keys = _native.exact_ids(tab.ggoid, "GGOID")
    if not keys.str.len().between(1, 20).all():
        raise ValueError("GCAT needs a positive decimal GGOID")
    codes = list(map(int, keys))
    if max(codes) >= 2**64:
        raise ValueError("GGOID outside its 64-bit range")
    if len(set(codes)) != len(codes):
        raise ValueError("duplicate GCAT GGOID in one cutout")
    # GGOID packs 3 version bits followed by 16 tile bits. Ignore the
    # lowest 2 band and 20 extraction bits when grouping the same image.
    codes = np.asarray(codes, dtype=np.uint64)
    tiles = (codes >> 45) & 65535
    if not np.array_equal(tiles, pd.to_numeric(tab.tilenum, errors="coerce").to_numpy(float, na_value=np.nan)):
        raise ValueError("GCAT TILENUM disagrees with GGOID")
    return keys.to_numpy(str), tiles, codes >> 22


def validate_aperture(ra, dec, match_arcsec, max_fov, max_artifact, size_arcsec):
    """A missing position or unbounded cut cannot establish GALEX coverage."""
    for label, x, low, high in (("ra", ra, 0., 360.), ("dec", dec, -90., 90.),
                                ("match_arcsec", match_arcsec, 0., np.inf), ("size_arcsec", size_arcsec, 0., np.inf),
                                ("max_fov", max_fov, 0., np.inf), ("max_artifact", max_artifact, 0., np.inf)):
        if (not isinstance(x, (int, float, np.integer, np.floating)) or not np.isfinite(x) or not low <= x <= high or (label in ("match_arcsec", "max_fov") and x == 0.)
                or (label == "max_artifact" and int(x) != x)):
            raise ValueError(f"invalid {label} for GALEX")


def gcat_measurements(tab, ra, dec, match_arcsec=3., max_fov=.55, max_artifact=1, size_arcsec=0., *, strict=True):
    """Select a single GALEX GR6 GASC/GMSC primary and return its FUV, NUV measurements.

    Supply nearby native GCAT rows with NAME or an added survey column (asc or msc).
    GGOID must be read as text or integers. Positions are degrees. Use the nearest NUV
    source on each image first, then the deepest usable exposure. Allow half the optical half-light radius
    only when the normal match fails. Both fluxes in microJy use that NUV AUTO aperture.
    No matching profile implies no measurement and no flux limit. A forced FUV flux
    above the -99 missing code can be negative. Do not add FLUX_3UL_FUV as another datum.

    A strictly clean measurement needs zero SExtractor and EXTENDED flags. With
    strict=False, retain those flagged measurements for diagnostics. The artifact,
    exposure, uncertainty, position and field-radius checks still apply.
    """
    from .hostsed import Measurement, missing
    validate_aperture(ra, dec, match_arcsec, max_fov, max_artifact, size_arcsec)
    if not isinstance(strict, (bool, np.bool_)):
        raise ValueError("GCAT strict must be True or False")
    bands = ["galex_fuv", "galex_nuv"]
    if tab is None:
        raise ValueError("GCAT needs a local table")
    if not len(tab):
        return missing(bands, "no_match", "GALEX_GCAT", "empty primary cutout")
    t = _native.columns(tab, _FIELDS, "GCAT", optional=("tile", "name", "survey", "flux_3ul_fuv"))
    tag = _survey(t)
    ids, tiles, image = _identifiers(t)

    def numeric(key):
        return pd.to_numeric(t[key], errors="coerce").to_numpy(float, na_value=np.nan)

    x, y = numeric("ra"), numeric("dec")
    pos = (x >= 0.) & (x < 360.) & (np.abs(y) <= 90.)
    sep = np.full(len(t), np.inf)
    sep[pos] = sky.separation(ra, dec, x[pos], y[pos])
    fov, ext = numeric("fov_radius"), numeric("extended")
    geom = pos & (fov >= 0.) & (fov <= max_fov) & np.isin(ext, [0., 1.])
    if strict:
        geom &= ext == 0.

    def quality(p):
        f, e, live, art, flags = (numeric(k + "_" + p) for k in ("flux", "fluxerr", "eff_exptime", "artifact", "flags"))
        data = np.isfinite(f) & (f > (0. if p == "nuv" else -99.)) & np.isfinite(e) & (e > 0.) & np.isfinite(live) & (live > 0.)
        clean = geom & data & (art >= 0.) & (art <= max_artifact) & (art == np.floor(art))
        clean &= (flags >= 0.) & (flags <= 255.) & (flags == np.floor(flags))
        if strict:
            clean &= flags == 0.
        return f, e, live, art, flags, data, clean

    nuv = quality("nuv")
    primary = nuv[-1]
    within = sep <= match_arcsec
    if not (primary & within).any():
        within = sep <= max(match_arcsec, .5 * size_arcsec)
    if not within.any():
        return missing(bands, "no_match", "GALEX_GCAT", "no primary at this position")
    use = np.flatnonzero(within & primary)
    if not len(use):
        return missing(bands, "rejected", "GALEX_GCAT", "no usable NUV profile within the matching radius")
    # Effective exposure is flat-field corrected at the *source position*.
    # A longer exposure at the neighbour's pixel does not make it a new visit.
    nearest = {}
    for i in use[np.lexsort((ids[use], sep[use]))]:
        nearest.setdefault((tag[i], image[i]), i)
    visits = np.asarray(list(nearest.values()))
    k = visits[np.lexsort((ids[visits], sep[visits], -nuv[2][visits]))[0]]
    source = "GALEX_GCAT_" + str(tag[k])
    base = dict(survey=str(tag[k]), ggoid=str(ids[k]), tilenum=int(tiles[k]), sep=float(sep[k]),
                fov_radius=float(fov[k]), n_profiles=len(use), n_images=len(visits), size_fallback=bool(sep[k] > match_arcsec),
                extended=int(ext[k]), strict=bool(strict))
    if "tile" in t:
        base["tile"] = str(_native.text(t.tile).iat[k])
    same = (tag == tag[k]) & (image == image[k]) & (sep <= 2. * max(size_arcsec, 1.5))
    same[k] = False
    out = []
    for band, values in zip(bands, (quality("fuv"), nuv)):
        f, e, live, art, flags, data, clean = values
        meta = dict(base, forced=band == "galex_fuv")
        for key, value in (("exptime", live[k]), ("artifact", art[k]), ("extraction_flags", flags[k])):
            if np.isfinite(value):
                meta[key] = float(value)
        if not clean[k]:
            if live[k] == -99.:
                status, reason = "not_covered", "no FUV observation on this NUV profile"
            elif not data[k]:
                status, reason = "no_data", "missing or invalid FUV flux, error or exposure"
            else:
                status, reason = "rejected", "FUV quality flags outside the cuts"
            bad = missing([band], status, source, reason)[0]
            bad.flags.update(meta)
            out.append(bad)
            continue
        if band == "galex_fuv" and "flux_3ul_fuv" in t:
            ul = numeric("flux_3ul_fuv")[k]
            if np.isfinite(ul) and ul > 0.:
                meta["flux_3ul"] = float(ul)
        pieces = same & clean & (f > 0.)
        meta["pieces_flux_frac"] = float(f[pieces].sum() / f[k]) if f[k] > 0. else 0.
        out.append(Measurement(band, float(f[k]), float(e[k]), source, "nuv_auto", flags=meta))
    return out

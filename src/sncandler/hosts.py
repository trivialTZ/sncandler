"""Find and identify the host galaxy of a transient by combining many catalogues.

The rule in one paragraph.  Each catalogue names a galaxy (a *vote*).  Votes within 5" form a
cluster.  Votes are counted by *family*, not by catalogue, because several catalogues share the
same images or the same algorithm.  A cluster whose spectroscopic redshift disagrees with the
transient is set aside if another remains.  Pieces of a shredded bright galaxy are folded back into
it.  The cluster with most families wins; ties go to a matching spectroscopic redshift, then to the
preferred voter, then to the smallest directional light radius.  The answer carries a score, a
class (firm / fair / doubtful / no_host / incomplete), the runner-up, and the reason for every point lost.

How sure (NEARBY, what query.find_host uses).  The model reports p_host (the named galaxy is
the host), p_none (the host is in no catalogue asked: too faint) and p_other = 1 - p_host - p_none.
They come from a small model (MODEL) of numbers the decision already has: the transient's distance in
light radii from the host, the light of all other catalogued galaxies at the transient over the host's
(each weighted by its redshift evidence; a galaxy counts with or without a vote), a spectrum that agrees,
the chance-alignment probability, whether the host came from Legacy Surveys (PS1 and NSC shred big
galaxies and keep faint stars), and a prior share of hosts below the catalogue depth (unseen_prior).
The model was fitted on one half of SYNTHETIC supernova positions planted in REAL galaxies with
spectroscopic redshifts, alone and in pairs, and checked on the other half (tests/validate_hosts_planted.py).
With NEARBY the class follows p_host (firm >= .95, fair >= .80); ties between families are broken by
the light of each galaxy at the transient times its redshift evidence. For inconsistent or ambiguous
host spectroscopy the default returns doubtful and withholds all three probabilities (NaN).
RULES keeps the original rule.

Use position and redshift only.  Never let a brightness, colour, width or Hubble residual of the
transient choose its host: that would build the result into the label.

Checks: docs/VALIDATION.md.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import ndtr

from . import _astrometry, _candidate_weights as _weights, _ps1, _xsc, sky
from ._arrays import check_float_ids, floats, id_limit, strings, unsafe_float_id
from ._hostcompare import compare_reductions as compare_reductions
from ._redshifts import (DIRECT_SURVEYS, SOUTHERN_FIELDS, Z_MAX, Z_MIN, host_spec_mask, mrs_error, mrs_origin,
                         positive_flag, spectrum_columns, spectrum_review)
from .frames import A_PER_EBV_SFD
from .sky import COSMO

CAND_COLUMNS = ["ra", "dec", "type", "is_star", "r_half", "a", "q", "pa", "sersic", "flux_g", "flux_r", "flux_z",
                "zphot_lo", "zphot_hi", "zphot", "zspec", "zspec_src", "source_id", "catalog", "has_profile"]


@dataclass(frozen=True)
class Rules:
    """Every number the decision uses.  Change them here, on the record, not inside the code."""
    cluster_arcsec: float = 5.0         # votes this close name the same galaxy
    counterpart_arcsec: float = 1.5     # vote to catalogue source
    spec_arcsec: float = 1.5            # spectrum to catalogue source
    spec_agree: float = 0.001           # two spectra of one galaxy must agree this well
    spec_tol_min: float = 0.005         # host z against transient z
    frag_ratio: float = 10.0            # parent at least this much brighter than a piece ...
    frag_dlr: float = 2.0               # ... and holding it within this many half-light radii
    max_kpc: float = 100.0              # a vote farther than this cannot be this transient's host
    dlr_max: float = 5.0                # the DLR voter names nothing beyond this
    confusion_ratio: float = 1.5        # second-best / best d_DLR below this is "confused"
    far_dlr: float = 6.0                # penalty beyond this
    p_chance_max: float = 0.05          # images alone can be firm only below this
    zphot_pad: float = 0.05
    z_unknown: float | tuple = 0.1      # p_none of a transient without a redshift: the one assumed, or a tuple drawn from the survey's own
                                        # distribution.  0.1 suits nearby searches; a deep survey must give its own, or p_none is too small
    deep_unseen: bool = True            # p_none from unseen_share (the light of REAL galaxies); False: from unseen_prior, 3 to 4 times too small beyond z = .5
    open_share: float = 0.2             # a live runner-up with this share of local light caps the score
    cap: float = 7.5
    firm: float = 8.0
    fair: float = 6.0
    prefer: str = "PROST"               # tie-break voter
    image_families: frozenset = frozenset({"DLR", "PROST"})   # names that rest on images only
    family_zmax: tuple = (("CAT", 0.2), ("GHOST", 0.45))      # beyond this z the family is too incomplete to count as silent
    # nearby transients (decide_nearby): catalogued galaxies with D25 sizes and redshifts review the answer.  Off unless near_zmax > 0.
    near_zmax: float = 0.0              # transients below this z are reviewed (NEARBY uses .03); 0 keeps the original rule
    near_x_max: float = 3.0             # a catalogued galaxy farther than this many D25 radii from the transient is not a candidate
    near_fold_x: float = 1.0            # an image source inside this many D25 radii of a candidate is taken as a piece of it
    near_take_x: float = 3.0            # a candidate at the right z this close outranks an uncatalogued source without a z of its own
    near_core: float = 0.25             # catalogue centre to image source, in D25 radii (at least 8"; catalogue centres can be 10" off)
    near_pair: float = 1.5              # a second candidate within this ratio of x (or inside its own D25) is a live alternative
    near_piece: float = 1.0             # an uncatalogued source inside a candidate's D25 ellipse this much fainter than its image source is a piece
                                        # (HyperLEDA is complete to B ~ 18: a separate galaxy that bright would be listed)
    near_overlap: float = 1.5           # outside the host's D25, a candidate whose centre lies within this many D25 radii of the host's is its partner
    catalogue_only_cap: bool = False    # a host named by galaxy catalogues alone (family CAT, no image voter) is at most fair
    calibrated: bool = False            # class from p_host (firm >= p_firm, fair >= p_fair) instead of the score; the score is kept
    p_firm: float = 0.95
    p_fair: float = 0.80
    light_tiebreak: bool = False        # equal family counts: most light at the transient times the redshift weights below wins (Legacy Surveys)
    zw_phot_ok: float = 0.5             # ... for a galaxy without a spectrum whose photo-z allows the transient's z
    zw_phot_no: float = 0.05            # ... whose photo-z excludes it
    zw_unknown: float = 0.25            # ... with neither (a spectrum that agrees weighs 1)
    extras: bool = False                # query.find_host: Gaia marks stars where Legacy Surveys is absent; NSC / 2MASS where PS1 is too
    dlr_light: bool = False             # the image vote weighs light at the transient and redshift evidence (dlr_vote; Legacy Surveys only)
    star_snr: float = 0.0               # Legacy Surveys: a PSF in Gaia is a star only if it moves at this significance (or G < 18); 0 = always
    blend_limit: float = 1.0            # neighbour flux / fitted source flux, as in the image vote
    wide_dlr: float = 0.0               # beyond search_radius the image vote still takes a galaxy this many light radii away (in_circle); 0 = never


RULES = Rules()                         # the original rule
NEARBY = Rules(near_zmax=0.03, catalogue_only_cap=True, calibrated=True, light_tiebreak=True, extras=True, dlr_light=True, star_snr=5.0,
               wide_dlr=5.0)            # find_host

# typical r depth (AB, 5 sigma, small galaxy) of image catalogues without a depth column: Pan-STARRS1 3pi stack, NSC DR2 median,
# 2MASS extended sources (K 13.5 + r - K 2.7)
DEPTH_R = {"PS1": 21.8, "NSC": 23.0, "XSC": 16.2}

# catalogues that share images, algorithm or pedigree are one family and count once
FAMILY = {"DLR": "DLR", "DLR_DEEP": "DLR", "PROST": "PROST", "BLAST": "PROST", "SGA": "CAT", "GLADE": "CAT", "NEDLVS": "CAT",
          "GHOST": "GHOST", "MOST": "MOST", "SURVEY": "SURVEY"}


@dataclass
class Vote:
    """One catalogue's opinion.  `family` defaults from FAMILY, else the voter's own name."""
    voter: str
    ra: float
    dec: float
    family: str = ""
    prob: float = np.nan            # association probability, if the voter gives one
    ellipse: tuple | None = None    # (a_arcsec, q, pa_deg) of a big-galaxy isophote, e.g. SGA-2020 D26
    zspec: float = np.nan           # spectroscopic redshift the catalogue itself carries

    def __post_init__(self):
        if not self.family:
            self.family = FAMILY.get(self.voter, self.voter)


# ------------------------------------------------------------------ candidate tables
def _blank(n):
    d = pd.DataFrame({c: np.full(n, np.nan) for c in CAND_COLUMNS})
    d["type"], d["zspec_src"], d["catalog"] = "", "", ""
    d["is_star"], d["has_profile"] = False, False
    d["source_id"] = pd.array([pd.NA] * n, dtype="Int64")     # ids exceed 2^53: never let them pass through float
    return d


def _valid_positions(rows):
    """Invalid positions must not win a nearest-source lookup or spoil a spatial index."""
    ra, dec = (rows[k].to_numpy(float, na_value=np.nan) for k in ("ra", "dec"))
    return np.isfinite(ra) & (np.abs(dec) <= 90.)


def _catalogue_axes(q, pa_deg):
    """Use a circle at the supplied major radius if a catalogue cannot orient its axes."""
    q, pa = floats(q), floats(pa_deg)
    known = np.isfinite(pa)
    return np.where(known & (q > 0.) & (q <= 1.), q, 1.), np.where(known, pa, 0.)


def _unfitted(c):
    """Common-schema marker, including mixed catalogues and CSV round trips."""
    if "unfitted_gaia" not in c:
        return np.zeros(len(c), bool)
    v = c.unfitted_gaia
    return v.to_numpy(bool) if v.dtype == bool else positive_flag(v).to_numpy(bool)


def _eligible(c):
    return _valid_positions(c) & ~c.is_star.to_numpy(bool) & ~_unfitted(c)


def _unfitted_near(ra, dec, candidates, rules):
    """An unresolved Gaia entry could have won the DLR vote at the PSF radius."""
    for c in candidates:
        if c is None or "unfitted_gaia" not in c:
            continue
        missing = _unfitted(c)
        if missing.any():
            t = c[missing & ~c.is_star.to_numpy(bool) & _valid_positions(c)]
            if len(t) and np.any(sky.separation(ra, dec, t.ra.to_numpy(float), t.dec.to_numpy(float)) <= .5 * rules.dlr_max):
                return True
    return False


def _source_ids(ids):
    check_float_ids(ids, getattr(ids, "name", "ids"))
    try:
        return pd.array(ids, dtype="Int64")
    except (ValueError, OverflowError, TypeError):
        raise ValueError(f"{getattr(ids, 'name', 'ids')}: source ids must be integers or strings of digits; leave the column out and match by position") from None


def _tractor_ids(t):
    """Exact Legacy Surveys identifiers. NOIRLab reserves 16, 20, 22 bits for OBJID in DR9, DR10, DR11.

    Check the reconstruction against LS_ID_DR11 where present (www.legacysurvey.org/dr11/catalogs/).
    Never re-pack an out-of-range component into its neighbour's bits.
    """
    components = []
    for k in ("release", "brickid", "objid"):
        check_float_ids(t[k], k)
        components.append(floats(t[k]))
    if any(not np.all(np.isfinite(x) & (x >= 0) & (x == np.floor(x)) & (x < 2**24)) for x in components):
        raise ValueError("release, brickid and objid must be nonnegative integers in range")
    release, brick, obj = (x.astype(np.int64) for x in components)
    dr11 = release >= 11000
    high = np.where(dr11, 42, 40)
    low = np.where(dr11, 22, np.where(release >= 10000, 20, 16))
    if np.any((release >= (1 << (63 - high))) | (brick >= (1 << (high - low))) | (obj >= (1 << low))):
        raise ValueError("release, brickid or objid does not fit the Legacy Surveys ID")
    ids = (release << high) | (brick << low) | obj
    if "ls_id_dr11" in t:
        column = t["ls_id_dr11"]
        valid = dr11 & column.notna().to_numpy(bool)
        if np.any(valid) and not np.array_equal(ids[valid], _source_ids(column[valid])):
            raise ValueError("ls_id_dr11 does not match release, brickid and objid")
    return pd.array(ids, dtype="Int64")


def _measured(values):
    """Finite profile measurements, including signed fluxes. Missing values abstain."""
    x = floats(values)
    return np.where(np.isfinite(x), x, np.nan)


def _profile_band(t, band):
    """Signed, dereddened light for matching, and a separate mask for estimating a missing r."""
    def column(name, default=np.nan):
        key = name + "_" + band
        return floats(t[key]) if key in t else np.full(len(t), default)

    f, trans = column("flux"), column("mw_transmission", 1.)
    ivar, n = column("flux_ivar"), column("nobs", 1.)
    valid = np.isfinite(f) & (trans > 0) & (trans <= 1)
    weighted = np.isfinite(ivar) & (ivar > 0)
    if "flux_ivar_" + band in t:
        valid &= weighted
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        corrected = np.divide(f, trans, out=np.full(len(t), np.nan), where=valid)
        signal = f * np.sqrt(np.where(weighted, ivar, np.nan))
    corrected[~np.isfinite(corrected)] = np.nan
    # NOBS counts exposures at the centre. The wings can still constrain a measured flux.
    usable = np.isfinite(corrected) & (corrected > 0) & np.isfinite(n) & (n > 0) & np.isfinite(signal) & (signal >= 3)
    return corrected, usable


def _profile_light(t):
    """Return g, r, z for image votes and the input bands of any r proxy. Never change the raw table."""
    g, use_g = _profile_band(t, "g")
    z, use_z = _profile_band(t, "z")
    r, _ = _profile_band(t, "r")
    proxy = np.full(len(t), "", dtype=object)
    if np.isnan(r).any():
        i, use_i = _profile_band(t, "i")
        # Low-z interpolation in AB magnitudes, then broad single-band ratios. See docs/local-hosts.md.
        for bands, red, usable, slope, scale in (("gi", i, use_i, .32, 1.), ("gz", z, use_z, .45, 10 ** .016)):
            m = np.isnan(r) & use_g & usable
            r[m] = g[m] ** slope * red[m] ** (1 - slope) * scale
            proxy[m] = bands
        for band, f, usable, scale in (("i", i, use_i, .8), ("z", z, use_z, .5), ("g", g, use_g, 1.6)):
            m = np.isnan(r) & usable
            r[m] = f[m] * scale
            proxy[m] = band
    return g, r, z, proxy


def _photoz_interval(lo, mid, hi, require_median=False):
    """The lower bound may cross zero. A catalogue sentinel never supports or excludes a host."""
    inside = (mid > 0) & (lo < mid) & (mid < hi)
    if not require_median:
        inside = inside | np.isnan(mid)
    return (lo > -1) & (lo < hi) & (hi > 0) & (hi < Z_MAX) & inside


def _check_photoz(o, *, require_median):
    """Keep a reported interval together. A generic profile may give just a median or just bounds."""
    fields = ["zphot_lo", "zphot", "zphot_hi"]
    lo, mid, hi = (floats(o[k]) for k in fields)
    absent = np.logical_and.reduce([np.isnan(a) | (a == -99) for a in (lo, mid, hi)])
    good = _photoz_interval(lo, mid, hi, require_median)
    if not require_median:
        good |= np.isnan(lo) & np.isnan(hi) & (mid > 0) & (mid < Z_MAX)
    o["zphot_invalid"] = ~absent & ~good
    o.loc[~good, fields] = np.nan


def candidates_from_tractor(t: pd.DataFrame, gaia_is_star=True, star_snr=0.0) -> pd.DataFrame:
    """Legacy Surveys Tractor rows (nanomaggies) to the common schema, dereddened.

    Needs ra, dec, type, shape_r, shape_e1, shape_e2, flux_{g,r,z}, mw_transmission_{g,r,z}.  Optional:
    ref_cat, sersic, release/brickid/objid or ls_id, z_phot_l95/u95/median, z_spec, survey, i-band columns,
    flux_ivar_{g,r,i,z}, nobs_{g,r,i,z}, fracflux_{r,z} (then `blend` can mark pieces of a galaxy).
    When r is unavailable, use detected bands for relative brightness only. A nonempty `r_proxy`
    records the contributing bands. Pass the original measurements to a mass estimator.
    A source is called a star when it is a PSF tied to Gaia or Tycho.  With star_snr > 0 a PSF tied to Gaia is a star only if
    Gaia measured proper motion in either direction or positive parallax at star_snr sigma, or 0 < G < 18.
    Supply pmra, pmdec, parallax and their _ivar, and gaia_phot_g_mean_mag. Missing evidence cannot
    trigger those cuts. Compact distant galaxies are in Gaia too. DUP rows are dropped.
    Gaia PSFs with explicitly zero weights throughout the optical are retained for inspection
    as unfitted_gaia. They cannot supply a Tractor profile or vote, irrespective of is_star.
    Incomplete or contradictory 95 percent intervals are marked zphot_invalid and abstain.
    """
    t = t.reset_index(drop=True)
    typ = t["type"].astype(str).str.strip()
    t, typ = t[typ != "DUP"].reset_index(drop=True), typ[typ != "DUP"].reset_index(drop=True)
    o = _blank(len(t))
    for c in ("ra", "dec"):
        o[c] = t[c].astype(float)
    o["type"] = typ
    ref = t["ref_cat"].astype(str).str.strip() if "ref_cat" in t else pd.Series([""] * len(t))
    o["is_star"] = (typ == "PSF") & ref.isin(["G2", "G3", "GE", "T2"]) & gaia_is_star
    if star_snr > 0 and o.is_star.any():
        x, y, plx = _astrometry.tractor_significance(t)
        moving = (_astrometry.motion(x, y) >= star_snr) | (plx >= star_snr)
        mag = floats(t["gaia_phot_g_mean_mag"]) if "gaia_phot_g_mean_mag" in t else np.nan
        bright = (mag > 0) & (mag < 18)
        o["is_star"] = o.is_star & ((ref == "T2") | moving | bright)
    o["r_half"] = _measured(t["shape_r"])
    o["a"], o["q"], o["pa"], _ = sky.tractor_ellipse(typ, t["shape_r"], t["shape_e1"], t["shape_e2"])
    o["sersic"] = _measured(t["sersic"]) if "sersic" in t else np.nan
    o["flux_g"], o["flux_r"], o["flux_z"], o["r_proxy"] = _profile_light(t)
    if "galdepth_r" in t:                   # 5-sigma r depth for a small galaxy: what fainter host could have been missed
        g = _measured(t["galdepth_r"])
        o["depth_r"] = np.where(g > 0, 22.5 - 2.5 * np.log10(5 / np.sqrt(np.where(g > 0, g, 1.0))), np.nan)
    if "fracflux_r" in t:                   # neighbours' light over own light inside the source's profile
        o["blend"] = t[[c for c in ("fracflux_r", "fracflux_z") if c in t]].astype(float).max(axis=1)
    if "z_spec" in t:
        spec = floats(t["z_spec"])
        valid = (spec > 0) & (spec < Z_MAX)
        o["zspec"] = np.where(valid, spec, np.nan)
        o["zspec_src"] = np.where(valid, "LS", "")
    for a, b in (("zphot_lo", "z_phot_l95"), ("zphot_hi", "z_phot_u95"), ("zphot", "z_phot_median")):
        if b in t:
            o[a] = floats(t[b])
    _check_photoz(o, require_median=True)
    if "survey" in t:
        # Z_SPEC in a photo-z sweep is a reference redshift. COSMOS2015 (Laigle+16) is
        # photometric even here. Do not let it confirm a host, veto a match or set a distance.
        survey = t["survey"].map(lambda v: (v.decode("ascii") if isinstance(v, bytes) else str(v)).strip() if pd.notna(v) else "")
        photo = survey.str.upper().eq("COSMOS2015")
        o["zspec"] = o.zspec.mask(photo)
        o["zspec_src"] = ("LS:" + survey).where(o.zspec.notna(), "")
    if {"release", "brickid", "objid"} <= set(t.columns):
        o["source_id"] = _tractor_ids(t)
    elif "ls_id_dr11" in t:
        o["source_id"] = _source_ids(t["ls_id_dr11"])
    elif "ls_id" in t:
        o["source_id"] = _source_ids(t["ls_id"])
    o["unfitted_gaia"] = _astrometry.unfitted_gaia(t)
    o["catalog"], o["has_profile"] = "LS", ~o.unfitted_gaia
    return o


def candidates_from_profiles(t: pd.DataFrame, zeropoint, *, catalog, depth_r=np.nan) -> pd.DataFrame:
    """Any other catalogue of fitted galaxy profiles (a deep coadd, a space telescope) to the common schema.  It is then judged by the
    same rules as Legacy Surveys rows.

    t          ra, dec (degrees), a_arcsec (half-light semi-major axis, PSF removed), q (b/a), pa_deg (north through east) and flux.
               Optional: sersic (else exponential discs), point (True: unresolved), is_star, blend (neighbours' light over own light
               inside the profile), zphot_lo, zphot_hi (95 %), zphot, zspec, flux_g, flux_z, source_id (integers, or strings of digits only).
    zeropoint  AB magnitude of flux 1: 31.4 for nJy, 22.5 for nanomaggies.  One band for all rows, r if there is one, corrected for
               Milky Way dust.
    depth_r    5 sigma AB depth for a small galaxy in r (for a depth in H add 1); without it 23.5 is assumed and p_none is too large for a deep survey.

    Read the descriptions of the shape columns first.  Some releases store radii that must be multiplied by a constant, radii in
    pixels, or angles from east.  Sizes below 0.5" are set to 0.5", as for Legacy Surveys; a smaller limit found fewer hosts even with
    0.1" images (SYNTHETIC positions in REAL deep fields).
    """
    t = t.reset_index(drop=True)
    if not np.isfinite(zeropoint):
        raise ValueError("give the AB magnitude of flux 1: 31.4 for nJy, 22.5 for nanomaggies")
    o, scale = _blank(len(t)), 10 ** (0.4 * (22.5 - zeropoint))
    o["ra"], o["dec"] = floats(t["ra"]), floats(t["dec"])
    a, q, pa = _measured(t["a_arcsec"]), floats(t["q"]), floats(t["pa_deg"])
    point = positive_flag(t.point).to_numpy() if "point" in t else np.zeros(len(t), bool)
    shape = ~point & (a > 0) & (q > 0) & (q <= 1) & np.isfinite(pa)
    o["r_half"] = np.where(point, 0.0, a)
    o["a"], o["q"], o["pa"] = np.maximum(np.where(~point & (a > 0), a, 0.0), 0.5), np.where(shape, q, 1.0), np.radians(np.where(shape, pa, 0.0))
    o["sersic"] = _measured(t["sersic"]) if "sersic" in t else np.nan
    o["type"] = np.where(point, "PSF", np.where(o.sersic > 0, "SER", "EXP"))
    for new, old in (("flux_r", "flux"), ("flux_g", "flux_g"), ("flux_z", "flux_z")):
        if old in t:
            with np.errstate(over="ignore", invalid="ignore"):
                o[new] = _measured(floats(t[old]) * scale)
    for k in ("zphot_lo", "zphot_hi", "zphot", "zspec", "blend"):
        if k in t:
            o[k] = floats(t[k])
    o["zspec"] = o.zspec.where((o.zspec > 0) & (o.zspec < Z_MAX))
    _check_photoz(o, require_median=False)
    o["zspec_src"] = np.where(o.zspec > 0, catalog, "")
    if "is_star" in t:
        o["is_star"] = positive_flag(t.is_star).to_numpy()
    if "source_id" in t:
        o["source_id"] = _source_ids(t.source_id)
    o["depth_r"], o["catalog"], o["has_profile"] = float(depth_r), str(catalog), True
    return o


SB_FAINTEST = 26.0       # AB mag per arcsec^2, mean inside the half-light ellipse; 1 in 100 real galaxies of r 17-19 is fainter than 25.8


def _held_radius(a, q, mag):
    """Half-light radius (arcsec), not larger than where the mean surface brightness inside it reaches SB_FAINTEST."""
    top = np.sqrt(10 ** (0.4 * (SB_FAINTEST - mag)) / (2 * np.pi * q))
    return np.where(a > top, top, a)


LSST_SIZE_FACTOR = {"dp1": 2 * np.log(2), "dp2": 2 * np.log(2)}      # both releases say: Sersic and exponential radii are too small by 2 ln 2


def candidates_from_lsst(t: pd.DataFrame, release, *, size_factor=None, pixel_arcsec=0.2, star_mag=23.0, depth_r=None, photo_z=None) -> pd.DataFrame:
    """Rows of the Rubin Object table to the common schema (then decide_many, or decide with dlr_vote).

    t            objectId, coord_ra, coord_dec, r_sersicFlux and sersic_reff_x, sersic_reff_y, sersic_rho.  Optional: sersic_index,
                 g_, i_, z_sersicFlux, r_sersicFluxErr, ebv, refExtendedness, r_blendedness, the two sersic flags, r_cModel_exp_reff_major,
                 _minor, _theta, and sersic_reff_major, _minor, _theta (used where x, y, rho are not given).
    release      'dp1' or 'dp2': the fitted radii are multiplied by 2 ln 2 = 1.386, as the column descriptions of both ask.  For any other
                 release read those descriptions and give size_factor (1.0 if they ask for nothing).
    star_mag     refExtendedness 0 is a star down to this r; fainter ones stay as unresolved sources, since small galaxies look the same.
                 Better: mark_gaia_stars(result, query.gaia(...)).
    depth_r      5 sigma r depth for a small galaxy; by default taken from r_sersicFluxErr of the faint extended rows.
    photo_z      the start of the column names of a photometric-redshift table joined on objectId, e.g. 'bpz' for bpz_z_median,
                 bpz_z_err95_lower and bpz_z_err95_upper.  The Object table has none.

    Shape: x, y and rho are the half-light ellipse as a covariance [[x^2, rho x y], [rho x y, y^2]] in pixels of the coadd, whose x runs
    WEST and y north.  The theta columns are called position angles, but run from east through north: 90 - theta is north through
    east.  The schema says neither.  Both follow from the public pipeline code and agree with Legacy Surveys shapes of the same galaxies.
    Not checked: tracts near the pole, where the pixel axes turn against north, and any later release.
    Fluxes are nJy.  ebv is E(B-V) on the scale of Schlegel, Finkbeiner & Davis 1998 (0.86 of it is the SF11 scale), and is removed with
    the coefficients for that scale.  Without the column nothing is removed.  The AB offsets of DP2 (up to 0.07 mag in u) are not applied.
    Where the Sersic fit failed the exponential part of the r cModel gives the ellipse (it needs no factor), else the source is round.
    A radius so large that the mean surface brightness inside it falls below SB_FAINTEST is held at that value: some fits run away
    into the halo of a bright star or galaxy, and would name themselves host of everything around them.
    The rows belong to those with Rubin data rights: keep them, and tables made from them, out of public places.
    """
    if size_factor is None:
        size_factor = LSST_SIZE_FACTOR.get(str(release).lower())
        if size_factor is None:
            raise ValueError(f"release {release!r}: 'dp1' or 'dp2', or give the size_factor that the descriptions of its radius columns ask for (1.0 for none)")
    t = t.reset_index(drop=True)
    n = len(t)

    def col(*names):
        return next((floats(t[k]) for k in names if k in t), np.full(n, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        if {"sersic_reff_x", "sersic_reff_y", "sersic_rho"} <= set(t.columns):
            x, y, rho = col("sersic_reff_x"), col("sersic_reff_y"), col("sersic_rho")
            ee, nn, en = x ** 2, y ** 2, -rho * x * y              # east is -x
            root = np.hypot(nn - ee, 2 * en)
            a, b = np.sqrt((ee + nn + root) / 2) * pixel_arcsec, np.sqrt(np.clip((ee + nn - root) / 2, 0, None)) * pixel_arcsec
            pa = 0.5 * np.degrees(np.arctan2(2 * en, nn - ee))
        elif {"sersic_reff_major", "sersic_reff_minor", "sersic_theta"} <= set(t.columns):
            a, b, pa = col("sersic_reff_major"), col("sersic_reff_minor"), 90.0 - col("sersic_theta")
        else:
            raise ValueError("the table needs sersic_reff_x, sersic_reff_y and sersic_rho (or sersic_reff_major, _minor and _theta)")
        q, a = np.clip(b / a, 0.05, 1.0), a * size_factor
        failed = ~(a > 0)
        for k in ("sersic_unknown_flag", "sersic_no_data_flag"):
            if k in t:
                failed |= positive_flag(t[k]).to_numpy()
        major, minor = col("r_cModel_exp_reff_major"), col("r_cModel_exp_reff_minor")
        a, q, pa = np.where(failed, major, a), np.where(failed, np.clip(minor / major, 0.05, 1.0), q), np.where(failed, 90.0 - col("r_cModel_exp_theta"), pa)
        f, e = col("r_sersicFlux"), col("r_sersicFluxErr")
        for other, scale in (("i", 0.76), ("g", 1.6)):               # no r: typical r/i and r/g, since only ratios between neighbours matter
            f = np.where(np.isfinite(f), f, scale * col(f"{other}_sersicFlux"))
        dust = np.where(np.isfinite(col("ebv")), col("ebv"), 0.0)
        flux = {k: v * 10 ** (0.4 * A_PER_EBV_SFD["lsst_" + b] * dust) for k, b, v in
                (("flux", "r", f), ("flux_g", "g", col("g_sersicFlux")), ("flux_z", "z", col("z_sersicFlux")))}
        point = col("refExtendedness", "r_extendedness") == 0
        blend = np.clip(col("r_blendedness"), 0, None)               # DP2 also holds large negative values
        o = pd.DataFrame(dict(ra=col("coord_ra"), dec=col("coord_dec"), a_arcsec=_held_radius(a, q, 31.4 - 2.5 * np.log10(flux["flux"])), q=q, pa_deg=pa,
                              point=point, is_star=point & (flux["flux"] > 10 ** (0.4 * (31.4 - star_mag))),
                              sersic=np.where(failed, np.nan, col("sersic_index")), blend=np.where(blend < 1, blend / (1 - blend), np.nan), **flux))
        if depth_r is None:
            faint = (e > 0) & (f < 20 * e) & ~point
            depth_r = 31.4 - 2.5 * np.log10(5 * np.median(e[faint])) - A_PER_EBV_SFD["lsst_r"] * np.median(dust[faint]) if faint.any() else np.nan
    if photo_z is not None:
        need = [f"{photo_z}_z_{k}" for k in ("err95_lower", "err95_upper", "median")]
        if not set(need) <= set(t.columns):
            raise ValueError(f"photo_z={photo_z!r} needs the columns {', '.join(need)}")
        o["zphot_lo"], o["zphot_hi"], o["zphot"] = (col(k) for k in need)
    if "objectId" in t:
        o["source_id"] = _source_ids(t.objectId)
    return candidates_from_profiles(o, 31.4, catalog="LSST", depth_r=depth_r)


def candidates_from_euclid(t: pd.DataFrame) -> pd.DataFrame:
    """Euclid DR1 sources (query.euclid) to the common schema, with flux_vis, flux_y, flux_j and flux_h added (nanomaggies, dust NOT removed).

    The public DR1 table has Sersic fluxes but no Sersic radii.  So the half-light radius is 1.2 times semimajor_axis (0.1" pixels), as
    for the NOIRLab catalogue: 1.10 to 1.27 fits the Sersic radii of the Q1 release at VIS 16 to 23 mag, with a scatter of 20 to 30 %.
    Profiles are taken as exponential.  position_angle is described as counted from the x axis, but runs north through east: 73 elongated
    galaxies in common with Legacy Surveys differ by 1.5 deg in the median (1.0 to 1.2 for the radii, fluxes within 0.1 mag).
    flux_r is the total flux in VIS (r - VIS = 0.2 mag, the median for galaxies in common at 18 to 24), or in the NIR stack for sources not
    seen in VIS, corrected for dust with gal_ebv (Planck map) and A_VIS = 1.9 E(B-V), a value between those of r and i.
    A star has point_like_prob above 0.7, or phz_classification 1 (star only).  Bright stars are saturated and have neither: mark_gaia_stars.
    Radii are held at SB_FAINTEST.  Rows with spurious_flag 1 are dropped.
    Photometric redshifts: phz_median with the 95 % interval, for phz_flags 0 and 1.  Of 1,176 galaxies in GOODS-S with a spectrum the
    published interval holds the true redshift in 93 % for flag 1 (bright ones, scatter 0.027 (1 + z)), but in only 52 % for flag 0 (0.033 (1 + z), 9 %
    off by more than 0.15).  So for flag 0 it is widened by 0.05 (1 + z) on both sides: 87 %."""
    t = t.reset_index(drop=True)
    if "spurious_flag" in t:
        t = t[~positive_flag(t.spurious_flag)].reset_index(drop=True)

    def col(k):
        return floats(t[k]) if k in t else np.full(len(t), np.nan)
    f, e, q = col("flux_detection_total"), col("fluxerr_detection_total"), np.clip(1 - col("ellipticity"), 0.05, 1.0)
    scale = 10 ** (0.4 * (22.5 - 23.9))
    with np.errstate(invalid="ignore", divide="ignore"):
        seen = f * 10 ** (0.4 * (1.9 * np.nan_to_num(col("gal_ebv")) - 0.2))            # r, dust removed, microJy
        a = _held_radius(1.2 * 0.1 * col("semimajor_axis"), q, 23.9 - 2.5 * np.log10(seen))
        faint = (e > 0) & (f < 20 * e)
    depth = 23.9 - 2.5 * np.log10(5 * np.median(e[faint])) + 0.2 if faint.any() else np.nan
    ambiguous = positive_flag(t.phz_ambiguous).to_numpy(bool) if "phz_ambiguous" in t else np.zeros(len(t), bool)
    star = (col("point_like_prob") > 0.7) | (~ambiguous & (col("phz_classification") == 1))
    flags, mid = col("phz_flags"), col("phz_median")
    lo, hi = col("phz_95_int_1"), col("phz_95_int_2")
    valid = (lo >= 0) & _photoz_interval(lo, mid, hi, True)
    use = ~ambiguous & np.isin(flags, [0, 1]) & valid
    pad = np.where(use & (flags == 0), 0.05 * (1 + mid), 0.)
    z = dict(zphot=np.where(use, mid, np.nan), zphot_lo=np.where(use, np.maximum(lo - pad, 0.), np.nan), zphot_hi=np.where(use, hi + pad, np.nan))
    o = candidates_from_profiles(pd.DataFrame(dict(ra=col("ra"), dec=col("dec"), a_arcsec=a, q=q, pa_deg=col("position_angle"), flux=seen, is_star=star,
                                                   source_id=_source_ids(t.object_id), **z)), 23.9, catalog="EUCLID", depth_r=depth)
    o["phz_ambiguous"] = ambiguous
    o["zphot_invalid"] |= np.isin(flags, [0, 1]) & ~valid
    for b in ("vis", "y", "j", "h"):
        o[f"flux_{b}"] = col(f"flux_{b}_sersic") * scale
    return o


def candidates_from_ps1(t: pd.DataFrame) -> pd.DataFrame:
    """Pan-STARRS1 DR2 stack rows or ra, dec, KronMag (r, AB), KronRad (arcsec).

    Geometric primaries with valid profiles, no conflicting object IDs. When supplying local
    rows include every primary, with exact objID if available. Radius taken as KronRad / 2, round.
    """
    return _ps1_candidates(_ps1.stack(t))


def _ps1_candidates(stack):
    t = _ps1.profiles(stack)
    o = _blank(len(t))
    if not len(t):
        return o
    o["ra"], o["dec"], o["type"], o["catalog"] = t["ra"].astype(float), t["dec"].astype(float), "PS1", "PS1"
    o["flux_r"] = 10 ** (-0.4 * (t["KronMag"].astype(float) - 22.5))
    o["a"] = np.maximum(t["KronRad"].astype(float) / 2, 0.5)
    o["r_half"], o["q"], o["pa"] = o["a"], 1.0, 0.0
    if "is_star" in t:
        o["is_star"] = positive_flag(t.is_star)
    if "objID" in t:
        o["source_id"] = _source_ids(t.objID)
    o["depth_r"] = DEPTH_R["PS1"]
    return o


def candidates_from_nsc(t: pd.DataFrame) -> pd.DataFrame:
    """NOIRLab Source Catalog DR2 rows (query.nsc). Use r or estimate it from i, then g, for ranking.
    r_proxy records the band used for an estimate. Radius 1.2 times the second-moment semi-axis,
    angle north through east. Without both axes and an angle, use a circle. class_star >= .95
    in the range [0, 1] marks a star. Gaia does better.
    """
    t = t.reset_index(drop=True)
    o = _blank(len(t))

    def column(name):
        return _measured(pd.to_numeric(t[name], errors="coerce")) if name in t else np.full(len(t), np.nan)

    o["ra"], o["dec"], o["type"], o["catalog"] = floats(t["ra"]), floats(t["dec"]), "NSC", "NSC"
    mag, proxy = np.full(len(t), np.nan), np.full(len(t), "", dtype=object)
    for band, offset in (("r", 0.), ("i", .3), ("g", -.5)):   # typical galaxy colours for ranking only
        m = column(band + "mag")
        use = np.isnan(mag) & (m > 0) & (m < 50)
        mag[use] = m[use] + offset
        if band != "r":
            proxy[use] = band
    o["flux_r"], o["r_proxy"] = 10 ** (-.4 * (mag - 22.5)), proxy
    a, b, theta = column("asemi"), column("bsemi"), column("theta")
    valid = (a > 0) & (b > 0) & (b <= a) & np.isfinite(theta)
    o["a"] = np.maximum(1.2 * np.where(a > 0, a, 0.), .5)
    o["r_half"] = o["a"]
    o["q"] = np.maximum(np.divide(b, a, out=np.ones(len(t)), where=valid), .05)
    o["pa"] = np.radians(np.where(valid, theta, 0.))
    score = column("class_star")
    o["is_star"] = (score >= .95) & (score <= 1.)
    o["depth_r"] = DEPTH_R["NSC"]
    return o


def candidates_from_xsc(t: pd.DataFrame) -> pd.DataFrame:
    """2MASS extended sources (query.twomass_xsc). Remove flagged fragments, artifacts and visually
    classified non-extended sources. The K(Vega) + 2.7 estimate is only a ranking proxy for r. Size is the
    J half-light radius, else half the K20 radius. Angles run north through east."""
    t = t.reset_index(drop=True)
    t.columns = ["dec" if str(k).lower() == "decl" else str(k).lower() for k in t]
    if not t.columns.is_unique:
        raise ValueError("duplicate 2MASS XSC columns after normalising field names")
    bad = _xsc.rejected(t.get("cc_flg", t.get("cc", np.full(len(t), ""))), t.get("vc", np.full(len(t), np.nan)))
    k, j, r = (floats(t[name]) for name in ("k_m_k20fe", "j_r_eff", "r_k20fe"))
    good_k = _xsc.valid_mag(k)
    size = np.where(np.isfinite(j) & (j > 0), j, np.where(np.isfinite(r) & (r > 0), .5 * r, np.nan))
    # Legacy cutouts may have neither flag. Fragments have nulled sizes and photometry.
    keep = ~bad & (good_k | np.isfinite(size))
    t = t[keep].reset_index(drop=True)
    o = _blank(len(t))
    o["ra"], o["dec"], o["type"], o["catalog"] = floats(t["ra"]), floats(t["dec"]), "XSC", "XSC"
    o["flux_r"] = 10 ** (-.4 * (np.where(good_k, k, np.nan)[keep] + 2.7 - 22.5))
    o["r_proxy"] = np.where(good_k[keep], "2mass_ks", "")
    if "designation" in t:
        o["designation"] = strings(t["designation"])
    o["a"] = np.maximum(np.where(np.isfinite(size), size, 2.)[keep], .5)
    o["r_half"] = o["a"]
    q, pa = _catalogue_axes(t["sup_ba"], t["sup_phi"])
    o["q"], o["pa"] = np.maximum(q, .05), np.radians(pa)
    o["depth_r"] = DEPTH_R["XSC"]
    return o


def mark_gaia_stars(c: pd.DataFrame, gaia: pd.DataFrame, snr=20.0, match_arcsec=1.0, blend_mag=1.0) -> pd.DataFrame:
    """Copy of candidates with is_star set where a Gaia source with proper motion or parallax above `snr` sigma lies within
    match_arcsec (gaia as from query.gaia: ra, dec, pm_snr, plx_snr, Gmag).  The point-source flag alone let stars in as hosts.
    A source more than blend_mag brighter in r than the star's G is a galaxy with a star on it (common at low latitude) and stays."""
    c = c.copy()
    if gaia is None or not len(gaia) or not len(c):
        return c
    pm, plx = _astrometry.finite(gaia.pm_snr), _astrometry.finite(gaia.plx_snr)
    g = gaia[_valid_positions(gaia) & ((pm >= snr) | (plx >= snr))].reset_index(drop=True)
    valid = _valid_positions(c)
    if not len(g) or not valid.any():
        return c
    d, j = cKDTree(sky.unit_vectors(g.ra, g.dec)).query(sky.unit_vectors(c.ra[valid], c.dec[valid]))
    G = g.Gmag.astype(float).to_numpy()[j] if "Gmag" in g else np.full(len(j), np.nan)
    r = 22.5 - 2.5 * np.log10(np.clip(c.flux_r[valid].astype(float).fillna(0).to_numpy(), 1e-12, None))
    galaxy = np.isfinite(G) & (r < G - blend_mag)
    c.loc[valid, "is_star"] = c.is_star[valid].astype(bool).to_numpy() | ((sky.chord_to_arcsec(d) <= match_arcsec) & ~galaxy)
    return c


# ------------------------------------------------------------------ spectroscopic redshifts
class SpecZ:
    """Spectroscopic redshifts with a trust order.

    Table columns: ra, dec, z, src, rank (0 = most trusted), optional pedigree and z_err. If present,
    is_spec and native survey quality flags are checked before matching. Keep a
    supplied DESI or SDSS primary flag filled for that survey, even when merging
    tables. A QSO can supply a redshift but cannot establish a unique galaxy nucleus.
    The pedigree
    'sn_targeted_site_fibre' marks a fibre that was aimed at the transient: it can carry the
    transient's own (template) redshift, so it counts only within 1" of a resolved galaxy's centre.
    Anything starting 'sn_' is never treated as independent evidence.  Rows without a finite position and redshift are dropped.
    """

    def __init__(self, table: pd.DataFrame | None = None):
        if table is not None and len(table):
            table = spectrum_columns(table[host_spec_mask(table, default=True)])
        if table is None or not len(table):
            table = pd.DataFrame({"ra": [], "dec": [], "z": [], "src": [], "rank": []})
        # a blank or a sentinel such as -99 is no redshift: it must not disagree with the transient, nor hide a good spectrum
        cols = ["ra", "dec", "z"]
        num = table[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float, na_value=np.nan)
        keep = np.isfinite(num[:, 0]) & (np.abs(num[:, 1]) <= 90.) & _is_z(num[:, 2])
        t = table[keep].reset_index(drop=True).copy()
        t[cols] = num[keep]       # retain the conversion for saved text tables, including discordance checks
        t["rank"] = pd.to_numeric(t["rank"], errors="coerce").astype(float).fillna(np.inf) if "rank" in t else 2
        if "pedigree" not in t:
            t["pedigree"] = "independent"
        t["pedigree"] = t.pedigree.astype("string").fillna("independent").str.strip().str.lower()
        self.t = t
        self.tree = cKDTree(sky.unit_vectors(t.ra, t.dec)) if len(t) else None

    def at(self, ra, dec, type_="", rules=RULES):
        """(z, source, flag) of the galaxy at this position; flag is 'ok', 'none' or 'ambiguous'."""
        return self.measurement(ra, dec, type_, rules)[:3]

    def measurement(self, ra, dec, type_="", rules=RULES):
        """As at(), with a fourth value for the quoted error of a unique top-ranked spectrum.

        A median has no individual measurement error, even if it coincides with one of the inputs.
        The 6dFGS field e_cz is in km/s. Use it directly so a stale converted value cannot leak in.
        """
        missing = (np.nan, "none", "none", np.nan)
        if self.tree is None:
            return missing
        idx = self.tree.query_ball_point(sky.unit_vectors(ra, dec)[0], sky.chord(rules.spec_arcsec))
        if not idx:
            return missing
        s = self.t.iloc[idx]
        # A spectrum of the transient must not enter the median (or overwrite
        # the provenance) of an independent galaxy redshift, even at equal rank.
        independent = ~s.pedigree.str.startswith("sn_")
        if independent.any():
            s = s[independent]
        elif s.pedigree.eq("sn_targeted_site_fibre").any():
            near = sky.separation(ra, dec, s.ra.to_numpy(), s.dec.to_numpy()) <= 1.0
            resolved = str(type_).strip().upper() in ("REX", "EXP", "DEV", "SER", "PS1", "NSC", "XSC")
            s = s[~s.pedigree.eq("sn_targeted_site_fibre") | (near & resolved)]
            if not len(s):
                return missing
        s = s.sort_values("rank", kind="stable")
        top = s[s["rank"] == s["rank"].iloc[0]].z.to_numpy(float)
        if np.ptp(top) > rules.spec_agree:
            return np.nan, "ambiguous" if independent.any() else "ambiguous:sn_pedigree", "ambiguous", np.nan
        src = str(s.src.iloc[0])
        err = np.nan
        if len(top) == 1:
            key = "e_cz" if src.strip().upper() == "6DFGS" else "z_err"
            if key in s:
                try:
                    e = float(s[key].iloc[0]) / (sky.C_KMS if key == "e_cz" else 1.)
                except (TypeError, ValueError, OverflowError):
                    e = np.nan
                if 0 < e <= 1:
                    err = e
        if str(s.pedigree.iloc[0]).startswith("sn_"):
            src += ":sn_pedigree"
            if str(s.pedigree.iloc[0]) == "sn_targeted_site_fibre":
                src += ":site_centre"
        return float(np.median(top)), src, "ok", err

    @staticmethod
    def discordant(core, rules):
        """Test direct spectra tightly and allow for flow corrections in compilations."""
        if "pedigree" in core:
            core = core[~core.pedigree.str.startswith("sn_")]
        direct = core[core.src.astype("string").str.strip().str.upper().isin(DIRECT_SURVEYS)]
        return (direct.z.max() - direct.z.min() > rules.spec_agree
                or core.z.max() - core.z.min() > rules.spec_tol_min)

    def review_centre(self, g, rules):
        """Nearby leads and incompatible redshifts, including surveys below the adopted spectrum's rank."""
        leads = []
        if self.tree is not None:
            radius = max(5., rules.spec_arcsec)
            idx = self.tree.query_ball_point(sky.unit_vectors(g.ra, g.dec)[0], sky.chord(radius))
        if self.tree is not None and idx:
            t = self.t.iloc[idx]
            sep = sky.separation(g.ra, g.dec, t.ra.to_numpy(), t.dec.to_numpy())
            t = t.assign(offset_arcsec=sep).sort_values("offset_arcsec")
            if not np.isfinite(g.zspec):
                leads = [f"{r.src} z={r.z:.7g} at {r.offset_arcsec:.2f} arcsec" for r in t.itertuples()]
            core = t[(t.offset_arcsec <= rules.spec_arcsec) & ~t.pedigree.str.startswith("sn_")]
            if self.discordant(core, rules):
                details = ", ".join(f"{r.src} {r.z:.7g}" for r in core.itertuples())
                return leads, f"conflicting central redshifts ({details})"
        if getattr(g, "_zspec_conflict", False):
            return leads, "catalogue and adopted redshifts disagree at the host centre"
        return leads, ""

    def unique_nucleus(self, original, alt, z, tol, rules):
        """A second compatible fibre location can reveal a nucleus absent from the galaxy list."""
        if self.tree is None:
            return False
        idx = self.tree.query_ball_point(sky.unit_vectors(original.ra, original.dec)[0],
                                         sky.chord(rules.cluster_arcsec + rules.spec_arcsec))
        t = self.t.iloc[idx]
        inside = sky.separation(alt.ra, alt.dec, t.ra.to_numpy(), t.dec.to_numpy()) <= rules.spec_arcsec
        if self.discordant(t[inside], rules):
            return False
        direct = t.src.isin(["DESI", "SDSS"]) & (abs(t.z - z) <= tol) & ~t.pedigree.astype(str).str.startswith("sn_")
        near = sky.separation(original.ra, original.dec, t.ra.to_numpy(), t.dec.to_numpy()) <= rules.cluster_arcsec
        if "spectype" in t:
            direct_galaxy = direct & t.spectype.fillna("GALAXY").astype(str).str.strip().str.upper().eq("GALAXY")
        else:
            direct_galaxy = direct
        return (direct_galaxy & inside).any() and not (direct & near & ~inside).any()


OTHER_KEYS = ("ra", "dec", "catalog", "source_id", "type", "r_half", "flux_g", "flux_r", "flux_z", "r_proxy",
              "zspec", "zspec_err", "zspec_src", "zspec_state", "zspec_review", "zphot", "name")


def _json(v):
    """A value for JSON: ids as text (they exceed 2^53), nan as None."""
    if v is None or v is pd.NA or isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    return float(v) if isinstance(v, (float, np.floating)) else str(v)


def _position(ra, dec):
    """Check a transient's sky position before querying archives or reporting an empty field."""
    ra, dec = float(ra), float(dec)
    if not np.isfinite(ra) or not -90. <= dec <= 90.:
        raise ValueError("ra must be finite and dec must lie in [-90, 90] degrees")
    return ra, dec


def _is_z(z):
    """Where an array holds a redshift, and neither nan nor a sentinel (see known_z)."""
    return np.isfinite(z) & (z > Z_MIN) & (z < Z_MAX)


def known_z(z):
    """z as a float; nan for None, nan or a sentinel such as -9, -99 (at or below Z_MIN) or 99 (at or above Z_MAX)."""
    z = float(z) if z is not None and z is not pd.NA else np.nan
    return z if np.isfinite(z) and Z_MIN < z < Z_MAX else np.nan


def is_nearby(z, rules=NEARBY, z_err=np.nan):
    """Is a transient at heliocentric z reviewed by catalogued galaxies (decide_nearby)?  Also at a blueshift: those are the nearest.
    With an error above .02 (a photometric redshift) it is, where lowest_z lies below the limit: z = .04 +- .03 may well be nearby.
    779 published hosts of REAL supernovae with a SYNTHETIC redshift error of .03, three draws each: with this and the wider window of redshift_vote
    2,246 of 2,337 decisions name the published host, 2,217 without; wrong firm hosts fall from 28 to 21.  Error .05: 2,236, 2,198, 22, 29."""
    return bool(rules.near_zmax > 0 and z is not None and np.isfinite(z) and Z_MIN < lowest_z(z, z_err) < rules.near_zmax)


def lowest_z(z, z_err=np.nan):
    """The lowest redshift to reckon with: z itself, or 1 z_err below it (at least .003) for a photometric redshift, z_err above .02."""
    e = _z_sigma(z_err)
    return z if not e > 0.02 or not np.isfinite(z) else min(z, max(z - e, 0.003))


def _z_sigma(z_err):
    return float(z_err) if z_err is not None and z_err is not pd.NA and 0 < z_err < Z_MAX else 0.005


def z_tolerance(z_err=np.nan, rules=RULES):
    """Largest |z_host - z_transient| at which a spectrum supports a host: 3 z_err, at least spec_tol_min (.005), at most .06.

    A template redshift has sigma near .005, so a missing z_err counts as that.  A wider agreement (a photometric redshift of the
    transient) is no longer evidence for one galaxy among many.  It does not speak against the galaxy either: see redshift_state."""
    return max(rules.spec_tol_min, 3 * min(_z_sigma(z_err), 0.02))


def redshift_state(z_host, z, z_err=np.nan, rules=RULES):
    """What a host spectrum says about a transient at z +- z_err: 'consistent' within z_tolerance, 'inconsistent' beyond it and
    beyond 3 z_err, 'uncertain' between the two (only for z_err above .02), 'no_transient_z' without a transient redshift."""
    z_host = known_z(z_host)
    z = known_z(z)
    if not np.isfinite(z_host):
        return "none"
    if not np.isfinite(z):
        return "no_transient_z"
    dz, tol = abs(z_host - z), z_tolerance(z_err, rules)
    return "consistent" if dz <= tol else "uncertain" if dz <= max(tol, 3 * _z_sigma(z_err)) else "inconsistent"


def _zphot_allows(lo, hi, z, z_err, rules):
    """Does a 95 % photo-z interval allow the transient's z?  Its error counts at 2 sigma where that is more than zphot_pad."""
    pad = max(rules.zphot_pad, 2 * _z_sigma(z_err))
    return bool(lo - pad <= z <= hi + pad)


# ------------------------------------------------------------------ one galaxy named by one or more votes
@dataclass
class Galaxy:
    ra: float
    dec: float
    catalog: str = "position_only"
    source_id: object = pd.NA
    type: str = ""
    r_half: float = np.nan
    a: float = 0.5
    q: float = 1.0
    pa: float = 0.0
    sersic: float = np.nan
    flux_g: float = np.nan
    flux_r: float = np.nan
    flux_z: float = np.nan
    zphot: float = np.nan
    zphot_lo: float = np.nan
    zphot_hi: float = np.nan
    has_profile: bool = False
    zspec: float = np.nan
    zspec_src: str = "none"
    zspec_state: str = "none"       # consistent, uncertain, inconsistent (redshift_state), none, ambiguous, no_transient_z
    voters: list = field(default_factory=list)
    families: set = field(default_factory=set)
    prob: float = np.nan
    isophote: tuple | None = None
    n_votes: int = 0
    merged: bool = False
    promoted: bool = False
    zphot_excludes: bool = False
    also_named: list = field(default_factory=list)
    voter_zspec: float = np.nan     # redshift carried by a voting catalogue, used when no spectrum is matched
    name: str = ""                  # catalogue name, when a catalogue of named galaxies chose it
    blend: float = np.nan           # maximum neighbour-to-source flux ratio in r and z
    r_proxy: str = ""               # bands used when flux_r is estimated for a vote
    zspec_err: float = np.nan       # quoted uncertainty of a single matched spectrum, before peculiar velocity
    _offset_profile: Galaxy | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def matched(self):
        return self.catalog != "position_only"

    @property
    def independent_z_state(self):
        """Keep an SN-derived value for review, but never let it choose or rule out a galaxy."""
        return "none" if "sn_pedigree" in self.zspec_src else self.zspec_state

    @property
    def zspec_review(self):
        """A spectrum to inspect before use, independently of confidence in the sky position."""
        return spectrum_review(self.zspec, self.zspec_src, self.zspec_state,
                               "discordant_spectra" if getattr(self, "_zspec_conflict", False) else "")

    def d_dlr(self, ra, dec):
        if not self.matched:
            return np.nan
        dx, dy = sky.offsets(ra, dec, self.ra, self.dec)
        return float(sky.ellipse_radius(dx, dy, self.a, self.q, self.pa))

    def light_at(self, ra, dec):
        """Model surface brightness at a point (flux_r units per arcsec^2); nan without a fitted profile."""
        if not self.has_profile or not (np.isfinite(self.flux_r) and self.flux_r > 0):
            return np.nan
        n = 4.0 if self.type == "DEV" else self.sersic if (self.type == "SER" and self.sersic > 0) else 1.0
        a = max(self.a, 0.6 if self.type == "PSF" else 0.3)
        return float(sky.sersic_light(self.flux_r, a, self.q, n, self.d_dlr(ra, dec)))

    def in_isophote(self, ra, dec):
        if self.isophote is None:
            return False
        a, q, pa = self.isophote
        q, pa = _catalogue_axes(q, pa)
        dx, dy = sky.offsets(ra, dec, self.ra, self.dec)
        return bool(sky.ellipse_radius(dx, dy, a, q, np.radians(pa)) <= 1.0)


def logm_proxy(g: Galaxy, z):
    """Rough stellar mass (Bell+03 g-r, no K correction), for binning and sanity checks only.  Use measure.py for a mass."""
    if g.r_proxy or not (np.isfinite(z) and z > 0 and np.isfinite(g.flux_r) and g.flux_r > 0 and np.isfinite(g.flux_g) and g.flux_g > 0):
        return np.nan
    m_r = 22.5 - 2.5 * np.log10(g.flux_r) - COSMO.mu(z)
    return float(-0.306 + 1.097 * (-2.5 * np.log10(g.flux_g / g.flux_r)) - 0.15 - 0.4 * (m_r - 4.67))


class _Columns(dict):
    """The columns of a table as arrays, each read once: a decision looks at some of them twenty times, and pandas takes longer to hand
    them over than numpy to use them."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    def __missing__(self, k):
        self[k] = v = self.table[k].to_numpy()
        return v


class _Scene:
    """Catalogue rows around one transient, plus the lookups the rule needs."""

    def __init__(self, ra, dec, z, z_err, cands, specz, rules, counts=None):
        self.ra, self.dec, self.z, self.z_err, self.tol, self.rules = ra, dec, z, z_err, z_tolerance(z_err, rules), rules
        cands = list(cands)
        self.unfitted_near = _unfitted_near(ra, dec, cands, rules)
        kept = [c[_eligible(c)].reset_index(drop=True) for c in cands if c is not None and len(c)]
        self.cands = [c for c in kept if len(c)]
        self.cols = [_Columns(c) for c in self.cands]                       # in the order of cands
        self.primary = self.cands[0] if self.cands and bool(self.cands[0].has_profile.any()) else None
        self.specz, self.counts = specz or SpecZ(), counts

    def fill(self, g: Galaxy, ra, dec, votes=()):
        """Attach the nearest catalogue source within counterpart_arcsec, then the redshift evidence."""
        g.ra, g.dec, g.catalog, g.source_id, g.type = float(ra), float(dec), "position_only", pd.NA, ""
        for k in ("r_half", "sersic", "flux_g", "flux_r", "flux_z", "zphot", "zphot_lo", "zphot_hi"):
            setattr(g, k, np.nan)
        g.a, g.q, g.pa, g.has_profile = 0.5, 1.0, 0.0, False
        g.r_proxy = ""
        g.blend = g.voter_zspec = np.nan
        cat_z, cat_src = np.nan, ""
        for c, t in zip(self.cands, self.cols):
            s = sky.separation(ra, dec, t["ra"], t["dec"])
            j = int(np.argmin(s))
            if s[j] <= self.rules.counterpart_arcsec:
                g.ra, g.dec, g.catalog, g.source_id, g.type = float(t["ra"][j]), float(t["dec"][j]), t["catalog"][j], c.source_id.iat[j], str(t["type"][j])
                for k in ("r_half", "a", "q", "pa", "sersic", "flux_g", "flux_r", "flux_z", "zphot", "zphot_lo", "zphot_hi"):
                    setattr(g, k, float(t[k][j]))
                g.has_profile, cat_z, cat_src = bool(t["has_profile"][j]), known_z(t["zspec"][j]), str(t["zspec_src"][j])
                g.blend = float(t["blend"][j]) if "blend" in c else np.nan
                if "r_proxy" in c and pd.notna(t["r_proxy"][j]):
                    g.r_proxy = str(t["r_proxy"][j])
                break
        # The vote cluster can be much larger than a fibre match. Always use the
        # final image position, including after a knot is folded into its parent.
        zs = [zv for v in votes if np.isfinite(zv := known_z(v.zspec))
              and sky.separation(v.ra, v.dec, g.ra, g.dec) <= self.rules.spec_arcsec]
        if zs and np.ptp(zs) <= self.rules.spec_agree:
            g.voter_zspec = float(np.median(zs))
        self._redshift(g, cat_z, cat_src)
        if zs and not np.isfinite(g.voter_zspec):
            if g.independent_z_state == "none":
                g.zspec_src = g.zspec_state = "ambiguous"
            else:
                g._zspec_conflict = True
        return g

    def _redshift(self, g, cat_z, cat_src):
        if isinstance(self.specz, SpecZ) and type(self.specz).at is SpecZ.at:
            z, src, flag, err = self.specz.measurement(g.ra, g.dec, g.type, self.rules)
        else:  # existing custom matchers implement only the three-value at() interface
            z, src, flag = self.specz.at(g.ra, g.dec, g.type, self.rules)
            err = np.nan
        if flag == "none" or "sn_pedigree" in src:
            if np.isfinite(cat_z) and cat_z > 0:
                z, src, flag, err = cat_z, cat_src, "ok", np.nan
            elif np.isfinite(g.voter_zspec):
                z, src, flag, err = g.voter_zspec, "voter_catalogue", "ok", np.nan
        g.zspec, g.zspec_src, g.zspec_err = z, src, err
        g._zspec_conflict = any(np.isfinite(value) and abs(value - z) > self.rules.spec_tol_min
                                for value in (cat_z, g.voter_zspec))
        if flag != "ok":
            g.zspec_state = flag
        else:
            g.zspec_state = redshift_state(z, self.z, self.z_err, self.rules)
        known = np.isfinite(self.z) and _photoz_interval(g.zphot_lo, g.zphot, g.zphot_hi, g.catalog == "LS")
        self_ok = known and _zphot_allows(g.zphot_lo, g.zphot_hi, self.z, self.z_err, self.rules)
        g.zphot_excludes = bool(g.independent_z_state == "none" and known and not self_ok)
        g._zphot_ok = bool(self_ok)

    def galaxy(self, ra, dec, families=(), voters=(), n=1, *, votes=()):
        return self.fill(Galaxy(ra, dec, families=set(families), voters=list(voters), n_votes=n), ra, dec, votes)

    def local_votes(self, c, votes):
        """Only position votes for this image source support its centre."""
        local = [v for v in votes if sky.separation(v.ra, v.dec, c.ra, c.dec) <= self.rules.counterpart_arcsec]
        c.voters, c.families, c.n_votes = [v.voter for v in local], {v.family for v in local}, len(local)
        c.prob = max((v.prob for v in local if v.voter == self.rules.prefer and np.isfinite(v.prob)), default=np.nan)
        c.isophote = next((v.ellipse for v in reversed(local) if v.ellipse is not None), None)

    # ---- votes to clusters
    def clusters(self, votes):
        n = len(votes)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        ra, dec = np.array([v.ra for v in votes], float), np.array([v.dec for v in votes], float)
        for i in range(n):
            for j in np.flatnonzero(sky.separation(ra[i], dec[i], ra, dec) <= self.rules.cluster_arcsec):
                a, b = find(i), find(int(j))
                if a != b:
                    parent[b] = a
        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(votes[i])
        out = []
        for g in groups.values():          # votes come in order of trust: the first gives the reference position
            c = Galaxy(g[0].ra, g[0].dec, voters=[v.voter for v in g], families={v.family for v in g}, n_votes=len(g))
            c.prob = max([v.prob for v in g if v.voter == self.rules.prefer and np.isfinite(v.prob)], default=np.nan)
            for v in g:
                if v.ellipse is not None:
                    c.isophote = v.ellipse
            ref, c.also_named = self._which_source(g)
            self.fill(c, *(ref or (g[0].ra, g[0].dec)), votes=g)
            if self.rules.calibrated and len(g) > 1:
                if c.has_profile:
                    # PS1 alone can split one large galaxy into many detections.
                    self.local_votes(c, g)
                elif not c.matched and self.primary is not None:
                    # The trusted first position has no image counterpart. If a
                    # different vote names a fitted profile, keep the two pieces
                    # of evidence separate. Multiple named profiles would already
                    # have been resolved by _which_source.
                    for v in g[1:]:
                        other = self.galaxy(v.ra, v.dec, votes=g)
                        if other.has_profile:
                            self.local_votes(other, g)
                            self.local_votes(c, g)
                            c._offset_profile = other
                            break
            out.append(c)
        return out

    def _inside(self, ra, dec, rows):
        dx, dy = sky.offsets(ra, dec, rows.ra.to_numpy(), rows.dec.to_numpy())
        return sky.ellipse_radius(dx, dy, rows.a.to_numpy(float), rows.q.to_numpy(float), rows.pa.to_numpy(float))

    def _which_source(self, group):
        """Votes within 5" may point at a knot and at its galaxy, or at two galaxies.  Take the source most families name; between
        equals the brighter one or, with rules.light_tiebreak and no spectrum that agrees, the one with more light at the transient.
        A named source frag_ratio brighter that holds it wins.  Without this the position is whatever the first voter picked."""
        d = self.primary
        if d is None or len(group) < 2:
            return None, []
        named = {}
        for v in group:
            s = sky.separation(v.ra, v.dec, d.ra.to_numpy(), d.dec.to_numpy())
            j = int(np.argmin(s))
            if s[j] <= self.rules.counterpart_arcsec:
                named.setdefault(j, set()).add(v.family)
        if len(named) < 2:
            return None, []
        # Resolve spectra *before* coalescing nearby votes. Otherwise a bright
        # background galaxy can swallow the only centre at the transient's z.
        sources = {j: self.galaxy(d.ra[j], d.dec[j], votes=group) for j in named}
        active = [j for j in named if sources[j].independent_z_state != "inconsistent"] or list(named)
        f = _measured(d.flux_r)
        lit = dict.fromkeys(active, 0.0)
        if self.rules.light_tiebreak and not any(sources[j].independent_z_state in ("consistent", "ambiguous") for j in active):
            lit = {j: 0.0 if sources[j].type == "PSF" else np.nan_to_num(_light(sources[j], self.ra, self.dec) * _z_weight(sources[j], self.rules, self.z)) for j in active}
        # A NaN in a tuple makes max depend on which voter appeared first.
        best = max(active, key=lambda j: (len(named[j]), lit[j], f[j] if np.isfinite(f[j]) else -np.inf))
        if f[best] > 0:
            x = self._inside(d.ra[best], d.dec[best], d)
            par = [p for p in active if p != best and f[p] >= self.rules.frag_ratio * f[best] and x[p] <= self.rules.frag_dlr
                   and not self._separate(sources[p], sources[best])]
            if par:
                best = max(par, key=lambda p: f[p])
        return (float(d.ra[best]), float(d.dec[best])), [(float(d.ra[j]), float(d.dec[j]), named[j]) for j in named if j != best]

    @staticmethod
    def _separate(a, b):
        """Two measured redshifts can veto folding a faint source into a brighter one."""
        return (a.independent_z_state != "none" and b.independent_z_state != "none"
                and np.isfinite(a.zspec) and np.isfinite(b.zspec) and abs(a.zspec - b.zspec) > 0.002)

    def merge_pieces(self, cs):
        """Fold a cluster into a much brighter one that contains it, unless their spectra differ."""
        cs = sorted(cs, key=lambda c: -(c.flux_r if np.isfinite(c.flux_r) else -1))
        keep = []
        for b in cs:
            for a in keep:
                if not (np.isfinite(a.flux_r) and np.isfinite(b.flux_r) and b.flux_r > 0) or a.flux_r / b.flux_r < self.rules.frag_ratio:
                    continue
                if not ((a.matched and a.d_dlr(b.ra, b.dec) <= self.rules.frag_dlr) or a.in_isophote(b.ra, b.dec)):
                    continue
                if a.independent_z_state == "inconsistent" or self._separate(a, b):
                    continue
                a.voters += b.voters
                a.families |= b.families
                a.n_votes += b.n_votes
                a.merged = True
                a.prob = a.prob if np.isfinite(a.prob) else b.prob
                break
            else:
                keep.append(b)
        return keep

    def parents(self, g):
        """Primary-catalogue galaxies much brighter than g that contain it, brightest first."""
        d = self.primary
        if d is None or not g.has_profile or not (np.isfinite(g.flux_r) and g.flux_r > 0):
            return []
        t = self.cols[0]
        f = t["flux_r"].astype(float)
        i = np.flatnonzero(np.isfinite(f) & (f >= self.rules.frag_ratio * g.flux_r) & (t["type"] != "PSF"))
        if not len(i):
            return []
        dx, dy = sky.offsets(g.ra, g.dec, t["ra"][i], t["dec"][i])
        s = np.hypot(dx, dy)
        i = i[(s <= 60) & (s > 0.5) & (sky.ellipse_radius(dx, dy, t["a"][i], t["q"][i], t["pa"][i]) <= self.rules.frag_dlr)]
        return [(float(t["ra"][j]), float(t["dec"][j]), str(t["type"][j])) for j in i[np.argsort(-f[i])]]

    def parent_allowed(self, g, votes):
        """The brightest parent whose spectrum contradicts neither the transient nor g."""
        for ra, dec, _ in self.parents(g):
            parent = self.galaxy(ra, dec, votes=votes)
            if parent.independent_z_state == "inconsistent" or self._separate(g, parent):
                continue
            return ra, dec
        return None

    def competing_centre(self, g, votes):
        """Find a resolved neighbour missed by the image vote, including outside the DLR cut.

        A poor deblend is evidence against a centre, not evidence for a new redshift.
        Change the provisional centre only when independent imaging and a spectrum
        agree on a unique nucleus inside the original half-light ellipse.
        """
        rules = self.rules
        if (not self.cands or not (g.has_profile or g.catalog == "PS1") or g.type == "PSF" or g.independent_z_state != "none"
                or not np.isfinite(g.flux_r) or g.flux_r <= 0):
            return None
        d, t = self.cands[0], self.cols[0]
        if t["catalog"][0] != g.catalog:
            return None
        sep = sky.separation(g.ra, g.dec, t["ra"], t["dec"])
        nearby = (sep > rules.counterpart_arcsec) & (sep <= rules.cluster_arcsec)
        if not nearby.any():
            return None
        # Every test below needs a blended g or some redshift near it: without either no neighbour has to be looked up.
        if not (g.blend > rules.blend_limit or np.isfinite(t["zspec"][nearby].astype(float)).any() or any(np.isfinite(known_z(v.zspec)) for v in votes)
                or self.specz.tree is not None and self.specz.tree.query_ball_point(
                    sky.unit_vectors(g.ra, g.dec)[0], sky.chord(rules.cluster_arcsec + rules.spec_arcsec))):
            return None
        candidates = []
        d = d[nearby]
        resolved = d.type.isin(["REX", "EXP", "DEV", "SER", "PS1"]) & (d.r_half > 0) & (d.flux_r > 0) & np.isfinite(d.flux_r)
        for r in d[resolved].itertuples():
            alt = self.galaxy(r.ra, r.dec, n=0, votes=votes)
            if alt.independent_z_state in ("inconsistent", "ambiguous") or alt.zphot_excludes:
                continue
            blend = g.blend > rules.blend_limit and alt.flux_r > g.flux_r
            direct = alt.zspec_state == "consistent" and alt.zspec_src in ("DESI", "SDSS")
            # A displaced catalogue redshift may point to a brighter distinct
            # peak even in a PS1-only field. It cannot locate a nucleus by itself.
            offset = alt.flux_r > g.flux_r and alt.zspec_state == "consistent" and np.isfinite(alt.voter_zspec)
            if blend or direct or offset:
                candidates.append((alt, direct, blend, offset))
        if not candidates:
            return None
        # Competing spectra take priority. For imaging alone, compare model
        # light at the transient rather than total brightness or sky distance.
        def key(item):
            alt, direct, _, offset = item
            return (direct, offset, np.nan_to_num(alt.light_at(self.ra, self.dec)), alt.flux_r, -alt.ra, -alt.dec)
        alt, direct, blend, offset = max(candidates, key=key)
        self.local_votes(alt, votes)
        switch = False
        if (direct and g.has_profile and sum(s for _, s, _, _ in candidates) == 1 and g.d_dlr(alt.ra, alt.dec) <= 1
                and self.specz.unique_nucleus(g, alt, self.z, self.tol, rules)):
            for c in self.cands[1:]:
                if c.catalog.iloc[0] != "PS1":
                    continue
                def seen(obj):
                    return (sky.separation(obj.ra, obj.dec, c.ra.to_numpy(), c.dec.to_numpy()) <= rules.counterpart_arcsec).any()
                # A remote compact nucleus can be part of a large disc.
                # Require an actual blend before looking beyond the DLR cut.
                if (seen(alt) and not seen(g) and (blend or alt.d_dlr(self.ra, self.dec) <= rules.dlr_max)
                        and sky.separation(self.ra, self.dec, alt.ra, alt.dec) <= search_radius(self.z)):
                    switch = True
                    break
        return alt, direct, blend, offset, switch

    def competition(self, g, ra, dec, z, x_d25=np.nan):
        """Other galaxies in the first image table: (smallest d_DLR of one that is not a piece of g, galaxies within 60", r depth, light of
        the others at the transient over that of g (nan where g has none), [(share of that light over g's, galaxy) ...] with most light
        first).  Stars are already out of the tables.

        A piece is fainter by frag_ratio and lies within frag_dlr of g's own ellipse.  Light counts times the redshift weight (_z_weight).
        For it a source as faint that its neighbours outshine (`blend`) is a piece too, and so is any fainter source inside the D25 ellipse of
        a nearby galaxy (x_d25 given), but never one whose spectrum differs from g's; point sources do not count.  PS1, NSC and 2MASS cut a
        galaxy into parts of similar brightness: there only a source brighter than g and outside that ellipse counts."""
        if not self.cands:                 # the first table, which is also self.primary where that is set
            return np.nan, 0, np.nan, np.nan, []
        d, t = self.cands[0], self.cols[0]
        dx, dy = sky.offsets(ra, dec, t["ra"], t["dec"])
        sep = np.hypot(dx, dy)
        dd = sky.ellipse_radius(dx, dy, t["a"], t["q"], t["pa"])
        other = sky.separation(g.ra, g.dec, t["ra"], t["dec"]) > self.rules.counterpart_arcsec
        other &= in_circle(sep, dd, z, self.rules)
        f, small, within = t["flux_r"].astype(float), np.zeros(len(d), bool), np.zeros(len(d), bool)
        f[np.isnan(f)] = 0.0
        if g.matched and np.isfinite(g.flux_r) and g.flux_r > 0:
            small = f * self.rules.frag_ratio <= g.flux_r
            within = sky.ellipse_radius(*sky.offsets(t["ra"], t["dec"], g.ra, g.dec), g.a, g.q, g.pa) <= self.rules.frag_dlr
        depth = float(np.nanmedian(d.depth_r.to_numpy(float))) if "depth_r" in d and d.depth_r.notna().any() else np.nan
        apart = other & ~(small & within)
        out = float(dd[apart].min()) if apart.any() else np.inf, int((sep <= 60).sum()), depth
        own, ratio, rivals = _light(g, ra, dec) * _z_weight(g, self.rules, z), 0.0, []
        if not own > 0:
            return *out, np.nan, []
        if "blend" in d:
            within |= t["blend"].astype(float) > self.rules.blend_limit
        light = np.where(other & (t["type"] != "PSF"), np.nan_to_num(_source_light(t, dd)), 0.0)
        for i in np.flatnonzero(light > 1e-3 * own):
            o = self.galaxy(t["ra"][i], t["dec"][i], n=0)
            inside = np.isfinite(x_d25) and g.in_isophote(o.ra, o.dec)
            if g.has_profile:
                piece = (small[i] and within[i] or inside and f[i] < g.flux_r) and not self._separate(o, g)
            else:
                piece = inside or f[i] <= g.flux_r
            w = 0.0 if piece else light[i] * _z_weight(o, self.rules, z)
            ratio += w / own
            if w > 0:
                rivals.append((float(w / own), o))
        return *out, float(ratio), sorted(rivals, key=lambda x: -x[0])

    def p_chance(self, g):
        """Chance that an unrelated source this bright lies this close (Bloom+02), with the local count and, if given, the sky count."""
        if not (np.isfinite(g.flux_r) and g.flux_r > 0):
            return np.nan
        n = 0
        if self.primary is not None:
            t = self.cols[0]
            near = sky.separation(self.ra, self.dec, t["ra"], t["dec"]) <= 60
            n = max(int((t["flux_r"].astype(float)[near & (t["type"] != "PSF")] >= 0.999 * g.flux_r).sum()) - 1, 0)
        sigma = (n + 0.5) / (np.pi * 60.0 ** 2)
        if self.counts is not None:
            sigma = 0.5 * (sigma + float(np.interp(22.5 - 2.5 * np.log10(g.flux_r), *self.counts)))
        rh = g.r_half if np.isfinite(g.r_half) else 0.0
        r2 = float(sky.separation(self.ra, self.dec, g.ra, g.dec)) ** 2 + 4 * rh ** 2
        return float(1 - np.exp(-np.pi * r2 * sigma))


# ------------------------------------------------------------------ the decision
@dataclass
class HostDecision:
    status: str                         # ok, no_host, or incomplete (archive failure and no candidate)
    klass: str                          # firm, fair, doubtful, no_host, incomplete
    score: float
    host: Galaxy | None = None
    runner_up: Galaxy | None = None
    reasons: list = field(default_factory=list)     # (what, points) for every penalty or cap
    d_dlr: float = np.nan
    sep_arcsec: float = np.nan
    sep_kpc: float = np.nan
    p_chance: float = np.nan
    runner_up_light_share: float = np.nan           # share of local light at the transient held by the runner-up
    logm_proxy: float = np.nan
    n_dropped_far_votes: int = 0
    clusters: list = field(default_factory=list)
    x_d25: float = np.nan                           # decide_nearby: transient's distance from the host in its catalogued D25 radii
    p_host: float = np.nan                          # probability that the named galaxy is the host (probability(); calibrated on planted positions)
    p_none: float = np.nan                          # probability that the host is in none of the catalogues asked (too faint, or hidden)
    rival: Galaxy | None = None                     # the other catalogued galaxy with most light at the transient, redshifts considered; no vote needed
    others: list = field(default_factory=list)      # (light at the transient over that of the host, redshifts considered; Galaxy) of every other candidate
    evidence: dict = field(default_factory=dict)    # the numbers the probabilities come from (see evidence_of)

    review_flags: list[str] = field(default_factory=list)
    nearby_spectra: list[str] = field(default_factory=list)  # leads only, never adopted by proximity
    image_catalog: str = ""                         # query.decide_tables: catalogue of the image vote (LS, PS1, NSC, XSC; ':ls_gap' after it)
    wise: dict = field(default_factory=dict)         # selected LS profile only, recorded after scoring

    def require_review(self, flag, message):
        """Keep the candidate and the raw score. Do not report probabilities outside calibration."""
        if self.host is None:
            return
        self.klass = "doubtful"
        self.p_host = self.p_none = np.nan
        if flag not in self.review_flags:
            self.review_flags.append(flag)
            self.reasons.append((message + ": review required", 0.))

    def flag_redshift_conflict(self):
        state = self.host.independent_z_state if self.host is not None else None
        if state in ("ambiguous", "inconsistent"):
            self.require_review("z_" + state, f"{state} host spectrum redshift")

    @property
    def p_other(self):
        """Probability that the host is another catalogued galaxy (the runner-up or a third)."""
        return 1.0 - self.p_host - self.p_none if np.isfinite(self.p_host) and np.isfinite(self.p_none) else np.nan

    @property
    def other_light_share(self):
        """Share of the light at the transient held by all other catalogued galaxies, each weighted by its redshift evidence."""
        r = self.evidence.get("rivals", np.nan)
        return r / (1.0 + r)

    def row(self):
        """Flat dict for a table."""
        o = dict(status=self.status, host_class=self.klass, review_flags="|".join(self.review_flags),
                 nearby_spectra="|".join(self.nearby_spectra), p_host=self.p_host, p_other=self.p_other, p_none=self.p_none, score=self.score, d_dlr=self.d_dlr,
                 sep_arcsec=self.sep_arcsec, sep_kpc=self.sep_kpc, p_chance=self.p_chance, logm_proxy=self.logm_proxy,
                 runner_up_light_share=self.runner_up_light_share, n_dropped_far_votes=self.n_dropped_far_votes, x_d25=self.x_d25,
                 d_dlr_other=self.evidence.get("d_other", np.nan), other_light_share=self.other_light_share, depth_r=self.evidence.get("depth_r", np.nan),
                 image_catalog=self.image_catalog, reasons="; ".join(f"{w} ({p:+g})" for w, p in self.reasons))
        for tag, g in (("host", self.host), ("alt", self.runner_up)):
            for k in (*OTHER_KEYS, "blend"):
                o[f"{tag}_{k}"] = getattr(g, k) if g is not None else None
            o[f"{tag}_voters"] = "|".join(sorted(set(g.voters))) if g is not None else ""
            o[f"{tag}_families"] = "|".join(sorted(g.families)) if g is not None else ""
        for band in ("w1", "w2"):
            for k in (f"flux_{band}", f"flux_{band}_err", f"fracflux_{band}"):
                o["host_" + k] = self.wise.get(k)
        ranked = _weights.ranked(self.others)
        o["others"] = json.dumps([dict({k: _json(getattr(g, k)) for k in OTHER_KEYS}, light=float(w))
                                  for w, g in ranked[:_weights.SAVED]]) if ranked else ""
        o["other_light_tail"] = sum((float(w) for w, _ in ranked[_weights.SAVED:]), 0.)
        return o

    def __str__(self):
        if self.status == "incomplete":
            return "incomplete host search: no candidate selected and some archives failed"
        if self.host is None:
            return "no host candidate selected" + (f" (probability that the host is too faint for every catalogue {self.p_none:.2f})" if np.isfinite(self.p_none) else "")
        h = self.host
        pr = f"p_host {self.p_host:.2f}, p_other {self.p_other:.2f}, p_none {self.p_none:.2f}; " if np.isfinite(self.p_host) else ""
        s = (f"{self.klass} host{' ' + h.name if h.name else ''} ({pr}score {self.score:g}/10) at {h.ra:.5f} {h.dec:+.5f}, {self.sep_arcsec:.1f}\" = {self.sep_kpc:.1f} kpc, "
             f"d_DLR {self.d_dlr:.2f}{f', {self.x_d25:.2f} D25 radii' if np.isfinite(self.x_d25) else ''}; {self._named(h)}; "
             f"spec-z {h.zspec:.5f} [{h.zspec_state}, {h.zspec_src}]")
        if self.reasons:
            s += "\n  reasons: " + "; ".join(f"{w} ({p:+g})" for w, p in self.reasons)
        if self.nearby_spectra:
            s += "\n  nearby spectra (unassigned): " + ", ".join(self.nearby_spectra)
        if h.zspec_review:
            s += "\n  spectrum requires review before use: " + h.zspec_review
        if self.runner_up is not None:
            r = self.runner_up
            s += (f"\n  runner-up{' ' + r.name if r.name else ''} at {r.ra:.5f} {r.dec:+.5f}, {self._named(r)}, "
                  f"light share {self.runner_up_light_share:.2f}")
        return s

    @staticmethod
    def _named(g):
        return "named by " + ", ".join(sorted(set(g.voters))) if g.voters else "no positional vote"


def decide(ra, dec, z, votes, candidates=(), specz=None, *, z_err=np.nan, z_cmb=None, tried=(), rules=RULES, counts=None, exclude=(), _last=True) -> HostDecision:
    """Identify the host from the votes.

    ra, dec      transient position, degrees
    z, z_err     heliocentric redshift of the transient (nan allowed)
    z_cmb        redshift used for the physical separation and mass proxy. If omitted, both use z as an approximation.
    votes        Vote objects in order of trust
    candidates   source tables in the common schema, best first (Legacy Surveys, then PS1, ...).  They must reach 60" from the
                 transient: the chance probability counts the sources there, and a narrower table makes p_host too sure
    specz        SpecZ, or None
    tried        families that were consulted, including those that returned nothing.  A silent family lowers
                 confidence, so a run that only asked one catalogue is not punished as if nine had stayed silent
    counts       optional (magnitude, cumulative sources per arcsec^2) for the chance probability
    exclude      voters to leave out, e.g. to test the answer against that voter
    """
    ra, dec = _position(ra, dec)
    z = known_z(z)
    zc = z if z_cmb is None else float(z_cmb)
    exclude = set(exclude)
    votes = [v for v in votes if v.voter not in exclude and np.isfinite(v.ra) and abs(v.dec) <= 90.]
    dropped = 0
    if votes and np.isfinite(zc) and zc > 0:
        lim = rules.max_kpc / COSMO.kpc_per_arcsec(max(zc, 1e-3))
        near = [v for v in votes if sky.separation(ra, dec, v.ra, v.dec) <= lim]
        dropped, votes = len(votes) - len(near), near
    if not votes:
        return _finish_none(HostDecision("no_host", "no_host", 0.0, n_dropped_far_votes=dropped), candidates, z, rules, ra, dec)
    sc = _Scene(ra, dec, z, z_err, candidates, specz, rules, counts)
    if sc.primary is not None and len(sc.primary) >= 10 and sky.separation(ra, dec, sc.primary.ra.to_numpy(), sc.primary.dec.to_numpy()).max() < 30:
        warnings.warn('the candidate table ends within 30" of the transient. Give all sources to 60", or p_host is too sure', stacklevel=2)
    cs = sc.merge_pieces(sc.clusters(votes))
    active = [c for c in cs if c.independent_z_state != "inconsistent"] or cs
    n_top = max(len(c.families) for c in active)
    top = [c for c in active if len(c.families) == n_top]
    tie = len(top) > 1
    pool = top
    shapes = sc.primary is not None      # fitted profiles (Legacy Surveys or a table like it); PS1 shreds big galaxies: sizes too small
    lit = [_light(c, ra, dec) * _z_weight(c, rules, z) for c in top] if rules.light_tiebreak and tie and shapes else []
    if lit and all(np.isfinite(lit)) and max(lit) > 0:
        pool = [top[int(np.argmax(lit))]]        # the galaxy whose light at the transient, weighted by its redshift evidence, is largest
    for test in (lambda c: c.independent_z_state == "consistent", lambda c: rules.prefer in c.voters):
        if len(pool) > 1:
            pool = [c for c in pool if test(c)] or pool
    win = min(pool, key=lambda c: c.d_dlr(ra, dec) if c.matched else 1e9)

    piece = None
    parent = sc.parent_allowed(win, votes)
    if parent is not None:          # the winner is a knot of a brighter galaxy: name the galaxy, keep the knot as runner-up
        piece = sc.galaxy(win.ra, win.dec, win.families, win.voters, win.n_votes, votes=votes)
        sc.fill(win, *parent, votes=votes)
        win.promoted = True

    why = []
    review = []
    competition = sc.competing_centre(win, votes) if rules.calibrated else None
    if competition is not None:
        rival, direct, blend, offset, switch = competition
        if blend:
            review.append(("blend_dominated", f"neighbour/source flux ratio {win.blend:.2f} with a brighter extended neighbour"))
        if direct:
            review.append(("competing_centre", f"{rival.zspec_src} spectrum agrees at a different image centre"))
        elif offset:
            review.append(("offset_vote", "catalogue redshift at a brighter neighbouring centre"))
        if switch:
            win, rival = rival, win
            if not any(c.ra == win.ra and c.dec == win.dec for c in cs):
                cs.append(win)
            why.append(("provisional centre from PS1 and spectroscopy inside the original profile", 0.))
    n = len(win.families)
    able = {v.family for v in votes} | ({"DLR"} if sc.cands else set())
    zmax = dict(rules.family_zmax)
    able |= {f for f in tried if f not in zmax or (np.isfinite(z) and z <= zmax[f])}
    if not n:
        why.append(("no positional vote for this centre", -4))
    elif n == 1:
        why.append(("only one family names it", -2 if len(able) == 1 else -4))
    elif n == 2:
        why.append(("only two families name it", -2))
    prefer_voted = any(v.voter == rules.prefer for v in votes)
    if prefer_voted and (rules.prefer not in win.voters or (np.isfinite(win.prob) and win.prob < 0.9)):
        why.append((f"{rules.prefer} disagrees or is unsure", -1))
    dd = win.d_dlr(ra, dec)
    if dd > rules.far_dlr:
        why.append((f"d_DLR above {rules.far_dlr:g}", -2))
    if win.zphot_excludes:
        why.append(("photo-z excludes the transient's z", -1))
    if tie:
        why.append(("tie between clusters", -2))
    if sc.parents(win):
        why.append(("may be a piece of a brighter galaxy", -2))
    if win.independent_z_state == "inconsistent":
        why.append(("spec-z disagrees with the transient", -4))
    score = max(10.0 + sum(p for _, p in why), 0.0)

    def cap(text):
        nonlocal score
        if score > rules.cap:
            why.append((text, rules.cap - score))
            score = rules.cap
        elif rules.calibrated:
            why.append((text, 0.))  # a low raw score must not hide a cap during calibration
    pch = sc.p_chance(win)
    independent = win.independent_z_state == "consistent"
    if win.families <= rules.image_families and not independent and not (pch <= rules.p_chance_max and win._zphot_ok):
        cap("images only, with no redshift or chance-alignment support")
    if rules.catalogue_only_cap and win.families <= {"CAT"}:
        cap("only galaxy catalogues name it, no image voter")
    others = [c for c in cs if c is not win]
    if piece is not None:
        others.insert(0, piece)
    others += [sc.galaxy(o[0], o[1], o[2], ["same cluster"], len(o[2]), votes=votes) for o in win.also_named]
    alt = max(others, key=lambda c: (c.independent_z_state != "inconsistent", len(c.families), c.n_votes)) if others else None
    if competition is not None:
        alt = rival
    if not win.matched and win._offset_profile is not None:
        alt = win._offset_profile
        review.append(("unresolved_vote", "preferred position has no image counterpart but another vote names a fitted source"))
    share = np.nan
    if alt is not None:
        iw, ia = win.light_at(ra, dec), alt.light_at(ra, dec)
        if np.isfinite(iw) and np.isfinite(ia) and iw + ia > 0:
            share = ia / (ia + iw)
        if share >= rules.open_share and alt.independent_z_state != "inconsistent" and not alt.zphot_excludes:
            cap(f"a live runner-up holds {share:.0%} of the light at the transient")
    klass = "firm" if score >= rules.firm else "fair" if score >= rules.fair else "doubtful"
    sep = float(sky.separation(ra, dec, win.ra, win.dec))
    decision = HostDecision("ok", klass, score, win, alt, why, dd, sep, float(sep * COSMO.kpc_per_arcsec(zc)) if np.isfinite(zc) and zc > 0 else np.nan,
                            pch, share, logm_proxy(win, zc), dropped, cs)
    for flag, message in review:
        decision.require_review(flag, message)
    decision = _finish(decision, sc, ra, dec, z, z_err, rules)
    return _name_rival(decision, ra, dec, z, rules) if _last else decision


# ------------------------------------------------------------------ nearby transients: catalogued galaxies with sizes and redshifts
def catalogued(ra, dec, z, big, sc=None, *, z_err=np.nan, z_cmb=None, rules=NEARBY, w=None, anchors=()):
    """Catalogued galaxies around a nearby transient, nearest first in units of their own D25 radius.

    big: name, ra, dec, a_arcsec (D25 / 2), q, pa_deg, z, z_kind ('spec', 'distance', '') as from query.nearby_galaxies; only ra,
    dec, a_arcsec are required (a z without z_kind is taken as spectroscopic).
    Adds x (the transient's elliptical distance in D25 radii; round where the position angle is unknown), kpc, cp_ra/cp_dec/cp_flux
    (the image source that is the galaxy: the anchor nearest the centre within near_core, where `anchors` are positions other galaxy
    catalogues name; else the brightest non-star within near_core of the centre, else within half the D25 ellipse; `w` instead if
    it is there and not 10x fainter; else the catalogue centre with cp_flux NaN) and zstate.
    zstate comes from a spectrum at that source if `sc` has one, else from the
    catalogue's redshift (a 30 % window when computed from a distance, leaving zspec empty), else 'inconsistent' if the source's photo-z
    excludes z, else 'none'.  Entries sharing an image source are one galaxy (the larger is kept).
    """
    cols = ["name", "ra", "dec", "a_arcsec", "q", "pa_deg", "z", "z_kind", "x", "kpc", "cp_ra", "cp_dec", "cp_flux", "zstate", "zspec", "zsrc"]
    if big is None or not len(big):
        return pd.DataFrame(columns=cols)
    b = big.reset_index(drop=True).copy()
    z = known_z(z)
    for k, v in (("name", ""), ("q", 1.0), ("pa_deg", np.nan), ("z", np.nan)):      # a table of one's own may lack some columns
        b[k] = b[k] if k in b else v
    for k in ("ra", "dec", "a_arcsec", "q", "pa_deg", "z"):
        b[k] = pd.to_numeric(b[k], errors="coerce").astype(float)
    b = b[_valid_positions(b) & np.isfinite(b.a_arcsec) & b.a_arcsec.gt(0)].reset_index(drop=True)
    b["z"] = b.z.where(_is_z(b.z))
    if "z_kind" not in b:
        b["z_kind"] = np.where(np.isfinite(b.z.to_numpy(float)), "spec", "")
    else:
        b["z_kind"] = b.z_kind.astype("string").fillna("")
    tol, zc = z_tolerance(z_err, rules), z if z_cmb is None else z_cmb
    q, pa = _catalogue_axes(b.q, b.pa_deg)
    b["q"], b["pa_deg"] = q, pa
    dx, dy = sky.offsets(ra, dec, b.ra.to_numpy(float), b.dec.to_numpy(float))
    b["x"] = sky.ellipse_radius(dx, dy, b.a_arcsec.to_numpy(float), q, np.radians(b.pa_deg.to_numpy(float)))
    b["kpc"] = np.hypot(dx, dy) * COSMO.kpc_per_arcsec(zc)
    b["cp_ra"], b["cp_dec"] = b.ra.astype(float), b.dec.astype(float)
    b["cp_flux"], b["zstate"], b["zspec"], b["zsrc"] = np.nan, "none", np.nan, ""
    anchors = np.array(list(anchors), float).reshape(-1, 2)
    for i, r in b.iterrows():
        core = max(8.0, rules.near_core * r.a_arcsec)
        sa = sky.separation(r.ra, r.dec, anchors[:, 0], anchors[:, 1]) if len(anchors) else np.array([np.inf])
        if sc is not None and sa.min() <= core:
            k = int(np.argmin(sa))
            b.loc[i, ["cp_ra", "cp_dec", "cp_flux"]] = anchors[k, 0], anchors[k, 1], sc.galaxy(anchors[k, 0], anchors[k, 1]).flux_r
        for c in (sc.cands if sc is not None and sa.min() > core else []):
            s = sky.separation(r.ra, r.dec, c.ra.to_numpy(), c.dec.to_numpy())
            xc = sky.ellipse_radius(*sky.offsets(c.ra.to_numpy(), c.dec.to_numpy(), r.ra, r.dec), r.a_arcsec, r.q, np.radians(r.pa_deg))
            ext = (c["type"] != "PSF").to_numpy() | (s <= 2.0)
            ok = (s <= core) & ext
            ok = ok if ok.any() else (xc <= 0.5) & ext
            if ok.any():
                f = np.where(ok, c.flux_r.fillna(0).to_numpy(float), -np.inf)
                j = int(np.argmax(f))
                b.loc[i, ["cp_ra", "cp_dec", "cp_flux"]] = float(c.ra.iat[j]), float(c.dec.iat[j]), f[j]
                if w is not None and w.matched and np.nan_to_num(w.flux_r) * rules.frag_ratio >= f[j] and (
                        sky.separation(w.ra, w.dec, r.ra, r.dec) <= core or not (s <= core).any()):
                    wx = sky.ellipse_radius(*sky.offsets(w.ra, w.dec, r.ra, r.dec), r.a_arcsec, r.q, np.radians(r.pa_deg))
                    if wx <= 0.5 or sky.separation(w.ra, w.dec, r.ra, r.dec) <= core:
                        b.loc[i, ["cp_ra", "cp_dec", "cp_flux"]] = w.ra, w.dec, w.flux_r
                break
        g = sc.galaxy(b.cp_ra[i], b.cp_dec[i]) if sc is not None else None
        if g is not None and g.independent_z_state in ("consistent", "inconsistent"):
            b.loc[i, ["zstate", "zspec", "zsrc"]] = g.zspec_state, g.zspec, g.zspec_src
        elif r.z_kind in ("spec", "distance") and np.isfinite(r.z) and np.isfinite(z):
            t = tol if r.z_kind == "spec" else max(tol, 0.3 * z)
            state = "consistent" if abs(r.z - z) <= t else redshift_state(r.z, z, z_err, rules)
            src = str(r.z_src) if "z_src" in b and str(r.z_src) not in ("", "nan") else "catalogue"
            b.loc[i, "zstate"] = state if state != "uncertain" else "none"
            if r.z_kind == "spec":
                b.loc[i, ["zspec", "zsrc"]] = r.z, src
            else:
                b.loc[i, "zsrc"] = src + ":distance"
        elif g is not None and g.zphot_excludes:
            b.loc[i, "zstate"] = "inconsistent"
    b = b.sort_values("a_arcsec", ascending=False, kind="stable").drop_duplicates(["cp_ra", "cp_dec"])
    return b.sort_values(["x"], kind="stable").reset_index(drop=True)[cols]


def _nearby_spectra(ra, dec, big, specz, exclude):
    """Keep catalogue identities for D25 matching and the original spectral positions for the fibre gate."""
    if "z" not in big:
        return big, specz
    big = spectrum_columns(big)
    src = big.get("z_src", pd.Series("catalogue", index=big.index)).astype("string").fillna("catalogue")
    kind = big.get("z_kind", pd.Series("spec", index=big.index))
    excluded = {str(key).strip().upper() for key in exclude}
    survey = src.str.strip().str.upper().replace({"GLADE+": "GLADE", "NED": "NEDLVS"})
    reject = survey.isin(excluded)
    reject |= kind.eq("spec") & ~host_spec_mask(big.assign(src=src), default=True)
    if "mrs_code" in big:
        via_mrs = survey.eq("2MRS")
        code = mrs_origin(big.mrs_code)
        origin = code.map({"6": "6DFGS", "N": "NEDLVS", "M": "NEDLVS", "S": "SDSS"})
        reject |= via_mrs & origin.isin(excluded)
        src = src.mask(via_mrs & code.ne(""), "2MRS/" + code)
        big = big.assign(z_src=src)
        if "mrs_e_cz" in big:
            quoted = mrs_error(big.mrs_e_cz).where(kind.eq("spec"))
            big["z_err"] = quoted.where(via_mrs, big.get("z_err", np.nan))
    if "pedigree" in big:
        reject |= big.pedigree.astype("string").str.strip().str.lower().str.startswith("sn_", na=False)
    if reject.any():
        big = big.assign(z=big.z.mask(reject), z_kind=kind.mask(reject, ""))
    size = pd.to_numeric(big.a_arcsec, errors="coerce")
    use = kind.eq("spec") & ~reject & np.isfinite(size) & size.gt(0)
    if not use.any():
        return big, specz
    t = pd.DataFrame({"ra": big.get("z_ra", big.ra), "dec": big.get("z_dec", big.dec),
                      "z": big.z, "src": src, "rank": np.inf, "pedigree": "independent"})[use]
    # SpecZ checks native quality again. Keep the fields of *both* inputs when
    # rebuilding the local tree, or real direct measurements vanish on this path.
    extra = ["z_err", "spectype", *dict.fromkeys(k for fields in SOUTHERN_FIELDS.values() for k in fields)]
    for k in extra:
        if k in big:
            t[k] = big.loc[use, k]
    if specz is not None and len(specz.t):
        # These spectra were already checked against their native quality flags.
        # Only those within a degree: with a million spectra on disk a new search tree of all would take a second per transient.
        near = sorted(specz.tree.query_ball_point(sky.unit_vectors(ra, dec)[0], sky.chord(3600.)))
        cols = [k for k in specz.t if k in t or k in extra]
        t = pd.concat([specz.t[cols].iloc[near], t], ignore_index=True)
    return big, SpecZ(t)


def decide_nearby(ra, dec, z, votes, candidates=(), specz=None, big=None, *, z_err=np.nan, z_cmb=None, tried=(), rules=NEARBY, counts=None,
                  exclude=()) -> HostDecision:
    """decide(), then, below rules.near_zmax, a review by catalogued galaxies with D25 sizes and redshifts (`big`, see catalogued).

    Why: below z ~ .03 a host spans arcminutes.  Image catalogues cut it into knots, a transient in the outskirts or on a tidal
    feature lies nearest a knot or a background galaxy, and fixed search radii miss a centre 2' away.  A *candidate* is a catalogued
    galaxy whose redshift does not contradict the transient's and that lies within near_x_max of its D25 radii (x).  Then:
      keep     the winner is a candidate's image source (or lies in its core and is not fainter than it), or has a consistent
               spectrum of its own outside every candidate;
      fold     the winner lies inside a candidate's D25 ellipse (near_fold_x), is fainter than its image source (near_piece) and
               their spectra do not differ: name the candidate;
      take     the winner is uncatalogued with no redshift of its own and a candidate with a spectroscopic z lies within near_take_x:
               name the candidate (at most fair);
      rescue   no vote survived: name the nearest candidate.
    The displaced winner is kept as runner-up.  A second candidate within near_pair of the host's x, or overlapping the host when
    the transient lies outside the host's D25 ellipse (near_overlap), is a live alternative: it is named as runner-up and the
    class is capped at fair.  Score for a new host: 10; -2 outside its D25 ellipse, -3 beyond 1.5 and -5
    beyond 2 D25 radii; -2 with no redshift (-1 for one computed from a distance); -1 if no image catalogue names it; -1 if no
    image source sits at the catalogue position; take and rescue are at most fair; caps as in decide.
    Dwarfs fainter than the catalogue (HyperLEDA reaches B ~ 18) cannot be told from knots this way.
    With rules.near_zmax = 0 (RULES) this is decide().
    """
    z = known_z(z)
    exclude = set(exclude)
    review = is_nearby(z, rules, z_err) and big is not None and len(big) and "LEDA" not in exclude
    if review:
        big, specz = _nearby_spectra(ra, dec, big, specz, exclude)
    base = decide(ra, dec, z, votes, candidates, specz, z_err=z_err, z_cmb=z_cmb, tried=tried, rules=rules, counts=counts, exclude=exclude, _last=False)
    if not review:
        return _name_rival(base, ra, dec, z, rules)

    def finish(decision):
        result = _name_rival(decision, ra, dec, z, rules)
        # Report nearby unverified measurements only after all scoring and ranking is over.
        if (result.host is not None and not np.isfinite(result.host.zspec)
                and {"z", "z_kind", "z_src", "z_ra", "z_dec"} <= set(big)):
            for row in big[big.z_kind.eq("review")].itertuples():
                if not np.isfinite(known_z(row.z)) or pd.isna(row.z_ra) or pd.isna(row.z_dec):
                    continue
                distance = sky.separation(result.host.ra, result.host.dec, float(row.z_ra), float(row.z_dec))
                if distance <= max(5., rules.spec_arcsec):
                    result.nearby_spectra.append(f"{row.z_src} z={float(row.z):.7g} at {distance:.2f} arcsec (review only)")
        return result

    zc = z if z_cmb is None else float(z_cmb)
    sc = _Scene(ra, dec, z, z_err, candidates, specz, rules, counts)
    w = base.host
    anchors = [(c.ra, c.dec) for c in base.clusters if c.families & {"CAT"} and c.independent_z_state != "inconsistent"]
    live = catalogued(ra, dec, z, big, sc, z_err=z_err, z_cmb=zc, rules=rules, w=w, anchors=anchors)
    live = live[(live.zstate != "inconsistent") & (live.x <= rules.near_pair * rules.near_x_max)].reset_index(drop=True)
    if not len(live) or live.x[0] > rules.near_x_max:
        return finish(base)
    live = live.iloc[np.lexsort((live.zstate != "consistent", live.x.round(2)))].reset_index(drop=True)
    is_w = np.zeros(len(live), bool)
    xw = np.full(len(live), np.inf)
    if w is not None:
        cp_flux = live.cp_flux.to_numpy(float)
        fainter = ~(np.nan_to_num(w.flux_r) * rules.near_piece >= cp_flux)        # NaN on either side: no comparison, a piece
        core = np.maximum(8.0, rules.near_core * live.a_arcsec.to_numpy(float))    # a winner in the core and not fainter is the galaxy
        in_core = sky.separation(w.ra, w.dec, live.ra.to_numpy(float), live.dec.to_numpy(float)) <= core
        is_w = (sky.separation(w.ra, w.dec, live.cp_ra.to_numpy(float), live.cp_dec.to_numpy(float)) <= rules.counterpart_arcsec) | (
            in_core & ~(np.isfinite(w.flux_r) & fainter & np.isfinite(cp_flux)))
        dx, dy = sky.offsets(w.ra, w.dec, live.ra.to_numpy(float), live.dec.to_numpy(float))
        xw = sky.ellipse_radius(dx, dy, live.a_arcsec.to_numpy(float), live.q.to_numpy(float), np.radians(live.pa_deg.to_numpy(float)))
        differ = (w.independent_z_state != "none") & (np.abs(w.zspec - live.zspec.to_numpy(float)) > 0.002)
        xw = np.where(differ | ~fainter, np.inf, xw)
    x0, spec0 = float(live.x[0]), live.zstate[0] == "consistent" and np.isfinite(live.zspec[0])
    own_z = w is not None and w.independent_z_state == "consistent"
    h, why = None, []
    is_w &= live.x.to_numpy(float) <= rules.near_x_max
    xw = np.where(live.x.to_numpy(float) <= rules.near_x_max, xw, np.inf)
    if is_w.any():
        k = int(np.flatnonzero(is_w)[0])
        h, act = k, "keep"
        if k and spec0 and live.x[k] > max(1.0, rules.near_pair * x0):
            h, act = 0, "nearer"
    elif (xw <= rules.near_fold_x).any():
        h, act = int(np.argmin(xw)), "fold"
    elif w is None:
        h, act = 0, "rescue"
    elif not own_z and spec0 and x0 <= rules.near_take_x:
        h, act = 0, "take"
    else:
        act = "keep"

    def partner(i):             # two overlapping galaxies are one system to a transient outside both: an interacting pair
        if h is None or live.x[h] <= rules.near_fold_x:
            return False
        a, b = live.iloc[h], live.iloc[i]
        return min(sky.ellipse_radius(*sky.offsets(b.ra, b.dec, a.ra, a.dec), a.a_arcsec, a.q, np.radians(a.pa_deg)),
                   sky.ellipse_radius(*sky.offsets(a.ra, a.dec, b.ra, b.dec), b.a_arcsec, b.q, np.radians(b.pa_deg))) <= rules.near_overlap
    pair = [i for i in range(len(live)) if i != (h if h is not None else -1)
            and (h is None and live.x[i] <= rules.near_fold_x or h is not None and (live.x[i] <= rules.near_pair * max(live.x[h], 1e-3) or partner(i)))]
    if act == "keep":
        if h is None and not pair:
            return finish(base)
        out = HostDecision(**{k: getattr(base, k) for k in base.__dataclass_fields__})
        out.reasons = list(base.reasons)
        if h is not None:
            out.host.name, out.x_d25 = str(live.name[h]), float(live.x[h])
            out.host.isophote = out.host.isophote or (float(live.a_arcsec[h]), float(live.q[h]), float(live.pa_deg[h]))
        if pair:
            p = live.iloc[pair[0]]
            if not out.review_flags or out.runner_up is None:
                out.runner_up = sc.galaxy(p.cp_ra, p.cp_dec, {"CAT"}, ["LEDA"])
                out.runner_up.name = str(p["name"])
                out.runner_up_light_share = _share(out.host, out.runner_up, ra, dec)
            msg = (f"{p['name']} is about as near ({p.x:.2f} D25 radii)" if h is not None else
                   f"the transient lies inside {p['name']} ({p.x:.2f} D25 radii)")
            if out.score > rules.cap:
                out.reasons.append((msg, rules.cap - out.score))
                out.score = rules.cap
            else:
                out.reasons.append((msg, 0.0))
            out.klass = "firm" if out.score >= rules.firm else "fair" if out.score >= rules.fair else "doubtful"
        return finish(_finish(out, sc, ra, dec, z, z_err, rules))

    r = live.iloc[h]
    g = sc.galaxy(r.cp_ra, r.cp_dec)
    g.name, g.isophote = str(r["name"]), (float(r.a_arcsec), float(r.q), float(r.pa_deg))
    if not g.matched and sc.cands:
        why.append(("no image source at the catalogue position", -1))
    fam, voters, n = {"CAT"}, ["LEDA"], 1
    for c in base.clusters:          # votes inside the galaxy's D25 ellipse name it
        dx, dy = sky.offsets(c.ra, c.dec, r.ra, r.dec)
        if c.independent_z_state != "inconsistent" and sky.ellipse_radius(dx, dy, r.a_arcsec, r.q, np.radians(r.pa_deg)) <= rules.near_fold_x:
            fam |= c.families
            voters += c.voters
            n += c.n_votes
    g.families, g.voters, g.n_votes, g.merged, g.promoted = fam, voters, n, act == "fold", act != "fold"
    note = {"fold": f"the nearest source lies inside {r['name']}'s D25 ellipse: named the galaxy, kept the source as runner-up",
            "take": f"{r['name']} at the same redshift ({r.x:.2f} D25 radii) outranks the nearest source, which has no redshift of its own",
            "rescue": f"no vote survived; {r['name']} lies {r.x:.2f} D25 radii away",
            "nearer": f"{r['name']} at the same redshift is nearer in D25 radii than the named galaxy"}[act]
    why.append((note, 0.0))
    if r.x > 2.0:
        why.append(("transient beyond 2 D25 radii", -5))
    elif r.x > 1.5:
        why.append(("transient 1.5 to 2 D25 radii out", -3))
    elif r.x > rules.near_fold_x:
        why.append(("transient outside the D25 ellipse", -2))
    if r.zsrc.endswith(":distance") and g.independent_z_state == "none":
        why.append(("redshift computed from a distance", -1))
    elif g.independent_z_state != "consistent":
        why.append(("no redshift for the galaxy", -2))
    if len(fam) == 1:
        why.append(("no image catalogue names it", -1))
    score = max(10.0 + sum(p for _, p in why), 0.0)

    def cap(text, at):
        nonlocal score
        if score > at:
            why.append((text, at - score))
            score = at
        elif rules.calibrated:
            why.append((text, 0.))
    alt = w if act != "rescue" else None
    if pair:
        p = live.iloc[pair[0]]
        alt = sc.galaxy(p.cp_ra, p.cp_dec, {"CAT"}, ["LEDA"])
        alt.name = str(p["name"])
        n_why = len(why)
        redshift = " at the same redshift" if np.isfinite(p.zspec) and p.zstate == "consistent" else ""
        msg = f"{p['name']}{redshift} is about as near ({p.x:.2f} D25 radii)"
        cap(msg, rules.cap)
        if len(why) == n_why:
            why.append((msg, 0.0))
    if act == "take":
        cap("the source nearest the transient may be a dwarf or a knot of this galaxy", rules.cap)
    if act == "rescue":
        cap("no other evidence", rules.cap)
    if rules.catalogue_only_cap and fam <= {"CAT"}:
        cap("only galaxy catalogues name it, no image voter", rules.cap)
    share = _share(g, alt, ra, dec) if alt is not None else np.nan
    if alt is not None and share >= rules.open_share and alt.independent_z_state != "inconsistent" and not alt.zphot_excludes:
        cap(f"a live runner-up holds {share:.0%} of the light at the transient", rules.cap)
    klass = "firm" if score >= rules.firm else "fair" if score >= rules.fair else "doubtful"
    sep = float(sky.separation(ra, dec, g.ra, g.dec))
    out = HostDecision("ok", klass, score, g, alt, why, g.d_dlr(ra, dec), sep, float(sep * COSMO.kpc_per_arcsec(zc)) if np.isfinite(zc) and zc > 0 else np.nan,
                       sc.p_chance(g), share, logm_proxy(g, zc), base.n_dropped_far_votes, base.clusters, float(r.x))
    return finish(_finish(out, sc, ra, dec, z, z_err, rules))


def _light(g, ra, dec):
    """Light of g at the transient (flux_r per arcsec^2): its fitted profile, else an exponential disc of its catalogue size."""
    v = g.light_at(ra, dec)
    if np.isfinite(v) or not (g.matched and np.isfinite(g.flux_r) and g.flux_r > 0):
        return v
    return float(sky.sersic_light(g.flux_r, max(g.a, 0.5), g.q, 1.0, g.d_dlr(ra, dec)))


def _z_weight(g, rules, z):
    """How well g's redshift evidence fits the transient at z: 1 for a spectrum that agrees, rules.zw_* otherwise ('uncertain' counts as a
    photo-z that allows z).  Without a transient redshift nothing can agree or disagree, and every galaxy gets 1 whether or not it
    has a spectrum."""
    if not np.isfinite(z) or g.independent_z_state == "consistent":
        return 1.0
    if g.independent_z_state == "inconsistent":
        return 0.0
    return rules.zw_phot_ok if g.independent_z_state == "uncertain" or getattr(g, "_zphot_ok", False) else rules.zw_phot_no if g.zphot_excludes else rules.zw_unknown


def _piece_of(g, r, rules):
    """Is r a piece of g: ten times fainter inside its ellipse, or inside its isophote and not brighter?"""
    small = np.nan_to_num(g.flux_r) >= rules.frag_ratio * np.nan_to_num(r.flux_r)
    return bool(g.matched and small and g.d_dlr(r.ra, r.dec) <= rules.frag_dlr or g.in_isophote(r.ra, r.dec) and not r.flux_r > g.flux_r)


def _share(win, alt, ra, dec):
    iw, ia = win.light_at(ra, dec), alt.light_at(ra, dec)
    return ia / (ia + iw) if np.isfinite(iw) and np.isfinite(ia) and iw + ia > 0 else np.nan


# ------------------------------------------------------------------ how sure: probabilities
def _age_gyr(z):
    """Age of the universe in Gyr, flat LCDM with H0 70, Omega_m .3."""
    ol, om = 0.7, 0.3
    return 2 / (3 * np.sqrt(ol)) * np.arcsinh(np.sqrt(ol / om) * (1 + np.asarray(z, float)) ** -1.5) * 977.8 / 70.0


_LOGM = np.linspace(4.0, 12.5, 341)


def unseen_prior(z, depth_r=23.5):
    """Share of type Ia supernovae at heliocentric z whose host is fainter than depth_r (r, AB, 5 sigma): absent from every catalogue.

    Used with Rules(deep_unseen=False) only: beyond z = .5 it is 3 to 4 times too small (see unseen_share).
    An assumption, not a measurement: rate per galaxy A M + B SFR (Sullivan et al. 2006: 5.3e-14, 3.9e-4), galaxies from the Baldry
    et al. 2012 mass function, SFR on the Speagle et al. 2014 main sequence above 1e9 solar masses and at constant specific SFR below,
    the r mass-to-light ratio of a dwarf (log M/L = -0.2) and K = -2.5 log10(1 + z).  This puts 2.4 % of supernovae in hosts below
    1e8 solar masses.  At depth 23.5: .7 % at z .05, 1.5 % at .1, 5.6 % at .3, 10 % at .5, 18 % at .9.  Without
    a redshift z = .1 is used (a blueshift counts as z = .001); without a depth, 23.5 (Legacy Surveys) is.
    """
    rate, lim = _host_rate(z, depth_r)
    return float(np.clip(np.sum(rate * (_LOGM < lim)) / np.sum(rate), 1e-4, 0.9))


# Median observed r (F606W, AB) of REAL galaxies by redshift (rows) and log10 stellar mass 7.5, 8 ... 11.5 (columns): 3D-HST in GOODS-S and UDS
# (Skelton et al. 2014).  Below 10^8.5 beyond z .6, where that catalogue is incomplete, 2.2 mag per dex; empty massive bins 2 mag per dex.
_R_LOGM, _R_Z, _R_SCATTER = np.arange(7.5, 11.6, 0.5), np.array([0.22, 0.40, 0.64, 0.90, 1.24, 1.69, 2.26]), 0.9
_R_MEDIAN = np.array([[25.2, 24.0, 22.7, 21.8, 21.0, 19.7, 18.7, 17.7, 16.7], [26.5, 25.5, 24.1, 22.9, 22.3, 22.1, 21.2, 20.2, 19.2],
                      [27.5, 26.4, 25.3, 24.4, 23.7, 23.4, 23.0, 22.3, 21.3], [28.4, 27.3, 26.2, 25.3, 24.4, 24.0, 23.8, 23.4, 22.4],
                      [28.9, 27.8, 26.7, 25.8, 25.0, 24.8, 25.1, 24.8, 24.5], [29.1, 28.0, 26.9, 26.2, 25.4, 25.3, 26.2, 25.9, 25.1],
                      [29.1, 28.0, 26.9, 26.4, 25.5, 25.1, 25.9, 26.5, 26.3]])


def unseen_logm(z, depth_r=23.5):
    """(mean, standard deviation) of log10 stellar mass of supernova hosts fainter than depth_r in r: the prior for a host that nobody saw.

    Rates and masses as in unseen_prior, but with the observed r light of REAL galaxies of each mass and redshift and its scatter of 0.9
    mag, because far away the optical light of a massive galaxy without young stars is faint too: beyond z = 1 half of the hosts missing at r = 23.5 are
    heavier than 10^10.  Below z = .22 the table is moved by the distance modulus.  (nan, nan) without a redshift; without a depth 23.5.
    Share below 10^10 among the hidden hosts of 60,000 SYNTHETIC supernovae in REAL deep-field galaxies with a named host missing: .51 (true) and .51
    (this) at depth 23.5, .53 and .56 at 25.4, .45 and .65 at 26.6, .69 and .72 in a Roman-like survey."""
    mean, sd = _unseen_logm([known_z(z)], [np.nan if depth_r is None else depth_r])[0]
    return float(mean), float(sd)


def _unseen_logm(z, depth_r):
    """unseen_logm of many hosts, (n, 2)."""
    z, depth_r = floats(z), floats(depth_r)
    out = np.full((len(z), 2), np.nan)
    ok = np.flatnonzero(_is_z(z))
    for k in np.array_split(ok, len(ok) // 2000 + 1):          # 2,000 x 341 masses at a time
        w = _hidden_rate(z[k], depth_r[k])[0]
        t = w.sum(1)
        mean = (w * _LOGM).sum(1) / t
        out[k] = np.column_stack([mean, np.sqrt((w * (_LOGM - mean[:, None]) ** 2).sum(1) / t)])
    return out


def unseen_share(z, depth_r=23.5):
    """Share of type Ia supernovae at heliocentric z whose host is fainter than depth_r (r, AB, 5 sigma), from the observed light of REAL
    galaxies (as unseen_logm): the prior of p_none.  At depth 23.5: 1.4 % at z .1, 6 % at .3, 17 % at .5, 65 % at .9; at 25.4: .5, 2, 4 and 13 %.
    Without a redshift z = .1 is used (a blueshift counts as z = .001); without a depth, 23.5 is.  For a depth in H add 1: galaxies of H 25-26
    are 0.7 to 1.2 mag fainter in r.
    Galaxies in COSMOS, which the table does not use, give 24 % (z .3-.6), 61 % (.6-1) and 95 % (1-1.5) at 23.5 where this gives 12, 55 and 95 %,
    and unseen_prior 9, 16 and 23 %.  Below z = .6 the deep fields are too small, and their photometric redshifts too uncertain, to decide."""
    w, rate = _hidden_rate(z, depth_r)
    return float(np.clip(np.sum(w) / np.sum(rate), 1e-4, 0.98))


def _z_and_depth(z, depth_r):
    """Both as columns, with z = .1 and depth 23.5 where they are missing."""
    z, depth_r = (floats([np.nan if v is None else v]) if np.ndim(v) == 0 else floats(v) for v in (z, depth_r))
    z = np.where(_is_z(z), np.maximum(z, 1e-3), 0.1)
    return z[:, None], np.where(np.isfinite(depth_r), depth_r, 23.5)[:, None]


def _hidden_rate(z, depth_r):
    """Supernova rate per log10 stellar mass on _LOGM in hosts fainter than depth_r, and in all, a row for each z."""
    rate = _host_rate(z, depth_r)[0]
    z, depth_r = _z_and_depth(z, depth_r)
    k = np.clip(np.searchsorted(_R_Z, z[:, 0]) - 1, 0, len(_R_Z) - 2)           # median r of each mass at z, linear between the rows of the table
    f = np.clip((z - _R_Z[k, None]) / (_R_Z[k + 1] - _R_Z[k])[:, None], 0, 1)
    row = _R_MEDIAN[k] * (1 - f) + _R_MEDIAN[k + 1] * f + np.minimum(COSMO.mu(z) - COSMO.mu(_R_Z[0]), 0.0)
    j = np.clip(np.searchsorted(_R_LOGM, _LOGM) - 1, 0, len(_R_LOGM) - 2)
    g = np.clip((_LOGM - _R_LOGM[j]) / (_R_LOGM[j + 1] - _R_LOGM[j]), 0, 1)
    r = row[:, j] * (1 - g) + row[:, j + 1] * g + 2.4 * np.clip(_R_LOGM[0] - _LOGM, 0, None)
    return rate * ndtr((r - depth_r) / _R_SCATTER), rate


def _host_rate(z, depth_r):
    """Supernova rate per log10 stellar mass on _LOGM, and the mass whose dwarf is as faint as depth_r (see unseen_prior), a row for each z."""
    z, depth_r = _z_and_depth(z, depth_r)
    m, ms, t = 10 ** _LOGM, 10 ** 10.66, _age_gyr(z)
    phi = np.exp(-m / ms) * (3.96e-3 * (m / ms) ** 0.65 + 0.79e-3 * (m / ms) ** -0.47)
    ms_sfr = lambda lm: (0.84 - 0.026 * t) * lm - (6.51 - 0.11 * t)      # noqa: E731
    lsfr = np.where(_LOGM >= 9, ms_sfr(_LOGM), ms_sfr(9.0) + _LOGM - 9)
    rate = phi * (5.3e-14 * m + 3.9e-4 * 10 ** lsfr)
    return rate, -0.4 * (depth_r - COSMO.mu(z) + 2.5 * np.log10(1 + z) - 4.65) - 0.2


def evidence_of(d: "HostDecision", sc: _Scene, ra, dec, z, z_err=np.nan):
    """The numbers p_host and p_none are computed from: all known to the decision, none from the transient's light."""
    g = d.host
    d_other, n60, depth, rivals, d.others = sc.competition(g, ra, dec, z, d.x_d25)
    d.rival = d.others[0][1] if d.others else None
    r = d.runner_up              # one that the image table does not hold as a galaxy of its own (a named neighbour, another catalogue's vote)
    if r is not None and r.matched and r.independent_z_state != "inconsistent" and not _piece_of(g, r, sc.rules) and all(
            sky.separation(r.ra, r.dec, o.ra, o.dec) > sc.rules.counterpart_arcsec for o in (g, *(o for _, o in d.others))):
        own, w = _light(g, ra, dec) * _z_weight(g, sc.rules, z), _light(r, ra, dec) * _z_weight(r, sc.rules, z)
        d.others = [*d.others, (float(w / own) if own > 0 and np.isfinite(w) else 1.0, r)]
    st, src = g.zspec_state, str(g.zspec_src)
    return dict(n_fam=len(g.families), image=bool(g.families & {"DLR", "PROST"}), d_dlr=g.d_dlr(ra, dec), d_other=d_other, rivals=rivals, p_chance=d.p_chance,
                spec="sn" if "sn_pedigree" in src else {"consistent": "yes", "inconsistent": "no", "no_transient_z": "nz"}.get(st, "none"),
                phot="ok" if getattr(g, "_zphot_ok", False) else "no" if g.zphot_excludes else "none", share=d.runner_up_light_share, x_d25=d.x_d25,
                score=d.score, n60=n60, depth_r=depth, z=z, z_err=z_err, z_unknown=sc.rules.z_unknown, deep_unseen=sc.rules.deep_unseen, catalog=g.catalog, profile=g.has_profile, merged=g.merged, promoted=g.promoted,
                mag_r=22.5 - 2.5 * np.log10(g.flux_r) if np.isfinite(g.flux_r) and g.flux_r > 0 else np.nan)


def _terms(ev):
    """Inputs of the probability model, each a plain number (missing values become 0 with an indicator)."""
    dd, do, x = ev.get("d_dlr", np.nan), ev.get("d_other", np.nan), ev.get("x_d25", np.nan)
    ok = np.isfinite(dd)
    zz = ev.get("z", np.nan)
    t = {"1": 1.0, "score": ev.get("score", 0.0) / 10.0, "no_image_match": float(not ok),
         "log_d_dlr": float(np.log10(np.clip(dd, 0.05, 30.0))) if ok else 0.0, "far": float(np.clip(dd - 2.0, 0.0, 10.0)) if ok else 0.0,
         "log_z": float(np.log10(np.clip(zz, 0.003, 1.5) / 0.1)) if np.isfinite(zz) and zz > Z_MIN else 0.0,
         "log_ratio": float(np.log10(np.clip(dd / do, 0.03, 30.0))) if ok and do > 0 else (-1.5 if ok else 0.0),
         "log_x_d25": float(np.log10(np.clip(x, 0.05, 10.0))) if np.isfinite(x) else 0.0, "nearby": float(np.isfinite(x)),
         "spec_yes": float(ev.get("spec") == "yes"), "spec_no": float(ev.get("spec") == "no"), "spec_sn": float(ev.get("spec") == "sn"),
         "no_z": float(not np.isfinite(ev.get("z", np.nan))), "phot_no": float(ev.get("phot") == "no"), "phot_ok": float(ev.get("phot") == "ok"),
         "share": float(np.nan_to_num(ev.get("share", 0.0))), "one_family": float(ev.get("n_fam", 0) <= 1),
         "log_p_chance": float(np.log10(np.clip(ev.get("p_chance", np.nan), 1e-4, 1.0))) if np.isfinite(ev.get("p_chance", np.nan)) else 0.0,
         "not_ls": float(not (ev.get("profile") in (True, 1) or str(ev.get("catalog", "")) in ("LS", "nan", "")))}   # PS1, NSC, 2MASS, a bare position
    return t


# Coefficients fitted on SYNTHETIC positions planted in REAL galaxies (tests/validate_hosts_planted.py, stage fit; terms in _terms).
# host and rivals: P(the named galaxy is the host | the host is in a catalogue) = 1 / (1 + exp(-sum of the terms) + rivals x R),
# R the light of the other galaxies at the transient over that of the named one (_Scene.competition); a supernova rate that simply follows
# the light would give rivals = 1.
# none: the odds that the host is in no catalogue are the prior odds (unseen_share) x exp(sum of the terms); the fit took the test's own
# share of hidden hosts as offset, so the prior replaces it in use.  no_host: the same when no galaxy was named (p_host is then 0).
# Both are fitted on hidden hosts fainter than r = 21, empty sky and two deep fields.  Up to version 0.11 bright galaxies were taken out of the
# catalogue too: they left pieces and satellites near the position, and a galaxy next to the transient counted for too little.
MODEL = {
    "host": {"1": 3.638, "log_d_dlr": -4.162, "spec_yes": 1.471, "log_p_chance": -1.023, "not_ls": -2.671},
    "rivals": 1.211,
    "none": {"1": -0.19, "log_d_dlr": 6.091, "spec_yes": -1.674, "log_p_chance": 1.918, "phot_ok": -0.977, "phot_no": 1.595},
    "no_host": {"1": 3.541}
}


def probability(ev, model=None):
    """(p_host, p_none) from evidence_of(); see MODEL.  ev['empty']: no galaxy was named (p_host 0)."""
    model = model or MODEL
    t = _terms(ev)
    zz = known_z(ev.get("z", np.nan))
    if np.isfinite(zz):
        zz = [zz]
    else:
        zz = ev.get("z_unknown", RULES.z_unknown)
        zz = [float(x) for x in zz.strip("()[] ").split(",") if x.strip()] if isinstance(zz, str) else np.atleast_1d(zz)      # a tuple that went through a csv
    deep = ev.get("deep_unseen", np.nan)               # missing: evidence saved without it, or by hand
    deep = RULES.deep_unseen if pd.isna(deep) else deep in (True, 1)
    pi = float(np.mean([(unseen_share if deep else unseen_prior)(x, ev.get("depth_r", np.nan)) for x in zz]))
    if ev.get("empty") in (True, 1):                  # (a table's missing value is not an empty answer)
        ln = np.log(pi / (1 - pi)) + sum(c * t.get(k, 0.0) for k, c in model.get("no_host", {}).items())
        return 0.0, float(1 / (1 + np.exp(-np.clip(ln, -30, 30))))
    lh = sum(c * t.get(k, 0.0) for k, c in model["host"].items())
    ln = np.log(pi / (1 - pi)) + sum(c * t.get(k, 0.0) for k, c in model["none"].items())
    p_none = float(1 / (1 + np.exp(-np.clip(ln, -30, 30))))
    rivals = model.get("rivals", 0.0) * np.nan_to_num(ev.get("rivals", 0.0))
    return float((1 - p_none) / (1 + np.exp(-np.clip(lh, -30, 30)) + rivals)), p_none


def _finish_none(d: "HostDecision", candidates, z, rules, ra, dec):
    """No galaxy named: p_host 0; p_none from the prior times how much likelier an empty answer is when the host is hidden (MODEL)."""
    rows = [c for c in candidates if c is not None and len(c)]
    c = next((c for c in rows if (~_unfitted(c)).any()), None)
    if (rows and c is None) or _unfitted_near(ra, dec, rows, rules):
        d.status = d.klass = "incomplete"
        d.p_host = d.p_none = np.nan
        d.review_flags.append("unfitted_gaia")
        d.reasons.append(("retained Gaia position without a fitted optical model: check image coverage", 0.))
        return d
    depth = float(np.nanmedian(c.depth_r.to_numpy(float))) if c is not None and "depth_r" in c and c.depth_r.notna().any() else np.nan
    d.evidence = dict(z=z, z_unknown=rules.z_unknown, deep_unseen=rules.deep_unseen, depth_r=depth, empty=True)
    d.p_host, d.p_none = probability(d.evidence)
    return d


def _finish(d: "HostDecision", sc: _Scene, ra, dec, z, z_err, rules):
    """Attach the evidence and probabilities; with rules.calibrated the class follows p_host."""
    if d.host is None:
        return d
    d.evidence = evidence_of(d, sc, ra, dec, z, z_err)
    d.p_host, d.p_none = probability(d.evidence)
    leads, conflict = sc.specz.review_centre(d.host, rules)
    if conflict:
        d.host._zspec_conflict = True
    for candidate in [d.runner_up, *(g for _, g in _weights.ranked(d.others)[:_weights.SAVED])]:
        if candidate is not None and np.isfinite(candidate.zspec) and sc.specz.review_centre(candidate, rules)[1]:
            candidate._zspec_conflict = True
    if rules.calibrated:
        d.klass = "firm" if d.p_host >= rules.p_firm else "fair" if d.p_host >= rules.p_fair else "doubtful"
        if any(t in w for w, _ in d.reasons for t in REVIEW_DOUBTS):     # a doubt the model never saw: the more careful view wins
            by_score = "firm" if d.score >= rules.firm else "fair" if d.score >= rules.fair else "doubtful"
            order = ["doubtful", "fair", "firm"]
            d.klass = order[min(order.index(d.klass), order.index(by_score))]
            top = {"doubtful": rules.p_fair, "fair": rules.p_firm, "firm": 1.0}[d.klass]
            if d.p_host >= top:
                d.p_host = float(np.nextafter(top, 0))
        d.flag_redshift_conflict()
        d.nearby_spectra = leads
        if conflict:
            d.require_review("discordant_spectra", conflict)
        if d.host.type == "PSF":
            d.require_review("point_source", "unresolved candidate, check for a star or the transient itself")
        if sc.unfitted_near:
            d.require_review("unfitted_gaia", "Gaia position near the transient without a fitted optical model")
        if d.review_flags:                 # also applies after a second, nearby-galaxy review
            d.klass = "doubtful"
            d.p_host = d.p_none = np.nan
    return d


def _name_rival(d: "HostDecision", ra, dec, z, rules):
    """Where other galaxies hold enough light at the transient to keep the host from being firm, say so, and make the one with most of it
    the runner-up, unless the runner-up holds more or comes from the nearby review or a check of the centre."""
    if not rules.calibrated or d.rival is None or d.review_flags or MODEL["rivals"] * d.evidence["rivals"] <= 1 / rules.p_firm - 1:
        return d
    g, r = d.rival, d.runner_up
    d.reasons.append((f"other galaxies hold {d.other_light_share:.0%} of the light at the transient, redshifts considered, most of it the one at "
                      f"{g.ra:.5f} {g.dec:+.5f}", 0.0))
    if r is None or not (r.name or sky.separation(r.ra, r.dec, g.ra, g.dec) <= rules.counterpart_arcsec
                         or _light(r, ra, dec) * _z_weight(r, rules, z) >= _light(g, ra, dec) * _z_weight(g, rules, z)):
        d.runner_up, d.runner_up_light_share = g, _share(d.host, g, ra, dec)
    return d


# reasons from the nearby review and the catalogue-only cap: situations the planted test hardly holds, so the score's verdict is
# kept when it is more careful than p_host
REVIEW_DOUBTS = ("is about as near", "may be a dwarf or a knot", "no other evidence", "only galaxy catalogues name it",
                 "a live runner-up holds", "the transient lies inside")


# ------------------------------------------------------------------ built-in voters
def search_radius(z):
    """30 kpc, held between 10" and 60"; 90" below z = .02, 60" without a redshift.  Farther galaxies must be large: see in_circle."""
    if z is None or not np.isfinite(z):
        return 60.0
    return 90.0 if z < 0.02 else float(np.clip(30.0 / COSMO.kpc_per_arcsec(z), 10.0, 60.0))


def in_circle(sep, d, z, rules):
    """Which sources, sep arcsec and d light radii from the transient, the image vote may name (and competition() counts as rivals).

    All within search_radius.  With rules.wide_dlr also those farther out whose own light reaches the transient (d <= wide_dlr), to the
    edge of the images asked (60", 120" below z = .02) and to rules.max_kpc.  A fixed 30 kpc loses the outer supernovae of big galaxies
    only, so the loss follows host mass.  The price: a small galaxy on the outskirts of a big one loses to it more often.  The limit of
    5 was chosen on SYNTHETIC positions planted in REAL galaxies and then checked on other galaxies (docs/VALIDATION.md)."""
    known = z is not None and np.isfinite(z)
    far = min(120.0 if known and z < 0.02 else 60.0, rules.max_kpc / COSMO.kpc_per_arcsec(max(z, 1e-3)) if known else np.inf)
    return (sep <= search_radius(z)) | ((d <= rules.wide_dlr) & (sep <= far))


def dlr_vote(ra, dec, cands, z=np.nan, voter="DLR", rules=RULES, max_blend=None, specz=None, z_err=np.nan):
    """Nearest galaxy in directional-light-radius units.  Returns (Vote or None, info).

    max_blend: if given, a source whose neighbours outshine it (`blend` above this) may not win while a galaxy at
    least rules.frag_ratio brighter is also within the limit.  Such sources are nearly always pieces of that galaxy.
    rules.dlr_light: among sources within twice the smallest d_DLR, the one with most light at the transient times its redshift
    weight (_z_weight: a spectrum from specz or the table that agrees 1, photo-z allows .5 ...) wins instead of the nearest."""
    z = known_z(z)
    c = cands[_eligible(cands)] if cands is not None else None
    if c is None or not len(c):
        return None, {"status": "no_coverage"}
    dx, dy = sky.offsets(ra, dec, c.ra.to_numpy(), c.dec.to_numpy())
    sep = np.hypot(dx, dy)
    d = sky.ellipse_radius(dx, dy, c.a.to_numpy(float), c.q.to_numpy(float), c.pa.to_numpy(float))
    d = np.where(in_circle(sep, d, z, rules), d, np.inf)
    if max_blend is not None and "blend" in c:
        f, ok = _measured(c.flux_r), d <= rules.dlr_max
        top = np.nanmax(np.where(ok, f, np.nan), initial=0.0)
        d = np.where((c.blend.to_numpy(float) > max_blend) & (top >= rules.frag_ratio * np.maximum(f, 0)), np.inf, d)
    o = np.argsort(d, kind="stable")
    if not d[o[0]] <= rules.dlr_max:
        return None, {"status": "none_within_limit", "d_dlr": float(d[o[0]])}
    info = {"status": "ok", "d_dlr": float(d[o[0]]), "n_within": int((d <= rules.dlr_max).sum())}
    if info["n_within"] > 1:
        info["d_dlr_2nd"] = float(d[o[1]])
        if d[o[1]] / max(d[o[0]], 1e-6) < rules.confusion_ratio:
            info["status"] = "confused"
    pick = int(o[0])
    if rules.dlr_light and bool(c.has_profile.iloc[0]):             # fitted shapes only; PS1 sizes of big galaxies are too small
        near = [int(i) for i in o if d[i] <= rules.dlr_max and d[i] <= 2 * d[o[0]]]
        if len(near) > 1:
            w = [_source_light(c.iloc[i], d[i]) * _source_z_weight(c.iloc[i], z, z_err, specz, rules) for i in near]
            if np.all(np.isfinite(w)) and max(w) > 0:
                pick = near[int(np.argmax(w))]
                if pick != int(o[0]):
                    info["status"], info["d_dlr"] = "light", float(d[pick])
    r = c.iloc[pick]
    return Vote(voter, float(r.ra), float(r.dec)), info


def decide_many(table, candidates, specz=None, *, rules=NEARBY):
    """Hosts of many transients from one catalogue on disk.  Nothing is sent to an archive.  Returns HostDecision.row() per transient,
    in the order and with the index of `table`, plus its heliocentric z when supplied, for candidate_table.

    table       ra, dec (degrees); optional z, z_err (heliocentric) and z_cmb per row.  z_err may be that of a photometric redshift.
    candidates  one table in the common schema (candidates_from_tractor, candidates_from_profiles) that reaches 60" beyond every transient
    specz       SpecZ, or None
    rules       for transients without a redshift set z_unknown: dataclasses.replace(NEARBY, z_unknown=(.3, .5, .8))

    A transient with no source at all within 60" is 'incomplete': the catalogue does not cover it.  Below z = .03 use query.find_host:
    big galaxies need the catalogues with D25 sizes, which are not asked here.  1 to 3 ms per transient; to use more cores split `table`.
    """
    c = candidates[_valid_positions(candidates)].reset_index(drop=True)
    tree = cKDTree(sky.unit_vectors(c.ra, c.dec)) if len(c) else None
    n, col = len(table), lambda k: floats(table[k]) if k in table else np.full(len(table), np.nan)
    ra, dec, z, ze, zc = (col(k) for k in ("ra", "dec", "z", "z_err", "z_cmb"))
    good, x = np.isfinite(ra) & (np.abs(dec) <= 90), sky.unit_vectors(ra, dec)
    if specz is None:                      # share one empty spectrum table across the batch
        specz = SpecZ()
    rows = []
    for i in range(n):
        # one list at a time: those of 100,000 transients in a deep catalogue hold some 10^7 numbers
        near = tree.query_ball_point(x[i], sky.chord(60.0), return_sorted=True) if tree is not None and good[i] else []
        if not near:
            why = "no source of the catalogue within 60 arcsec" if good[i] else "no valid position"
            rows.append(HostDecision("incomplete", "incomplete", 0.0, reasons=[(why, 0.0)]).row())
            continue
        t = c.iloc[near].reset_index(drop=True)
        v, info = dlr_vote(ra[i], dec[i], t, z[i], rules=rules, max_blend=rules.blend_limit, specz=specz, z_err=ze[i])
        d = decide(ra[i], dec[i], z[i], [v] if v else [], [t], specz, z_err=ze[i], z_cmb=zc[i] if "z_cmb" in table else None, rules=rules)
        d.image_catalog = str(t.catalog.iloc[0])
        rows.append(d.row())
    out = pd.DataFrame(rows, index=table.index, columns=None if rows else HostDecision("incomplete", "incomplete", 0.0).row().keys())
    if "z" in table:
        out["z"] = np.where(_is_z(z), z, np.nan)
        if "z_err" in table:
            out["z_err"] = np.where(_is_z(z) & np.isfinite(ze) & (ze >= 0), ze, np.nan)
    for k in ("host_source_id", "alt_source_id"):       # exact: a missing host must not turn 64-bit ids into floats
        if k in out:
            out[k] = pd.array([r[k] if r[k] is not None else pd.NA for r in rows], dtype="Int64")
    return out


# ------------------------------------------------------------------ the uncertain host, for a fit to many supernovae
def candidate_table(decisions, n_other=2, *, z=None, z_err=None, p_review=None, allocation="selected"):
    """The galaxies that may be the host of each transient, one row each, with their probabilities.  Measure them all, then alternatives().

    decisions  a HostDecision, a list of them, or the table of query.find_hosts or decide_many (also read back from its csv)
    n_other    at most this many galaxies besides the named one, by redshift-weighted light. A decision saves up to four.
    allocation  'selected' shares p_other among the chosen alternatives as before. 'all' keeps the original denominator
                including candidates beyond n_other and beyond the four saved rows. With old, possibly truncated tables
                recompute the decisions for 'all'. Both modes report p_not_listed once per transient, repeated on
                each row. This is the probability outside the listed candidates before redistribution, including
                unassigned p_other when there is no alternative. It is nan if the tail or probabilities are unknown.
    z          heliocentric redshift of each transient; overrides the column z of the table.  Pass it for older decide_many tables.
    z_err      uncertainty of each transient redshift. An override of z clears the old uncertainties.
    p_review   where a review flag withheld the probabilities: the one to give to the named galaxy, the rest goes to the others.  None: they
               stay nan and alternatives() leaves the transient out.  Of 27 flagged hosts of REAL supernovae with a published host 20 were right.

    Columns: sn (0, 1 ... number of the transient), name, slot (0 the named galaxy, 1 ... the others, n_other + 1 unseen), kind ('named', 'other',
    'unseen'), p, ra, dec, catalog, source_id (text), type, r_half, flux_g, flux_r, flux_z, r_proxy, zspec, zphot, z (the transient's redshift, else that
    galaxy's spectrum, else its photometric redshift: the one to measure the galaxy at), depth_r and z_source. This last
    column records which input supplied z ('transient', 'host_zspec', 'host_zphot' or 'missing'). The transient's own
    redshift may itself be photometric. z_err follows the adopted redshift. For a single matched
    spectrum it uses zspec_err when quoted, never the transient uncertainty. zspec_src, zspec_state
    and zspec_review preserve provenance. A spectrum marked for review is kept as zspec but is never
    used to fill z. A supplied transient redshift still takes precedence.
    A nonempty r_proxy identifies an estimate for source ranking. Do not fit it as photometry.
    Every transient has one row 'unseen', for a host in no catalogue asked (p_none).  p_other is shared in proportion to `light`.
    The probabilities come from position and redshift alone, never from the light of the supernova.
    """
    n_other = _weights.options(n_other, p_review, allocation)
    if isinstance(decisions, HostDecision):
        decisions = [decisions]
    if isinstance(decisions, pd.DataFrame):
        T = decisions
        zz = floats(z) if z is not None else floats(T["z"]) if "z" in T else np.full(len(T), np.nan)
        if z_err is None and z is None and "z_err" in T:
            z_err = T["z_err"]
    else:
        decisions = list(decisions)
        zz = np.array([d.evidence.get("z", np.nan) for d in decisions], float) if z is None else floats(z)
        if z_err is None and z is None:
            z_err = [d.evidence.get("z_err", np.nan) for d in decisions]
        T = [d.row() for d in decisions]                       # not a DataFrame: a missing host would turn the 64-bit ids into floats
    if zz.shape != (len(T),):
        raise ValueError(f"z has shape {zz.shape}, there are {len(T)} transients")
    ze = floats(z_err) if z_err is not None else np.full(len(T), np.nan)
    if ze.shape != zz.shape:
        raise ValueError(f"z_err has shape {ze.shape}, there are {len(T)} transients")
    ze = np.where(np.isfinite(ze) & (ze >= 0), ze, np.nan)
    use = ("name", "status", "p_host", "p_none", "depth_r", "others", "other_light_tail", "review_flags", *(f"host_{k}" for k in OTHER_KEYS))
    if isinstance(T, list):
        val = {k: [r.get(k) for r in T] for k in use}
    elif "others" in T:
        val = {k: T[k].tolist() if k in T else [None] * len(T) for k in use}
    else:
        raise ValueError("the table has no column 'others': make it again with this version")
    missing = lambda v: v is None or v is pd.NA or isinstance(v, (float, np.floating)) and v != v  # noqa: E731
    lost_id = False

    def exact(v, limit=np.inf):
        # Text before any table is made: a column with gaps would turn 64-bit ids into floats.
        nonlocal lost_id
        if missing(v):
            return pd.NA
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v) or unsafe_float_id(v, limit) or v != int(v):
                lost_id = True
                return pd.NA
            v = int(v)
        return str(v)

    ids = T["host_source_id"].array if isinstance(T, pd.DataFrame) and "host_source_id" in T else val["host_source_id"]
    limit = id_limit(getattr(ids, "dtype", None))
    val["host_source_id"] = [exact(v, limit) for v in ids]
    out = []
    for i in range(len(T)):
        ph, pn = (np.nan if missing(val[k][i]) else float(val[k][i]) for k in ("p_host", "p_none"))
        named = not missing(val["status"][i]) and val["status"][i] == "ok" and not missing(val["host_ra"][i])
        if named and not np.isfinite(ph) and p_review is not None:
            ph, pn = float(p_review), 0.0
        more, rest, outside = _weights.distribute(val["others"][i] if named else "", val["other_light_tail"][i], n_other, allocation, ph, pn)
        base = dict(sn=i, name=val["name"][i], depth_r=np.nan if missing(val["depth_r"][i]) else float(val["depth_r"][i]),
                    p_not_listed=outside)
        if named:
            g = {k: val[f"host_{k}"][i] for k in OTHER_KEYS if k != "name"}
            flags = val["review_flags"][i]
            if not missing(flags):
                g["zspec_review"] = spectrum_review(None, g["zspec_src"], g["zspec_state"], g["zspec_review"], flags=str(flags).split("|"))
            out.append({**base, "slot": 0, "kind": "named", "p": ph, **g, "z": zz[i]})
        for j, (o, p) in enumerate(zip(more, rest)):
            o["source_id"] = exact(o.get("source_id"))
            out.append({**base, "slot": j + 1, "kind": "other", "p": p, **{k: o.get(k) for k in OTHER_KEYS if k != "name"}, "z": zz[i]})
        out.append({**base, "slot": n_other + 1, "kind": "unseen", "p": pn, "z": zz[i]})
    if lost_id:
        warnings.warn("Some host source IDs were read as floating-point numbers without reliable integer precision. Those IDs are left out. "
                      "Read the csv with dtype={'host_source_id': 'string'} and store source_id as text in others.", stacklevel=2)
    c = pd.DataFrame(out, columns=["sn", "name", "slot", "kind", "p", *(k for k in OTHER_KEYS if k != "name"), "z", "depth_r", "p_not_listed"])
    for k in ("ra", "dec", "r_half", "flux_g", "flux_r", "flux_z", "zspec", "zspec_err", "zphot"):
        c[k] = pd.to_numeric(c[k], errors="coerce").astype(float)
    c["source_id"] = c.source_id.astype("string")
    # A CSV reader treats an empty marker as missing. Keep the unseen slot distinct.
    c["r_proxy"] = c.r_proxy.astype("string").fillna("").mask(c.kind.eq("unseen"))
    if val["name"] and all(missing(v) for v in val["name"]):
        c["name"] = c.sn.astype(str)
    # Apply the same limits as known_z to each source before taking the first available redshift.
    values = [c[k].to_numpy(float) for k in ("z", "zspec", "zphot")]
    valid = [_is_z(v) for v in values]
    c["zspec_err"] = c.zspec_err.where(valid[1] & c.zspec_err.gt(0) & c.zspec_err.le(1))
    c["zspec_review"] = pd.array([spectrum_review(*args) for args in zip(c.zspec, c.zspec_src, c.zspec_state, c.zspec_review)], dtype="string")
    checked = c.zspec_review.eq("").to_numpy(bool)
    valid[1] &= checked
    valid[2] &= checked
    c["z"] = np.select(valid, values, default=np.nan)
    c["z_source"] = np.select(valid, ["transient", "host_zspec", "host_zphot"], default="missing")
    c["z_err"] = np.select(valid[:2], [ze[c.sn.to_numpy(int)], c.zspec_err.to_numpy(float)], default=np.nan)
    return c


def alternatives(candidates, value=None, value_err=None, *, unseen, zero=0.0, below=None, least=0.5):
    """The uncertain host as the dict that popfit.fit(alt=...) takes: weight (n, K) and host, host_err or p_low (n, K).

    candidates  candidate_table(...) with columns of your own added; or what candidate_table takes, for the weights alone
    value       name of the column with the host property (log mass, colour ...), value_err that of its error
    unseen      what stands for a host that nobody saw: 'mass', the mean and scatter of log mass of the hosts below the depth of the catalogue at
                that redshift (unseen_logm); (value, error) of your own; or None, to say that every host was seen (p_none is then dropped)
    zero        subtracted from the values: 10 makes the host variable log M - 10
    below       give p_low, the probability that the value lies below this limit, instead of host and host_err (measure.prob_above)
    least       a supernova is left out (weight nan everywhere) when the slots that can be used hold less than this share of its probability:
                no value was measured, the probabilities were withheld, or the search named nobody although a catalogued galaxy is likely

        D = query.find_hosts("sne.csv", "hosts.csv")                                       # or decide_many
        c = hostcard.candidate_masses(hosts.candidate_table(D), "masses")                  # or columns of your own: c.source_id finds the catalogue rows
        alt = hosts.alternatives(c, "logm", "logm_err", unseen="mass", zero=10)
        keep = np.nansum(alt["weight"], 1) > 0
        popfit.fit(mB[keep], ..., mu=mu[keep], alt={k: v[keep] for k, v in alt.items()})

    A slot without a value (nan) is dropped and the others share its weight.  Weights need not add up to 1.  'mass' has none without a redshift.
    Test (tests/validate_alternatives.py): 28,000 SYNTHETIC supernovae in REAL deep-field galaxies, z .1 to 2.5, masses good to 0.15 dex, a SYNTHETIC
    step of 0.040 at 10^10 solar masses, four depths from 23.5 to Roman.  The step comes out as .032 to .035 with the named galaxy taken for the host, .035
    to .036 with firm hosts only, .036 to .039 with prob_above of the named galaxy, .038 to .040 with this average (the same when the
    supernovae without a named host are kept too), and .040 when the right galaxy is known.
    Where the redshift comes from the host too, use c.z per slot with popfit.redshift_alternatives and popfit.merge_alternatives.
    """
    c = candidates if isinstance(candidates, pd.DataFrame) and {"sn", "slot", "kind", "p"} <= set(candidates) else candidate_table(candidates)
    if not (isinstance(unseen, str) and unseen == "mass" or unseen is None or np.shape(unseen) == (2,)):
        raise ValueError("unseen is 'mass', (value, error) or None")
    least = _weights.probability(least, "least")
    i, k, hidden, p = _weights.slots(c)
    n, K = int(i.max()) + 1 if len(c) else 0, int(k.max()) + 1 if len(c) else 1
    v, e = (floats(c[q]) if q is not None else np.zeros(len(c)) for q in (value, value_err))
    if unseen is None:
        p = np.where(hidden, 0.0, p)
    elif value is not None:
        u = _unseen_logm(c.z[hidden], c.depth_r[hidden]) if isinstance(unseen, str) else np.tile(np.array(unseen, float), (hidden.sum(), 1))
        v, e = v.copy(), e.copy()
        v[hidden], e[hidden] = u.T
    known = np.isfinite(v) & np.isfinite(e) & (e >= 0)

    def table(a):
        o = np.full((n, K), np.nan)
        o[i, k] = a
        return o
    w = table(np.where(known & (p > 0), p, np.nan))
    # A complete set can sum to just below one when the light shares are split across slots.
    coverage = np.nansum(w, 1)
    lost = (coverage <= 0.) | (coverage < least - 4 * np.spacing(least))
    w[lost] = np.nan
    if lost.any():
        named = np.isin(np.arange(n), i[c.kind.to_numpy() == "named"])
        held = np.isnan(table(p)[:, 0]) & named
        warnings.warn(f"{int(lost.sum())} of {n} supernovae have no usable weight: {int((lost & held).sum())} with withheld probabilities, {int((lost & named & ~held).sum())} "
                      f"without a value for the likely host, {int((lost & ~named).sum())} without a named host.  Fit the others: keep = np.nansum(weight, 1) > 0", stacklevel=2)
    out = {"weight": w}
    if value is None:
        return out
    if below is None:
        return out | {"host": table(v - zero)} | ({"host_err": table(e)} if value_err is not None or unseen is not None else {})
    from .measure import prob_above
    low = np.full(len(c), np.nan)
    low[known] = np.where(e[known] > 0, 1 - prob_above(v[known], np.maximum(e[known], 1e-9), below), v[known] < below)
    return out | {"p_low": table(low)}


def image_gap(ra, dec, deep, other, z=np.nan, rules=NEARBY):
    """Does the deep image catalogue (Legacy Surveys) miss the sky at the transient, although it has sources near by?

    Its edges and chip gaps are ragged, and a few rows somewhere in the circle do not mean that it looked here.  True when the galaxy
    that `other` (Pan-STARRS1, NSC: shallower) would name is brighter than r = 21, yet `deep` has no row within 8" of it, star or
    galaxy, and no galaxy within 8 light radii of it, unless that one is rules.frag_ratio fainter.  The 8" keep out false detections and
    the glare of bright stars, where `deep` does have rows; the 8 light radii keep out pieces of a big galaxy, around which `deep` fits
    few sources.  Without a table `other`: True when `deep` names nothing and has no row within 15" of the transient, so that another
    catalogue is asked."""
    if deep is None or not len(deep):
        return False
    if "unfitted_gaia" in deep:
        deep = deep[~_unfitted(deep)]
        if not len(deep):
            return True
    if other is None or not len(other):
        sep = sky.separation(ra, dec, deep.ra.to_numpy(float), deep.dec.to_numpy(float))
        return bool(sep.min() > 15 and dlr_vote(ra, dec, deep, z, rules=rules)[0] is None)
    v, _ = dlr_vote(ra, dec, other, z, rules=rules)
    if v is None:
        return False
    flux = other.flux_r.to_numpy(float)[int(np.argmin(sky.separation(v.ra, v.dec, other.ra.to_numpy(float), other.dec.to_numpy(float))))]
    dx, dy = sky.offsets(v.ra, v.dec, deep.ra.to_numpy(float), deep.dec.to_numpy(float))
    held = sky.ellipse_radius(dx, dy, deep.a.to_numpy(float), deep.q.to_numpy(float), deep.pa.to_numpy(float)) <= 8
    held &= ~deep.is_star.astype(bool).to_numpy() & (deep.flux_r.to_numpy(float) * rules.frag_ratio > flux)
    return bool(flux > 10 ** (0.4 * (22.5 - 21)) and np.hypot(dx, dy).min() > 8 and not held.any())


def _source_light(r, d):
    """Light per arcsec^2 of a catalogue source (or of each source of a table) at elliptical radius d (half-light units): its Sersic
    index where fitted, else 1."""
    typ, n, f = np.asarray(r["type"]).astype(str), np.asarray(r["sersic"], float), np.asarray(r["flux_r"], float)
    n = np.where(typ == "DEV", 4.0, np.where((typ == "SER") & (n > 0), n, 1.0))
    a = np.maximum(np.asarray(r["a"], float), np.where(typ == "PSF", 0.6, 0.3))
    return sky.sersic_light(np.where(f > 0, f, np.nan), a, np.asarray(r["q"], float), n, d)


def _source_z_weight(r, z, z_err, specz, rules):
    """_z_weight for a catalogue source: a matched spectrum (specz, else the table's own), else its photo-z interval."""
    if not np.isfinite(z):
        return 1.0
    zs, src, flag = specz.at(r.ra, r.dec, r["type"], rules) if specz is not None else (np.nan, "", "none")
    if "sn_pedigree" in src:
        flag = "none"
    if flag == "none" and 0 < known_z(r.zspec) < Z_MAX:
        zs, flag = r.zspec, "ok"
    if flag == "ok":
        return {"consistent": 1.0, "uncertain": rules.zw_phot_ok}.get(redshift_state(zs, z, z_err, rules), 0.0)
    if _photoz_interval(r.zphot_lo, r.zphot, r.zphot_hi, r.catalog == "LS"):
        return rules.zw_phot_ok if _zphot_allows(r.zphot_lo, r.zphot_hi, z, z_err, rules) else rules.zw_phot_no
    return rules.zw_unknown


def isophote_vote(ra, dec, big, voter="SGA", reach=1.5):
    """Vote from a catalogue of large galaxies with columns ra, dec, a_arcsec and optional q, pa_deg.

    Use a circle if the position angle is missing or the minor-to-major ratio is outside (0, 1].
    Essential below z of about .02, where image catalogues shred a galaxy into knots.
    """
    if big is None or not len(big):
        return None
    a = big.a_arcsec.to_numpy(float, na_value=np.nan)
    big = big[_valid_positions(big) & np.isfinite(a) & (a > 0)]
    if not len(big):
        return None
    dx, dy = sky.offsets(ra, dec, big.ra.to_numpy(float), big.dec.to_numpy(float))
    missing = np.full(len(big), np.nan)
    q, pa = _catalogue_axes(big.get("q", missing), big.get("pa_deg", missing))
    x = sky.ellipse_radius(dx, dy, big.a_arcsec.to_numpy(float), q, np.radians(pa))
    x = np.where(np.isfinite(x), x, np.inf)
    i = int(np.argmin(x))
    if x[i] > reach:
        return None
    r = big.iloc[i]
    return Vote(voter, float(r.ra), float(r.dec), ellipse=(float(r.a_arcsec), float(q[i]), float(pa[i])))


def redshift_vote(ra, dec, z, cat, voter="NEDLVS", max_kpc=30.0, spectroscopic=None, rules=RULES, z_err=np.nan):
    """Vote for the nearest entry within max_kpc at the transient's redshift (ra, dec, z, optional z_err): within .01, or 3 times the entry's own
    error, or for a photometric redshift of the transient (z_err above .02) 3 z_err.
    An absent or invalid catalogue uncertainty (outside 0 < sigma_z <= 1) never widens the window.

    A positional vote can survive without a spectrum. Set spectroscopic=True only for
    unflagged catalogues containing exclusively spectra. Native flags take precedence.
    A tentative or SN-derived redshift cannot select an offset host. A coincident
    catalogue position may still vote within counterpart_arcsec regardless of that value.
    """
    z = known_z(z)
    if cat is None or not len(cat) or not np.isfinite(z):
        return None
    err = pd.to_numeric(cat.z_err, errors="coerce").to_numpy(float, na_value=0.) if "z_err" in cat else np.zeros(len(cat))
    err = np.where((err > 0) & (err <= 1), err, 0.)
    s = sky.separation(ra, dec, cat.ra.to_numpy(float, na_value=np.nan), cat.dec.to_numpy(float, na_value=np.nan))
    lim = min(max_kpc / COSMO.kpc_per_arcsec(max(z, 1e-3)), 3600.0)
    zs = pd.to_numeric(cat.z, errors="coerce").to_numpy(float, na_value=np.nan)
    e = _z_sigma(z_err)
    ok = _is_z(zs) & (np.abs(zs - z) <= np.maximum(3 * e if e > 0.02 else 0.01, 3 * err))
    if "zflag" in cat:
        flag = cat.zflag.astype("string").fillna("").str.upper().str.strip()
        ok = np.where(flag.str.startswith("SSN") | flag.str.endswith("?"), s <= rules.counterpart_arcsec, ok)
    if "pedigree" in cat:
        tagged = cat.pedigree.astype("string").fillna("").str.strip().str.lower().str.startswith("sn_")
        ok = np.where(tagged, s <= rules.counterpart_arcsec, ok)
    ok &= (s <= lim) & _valid_positions(cat)
    if not ok.any():
        return None
    i = int(np.argmin(np.where(ok, s, np.inf)))
    r = cat.iloc[i]
    # A positional vote cannot bypass the stricter fibre gate in SpecZ.at.
    is_spec = host_spec_mask(cat, default=spectroscopic is True).iat[i] and not str(r.get("pedigree", "")).strip().lower().startswith("sn_")
    return Vote(voter, float(r.ra), float(r.dec), zspec=float(r.z) if is_spec else np.nan)


# ------------------------------------------------------------------ two named hosts: which one?
def adjudicate(ra, dec, z, host_a, host_b, votes=(), candidates=(), specz=None, *, z_err=np.nan, rules=RULES):
    """Two sources name different hosts (say a released table and your own).  Which does the evidence favour?

    host_a, host_b are (ra, dec).  votes must come from voters other than the two in dispute.
    Returns a dict with verdict (a_firm, a_soft, b_firm, b_soft, third, undecided) and the reason.
    'undecided' is a real answer: carry both hosts rather than guess.
    """
    sc = _Scene(ra, dec, known_z(z), z_err, candidates, specz, rules)
    a, b = sc.galaxy(*host_a), sc.galaxy(*host_b)
    differ = sc._separate(a, b)

    def holds(x, y):
        return bool(x.matched and x.flux_r > 0 and y.flux_r > 0 and x.flux_r / y.flux_r >= rules.frag_ratio and x.d_dlr(y.ra, y.dec) <= rules.frag_dlr and not differ)
    fa, fb, rest = set(), set(), []
    for v in votes:
        sa, sb = (float(sky.separation(v.ra, v.dec, g.ra, g.dec)) for g in (a, b))
        if min(sa, sb) <= rules.cluster_arcsec and abs(sa - sb) < 1e-6:
            continue                   # an equidistant vote cannot decide between a and b
        if sa <= rules.cluster_arcsec and sa < sb:
            fa.add(v.family)
        elif sb <= rules.cluster_arcsec:
            fb.add(v.family)
        else:
            rest.append(v)
    third = max([len(c.families) for c in sc.clusters(rest) if c.independent_z_state != "inconsistent"], default=0) if rest else 0
    na, nb = len(fa), len(fb)
    bad_a, bad_b = a.independent_z_state == "inconsistent", b.independent_z_state == "inconsistent"
    ladder = [(bad_b and not bad_a, "a_firm", "spec-z rejects b"), (bad_a and not bad_b, "b_firm", "spec-z rejects a"),
              (holds(a, b) and not bad_a, "a_firm", "b is a piece of a"), (holds(b, a) and not bad_b, "b_firm", "a is a piece of b"),
              (na >= 2 and nb == 0 and not bad_a, "a_firm", "two independent families name a"),
              (nb >= 2 and na == 0 and not bad_b, "b_firm", "two independent families name b"),
              (third > max(na, nb), "third", "more votes for another galaxy"),
              (bad_a and bad_b, "undecided", "spec-z rejects both hosts"),
              (na == 1 and nb == 0, "a_soft", "one family names a"), (nb == 1 and na == 0, "b_soft", "one family names b"),
              (b.zphot_excludes and not a.zphot_excludes, "a_soft", "photo-z against b"),
              (a.zphot_excludes and not b.zphot_excludes, "b_soft", "photo-z against a")]
    verdict, reason = next(((v, r) for t, v, r in ladder if t), ("undecided", "no evidence either way"))
    choice = a if verdict.startswith("a_") else b if verdict.startswith("b_") else None
    if choice is not None and (choice.zspec_state == "ambiguous" or sc.specz.review_centre(choice, rules)[1]):
        verdict, reason = "undecided", "conflicting spectra at the preferred centre"
    la, lb = a.light_at(ra, dec), b.light_at(ra, dec)
    return dict(verdict=verdict, reason=reason, a=a, b=b, families_a=sorted(fa), families_b=sorted(fb), families_third=third,
                light_share_b=lb / (la + lb) if np.isfinite(la) and np.isfinite(lb) and la + lb > 0 else np.nan)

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

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import sky
from ._redshifts import Z_MIN, host_spec_mask, positive_flag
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


def _source_ids(ids):
    if any(isinstance(v, (float, np.floating)) and abs(v) >= 2**53 for v in ids):
        raise ValueError(f"Unsafe floating-point {ids.name}. Read IDs as strings or integers.")
    return pd.array(ids, dtype="Int64")


def candidates_from_tractor(t: pd.DataFrame, gaia_is_star=True, star_snr=0.0) -> pd.DataFrame:
    """Legacy Surveys Tractor rows (nanomaggies) to the common schema, dereddened.

    Needs ra, dec, type, shape_r, shape_e1, shape_e2, flux_{g,r,z}, mw_transmission_{g,r,z}.  Optional:
    ref_cat, sersic, release/brickid/objid or ls_id, z_phot_l95/u95/median, z_spec, survey, flux_ivar_{g,r,z}
    (then a missing r flux is replaced from z or g), fracflux_{r,z} (then `blend` can mark pieces of a galaxy).
    A source is called a star when it is a PSF tied to Gaia or Tycho.  With star_snr > 0 a PSF tied to Gaia is a star only if
    Gaia measured its proper motion or parallax at star_snr sigma, or it is brighter than G = 18 (needs pmra, pmdec, parallax and
    their _ivar, gaia_phot_g_mean_mag): compact distant galaxies are in Gaia too.  DUP rows are dropped.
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
    if star_snr > 0 and {"pmra", "pmra_ivar", "pmdec", "pmdec_ivar", "parallax", "parallax_ivar"} <= set(t.columns):
        def snr(v, iv):
            return np.abs(t[v].astype(float).fillna(0).to_numpy()) * np.sqrt(np.clip(t[iv].astype(float).fillna(0).to_numpy(), 0, None))
        moving = (np.hypot(snr("pmra", "pmra_ivar"), snr("pmdec", "pmdec_ivar")) >= star_snr) | (snr("parallax", "parallax_ivar") >= star_snr)
        bright = t["gaia_phot_g_mean_mag"].astype(float).fillna(99).to_numpy() < 18 if "gaia_phot_g_mean_mag" in t else False
        o["is_star"] = o.is_star & ((ref == "T2") | moving | bright)
    o["r_half"] = t["shape_r"].astype(float)
    o["a"], o["q"], o["pa"], _ = sky.tractor_ellipse(typ, t["shape_r"], t["shape_e1"], t["shape_e2"])
    o["sersic"] = t["sersic"].astype(float) if "sersic" in t else np.nan
    for b in "grz":
        if f"flux_{b}" in t:
            tr = t[f"mw_transmission_{b}"].astype(float) if f"mw_transmission_{b}" in t else 1.0
            o[f"flux_{b}"] = t[f"flux_{b}"].astype(float) / np.where(np.asarray(tr) > 0, tr, 1.0)
    if "flux_ivar_r" in t:                  # sky without r imaging stores r = 0, and a piece could then never be folded into its galaxy
        for b, scale in (("z", 0.5), ("g", 1.6)):       # typical r/z and r/g of nearby galaxies: only ratios between neighbours matter here
            if f"flux_ivar_{b}" in t:
                no_r = (t["flux_ivar_r"].astype(float) <= 0) & (o["flux_r"].fillna(0) == 0) & (t[f"flux_ivar_{b}"].astype(float) > 0)
                o["flux_r"] = o["flux_r"].where(~no_r, scale * o[f"flux_{b}"])
    if "galdepth_r" in t:                   # 5-sigma r depth for a small galaxy: what fainter host could have been missed
        g = t["galdepth_r"].astype(float).to_numpy()
        o["depth_r"] = np.where(g > 0, 22.5 - 2.5 * np.log10(5 / np.sqrt(np.where(g > 0, g, 1.0))), np.nan)
    if "fracflux_r" in t:                   # neighbours' light over own light inside the source's profile
        o["blend"] = t[[c for c in ("fracflux_r", "fracflux_z") if c in t]].astype(float).max(axis=1)
    if "z_spec" in t:
        o["zspec"] = t["z_spec"].astype(float).where(t["z_spec"].astype(float) > 0)
        o["zspec_src"] = "LS"
    if "z_phot_u95" in t:                   # -99 means no photo-z; a real lower limit may itself be below zero
        known = t["z_phot_u95"].astype(float) > 0
        for a, b in (("zphot_lo", "z_phot_l95"), ("zphot_hi", "z_phot_u95"), ("zphot", "z_phot_median")):
            o[a] = t[b].astype(float).where(known)
    if "survey" in t:
        o["zspec_src"] = "LS:" + t["survey"].astype(str)
    if {"release", "brickid", "objid"} <= set(t.columns):
        o["source_id"] = pd.array([(int(a) << 40) | (int(b) << 16) | int(c) for a, b, c in zip(t.release, t.brickid, t.objid)], dtype="Int64")
    elif "ls_id" in t:
        o["source_id"] = _source_ids(t["ls_id"])
    o["catalog"], o["has_profile"] = "LS", True
    return o


def candidates_from_ps1(t: pd.DataFrame) -> pd.DataFrame:
    """Pan-STARRS1 stack rows with ra, dec, KronMag (r, AB), KronRad (arcsec).  Half-light radius taken as KronRad / 2, round."""
    t = t.reset_index(drop=True)
    o = _blank(len(t))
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
    """NOIRLab Source Catalog DR2 rows (query.nsc): r from rmag (else i, g), size 1.2 x the second-moment semi-axis (an exponential
    disc's half-light radius is about 1.2 of it), angle north through east.  class_star >= .95 is a star; Gaia does better."""
    t = t.reset_index(drop=True)
    o = _blank(len(t))
    o["ra"], o["dec"], o["type"], o["catalog"] = t["ra"].astype(float), t["dec"].astype(float), "NSC", "NSC"
    mag = pd.Series(np.nan, index=t.index)
    for b, off in (("rmag", 0.0), ("imag", 0.3), ("gmag", -0.5)):        # typical galaxy colours: only ratios between neighbours matter
        if b in t:
            m = t[b].astype(float)
            mag = mag.fillna((m + off).where(m < 50))
    o["flux_r"] = 10 ** (-0.4 * (mag - 22.5))
    a = t["asemi"].astype(float).to_numpy()
    o["a"] = np.maximum(np.nan_to_num(1.2 * a, nan=0.5), 0.5)
    o["r_half"] = o["a"]
    o["q"] = np.clip(np.nan_to_num(t["bsemi"].astype(float).to_numpy() / np.where(a > 0, a, np.nan), nan=1.0), 0.05, 1.0)
    o["pa"] = np.radians(np.nan_to_num(t["theta"].astype(float).to_numpy()))
    o["is_star"] = (t["class_star"].astype(float) >= 0.95).to_numpy() if "class_star" in t else False
    o["depth_r"] = DEPTH_R["NSC"]
    return o


def candidates_from_xsc(t: pd.DataFrame) -> pd.DataFrame:
    """2MASS extended sources (query.twomass_xsc): galaxies only.  r taken as K(Vega) + 2.7 (typical r - K of galaxies), size the
    J half-light radius (else half the K20 radius), angle north through east."""
    t = t.reset_index(drop=True)
    o = _blank(len(t))
    o["ra"], o["dec"], o["type"], o["catalog"] = t["ra"].astype(float), t["dec"].astype(float), "XSC", "XSC"
    o["flux_r"] = 10 ** (-0.4 * (t["k_m_k20fe"].astype(float) + 2.7 - 22.5))
    reff = t["j_r_eff"].astype(float).where(t["j_r_eff"].astype(float) > 0, 0.5 * t["r_k20fe"].astype(float))
    o["a"] = np.maximum(reff.fillna(2.0).to_numpy(), 0.5)
    o["r_half"] = o["a"]
    o["q"] = np.clip(t["sup_ba"].astype(float).fillna(1.0).to_numpy(), 0.05, 1.0)
    o["pa"] = np.radians(t["sup_phi"].astype(float).fillna(0.0).to_numpy())
    o["depth_r"] = DEPTH_R["XSC"]
    return o


def mark_gaia_stars(c: pd.DataFrame, gaia: pd.DataFrame, snr=20.0, match_arcsec=1.0, blend_mag=1.0) -> pd.DataFrame:
    """Copy of candidates with is_star set where a Gaia source with proper motion or parallax above `snr` sigma lies within
    match_arcsec (gaia as from query.gaia: ra, dec, pm_snr, plx_snr, Gmag).  The point-source flag alone let stars in as hosts.
    A source more than blend_mag brighter in r than the star's G is a galaxy with a star on it (common at low latitude) and stays."""
    c = c.copy()
    if gaia is None or not len(gaia) or not len(c):
        return c
    g = gaia[_valid_positions(gaia) & ((gaia.pm_snr.astype(float) >= snr) | (gaia.plx_snr.astype(float) >= snr))].reset_index(drop=True)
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

    Table columns: ra, dec, z, src, rank (0 = most trusted) and optional pedigree. If present,
    is_spec and native NED or GLADE+ flags are checked before matching. The pedigree
    'sn_targeted_site_fibre' marks a fibre that was aimed at the transient: it can carry the
    transient's own (template) redshift, so it counts only within 1" of a resolved galaxy's centre.
    Anything starting 'sn_' is never treated as independent evidence.  Rows without a finite position and redshift are dropped.
    """

    def __init__(self, table: pd.DataFrame | None = None):
        if table is not None and len(table):
            table = table[host_spec_mask(table, default=True)]
        if table is None or not len(table):
            table = pd.DataFrame({"ra": [], "dec": [], "z": [], "src": [], "rank": []})
        # a blank or a sentinel such as -99 is no redshift: it must not disagree with the transient, nor hide a good spectrum
        cols = ["ra", "dec", "z"]
        num = table[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float, na_value=np.nan)
        keep = np.isfinite(num).all(axis=1) & (np.abs(num[:, 1]) <= 90.) & (num[:, 2] > Z_MIN)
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
        if self.tree is None:
            return np.nan, "none", "none"
        idx = self.tree.query_ball_point(sky.unit_vectors(ra, dec)[0], sky.chord(rules.spec_arcsec))
        if not idx:
            return np.nan, "none", "none"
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
                return np.nan, "none", "none"
        s = s.sort_values("rank", kind="stable")
        top = s[s["rank"] == s["rank"].iloc[0]].z.to_numpy(float)
        if np.ptp(top) > rules.spec_agree:
            return np.nan, "ambiguous", "ambiguous"
        src = str(s.src.iloc[0])
        if str(s.pedigree.iloc[0]).startswith("sn_"):
            src += ":sn_pedigree"
            if str(s.pedigree.iloc[0]) == "sn_targeted_site_fibre":
                src += ":site_centre"
        return float(np.median(top)), src, "ok"

    @staticmethod
    def discordant(core, rules):
        """Test direct spectra tightly and allow for flow corrections in compilations."""
        if "pedigree" in core:
            core = core[~core.pedigree.str.startswith("sn_")]
        direct = core[core.src.isin(["DESI", "SDSS"])]
        return (direct.z.max() - direct.z.min() > rules.spec_agree
                or core.z.max() - core.z.min() > rules.spec_tol_min)

    def review_centre(self, g, rules):
        """Nearby leads and incompatible redshifts, including surveys below the adopted spectrum's rank."""
        leads = []
        if self.tree is not None:
            radius = max(5., rules.spec_arcsec)
            idx = self.tree.query_ball_point(sky.unit_vectors(g.ra, g.dec)[0], sky.chord(radius))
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


def _position(ra, dec):
    """Check a transient's sky position before querying archives or reporting an empty field."""
    ra, dec = float(ra), float(dec)
    if not np.isfinite(ra) or not -90. <= dec <= 90.:
        raise ValueError("ra must be finite and dec must lie in [-90, 90] degrees")
    return ra, dec


def known_z(z):
    """z as a float; nan for None, nan or a sentinel such as -9 or -99 (at or below Z_MIN)."""
    z = float(z) if z is not None and z is not pd.NA else np.nan
    return z if np.isfinite(z) and z > Z_MIN else np.nan


def is_nearby(z, rules=NEARBY):
    """Is a transient at heliocentric z reviewed by catalogued galaxies (decide_nearby)?  Also at a blueshift: those are the nearest."""
    return bool(rules.near_zmax > 0 and z is not None and np.isfinite(z) and Z_MIN < z < rules.near_zmax)


def z_tolerance(z_err=np.nan, rules=RULES):
    """Allowed |z_host - z_transient|.  A template redshift has sigma near .005, so the window never shrinks below that."""
    s = z_err if z_err is not None and z_err is not pd.NA and np.isfinite(z_err) and z_err > 0 else 0.005
    return max(rules.spec_tol_min, 3 * min(s, 0.02))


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
    zspec_state: str = "none"       # consistent, inconsistent, none, ambiguous, no_transient_z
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

    @property
    def matched(self):
        return self.catalog != "position_only"

    @property
    def independent_z_state(self):
        """Keep an SN-derived value for review, but never let it choose or rule out a galaxy."""
        return "none" if "sn_pedigree" in self.zspec_src else self.zspec_state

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
        dx, dy = sky.offsets(ra, dec, self.ra, self.dec)
        return bool(sky.ellipse_radius(dx, dy, a, q or 1.0, np.radians(pa if np.isfinite(pa) else 0.0)) <= 1.0)


def logm_proxy(g: Galaxy, z):
    """Rough stellar mass (Bell+03 g-r, no K correction), for binning and sanity checks only.  Use measure.py for a mass."""
    if not (np.isfinite(z) and z > 0 and np.isfinite(g.flux_r) and g.flux_r > 0 and np.isfinite(g.flux_g) and g.flux_g > 0):
        return np.nan
    m_r = 22.5 - 2.5 * np.log10(g.flux_r) - COSMO.mu(z)
    return float(-0.306 + 1.097 * (-2.5 * np.log10(g.flux_g / g.flux_r)) - 0.15 - 0.4 * (m_r - 4.67))


class _Scene:
    """Catalogue rows around one transient, plus the lookups the rule needs."""

    def __init__(self, ra, dec, z, tol, cands, specz, rules, counts=None):
        self.ra, self.dec, self.z, self.tol, self.rules = ra, dec, z, tol, rules
        kept = [c[_valid_positions(c) & ~c.is_star.astype(bool)].reset_index(drop=True) for c in cands if c is not None and len(c)]
        self.cands = [c for c in kept if len(c)]
        self.primary = self.cands[0] if self.cands and bool(self.cands[0].has_profile.any()) else None
        self.specz, self.counts = specz or SpecZ(), counts

    def fill(self, g: Galaxy, ra, dec, votes=()):
        """Attach the nearest catalogue source within counterpart_arcsec, then the redshift evidence."""
        g.ra, g.dec, g.catalog, g.source_id, g.type = float(ra), float(dec), "position_only", pd.NA, ""
        for k in ("r_half", "sersic", "flux_g", "flux_r", "flux_z", "zphot", "zphot_lo", "zphot_hi"):
            setattr(g, k, np.nan)
        g.a, g.q, g.pa, g.has_profile = 0.5, 1.0, 0.0, False
        g.blend = g.voter_zspec = np.nan
        cat_z, cat_src = np.nan, ""
        for c in self.cands:
            s = sky.separation(ra, dec, c.ra.to_numpy(), c.dec.to_numpy())
            j = int(np.argmin(s))
            if s[j] <= self.rules.counterpart_arcsec:
                r = c.iloc[j]
                g.ra, g.dec, g.catalog, g.source_id, g.type = float(r.ra), float(r.dec), r.catalog, r.source_id, str(r["type"])
                for k in ("r_half", "a", "q", "pa", "sersic", "flux_g", "flux_r", "flux_z", "zphot", "zphot_lo", "zphot_hi"):
                    setattr(g, k, float(r[k]))
                g.has_profile, cat_z, cat_src = bool(r.has_profile), known_z(r.zspec), str(r.zspec_src)
                g.blend = float(r.get("blend", np.nan))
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
        z, src, flag = self.specz.at(g.ra, g.dec, g.type, self.rules)
        if flag == "none" or "sn_pedigree" in src:
            if np.isfinite(cat_z) and cat_z > 0:
                z, src, flag = cat_z, cat_src, "ok"
            elif np.isfinite(g.voter_zspec):
                z, src, flag = g.voter_zspec, "voter_catalogue", "ok"
        g.zspec, g.zspec_src = z, src
        g._zspec_conflict = any(np.isfinite(value) and abs(value - z) > self.rules.spec_tol_min
                                for value in (cat_z, g.voter_zspec))
        if flag != "ok":
            g.zspec_state = flag
        elif not np.isfinite(self.z):
            g.zspec_state = "no_transient_z"
        else:
            g.zspec_state = "consistent" if abs(z - self.z) <= self.tol else "inconsistent"
        p = self.rules.zphot_pad
        known = np.isfinite(g.zphot_lo) and g.zphot_hi > 0 and np.isfinite(self.z)
        self_ok = known and g.zphot_lo - p <= self.z <= g.zphot_hi + p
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
            if self.rules.calibrated and c.has_profile and len(g) > 1:
                # Only fitted profiles resolve individual components. PS1 alone
                # can split one large galaxy into many nearby detections.
                self.local_votes(c, g)
            out.append(c)
        return out

    def _inside(self, ra, dec, rows):
        dx, dy = sky.offsets(ra, dec, rows.ra.to_numpy(), rows.dec.to_numpy())
        return sky.ellipse_radius(dx, dy, rows.a.to_numpy(float), rows.q.to_numpy(float), rows.pa.to_numpy(float))

    def _which_source(self, group):
        """Votes within 5" may point at a knot and at its galaxy.  Take the source most families name; a named source
        frag_ratio brighter that holds it wins.  Without this the position is whatever the first voter picked."""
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
        f = d.flux_r.to_numpy(float)
        best = max(active, key=lambda j: (len(named[j]), f[j]))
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
        s = sky.separation(g.ra, g.dec, d.ra.to_numpy(), d.dec.to_numpy())
        q = d[(s <= 60) & (s > 0.5) & (d["type"] != "PSF").to_numpy()]
        if not len(q):
            return []
        f = q.flux_r.to_numpy(float)
        ok = np.flatnonzero((f >= self.rules.frag_ratio * g.flux_r) & (self._inside(g.ra, g.dec, q) <= self.rules.frag_dlr))
        return [(float(q.ra.iat[i]), float(q.dec.iat[i]), str(q["type"].iat[i])) for i in ok[np.argsort(-f[ok])]]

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
        if (not self.cands or g.catalog not in ("LS", "PS1") or g.type == "PSF" or g.independent_z_state != "none"
                or not np.isfinite(g.flux_r) or g.flux_r <= 0):
            return None
        d = self.cands[0]
        if d.catalog.iloc[0] != g.catalog:
            return None
        sep = sky.separation(g.ra, g.dec, d.ra.to_numpy(), d.dec.to_numpy())
        nearby = (sep > rules.counterpart_arcsec) & (sep <= rules.cluster_arcsec)
        if not nearby.any():
            return None
        candidates = []
        resolved = d.type.isin(["REX", "EXP", "DEV", "SER", "PS1"]) & (d.r_half > 0) & (d.flux_r > 0) & np.isfinite(d.flux_r)
        for r in d[nearby & resolved].itertuples():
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
        the others at the transient over that of g (nan where g has none), the one with most of it).  Stars are already out of the tables.

        A piece is fainter by frag_ratio and lies within frag_dlr of g's own ellipse.  Light counts times the redshift weight (_z_weight).
        For it a source as faint that its neighbours outshine (`blend`) is a piece too, and so is any fainter source inside the D25 ellipse of
        a nearby galaxy (x_d25 given), but never one whose spectrum differs from g's; point sources do not count.  PS1, NSC and 2MASS cut a
        galaxy into parts of similar brightness: there only a source brighter than g and outside that ellipse counts."""
        d = self.primary if self.primary is not None else (self.cands[0] if self.cands else None)
        if d is None or not len(d):
            return np.nan, 0, np.nan, np.nan, None
        dx, dy = sky.offsets(ra, dec, d.ra.to_numpy(float), d.dec.to_numpy(float))
        sep = np.hypot(dx, dy)
        dd = sky.ellipse_radius(dx, dy, d.a.to_numpy(float), d.q.to_numpy(float), d.pa.to_numpy(float))
        other = sky.separation(g.ra, g.dec, d.ra.to_numpy(float), d.dec.to_numpy(float)) > self.rules.counterpart_arcsec
        other &= in_circle(sep, dd, z, self.rules)
        f, small, within = d.flux_r.fillna(0).to_numpy(float), np.zeros(len(d), bool), np.zeros(len(d), bool)
        if g.matched and np.isfinite(g.flux_r) and g.flux_r > 0:
            small = f * self.rules.frag_ratio <= g.flux_r
            within = sky.ellipse_radius(*sky.offsets(d.ra.to_numpy(float), d.dec.to_numpy(float), g.ra, g.dec), g.a, g.q, g.pa) <= self.rules.frag_dlr
        depth = float(np.nanmedian(d.depth_r.to_numpy(float))) if "depth_r" in d and d.depth_r.notna().any() else np.nan
        apart = other & ~(small & within)
        out = float(dd[apart].min()) if apart.any() else np.inf, int((sep <= 60).sum()), depth
        own, ratio, most, rival = _light(g, ra, dec) * _z_weight(g, self.rules, z), 0.0, 0.0, None
        if not own > 0:
            return *out, np.nan, None
        if "blend" in d:
            within |= d.blend.to_numpy(float) > self.rules.blend_limit
        light = np.where(other & (d["type"] != "PSF").to_numpy(), np.nan_to_num(_source_light(d, dd)), 0.0)
        for i in np.flatnonzero(light > 1e-3 * own):
            o = self.galaxy(d.ra.iat[i], d.dec.iat[i], n=0)
            inside = np.isfinite(x_d25) and g.in_isophote(o.ra, o.dec)
            if g.catalog == "LS":
                piece = (small[i] and within[i] or inside and f[i] < g.flux_r) and not self._separate(o, g)
            else:
                piece = inside or f[i] <= g.flux_r
            w = 0.0 if piece else light[i] * _z_weight(o, self.rules, z)
            ratio += w / own
            if w > most:
                most, rival = w, o
        return *out, float(ratio), rival

    def p_chance(self, g):
        """Chance that an unrelated source this bright lies this close (Bloom+02), with the local count and, if given, the sky count."""
        if not (np.isfinite(g.flux_r) and g.flux_r > 0):
            return np.nan
        n = 0
        if self.primary is not None:
            d = self.primary
            near = sky.separation(self.ra, self.dec, d.ra.to_numpy(), d.dec.to_numpy()) <= 60
            n = max(int((d.flux_r.to_numpy(float)[near & (d["type"] != "PSF").to_numpy()] >= 0.999 * g.flux_r).sum()) - 1, 0)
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
    evidence: dict = field(default_factory=dict)    # the numbers the probabilities come from (see evidence_of)

    review_flags: list[str] = field(default_factory=list)
    nearby_spectra: list[str] = field(default_factory=list)  # leads only, never adopted by proximity
    image_catalog: str = ""                         # query.decide_tables: catalogue of the image vote (LS, PS1, NSC, XSC; ':ls_gap' after it)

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
        state = self.host.zspec_state if self.host is not None else None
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
            for k in ("ra", "dec", "catalog", "source_id", "type", "r_half", "flux_g", "flux_r", "flux_z", "blend", "zspec", "zspec_src", "zspec_state", "zphot", "name"):
                o[f"{tag}_{k}"] = getattr(g, k) if g is not None else None
            o[f"{tag}_voters"] = "|".join(sorted(set(g.voters))) if g is not None else ""
            o[f"{tag}_families"] = "|".join(sorted(g.families)) if g is not None else ""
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
    candidates   source tables in the common schema, best first (Legacy Surveys, then PS1, ...)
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
        return _finish_none(HostDecision("no_host", "no_host", 0.0, n_dropped_far_votes=dropped), candidates, z)
    sc = _Scene(ra, dec, z, z_tolerance(z_err, rules), candidates, specz, rules, counts)
    cs = sc.merge_pieces(sc.clusters(votes))
    active = [c for c in cs if c.independent_z_state != "inconsistent"] or cs
    n_top = max(len(c.families) for c in active)
    top = [c for c in active if len(c.families) == n_top]
    tie = len(top) > 1
    pool = top
    shapes = sc.primary is not None and len(sc.primary) and str(sc.primary.catalog.iloc[0]) == "LS"     # PS1 shreds big galaxies: sizes too small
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
    b["z"] = b.z.where(np.isfinite(b.z) & (b.z > Z_MIN))
    if "z_kind" not in b:
        b["z_kind"] = np.where(np.isfinite(b.z.to_numpy(float)), "spec", "")
    else:
        b["z_kind"] = b.z_kind.astype("string").fillna("")
    tol, zc = z_tolerance(z_err, rules), z if z_cmb is None else z_cmb
    pa = b.pa_deg.to_numpy(float)
    q = np.where(np.isfinite(pa) & (b.q.to_numpy(float) > 0), b.q.to_numpy(float), 1.0)
    b["q"], b["pa_deg"] = q, np.nan_to_num(pa)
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
            src = str(r.z_src) if "z_src" in b and str(r.z_src) not in ("", "nan") else "catalogue"
            b.loc[i, "zstate"] = "consistent" if abs(r.z - z) <= t else "inconsistent"
            if r.z_kind == "spec":
                b.loc[i, ["zspec", "zsrc"]] = r.z, src
            else:
                b.loc[i, "zsrc"] = src + ":distance"
        elif g is not None and g.zphot_excludes:
            b.loc[i, "zstate"] = "inconsistent"
    b = b.sort_values("a_arcsec", ascending=False, kind="stable").drop_duplicates(["cp_ra", "cp_dec"])
    return b.sort_values(["x"], kind="stable").reset_index(drop=True)[cols]


def _nearby_spectra(big, specz, exclude):
    """Keep catalogue identities for D25 matching and the original spectral positions for the fibre gate."""
    if "z" not in big:
        return big, specz
    src = big.get("z_src", pd.Series("catalogue", index=big.index)).astype("string").fillna("catalogue")
    kind = big.get("z_kind", pd.Series("spec", index=big.index))
    reject = src.str.strip().str.upper().replace({"GLADE+": "GLADE", "NED": "NEDLVS"}).isin(exclude)
    reject |= kind.eq("spec") & ~host_spec_mask(big, default=True)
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
    if specz is not None and len(specz.t):
        # These spectra were already checked against their native quality flags.
        cols = [k for k in (*t.columns, "spectype") if k in specz.t]
        t = pd.concat([specz.t[cols], t], ignore_index=True)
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
    review = is_nearby(z, rules) and big is not None and len(big) and "LEDA" not in exclude
    if review:
        big, specz = _nearby_spectra(big, specz, exclude)
    base = decide(ra, dec, z, votes, candidates, specz, z_err=z_err, z_cmb=z_cmb, tried=tried, rules=rules, counts=counts, exclude=exclude, _last=False)
    if not review:
        return _name_rival(base, ra, dec, z, rules)
    zc = z if z_cmb is None else float(z_cmb)
    sc = _Scene(ra, dec, z, z_tolerance(z_err, rules), candidates, specz, rules, counts)
    w = base.host
    anchors = [(c.ra, c.dec) for c in base.clusters if c.families & {"CAT"} and c.independent_z_state != "inconsistent"]
    live = catalogued(ra, dec, z, big, sc, z_err=z_err, z_cmb=zc, rules=rules, w=w, anchors=anchors)
    live = live[(live.zstate != "inconsistent") & (live.x <= rules.near_pair * rules.near_x_max)].reset_index(drop=True)
    if not len(live) or live.x[0] > rules.near_x_max:
        return _name_rival(base, ra, dec, z, rules)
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
            return _name_rival(base, ra, dec, z, rules)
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
        return _name_rival(_finish(out, sc, ra, dec, z, z_err, rules), ra, dec, z, rules)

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
    return _name_rival(_finish(out, sc, ra, dec, z, z_err, rules), ra, dec, z, rules)


def _light(g, ra, dec):
    """Light of g at the transient (flux_r per arcsec^2): its fitted profile, else an exponential disc of its catalogue size."""
    v = g.light_at(ra, dec)
    if np.isfinite(v) or not (g.matched and np.isfinite(g.flux_r) and g.flux_r > 0):
        return v
    return float(sky.sersic_light(g.flux_r, max(g.a, 0.5), g.q, 1.0, g.d_dlr(ra, dec)))


def _z_weight(g, rules, z):
    """How well g's redshift evidence fits the transient at z: 1 for a spectrum that agrees, rules.zw_* otherwise.  Without a transient
    redshift nothing can agree or disagree, and every galaxy gets 1 whether or not it has a spectrum."""
    if not np.isfinite(z) or g.independent_z_state == "consistent":
        return 1.0
    if g.independent_z_state == "inconsistent":
        return 0.0
    return rules.zw_phot_ok if getattr(g, "_zphot_ok", False) else rules.zw_phot_no if g.zphot_excludes else rules.zw_unknown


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

    An assumption, not a measurement: rate per galaxy A M + B SFR (Sullivan et al. 2006: 5.3e-14, 3.9e-4), galaxies from the Baldry
    et al. 2012 mass function, SFR on the Speagle et al. 2014 main sequence above 1e9 solar masses and at constant specific SFR below,
    the r mass-to-light ratio of a dwarf (log M/L = -0.2) and K = -2.5 log10(1 + z).  This puts 2.4 % of supernovae in hosts below
    1e8 solar masses.  At depth 23.5: .7 % at z .05, 1.5 % at .1, 5.6 % at .3, 10 % at .5, 18 % at .9.  Without
    a redshift z = .1 is used (a blueshift counts as z = .001); without a depth, 23.5 (Legacy Surveys) is.
    """
    z = 0.1 if z is None or not np.isfinite(z) or z <= Z_MIN else max(float(z), 1e-3)
    depth_r = 23.5 if depth_r is None or not np.isfinite(depth_r) else float(depth_r)
    m, ms, t = 10 ** _LOGM, 10 ** 10.66, _age_gyr(z)
    phi = np.exp(-m / ms) * (3.96e-3 * (m / ms) ** 0.65 + 0.79e-3 * (m / ms) ** -0.47)
    ms_sfr = lambda lm: (0.84 - 0.026 * t) * lm - (6.51 - 0.11 * t)      # noqa: E731
    lsfr = np.where(_LOGM >= 9, ms_sfr(_LOGM), ms_sfr(9.0) + _LOGM - 9)
    rate = phi * (5.3e-14 * m + 3.9e-4 * 10 ** lsfr)
    lim = -0.4 * (depth_r - COSMO.mu(z) + 2.5 * np.log10(1 + z) - 4.65) - 0.2
    return float(np.clip(np.sum(rate * (_LOGM < lim)) / np.sum(rate), 1e-4, 0.9))


def evidence_of(d: "HostDecision", sc: _Scene, ra, dec, z, z_err=np.nan):
    """The numbers p_host and p_none are computed from: all known to the decision, none from the transient's light."""
    g = d.host
    d_other, n60, depth, rivals, d.rival = sc.competition(g, ra, dec, z, d.x_d25)
    st, src = g.zspec_state, str(g.zspec_src)
    return dict(n_fam=len(g.families), image=bool(g.families & {"DLR", "PROST"}), d_dlr=g.d_dlr(ra, dec), d_other=d_other, rivals=rivals, p_chance=d.p_chance,
                spec={"consistent": "sn" if "sn_pedigree" in src else "yes", "inconsistent": "no", "no_transient_z": "nz"}.get(st, "none"),
                phot="ok" if getattr(g, "_zphot_ok", False) else "no" if g.zphot_excludes else "none", share=d.runner_up_light_share, x_d25=d.x_d25,
                score=d.score, n60=n60, depth_r=depth, z=z, z_err=z_err, catalog=g.catalog, merged=g.merged, promoted=g.promoted,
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
         "not_ls": float(str(ev.get("catalog", "")) not in ("LS", "nan", ""))}        # named from PS1, NSC, 2MASS or a catalogue position
    return t


# Coefficients fitted on the 'choose' half of SYNTHETIC positions planted in REAL galaxies (tests/validate_hosts_planted.py; terms in
# _terms).  host and rivals: P(the named galaxy is the host | the host is in a catalogue) = 1 / (1 + exp(-sum of the terms) + rivals x R),
# R the light of the other galaxies at the transient over that of the named one (_Scene.competition); a supernova rate that simply follows
# the light would give rivals = 1.
# none: the odds that the host is in no catalogue are unseen_prior odds x exp(sum of the terms); the fit took the test's own share of
# hidden hosts as offset, so the prior replaces it in use.  no_host: the same when no galaxy was named (p_host is then 0).
MODEL = {
    "host": {"1": 3.638, "log_d_dlr": -4.162, "spec_yes": 1.471, "log_p_chance": -1.023, "not_ls": -2.671},
    "rivals": 1.211,
    "none": {"1": 1.872, "log_d_dlr": 2.724, "log_ratio": 0.53, "spec_yes": -4.228, "no_z": -0.523, "log_p_chance": 1.276},
    "no_host": {"1": 3.401, "log_z": -0.098}
}


def probability(ev, model=None):
    """(p_host, p_none) from evidence_of(); see MODEL.  ev['empty']: no galaxy was named (p_host 0)."""
    model = model or MODEL
    t = _terms(ev)
    pi = unseen_prior(ev.get("z", np.nan), ev.get("depth_r", np.nan))
    if ev.get("empty") in (True, 1):                  # (a table's missing value is not an empty answer)
        ln = np.log(pi / (1 - pi)) + sum(c * t.get(k, 0.0) for k, c in model.get("no_host", {}).items())
        return 0.0, float(1 / (1 + np.exp(-np.clip(ln, -30, 30))))
    lh = sum(c * t.get(k, 0.0) for k, c in model["host"].items())
    ln = np.log(pi / (1 - pi)) + sum(c * t.get(k, 0.0) for k, c in model["none"].items())
    p_none = float(1 / (1 + np.exp(-np.clip(ln, -30, 30))))
    rivals = model.get("rivals", 0.0) * np.nan_to_num(ev.get("rivals", 0.0))
    return float((1 - p_none) / (1 + np.exp(-np.clip(lh, -30, 30)) + rivals)), p_none


def _finish_none(d: "HostDecision", candidates, z):
    """No galaxy named: p_host 0; p_none from the prior times how much likelier an empty answer is when the host is hidden (MODEL)."""
    c = next((c for c in candidates if c is not None and len(c)), None)
    depth = float(np.nanmedian(c.depth_r.to_numpy(float))) if c is not None and "depth_r" in c and c.depth_r.notna().any() else np.nan
    d.evidence = dict(z=z, depth_r=depth, empty=True)
    d.p_host, d.p_none = probability(d.evidence)
    return d


def _finish(d: "HostDecision", sc: _Scene, ra, dec, z, z_err, rules):
    """Attach the evidence and probabilities; with rules.calibrated the class follows p_host."""
    if d.host is None:
        return d
    d.evidence = evidence_of(d, sc, ra, dec, z, z_err)
    d.p_host, d.p_none = probability(d.evidence)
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
        d.nearby_spectra, conflict = sc.specz.review_centre(d.host, rules)
        if conflict:
            d.require_review("discordant_spectra", conflict)
        if d.host.type == "PSF":
            d.require_review("point_source", "unresolved candidate, check for a star or the transient itself")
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
    c = cands[_valid_positions(cands) & ~cands.is_star.astype(bool)] if cands is not None else None
    if c is None or not len(c):
        return None, {"status": "no_coverage"}
    dx, dy = sky.offsets(ra, dec, c.ra.to_numpy(), c.dec.to_numpy())
    sep = np.hypot(dx, dy)
    d = sky.ellipse_radius(dx, dy, c.a.to_numpy(float), c.q.to_numpy(float), c.pa.to_numpy(float))
    d = np.where(in_circle(sep, d, z, rules), d, np.inf)
    if max_blend is not None and "blend" in c:
        f, ok = c.flux_r.to_numpy(float), d <= rules.dlr_max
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
    if rules.dlr_light and str(c.catalog.iloc[0]) == "LS":          # Legacy Surveys shapes only; PS1 sizes of big galaxies are too small
        near = [int(i) for i in o if d[i] <= rules.dlr_max and d[i] <= 2 * d[o[0]]]
        if len(near) > 1:
            w = [_source_light(c.iloc[i], d[i]) * _source_z_weight(c.iloc[i], z, z_err, specz, rules) for i in near]
            if np.all(np.isfinite(w)) and max(w) > 0:
                pick = near[int(np.argmax(w))]
                if pick != int(o[0]):
                    info["status"], info["d_dlr"] = "light", float(d[pick])
    r = c.iloc[pick]
    return Vote(voter, float(r.ra), float(r.dec)), info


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
    if flag == "none" and np.isfinite(r.zspec) and r.zspec > 0:
        zs, flag = r.zspec, "ok"
    if flag == "ok":
        return 1.0 if abs(zs - z) <= z_tolerance(z_err, rules) else 0.0
    if np.isfinite(r.zphot_lo) and r.zphot_hi > 0:
        return rules.zw_phot_ok if r.zphot_lo - rules.zphot_pad <= z <= r.zphot_hi + rules.zphot_pad else rules.zw_phot_no
    return rules.zw_unknown


def isophote_vote(ra, dec, big, voter="SGA", reach=1.5):
    """Vote from a catalogue of large galaxies with ellipses: columns ra, dec, a_arcsec, q, pa_deg.  Position only.

    Essential below z of about .02, where image catalogues shred a galaxy into knots.
    """
    if big is None or not len(big):
        return None
    a = big.a_arcsec.to_numpy(float, na_value=np.nan)
    big = big[_valid_positions(big) & np.isfinite(a) & (a > 0)]
    if not len(big):
        return None
    dx, dy = sky.offsets(ra, dec, big.ra.to_numpy(float), big.dec.to_numpy(float))
    q = np.where(big.q.to_numpy(float) > 0, big.q.to_numpy(float), 1.0)
    pa = np.nan_to_num(big.pa_deg.to_numpy(float))
    x = sky.ellipse_radius(dx, dy, big.a_arcsec.to_numpy(float), q, np.radians(pa))
    x = np.where(np.isfinite(x), x, np.inf)
    i = int(np.argmin(x))
    if x[i] > reach:
        return None
    r = big.iloc[i]
    return Vote(voter, float(r.ra), float(r.dec), ellipse=(float(r.a_arcsec), float(q[i]), float(pa[i])))


def redshift_vote(ra, dec, z, cat, voter="NEDLVS", max_kpc=30.0, spectroscopic=None, rules=RULES):
    """Vote for the nearest entry within max_kpc at the transient's redshift (ra, dec, z, optional z_err).

    A positional vote can survive without a spectrum. Set spectroscopic=True only for
    unflagged catalogues containing exclusively spectra. Native flags take precedence.
    A tentative or SN-derived redshift cannot select an offset host. A coincident
    catalogue position may still vote within counterpart_arcsec regardless of that value.
    """
    z = known_z(z)
    if cat is None or not len(cat) or not np.isfinite(z):
        return None
    err = pd.to_numeric(cat.z_err, errors="coerce").to_numpy(float, na_value=0.) if "z_err" in cat else np.zeros(len(cat))
    err = np.where(np.isfinite(err), err, 0.)
    s = sky.separation(ra, dec, cat.ra.to_numpy(float), cat.dec.to_numpy(float))
    lim = min(max_kpc / COSMO.kpc_per_arcsec(max(z, 1e-3)), 3600.0)
    zs = pd.to_numeric(cat.z, errors="coerce").to_numpy(float, na_value=np.nan)
    ok = (zs > Z_MIN) & (np.abs(zs - z) <= np.maximum(0.01, 3 * err))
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
    sc = _Scene(ra, dec, known_z(z), z_tolerance(z_err, rules), candidates, specz, rules)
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

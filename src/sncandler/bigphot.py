"""Large nearby galaxies measured on images, ultraviolet to infrared, returned as the hostsed.Photometry that hostsed.fit,
hostsed.check_bands and hostsed.sfr_uv_ir take unchanged; plus a distance for galaxies whose redshift is not one.

Why: for a galaxy arcminutes across, the catalogue route (hostsed.assemble) fails without warning.  The Legacy Surveys
catalogue (Tractor) shreds the disc into knots and the nearest knot is measured; GALEX MAG_AUTO is a fragment.  M101 came
out at log M* 4.9, NGC 1316 at 10.2 with log SFR +2.3, NGC 5584 at 8.8.  These are the hosts of the best-studied SNe.

What assemble(ra, dec, z) does
1. galaxy(): the catalogued galaxy whose D25 ellipse holds the position (smallest elliptical distance in units of its own
   radius; an entry 4x smaller than a galaxy that holds it is taken as a knot of that galaxy): SGA-2020 (NOIRLab Data Lab)
   and the SGA-2020 parent list (HyperLEDA sizes, Legacy Surveys viewer), else HyperLEDA (VizieR) and S4G (IRSA).
   a25 = D25 / 2 (B = 25 mag/arcsec^2).  Refused above MAX_A25 (M31, M33, the Magellanic Clouds).
2. Images on one tangent plane per layer, half-width HALF_WIDTH x a25, at most MAX_PIXELS across (coarser pixels for
   bigger galaxies): g r (i) z from the Legacy Surveys viewer, ls-dr10 (DECam) or ls-dr9-north (BASS g r; MzLS z is not
   used for large galaxies, see lessons); W1 W2 unwise-neo7, W3 W4 unwise-w3w4; FUV NUV from the viewer's galex layer, or,
   for a25 >= GALEX_TILE_A25, from the deepest GALEX tile at MAST as int = cnt / rrhr (not background-subtracted).
3. Masks: Gaia stars (ESA archive, else VizieR) with a magnitude- and band-dependent radius that never reaches the nucleus;
   inside the galaxy only sources with a significant parallax or proper motion (S/N > STAR_SNR), so its own HII regions,
   clusters and nucleus stay; other catalogued galaxies (D25 ellipse x 1.2; not knots of the target, not a galaxy that holds
   the target).  A masked or uncovered pixel takes the value of the pixel point-symmetric through the centre if that one is
   good, else the mean of its elliptical ring (a median sits below the mean light).
4. Sky: an elliptical annulus outside the aperture, 16 sectors. Fit a plane to the retained sector means at their actual
   pixel centroids and subtract it before filling holes. With symmetric coverage its central level is their mean. Its
   error (scatter of the sector means about a plane, which cancels in a symmetric aperture, plus half the inner-outer
   difference) enters the total as area x error.  Photon-counting images (short GALEX tiles: most pixels 0) use means.
5. One aperture for all bands (matched-aperture colours): semi-major axis APERTURE x a25, enlarged to 1.2 x the largest
   radius at which any band still shows the galaxy, at most MAX_APERTURE x a25.  Each band's flux in that ellipse is its
   total; half the rise of the curve of growth between 0.8 and 1.0 of the aperture (beyond its noise) is added to the error.
6. Half-light semi-major axes (g, r, z, W1) from the curves of growth, with errors from the total's error.
Totals are in microJy (AB) per hostsed.Measurement; Milky Way dust and floors are applied once, in hostsed.combine.
Failed bands are filled from z0MGS integrated fluxes (UV and WISE only, source 'z0MGS_DR1') where fallback=True; without
any optical image 2MASS J H Ks totals are fitted instead.

Sky convention (measured, validate_bigphot.py inject): sector means use all unmasked annulus pixels, so faint
stars and background galaxies cancel between aperture and annulus.  The usual source-clipped sky leaves them in the
total: SYNTHETIC discs added to real empty fields come out 8 % (W1), 5 % (r) and 17 % (NUV) too bright that way, ours
within 2 %.  Published atlases (z0MGS, DustPedia, the GALEX atlas) are therefore brighter than ours by 0.03-0.1 mag in W1
and UV, more so for faint galaxies in big apertures.

Units and conventions
- Viewer cutouts keep surface brightness per NATIVE pixel when resampled: flux = sum x (pixscale / native)^2.  Checked on
  NGC 5584 (r, 480" field): 0.262 -> 0.524, 1.048, 2.0, 4.0"/pix give 1.0007, 1.004, 1.005, 0.998 of the native sum; GALEX
  1.5 -> 3"/pix 1.004.  Coarse cutouts come without inverse variance: zero pixels are "no data"; noise is measured.
- unWISE images are Vega nanomaggies: AB = Vega + 2.699, 3.339, 5.174, 6.620 (W1-W4; W1 and W2 checked on isolated stars
  against Tractor forced photometry: 2.689, 3.30, aperture loss included).  GALEX images are counts/s: AB zero points
  18.82 (FUV), 20.08 (NUV).  Legacy Surveys images are AB nanomaggies.
- Position angles north through east; a, R semi-major axes in arcsec; q = b/a.
- PSF: no matching is done.  Apertures here are >= 30" in radius; a point source loses < 2 % beyond 5 FWHM in every band
  except W4 (FWHM 12": loses ~5-10 % inside 40") and W3 (wide wings: six isolated stars read 0.05-0.14 mag fainter than AllWISE
  inside 60", 0.01 at the median inside 100").  Matched colours of galaxies with a25 < 15" carry this, in W3 with an aperture below 100"
  (flag 'psf_aperture').  Half-light radii below 2 FWHM are flagged (W1 FWHM 6.1": below 12").

Lessons (tests/validate_bigphot.py; numbers there)
- GALEX pipeline background maps (-intbgsub, the viewer's galex layer) absorb the diffuse UV of large galaxies: M101 NUV
  came out 0.5 mag faint; the background map under its disc was 15 x the sky.  Tiles' cnt / rrhr with our own sky fix it.
- Short GALEX tiles are photon counting: most pixels are 0, a median sky is 0 and a zero is not "no data".
- The viewer answers parallel clients with HTTP 429: waited for and asked again (_patient), never reported as no data.
- Northern MzLS z mosaics lose the smooth light of big galaxies: M101 r - z = -1.5 inside 0.5 a25 (a disc is +0.3 to +0.5).
  MzLS z is measured and reported, never fitted, for a25 >= LARGE_A25 (status 'rejected').
- The unWISE W3 and W4 coadds have a median background subtracted from every frame, taken in boxes of 101 native pixels (Lang
  2014): 278" in W3, 556" in W4.  It takes the light of large galaxies.  Against z0MGS, whose coadds of the same frames skip the filter
  (27 and 20 REAL galaxies), W3 is 0.06 mag faint for a25 < 45", 0.14 at 80-139" and 0.3-1.4 beyond; W4 0.01-0.05 below 160",
  0.12-0.15 at 330-360" and 0.8 for M101.  So W3 from a25 139" and W4 from 278" (half a box, FILTER_A25) are measured, not used;
  z0MGS fills them where it can.
- Distances: below z ~ 0.01 a redshift is not a distance (peculiar velocities of 300 km/s); distance() returns a
  redshift-independent distance where a public compilation has one.  assemble() takes the heliocentric redshift and moves it to
  the CMB frame for the flow distance.  hostsed.fit takes z_cmb: pass z_cmb_for_distance(D_L, z_hel), and widen the mass with
  fit(): 2 log10 D enters log M and log SFR.
"""
from __future__ import annotations

import io
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import frames, hostsed, query, sky
from . import _astrometry
from ._arrays import floats

VIEWER = "https://www.legacysurvey.org/viewer/fits-cutout"
NATIVE = {"ls-dr10": 0.262, "ls-dr9-north": 0.262, "unwise-neo7": 2.75, "unwise-w3w4": 2.75, "galex": 1.5}
# band key: (layer, viewer band letter, AB offset (m_AB - m_native), native unit -> nanomaggies, PSF FWHM arcsec)
GALEX_NMGY = {"f": 10 ** (0.4 * (22.5 - 18.82)), "n": 10 ** (0.4 * (22.5 - 20.08))}
BANDS = {"FUV": ("galex", "f", 0.0, GALEX_NMGY["f"], 4.3), "NUV": ("galex", "n", 0.0, GALEX_NMGY["n"], 5.3),
         "g": ("ls", "g", 0.0, 1.0, 1.3), "r": ("ls", "r", 0.0, 1.0, 1.2), "i": ("ls", "i", 0.0, 1.0, 1.1), "z": ("ls", "z", 0.0, 1.0, 1.1),
         "W1": ("unwise-neo7", "1", 2.699, 1.0, 6.1), "W2": ("unwise-neo7", "2", 3.339, 1.0, 6.4),
         "W3": ("unwise-w3w4", "3", 5.174, 1.0, 6.5), "W4": ("unwise-w3w4", "4", 6.620, 1.0, 12.0)}
HOSTSED = {"FUV": "galex_fuv", "NUV": "galex_nuv", "W1": "wise_w1", "W2": "wise_w2", "W3": "wise_w3", "W4": "wise_w4"}
SOUTH = {"g": "decam_g", "r": "decam_r", "i": "decam_i", "z": "decam_z"}
NORTH = {"g": "bass_g", "r": "bass_r", "z": "mzls_z"}

LARGE_A25 = 20.0          # arcsec: from D25 / 2 = 20" on, catalogue totals fail often (> 0.3 mag in 14 % at 20-30", 3 % at 10-20"): images
LARGE_Z_MAX = 0.05        # the size lookup is skipped above this redshift (no catalogued galaxy there is that large)
MAX_A25 = 1200.0          # arcsec: larger galaxies (M31, M33, the Magellanic Clouds) are refused: no sky inside a reasonable image
HALF_WIDTH = 3.5          # image half-width in units of a25 (at least a25 + 60")
APERTURE = 1.5            # smallest aperture semi-major axis in units of a25
MAX_APERTURE = 2.0        # largest aperture semi-major axis in units of a25
SKY_IN = 2.3              # sky annulus inner semi-major axis in units of a25 (outer: the image edge)
MAX_PIXSCALE = {"unwise-w3w4": 5.5}       # the viewer serves zeros beyond this (checked on M101)
MAX_PIXELS = 600
FILTER_A25 = {"W3": 139.0, "W4": 278.0}   # arcsec: from this D25 / 2 on (half a box of the coadds' background filter) the band is not used
BLEED_G = 11.0            # Gaia G: brighter stars also get a cross (3 x their radius long) for bleed trails and spikes
STAR_SNR = 4.0            # parallax or proper-motion S/N above which a Gaia source on the galaxy is a foreground star
CORE_A25 = 0.05           # stars closer to the centre than this many a25 are not masked, a mask would take the nucleus (flag star_on_nucleus)
GROW = 2.5                # catalogued size too small (the light still rises at the largest aperture): a25 x GROW, at most twice
MIN_A25 = 10.0            # arcsec: images are not worth it below this (the catalogue route is fine)
KNOT_RATIO = 0.25         # a catalogued entry inside a galaxy and smaller than this fraction of it is a piece of it (HII region, knot)


def flag(code, text, level="note"):
    return dict(code=code, text=text, level=level)


# ------------------------------------------------------------------ which galaxy, how big
SGA_COLS = ("galaxy, pgc, ra, dec, d25_leda, ba_leda, pa_leda, ba, pa, d26, sma_sb26, r_sma50, g_sma50, z_sma50, g_cog_params_mtot, "
            "r_cog_params_mtot, z_cog_params_mtot, z_leda, morphtype, group_name, group_mult, ellipsebit")


def sga2020(ra, dec, radius=1800.0):
    """SGA-2020 ellipse table (Moustakas+23, NOIRLab Data Lab sga2020.ellipse) within radius arcsec: D25 (HyperLEDA),
    moments' b/a and PA, r-band 26 mag/arcsec^2 radius, half-light semi-major axes and curve-of-growth totals (g r z, AB,
    not dereddened).  Covers the Legacy Surveys DR9 footprint only."""
    t = query.tap("noirlab", f"SELECT {SGA_COLS} FROM sga2020.ellipse WHERE {query._where(ra, dec, radius)}", "galaxy")
    return query._cone(t, ra, dec, radius) if len(t) else t


def sga_parent(ra, dec, radius=1800.0):
    """HyperLEDA-based parent list of SGA-2020 as the Legacy Surveys viewer serves it (all sky): name, pgc, ra, dec,
    a25 (D25 / 2, arcsec), q, pa_deg, group.  Independent of VizieR."""
    import json
    a, b, c, d = query._box(ra, dec, radius)
    raw = query.fetch("https://www.legacysurvey.org/viewer/sga2020-parent/1/cat.json", {"ralo": f"{a:.5f}", "rahi": f"{b:.5f}", "declo": f"{c:.5f}", "dechi": f"{d:.5f}"},
                      lambda x: "" if x[:6] == b'{"rd":' else "not the SGA overlay: " + x[:80].decode("utf-8", "replace"), suffix="json", timeout=90)
    j = json.loads(raw)
    if not j.get("rd"):
        return pd.DataFrame(columns=["name", "pgc", "ra", "dec", "a25", "q", "pa_deg", "group", "sep"])
    rd = np.asarray(j["rd"], float)
    t = pd.DataFrame({"name": j["name"], "pgc": pd.to_numeric(pd.Series(j.get("pgc", [np.nan] * len(rd))), errors="coerce"), "ra": rd[:, 0], "dec": rd[:, 1],
                      "a25": np.asarray(j["radiusArcsec"], float), "q": np.asarray(j["abRatio"], float), "pa_deg": np.asarray(j["posAngle"], float),
                      "group": j.get("groupname", [""] * len(rd))})
    return query._cone(t, ra, dec, radius)


def s4g(ra, dec, radius=1800.0):
    """S4G catalogue (Sheth+10, IRSA s4gcat) within radius: HyperLEDA D25, axis ratio, PA, IRAC 3.6/4.5 micron asymptotic AB
    magnitudes, log stellar mass, mean redshift-independent distance (Mpc).  2,352 galaxies within 40 Mpc."""
    q = (f"SELECT object, ra, dec, logd25, logr25, pa, mag1, emag1, mag2, emag2, mstar, dmean, dstd, dmed, t, type, v, sma1_25p5 FROM s4gcat "
         f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {query._ra(ra)}, {dec:.6f}, {radius / 3600:.6f})) = 1")
    t = query.tap("https://irsa.ipac.caltech.edu/TAP/sync", q, "object")
    return query._cone(t, ra, dec, radius) if len(t) else t


def z0mgs(ra, dec, radius=60.0):
    """z0MGS DR1 index (Leroy+19, IRSA z0mgsdr1index) within radius: GALEX and WISE integrated fluxes (Jy; UV corrected for
    Milky Way dust by afuv / anuv), adopted distance (Mpc) and its error (dex), W1 mass-to-light, log M* and log SFR
    (Chabrier/Kroupa-like calibrations of Leroy+19).  Galaxies within ~50 Mpc."""
    cols = ("pgc_name, pgc, ra, dec, afuv, anuv, " + ", ".join(f"flux_{b}, std_flux_{b}, rms_flux_{b}" for b in ("fuv", "nuv", "wise1", "wise2", "wise3", "wise4"))
            + ", dist_mpc, e_dist_dex, mtol, method_mtol, logmass, e_logmass, logsfr, e_logsfr, method_sfr, galaxy_overlap_flag, "
            "star_flag_fuv, star_flag_nuv, star_flag_wise1")
    q = f"SELECT {cols} FROM z0mgsdr1index WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {query._ra(ra)}, {dec:.6f}, {radius / 3600:.6f})) = 1"
    t = query.tap("https://irsa.ipac.caltech.edu/TAP/sync", q, "pgc_name")
    return query._cone(t, ra, dec, radius) if len(t) else t


def candidates(ra, dec, radius=1800.0, deep=False):
    """Catalogued galaxies around a position with D25 ellipses: name, pgc, ra, dec, a25 (arcsec), q, pa_deg, source, and SGA
    extras (a26, r50_r, mtot_r) where known.  SGA-2020 (Data Lab) first, then SGA's HyperLEDA parent list (viewer, all sky);
    HyperLEDA through VizieR and S4G (IRSA) when those two fail or deep=True (the SGA parent list leaves out some HyperLEDA
    galaxies, e.g. edge-on or low-surface-brightness dwarfs such as MCG 2-32-63 and UGCA 292).
    attrs['down'] lists catalogues that failed.  SourceDown only if every catalogue failed."""
    parts, down = [], []
    try:
        t = sga2020(ra, dec, radius)
        if len(t):
            d25 = pd.to_numeric(t.d25_leda, errors="coerce") * 30.0
            ba, pa = (pd.to_numeric(t[k], errors="coerce") for k in ("ba", "pa"))
            measured = (ba > 0) & (ba <= 1)
            ba = ba.where(measured, pd.to_numeric(t.ba_leda, errors="coerce"))
            pa = pa.where(measured & np.isfinite(pa) & ~pa.isin([-99., -999.]), pd.to_numeric(t.pa_leda, errors="coerce"))
            parts.append(pd.DataFrame({"name": t.galaxy.astype(str), "pgc": pd.to_numeric(t.pgc, errors="coerce"), "ra": t.ra.astype(float),
                                       "dec": t.dec.astype(float), "a25": d25, "q": ba,
                                       "pa_deg": pa, "source": "SGA-2020",
                                       "a26": pd.to_numeric(t.d26, errors="coerce") * 30.0, "r50_r": pd.to_numeric(t.r_sma50, errors="coerce"),
                                       "mtot_r": pd.to_numeric(t.r_cog_params_mtot, errors="coerce"), "group": t.group_name.astype(str)}))
    except query.SourceDown as e:
        down.append(f"SGA-2020: {e}")
    try:
        t = sga_parent(ra, dec, radius)
        if len(t):
            parts.append(t.drop(columns=["sep"]).assign(source="HyperLEDA (SGA parent list)"))
    except query.SourceDown as e:
        down.append(f"SGA parent list: {e}")
    if deep or len(down) == 2 or not parts:          # both fast sources failed or found nothing: ask VizieR (HyperLEDA) and IRSA (S4G)
        try:
            h = query.nearby_galaxies(ra, dec, radius)
            if len(h):
                parts.append(pd.DataFrame({"name": h.name.astype(str), "pgc": h.pgc, "ra": h.ra, "dec": h.dec, "a25": h.a_arcsec, "q": h.q,
                                           "pa_deg": h.pa_deg, "source": "HyperLEDA"}))
        except query.SourceDown as e:
            down.append(f"HyperLEDA: {e}")
        try:
            s4 = s4g(ra, dec, radius)
            if len(s4):
                parts.append(pd.DataFrame({"name": s4.object.astype(str), "pgc": np.nan, "ra": s4.ra.astype(float), "dec": s4.dec.astype(float),
                                           "a25": 3.0 * 10. ** pd.to_numeric(s4.logd25, errors="coerce"),
                                           "q": 10. ** -pd.to_numeric(s4.logr25, errors="coerce").clip(lower=0.).fillna(0.0),
                                           "pa_deg": pd.to_numeric(s4.pa, errors="coerce"), "source": "S4G"}))
        except query.SourceDown as e:
            down.append(f"S4G: {e}")
    if not parts:
        if len(down) >= 4:
            raise query.SourceDown(" | ".join(down))
        out = pd.DataFrame(columns=["name", "pgc", "ra", "dec", "a25", "q", "pa_deg", "source"])
        out.attrs["down"] = down
        return out
    c = pd.concat(parts, ignore_index=True)
    c = c[np.isfinite(c.a25) & (c.a25 > 0)].copy()
    c["q"] = c.q.where((c.q > 0) & (c.q <= 1.))
    c["pa_deg"] = c.pa_deg.mask(c.pa_deg.isin([-99., -999.]))
    keep = []                           # one row per galaxy: the first catalogue (SGA, HyperLEDA, S4G) wins within 0.1 a25
    for i, r in c.iterrows():
        if not any(sky.separation(r.ra, r.dec, c.ra[k], c.dec[k]) < max(3.0, 0.1 * min(r.a25, c.a25[k])) for k in keep):
            keep.append(i)
    out = query._cone(c.loc[keep], ra, dec, radius)
    out.attrs["down"] = down
    return out


def _holds(c, ra, dec):
    """True if some candidate's D25 ellipse holds (ra, dec)."""
    if not len(c):
        return False
    dx, dy = sky.offsets(ra, dec, c.ra.to_numpy(float), c.dec.to_numpy(float))
    u = sky.ellipse_radius(dx, dy, c.a25.to_numpy(float), c.q.fillna(1.0).clip(0.1, 1.0).to_numpy(float), np.radians(c.pa_deg.fillna(0.0).to_numpy(float)))
    return bool(np.any(u <= 1.0))


def galaxy(ra, dec, cands=None, radius=1800.0, deep=True):
    """The catalogued galaxy whose D25 ellipse holds (ra, dec): smallest elliptical distance u (in units of its own a25) among
    u <= 1.  Returns a dict (name, pgc, ra, dec, a25, q, pa_deg, source, u, a26, r50_r, mtot_r, parent: a larger galaxy whose
    ellipse also holds this one, others: DataFrame of the rest) or None when no catalogued galaxy holds the position.
    deep=True asks HyperLEDA (VizieR) and S4G too when the SGA lists hold nothing (slower; a routing check can skip it)."""
    c = candidates(ra, dec, radius) if cands is None else cands
    if cands is None and deep and not _holds(c, ra, dec):
        try:
            c = candidates(ra, dec, radius, deep=True)          # not in the SGA lists: HyperLEDA itself and S4G
        except query.SourceDown:
            pass
    if not len(c):
        return None
    q = c.q.fillna(1.0).clip(0.1, 1.0).to_numpy(float)
    pa = np.radians(c.pa_deg.fillna(0.0).to_numpy(float))
    dx, dy = sky.offsets(ra, dec, c.ra.to_numpy(float), c.dec.to_numpy(float))
    u = sky.ellipse_radius(dx, dy, c.a25.to_numpy(float), q, pa)
    inside = np.flatnonzero(u <= 1.0)
    if not len(inside):
        return None
    k = inside[np.argmin(u[inside])]
    a = c.a25.to_numpy(float)
    bigger = [j for j in inside if a[j] > a[k] / KNOT_RATIO]
    if bigger:              # the smallest-u entry is a knot / HII region catalogued inside a galaxy >= 4x larger: take that galaxy
        dxk, dyk = sky.offsets(float(c.ra.iloc[k]), float(c.dec.iloc[k]), c.ra.to_numpy(float)[bigger], c.dec.to_numpy(float)[bigger])
        uk = sky.ellipse_radius(dxk, dyk, a[bigger], q[bigger], pa[bigger])
        hold = [j for j, x in zip(bigger, uk) if x <= 1.0]
        if hold:
            k = hold[int(np.argmax(a[hold]))]
    g = {key: (c[key].iloc[k] if key in c else np.nan) for key in ("name", "pgc", "ra", "dec", "a25", "q", "pa_deg", "source", "a26", "r50_r", "mtot_r", "group")}
    g.update(q=float(q[k]), pa_deg=float(np.degrees(pa[k])), u=float(u[k]), down=list(c.attrs.get("down", [])))
    others = c.drop(index=c.index[k])
    dxo, dyo = sky.offsets(float(g["ra"]), float(g["dec"]), others.ra.to_numpy(float), others.dec.to_numpy(float))
    uo = sky.ellipse_radius(dxo, dyo, others.a25.to_numpy(float), others.q.fillna(1.0).clip(0.1, 1).to_numpy(float), np.radians(others.pa_deg.fillna(0).to_numpy(float)))
    par = others[(uo <= 1.0) & (others.a25.to_numpy(float) > 1.5 * float(g["a25"]))].sort_values("a25", ascending=False)
    g["parent"] = None if not len(par) else dict(name=str(par.name.iloc[0]), ra=float(par.ra.iloc[0]), dec=float(par.dec.iloc[0]), a25=float(par.a25.iloc[0]),
                                                 q=float(np.clip(par.q.fillna(1.0).iloc[0], 0.1, 1)), pa_deg=float(par.pa_deg.fillna(0.0).iloc[0]))
    g["others"] = others
    return g


def is_large(g, threshold=LARGE_A25):
    """True when a galaxy is big enough that catalogue totals fail (a25 >= threshold arcsec)."""
    return g is not None and np.isfinite(float(g["a25"])) and float(g["a25"]) >= threshold


# ------------------------------------------------------------------ distances
CF4_FILE = Path(__file__).parent / "data" / "cf4_distances.csv.gz"


@lru_cache(maxsize=1)
def _cf4_table():
    t = pd.read_csv(CF4_FILE)
    from scipy.spatial import cKDTree
    return t, cKDTree(sky.unit_vectors(t.ra.to_numpy(float), t.dec.to_numpy(float)))


def cf4(ra, dec, radius=30.0, pgc=None):
    """Cosmicflows-4 distance (Tully+23, VizieR J/ApJ/944/94, shipped as data/cf4_distances.csv.gz: 55,877 galaxies) of the
    galaxy with this PGC number, or the nearest within radius arcsec if no positive PGC number was given:
    dict(mu, mu_err, kind, note) or None.
    Choice: the galaxy's own modulus when its error is <= 0.15 mag (Cepheid, TRGB, SBF, maser present), else its group's
    mean modulus when the group has more members and a smaller error, else the galaxy's own (Tully-Fisher / FP)."""
    t, tree = _cf4_table()
    k = None
    pgc = pd.to_numeric(pgc, errors="coerce")
    if np.isfinite(pgc) and pgc > 0:
        hit = np.flatnonzero(t.pgc.to_numpy() == pgc)
        k = int(hit[0]) if len(hit) else None
    else:
        d, i = tree.query(sky.unit_vectors(ra, dec)[0], distance_upper_bound=sky.chord(radius))
        k = int(i) if np.isfinite(d) else None
    if k is None:
        return None
    r = t.iloc[k]
    if np.isfinite(r.e_dm_ladder) and r.e_dm_ladder <= 0.15:
        return dict(mu=float(r.dm_ladder), mu_err=float(r.e_dm_ladder), kind="ladder", note=f"PGC {int(r.pgc)}, {r.ladder}")
    if r.e_dm <= 0.15:
        return dict(mu=float(r.dm), mu_err=float(r.e_dm), kind="combined", note=f"PGC {int(r.pgc)}, all methods")
    # Some CF4 groups have (0, 0) instead of a modulus and error. They are not at 10 pc.
    if r.n_group > 1 and r.dm_group > 0 and 0 < r.e_dm_group < r.e_dm:
        return dict(mu=float(r.dm_group), mu_err=float(r.e_dm_group), kind="group", note=f"PGC {int(r.pgc)} in group {int(r.gpgc)} ({int(r.n_group)} members)")
    if np.isfinite(r.dm_ladder):
        return dict(mu=float(r.dm), mu_err=float(r.e_dm), kind="combined", note=f"PGC {int(r.pgc)}, all methods including {r.ladder}")
    return dict(mu=float(r.dm), mu_err=float(r.e_dm), kind="tf_fp", note=f"PGC {int(r.pgc)}, Tully-Fisher / fundamental plane")


def _match_pgc(t, pgc):
    """Keep the requested galaxy in a distance-sorted cone when its identifier is known."""
    pgc = pd.to_numeric(pgc, errors="coerce")
    if np.isfinite(pgc) and pgc > 0:
        return t[pd.to_numeric(t.pgc, errors="coerce") == pgc] if "pgc" in t else t.iloc[:0]
    return t


FLOW_Z = 0.01             # from this redshift on, the Hubble flow is a better distance than Tully-Fisher / group / compiled ones (only a ladder distance replaces it)


def distance(ra, dec, z=None, *, pgc=None, sources=("cf4", "z0mgs", "s4g"), match_arcsec=30.0, sigma_v=300.0, h0=70.0, flow_z=FLOW_Z, z_hel=None):
    """A distance for a nearby galaxy: dict(mpc, err_mpc, mu, mu_err, source, kind, note).

    z is the redshift in the CMB frame, frames.zcmb(z_hel, ra, dec): with the heliocentric one a flow distance is up to 12 % off
    at z 0.01 and 4 % at 0.03, with the sign of the CMB dipole at that place (0.11 and 0.04 dex in log M).  z_hel only sets the
    (1 + z_hel) of D_L (default z).

    At z >= flow_z only a 'ladder' distance (Cepheid, TRGB, SBF, maser: Cosmicflows-4) replaces the redshift: other catalogue
    distances there are less exact than the flow (Tully-Fisher 0.4 mag; 300 km/s is 0.2 mag at z 0.01, 0.09 at 0.025) and sit
    on the compilation's own scale (Cosmicflows-4: H0 about 75), which would shift those hosts' masses against a sample
    measured at redshift distances (0.055 dex for H0 70).  flow_z=None keeps the catalogue order at every redshift.

    Order: Cosmicflows-4 (cf4(): the galaxy's ladder distance, else its group's, else its Tully-Fisher / fundamental-plane
    distance; offline), the distance adopted by z0MGS (Leroy+19: EDD / Cosmicflows where available, else flow,
    assume 0.1 dex if the distance error is missing or invalid), the mean
    redshift-independent distance of S4G (NED-D), else the Hubble flow at z (H0 = h0, flat LCDM Om 0.3) with sigma_v km/s
    of peculiar velocity (c z_cmb - 75 D of Cosmicflows-4 ladder distances, one per group: 1.48 MAD 430 km/s within 5 Mpc, 320-350 at
    5-20, 250-270 at 20-60, where heliocentric redshifts give 400).  kind: 'ladder', 'combined' (CF4 all methods),
    'group', 'tf_fp', 'ladder_or_flow' (z0MGS), 'hubble'.  Without z > 0 and without a catalogue distance: None.  A ladder distance does not depend on H0; a Hubble-flow one does (keep h0 equal to the sample's)."""
    notes = []
    far = flow_z is not None and z is not None and np.isfinite(z) and z >= flow_z
    if "cf4" in sources:
        try:
            c = cf4(ra, dec, match_arcsec, pgc)
        except FileNotFoundError:            # package installed without its data files (pyproject package-data)
            c = None
            notes.append("the Cosmicflows-4 table is not installed with this copy of sncandler")
        if c is not None and not (far and c["kind"] != "ladder"):
            return _dist(c["mu"], c["mu_err"], "Cosmicflows-4 (Tully+23), " + c["note"], c["kind"], "")
        if c is not None:
            notes.append(f"Cosmicflows-4 has mu = {c['mu']:.2f} +- {c['mu_err']:.2f} ({c['kind']}); the redshift is used at z >= {flow_z:g}")
    if far:
        sources = ()
    if "z0mgs" in sources:
        try:
            t = _match_pgc(z0mgs(ra, dec, match_arcsec), pgc)
            if len(t) and pd.notna(t.dist_mpc.iloc[0]) and 0 < float(t.dist_mpc.iloc[0]) < np.inf:
                d, e = float(t.dist_mpc.iloc[0]), pd.to_numeric(t.iloc[0].get("e_dist_dex"), errors="coerce")
                if not 0 < e < np.inf:
                    e = 0.1
                    notes.append("z0MGS distance uncertainty missing or invalid, assumed 0.1 dex")
                return _dist(5 * np.log10(d) + 25, 5 * e, f"z0MGS adopted distance (Leroy+19), {t.pgc_name.iloc[0]}", "ladder_or_flow", "; ".join(notes))
        except query.SourceDown as e:
            notes.append(f"z0MGS not reachable ({str(e)[:80]})")
    if "s4g" in sources:
        try:
            t = s4g(ra, dec, match_arcsec)
            if len(t) and pd.notna(t.dmean.iloc[0]) and 0 < float(t.dmean.iloc[0]) < np.inf:
                d = float(t.dmean.iloc[0])
                sd = float(t.dstd.iloc[0]) if pd.notna(t.dstd.iloc[0]) and 0 < float(t.dstd.iloc[0]) < np.inf else 0.2 * d
                return _dist(5 * np.log10(d) + 25, 5 / np.log(10) * max(sd, 0.1 * d) / d, f"S4G mean redshift-independent distance, {t.object.iloc[0]}", "ladder", "; ".join(notes))
        except query.SourceDown as e:
            notes.append(f"S4G not reachable ({str(e)[:80]})")
    if z is None or not np.isfinite(z) or z <= 0:
        return None
    if not (0 <= sigma_v < np.inf and 0 < h0 < np.inf):
        raise ValueError("flow distance requires finite sigma_v >= 0 and H0 > 0")
    cos = sky.COSMO if h0 == 70.0 else sky.Cosmology(H0=h0)
    zh = z if z_hel is None else z_hel
    d = float(cos.luminosity_mpc(z, zh))
    ez = sigma_v / sky.C_KMS
    lo, hi = float(cos.luminosity_mpc(max(z - ez, min(z, 1e-5)), zh)), float(cos.luminosity_mpc(z + ez, zh))
    if not (0 < lo <= d <= hi < np.inf):
        raise ValueError("flow distance or its uncertainty lies outside the cosmology grid")
    out = _dist(5 * np.log10(d) + 25, 2.5 * np.log10(hi / lo), f"Hubble flow at z_cmb = {z:.5f}, H0 {h0:g}, {sigma_v:g} km/s peculiar velocity", "hubble", "; ".join(notes))
    return dict(out, z_cmb=float(z), h0=float(h0))


def _dist(mu, emu, source, kind, note):
    mpc = 10 ** ((mu - 25) / 5)
    return dict(mpc=float(mpc), err_mpc=float(mpc * np.log(10) / 5 * emu), mu=float(mu), mu_err=float(emu), source=source, kind=kind, note=note)


def z_cmb_for_distance(d_l_mpc, z_hel):
    """The z_cmb at which hostsed.fit's cosmology (sky.COSMO) gives luminosity distance d_l_mpc with this z_hel:
    (1 + z_hel) D_M(z_cmb) = D_L. This equivalent redshift need not be the measured one.
    To fit at a measured distance use hostsed.fit(phot, z_hel, dl_mpc=D)."""
    if not (-1 < float(z_hel) < np.inf and 0 < float(d_l_mpc) <= (1 + float(z_hel)) * sky.COSMO._dm[-1]):
        raise ValueError("expected a positive luminosity distance in Mpc within the cosmology grid")
    dm = float(d_l_mpc) / (1 + float(z_hel))
    return float(np.interp(dm, sky.COSMO._dm, sky.COSMO._z))


def fit(phot, z_hel, dist=None, **kw):
    """hostsed.fit at a measured distance, with the distance error put into the mass and SFR: dist is a distance() dict (or None:
    the Hubble flow at z_hel moved to the CMB frame, with its error; for a bare table without a position hostsed.fit at z_hel).
    log M, log M formed, log SFR and log dust luminosity are widened in quadrature by 0.4 mu_err (dex, = 2 sigma(log10 D)): the
    percentiles, the intervals with systematics (<key>_p16_tot ...) and, with return_draws, the draws.  sSFR, ages and dust do not
    depend on the distance.  A mass whose 68 % interval passes 0.5 dex this way is graded 'weak'.  Adds dist_* keys, z_cmb_equiv
    and the unwidened percentiles as <key>_nodist (for comparisons made at one common distance). A non-flow
    distance also allows a nearby blueshift. In the draws dl_mpc includes the common distance uncertainty.
    logm_nodist retains each draw at the nominal distance for hostsed.mass_at_distance.
    For thresholds=(10.,), integrate the distance error analytically over the stellar mass
    posterior. threshold_method="grid" integrates over fitted templates before sampling.
    p_logm_above_nodist keeps the result at the nominal distance, and likewise
    p_logm_above_sys_nodist for the optional Gaussian systematic sensitivity check.
    With grid_quantiles=(.16, .5, .84), logm_grid_quantiles_nodist is the nominal
    statistical result and logm_grid_quantiles includes the distance scatter by
    convolution, including any shift of the median."""
    from ._redshifts import Z_MAX, Z_MIN
    z_hel = floats(z_hel).item()
    if not Z_MIN < z_hel < Z_MAX:
        return hostsed.fit(phot, z_hel, **kw)           # normal no_redshift result, even with a known distance
    saved = (phot.host or {}).get("distance") if isinstance(phot, hostsed.Photometry) and dist is None else None
    if dist is None:
        zc, known = hostsed._z_cmb(phot, z_hel)
        dist = distance(phot.host["ra"], phot.host["dec"], zc, sources=(), z_hel=z_hel) if known else None
        if dist is None:
            return hostsed.fit(phot, z_hel, **kw)
    zc = z_cmb_for_distance(dist["mpc"], z_hel)
    s = 0.4 * float(dist["mu_err"])
    if not 0 <= s < np.inf:
        raise ValueError("distance mu_err must be finite and non-negative")
    return_draws = kw.get("return_draws", False)
    from . import _massgrid
    cuts = hostsed._thresholds(kw.get("thresholds", ()))
    if "thresholds" in kw:
        kw["thresholds"] = cuts
    integrated = _massgrid.request(kw.get("threshold_method", "draws"), cuts, kw.pop("grid_quantiles", ()))
    if integrated is not None:
        kw["threshold_method"] = integrated
    if cuts:
        kw["return_draws"] = True
    out = (hostsed.fit(phot, z_hel, zc, **kw) if dist.get("kind") == "hubble"
           else hostsed.fit(phot, z_hel, dl_mpc=dist["mpc"], **kw))
    res = out[0] if isinstance(out, tuple) else out
    if dist.get("kind") == "hubble":
        res.update(z_cmb=float(dist.get("z_cmb", np.nan)), distance_method="hubble", dl_mpc=float(dist["mpc"]))
    if saved and saved.get("kind") != "hubble":
        res["flags"].append(flag("unused_distance", "Using the flow distance. Pass dist=phot.host['distance'] to use the assembled distance.", "check"))
    keys = ("logm", "logm_formed", "log_sfr", "log_ldust")
    for k in keys:
        if f"{k}_p50" in res:
            m = res[f"{k}_p50"]
            for p, n, sg in (("p16", 1, -1), ("p84", 1, 1), ("p2.5", 2, -1), ("p97.5", 2, 1)):
                for q in (f"{k}_{p}", f"{k}_{p}_tot"):
                    if q in res:
                        res[f"{q}_nodist"] = res[q]          # photometry and model only: for comparisons at one distance
                        res[q] = m + sg * np.hypot(res[q] - m, n * s)
    if res["grade"]["logm"] == "ok" and res["logm_p84"] - res["logm_p16"] > hostsed.WEAK_MASS_DEX:
        res["grade"]["logm"] = res["grade_logm"] = "weak"
    if integrated is not None and "logm_grid_quantiles" in res:
        for key in ("logm_grid_quantiles", "logm_grid_ambiguous"):
            res[key + "_nodist"] = res[key].copy()
        if s:
            res.update(integrated.quantiles(res, distance_sd=s))
    if isinstance(out, tuple) and cuts:
        for key in ("p_logm_above", "p_logm_above_sys"):
            if key in res:
                res[key + "_nodist"] = res[key]
        if integrated is not None and integrated.thresholds:
            if s:
                res.update(integrated.evaluate(res, kw["thresholds"], distance_sd=s))
        else:
            hostsed._mass_probabilities(res, kw["thresholds"], [(1., out[1].logm)], distance_sd=s)
    if isinstance(out, tuple) and return_draws:
        shift = np.random.default_rng(kw.get("seed", 0) + 1).normal(0.0, s, len(out[1]))        # one distance per draw
        out[1]["dl_mpc"] = float(dist["mpc"]) * 10.**(0.5 * shift)
        out[1]["logm_nodist"] = out[1]["logm"]
        for k in keys:
            if k in out[1]:
                out[1][k] += shift
    res.update(z_cmb_equiv=zc, dist_mpc=dist["mpc"], dist_mu_err=dist["mu_err"], dist_source=dist["source"], dist_dex_in_mass=s)
    return out if return_draws else res


# ------------------------------------------------------------------ images
def _ok_fits(b):
    return "" if b[:6] == b"SIMPLE" else "not FITS: " + b[:120].decode("utf-8", "replace")


def _patient(url, params, check, suffix, timeout, waits=(20, 60, 120)):
    """query.fetch, but an archive that answers 'too many requests' (HTTP 429; the viewer does this to parallel clients) is
    waited for and asked again (20, 60, 120 s) instead of being reported down at once.  Other failures raise SourceDown."""
    import urllib.parse
    host = urllib.parse.urlsplit(url).netloc
    for k, w in enumerate((0,) + tuple(waits)):
        if w:
            time.sleep(w)
            query._down.pop(host, None)            # the throttle is not an outage
        try:
            return query.fetch(url, params, check, suffix=suffix, timeout=timeout)
        except query.SourceDown as e:
            if "429" not in str(e) and "not asked again" not in str(e) or k == len(waits):
                raise


def _served_elsewhere(layer):
    """True if the viewer serves a small cutout of this layer at a place it certainly covers (then an error here means the
    galaxy is outside the survey, not that the viewer is down)."""
    probe = {"ls-dr10": (215.5993, -0.3877), "ls-dr9-north": (210.8023, 54.3488)}.get(layer)
    if probe is None:
        return False
    try:
        cutout(probe[0], probe[1], layer, "r", 1.0, 16)
        return True
    except query.SourceDown:
        return False


def cutout(ra, dec, layer, bands, pixscale, npix, timeout=400):
    """Viewer FITS cutout: dict(image [band, y, x] in the layer's native unit PER OUTPUT PIXEL (the per-native-pixel values
    times (pixscale / native)^2), bands, wcs, pixscale, layer).  No inverse variance at coarse scales: 0 = no data."""
    from astropy.io import fits
    p = dict(ra=query._ra(ra), dec=f"{dec:.6f}", layer=layer, pixscale=f"{pixscale:.4f}", size=int(npix), bands=bands)
    with fits.open(io.BytesIO(_patient(VIEWER, p, _ok_fits, "fits", timeout))) as h:
        img, hdr = h[0].data.astype(np.float64), h[0].header
    img = img[None] if img.ndim == 2 else img
    s2 = (pixscale / NATIVE[layer]) ** 2
    from .imphot import _wcs
    return dict(image=np.where(np.isfinite(img), img, 0.0) * s2, bands=list(str(hdr.get("BANDS", bands)).strip()), wcs=_wcs(hdr), pixscale=pixscale, layer=layer)


GALEX_TILE_A25 = 90.0     # arcsec: above this the UV comes from a GALEX tile's int = cnt / rrhr, not the viewer's background-subtracted mosaic
GALEX_FOV = 0.55          # deg: usable radius of a tile (edges are bad)


def _mast(service, params):
    if service == "Mast.Caom.Products":
        return query._mast_rows(service, params, ["productFilename"], "dataURI", timeout=90, distinct_records=True)
    return query._mast_rows(service, params, ["s_ra", "s_dec", "t_exptime"], "obsid", timeout=90)


def _galex_products(products, band):
    """Require one counts/response pair with the same band, filename stem and pipeline path."""
    tag = {"FUV": "-fd-", "NUV": "-nd-"}[band]
    groups = {}
    for row in products:
        name, uri = row["productFilename"], row["dataURI"]
        if not isinstance(name, str) or not isinstance(uri, str) or "/01-main/" not in uri or not uri.endswith("/" + name):
            continue
        for kind in ("cnt", "rrhr"):
            suffix = tag + kind + ".fits.gz"
            if name.endswith(suffix):
                groups.setdefault(uri[:-len(suffix)], {})[kind] = uri
    complete = [group for group in groups.values() if len(group) == 2]
    return complete[0] if len(complete) == 1 else None


def _galex_image(uri):
    """Decode once, also on cache hits. Only a complete two-dimensional FITS image can enter the cache."""
    import gzip
    import warnings
    import zlib

    from astropy.io import fits
    from astropy.utils.exceptions import AstropyUserWarning

    decoded = None

    def check(body):
        nonlocal decoded
        try:
            if body[:2] == b"\x1f\x8b":
                body = gzip.decompress(body)
            if not body.startswith(b"SIMPLE") or len(body) % 2880:
                return "invalid GALEX FITS block"
            with warnings.catch_warnings():
                warnings.filterwarnings("error", "File may have been truncated", AstropyUserWarning)
                with fits.open(io.BytesIO(body), memmap=False) as f:
                    h = f[0]
                    if len(h.shape) != 2 or min(h.shape) <= 0:
                        return "missing GALEX image"
                    info = h.fileinfo()
                    if info["datLoc"] + info["datSpan"] > len(body):
                        return "short GALEX image"
                    decoded = (np.array(h.data, copy=True), h.header.copy())
        except (OSError, EOFError, ValueError, TypeError, IndexError, KeyError, OverflowError,
                AstropyUserWarning, fits.verify.VerifyError, zlib.error) as e:
            return f"invalid GALEX FITS: {e}"
        return ""

    body = query.fetch("https://mast.stsci.edu/api/v0.1/Download/file", {"uri": uri}, check,
                       suffix="fits.gz", timeout=600)
    if decoded is None:  # A custom fetch implementation may return bytes directly.
        err = check(body)
        if err:
            raise query.SourceDown(err)
    return decoded


def _galex_grid(cnt, hdr, response, other):
    """Do not divide arrays if their pixel centres refer to different parts of the sky."""
    from .imphot import _wcs
    if cnt.ndim != 2 or cnt.shape != response.shape or not cnt.size:
        raise query.SourceDown("GALEX count and response grid dimensions differ")
    try:
        w, r = _wcs(hdr), _wcs(other)
        if any(not a.has_celestial or a.wcs.lng != 0 or a.wcs.lat != 1 or a.has_distortion for a in (w, r)):
            raise ValueError("need standard RA, Dec axes without additional distortion")
        h, width = cnt.shape
        x, y = np.meshgrid(np.linspace(0., width - 1., 3), np.linspace(0., h - 1., 3))
        u, v = r.world_to_pixel_values(*w.pixel_to_world_values(x, y))
        offset = np.hypot(u - x, v - y)
        scales = np.linalg.norm(w.pixel_scale_matrix, axis=0) * 3600.
        if (not np.isfinite(offset).all() or offset.max() > .001 or not np.isfinite(scales).all()
                or scales.min() <= 0. or not np.isclose(scales[0], scales[1], rtol=1.e-5, atol=0.)
                or abs(np.dot(*w.pixel_scale_matrix.T)) * 3600.**2 > 1.e-5 * scales.prod()):
            raise ValueError("need registered square pixels")
        return w, float(scales[1])
    except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
        raise query.SourceDown(f"invalid GALEX image grid: {e}") from e


def galex_tile(ra, dec, band, half_width, pixscale):
    """GALEX GR6/7 tile image around (ra, dec): int = cnt / rrhr (counts/s, NOT background-subtracted) of the deepest tile whose
    usable field (GALEX_FOV) covers the most of the box, cut to +- half_width arcsec and binned to ~pixscale (sum).
    Why: the pipeline's -intbgsub images (the viewer's galex layer) carry a background map that absorbs the diffuse light of
    big galaxies (M101 NUV: 0.5 mag lost; the map under the galaxy was 15 x the sky).  Returns dict like cutout() (image in
    counts/s per output pixel; 0 = outside the usable field), plus tile, exptime, coverage; None if no tile has the band."""
    obs = _mast("Mast.Caom.Filtered.Position", {"columns": "obsid,obs_id,target_name,project,filters,t_exptime,s_ra,s_dec",
                                                  "filters": [{"paramName": "obs_collection", "values": ["GALEX"]}, {"paramName": "filters", "values": [band]}],
                                                  "position": f"{ra:.6f}, {dec:.6f}, {GALEX_FOV:.3f}"})
    if not obs:
        return None
    t = pd.DataFrame(obs)
    for key in ("s_ra", "s_dec", "t_exptime"):
        t[key] = pd.to_numeric(t[key], errors="coerce").astype(float)
    t = t[t.s_ra.between(0., 360., inclusive="left") & t.s_dec.abs().le(90.)
          & np.isfinite(t.t_exptime) & t.t_exptime.gt(0.)].copy()
    t["sep_deg"] = sky.separation(ra, dec, t.s_ra.to_numpy(float), t.s_dec.to_numpy(float)) / 3600.0
    hw_deg = half_width / 3600.0
    t["cover"] = np.clip((GALEX_FOV - t.sep_deg) / hw_deg, 0, 1)
    t = t[t.cover > 0.5].sort_values(["cover", "t_exptime"], ascending=False)
    # A grism exposure or an incomplete product set cannot provide a direct image.
    for skipped, r in enumerate(t.itertuples()):
        uri = _galex_products(_mast("Mast.Caom.Products", {"obsid": str(r.obsid)}), band)
        if uri:
            break
    else:
        return None
    cnt, hdr = _galex_image(uri["cnt"])
    rr, rrhdr = _galex_image(uri["rrhr"])
    from .imphot import _wcs
    w, tps = _galex_grid(cnt, hdr, rr, rrhdr)
    f = max(1, int(round(pixscale / tps)))
    x0, y0 = (float(v) for v in w.world_to_pixel_values(ra, dec))
    n = int(np.ceil(half_width / tps / f)) * f
    xa, ya = int(round(x0)) - n, int(round(y0)) - n
    H, W = cnt.shape
    big = np.zeros((2 * n, 2 * n))
    rbig = np.zeros((2 * n, 2 * n))
    xs, ys = slice(max(xa, 0), min(xa + 2 * n, W)), slice(max(ya, 0), min(ya + 2 * n, H))
    big[ys.start - ya:ys.stop - ya, xs.start - xa:xs.stop - xa] = cnt[ys, xs]
    rbig[ys.start - ya:ys.stop - ya, xs.start - xa:xs.stop - xa] = rr[ys, xs]
    yy, xx = np.mgrid[0:2 * n, 0:2 * n]
    cx, cy = (W - 1) / 2, (H - 1) / 2
    usable = np.isfinite(big) & (big >= 0.) & np.isfinite(rbig) & (rbig > 0.)
    usable &= np.hypot(xx + xa - cx, yy + ya - cy) * tps / 3600 < GALEX_FOV
    usable &= rbig > 0.05 * np.max(rr, initial=0., where=np.isfinite(rr))
    with np.errstate(divide="ignore", invalid="ignore"):
        inten = np.where(usable, big / np.where(rbig > 0, rbig, 1.0), 0.0)
    m = 2 * n // f
    img = inten[:m * f, :m * f].reshape(m, f, m, f).sum(axis=(1, 3))
    good = usable[:m * f, :m * f].reshape(m, f, m, f).all(axis=(1, 3))
    h2 = hdr.copy()
    for ax, start in ((1, xa), (2, ya)):            # binned grid: new FITS pixel P <-> old 0-based centre start + f (P - 1) + (f - 1) / 2
        h2[f"CRPIX{ax}"] = (float(hdr[f"CRPIX{ax}"]) - 1 - start - (f - 1) / 2) / f + 1
        if w.wcs.has_cd():
            for j in (1, 2):
                h2[f"CD{ax}_{j}"] = float(w.wcs.cd[ax - 1, j - 1]) * f
        else:
            h2[f"CDELT{ax}"] = float(w.wcs.cdelt[ax - 1]) * f
    h2["NAXIS1"] = h2["NAXIS2"] = m
    wsl = _wcs(h2)
    return dict(image=np.where(good, img, 0.0)[None], cov=good, bands=[{"FUV": "f", "NUV": "n"}[band]], wcs=wsl, pixscale=tps * f, layer="galex-tile",
                tile=str(getattr(r, "target_name", "") or ""), exptime=float(r.t_exptime), coverage=float(r.cover),
                obsid=str(r.obsid), skipped_observations=skipped)


def gaia_stars(ra, dec, radius, gmax=19.0):
    """Gaia DR3 sources within radius arcsec, G < gmax. plx_snr is signed. pm_snr is a magnitude."""
    def esa():
        q = (f"SELECT ra, dec, phot_g_mean_mag, parallax_over_error, pmra, pmra_error, pmdec, pmdec_error FROM gaiadr3.gaia_source WHERE "
             f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {query._ra(ra)}, {dec:.6f}, {radius / 3600:.6f})) AND phot_g_mean_mag < {gmax:g}")
        t = query.tap("https://gea.esac.esa.int/tap-server/tap/sync", q, "ra", timeout=120)
        x = _astrometry.significance(t.pmra, t.pmra_error)
        y = _astrometry.significance(t.pmdec, t.pmdec_error)
        return pd.DataFrame({"ra": t.ra, "dec": t.dec, "g": t.phot_g_mean_mag, "plx_snr": _astrometry.finite(t.parallax_over_error),
                             "pm_snr": _astrometry.motion(x, y)})

    def viz():
        t = query.gaia(ra, dec, radius)
        t = t[t.Gmag < gmax] if len(t) else t
        return pd.DataFrame({"ra": t.ra, "dec": t.dec, "g": t.Gmag, "plx_snr": t.plx_snr, "pm_snr": t.pm_snr}) if len(t) else pd.DataFrame(columns=["ra", "dec", "g", "plx_snr", "pm_snr"])
    return query.first_that_works(esa, viz).fillna({"plx_snr": 0.0, "pm_snr": 0.0})


def star_radius(g, band):
    """Mask radius (arcsec) of a star of Gaia G in a band: Legacy Surveys' bright-star radius 1630" x 1.396^-G (optical),
    larger in WISE (bright halos, 6" PSF), smaller in GALEX (most stars are faint in the UV)."""
    r = 1630.0 * 1.396 ** -np.asarray(g, float)
    if band in ("W1", "W2", "W3", "W4"):
        return np.clip(1.5 * r + 6.0, 9.0, 600.0)
    if band in ("FUV", "NUV"):
        return np.clip(0.6 * r + 5.0, 6.0, 200.0)
    return np.clip(r, 3.0, 400.0)


# ------------------------------------------------------------------ one band
def _sparse(v):
    """True for photon-counting images with few counts per pixel (short GALEX tiles): medians and MADs are 0 there."""
    v = v[np.isfinite(v)]
    return len(v) > 0 and np.mean(v == 0) > 0.2


def _rings(R, values, good, edges, sparse=False):
    """Mean of good pixels in each elliptical ring; nan where a ring has fewer than 5 good pixels.  (sparse: kept for callers.)"""
    idx = np.digitize(R, edges) - 1
    med = np.full(len(edges) - 1, np.nan)
    sel = good & (idx >= 0) & (idx < len(med))
    o = np.argsort(idx[sel], kind="stable")
    ii, vv = idx[sel][o], values[sel][o]
    lo = np.searchsorted(ii, np.arange(len(med) + 1))
    for k in range(len(med)):
        if lo[k + 1] - lo[k] >= 5:
            med[k] = np.mean(vv[lo[k]:lo[k + 1]])          # a mean, like the sky: a median sits below a ring's mean light
    return med, idx


def sky_level(img, good, R, r_in, r_out, theta_map, n_sec=16, nsig=2.5, centre=None):
    """Sky in the elliptical annulus r_in..r_out (arcsec), cut into n_sec sectors. Fit a plane to the sector means of all
    unmasked pixels (sectors > 4 sigma off dropped). The level is at centre (x, y pixels, default the pixel of minimum R).
    Pixel noise from source-clipped pixels. Returns dict(level, err_level, pix_sd, corr (noise of 4x4-pixel sums over the white
    prediction), n_pix, n_sectors, inner_outer, centre, gradient in image units per pixel)."""
    from scipy.ndimage import binary_dilation
    img = floats(img)
    ann = good & np.isfinite(img) & (R >= r_in) & (R < r_out)
    if ann.sum() < 50:
        return None
    v = img[ann]
    sparse = _sparse(v)
    loc = np.mean if sparse else np.median
    spread = (lambda x: np.std(x)) if sparse else (lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))
    m, s = loc(v), spread(v)
    if not s > 0:
        return None
    cut = np.inf
    for _ in range(6):
        k = np.abs(v - m) < (nsig + 1.5 * sparse) * s
        clipped = v[k]
        s_clip = spread(clipped) if clipped.size else 0.0
        if not s_clip > 0:
            break  # In short photon-counting exposures every single photon can be above the clip.
        cut = m + (nsig + 1.5 * sparse) * s
        m, s = loc(clipped), s_clip
    else:
        cut = m + (nsig + 1.5 * sparse) * s
    src = ann & (img > cut)
    src = binary_dilation(src, iterations=1)
    use = ann & ~src & (img > m - 5 * s) if not sparse else ann & ~src
    sec = np.floor((theta_map % (2 * np.pi)) / (2 * np.pi) * n_sec).astype(int) % n_sec
    # sector means over ALL unmasked pixels: faint stars and background galaxies sit in the aperture too, so they belong in
    # the sky (clipping them biases the sky low and the total high in proportion to the aperture area: a few % at 2 a25 for M101)
    means = np.array([np.mean(img[ann & (sec == j)]) if (use & (sec == j)).sum() >= 10 else np.nan for j in range(n_sec)])
    ok = np.isfinite(means)
    if ok.sum() < 6:
        return None
    med_ = np.median(means[ok])
    mad_ = 1.4826 * np.median(np.abs(means[ok] - med_))
    ok &= ~(np.abs(means - med_) > 4 * mad_) if mad_ > 0 else ok          # a sector holding an unmasked bright source is dropped
    if ok.sum() < 6:
        return None
    # Incomplete annuli do not average out a gradient. Mean sky in a sector of a plane is its value
    # at that sector's actual unmasked centroid, including sectors cut by an image boundary.
    cx, cy = centre if centre is not None else np.unravel_index(np.argmin(R), R.shape)[::-1]
    yy, xx = np.nonzero(ann)
    sectors = sec[ann]
    count = np.bincount(sectors, minlength=n_sec)[ok]
    x = np.bincount(sectors, xx - cx, minlength=n_sec)[ok] / count
    y = np.bincount(sectors, yy - cy, minlength=n_sec)[ok] / count
    A = np.c_[np.ones(ok.sum()), x, y]
    coef, _, rank, _ = np.linalg.lstsq(A, means[ok], rcond=None)
    if rank < 3:
        return None
    level, gx, gy = map(float, coef)
    res = means[ok] - A @ coef
    sd_sec = float(np.std(res) * np.sqrt(ok.sum() / max(ok.sum() - 3, 1)))      # not robust on purpose: one lumpy sector is real sky structure
    model = dict(level=level, centre=(float(cx), float(cy)), gradient=(gx, gy))
    residual = _subtract_sky(img, model)
    use &= ok[sec]
    mid = 0.5 * (r_in + r_out)
    inner, outer = (loc(residual[k]) if k.sum() > 20 else 0. for k in (use & (R < mid), use & (R >= mid)))
    # correlated pixel noise: scatter of sky-subtracted 4x4 block sums against 4 x pixel sd
    H, W = img.shape
    b = 4
    Hb, Wb = H // b, W // b
    blk_ok = use[:Hb * b, :Wb * b].reshape(Hb, b, Wb, b).all(axis=(1, 3))
    resid = residual[:Hb * b, :Wb * b].reshape(Hb, b, Wb, b).sum(axis=(1, 3))[blk_ok]
    pix_sd = float(spread(residual[use]))
    if not pix_sd > 0:
        return None
    corr = float(max(1.0, spread(resid) / (b * pix_sd))) if len(resid) >= 20 and pix_sd > 0 else 1.5
    # the background under the aperture differs from the annulus mean by about one sector's scatter (structure on the
    # aperture's scale), not sd / sqrt(n_sec): SYNTHETIC discs in real empty fields (validate_bigphot.py inject) need it
    err = float(np.hypot(sd_sec, 0.5 * (inner - outer)))
    return dict(model, err_level=err, sd_sector=sd_sec, plane=float(np.hypot(gx, gy) * np.mean(np.hypot(x, y))),
                pix_sd=pix_sd, corr=corr, n_pix=int(use.sum()), inner_outer=float(inner - outer), n_sectors=int(ok.sum()), sparse=bool(sparse))


def _subtract_sky(img, sky_):
    """Remove the sky before mirroring pixels. Otherwise their sky gradients are mirrored too."""
    im = img - sky_["level"]
    if "gradient" in sky_:
        cx, cy = sky_["centre"]
        gx, gy = sky_["gradient"]
        im -= gx * (np.arange(img.shape[1]) - cx)
        im -= gy * (np.arange(img.shape[0]) - cy)[:, None]
    return im


def measure_band(img, cov, mask, R, sky_, pixscale, a25, r_max, step=None, centre=None):
    """One band on one grid after its sky (sky_level) is known: masked and uncovered pixels inside r_max filled from the
    pixel point-symmetric through the centre (x, y pixels) where that one is good, else with the mean of their elliptical
    ring (R: semi-major axis map, arcsec); curve of growth out to r_max.  img in nanomaggies per pixel.
    Returns dict(sky, r (outer ring edges), cog, npix, ring_flux, ring_err, fill_flux, fill_ring_flux, nodata, nmask), or None."""
    img = floats(img)
    im = _subtract_sky(img, sky_)
    cov = cov & np.isfinite(img)
    good = cov & ~mask
    step = step or max(pixscale, a25 / 60.0)
    edges = np.arange(0.0, r_max + step, step)
    med, idx = _rings(R, im, good, edges, sparse=bool(sky_.get("sparse")))
    have = np.flatnonzero(np.isfinite(med))
    if len(have) < 3:
        return None
    med = np.interp(np.arange(len(med)), have, med[have])          # rings without good pixels take their neighbours' value
    inside = (idx >= 0) & (idx < len(med))
    bad = ~good & inside
    ring_val = med[np.clip(idx, 0, len(med) - 1)]
    mirror = np.zeros_like(bad)
    if centre is not None and bad.any():
        yy, xx = np.nonzero(bad)
        xm, ym = np.rint(2 * centre[0] - xx).astype(int), np.rint(2 * centre[1] - yy).astype(int)
        ok = (xm >= 0) & (ym >= 0) & (xm < im.shape[1]) & (ym < im.shape[0])
        ok[ok] &= good[ym[ok], xm[ok]]
        ring_val = ring_val.copy()
        ring_val[yy[ok], xx[ok]] = im[ym[ok], xm[ok]]
        mirror[yy[ok], xx[ok]] = True
    filled = np.where(bad, ring_val, np.where(good, im, 0.0))
    ii = idx[inside]
    nb = len(med)

    def cum(w):
        return np.cumsum(np.bincount(ii, w[inside], minlength=nb))
    cog, npx = cum(filled), cum(np.ones_like(im))
    nring = np.diff(np.concatenate([[0.0], npx]))
    ring_flux = np.diff(np.concatenate([[0.0], cog]))
    ring_err = np.sqrt(nring * (sky_["pix_sd"] * sky_["corr"]) ** 2 + (nring * sky_["err_level"]) ** 2)
    return dict(sky=sky_, r=edges[1:], cog=cog, npix=npx, ring_flux=ring_flux, ring_err=ring_err, fill_flux=cum(np.where(bad, filled, 0.0)),
                fill_ring_flux=cum(np.where(bad & ~mirror, filled, 0.0)), nodata=cum((~cov).astype(float)), nmask=cum((mask & cov).astype(float)))


def _symmetric(im, good, R, TH, r_lo, r_hi, n=8):
    """Point-symmetric fraction of the light in the elliptical ring r_lo..r_hi: sum over opposite sector pairs of 2 x the
    smaller sum, over the total (1 for a galaxy, ~0 for a star or bleed trail on one side)."""
    ring = good & (R >= r_lo) & (R < r_hi)
    sec = np.floor((TH % (2 * np.pi)) / (2 * np.pi) * n).astype(int) % n
    tot_pix = np.bincount(sec[(R >= r_lo) & (R < r_hi)], minlength=n).astype(float)
    good_pix = np.bincount(sec[ring], minlength=n).astype(float)
    sums = np.bincount(sec[ring], im[ring], minlength=n) * np.where(good_pix > 0, tot_pix / np.maximum(good_pix, 1), 0.0)
    pos = np.clip(sums, 0, None)
    total = pos.sum()
    if total <= 0:
        return 0.0
    return float(sum(2 * min(pos[j], pos[j + n // 2]) for j in range(n // 2)) / total)


def flux_at(m, R):
    """Flux, its error (pixel noise with correlation, sky level x area) and bookkeeping inside semi-major axis R."""
    k = int(np.clip(np.searchsorted(m["r"], R) - 1, 0, len(m["r"]) - 1))
    if m["r"][k] < R and k + 1 < len(m["r"]):
        f = (R - m["r"][k]) / (m["r"][k + 1] - m["r"][k])
    else:
        f = 0.0
    j = min(k + 1, len(m["r"]) - 1)
    lin = lambda a: (1 - f) * a[k] + f * a[j]
    F, N = lin(m["cog"]), lin(m["npix"])
    s = m["sky"]
    e_pix, e_sky = np.sqrt(N) * s["pix_sd"] * s["corr"], N * s["err_level"]
    return dict(flux=float(F), err=float(np.hypot(e_pix, e_sky)), err_pix=float(e_pix), err_sky=float(e_sky), npix=float(N),
                fill_frac=float(lin(m["fill_flux"]) / F) if F > 0 else np.nan, fill_ring_frac=float(lin(m["fill_ring_flux"]) / F) if F > 0 and "fill_ring_flux" in m else np.nan,
                nodata_frac=float(lin(m["nodata"]) / max(N, 1)), mask_frac=float(lin(m["nmask"]) / max(N, 1)))


def extent(m, nsig=2.0, n_consec=2):
    """Largest semi-major axis (arcsec) out to which the ring surface brightness stays above nsig x its error in n_consec
    consecutive rings (the band's detectable extent); 0 if never."""
    det = m["ring_flux"] > nsig * m["ring_err"]
    run = np.convolve(det.astype(int), np.ones(n_consec, int), "full")[:len(det)] >= n_consec
    k = np.flatnonzero(run)
    return float(m["r"][k[-1]]) if len(k) else 0.0


def half_light(m, F, eF):
    """Semi-major axis enclosing half of F (arcsec), with the error from F +- eF; nan if the curve never reaches F/2."""
    def r_at(target):
        c = m["cog"]
        k = np.flatnonzero(c >= target)
        if not len(k) or target <= 0:
            return np.nan
        k = k[0]
        if k == 0:
            return float(m["r"][0] * target / c[0])
        return float(np.interp(target, [c[k - 1], c[k]], [m["r"][k - 1], m["r"][k]]))
    r50 = r_at(0.5 * F)
    lo, hi = r_at(0.5 * (F - eF)), r_at(0.5 * (F + eF))
    step = float(m["r"][1] - m["r"][0])
    err = float(np.hypot(0.5 * (hi - lo), step / np.sqrt(12))) if np.isfinite(lo) and np.isfinite(hi) else np.nan
    return r50, err


def tail_fraction(m, R):
    """Flux beyond R estimated from an exponential fitted to the ring surface brightness over 0.6 R..R, as a fraction of the
    flux inside R.  nan when the outer profile is not declining or too noisy."""
    sel = (m["r"] > 0.6 * R) & (m["r"] <= R)
    rf, re, rr = m["ring_flux"][sel], m["ring_err"][sel], m["r"][sel]
    nring = np.diff(np.concatenate([[0.0], m["npix"]]))[sel]
    ok = (rf > 2 * re) & (nring > 0)
    if ok.sum() < 4:
        return np.nan
    sb = rf[ok] / nring[ok]
    p, cov = np.polyfit(rr[ok], np.log(sb), 1, w=(rf[ok] / re[ok]), cov="unscaled")
    if p[0] >= 0 or p[0] + 2 * np.sqrt(cov[0, 0]) >= 0:
        return np.nan
    h = -1 / p[0]
    if h > 0.5 * R:                       # a profile this flat at the edge is sky, not a declining disc
        return np.nan
    F = flux_at(m, R)["flux"]
    # integral of S0 exp(-R/h) over the area of elliptical rings beyond R: area element dN = (dnpix/dR) dR ~ (2 N(R)/R) dR
    n_r = flux_at(m, R)["npix"]
    S_R = np.exp(np.polyval(p, R))
    tail = S_R * (2 * n_r / R) * h * (1 + h / R)
    return float(tail / F) if F > 0 else np.nan


# ------------------------------------------------------------------ one galaxy
def _grid(wcs, shape, g, pixscale):
    """Elliptical radius (arcsec, semi-major units) and polar angle maps about the galaxy centre."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    rr, dd = wcs.pixel_to_world_values(xx.ravel(), yy.ravel())
    dx, dy = sky.offsets(rr, dd, float(g["ra"]), float(g["dec"]))
    pa = np.radians(float(g["pa_deg"]) if np.isfinite(float(g["pa_deg"])) else 0.0)
    q = float(np.clip(g["q"] if np.isfinite(float(g["q"])) else 1.0, 0.15, 1.0))
    u = sky.ellipse_radius(dx, dy, 1.0, q, pa).reshape(shape)
    return u, np.arctan2(dy, dx).reshape(shape), dx.reshape(shape), dy.reshape(shape)


def _layer_for(g):
    north = float(g["dec"]) > 32.375 and _galactic_b(float(g["ra"]), float(g["dec"])) > 0
    return ("ls-dr9-north", "grz", NORTH) if north else ("ls-dr10", "griz", SOUTH)


def _galactic_b(ra, dec):
    from astropy.coordinates import SkyCoord
    return float(SkyCoord(ra, dec, unit="deg").galactic.b.deg)


def measure(ra, dec, z=None, *, g=None, bands=("FUV", "NUV", "g", "r", "i", "z", "W1", "W2", "W3", "W4"), max_pixels=MAX_PIXELS,
            half_width=HALF_WIDTH, aperture=APERTURE, keep_images=False, verbose=False, _grown=0):
    """Measure one large galaxy on images.  Returns dict(galaxy, aperture_arcsec, bands {band: {...}}, flags, layers, seconds).
    keep_images=True adds 'images' {band: (image, mask, semi-major-axis map, pixscale)} for plot().
    If the light still rises at MAX_APERTURE x a25 in two of g r z W1, the catalogued size is wrong (NGC 3338: catalogued
    D25/2 37", the disc reaches 180"): measured again with a25 x GROW, at most twice (flag 'size_from_image').

    Per band: flux_nmgy (AB nanomaggies, Vega for WISE, in the common aperture, Milky Way dust NOT removed), err_nmgy, err parts, extent,
    tail fraction beyond the aperture, filled / masked / no-data fractions, sky numbers, own-total (flux inside the band's
    own extent x 1.2), half-light semi-major axis for r, z, W1 (r50, r50_err, arcsec), status ('ok', 'limit' for S/N <= 2,
    'not_covered', 'source_down', 'no_sky', 'rejected') and flags.  See the module docstring for the method."""
    t0 = time.time()
    flags = []
    if not len(bands) or any(b not in BANDS for b in bands) or len(set(bands)) != len(bands):
        raise ValueError(f"bands must select one or more distinct entries from {list(BANDS)}")
    g = g or galaxy(ra, dec)
    if g is None:
        return dict(galaxy=None, bands={}, flags=[flag("no_catalogued_galaxy", "No catalogued galaxy (SGA-2020, HyperLEDA, S4G) holds this position: "
                                                                               "use the catalogue route.", "bad")], seconds=round(time.time() - t0, 1))
    a25 = float(g["a25"])
    if a25 > MAX_A25:
        return dict(galaxy=g, bands={}, flags=[flag("too_large_for_images", f"{g['name']} has D25/2 = {a25 / 60:.1f}': too large for a cutout with sky around it "
                                                                            "(M31, M33, Magellanic Clouds). Use published integrated photometry.", "bad")], seconds=round(time.time() - t0, 1))
    if a25 < MIN_A25:
        flags.append(flag("small_galaxy", f"D25/2 = {a25:.0f}\" < {MIN_A25:.0f}\": the catalogue route is adequate; image totals still given.", "note"))
    if g.get("parent"):
        p = g["parent"]
        flags.append(flag("inside_larger_galaxy", f"{g['name']} lies inside the D25 ellipse of {p['name']} (D25/2 {p['a25'] / 60:.1f}'): that galaxy's light "
                                                  "is inside the aperture and is not removed. Totals are too bright.", "bad"))
    hw = max(half_width * a25, a25 + 60.0)
    ra0, dec0 = float(g["ra"]), float(g["dec"])
    lay_ls, b_ls, names_ls = _layer_for(g)
    out_bands, layers = {}, {}
    want = {}
    for b in bands:
        lay = lay_ls if BANDS[b][0] == "ls" else BANDS[b][0]
        if lay == "ls-dr9-north" and b == "i":
            out_bands[b] = dict(status="not_covered", why="The northern Legacy Surveys layer has no i band.")
            continue
        want.setdefault(lay, []).append(b)
    try:
        stars = gaia_stars(ra0, dec0, hw * 1.45) if want else None
    except query.SourceDown as e:
        stars = None
        flags.append(flag("no_star_list", f"Gaia could not be asked ({str(e)[:80]}): stars are only clipped in the sky, not masked on the galaxy.", "check"))
    others = g.get("others", pd.DataFrame())
    ap_min = aperture * a25
    results, centres, companions = {}, {}, {}
    for lay, bl in want.items():
        native = NATIVE[lay]
        ps = min(max(native, 2 * hw / max_pixels), MAX_PIXSCALE.get(lay, np.inf))
        npix = int(np.ceil(2 * hw / ps)) | 1
        letters = "".join(BANDS[b][1] for b in bl)
        tiles = {}
        if lay == "galex" and a25 >= GALEX_TILE_A25:
            for b in bl:
                try:
                    tiles[b] = galex_tile(ra0, dec0, b, hw, ps)
                except query.SourceDown as e:
                    tiles[b] = None
                    flags.append(flag("galex_tile_down", f"{b}: MAST could not be asked ({str(e)[:60]}); the viewer's background-subtracted mosaic is used.", "check"))
            if all(tiles.get(b) is not None for b in bl):
                for b in bl:
                    _tile_band(results, centres, out_bands, layers, tiles[b], b, g, stars, others, a25, ps, flags, companions)
                continue
            bl = [b for b in bl if tiles.get(b) is None]
            for b in list(tiles):
                if tiles[b] is not None:
                    _tile_band(results, centres, out_bands, layers, tiles[b], b, g, stars, others, a25, ps, flags, companions)
            letters = "".join(BANDS[b][1] for b in bl)
        c = None
        try:
            c = cutout(ra0, dec0, lay, letters, ps, npix)
        except query.SourceDown as e_:
            e = e_
            if lay == "ls-dr9-north":
                try:
                    lay, names_ls = "ls-dr10", SOUTH
                    bl = [b for b in bands if b in SOUTH]
                    c = cutout(ra0, dec0, lay, "".join(bl), ps, npix)
                except query.SourceDown as e2:
                    e = e2
            if c is None:
                outside = "HTTP Error 500" in str(e) and _served_elsewhere(lay)
                for b in bl:
                    out_bands[b] = dict(status="not_covered", why=f"{lay}: the viewer has no image here (it serves other places)") if outside else \
                        dict(status="source_down", why=str(e)[:200])
                continue
        layers[lay] = dict(pixscale=ps, npix=npix)
        img = c["image"]
        U, TH, DX, DY = _grid(c["wcs"], img.shape[1:], g, ps)
        R = U                                             # elliptical radius in arcsec (ellipse_radius with a = 1)
        # sky annulus: elliptical, rounder than the galaxy if it is thin
        qs = max(float(g["q"]) if np.isfinite(float(g["q"])) else 1.0, 0.4)
        Rs = sky.ellipse_radius(DX, DY, 1.0, qs, np.radians(float(g["pa_deg"]) if np.isfinite(float(g["pa_deg"])) else 0.0))
        for k, b in enumerate(c["bands"]):
            key = next((x for x in bl if BANDS[x][1] == b), None)
            if key is None:
                continue
            im = img[k] * BANDS[key][3]                       # native unit -> nmgy (GALEX); unWISE stays Vega here
            cov = im != 0
            if cov.mean() < 0.05 or not (cov & (R < a25)).any():
                out_bands[key] = dict(status="not_covered", why=f"{lay}: no data at the galaxy")
                continue
            mask = _mask(c["wcs"], im.shape, R, DX, DY, g, stars, others, key, ps, a25, companions)
            results[key] = (im, cov, mask, R, Rs, TH, lay, ps, (npix // 2) * ps)
            centres[key] = tuple(float(v) for v in c["wcs"].world_to_pixel_values(float(g["ra"]), float(g["dec"])))
    blended = [name for name, radius in companions.items() if radius is None]
    if blended and not g.get("parent"):
        flags.append(flag("companion_unmasked", f"The mask for {', '.join(blended[:3])} would cover the target centre. "
                          "The aperture contains both galaxies and the totals are unreliable.", "bad"))
    # one aperture for all bands: at least ap_min, enlarged to cover every band's detectable extent
    exts, meas = {}, {}
    for key, (im, cov, mask, R, Rs, TH, lay, ps, hw_l) in results.items():
        r_in = min(max(SKY_IN * a25, MAX_APERTURE * a25 + 3 * BANDS[key][4]), 0.80 * hw_l)
        sk = sky_level(im, cov & ~mask, Rs, r_in, 0.98 * hw_l, TH, centre=centres.get(key))
        m = measure_band(im, cov, mask, R, sk, ps, a25, r_in, centre=centres.get(key)) if sk is not None else None
        if m is None:
            out_bands[key] = dict(status="no_sky", why="insufficient sky sectors, noise or ring coverage around the galaxy")
            continue
        meas[key] = m
        exts[key] = extent(m)
    if not meas:
        return dict(galaxy=g, bands=out_bands, flags=flags + [flag("no_images", "No band could be measured on images.", "bad")],
                    layers=layers, ls_names=names_ls, seconds=round(time.time() - t0, 1))
    ref = [k for k in ("g", "r", "i", "z", "W1", "W2", "NUV", "FUV") if k in exts]
    big_ext = max([exts[k] for k in ref] + [0.0])
    r_ap_cap = min(min(m["r"][-1] for m in meas.values()), MAX_APERTURE * a25)
    r_ap = float(np.clip(max(ap_min, 1.2 * big_ext), ap_min, r_ap_cap))
    capped = 1.2 * big_ext > r_ap_cap
    if capped and _grown < 2 and GROW * a25 <= MAX_A25 and not g.get("parent") and not blended:
        rising, lopsided = [], []
        for key in ("g", "r", "z", "W1"):
            if key in meas:
                fa, fi = flux_at(meas[key], r_ap), flux_at(meas[key], r_ap / 1.25)
                dn, s_ = max(fa["npix"] - fi["npix"], 1.0), meas[key]["sky"]
                sig = np.hypot(np.sqrt(dn) * s_["pix_sd"] * s_["corr"], dn * s_["err_level"])
                if fa["flux"] > 0 and fa["flux"] - fi["flux"] > max(3 * sig, 0.05 * fa["flux"]):
                    im_, cov_, mask_, R_, _, TH_ = results[key][:6]
                    (rising if _symmetric(_subtract_sky(im_, s_), cov_ & ~mask_, R_, TH_, r_ap / 1.25, r_ap) >= 0.5 else lopsided).append(key)
        if lopsided:
            flags.append(flag("lopsided_light", f"light rising at the aperture edge in {', '.join(lopsided)} is not symmetric about the centre (a star, "
                                                "a neighbour or a sky defect): not taken as a sign of a bigger galaxy.", "check"))
        if len(rising) >= 2:
            g2 = dict(g, a25=GROW * a25, a25_catalogue=a25, source=f"{g['source']}, x{GROW:g} from the images")
            res = measure(ra, dec, z, g=g2, bands=bands, max_pixels=max_pixels, half_width=half_width, aperture=aperture, keep_images=keep_images,
                          verbose=verbose, _grown=_grown + 1)
            res["flags"].insert(0, flag("size_from_image", f"{g['name']}: light still rises at {MAX_APERTURE:g} x the catalogued D25/2 ({a25:.0f}\") in "
                                                           f"{', '.join(rising)}; measured again with D25/2 = {GROW * a25:.0f}\".", "check"))
            res["galaxy"]["a25_catalogue"] = g.get("a25_catalogue", a25)
            return res
    near = [name for name, radius in companions.items() if radius is not None and radius < r_ap]
    if near:
        flags.append(flag("companion_masked", f"{', '.join(near[:3])} overlap(s) the aperture: masked (D25 ellipse x 1.2) and filled "
                                              "from the opposite side or rings. Check the image.", "check"))
    for key, m in meas.items():
        fa = flux_at(m, r_ap)
        fi = flux_at(m, r_ap / 1.25)
        dn = max(fa["npix"] - fi["npix"], 1.0)
        s_ = m["sky"]
        sig_rise = float(np.hypot(np.sqrt(dn) * s_["pix_sd"] * s_["corr"], dn * s_["err_level"]))
        rise = fa["flux"] - fi["flux"]
        # the curve of growth still rising at the aperture: half the rise beyond its noise is uncertain light
        e_conv = 0.5 * float(np.sqrt(max(rise ** 2 - sig_rise ** 2, 0.0)))
        fa["err"] = float(np.hypot(fa["err"], e_conv))
        own_R = float(np.clip(1.2 * exts[key], 0.3 * a25, r_ap_cap)) if exts[key] > 0 else r_ap
        fo = flux_at(m, own_R)
        tail = tail_fraction(m, r_ap)
        d = dict(status="ok", flux_nmgy=fa["flux"], err_nmgy=fa["err"], err_pix=fa["err_pix"], err_sky=fa["err_sky"], err_conv=e_conv, npix=fa["npix"],
                 fill_frac=fa["fill_frac"], fill_ring_frac=fa["fill_ring_frac"], mask_frac=fa["mask_frac"], nodata_frac=fa["nodata_frac"], extent_arcsec=exts[key], own_radius=own_R,
                 own_flux_nmgy=fo["flux"], own_err_nmgy=fo["err"], tail_frac=tail, sky_level=m["sky"]["level"], sky_err_level=m["sky"]["err_level"],
                 sky_corr=m["sky"]["corr"], sky_sectors=m["sky"]["n_sectors"], sky_inner_outer=m["sky"]["inner_outer"], layer=results[key][6],
                 pixscale=results[key][7], ab_offset=BANDS[key][2], unit_note="Vega nanomaggies" if BANDS[key][2] else "AB nanomaggies", flags=[],
                 sky_gradient=m["sky"]["gradient"], sky_centre=m["sky"]["centre"], cog_r=m["r"].tolist(), cog=m["cog"].tolist())
        if key in ("r", "z", "W1", "g"):
            r50, e50 = half_light(m, fa["flux"], fa["err"])
            d.update(r50=r50, r50_err=e50)
            if np.isfinite(r50) and r50 < 2 * BANDS[key][4]:
                d["flags"].append(flag("r50_psf", f"{key} half-light radius {r50:.1f}\" < 2 x the PSF FWHM ({BANDS[key][4]}\"): biased large.", "check"))
        if r_ap < (100.0 if key == "W3" else 5 * BANDS[key][4]):
            d["flags"].append(flag("psf_aperture", f"aperture {r_ap:.0f}\": a point source would lose {'5-13' if key == 'W3' else 'a few'} per cent of its {key} light.", "note"))
        if fa["fill_frac"] > 0.1:
            worst = fa["fill_ring_frac"] > 0.3 or fa["fill_frac"] > 0.6
            d["flags"].append(flag("filled_light", f"{key}: {fa['fill_frac']:.0%} of the flux is in masked pixels filled from the opposite side of the galaxy "
                                                   f"or, {fa['fill_ring_frac']:.0%}, from their ring.", "bad" if worst else "check"))
        if fa["nodata_frac"] > 0.02:
            d["flags"].append(flag("coverage_gap", f"{key}: {fa['nodata_frac']:.0%} of the aperture has no data (survey edge or gap), filled from rings.",
                                   "check" if fa["nodata_frac"] < 0.2 else "bad"))
        if np.isfinite(tail) and tail > 0.05:
            d["flags"].append(flag("tail_beyond_aperture", f"{key}: the outer profile extrapolates to {tail:.0%} more light beyond the aperture.", "check"))
        if capped and fa["flux"] > 0 and e_conv / fa["flux"] > 0.03 and rise > 3 * sig_rise and key in ("g", "r", "i", "z", "W1", "W2", "NUV", "FUV"):
            d["flags"].append(flag("still_rising", f"{key}: the curve of growth still rises at the aperture ({2 * e_conv / fa['flux']:.0%} from 0.8 to 1.0 of it): "
                                                   "light beyond it is missed (in the error).", "check" if e_conv / fa["flux"] < 0.1 else "bad"))
        if key in ("FUV", "NUV") and results[key][6] == "galex" and a25 >= GALEX_TILE_A25:
            d["flags"].append(flag("uv_background_subtracted", f"{key}: no GALEX tile covers the galaxy and its sky; the viewer's background-subtracted "
                                                                "mosaic loses diffuse light of large galaxies (M101 NUV: 0.5 mag).", "check"))
        if not fa["flux"] > 2 * fa["err"]:
            d["status"] = "limit"
        if a25 >= FILTER_A25.get(key, np.inf):
            d["status"] = "rejected"
            d["flags"].append(flag("wise_background_filter", f"{key}: the coadd's background filter takes light from a galaxy this large (D25/2 {a25:.0f}\"): measured, not used.", "check"))
        elif key == "W3":
            d["flags"].append(flag("w3_offset", "W3 totals run 0.06 mag (D25/2 < 45\") to 0.14 mag (80-139\") fainter than z0MGS, whose coadds skip the background "
                                                "filter: inside the 15 % error floor.", "note"))
        out_bands[key] = d
    if stars is not None and len(stars) and out_bands.get("r", {}).get("flux_nmgy", 0) > 0:
        dx, dy = sky.offsets(stars.ra.to_numpy(float), stars.dec.to_numpy(float), ra0, dec0)
        u = sky.ellipse_radius(dx, dy, a25, float(np.clip(g["q"], 0.15, 1)), np.radians(float(g["pa_deg"])))
        on = (u <= CORE_A25) & ((stars.plx_snr.to_numpy(float) > STAR_SNR) | (stars.pm_snr.to_numpy(float) > STAR_SNR))
        share = float(np.sum(10 ** (-0.4 * (stars.g.to_numpy(float)[on] - 22.5)))) / out_bands["r"]["flux_nmgy"]
        if share > 0.02:                              # a mask there would take the nucleus: say how much light it is (G read as r)
            flags.append(flag("star_on_nucleus", f"a Gaia source with a measured parallax or motion lies on the nucleus (within {CORE_A25 * a25:.1f}\") and is not "
                                                 f"masked: up to {min(share, 1):.0%} of the r light is its. Look at the image.", "check"))
    # northern z for large galaxies: the MzLS mosaics lose smooth light (module lessons)
    if "z" in out_bands and out_bands["z"].get("layer") == "ls-dr9-north" and a25 >= LARGE_A25:
        out_bands["z"]["status"] = "rejected"
        out_bands["z"]["flags"].append(flag("mzls_z_large", "MzLS z mosaics lose the smooth light of large galaxies: measured, not used.", "check"))
    if "r" in out_bands and out_bands["r"].get("status") == "ok":
        for b in ("g", "z", "i"):
            if out_bands.get(b, {}).get("status") == "ok" and out_bands["r"]["flux_nmgy"] > 0 and out_bands[b]["flux_nmgy"] > 0:
                col = -2.5 * np.log10(out_bands[b]["flux_nmgy"] / out_bands["r"]["flux_nmgy"]) if b != "g" else -2.5 * np.log10(out_bands["g"]["flux_nmgy"] / out_bands["r"]["flux_nmgy"])
                lim = {"g": (-0.3, 1.3), "i": (-0.6, 0.3), "z": (-1.0, 0.4)}[b]          # (band - r) or (g - r), AB, any galaxy
                if not lim[0] <= col <= lim[1]:
                    out_bands[b]["status"] = "rejected"
                    out_bands[b]["flags"].append(flag("impossible_colour", f"{'g - r' if b == 'g' else b + ' - r'} = {col:+.2f}: not a galaxy colour (sky or image fault).", "bad"))
    out = dict(galaxy=g, aperture_arcsec=r_ap, aperture_a25=r_ap / a25, bands=out_bands, flags=flags, layers=layers, ls_names=names_ls, seconds=round(time.time() - t0, 1))
    if keep_images:
        out["images"] = {k: (v[0], v[2], v[3], v[7]) for k, v in results.items()}
    return out


def plot(res, path, bands=("NUV", "r", "W1")):
    """PNG of measure(..., keep_images=True): each band's image (asinh stretch), masked pixels, the aperture and the inner sky
    edge.  Needs matplotlib.  Look at outliers before explaining them."""
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure

    from . import _style
    ims = res.get("images", {})
    use = [b for b in bands if b in ims]
    a25 = float(res["galaxy"]["a25"])
    with _style.theme("light", size=9) as c:
        fig = Figure(figsize=(4.2 * max(len(use), 1), 4.6))
        axs = fig.subplots(1, max(len(use), 1), squeeze=False)[0]
        for ax, b in zip(axs, use):
            img, mask, R, ps = ims[b]
            d = res["bands"][b]
            residual = _subtract_sky(img, dict(level=d.get("sky_level", 0.), centre=d.get("sky_centre", (0., 0.)), gradient=d.get("sky_gradient", (0., 0.))))
            stretch = np.arcsinh(residual / (3 * (np.nanpercentile(np.abs(residual), 50) + 1e-12)))
            ax.imshow(stretch, origin="lower", cmap="gray_r", vmin=-1, vmax=np.nanpercentile(stretch, 99.7))
            ax.imshow(np.where(mask, 1.0, np.nan), origin="lower", cmap=ListedColormap([c.bad]), alpha=0.35)
            ax.contour(R, levels=[a25, res["aperture_arcsec"], SKY_IN * a25], colors=[c.blue, c.amber, c.teal], linestyles=["-", "--", ":"], linewidths=1.2)
            m = 22.5 - 2.5 * np.log10(d["flux_nmgy"]) + d.get("ab_offset", 0.0) if d.get("flux_nmgy", 0) > 0 else np.nan
            ax.set_title(f"{res['galaxy']['name']} {b}: {m:.2f} AB, {d.get('pixscale', ps):.2f}\"/pix")
            ax.set_axis_off()
        fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.05, wspace=0.03)
        fig.text(0.01, 0.015, "blue: D25;  amber, dashed: aperture;  teal, dotted: sky starts;  red: masked", fontsize=8, color=c.muted)
        fig.savefig(path, dpi=120)


def _tile_band(results, centres, out_bands, layers, c, b, g, stars, others, a25, ps_req, flags, companions=None):
    """Put one GALEX tile cut (galex_tile) into measure()'s per-band inputs."""
    im = c["image"][0] * BANDS[b][3]
    cov = c["cov"]                                  # photon counting: zero counts are data
    ps = c["pixscale"]
    U, TH, DX, DY = _grid(c["wcs"], im.shape, g, ps)
    if cov.mean() < 0.05 or not (cov & (U < a25)).any():
        out_bands[b] = dict(status="not_covered", why="GALEX tile: no data at the galaxy")
        return
    qs = max(float(g["q"]) if np.isfinite(float(g["q"])) else 1.0, 0.4)
    Rs = sky.ellipse_radius(DX, DY, 1.0, qs, np.radians(float(g["pa_deg"]) if np.isfinite(float(g["pa_deg"])) else 0.0))
    mask = _mask(c["wcs"], im.shape, U, DX, DY, g, stars, others, b, ps, a25, companions)
    results[b] = (im, cov, mask, U, Rs, TH, "galex-tile", ps, (im.shape[0] // 2) * ps)
    centres[b] = tuple(float(v) for v in c["wcs"].world_to_pixel_values(float(g["ra"]), float(g["dec"])))
    layers[f"galex-tile-{b}"] = dict(pixscale=ps, npix=im.shape[0], tile=c["tile"], exptime=c["exptime"], coverage=c["coverage"])
    if c["coverage"] < 1:
        flags.append(flag("galex_tile_edge", f"{b}: the best GALEX tile ({c['tile']}) covers only {c['coverage']:.0%} of the image box; the sky annulus is cut.", "check"))


def _mask(wcs, shape, R, DX, DY, g, stars, others, band, ps, a25, companions=None):
    """Stars (outside the galaxy: every Gaia source; on it: only those with a significant parallax or proper motion; never
    within CORE_A25 x a25 of the centre) and other catalogued galaxies (D25 ellipse x 1.2, the target's own centre excluded).
    companions records the innermost masked radius, or None if the two nuclei could not be separated."""
    m = np.zeros(shape, bool)
    if stars is not None and len(stars):
        x, y = wcs.world_to_pixel_values(stars.ra.to_numpy(float), stars.dec.to_numpy(float))
        dx, dy = sky.offsets(stars.ra.to_numpy(float), stars.dec.to_numpy(float), float(g["ra"]), float(g["dec"]))
        u = sky.ellipse_radius(dx, dy, a25, float(np.clip(g["q"], 0.15, 1)), np.radians(float(g["pa_deg"])))
        real = (stars.plx_snr.to_numpy(float) > STAR_SNR) | (stars.pm_snr.to_numpy(float) > STAR_SNR)
        use = ((u > 1.0) | real) & (u > CORE_A25) & (x > -50) & (y > -50) & (x < shape[1] + 50) & (y < shape[0] + 50)
        sep = np.hypot(dx, dy)
        rad = np.minimum(star_radius(stars.g.to_numpy(float), band), np.maximum(0.8 * sep, 1.5 * BANDS[band][4])) / ps    # never over the nucleus
        from .imphot import disc_mask
        m |= disc_mask(shape, x[use], y[use], np.maximum(rad[use], 1.0))
        if band in ("g", "r", "i", "z"):        # bleed trails and spikes of bright stars run along the image axes, far past the disc
            for xs, ys, rr in zip(x[use & (stars.g.to_numpy(float) < BLEED_G)], y[use & (stars.g.to_numpy(float) < BLEED_G)], rad[use & (stars.g.to_numpy(float) < BLEED_G)]):
                L, w = int(round(3 * rr)), max(1, int(round(0.1 * rr)))
                xi, yi = int(round(xs)), int(round(ys))
                m[max(yi - w, 0):max(yi + w + 1, 0), max(xi - L, 0):max(xi + L + 1, 0)] = True
                m[max(yi - L, 0):max(yi + L + 1, 0), max(xi - w, 0):max(xi + w + 1, 0)] = True
    if others is not None and len(others):
        for o in others.itertuples():
            if not np.isfinite(o.a25) or o.a25 <= 0:
                continue
            dxo, dyo = sky.offsets(o.ra, o.dec, float(g["ra"]), float(g["dec"]))
            if np.hypot(dxo, dyo) > 1.5 * max(R.max(), 1.0):
                continue
            if np.hypot(dxo, dyo) < 0.1 * a25:
                continue                  # a duplicate entry of the target
            qo = float(np.clip(o.q if np.isfinite(o.q) else 1.0, 0.15, 1.0))
            pao = np.radians(o.pa_deg if np.isfinite(o.pa_deg) else 0.0)
            u_t = sky.ellipse_radius(dxo, dyo, a25, float(np.clip(g["q"], 0.15, 1)), np.radians(float(g["pa_deg"])))
            if u_t < 1.0 and o.a25 < KNOT_RATIO * a25:
                continue                  # a small catalogued entry on the disc: an HII region or knot of the target, kept
            name = str(o.name)
            if sky.ellipse_radius(-dxo, -dyo, 1.2 * o.a25, qo, pao) <= 1.0:
                if companions is not None:
                    companions[name] = None
                continue                  # masking it would mask the target
            uo = sky.ellipse_radius(DX - dxo, DY - dyo, 1.2 * o.a25, qo, pao)
            inside = uo <= 1.0
            m |= inside
            if companions is not None and inside.any() and companions.get(name, np.inf) is not None:
                companions[name] = min(companions.get(name, np.inf), float(R[inside].min()))
    return m


# ------------------------------------------------------------------ to hostsed.Photometry
def assemble(ra, dec, z=None, *, g=None, ebv_sfd=None, dist="auto", fallback=True, bands=("FUV", "NUV", "g", "r", "i", "z", "W1", "W2", "W3", "W4"),
             verbose=False, **kw):
    """Photometry of a large galaxy from images, as hostsed.Photometry (table, ledger, checks, host), for hostsed.fit unchanged.

    (ra, dec): a position inside the galaxy (normally its centre).  z: its HELIOCENTRIC redshift (used for the distance only, after
    frames.zcmb).  The table holds every band asked: measured on images
    (source 'IMG_<layer>', aperture 'ellipse_<R>arcsec_matched'), filled from z0MGS integrated fluxes where a UV / WISE image
    failed or lost light to the coadds' filter (FILTER_A25) and fallback=True (source 'z0MGS_DR1', not independent of a z0MGS
    comparison), or a status saying why not.  A band with a 'bad' flag is 'rejected' (not fitted).  With fallback=True
    and no optical detection, 2MASS J H Ks totals (LGA, else XSC) are added and fitted (flag 'no_optical').
    A measured flux, even negative, keeps its Gaussian error and status 'ok' in the table.  The detected column
    marks S/N > 2 before adding model floors.  checks['bands'] keeps measure()'s 'limit' label at lower S/N.
    Fitted by default: FUV NUV g r (i) z W1 W2 (as hostsed.BANDS); W3 W4 are measured, not fitted.
    checks: warnings (plain sentences, as hostsed), flags (dicts code / text / level; 'bad' = do not use), the aperture,
    a25, per-band extent, tail, filled / masked fractions, distance.  host: galaxy name, centre, a25, q, PA, size source,
    r50 in r / z / W1 with errors (arcsec, semi-major), distance dict (dist='auto': distance(ra, dec, z); None: skip).
    """
    t0 = time.time()
    res = measure(ra, dec, z, g=g, bands=bands, **kw)
    gal = res["galaxy"]
    flags = list(res["flags"])
    meas, checks = [], {}
    host = {}
    if gal is not None:
        host = dict(name=str(gal["name"]), ra=float(gal["ra"]), dec=float(gal["dec"]), a25_arcsec=float(gal["a25"]), q=float(gal["q"]), pa_deg=float(gal["pa_deg"]),
                    size_source=str(gal["source"]), sep_arcsec=float(sky.separation(ra, dec, float(gal["ra"]), float(gal["dec"]))), method="images",
                    aperture_arcsec=res.get("aperture_arcsec"), catalogue_down=gal.get("down", []))
        blended = any(x["code"] in ("inside_larger_galaxy", "companion_unmasked") for x in flags)
        for b in ("r", "z", "W1", "g"):
            d = res["bands"].get(b, {})
            if not blended and "r50" in d and d.get("status") == "ok" and not any(x["level"] == "bad" for x in d.get("flags", [])):
                host[f"r50_{b}_arcsec"], host[f"r50_{b}_err"] = d["r50"], d["r50_err"]
        if np.isfinite(gal.get("r50_r", np.nan)):
            host["r50_r_sga_arcsec"] = float(gal["r50_r"])
        if np.isfinite(gal.get("mtot_r", np.nan)):
            host["mtot_r_sga"] = float(gal["mtot_r"])           # SGA-2020 r curve-of-growth total (AB, not dereddened)
    if ebv_sfd is None:
        try:
            ebv_sfd = query.irsa_ebv(host.get("ra", ra), host.get("dec", dec))["sfd"]
        except query.SourceDown as e:
            ebv_sfd = np.nan
            flags.append(flag("no_mw_dust", f"Milky Way E(B-V) not reachable ({str(e)[:60]}): pass ebv_sfd.", "bad"))
    names = {**HOSTSED, **SOUTH, **res.get("ls_names", {})}  # missing northern i is a row for the unavailable DECam band
    for b in bands:
        d = res["bands"].get(b, {"status": "not_measured"})
        worst = [x for x in d.get("flags", []) if x["level"] == "bad"]
        if d.get("status") in ("ok", "limit") and worst:
            d = dict(d, status="rejected", why="; ".join(x["text"] for x in worst))       # 'bad' means do not use: not fitted
        band = names[b]
        src = f"IMG_{d.get('layer', '')}"
        if d.get("status") in ("ok", "limit"):
            f, e = hostsed.nmgy_to_ujy(d["flux_nmgy"]), hostsed.nmgy_to_ujy(d["err_nmgy"])
            fl = {k: v for k, v in d.items() if k not in ("cog_r", "cog", "flags", "status")}
            fl["flags"] = [x["code"] for x in d["flags"]]
            meas.append(hostsed.Measurement(band, float(f), float(e), src, f"ellipse_{res['aperture_arcsec']:.0f}arcsec_matched", None, BANDS[b][2], "ok", flags=fl))
        else:
            meas += hostsed.missing([band], d.get("status", "not_measured") if d.get("status") != "rejected" else "rejected", src, d.get("why", "; ".join(x["text"] for x in d.get("flags", []))))
        for x in d.get("flags", []):
            flags.append(dict(x, band=b))
    if fallback and gal is not None:
        meas, used = _fallback_z0mgs(meas, gal, flags)
        if used:
            flags.append(flag("z0mgs_fallback", f"bands {', '.join(used)} come from z0MGS integrated fluxes (Leroy+19): no usable image total there.", "note"))
    fit_2mass = []
    if fallback and gal is not None:
        meas, fit_2mass = _fallback_twomass(meas, gal, flags)
    if not np.isfinite(ebv_sfd):
        if not any(x["code"] == "no_mw_dust" for x in flags):
            flags.append(flag("no_mw_dust", "No finite Milky Way E(B-V): pass ebv_sfd.", "bad"))
        for m in meas:
            if m.status == "ok" and m.mw_transmission is None:
                m.status = "rejected"
                m.flags["why"] = "missing Milky Way extinction"
    table, ledger = hostsed.combine(meas, ebv_sfd, None, {b: True for b in fit_2mass} or None)
    table["detected"] = (table.status == "ok") & (table.flux > 2 * table.err)
    distd = None
    zok = z is not None and np.isfinite(z)
    zc = frames.zcmb(float(z), float(gal["ra"]), float(gal["dec"])) if zok and gal is not None else None
    if dist == "auto" and gal is not None:
        try:
            distd = distance(float(gal["ra"]), float(gal["dec"]), zc, pgc=gal.get("pgc"), z_hel=z if zok else None)
        except query.SourceDown as e:
            flags.append(flag("no_distance", f"distance catalogues not reachable ({str(e)[:60]})", "check"))
        else:
            if distd is None and zok:
                flags.append(flag("no_distance", f"no catalogue distance, and the redshift in the CMB frame ({zc:.5f}) is not positive: no mass or rate.", "check"))
    elif isinstance(dist, dict):
        distd = dist
    if distd is not None:
        host["distance"] = distd
        if zok and distd["kind"] != "hubble":
            dz = float(sky.COSMO.luminosity_mpc(max(zc, 0.0), z))
            if dz > 0 and abs(np.log10(distd["mpc"] / dz)) > 0.15:
                flags.append(flag("distance_vs_redshift", f"the distance ({distd['mpc']:.1f} Mpc, {distd['source']}) differs from the redshift's "
                                                          f"({dz:.1f} Mpc) by {abs(np.log10(distd['mpc'] / dz)):.2f} dex: pass the distance to bigphot.fit.", "check"))
    if float(ebv_sfd) > 0.3 if np.isfinite(ebv_sfd) else False:
        flags.append(flag("high_mw_dust", f"E(B-V)_SFD = {ebv_sfd:.2f}: UV totals carry large Milky Way corrections; low latitude crowding.", "check"))
    ok_fit = table[table.detected & table.fit.astype(bool)]
    if len(ok_fit) < 3 and gal is not None:
        flags.append(flag("too_few_bands", f"only {len(ok_fit)} detected fitted bands.", "bad"))
    elif len(ok_fit) >= 3 and fallback:
        # Keep the image outage visible. A complete replacement from integrated catalogue photometry
        # can still be fitted, subject to the same dust, blend and fit-quality checks as the images.
        flags = [dict(x, level="check") if x["code"] == "no_images" else x for x in flags]
    warnings_ = [x["text"] for x in flags if x["level"] in ("check", "bad")]
    checks.update(warnings=warnings_, flags=flags, ebv_sfd=float(ebv_sfd) if np.isfinite(ebv_sfd) else np.nan, z=z, method="bigphot",
                  aperture_arcsec=res.get("aperture_arcsec"), aperture_a25=res.get("aperture_a25"), layers=res.get("layers", {}),
                  bad=any(x["level"] == "bad" and x.get("band") is None for x in flags), seconds=round(time.time() - t0, 1),
                  bands={b: {k: v for k, v in d.items() if k not in ("cog_r", "cog")} for b, d in res["bands"].items()})
    if verbose:
        print(table[["band", "flux", "err_total", "status", "fit", "source"]].to_string())
    return hostsed.Photometry(table, ledger, checks, host)


def _twomass(gal):
    """2MASS 'total' J H Ks (Vega) of the galaxy: Large Galaxy Atlas (Jarrett+03) if it holds it, else the extended source
    catalogue, at IRSA.  Used only where no optical image exists: shallow, misses outer light (0.1-0.3 mag in Ks)."""
    r = max(10.0, 0.1 * float(gal["a25"])) / 3600.0
    for tab, src in (("lga_v2", "2MASS_LGA"), ("fp_xsc", "2MASS_XSC")):
        q = (f"SELECT ra, dec, j_m_ext, j_msig_ext, h_m_ext, h_msig_ext, k_m_ext, k_msig_ext FROM {tab} WHERE "
             f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {float(gal['ra']):.6f}, {float(gal['dec']):.6f}, {r:.5f})) = 1")
        t = query.tap("https://irsa.ipac.caltech.edu/TAP/sync", q, "ra")
        t = query._cone(t, gal["ra"], gal["dec"], r * 3600)
        if len(t):
            return t.iloc[0], src
    return None, None


def _fallback_twomass(meas, gal, flags):
    """Add 2MASS J H Ks totals, to be fitted, when no optical band was measured on images."""
    if any(m.status == "ok" and m.source.startswith("IMG_ls") and m.flux > 2 * m.err for m in meas):
        return meas, []
    try:
        r, src = _twomass(gal)
    except query.SourceDown as e:
        flags.append(flag("no_optical", f"no optical image and 2MASS not reachable ({str(e)[:60]}): the mass rests on UV and W1 W2.", "check"))
        return meas, []
    if r is None:
        flags.append(flag("no_optical", "no optical image and no 2MASS total: the mass rests on UV and W1 W2.", "check"))
        return meas, []
    out = [m for m in meas if not m.band.startswith("2mass")]
    used = []
    for b, c in (("j", "j"), ("h", "h"), ("ks", "k")):
        mag, emag = pd.to_numeric(r.get(f"{c}_m_ext"), errors="coerce"), pd.to_numeric(r.get(f"{c}_msig_ext"), errors="coerce")
        if np.isfinite(mag):
            f, e = hostsed.abmag_to_ujy(float(mag), max(float(emag) if np.isfinite(emag) else 0.1, 0.05))    # Vega read as AB; combine() offsets once
            out.append(hostsed.Measurement(f"2mass_{b}", float(f), float(e), src, "ext_total", None, hostsed.TWOMASS_VEGA_TO_AB[f"2mass_{b}"], "ok"))
            used.append(f"2mass_{b}")
    if used:
        flags.append(flag("no_optical", f"no optical image: 2MASS {src[6:]} J H Ks totals are fitted instead (they miss faint outer light, "
                                        "typically 0.1-0.3 mag).", "check"))
    return out, used


def _fallback_z0mgs(meas, gal, flags=None):
    """Replace UV / WISE bands without a usable image total by z0MGS integrated fluxes (Jy; UV already dereddened by z0MGS: the
    applied extinction is put back as a released transmission so hostsed.combine removes it once).  An outage is a flag."""
    need = {m.band for m in meas if m.status not in ("ok", "limit") and m.band in ("galex_fuv", "galex_nuv", "wise_w1", "wise_w2", "wise_w3", "wise_w4")}
    if not need:
        return meas, []
    try:
        t = _match_pgc(z0mgs(float(gal["ra"]), float(gal["dec"]), max(30.0, 0.1 * float(gal["a25"]))), gal.get("pgc"))
    except query.SourceDown as e:
        if flags is not None:
            flags.append(flag("z0mgs_down", f"z0MGS not reachable ({str(e)[:60]}): no replacement for {', '.join(sorted(need))}.", "check"))
        return meas, []
    if not len(t):
        return meas, []
    r = t.iloc[0]
    col = {"galex_fuv": ("fuv", "afuv"), "galex_nuv": ("nuv", "anuv"), "wise_w1": ("wise1", None), "wise_w2": ("wise2", None), "wise_w3": ("wise3", None), "wise_w4": ("wise4", None)}
    used, out = [], []
    for m in meas:
        if m.band in need:
            c, a = col[m.band]
            f, e = pd.to_numeric(r.get(f"flux_{c}"), errors="coerce"), pd.to_numeric(r.get(f"std_flux_{c}"), errors="coerce")
            if np.isfinite(f) and np.isfinite(e) and e > 0:
                tr = 10 ** (-0.4 * float(r[a])) if a and np.isfinite(pd.to_numeric(r.get(a), errors="coerce")) else 1.0
                out.append(hostsed.Measurement(m.band, float(f) * 1e6 * tr, float(e) * 1e6 * tr, "z0MGS_DR1", "z0mgs_integrated", tr, 0.0, "ok",
                                               flags={"pgc_name": r.pgc_name, "image_status": m.status}))
                used.append(m.band)
                continue
        out.append(m)
    return out, used

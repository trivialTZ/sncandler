"""A host galaxy's photometry from the ultraviolet to the infrared on one system, and a fit of its stellar mass, star
formation, dust and history.

Part 1, assemble(ra, dec): GALEX FUV NUV, SDSS u (model colour carried to the Legacy Surveys total), Legacy Surveys g r (i) z
and forced unWISE W1-W4 from one Tractor model, Pan-STARRS Kron grizy where Legacy Surveys has nothing, 2MASS XSC J H Ks.
Every flux comes out in microjansky, AB, Milky Way dust removed; each conversion is applied ONCE and written in the ledger
(Vega to AB, SDSS u to AB, transmission or coefficient x E(B-V)_SFD98, aperture or total).  Error floors are added in
quadrature.  Negative fluxes are kept.  A band that could not be asked, is not covered or has no source is a row with a
status, never a silent gap.  checks() says whether every band means the same galaxy and the same light.
Part 2, fit(phot, z_hel, z_cmb): a grid of composite stellar populations (3,000 histories drawn from Bagpipes' continuity
prior, or a delayed-tau grid) x 6 metallicities x A_V (x the UV slope of the attenuation curve when the galaxy is
seen below rest 0.3 micron) on Bagpipes' own BC03-MILES Kroupa SSPs with its Cloudy nebular emission (logU -3) scaled to the lines of
real galaxies (gas='sdss', GAS_SDSS), amplitude marginalised
with a Gaussian approximation. About 0.15 s per galaxy with a free UV slope (kc13 dust), 0.04 s without. Three optional extra data:
  ir='auto' (default): the dust luminosity of every model (light absorbed = light emitted) against L_TIR from W4 or W3
  (Cluver+17, K-corrected, stellar part removed; ir_luminosity) - a measurement, an upper limit, or off for AGN colours;
  indices={...}: Dn4000, HdA, HgA, Hb, [MgFe]' with errors (spectral_indices() or MPA-JHU), modelled from band integrals of
  the same SSPs (index_grid; composites add linearly in the band integrals) at the galaxy's velocity dispersion;
  prior='population': GSWLC-X2's p(log sSFR | log M) replaces the history family's own sSFR prior; the default prior='auto' does so,
  with two more priors, where no red light sees the galaxy.
The gas light counts: with Bagpipes' own strength star-forming galaxies had lines 1.5 to 5 times too strong, and Lyman alpha made
20-30 % of the FUV above z 0.12.  gas='cloudy' gives that light back (Bagpipes has no switch for it: fit_bagpipes keeps it).
Rubin, Roman and Euclid: LSST ugrizy, the eight Roman WFI bands and Euclid VIS Y J H are in BANDS (lsst_measurements reads a Rubin Object row, euclid_measurements a MER row),
add_band() registers any other filter, fit_pz() takes a redshift distribution instead of a redshift, same_footing() says whether the
masses of one sample mean the same at every redshift.
Every result carries flags, a grade per quantity ('ok', 'weak' = mostly prior, 'bad' = do not use) and, by default,
statistical and systematic errors separately (<key>_sys, <key>_p16_tot ...).  fit_bagpipes() runs Bagpipes itself with the
continuity settings checked here (optional dependency, ~7 min per galaxy on one core).
fibre_photometry() gives SDSS fibre fluxes (3" or 2"), to fit the same light as a spectrum's indices.

Units and conventions: fluxes microJy (1 nanomaggy = 3.631 microJy); masses log10 Msun, Kroupa (2001) IMF, mass in LIVING
stars (Bagpipes' stellar_mass; remnants would add ~0.1 dex for an old population); SFR averaged over 100 Myr, Msun/yr;
ages in Gyr: age_mw = formed-mass-weighted, age_lw = rest SDSS-r light-weighted (unattenuated); A_V in mag (Calzetti 2000,
Bagpipes' extension); L_TIR and dust luminosities log10 Lsun (3-1100 micron).  Distances: D_L = (1 + z_hel) D_M(z_cmb),
flat LCDM H0 70, Om 0.3 (sky.COSMO); z_hel maps wavelengths; z_cmb left out is z_hel moved to the CMB frame at the photometry's
position.  No error of fit() holds the peculiar velocity (300 km/s: 0.09 dex in log M at z 0.01, 0.03 at 0.03; bigphot.fit
adds it).  GSWLC-X2 is Chabrier: add ~+0.03 dex to compare with Kroupa
(+0.034 in the numbers below); MPA-JHU DR8 is Kroupa.  Ages from fibre photometry + indices refer to the light in the fibre.

Defaults: ir='auto' and systematics=True.  ir='off', systematics=False give a plain photometric fit.

Lessons (checks on REAL galaxies; docs/VALIDATION.md; development half for every choice, the other half for the numbers below):
- Masses from 446 REAL SDSS galaxies (z 0.01-0.30) found by position: -0.07 dex against GSWLC-X2 (+0.034 to Kroupa; -0.04
  without GALEX, -0.09 without the infrared term), NMAD 0.09; +0.05 against MPA-JHU.  Where young stars dominate the light (sSFR > 1e-9 / yr)
  masses are 0.25-0.45 dex low (flag young_light; extra 0.4 dex error).  Delayed-tau masses are 0.14 dex lower and scatter
  twice as much: a delayed-tau history cannot hold an old population and a young one at once.
- GALEX UV is fainter than a Calzetti curve extrapolates from the optical: dust='auto' frees the UV slope when GALEX
  detects the galaxy (sSFR scatter 0.50 -> 0.28 dex), and also when another band sees it below rest 0.3 micron.  The second
  rule touches 27 of the 446 SDSS galaxies (z 0.19-0.28, SDSS u but no GALEX detection): log M moves by -0.02 dex in the median, for 24 by less than its
  error, and their SFR comes nearer to GSWLC (offset -0.68 -> -0.15 dex, SD 0.80 -> 0.60).  The other three (a blend and two red galaxies with
  wide errors) fall by 0.4-0.6 dex, because a free slope also allows young stars behind dust.  A UV non-detection is a limit, not a
  passive vote; a source that the quality cuts leave out is neither (galex_measurements).
- The infrared term: star-forming SFR scatter against GSWLC 0.25 -> 0.22 dex with GALEX and 0.27 -> 0.22 without it;
  against MPA-JHU 0.30 -> 0.26 and 0.26 -> 0.23; against extinction-corrected H-alpha sSFR inside MaNGA bundles (Pipe3D,
  139 star-forming galaxies, no SED fit in the reference) 0.42 -> 0.22 and 0.45 -> 0.29, offset +0.19 dex (whole galaxy
  against the bundle's 1.5-2.5 r_e, not corrected).  Cluver's L_TIR sits 0.3 dex above the Herschel-calibrated GSWLC-2 scale
  of these galaxies (IR_ZERO_POINT -0.3, set on the development half; without it SFRs came out 0.2 dex high).  W4 is
  rarely detected below z 0.1 and forced W4 fluxes are often not the galaxy's (W4/W1 of 50-200 with W3 undetected): W4 is
  used only with a detected W3 and a dust-like W4/W3; W3 carries the term for most galaxies (PAH: 0.10 dex added).  Old
  stars heat dust too: a passive galaxy's W3/W1 up to 0.8 is not counted as star formation (OLD_DUST_PER_W1).  Doubling
  the dust around young stars (birth clouds) did not remove the offset and is not used.
- The population prior narrows main-sequence sSFR (0.21 -> 0.19 dex without GALEX) but pulls unusual galaxies toward
  common ones: starbursts down 0.15-0.2 dex, green-valley galaxies toward the passive peak; it is GSWLC's own
  distribution, so agreement with GSWLC on passive galaxies is partly by construction.  Off by default.
- Ages: the history family sets the age scale.  Fibre ugriz alone: continuity - delayed +0.34 dex (NMAD 0.29); with the
  indices +0.25 (NMAD 0.10) and the statistical width halves (0.22 -> 0.11 dex).  Fibre ages with indices: +0.02 against
  Gallazzi+05 (NMAD 0.12), 0.17 dex younger than Firefly; Gallazzi and Firefly differ by 0.16 (NMAD 0.29) themselves.  The
  age error adds half the difference to a fit with the other family (family_age_dex) and 0.10 dex.  Total-light ages
  without a spectrum remain a ranking within one family.
- Large galaxies (SGA): Tractor totals were 0.20 mag fainter than curve-of-growth totals in r (0.27 g, 0.11 z) and their
  colours centre-weighted.  Broken input gives numbers: M101 and NGC 1316 as assembled fitted log M 5.3 and log SFR +2.3;
  both now grade 'bad' (chi2, colour-based mass check).  Grades on 446 good galaxies: 18 masses 'bad', 4 of them within
  0.2 dex of GSWLC (false alarms ~1 %).
- z 0.2-2.5 (REAL COSMOS2020 galaxies, i < 25, their photometric redshifts): u, HSC grizy and UltraVISTA YJHKs give log M
  -0.08 to +0.06 dex from LePhare in every redshift bin (NMAD 0.08-0.13; EAZY lies 0.2-0.4 higher).  Without the near infrared the
  same galaxies come out +0.03 (z 0.35), +0.16 (0.65), +0.25 (0.95), +0.32 (1.25), +0.26 (1.8) and +0.46 (2.2) dex heavier, more than
  their statistical errors above z 0.5: the prior on the history decides where no band sees the old stars (flag no_red_band; logm_sys then
  holds half the difference of the two history families).  The size follows the reddest rest wavelength (RED_SHIFT_DEX), so it
  fakes an evolution of the masses of a sample: run same_footing().  P(log M > 10) is then 0.12 too high on average (with J and H 0.01), and a wider
  error does not cure it.  All this is prior='flat'.  The default prior='auto' cures it: 0.00 +- 0.03 dex up to z 2, P(log M > 10) right on average (0.298 for 0.298).  The cause is the continuity
  prior: it expects as many stars formed in the first Gyr as in the last, and no band contradicts it.  SYNTHETIC galaxies at z 0.8-1.2 with delayed histories
  give 'flat' the same +0.25 dex, those drawn from the continuity prior 0.00 to 0.04 (and 'optical' -0.1 to -0.2 dex).  The dust prior alone
  takes off 25 to 40 % of the shift, the sSFR prior alone 10 to 20 %, delayed histories alone most of it, but with twice the wrong classes at log M 10 or so.  With one band at 1.25 micron the continuity fit is within 0.05 up to z 1.1, with two (1.25, 1.65) up to z 2.
- young_light: beyond z 0.1 its limit rises with the main sequence (young_light_limit).  A fixed limit marked 28 % (z 0.65) to 93 % (z 2.2) of the
  star-forming COSMOS2020 galaxies, whose masses agree with LePhare as well as those of the others; now 0 to 4 %, and those lie 0.1 to 0.25 dex low.
- z 0.1-1 (COSMOS, Legacy Surveys g r i z + W1-W4, no UV): masses within the 0.23 dex disagreement of COSMOS2020's two
  catalogues (EAZY -0.0 to -0.19, LePhare +0.10 to +0.16), NMAD 0.10-0.17; measure.stellar_mass (Taylor+11 g - i) agrees
  with fit() to 0.06 NMAD below z 0.5 (0.1 dex lower below z 0.3) but scatters 0.2-0.26 dex above z 0.5, where rest i
  lies beyond the z band; use fit() there.
"""
from __future__ import annotations

import io
import json
import time
import warnings
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr, ndtri

from . import frames, query, sedgrids, sky
from ._arrays import floats
from .hostparams import age_universe_gyr, passive_threshold
from .measure import DATA, load_filter

UJY_PER_NMGY = 3.631
LSUN_CGS, C_AA, MPC_CM = 3.828e33, 2.99792458e18, 3.0856776e24
FILTER_FILE = DATA / "hostsed_v1" / "filters.npz"      # GALEX, SDSS u z, 2MASS, Pan-STARRS1, LSST, Roman, Euclid; the rest are in filters_speclite_0.20


# ------------------------------------------------------------------ bands
@dataclass(frozen=True)
class Band:
    filt: str          # filter curve (package speclite folder or the grid file)
    mw: str | float | None     # key of the A_band / E(B-V)_SFD98 coefficient, or its value; None: not known
    floor: float       # fractional error floor added in quadrature (calibration + model)
    fit: bool          # enters the stellar-population fit by default
    lam_um: float      # nominal wavelength, micron


# A / E(B-V)_SFD98 for GALEX in the Legacy Surveys convention.
# Wyder+07 would give 8.24 / 8.20: the NUV sits on the 2175 A bump, so the coefficient depends on the law; the 10 % UV floor
# covers E(B-V) 0.05.  Other bands: frames.A_PER_EBV_SFD.
GALEX_A_PER_EBV = {"galex_fuv": 6.793, "galex_nuv": 6.620}
TWOMASS_VEGA_TO_AB = {"2mass_j": 0.894, "2mass_h": 1.374, "2mass_ks": 1.840}      # Cohen+03 zero points 1594, 1024, 666.7 Jy
SDSS_AB_OFFSET = {"u": -0.04, "g": 0.0, "r": 0.0, "i": 0.0, "z": 0.02}             # m_AB = m_SDSS + offset
SDSS_SOFTENING = {"u": 1.4e-10, "g": 0.9e-10, "r": 1.2e-10, "i": 1.8e-10, "z": 7.4e-10}   # asinh b (Lupton+99), in units of 3631 Jy

# Floors for calibration and model (5 % optical and W1/W2, 10 % UV and u, 15/20 % W3/W4).
BANDS = {
    "galex_fuv": Band("galex-fuv", "galex_fuv", 0.10, True, 0.1528), "galex_nuv": Band("galex-nuv", "galex_nuv", 0.10, True, 0.2271),
    **{f"sdss_{b}": Band(f"sdss2010-{b}", f"sdss_{b}", 0.10 if b == "u" else 0.05, True, w) for b, w in zip("ugriz", (0.3551, 0.4686, 0.6166, 0.7480, 0.8932))},
    **{f"decam_{b}": Band(f"decamDR1-{b}", f"decam_{b}", 0.05, True, w) for b, w in zip("griz", (0.4800, 0.6420, 0.7820, 0.9170))},
    "bass_g": Band("BASS-g", "decam_g", 0.05, True, 0.4770), "bass_r": Band("BASS-r", "decam_r", 0.05, True, 0.6420),
    "mzls_z": Band("MzLS-z", "decam_z", 0.05, True, 0.9170),
    **{f"ps1_{b}": Band(f"ps1-{b}", f"ps1_{b}", 0.05, True, w) for b, w in zip("grizy", (0.4810, 0.6170, 0.7520, 0.8660, 0.9620))},
    "2mass_j": Band("twomass-J", "2mass_j", 0.10, False, 1.235), "2mass_h": Band("twomass-H", "2mass_h", 0.10, False, 1.662),
    "2mass_ks": Band("twomass-Ks", "2mass_k", 0.10, False, 2.159),
    "wise_w1": Band("wise2010-W1", "wise_w1", 0.05, True, 3.40), "wise_w2": Band("wise2010-W2", "wise_w2", 0.05, True, 4.60),
    "wise_w3": Band("wise2010-W3", "wise_w3", 0.15, False, 12.0), "wise_w4": Band("wise2010-W4", "wise_w4", 0.20, False, 22.0),
    **{f"lsst_{b}": Band(f"lsst2023-{b}", f"lsst_{b}", 0.10 if b == "u" else 0.05, True, w) for b, w in zip("ugrizy", (0.3706, 0.4786, 0.6208, 0.7549, 0.8675, 0.9751))},
    **{f"roman_{b}": Band(f"roman-{b.upper()}", f"roman_{b}", 0.05, True, w) for b, w in
       zip(("f062", "f087", "f106", "f129", "f146", "f158", "f184", "f213"), (0.629, 0.870, 1.057, 1.290, 1.438, 1.575, 1.839, 2.123))},
    **{f"euclid_{b.lower()}": Band(f"euclid-{b}", f"euclid_{b.lower()}", 0.05, True, w) for b, w in zip(("VIS", "Y", "J", "H"), (0.725, 1.080, 1.364, 1.768))},
}
_ADDED = {}                    # filter curves of add_band: name -> (wavelength in A, photon response)
_TO_ANGSTROM = {"Angstrom": 1.0, "nm": 10.0, "micron": 1e4}


def add_band(name, wavelength, response, *, unit, mw=None, floor=0.05, fit=True):
    """Make a filter known to combine(), fit() and model_photometry() for this Python session.

    wavelength, response: the total PHOTON response (any scale) at increasing wavelengths; unit 'Angstrom', 'nm' or 'micron'.
    For an energy response divide by the wavelength first.  mw: A_band / E(B-V)_SFD98, needed only where a flux comes without a Milky Way
    transmission.  floor: fractional error floor.  fit: enters the fit by default.  Fluxes are AB microJy like all others
    (1 nJy = 0.001 microJy).  LSST (lsst_u ... lsst_y), Roman (roman_f062 ... roman_f213) and Euclid (euclid_vis, _y, _j, _h) are there already.
    A band that sncandler has keeps its curve: ValueError.  Adding your own band again replaces it."""
    if name in BANDS and name not in _ADDED:
        raise ValueError(f"{name} is one of sncandler's own bands: choose another name")
    if unit not in _TO_ANGSTROM:
        raise ValueError(f"unit: one of {tuple(_TO_ANGSTROM)}")
    w, r = floats(wavelength) * _TO_ANGSTROM[unit], floats(response)
    if w.ndim != 1 or w.shape != r.shape or len(w) < 3 or not (np.isfinite(w).all() and np.isfinite(r).all() and (np.diff(w) > 0).all()):
        raise ValueError("give one finite response per wavelength, at increasing wavelengths")
    if (r < 0).any() or not r.max() > 0:
        raise ValueError("the response must be non-negative and somewhere positive")
    if not w[-1] > 1000.0:
        raise ValueError(f"the filter ends at {w[-1]:g} Angstrom: check the unit")
    if not (np.isfinite(floor) and floor >= 0) or (mw is not None and not (np.isfinite(mw) and mw >= 0)):
        raise ValueError("floor and mw must be finite and non-negative")
    r = np.where(r > 1e-3 * r.max(), r, 0.0) / r.max()                # traces far from the band would ask for wavelengths the models lack
    on = np.flatnonzero(r > 0)
    cut = slice(max(on[0] - 1, 0), on[-1] + 2)
    w, r = w[cut], r[cut]
    BANDS[name] = Band("added:" + name, None if mw is None else float(mw), float(floor), bool(fit),
                       float(np.sqrt(np.trapezoid(r * w, w) / np.trapezoid(r / w, w)) * 1e-4))
    _ADDED[name] = (w, r)
    return BANDS[name]


def mw_coefficient(band):
    b = BANDS[band].mw
    if b is None:
        raise ValueError(f"{band} has no Milky Way coefficient: give the flux its mw_transmission (1.0 if the dust is already removed), or add_band(mw=)")
    if not isinstance(b, str):
        return float(b)
    return GALEX_A_PER_EBV[b] if b in GALEX_A_PER_EBV else frames.A_PER_EBV_SFD[b]


# ------------------------------------------------------------------ units
def nmgy_to_ujy(flux, ivar=None):
    """Nanomaggies (AB, zero point 22.5) to microJy; ivar (nmgy^-2) to a 1-sigma error (nan where ivar <= 0).  Negatives kept."""
    f = floats(flux) * UJY_PER_NMGY
    if ivar is None:
        return f
    iv = floats(ivar)
    with np.errstate(divide="ignore", invalid="ignore"):
        return f, np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1.0)), np.nan) * UJY_PER_NMGY


def abmag_to_ujy(mag, err=None):
    """AB magnitude to microJy (positive by construction); error linearised."""
    f = 10 ** (-0.4 * (floats(mag) - 23.9))
    return f if err is None else (f, f * floats(err) * np.log(10) / 2.5)


def sdss_asinh_to_ujy(mag, err, band):
    """SDSS asinh magnitude ('luptitude', Lupton+99) to microJy on the SDSS system (apply SDSS_AB_OFFSET separately).
    f / f0 = 2 b sinh(-m ln10 / 2.5 - ln b); keeps faint and negative fluxes that a Pogson conversion would distort."""
    b, k = SDSS_SOFTENING[band], np.log(10) / 2.5
    x = -k * floats(mag) - np.log(b)
    return 3631e6 * 2 * b * np.sinh(x), 3631e6 * 2 * b * np.cosh(x) * k * floats(err)


def colour_transfer_total(flux_target_model, flux_anchor_model, flux_anchor_total, err_target_model=None, err_anchor_model=None,
                          err_anchor_total=None):
    """Total in a band measured only in a matched model aperture: F_t = F_anchor,total x f_t,model / f_anchor,model.
    Errors of the three terms in quadrature (relative). Both anchor fluxes must be positive. The target may be negative.
    Returns (F, err)."""
    ft, fa, Fa = float(flux_target_model), float(flux_anchor_model), float(flux_anchor_total)
    if not (np.isfinite(ft) and np.isfinite(fa) and np.isfinite(Fa)) or fa <= 0 or Fa <= 0:
        return np.nan, np.nan
    F = Fa * ft / fa
    if err_target_model is None:
        return F, np.nan
    rel2 = (float(err_anchor_model) / fa) ** 2 + (float(err_anchor_total) / Fa) ** 2
    return F, float(np.sqrt((Fa / fa) ** 2 * float(err_target_model) ** 2 + F ** 2 * rel2))


# ------------------------------------------------------------------ one band from one catalogue
@dataclass
class Measurement:
    """One band from one catalogue, converted to microJy but NOT yet moved to AB or cleaned of Milky Way dust.
    status: 'ok' (a flux, maybe negative), 'limit' (no detection where the survey looked: `limit` = 1-sigma flux),
    'not_covered', 'no_match', 'no_data', 'source_down', 'rejected' (a rule said no; reason in flags)."""
    band: str
    flux: float
    err: float
    source: str
    aperture: str
    mw_transmission: float | None = None     # released transmission; None: coefficient x E(B-V)_SFD98
    ab_offset: float = 0.0                    # m_AB - m_native
    status: str = "ok"
    limit: float = np.nan
    flags: dict = field(default_factory=dict)


def missing(bands, status, source, why=""):
    return [Measurement(b, np.nan, np.nan, source, "", status=status, flags={"why": why} if why else {}) for b in bands]


def combine(measurements, ebv_sfd, floors=None, fit=None):
    """Measurements to one table: AB offset once, Milky Way once (released transmission, else coefficient x E(B-V)_SFD98,
    never both), floors in quadrature after both.  Returns (table, ledger).

    table columns: band, flux, err (statistical), err_total, limit (1-sigma, non-detections), status, fit, source, aperture,
    floor, mw_mag, ab_offset, lam_um, flags.  A duplicate band raises; a non-finite 'ok' flux becomes 'dropped_nonfinite'.
    """
    floors, fit = floors or {}, fit or {}
    rows, ledger, seen = [], [], set()
    for m in measurements:
        if m.band not in BANDS:
            raise ValueError("unknown band " + m.band)
        if m.band in seen:
            raise ValueError("duplicate measurement for band " + m.band)
        seen.add(m.band)
        b = BANDS[m.band]
        fin, ein, lin = (floats(x).item() for x in (m.flux, m.err, m.limit))
        st = m.status
        if ((st == "ok" and not (np.isfinite(fin) and np.isfinite(ein) and ein > 0)) or
                (st == "limit" and not (np.isfinite(lin) and lin > 0))):
            st = "dropped_nonfinite"
        step = dict(band=m.band, source=m.source, aperture=m.aperture, flux_in=fin, err_in=ein, limit_in=lin, status=st)
        f = e = lim = np.nan
        mw = np.nan
        if st in ("ok", "limit"):
            s = 10 ** (-0.4 * m.ab_offset)
            t = floats(m.mw_transmission).item()
            if np.isfinite(t):
                step["mw"] = dict(kind="released_transmission", transmission=t)
            else:
                c = mw_coefficient(m.band)
                t = 10 ** (-0.4 * c * float(ebv_sfd))
                step["mw"] = dict(kind="coefficient", a_per_ebv_sfd=c, ebv_sfd=float(ebv_sfd), transmission=t)
            if not (0 < t <= 1):
                raise ValueError(f"Milky Way transmission {t} for {m.band}")
            mw = -2.5 * np.log10(t)
            f, e, lim = fin * s / t, ein * s / t, lin * s / t
            step.update(ab_offset_mag=m.ab_offset, flux_out=f, err_out=e, limit_out=lim)
        fl = floors.get(m.band, b.floor)
        if not (np.isfinite(fl) and fl >= 0):
            raise ValueError(f"need a finite nonnegative error floor for {m.band}")
        et = float(np.hypot(e, fl * abs(f))) if st == "ok" else (lim if st == "limit" else np.nan)
        step.update(floor_frac=fl, err_total_out=et)
        ledger.append(step)
        rows.append(dict(band=m.band, flux=f, err=e, err_total=et, limit=lim, status=st, fit=bool(fit.get(m.band, b.fit)) and st in ("ok", "limit"),
                         source=m.source, aperture=m.aperture, floor=fl, mw_mag=mw, ab_offset=m.ab_offset, lam_um=b.lam_um, flags=json.dumps(m.flags, default=str)))
    return pd.DataFrame(rows), ledger


@dataclass
class Photometry:
    """assemble()'s result: table (one row per band asked), ledger (every conversion), checks, host (the matched source)."""
    table: pd.DataFrame
    ledger: list
    checks: dict
    host: dict

    def to_json(self):
        return json.dumps(dict(table=self.table.to_dict("list"), ledger=self.ledger, checks=self.checks, host=self.host), default=_jsonable)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        return cls(pd.DataFrame(d["table"]), d["ledger"], d["checks"], d["host"])


def _jsonable(x):
    return x.item() if hasattr(x, "item") else str(x)


def _z_cmb(phot, z_hel, z_cmb=None):
    """(z_cmb, known): the given one, else z_hel moved to the CMB frame at the photometry's position, else z_hel itself with known
    False (the solar motion then puts up to 0.11 dex into log M at z 0.01 and 0.02 at 0.05, with the CMB dipole's sign)."""
    if z_cmb is not None:
        return z_cmb, True
    h = phot.host or {} if isinstance(phot, Photometry) else {}
    if np.isfinite(_num(h, "ra")) and np.isfinite(_num(h, "dec")):
        return frames.zcmb(float(z_hel), float(h["ra"]), float(h["dec"])), True
    return z_hel, False


def _usable(T):
    """Which rows the likelihood can take: 'ok' needs a finite flux and a positive error, 'limit' a positive limit."""
    f, e, l = (pd.to_numeric(T[c], errors="coerce").to_numpy(float) if c in T else np.full(len(T), np.nan) for c in ("flux", "err_total", "limit"))
    pos = lambda x: np.isfinite(x) & (x > 0)
    return np.where(T.status == "ok", np.isfinite(f) & pos(e), (T.status != "limit") | pos(l))


def _selected(T, bands):
    """Select one row per band for a stellar fit, including tables read back from a CSV file."""
    choose = T.band.isin(bands) if bands is not None else T.fit.isin([True, "True", "true", "1"])
    use = T[choose & T.status.isin(["ok", "limit"])]
    unknown = sorted(set(use.band) - set(BANDS))
    if unknown:
        raise ValueError(f"unknown bands {', '.join(map(str, unknown))}: give them a filter curve with hostsed.add_band")
    repeated = use.band[use.band.duplicated()].unique()
    if len(repeated):
        raise ValueError(f"duplicate measurements for {', '.join(repeated)}: provide one flux or limit per band")
    return use


def _transfers(table):
    """Positions of SDSS model colours tied to a Tractor total, including older tables."""
    result = {}
    for i, row in enumerate(table.itertuples(index=False)):
        flags = getattr(row, "flags", None)
        if isinstance(flags, str) and "anchor" in flags:
            flags = json.loads(flags)
        if isinstance(flags, dict) and flags.get("anchor"):
            result[i] = flags
        elif str(getattr(row, "source", "")).startswith("SDSS_DR17_model_x_"):
            result[i] = {"anchor": row.source.removeprefix("SDSS_DR17_model_x_")}
    return result


def _withhold(table, bands, checks=None):
    """Remove direct measurements, transferred colours using them, and corresponding quality checks."""
    held = set(bands)
    if not held:
        return table, checks
    drop = table.band.isin(held).to_numpy(copy=True)
    for i, meta in _transfers(table).items():
        if meta["anchor"] in held or "sdss_r" in held:
            drop[i] = True
    if checks:
        checks = dict(checks)
        if held & {"wise_w1", "wise_w2"}:
            checks.pop("w1_minus_w2_vega", None)
        for survey in ("sdss", "ps1"):
            if held & {"decam_r", "bass_r", survey + "_r"}:
                method = "cmodel" if survey == "sdss" else "kron"
                checks.pop(f"r_tractor_minus_{survey}_{method}_mag", None)
    return table[~drop], checks


def flux_covariance(detections):
    """Covariance in squared microJy in the input table's row order, for status='ok' rows of one galaxy.

    The diagonal already includes each colour transfer's error and independent band floors. Off-diagonals
    propagate a shared Tractor r total and the SDSS model r denominator to first order. Keep the flags column
    from combine(). Other instrumental, calibration and aperture correlations are unknown here.
    """
    T = detections
    if T.band.duplicated().any() or not (T.status == "ok").all():
        raise ValueError("pass one measured flux per band, without limits")
    flux, err = floats(T.flux), floats(T.err_total)
    if not (np.isfinite(flux) & np.isfinite(err) & (err > 0)).all():
        raise ValueError("flux covariance needs finite fluxes and positive finite errors")
    C = np.diag(err ** 2)
    transfers = _transfers(T)
    if not transfers:
        return C
    where = {b: i for i, b in enumerate(T.band)}
    # Columns are responses to a one-sigma fluctuation in the named measurement.
    shared = {}
    for i, meta in transfers.items():
        name = meta["anchor"]
        if T.band.iloc[i] == "sdss_r" or name == T.band.iloc[i]:
            raise ValueError("a transferred r/r colour duplicates its anchor. Reassemble the photometry")
        j = where.get(name)
        response = shared.setdefault(name, np.zeros(len(T)))
        frac = meta.get("anchor_err_frac")
        if j is not None:
            if frac is None and "err" in T and flux[j] > 0:
                frac = float(T.err.iloc[j]) / flux[j]
            if frac is None or not np.isfinite(frac) or frac < 0:
                raise ValueError("missing statistical error of the shared anchor. Reassemble the photometry")
            response[j] = flux[j] * frac
        if len(transfers) > 1 and (frac is None or "model_r_err_frac" not in meta):
            raise ValueError("multiple SDSS colour transfers need shared r errors. Reassemble the photometry")
        if frac is not None:
            response[i] = flux[i] * frac
        if "model_r_err_frac" in meta:
            shared.setdefault("sdss_model_r", np.zeros(len(T)))[i] = -flux[i] * meta["model_r_err_frac"]
    J = np.column_stack(list(shared.values()))
    common = J @ J.T
    if not np.isfinite(common).all() or (common.diagonal() > err ** 2 * (1 + 1.e-10)).any():
        raise ValueError("shared flux errors exceed the total errors. Check colour-transfer flags and units")
    np.fill_diagonal(common, 0.)
    return C + common


# ------------------------------------------------------------------ catalogue readers (offline: rows in, measurements out)
def _num(row, k):
    try:
        v = floats(row[k]).item()
    except (KeyError, TypeError, ValueError, IndexError):
        return np.nan
    return v


def tractor_measurements(row, bands=("g", "r", "i", "z", "w1", "w2", "w3", "w4")):
    """Legacy Surveys Tractor row (DR9/DR10/DR11 column names) to Measurements: one model total for every band, WISE forced
    photometry included (catalogue WISE fluxes are already AB).  Releases in sky.LS_NORTH_RELEASES are BASS/MzLS (no i band), every
    other one is DECam: 9010 is DR9 SOUTH (read as north, an old galaxy's log M comes out 0.02-0.06 dex low)."""
    north = np.isfinite(_num(row, "release")) and int(_num(row, "release")) in sky.LS_NORTH_RELEASES
    names = {"g": "bass_g" if north else "decam_g", "r": "bass_r" if north else "decam_r", "i": None if north else "decam_i",
             "z": "mzls_z" if north else "decam_z", "w1": "wise_w1", "w2": "wise_w2", "w3": "wise_w3", "w4": "wise_w4"}
    src = f"LS_tractor_release_{int(_num(row, 'release')) if np.isfinite(_num(row, 'release')) else 'unknown'}"
    out = []
    for b in bands:
        band = names[b]
        if band is None:
            continue
        f, iv, t, n = (_num(row, k + b) for k in ("flux_", "flux_ivar_", "mw_transmission_", "nobs_"))
        if not np.isfinite(_num(row, "flux_" + b)) or not iv > 0 or (np.isfinite(n) and n <= 0):
            out += missing([band], "no_data", src, "no exposure or ivar <= 0")
            continue
        fl = {k: _num(row, f"{k}_{b}") for k in ("fracflux", "fracmasked", "fracin", "nobs", "rchisq") if np.isfinite(_num(row, f"{k}_{b}"))}
        fu, eu = nmgy_to_ujy(f, iv)
        out.append(Measurement(band, float(fu), float(eu), src, "tractor_model_total", t if np.isfinite(t) else None, 0.0, "ok", flags=fl))
    return out


def sga_measurements(ell, north, aperture="AP04", norm_band="R", bands=("FUV", "NUV", "G", "R", "I", "Z", "W1", "W2", "W3", "W4"),
                     max_norm_err=0.3, min_aperture_fraction=0.5, fallback_norm_err=0.2):
    """Siena Galaxy Atlas ellipse products (a dict with FLUX_AP04_<b>, FLUX_ERR_AP04_<b>, COG_MTOT_<b>, COG_MTOT_ERR_<b>,
    MW_TRANSMISSION_<b>): matched-aperture colours scaled to the curve-of-growth total in one band.
    The common normalisation error is NOT put on the bands (it would erase the colours): it is returned as norm_mag_err and
    belongs to the mass only.  Fallback (failed or far COG): aperture = total, norm_mag_err 0.2 mag.  Returns (meas, info)."""
    opt = {"G": "bass_g" if north else "decam_g", "R": "bass_r" if north else "decam_r", "I": None if north else "decam_i",
           "Z": "mzls_z" if north else "decam_z", "FUV": "galex_fuv", "NUV": "galex_nuv", "W1": "wise_w1", "W2": "wise_w2", "W3": "wise_w3", "W4": "wise_w4"}
    fap, mcog, ecog = (ell.get(k) for k in (f"FLUX_{aperture}_{norm_band}", f"COG_MTOT_{norm_band}", f"COG_MTOT_ERR_{norm_band}"))
    if fap is None or not np.isfinite(fap) or fap <= 0:
        return [], {}
    cog_ok = mcog is not None and np.isfinite(mcog) and ecog is not None and np.isfinite(ecog) and ecog <= max_norm_err
    scale = 10 ** (-0.4 * (mcog - 22.5)) / fap if cog_ok else np.nan
    if cog_ok and 1 / scale >= min_aperture_fraction:
        mode, nerr = "cog_" + norm_band.lower(), float(ecog)
    else:
        mode, nerr, scale = "aperture_fallback", float(fallback_norm_err), 1.0
    out = []
    for b in bands:
        band = opt.get(b)
        f, e = ell.get(f"FLUX_{aperture}_{b}"), ell.get(f"FLUX_ERR_{aperture}_{b}")
        if band is None or f is None or e is None or not (np.isfinite(f) and np.isfinite(e) and e > 0):
            continue
        t = ell.get("MW_TRANSMISSION_" + b)
        out.append(Measurement(band, float(nmgy_to_ujy(f * scale)), float(nmgy_to_ujy(e * scale)), "SGA_ap_colour_cog_norm",
                               f"matched_{aperture}_scaled_to_COG_{norm_band}", None if t is None else float(t), 0.0, "ok",
                               flags={"fmasked": ell.get(f"FMASKED_{aperture}_{b}")}))
    return out, dict(norm_scale=float(scale), aperture_fraction=float(1 / scale), norm_mag_err=nerr, norm_mode=mode)


# 5-sigma point-source depths of GALEX against exposure (Morrissey+07: AIS 100 s, MIS 1,500 s, DIS 30,000 s)
GALEX_DEPTH = {"galex_fuv": (19.9, 22.6, 24.8), "galex_nuv": (20.8, 22.7, 24.4)}


def galex_limit(band, exptime, size_arcsec=0.0, psf_arcsec=3.0):
    """Approximate 1-sigma flux limit (microJy) of an undetected galaxy: Morrissey+07 depths interpolated in log exposure,
    scaled by the aperture radius 2 r_half over the PSF radius.  Order-of-magnitude only; flagged 'limit_approx'."""
    m5 = np.interp(np.log10(max(exptime, 1.0)), np.log10([100.0, 1500.0, 30000.0]), GALEX_DEPTH[band])
    return float(10 ** (-0.4 * (m5 - 23.9)) / 5 * max(1.0, 2 * size_arcsec / psf_arcsec))


GALEX_BLEND = 5.0              # arcsec, about the FWHM of the PSF (FUV 4.2, NUV 5.3): a source this near is not separate from the galaxy


def galex_measurements(tab, ra, dec, match_arcsec=3.0, max_fov=0.55, max_artifact=1, size_arcsec=0.0):
    """GALEX GR6/7 (MAST Galex.Catalog rows: one per detection and visit; flux -999 = no detection in that band) to FUV and NUV.

    Per band: detections within match_arcsec (none there: within r_half / 2), fov_radius <= max_fov (deg), artifact flag <=
    max_artifact; the deepest visit wins, in it the detection nearest the position (nuv_mag is MAG_AUTO, a Kron-like total;
    fluxes in microJy).  Else 'limit', a 1-sigma limit from galex_limit, when the band was exposed here: the exposure time of any
    row says so, also of a source seen in the other band only (flux -999).  But a source that these cuts leave out (flagged, at the
    edge of its tile, or up to GALEX_BLEND away) and that is brighter than 3 sigma of that limit was seen: the band is then
    'rejected', no flux and no limit (114 NUV and 88 FUV of 860 REAL positions).  Else 'not_covered'.
    Flags: survey, exptime, sep, n_visits, and 'pieces': other detections within 2 r_half carrying > 10 % of the flux
    (a shredded galaxy: the UV total is then too faint)."""
    out = []
    if tab is None or not len(tab):
        return missing(["galex_fuv", "galex_nuv"], "not_covered", "GALEX_GR67", "no GALEX source within the search radius")
    sep = sky.separation(ra, dec, tab.ra.to_numpy(float), tab.dec.to_numpy(float))
    for band, p in (("galex_fuv", "fuv"), ("galex_nuv", "nuv")):
        f, e = tab[f"{p}_flux"].to_numpy(float), tab[f"{p}_fluxerr"].to_numpy(float)
        t, art, fov = tab[f"{p}_exptime"].to_numpy(float), tab[f"{p}_artifact"].to_numpy(float), tab.fov_radius.to_numpy(float)
        live = (t > 0) & np.isfinite(t)
        seen, exposed = live & (f > -900) & np.isfinite(f), live & (fov >= 0) & (fov <= max_fov)
        good = seen & exposed & (e > 0) & np.isfinite(e) & (art >= 0) & (art <= max_artifact)
        at = sep <= match_arcsec if (good & (sep <= match_arcsec)).any() else sep <= max(match_arcsec, 0.5 * size_arcsec)
        near = good & at
        texp = float(np.max(t[exposed])) if exposed.any() else 0.0
        lim = galex_limit(band, texp, size_arcsec) if texp else 0.0
        left_out = np.where(seen & (f > 3 * lim), sep, np.inf)                    # sources that contradict a limit
        k = int(np.argmin(left_out))
        if near.any():
            i = np.flatnonzero(near)
            k = i[np.lexsort((sep[i], -t[i]))[0]]
            same = good & (np.abs(t - t[k]) < 1e-3) & (tab.survey.to_numpy() == tab.survey.iloc[k]) & (sep <= 2 * max(size_arcsec, 1.5)) & (sep > match_arcsec)
            same[k] = False
            pieces = float(f[same].sum() / f[k]) if same.any() and f[k] > 0 else 0.0
            out.append(Measurement(band, float(f[k]), float(e[k]), "GALEX_GR67_" + str(tab.survey.iloc[k]).strip(), "mag_auto", None, 0.0, "ok",
                                   flags=dict(survey=str(tab.survey.iloc[k]).strip(), exptime=float(t[k]), sep=float(sep[k]), n_visits=int(near.sum()),
                                              artifact=float(art[k]), pieces_flux_frac=pieces)))
        elif left_out[k] <= max(GALEX_BLEND, 0.5 * size_arcsec):
            out += missing([band], "rejected", "GALEX_GR67", f"a source of {f[k]:.3g} microJy lies {sep[k]:.1f}\" away (artifact flag {art[k]:.0f}, {fov[k]:.2f} deg from the "
                           f"tile centre), outside the cuts ({match_arcsec:g}\", {max_artifact}, {max_fov}): no flux, and no limit either")
        elif texp:
            out.append(Measurement(band, np.nan, np.nan, "GALEX_GR67", "limit", None, 0.0, "limit", lim, flags=dict(exptime=texp, limit_approx=True)))
        else:
            out += missing([band], "not_covered", "GALEX_GR67", "this band was not exposed here")
    return out


def sdss_u_rule(phot_source, a_half_arcsec, sdss_sep_arcsec, max_sep=2.0, max_a_half=20.0):
    """May the SDSS u model colour be carried to this host's total?  Only for a Tractor-model total of modest size: not for
    SGA aperture photometry (median pull -1.5 sigma), not beyond a_half 20" (model fluxes shred), not when the
    SDSS match is more than 2" away.  Returns (allowed, reason)."""
    if not np.isfinite(_num({"x": sdss_sep_arcsec}, "x")):
        return False, "no_sdss_match"
    if str(phot_source).startswith("SGA"):
        return False, "sga_aperture_photometry"
    if np.isfinite(_num({"x": a_half_arcsec}, "x")) and float(a_half_arcsec) > max_a_half:
        return False, "large_host"
    if float(sdss_sep_arcsec) > max_sep:
        return False, "sdss_sep"
    return True, "ok"


def sdss_measurements(row, anchor=None, bands="u", transfer_floor=0.05):
    """SDSS PhotoObj row (modelFlux_*, modelFluxIvar_*, cModelFlux_*, nanomaggies on the SDSS system) to Measurements.

    With an anchor (the Legacy Surveys r Measurement of the same host) each band is the SDSS model colour carried to the
    anchor's total (colour_transfer_total, + transfer_floor in quadrature); without one, cModel fluxes (a total).  The AB
    offsets (u -0.04, z +0.02) are applied in combine().  Linear flux columns need no asinh step; for magnitudes use
    sdss_asinh_to_ujy. With an anchor, r/r would only reproduce the anchor and is rejected. Keep flags for
    the shared errors propagated by flux_covariance and for holding out an anchor in fit."""
    out, ar = [], None
    if anchor is not None:
        ar = (_num(row, "modelFlux_r"), _num(row, "modelFluxIvar_r"))
    for b in bands:
        if anchor is not None:
            if b == "r":
                out += missing(["sdss_r"], "rejected", "SDSS_DR17_model", "r/r would duplicate the Tractor r anchor")
                continue
            fu, eu = nmgy_to_ujy(_num(row, f"modelFlux_{b}"), _num(row, f"modelFluxIvar_{b}"))
            fr, er = nmgy_to_ujy(*ar)
            F, E = colour_transfer_total(fu, fr, anchor.flux, eu, er, anchor.err)
            if not (np.isfinite(F) and np.isfinite(E) and E > 0):
                out += missing([f"sdss_{b}"], "no_data", "SDSS_DR17_model", "non-finite colour transfer")
                continue
            out.append(Measurement(f"sdss_{b}", F, float(np.hypot(E, transfer_floor * abs(F))), "SDSS_DR17_model_x_" + anchor.band,
                                   "sdss_model_colour_x_tractor_total", None, SDSS_AB_OFFSET[b],
                                   flags={"anchor": anchor.band, "anchor_err_frac": float(anchor.err / anchor.flux),
                                          "model_r_err_frac": float(er / fr)}))
        else:
            f, e = nmgy_to_ujy(_num(row, f"cModelFlux_{b}"), _num(row, f"cModelFluxIvar_{b}"))
            st = "ok" if np.isfinite(f) and np.isfinite(e) else "no_data"
            out.append(Measurement(f"sdss_{b}", float(f), float(e), "SDSS_DR17_cmodel", "cmodel_total", None, SDSS_AB_OFFSET[b], st))
    return out


SDSS_EXT_PER_EBV_R = 2.751      # SDSS PhotoObj extinction_r / E(B-V)_SFD98 (Schlegel+98 coefficient the catalogue used)


def sdss_fibre_measurements(row, kind="fiber", bands="ugriz"):
    """SDSS PhotoObj fibre fluxes to Measurements: kind 'fiber' (fiberFlux_*, 3" diameter, the SDSS spectrograph's fibre) or
    'fiber2' (fiber2Flux_*, 2", BOSS); both are measured after convolving the image to 2" seeing.  Linear nanomaggies on the SDSS
    system (AB offsets u -0.04, z +0.02 in combine()).  This is the light the spectrum saw: fit it with the spectrum's indices."""
    out = []
    for b in bands:
        f, e = nmgy_to_ujy(_num(row, f"{kind}Flux_{b}"), _num(row, f"{kind}FluxIvar_{b}"))
        ok = np.isfinite(f) and np.isfinite(e) and e > 0
        out.append(Measurement(f"sdss_{b}", float(f) if ok else np.nan, float(e) if ok else np.nan, f"SDSS_DR17_{kind}", f"sdss_{kind}_{3 if kind == 'fiber' else 2}arcsec",
                               None, SDSS_AB_OFFSET[b], "ok" if ok else "no_data"))
    return out


def fibre_photometry(ra=None, dec=None, *, row=None, kind="fiber", ebv_sfd=None, radius=3.0):
    """Photometry of the light inside the spectroscopic fibre (SDSS fiberFlux ugriz, or fiber2 for BOSS), for fit(...,
    indices=...): a fit of the fibre describes the centre, not the galaxy.  Either a PhotoObj row with fiber[2]Flux_* (and
    extinction_r) or a position (SkyServer, nearest galaxy within radius").  E(B-V)_SFD98 from extinction_r / 2.751, else ebv_sfd,
    else IRSA.  Returns Photometry with every band fitted."""
    if row is None:
        cols = ",".join(f"p.{kind}Flux_{b},p.{kind}FluxIvar_{b}" for b in "ugriz")
        sql = (f"SELECT n.distance*60 AS sep, p.objID, p.ra, p.dec, p.extinction_r, {cols} FROM dbo.fGetNearbyObjEq({query._ra(ra)},{dec:.6f},{radius / 60:.5f}) n "
               f"JOIN PhotoObj p ON n.objID = p.objID WHERE p.type = 3 ORDER BY n.distance")
        raw = query.fetch("https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch", {"format": "csv", "cmd": sql},
                          lambda x: "" if x[:6] == b"#Table" else "not a table: " + x[:100].decode("utf-8", "replace"), suffix="csv")
        t = pd.read_csv(io.BytesIO(raw), comment="#", dtype={"objID": "Int64"})
        if not len(t):
            raise ValueError(f"no SDSS galaxy within {radius}\"")
        row = t.iloc[0]
    if ebv_sfd is None:
        ebv_sfd = _num(row, "extinction_r") / SDSS_EXT_PER_EBV_R if np.isfinite(_num(row, "extinction_r")) else query.irsa_ebv(ra, dec)["sfd"]
    table, ledger = combine(sdss_fibre_measurements(row, kind), ebv_sfd, fit={f"sdss_{b}": True for b in "ugriz"})
    return Photometry(table, ledger, {"warnings": [], "ebv_sfd": float(ebv_sfd), "aperture": kind}, {"ra": _num(row, "ra"), "dec": _num(row, "dec")})


def ps1_measurements(row, bands="grizy"):
    """Pan-STARRS DR2 stack row (<b>KronMag, <b>KronMagErr; AB, not dereddened) to Measurements.  Kron magnitudes hold ~90-95 %
    of a galaxy's light (aperture 'kron'): use them where Legacy Surveys has no data, and say so."""
    out = []
    for b in bands:
        m, e = _num(row, f"{b}KronMag"), _num(row, f"{b}KronMagErr")
        if np.isfinite(m) and np.isfinite(e) and e > 0 and m > 0:
            f, fe = abmag_to_ujy(m, e)
            out.append(Measurement(f"ps1_{b}", float(f), float(fe), "PS1_DR2_stack", "kron", None, 0.0))
        else:
            out += missing([f"ps1_{b}"], "no_data", "PS1_DR2_stack", "no Kron magnitude")
    return out


def lsst_measurements(row, bands="ugrizy", flux="cModel"):
    """A row of the Rubin Object table (columns of the DP1 schema: <b>_cModelFlux, <b>_cModelFluxErr in nJy, <b>_cModel_flag) to
    Measurements: flux 'cModel' (default) or 'sersic' (<b>_sersicFlux; one flag for all bands).  Both are totals with one shape per galaxy, AB,
    NOT corrected for Milky Way dust: give combine() the row's ebv (SFD98 scale).  A flagged flux is 'rejected', a negative one is kept.
    The PSF, fixed-aperture and GAaP fluxes are not totals: a mass from them is too low."""
    if flux not in ("cModel", "sersic"):
        raise ValueError("flux: 'cModel' or 'sersic'")
    out, src = [], f"Rubin_Object_{flux}"
    for b in bands:
        f, e = _num(row, f"{b}_{flux}Flux"), _num(row, f"{b}_{flux}FluxErr")
        flags = [k for k in ((f"{b}_cModel_flag",) if flux == "cModel" else ("sersic_unknown_flag", "sersic_no_data_flag")) if _num(row, k) > 0]
        if not (np.isfinite(f) and np.isfinite(e) and e > 0):
            out += missing([f"lsst_{b}"], "no_data", src, "no flux or error")
        elif flags:
            out += missing([f"lsst_{b}"], "rejected", src, ", ".join(flags))
        else:
            out.append(Measurement(f"lsst_{b}", f * 1e-3, e * 1e-3, src, f"{flux}_total"))
    return out


def euclid_measurements(row, ground=None):
    """A row of the Euclid MER catalogue (IRSA euclid_q1_mer_catalogue, euclid_dr1_mer_catalogue_*) to Measurements of VIS, Y, J and H, and with
    ground='decam' (southern fields) of DECam g r i z: flux_<b>_sersic, the totals of one Sersic model in all bands, microJy, AB,
    NOT corrected for Milky Way dust: give combine() E(B-V) on the SFD98 scale (gal_ebv comes from a Planck map).  A band that is saturated or cut by a
    border (flag_<b> 4 or 8) is 'rejected'; near or blended neighbours (1, 2) are named in flags; a negative flux is kept.
    Use DR1: in the first release (Q1) VIS is too faint.  181 REAL Q1 galaxies fitted in g r i z VIS Y J H: Y, J and H agree with the fit to the other bands
    to -0.05 to +0.02 mag, VIS lies 0.12 mag (NMAD 0.03) below at every colour, and so do stars.  In a DR1 field stars lie 0.03 mag off."""
    if ground not in (None, "decam"):
        raise ValueError("ground: None or 'decam' (the other ground bands of the catalogue have no filter curve here)")
    names = {b: f"euclid_{b}" for b in ("vis", "y", "j", "h")} | ({f"{b}_ext_decam": f"decam_{b}" for b in "griz"} if ground else {})
    out, src = [], "Euclid_MER_sersic"
    for c, band in names.items():
        f, e, flag = _num(row, f"flux_{c}_sersic"), _num(row, f"fluxerr_{c}_sersic"), _num(row, f"flag_{c}")
        bits = int(flag) if np.isfinite(flag) and flag > 0 else 0
        if not (np.isfinite(f) and np.isfinite(e) and e > 0):
            out += missing([band], "no_data", src, "no flux or error")
        elif bits & 12:
            out += missing([band], "rejected", src, "saturated" if bits & 4 else "cut by a border")
        else:
            out.append(Measurement(band, f, e, src, "sersic_total", flags={"neighbours": bits} if bits else {}))
    return out


def twomass_measurements(row):
    """2MASS XSC row (VizieR VII/233: J.ext, e_J.ext, ... total extrapolated, Vega) to Measurements; Vega to AB in combine().
    XSC totals are shallow (K < 13.5) and miss low-surface-brightness light: not fitted unless asked (see checks)."""
    out = []
    for b, k in (("j", "J"), ("h", "H"), ("ks", "K")):
        m, e = _num(row, f"{k}.ext"), _num(row, f"e_{k}.ext")
        if np.isfinite(m) and np.isfinite(e) and e > 0:
            f, fe = abmag_to_ujy(m, e)        # Vega magnitudes read as AB here; combine() applies the Vega-to-AB offset once
            out.append(Measurement(f"2mass_{b}", float(f), float(fe), "2MASS_XSC", "ext_total", None, TWOMASS_VEGA_TO_AB[f"2mass_{b}"]))
        else:
            out += missing([f"2mass_{b}"], "no_data", "2MASS_XSC", "no extrapolated total")
    return out


# ------------------------------------------------------------------ the archives (positions go to public services)
def _ls_rows(ra, dec, radius):
    """One Legacy Surveys catalogue including W3, W4 and the Tractor diagnostics."""
    return query.legacy_surveys(ra, dec, radius, all_columns=True)


def galex_catalog(ra, dec, radius=90.0):
    """MAST GALEX GR6/7 catalogue (every survey and visit) within radius arcsec; None when the archive answers with nothing."""
    req = json.dumps({"service": "Mast.Galex.Catalog", "params": {"ra": ra, "dec": dec, "radius": radius / 3600.0}, "format": "json", "pagesize": 2000, "page": 1})
    b = query.fetch("https://mast.stsci.edu/api/v0/invoke", {"request": req},
                    lambda x: "" if b'"status"' in x[:400] and b"COMPLETE" in x[:3000] else "MAST not complete: " + x[:150].decode("utf-8", "replace"), suffix="json", timeout=60)
    d = json.loads(b)
    t = pd.DataFrame(d.get("data", []))
    return t if len(t) else None


def sdss_photometry(ra, dec, radius=3.0):
    """SDSS DR17 PhotoObj galaxies (type 3) within radius arcsec: model, cModel and Petrosian fluxes (nanomaggies) and r sizes."""
    cols = ",".join(f"p.{k}_{b}" for k in ("modelFlux", "modelFluxIvar", "cModelFlux", "cModelFluxIvar") for b in "ugriz")
    sql = (f"SELECT n.distance*60 AS sep, p.objID, p.ra, p.dec, p.type, p.clean, p.petroR50_r, p.petroR90_r, {cols} "
           f"FROM dbo.fGetNearbyObjEq({query._ra(ra)},{dec:.6f},{radius / 60:.5f}) n JOIN PhotoObj p ON n.objID = p.objID WHERE p.type = 3 ORDER BY n.distance")
    raw = query.fetch("https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch", {"format": "csv", "cmd": sql},
                      lambda x: "" if x[:6] == b"#Table" else "not a table: " + x[:100].decode("utf-8", "replace"), suffix="csv")
    t = pd.read_csv(io.BytesIO(raw), comment="#", dtype={"objID": "Int64"})
    return t if "sep" in t else pd.DataFrame()


def ps1_kron(ra, dec, radius=3.0):
    """PS1 DR2 stack sources with Kron and PSF magnitudes and Kron errors within radius arcsec."""
    cols = ["objID", "raStack", "decStack", "primaryDetection"] + [f"{b}{k}" for b in "grizy" for k in ("KronMag", "KronMagErr", "PSFMag")]
    b = query.fetch("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/stack.csv",
                    {"ra": query._ra(ra), "dec": f"{dec:.6f}", "radius": f"{radius / 3600:.6f}", "columns": "[" + ",".join(cols) + "]", "pagesize": 500},
                    lambda x: "" if (not x.strip() or x[:5] == b"objID") else "not a table", suffix="csv")
    if not b.strip():
        return pd.DataFrame()
    t = pd.read_csv(io.BytesIO(b)).replace(-999.0, np.nan).rename(columns={"raStack": "ra", "decStack": "dec"})
    t = t[(t.primaryDetection == 1) & t.ra.notna()]
    return query._cone(t, ra, dec, radius)


# ------------------------------------------------------------------ assembly
def assemble(ra, dec, z=None, *, sources=("ls", "galex", "sdss", "ps1", "2mass"), match_arcsec=2.0, ebv_sfd=None, floors=None,
             fit=None, sdss_bands="u", use_2mass=False, verbose=False, large="auto"):
    """Collect, convert and check one galaxy's photometry from its position (the GALAXY's centre: identify the host first,
    e.g. query.find_host).  z: the heliocentric redshift; it chooses the route and sets the image route's flow distance.  Sends the
    position to Legacy Surveys, MAST and SkyServer (and VizieR for 2MASS).

    One total-light definition for optical + WISE: the Legacy Surveys Tractor model of the nearest non-DUP source within
    match_arcsec.  GALEX: MAG_AUTO of the deepest visit (or a limit).  SDSS u: model colour x Tractor r total when
    sdss_u_rule allows.  PS1 Kron grizy enter the fit only where Legacy Surveys has no optical data (else they are a check).
    2MASS XSC: measured, fitted only with use_2mass=True or an explicit fit override. A released transmission is
    always used first. Other bands use ebv_sfd when supplied, then the Tractor E(B-V)_SFD98, then IRSA.
    Returns Photometry; .checks lists warnings (point-like host, blend, large galaxy, aperture mismatch, UV pieces).

    large: 'auto' measures the galaxy on images instead (bigphot.assemble: matched elliptical apertures, UV to W4, a distance
    in host['distance']) when a catalogued galaxy of D25/2 >= bigphot.LARGE_A25 holds the position and z is unknown or below
    bigphot.LARGE_Z_MAX: there the catalogue totals fail (M101 came out at log M 4.9, NGC 5584 at 8.8).  'never' keeps the
    catalogue route, 'always' forces images. In 'auto' a size catalogue failure allows the catalogue route with a warning.
    The image route's result has checks['method'] = 'bigphot'; fit it at its distance with bigphot.fit(phot, z_hel, phot.host['distance']).
    """
    if large not in ("auto", "never", "always"):
        raise ValueError("large: 'auto', 'never' or 'always'")
    sources = {sources} if isinstance(sources, str) else set(sources)
    unknown = sources - {"ls", "sdss", "galex", "ps1", "2mass"}
    if unknown:
        raise ValueError(f"unknown photometry sources: {sorted(unknown)}")
    if not np.isfinite(match_arcsec) or match_arcsec <= 0:
        raise ValueError("give a finite positive match_arcsec")
    size_note = None
    from . import bigphot                     # here, not at the top: bigphot imports hostsed
    if large == "always":
        return bigphot.assemble(ra, dec, z, ebv_sfd=ebv_sfd, verbose=verbose)
    if large == "auto" and (z is None or not np.isfinite(z) or z < bigphot.LARGE_Z_MAX):
        try:
            g = bigphot.galaxy(ra, dec, deep=False)      # SGA-2020 lists only: fast; misses some dwarfs
        except query.SourceDown as e:
            g, size_note = None, f"galaxy size catalogues not reachable ({str(e)[:80]}): large galaxies are not detected"
        if bigphot.is_large(g):
            return bigphot.assemble(ra, dec, z, g=g, ebv_sfd=ebv_sfd, verbose=verbose)
    t0, meas, checks, host, warn = time.time(), [], {}, {}, []
    if size_note:
        warn.append(size_note)
    fit = dict(fit or {})
    ls = None
    if "ls" in sources:
        try:
            cat = _ls_rows(ra, dec, max(30.0, 4 * match_arcsec))
            cand = cat[(cat.sep <= match_arcsec) & (cat.type.astype(str).str.strip() != "DUP")] if len(cat) else cat
            if not len(cat):
                meas += missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], "not_covered", "LS", "no Legacy Surveys source within 30\"")
            elif not len(cand):
                meas += missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], "no_match", "LS", f"no Tractor source within {match_arcsec}\"")
            else:
                ls, folded = _fold(cand.iloc[0], cat)
                if folded:
                    warn.append(f"the source at the position is a piece (or nucleus) of a galaxy >= {query_rules().frag_ratio:g}x brighter that holds it within "
                                f"{query_rules().frag_dlr:g} r_half: that galaxy is measured (hosts.Rules frag_ratio, frag_dlr)")
                    checks["folded_from_sep_arcsec"] = float(cand.iloc[0].sep)
                meas += tractor_measurements(ls)
                host = {k: (ls[k].item() if hasattr(ls[k], "item") else ls[k]) for k in ("ra", "dec", "type", "shape_r", "shape_e1", "shape_e2", "sersic", "ref_cat", "release", "sep", "ebv", "layer") if k in ls}
                host["ls_id"] = int(ls["ls_id"]) if "ls_id" in ls and pd.notna(ls["ls_id"]) else None
                checks.update(_ls_checks(ls, cat, warn))
        except query.SourceDown as e:
            meas += missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], "source_down", "LS", str(e)[:200])
    r_half = _num(host, "shape_r")
    if not (np.isfinite(r_half) and r_half > 0):
        r_half = 0.
    if host:                       # the other catalogues are matched to the measured galaxy's centre
        ra, dec = float(host["ra"]), float(host["dec"])
    if "galex" in sources:
        try:
            g = galex_measurements(galex_catalog(ra, dec), ra, dec, size_arcsec=r_half)
            meas += g
            for m in g:
                if m.status == "ok" and m.flags.get("pieces_flux_frac", 0) > 0.1:
                    warn.append(f"{m.band}: other GALEX detections inside 2 r_half carry {m.flags['pieces_flux_frac']:.0%} of the flux (shredded UV total)")
                elif m.status == "rejected":
                    warn.append(f"{m.band}: {m.flags['why']}")
        except query.SourceDown as e:
            meas += missing(["galex_fuv", "galex_nuv"], "source_down", "GALEX_GR67", str(e)[:200])
    anchor = next((m for m in meas if m.band in ("decam_r", "bass_r") and m.status == "ok"), None)
    if "sdss" in sources:
        try:
            s = sdss_photometry(ra, dec)
            if not len(s):
                meas += missing([f"sdss_{b}" for b in sdss_bands], "no_match", "SDSS_DR17", "no SDSS galaxy within 3\"")
            else:
                s0 = s.iloc[0]
                ok, why = sdss_u_rule("LS_tractor" if anchor is not None else "none", r_half, s0.sep)
                if anchor is not None and ok:
                    meas += sdss_measurements(s0, anchor, sdss_bands)
                elif anchor is None:
                    meas += sdss_measurements(s0, None, sdss_bands)
                    fit.update({f"sdss_{b}": fit.get(f"sdss_{b}", True) for b in sdss_bands})
                else:
                    meas += missing([f"sdss_{b}" for b in sdss_bands], "rejected", "SDSS_DR17", why)
                cr = nmgy_to_ujy(_num(s0, "cModelFlux_r"))
                if anchor is not None and anchor.flux > 0 and cr > 0:
                    checks["r_tractor_minus_sdss_cmodel_mag"] = float(-2.5 * np.log10(anchor.flux / cr))
        except query.SourceDown as e:
            meas += missing([f"sdss_{b}" for b in sdss_bands], "source_down", "SDSS_DR17", str(e)[:200])
    optical = any(m.status == "ok" and m.band.startswith(("decam_", "bass_", "mzls_")) for m in meas)
    if "ps1" in sources and dec <= -31:
        meas += missing([f"ps1_{b}" for b in "grizy"], "not_covered", "PS1_DR2_stack", "south of the survey footprint")
    elif "ps1" in sources:
        try:
            p = ps1_kron(ra, dec)
            if len(p):
                pm = ps1_measurements(p.iloc[0])
                if optical:
                    fit.update({m.band: fit.get(m.band, False) for m in pm})
                if anchor is not None:
                    pr = next((m for m in pm if m.band == "ps1_r" and m.status == "ok"), None)
                    if pr is not None and anchor.flux > 0:
                        checks["r_tractor_minus_ps1_kron_mag"] = float(-2.5 * np.log10(anchor.flux / pr.flux))
                    kp = _num(p.iloc[0], "rPSFMag") - _num(p.iloc[0], "rKronMag")
                    checks["ps1_psf_minus_kron_r"] = float(kp)
                meas += pm
            else:
                meas += missing([f"ps1_{b}" for b in "grizy"], "no_match", "PS1_DR2_stack", "no PS1 source within 3\"")
        except query.SourceDown as e:
            meas += missing([f"ps1_{b}" for b in "grizy"], "source_down", "PS1_DR2_stack", str(e)[:200])
    if "2mass" in sources:
        try:
            x = query.vizier("VII/233/xsc", ra, dec, max(5.0, 0.5 * r_half), ("**",))
            meas += twomass_measurements(x.sort_values("_r").iloc[0]) if len(x) else missing(["2mass_j", "2mass_h", "2mass_ks"], "no_match", "2MASS_XSC", "not in the XSC (K > 13.5 or not extended)")
            if use_2mass:
                for b in ("2mass_j", "2mass_h", "2mass_ks"):
                    fit.setdefault(b, True)
        except query.SourceDown as e:
            meas += missing(["2mass_j", "2mass_h", "2mass_ks"], "source_down", "2MASS_XSC", str(e)[:200])
    w1, w2 = (next((m for m in meas if m.band == b and m.status == "ok"), None) for b in ("wise_w1", "wise_w2"))
    if w1 is not None and w2 is not None and w1.flux > 5 * w1.err and w2.flux > 5 * w2.err:
        checks["w1_minus_w2_vega"] = float(-2.5 * np.log10(w1.flux / w2.flux) + 0.64)
        if checks["w1_minus_w2_vega"] > 0.8 and not (z is not None and z > AGN_Z_MAX):
            warn.append(f"W1 - W2 = {checks['w1_minus_w2_vega']:.2f} (Vega) > 0.8: an AGN may light W1/W2 (and the UV) (Stern+12)")
    for k, v in (("r_tractor_minus_sdss_cmodel_mag", 0.3), ("r_tractor_minus_ps1_kron_mag", 0.4)):
        if k in checks and abs(checks[k] - (0.0 if "sdss" in k else -0.1)) > v:
            warn.append(f"{k} = {checks[k]:+.2f}: the catalogues do not see the same light (blend, shred or different aperture)")
    meas = _dedupe(meas)
    need_mw = [m for m in meas if m.status in ("ok", "limit") and not np.isfinite(floats(m.mw_transmission).item())]
    if ebv_sfd is None:
        ebv_sfd = _num(host, "ebv")
        if need_mw and not (np.isfinite(ebv_sfd) and ebv_sfd >= 0):
            try:
                ebv_sfd = query.irsa_ebv(ra, dec)["sfd"]
            except query.SourceDown as e:
                ebv_sfd = np.nan
                warn.append(f"Milky Way E(B-V) unavailable: {str(e)[:120]}")
    if need_mw and not np.isfinite(ebv_sfd):
        warn.append("bands without a Milky Way transmission rejected: " + ", ".join(m.band for m in need_mw))
        for m in need_mw:
            m.status = "rejected"
            m.flags["why"] = "missing Milky Way extinction"
    table, ledger = combine(meas, ebv_sfd, floors, fit)
    checks.update(warnings=warn, ebv_sfd=float(ebv_sfd), z=z, seconds=round(time.time() - t0, 2))
    if verbose:
        print(table[["band", "flux", "err_total", "status", "fit", "source"]].to_string())
    return Photometry(table, ledger, checks, host)


def _dedupe(meas):
    """Keep one Measurement per band: a real value beats a placeholder status."""
    best = {}
    for m in meas:
        if m.band not in best or (best[m.band].status != "ok" and m.status == "ok"):
            best[m.band] = m
    return list(best.values())


def query_rules():
    from .hosts import RULES
    return RULES


def _fold(h, cat):
    """(row, folded): a Tractor source that is a piece of a galaxy at least frag_ratio brighter holding it within frag_dlr of
    that galaxy's half-light ellipse is replaced by the galaxy (the hosts.decide rule for knots and nuclei)."""
    R = query_rules()
    o = cat[~cat.type.astype(str).str.strip().isin(["PSF", "DUP"]) & (cat.index != h.name)]
    fr = _num(h, "flux_r")
    if not len(o) or not (fr > 0 or str(h.type).strip() == "PSF"):
        return h, False
    a, q, pa, _ = sky.tractor_ellipse(o.type, o.shape_r, o.shape_e1, o.shape_e2)
    dx, dy = sky.offsets(float(h.ra), float(h.dec), o.ra.to_numpy(float), o.dec.to_numpy(float))
    d = sky.ellipse_radius(dx, dy, a, q, pa)
    ok = (o.flux_r.to_numpy(float) >= R.frag_ratio * max(fr, 0.0)) & (d <= R.frag_dlr) & (o.flux_r.to_numpy(float) > 0)
    if not ok.any():
        return h, False
    return o.iloc[np.flatnonzero(ok)[np.argmax(o.flux_r.to_numpy(float)[ok])]], True


def _ls_checks(h, cat, warn):
    """Same galaxy, same light: point-like host, neighbours inside 2 r_half (blend or shred), host as a piece of a brighter
    galaxy, large galaxy (Tractor totals miss outer light), fraction of the model flux from other sources (fracflux)."""
    c = {}
    t = str(h.type).strip()
    r = max(float(h.shape_r) if np.isfinite(_num(h, "shape_r")) else 0.0, 1.0)
    fr = _num(h, "flux_r")
    others = cat[(cat.index != h.name) & ~cat.type.astype(str).str.strip().isin(["PSF", "DUP"])]
    d = sky.separation(float(h.ra), float(h.dec), others.ra.to_numpy(float), others.dec.to_numpy(float))
    inside = others[d <= 2 * r]
    c["neighbour_flux_frac_2re"] = float(inside.flux_r.clip(lower=0).sum() / fr) if fr > 0 else np.nan
    big = others[(others.flux_r > 3 * max(fr, 0)) & (d <= 3 * others.shape_r.clip(lower=1.0))]
    c.update(ls_type=t, ls_sep_arcsec=float(h.sep), shape_r=float(_num(h, "shape_r")), fracflux_r=_num(h, "fracflux_r"), ref_cat=str(h.get("ref_cat", "")).strip())
    if t == "PSF":
        warn.append("host is a point source in Legacy Surveys: compact galaxy, nucleus or star")
    if c["neighbour_flux_frac_2re"] > 0.2:
        warn.append(f"other Tractor sources inside 2 r_half carry {c['neighbour_flux_frac_2re']:.0%} of the host's r flux: blend or shredded galaxy")
    if len(big):
        warn.append("a source 3x brighter holds this one inside 3 of its r_half: the host may be a piece of a larger galaxy")
    if c["ref_cat"] == "L3" or c["shape_r"] > 20:
        warn.append("large galaxy: Tractor totals missed 0.20 mag (r) of curve-of-growth light in tests; colours are centre-weighted")
    if np.isfinite(c["fracflux_r"]) and c["fracflux_r"] > 0.5:
        warn.append(f"fracflux_r = {c['fracflux_r']:.2f}: neighbours' light overlaps the host's model")
    return c


# ------------------------------------------------------------------ the stellar-population grid
def calzetti_bagpipes(lam):
    """A_lambda / A_V of Calzetti+00 as Bagpipes computes it: power-law extension below 1200 A, zero beyond 3.1 micron."""
    lam = np.asarray(lam, float)
    x = lam * 1e-4
    a = np.zeros_like(lam)
    m1, m2, m3 = lam < 1200, (lam >= 1200) & (lam < 6300), (lam >= 6300) & (lam < 31000)
    a[m1] = (x[m1] / 0.12) ** -0.77 * (4.05 + 2.659 * (-2.156 + 1.509 / 0.12 - 0.198 / 0.12 ** 2 + 0.011 / 0.12 ** 3))
    a[m2] = 4.05 + 2.659 * (-2.156 + 1.509 / x[m2] - 0.198 / x[m2] ** 2 + 0.011 / x[m2] ** 3)
    a[m3] = 2.659 * (-1.857 + 1.040 / x[m3]) + 4.05
    return a / 4.05


# Bagpipes adds gas light as if every ionising photon made line light and the gas sat behind the same dust as the stars (Cloudy,
# logU -3).  Real star-forming galaxies show weaker lines: some photons are lost to dust first, young regions are dustier, and
# [O III] and [O II] depend on the gas.  GAS_SDSS is what remains, per group of lines (GAS_LINES: rest wavelength windows, A):
# measured over predicted equivalent width in REAL galaxies with D4000 < 1.5, GALEX to W2 photometry and MaNGA maps that hold the
# whole galaxy (docs/VALIDATION.md).  The factors hardly change with mass or D4000; galaxies scatter by 0.2 dex, [O III] by 0.3 and
# it is twice as strong below 10^9.3 Msun.  siii: its MaNGA ratio to H-alpha.  other: nebular continuum and weak lines, as H-alpha
# and H-beta.  lya: only a few per cent of it leave a normal galaxy; at full strength it would sit in the GALEX FUV above z 0.105.
GAS_LINES = {"lya": ((1205, 1222),), "oii": ((3708, 3746),), "hb": ((4845, 4885),), "oiii": ((4950, 5030),), "ha_nii": ((6530, 6600),),
             "sii": ((6690, 6755),), "siii": ((9040, 9080), (9500, 9540))}
GAS_SDSS = dict(lya=0.05, oii=0.33, hb=0.53, oiii=0.20, ha_nii=0.63, sii=0.70, siii=0.22, other=0.60)


def gas_scale(gas):
    """What fit(gas=...) means, as a tuple of (group, factor on Bagpipes' gas light): 'sdss' (GAS_SDSS), 'cloudy' (all 1, the light
    as Bagpipes adds it), 'off' (all 0), or a dict of factors for some groups of GAS_LINES or 'other' (the rest: GAS_SDSS)."""
    if isinstance(gas, tuple):
        gas = dict(gas)
    if isinstance(gas, str) and gas in ("sdss", "cloudy", "off"):
        d = GAS_SDSS if gas == "sdss" else dict.fromkeys(GAS_SDSS, 1.0 if gas == "cloudy" else 0.0)
    elif isinstance(gas, dict) and set(gas) <= set(GAS_SDSS) and all(np.isfinite(v) and v >= 0 for v in gas.values()):
        d = {**GAS_SDSS, **gas}
    else:
        raise ValueError(f"gas: 'sdss', 'cloudy', 'off' or a dict of factors >= 0 for {tuple(GAS_SDSS)}")
    return tuple((k, float(d[k])) for k in GAS_SDSS)


# Mean optical depth of the hydrogen between the galaxy and us in Lyman alpha to delta (Inoue+14, Table 2): rest wavelength (A),
# coefficients of the forest at (lambda_obs / rest)^1.2 below 2.2, ^3.7 below 5.7, ^5.5 above.  The damped systems and the higher
# lines are left out: 0.2 % of the light in LSST u at z 2.5.
IGM_LINES = ((1215.670, 1.68976e-2, 2.35379e-3, 1.02611e-4), (1025.720, 4.69229e-3, 6.53625e-4, 2.84940e-5),
             (972.537, 2.23898e-3, 3.11884e-4, 1.35962e-5), (949.743, 1.31901e-3, 1.83735e-4, 8.00974e-6))


def igm_transmission(lam_rest, z):
    """Mean share of a galaxy's light at rest wavelength lam_rest (A) that intergalactic hydrogen lets through to z 0."""
    lam = np.asarray(lam_rest, float)
    tau = np.zeros_like(lam)
    for line, *a in IGM_LINES:
        x = lam * (1 + z) / line
        tau += (lam < line) * np.where(x < 2.2, a[0] * x ** 1.2, np.where(x < 5.7, a[1] * x ** 3.7, a[2] * x ** 5.5))
    return np.exp(-tau)


class SSPGrid:
    """BC03 (2016, MILES) Kroupa SSPs as Bagpipes bins them in age (42 bins, 1 Myr - 13.5 Gyr), 7 metallicities, with
    Bagpipes' Cloudy nebular continuum + lines (logU -3) below 10 Myr, scaled per group of lines (gas_scale); rest 912 A - 6
    micron at R 200.  Units: Lsun/A per Msun formed.  live: living-star mass per formed mass.  Not shipped: sedgrids fetches and
    builds it once."""

    def __init__(self, path=None, gas="sdss"):
        filename, _ = sedgrids._grid_key("ssp", path)
        with np.load(filename, allow_pickle=False) as a:
            self.meta = json.loads(str(a["meta"]))
            self.lam, self.age, self.edges, self.Z = a["lam"].astype(float), a["age"], a["age_edges"], a["Z"]
            s, neb = a["stellar"].astype(float), a["nebular"].astype(float)
            self.live = a["live_frac"].astype(float)
        self.logZ = np.log10(self.Z)
        stars_only = s.copy()
        ny = neb.shape[1]
        self.gas = gas_scale(gas)
        f = dict(self.gas)
        scale = np.full(self.lam.size, f["other"])
        dlam = np.gradient(self.lam)
        self.young = np.arange(len(self.age)) < ny                       # same age bins as the nebular library
        self._lines = {}                                                  # group: (line pixels, pixels beside them, Lsun per Msun formed [Z, age, pixel])
        for k, windows in GAS_LINES.items():
            px = np.flatnonzero(np.any([(self.lam > lo) & (self.lam < hi) for lo, hi in windows], 0))
            scale[px] = f[k]
            side = np.setdiff1d(np.unique(np.concatenate([px - 2, px - 1, px + 1, px + 2])), px)
            L = np.zeros((*s.shape[:2], len(px)))
            L[:, :ny] = (neb[:, :, px] - neb[:, :, side].min(2, keepdims=True)).clip(0) * dlam[px] * f[k]
            self._lines[k] = (px, side, L)
        s[:, :ny] += neb * scale
        self.ssp = s
        self.dlnlam = float(np.mean(np.diff(np.log(self.lam))))
        with np.load(FILTER_FILE) as f:
            self._filters = {k: (f[k][:, 0].astype(float), f[k][:, 1].astype(float)) for k in f.files if k != "meta"}
        self.kcal = calzetti_bagpipes(self.lam)
        rf = self.filter("sdss2010-r")
        self.L_r = (stars_only * self.lam ** 2 / C_AA) @ self._weights(rf, 0.0)      # [Z, age] rest r f_nu of the stars (Lsun/Hz) per Msun formed

    def filter(self, name):
        if name.startswith("added:"):
            return _ADDED[name[6:]]
        if name not in self._filters:
            self._filters[name] = load_filter(DATA / "filters_speclite_0.20" / f"{name}.ecsv")
        return self._filters[name]

    def _weights(self, filt, z):
        """Photon-weighted f_nu band average on the rest grid at redshift z: f_band = sum_k f_nu(lam_k) W_k."""
        w, r = filt
        R = np.interp(self.lam * (1 + z), w, r, left=0, right=0)
        return R * self.dlnlam / np.trapezoid(r / w, w)

    def covers(self, band, z):
        """Whether the stellar spectra cover every positive-throughput node of the observed filter."""
        if band in ("wise_w3", "wise_w4"):
            return False
        w, r = self.filter(BANDS[band].filt)
        lo, hi = self.lam[[0, -1]] * (1 + z)
        return bool(np.all((r <= 0) | ((w >= lo) & (w <= hi))))

    def band_matrix(self, bands, z):
        far = [b for b in bands if not self.covers(b, z)]
        if far:
            raise ValueError(f"{', '.join(far)}: unsupported by the stellar grid at z={z:g}. W3 and W4 enter through ir='auto'")
        return np.stack([self._weights(self.filter(BANDS[b].filt), z) for b in bands], 1) * igm_transmission(self.lam, z)[:, None]

    def at_logz(self, logz):
        """SSP spectra and live fractions linearly interpolated in log Z (clipped to the grid)."""
        x = float(np.clip(logz, self.logZ[0], self.logZ[-1]))
        i = int(np.clip(np.searchsorted(self.logZ, x) - 1, 0, len(self.logZ) - 2))
        f = (x - self.logZ[i]) / (self.logZ[i + 1] - self.logZ[i])
        return (1 - f) * self.ssp[i] + f * self.ssp[i + 1], (1 - f) * self.live[i] + f * self.live[i + 1], (1 - f) * self.L_r[i] + f * self.L_r[i + 1]


    def line_ew(self, M, logz, *, young_transmission=None):
        """Rest-frame equivalent widths (A, emission positive) of the gas lines of populations with formed mass per age bin M
        [n, 42]. A common screen cancels. For differential attenuation give the transmission of young relative to old
        populations on the SSP wavelength grid [n, n_lambda]. Use the side-band continuum at each line pixel."""
        x = float(np.clip(logz, self.logZ[0], self.logZ[-1]))
        i = int(np.clip(np.searchsorted(self.logZ, x) - 1, 0, len(self.logZ) - 2))
        f = (x - self.logZ[i]) / (self.logZ[i + 1] - self.logZ[i])
        mix = lambda v: (1 - f) * v[i] + f * v[i + 1]
        M = np.asarray(M, float)
        if young_transmission is not None:
            tr = np.broadcast_to(young_transmission, (*M.shape[:-1], self.lam.size))
            my, mo = M * self.young, M * ~self.young
        result = {}
        for k, (px, side, L) in self._lines.items():
            c = mix(np.median(self.ssp[:, :, side], axis=2))
            if young_transmission is None:
                result[k] = (M @ mix(L.sum(2))) / (M @ c)
            else:
                # All line emission comes from the young bins. Keep the old continuum at its own attenuation.
                relative = tr[..., px]
                continuum = (mo @ c)[..., None] + relative * (my @ c)[..., None]
                result[k] = ((my @ mix(L)) * relative / continuum).sum(axis=-1)
        return result


@lru_cache(maxsize=4)
def _grid(path, stamp, gas):
    return SSPGrid(path, gas)


def grid(path=None, gas="sdss"):
    factors = gas_scale(gas)
    return _grid(*sedgrids._grid_key("ssp", path), factors)


def delayed_bins(age_gyr, tau_gyr, edges_yr):
    """Mass formed per age bin (sum 1) by SFR ~ x exp(-x / tau), x = time since onset, onset age_gyr ago."""
    A, T = np.asarray(age_gyr, float)[:, None], np.asarray(tau_gyr, float)[:, None]
    x = np.clip(A - np.asarray(edges_yr, float)[None, :] / 1e9, 0, None)        # time since onset at each bin edge

    def G(x):
        return T ** 2 - T * (x + T) * np.exp(-x / T)
    m = G(x[:, :-1]) - G(x[:, 1:])
    return m / m.sum(1, keepdims=True)


def delayed_sfr_frac(age_gyr, tau_gyr, window_gyr=0.1):
    """Fraction of the formed mass made in the last window_gyr (SFR_window = frac x M_formed / window)."""
    A, T = np.asarray(age_gyr, float), np.asarray(tau_gyr, float)
    G = lambda x: T ** 2 - T * (x + T) * np.exp(-x / T)
    return (G(A) - G(np.clip(A - window_gyr, 0, None))) / G(A)


@lru_cache(maxsize=64)
def continuity_draws(t_univ_gyr, n=3000, seed=20261217, scale=0.3, df=2, edges_yr=None):
    """n star-formation histories drawn from Bagpipes' continuity prior (7 bins, Student-t on adjacent log SFR
    ratios).  Returns (mass per Bagpipes age bin [n, 42], sum 1; fraction formed in the last 100 Myr; formed-mass-weighted
    age Gyr; log SFR of each bin relative to the oldest [n, 7]).  Deterministic for a given seed."""
    edges_yr = grid().edges if edges_yr is None else np.asarray(edges_yr)
    c = np.array(continuity_bin_edges_myr(t_univ_gyr)) * 1e6
    rng = np.random.default_rng(seed)
    d = np.clip(rng.standard_t(df, (n, len(c) - 2)) * scale, -10, 10)
    lsfr = np.concatenate([np.zeros((n, 1)), np.cumsum(d, 1)], 1)[:, ::-1]     # youngest bin first
    sfr = 10 ** (lsfr - lsfr.max(1, keepdims=True))
    ov = np.clip(np.minimum(c[1:, None], edges_yr[None, 1:]) - np.maximum(c[:-1, None], edges_yr[None, :-1]), 0, None)   # [7, 42] years
    M = sfr @ ov
    tot = M.sum(1, keepdims=True)
    width = np.diff(c)
    frac100 = (sfr[:, 0] * width[0] + sfr[:, 1] * width[1]) / tot[:, 0]
    age_mw = (sfr * width * 0.5 * (c[1:] + c[:-1])).sum(1) / (sfr * width).sum(1) / 1e9
    return M / tot, frac100, age_mw, lsfr


def delayed_mass_age(age_gyr, tau_gyr):
    """Formed-mass-weighted age (Gyr) of a delayed-tau history: A - <x>, <x> = int x^2 e^-x/t / int x e^-x/t over [0, A]."""
    A, T = np.asarray(age_gyr, float), np.asarray(tau_gyr, float)
    u = A / T
    g2 = 2 - np.exp(-u) * (u ** 2 + 2 * u + 2)          # int_0^u y^2 e^-y dy
    g1 = 1 - np.exp(-u) * (u + 1)                       # int_0^u y e^-y dy
    return A - T * g2 / g1


# Stellar metallicity against stellar mass (Gallazzi+05 Table 2, Chabrier masses): log M, median, 16th and 84th percentiles.
GALLAZZI05 = np.array([[8.91, 9.11, 9.31, 9.51, 9.72, 9.91, 10.11, 10.31, 10.51, 10.72, 10.91, 11.11, 11.31, 11.51, 11.72, 11.91],
                       [-0.60, -0.61, -0.65, -0.61, -0.52, -0.41, -0.23, -0.11, -0.01, 0.04, 0.07, 0.10, 0.12, 0.13, 0.14, 0.15],
                       [-1.11, -1.07, -1.10, -1.03, -0.97, -0.90, -0.80, -0.65, -0.41, -0.24, -0.14, -0.09, -0.06, -0.04, -0.03, -0.03],
                       [-0.00, -0.00, -0.05, -0.01, 0.05, 0.09, 0.14, 0.17, 0.20, 0.22, 0.24, 0.25, 0.26, 0.28, 0.29, 0.30]])


def logz_prior(logz, logm):
    """log p(log Z | log M): Gaussian about the Gallazzi+05 median, sigma = half the 16-84 range (>= 0.1)."""
    mu = np.interp(logm, GALLAZZI05[0], GALLAZZI05[1])
    s = np.maximum(0.5 * (np.interp(logm, GALLAZZI05[0], GALLAZZI05[3]) - np.interp(logm, GALLAZZI05[0], GALLAZZI05[2])), 0.1)
    return -0.5 * ((logz - mu) / s) ** 2 - np.log(s)


_LM_NODES = np.arange(3.0, 14.0001, 0.005)


@lru_cache(maxsize=32)
def _logz_prior_table(logz):
    return logz_prior(logz, _LM_NODES)


def _logz_prior_fast(logz, i_z, logm):
    """logz_prior(logz[i_z], logm) on a 0.005 dex table of log M (fit() calls it for millions of models)."""
    i = np.clip(np.rint((logm - _LM_NODES[0]) / 0.005), 0, len(_LM_NODES) - 1).astype(np.intp)
    return np.stack([_logz_prior_table(float(z)) for z in logz])[i_z, i]


def attenuation_curve(lam, delta):
    """A_lambda / A_V of a Calzetti curve tilted by (lambda / 5500 A)^delta with a 2175 A bump of strength
    E_b = 0.85 - 1.9 delta (Noll+09 form, Kriek & Conroy 2013 bump-slope relation), renormalised to 1 at 5500 A.
    delta 0 is Calzetti with a weak bump (0.85); delta < 0 is steeper in the ultraviolet, as Salim+18 found for most
    SDSS galaxies.  Bagpipes' extensions below 1200 A and beyond 3.1 micron are kept."""
    lam = np.asarray(lam, float)
    k = calzetti_bagpipes(lam) * 4.05
    eb = 0.85 - 1.9 * delta
    bump = eb * (lam * 350.0) ** 2 / ((lam ** 2 - 2175.0 ** 2) ** 2 + (lam * 350.0) ** 2)
    t = k * (lam / 5500.0) ** delta + bump
    v = float(calzetti_bagpipes(np.array([5500.0]))[0] * 4.05 + eb * (5500.0 * 350.0) ** 2 / ((5500.0 ** 2 - 2175.0 ** 2) ** 2 + (5500.0 * 350.0) ** 2))
    return np.where(k > 0, t / v, 0.0)


def _through_dust(ssp, w, screen, screen_young=None, young=None):
    """Light of every population behind every dust screen, summed over wavelength with weights w: [n_z, n_dust, n_age] from ssp
    [n_z, n_age, n_lam] and screen [n_dust, n_lam] (screen_young: another one for the ages in young).  Only pixels with w > 0 are touched."""
    out = np.zeros((ssp.shape[0], len(screen), ssp.shape[1]))
    px = np.flatnonzero(w)
    if len(px):
        px = slice(px[0], px[-1] + 1)
        light = ssp[..., px].reshape(-1, len(w[px])).T                       # [n_lam, n_z x n_age]
        for tr, ages in ((screen, slice(None)),) + (() if screen_young is None else ((screen_young, young),)):
            out[..., ages] = np.swapaxes(((tr[:, px] * w[px]) @ light).reshape(len(screen), *ssp.shape[:2]), 0, 1)[..., ages]
    return out


@dataclass
class GridSpec:
    """The prior of the fast fit, written as its grid.  Onset age log-uniform 0.1 Gyr to the age of the universe at z_hel;
    tau log-uniform 0.1-30 Gyr (large tau = constant or rising SFR); log Z/Zsun uniform nodes -0.7..+0.4 weighted by the
    Gallazzi+05 mass-metallicity relation (z_prior='gallazzi05') or flat; A_V uniform 0-av_max (Calzetti, one screen for
    stars and nebular emission, as Bagpipes eta = 1); dust='kc13' adds the UV slope delta (attenuation_curve) on a uniform
    grid -0.8..+0.2 instead (5 x slower). eta multiplies A_V for the young bins with gas emission.
    GAS_SDSS was calibrated with eta = 1. Other values are sensitivity checks.
    av_scale: None = the uniform A_V; a number (mag) = weights exp(-A_V / av_scale) on the same nodes.  It matters for faint galaxies without
    near-infrared data.  SYNTHETIC hosts in LSST ugrizy with A_V of mean 0.4: at S/N 10-50 the uniform prior gives P(log M > 10)
    0.08 too high on average, av_scale 0.4 0.00; the wrong way round (A_V uniform to 2.5, av_scale 0.4) it is 0.08 too low.
    'mass' = mean_av(log M) as the scale, the dust of star-forming galaxies of each model's mass."""
    dlog_age: float = 0.05
    log_tau: tuple = tuple(np.round(np.arange(-1.0, 1.4801, 0.1), 3))
    logz: tuple = (-0.7, -0.48, -0.26, -0.04, 0.18, 0.4)
    av: tuple = tuple(np.round(np.arange(0.0, 2.5001, 0.05), 3))
    z_prior: str = "gallazzi05"
    min_age_gyr: float = 0.1
    dust: str = "calzetti"
    delta: tuple = (-0.8, -0.6, -0.4, -0.2, 0.0, 0.2)
    eta: float = 1.0
    av_scale: float | str | None = None


AGE_KEYS = ("log_age_mw", "log_age_lw")
AGE_WIDEN = 2.3
AGE_NOTE = """Age intervals are too narrow because the history family is the prior.  In-family SYNTHETIC recovery is nominal
(68 % intervals cover 64-73 %), so the numerics are fine.  Truths from another family (continuity fit to delayed-tau or
quenched histories, or the reverse) are covered 18-39 % (light-weighted) and 7-18 % (mass-weighted), with median offsets
up to 0.6 and 1.1 dex.  The light-weighted interval needs x1.6-2.3 to cover 68 % (x4.1 when the SSP library also
differs): log_age_lw_p16w/_p84w apply AGE_WIDEN = 2.3.  The mass-weighted age needs x1.4-9.2: indicative only."""
OUT_KEYS = ("logm", "logm_formed", "log_sfr", "log_ssfr", "log_age_mw", "log_age_lw", "av", "logz")


def model_photometry(bands, z_hel, z_cmb, bin_masses, logz, av, g=None):
    """SYNTHETIC-capable forward model: microJy in `bands` of a population with formed mass per Bagpipes age bin bin_masses
    (Msun, shape [42] or [n, 42]), metallicity log Z/Zsun and Calzetti A_V.  Also returns the living mass (log Msun)."""
    g = g or grid()
    ssp, live, _ = g.at_logz(logz)
    W = g.band_matrix(bands, z_hel)
    att = 10 ** (-0.4 * np.asarray(av, float)[..., None] * g.kcal)
    spec = np.atleast_2d(bin_masses) @ ssp * att
    dl = sky.COSMO.luminosity_mpc(z_cmb, z_hel) * MPC_CM
    fac = (1 + z_hel) * LSUN_CGS / (4 * np.pi * dl ** 2) / 1e-29
    return (spec * g.lam ** 2 / C_AA) @ W * fac, np.log10(np.atleast_2d(bin_masses) @ live)


# ------------------------------------------------------------------ infrared: the light the dust gives back
# Cluver+17 (ApJ 850, 68) eqs. 1-2, SINGS + KINGFISH (spirals, ellipticals, dwarfs; L_TIR 3-1100 um from Herschel):
# log L_TIR = a log nuL_nu + b (Lsun), 1-sigma scatter in dex, after removing the stellar continuum as a share of W1 (their
# 13 Gyr template: 15.8 % of W1 in W3, 5.9 % in W4).  The W3 relation also carries PAH emission, weaker in metal-poor dwarfs:
# 0.10 dex is added.  K correction K(z) = log nuL_nu(rest band) - log nuL_nu(rest band / (1 + z)): mean of the dusty EAZY
# fsps_QSF_12_v3 templates (W/W1 > 1 at rest: 8 for W3, 11 for W4) through the WISE curves, half their range as its error (docs/VALIDATION.md).
K_Z = np.arange(0.0, 0.5001, 0.05)
CLUVER17 = {"wise_w4": dict(a=0.915, b=1.96, scatter=0.18, lam_um=22.88, star_per_w1=0.059, pah=0.0, z_max=0.5,
                            k=(0.0, 0.034, 0.048, 0.079, 0.115, 0.154, 0.175, 0.219, 0.258, 0.281, 0.284),
                            k_err=(0.0, 0.011, 0.055, 0.063, 0.055, 0.049, 0.068, 0.064, 0.071, 0.081, 0.086)),
            "wise_w3": dict(a=0.889, b=2.21, scatter=0.15, lam_um=12.08, star_per_w1=0.158, pah=0.10, z_max=0.2,
                            k=(0.0, -0.028, -0.042, -0.057, -0.068, -0.080, -0.076, -0.063, -0.054, -0.049, -0.044),
                            k_err=(0.0, 0.002, 0.008, 0.010, 0.016, 0.019, 0.028, 0.035, 0.039, 0.043, 0.046))}
# Below these W/W1 flux ratios (AB) old stars alone can make the mid-infrared (AGB circumstellar dust, cirrus heated by old stars):
# GSWLC-X2 galaxies with sSFR < 10^-11.5 reach W3/W1 0.84 at their 90th percentile (validation sample), and W4 is rarely seen.
# There the measured luminosity is only a ceiling.
OLD_DUST_PER_W1 = {"wise_w4": 0.25, "wise_w3": 0.8}
# Forced W4 photometry of SDSS galaxies is often not a galaxy's (W4/W1 of 50-200 with W3 undetected, -18 sigma fluxes): W4 is
# used only where W3 is detected and W4/W3 lies within the range of real dust spectra.
W4_PER_W3 = (0.5, 15.0)
IR_UPPER_SIGMA = 0.35          # dex: cold dust in quiet galaxies has a lower mid-IR share than Cluver's calibrators
IR_ZERO_POINT = -0.3           # dex added to Cluver's L_TIR: their nearby calibrators sit 0.3 dex above the GSWLC-2 (Herschel-calibrated) scale of SDSS galaxies


AGN_Z_MAX = 1.2        # the W1 - W2 > 0.8 rule (Stern+12) ends here: beyond it the 1.6 micron bump of ordinary galaxies passes it too


def ir_luminosity(phot, z_hel, z_cmb=None, snr_min=3.0, agn_w1w2=(0.5, 0.8), n_sigma_upper=2.0, zero_point=None):
    """Total infrared (dust) luminosity, log10 Lsun, from WISE W4 or W3 with Cluver+17's relations (CLUVER17): the constraint
    fit() multiplies in (ir='auto').  Returns dict(mode, log_lir, err (dex), band, w1_w2_vega, reason, candidates):
    mode 'measured' (two-sided: the band is detected above snr_min after the starlight share of W1 is removed, it exceeds what
    old stars make (OLD_DUST_PER_W1), and W1 - W2 < 0.5 Vega); 'upper' (log_lir is a ceiling at measured + n_sigma_upper
    errors: not detected, no more than old stars make, or W1 - W2 0.5-0.8 where an AGN may add warm dust; err IR_UPPER_SIGMA);
    'off' (W1 - W2 > 0.8 below z 1.2: an AGN heats the dust; no W1; beyond z_max of both bands).  Of two measured bands the one with the
    smaller error wins.  W4 counts only where W3 is detected and W4/W3 is 0.5-15 (W4_PER_W3), or, measured on images (bigphot),
    where W3 was rejected.  Luminosity distance (1 + z_hel) D_M(z_cmb); nuL_nu at rest lambda_obs/(1+z), K-corrected to the band."""
    T = phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)
    T = T[_usable(T)]                              # discarded W1/W2 fluxes cannot determine the dust term
    z_cmb = _z_cmb(phot, z_hel, z_cmb)[0]

    def row(b):
        r = T[T.band == b]
        return None if not len(r) or r.status.iloc[0] not in ("ok", "limit") else r.iloc[0]
    out = dict(mode="off", log_lir=np.nan, err=np.nan, band="", w1_w2_vega=np.nan, reason="", candidates=[])
    w1, w2 = row("wise_w1"), row("wise_w2")
    if w1 is None or w1.status != "ok" or not w1.flux > 0:
        out["reason"] = "no W1 flux to remove the starlight"
        return out
    if w2 is not None and w2.status == "ok" and w2.flux > 5 * w2.err_total and w1.flux > 5 * w1.err_total:
        out["w1_w2_vega"] = float(-2.5 * np.log10(w1.flux / w2.flux) + 0.64)
    agn = out["w1_w2_vega"] if np.isfinite(out["w1_w2_vega"]) else -9.0
    if agn > agn_w1w2[1] and z_hel <= AGN_Z_MAX:
        out["reason"] = f"W1 - W2 = {agn:.2f} (Vega) > {agn_w1w2[1]}: an AGN heats the dust"
        return out
    dl = sky.COSMO.luminosity_mpc(z_cmb, z_hel) * MPC_CM
    zp = IR_ZERO_POINT if zero_point is None else zero_point
    cands = []
    w3, w4 = row("wise_w3"), row("wise_w4")
    w4_sane = (w3 is not None and w4 is not None and w3.status == w4.status == "ok" and w3.flux > snr_min * w3.err_total
               and W4_PER_W3[0] <= w4.flux / w3.flux <= W4_PER_W3[1])
    if w4 is not None and w4.status == "ok" and ((T.band == "wise_w3") & (T.status == "rejected")).any():
        w4_sane = str(w4.get("source", "")).startswith("IMG_")          # one aperture on the galaxy, not a forced flux at a point
    for b, c in CLUVER17.items():
        r = row(b)
        if r is None or not z_hel <= c["z_max"] or (b == "wise_w4" and not w4_sane):
            continue
        f, e = (float(r.flux), float(r.err_total)) if r.status == "ok" else (0.0, float(r.limit))
        if not (np.isfinite(f) and np.isfinite(e) and e > 0):
            continue
        fd = f - c["star_per_w1"] * float(w1.flux)
        nu = C_AA / (c["lam_um"] * 1e4)

        kz = float(np.interp(z_hel, K_Z, c["k"]))

        def lt(F):
            return c["a"] * (np.log10(4 * np.pi * dl ** 2 * nu * F * 1e-29 / LSUN_CGS) + kz) + c["b"] + zp
        sk = c["a"] * float(np.interp(z_hel, K_Z, c["k_err"]))
        if r.status == "ok" and fd > snr_min * e and f > OLD_DUST_PER_W1[b] * float(w1.flux) and agn <= agn_w1w2[0]:
            cands.append(dict(mode="measured", band=b, log_lir=float(lt(fd)), err=float(np.sqrt(c["scatter"] ** 2 + (c["a"] * e / fd / np.log(10)) ** 2 + sk ** 2 + c["pah"] ** 2))))
        else:
            why = ("not detected" if not fd > snr_min * e else "no more than old stars make" if not f > OLD_DUST_PER_W1[b] * float(w1.flux)
                   else "W1 - W2 above 0.5: an AGN may add warm dust")
            cands.append(dict(mode="upper", band=b, log_lir=float(lt(max(f, 0.0) + n_sigma_upper * e)), err=IR_UPPER_SIGMA, why=why))
    out["candidates"] = cands
    meas = [c for c in cands if c["mode"] == "measured"]
    best = min(meas, key=lambda c: c["err"]) if meas else (min(cands, key=lambda c: c["log_lir"]) if cands else None)
    if best is None:
        out["reason"] = "no usable W3 or W4 (missing, rejected or beyond their redshift range)"
        return out
    out.update(mode=best["mode"], log_lir=best["log_lir"], err=best["err"], band=best["band"], reason=best.get("why", ""))
    return out


# ------------------------------------------------------------------ absorption indices of the same populations
LICK_NAMES = ("HdA", "HgA", "Hb", "Mgb", "Fe5270", "Fe5335")
INDEX_KEYS = ("Dn4000", "HdA", "HgA", "Hb", "MgFe")
BALMER = ("HdA", "HgA", "Hb")
# Model floor added in quadrature to a measured index error: library and resolution mismatch (BC03-MILES against SDSS spectra)
INDEX_FLOOR = {"Dn4000": 0.03, "HdA": 0.5, "HgA": 0.6, "Hb": 0.25, "MgFe": 0.25}


class IndexGrid:
    """Band integrals of Dn4000 and Lick-type indices for every grid SSP (built by sedgrids), stars only, at
    the library's 2.5 A FWHM broadened by a velocity dispersion (sigma nodes, km/s).  They add linearly over populations; the
    index of a composite follows from the sums (Lick: continuum line through the side-band means, 1/C to second order)."""

    def __init__(self, path=None):
        filename, _ = sedgrids._grid_key("index", path)
        with np.load(filename, allow_pickle=False) as a:
            self.meta = json.loads(str(a["meta"]))
            self.sigma, self.logZ = a["sigma"].astype(float), np.log10(a["Z"])
            self.q = {k: a[k].astype(float) for k in a.files if k not in ("meta", "sigma", "Z", "age")}
        self.bands = self.meta["bands"]

    def at(self, logz, sigma_kms):
        """Band integrals [quantity][age bin] interpolated in log Z (clipped) and sigma (clipped to 0-300 km/s)."""
        x = float(np.clip(logz, self.logZ[0], self.logZ[-1]))
        i = int(np.clip(np.searchsorted(self.logZ, x) - 1, 0, len(self.logZ) - 2))
        f = (x - self.logZ[i]) / (self.logZ[i + 1] - self.logZ[i])
        s = float(np.clip(sigma_kms, self.sigma[0], self.sigma[-1]))
        j = int(np.clip(np.searchsorted(self.sigma, s) - 1, 0, len(self.sigma) - 2))
        h = (s - self.sigma[j]) / (self.sigma[j + 1] - self.sigma[j])
        return {k: (1 - h) * ((1 - f) * v[j, i] + f * v[j, i + 1]) + h * ((1 - f) * v[j + 1, i] + f * v[j + 1, i + 1]) for k, v in self.q.items()}

    def composite(self, M, logz, sigma_kms, *, young=None, relative=None):
        """Indices of populations with formed mass per age bin M [n, 42]. By default return dust-free indices [n].
        For birth clouds pass the young-bin mask and a function of rest wavelength returning young / old transmissions
        per dust node. Indices then have shape [n, n_dust]. Treat attenuation as constant over each narrow Lick index
        and separately over each Dn4000 band. The common Dn4000 screen is applied in fit."""
        q = self.at(logz, sigma_kms)
        if relative is not None:
            if young is None:
                raise ValueError("relative attenuation needs a young-bin mask")
            my, mo = M * young, M * ~young

        def total(key, lam):
            if relative is None:
                return M @ q[key]
            return (mo @ q[key])[:, None] + relative(lam) * (my @ q[key])[:, None]

        out = {"Dn4000": total("dn_r", 4050.) / total("dn_b", 3900.)}
        for nm in LICK_NAMES:
            feat, blue, red = self.bands[nm]
            lb, lr, lc = np.mean(blue), np.mean(red), 0.5 * (feat[0] + feat[1])
            mb, mr, s0, s1, s2 = (total(f"{nm}_{k}", lc) for k in ("mb", "mr", "s0", "s1", "s2"))
            c1 = (mr - mb) / (lr - lb)
            c0 = mb + c1 * (lc - lb)
            out[nm] = (feat[1] - feat[0]) - (s0 / c0 - c1 * s1 / c0 ** 2 + c1 ** 2 * s2 / c0 ** 3)
        out["MgFe"] = np.sqrt(np.clip(out["Mgb"] * (0.72 * out["Fe5270"] + 0.28 * out["Fe5335"]), 0, None))
        return out


@lru_cache(maxsize=2)
def _index_grid(path, stamp):
    return IndexGrid(path)


def index_grid(path=None):
    return _index_grid(*sedgrids._grid_key("index", path))


def mgfe_prime(mgb, fe5270, fe5335, err_mgb=0.0, err_fe5270=0.0, err_fe5335=0.0):
    """[MgFe]' and its error assuming independent input indices (A). For shared pixels use spectral_indices."""
    fe = 0.72 * fe5270 + 0.28 * fe5335
    if not (mgb > 0 and fe > 0):
        return np.nan, np.nan
    v = np.sqrt(mgb * fe)
    return float(v), float(0.5 / v * np.sqrt((fe * err_mgb) ** 2 + (mgb * 0.72 * err_fe5270) ** 2 + (mgb * 0.28 * err_fe5335) ** 2))


def spectral_indices(lam_rest_air, flux, var, good=None, hdelta_infill=0.0, hgamma_infill=0.0, hbeta_infill=0.0):
    """The indices fit(indices=...) takes, measured with hostspec on a rest-frame air spectrum (hostspec.rest_frame output):
    dict name -> (value, err) for Dn4000, HdA, HgA, Hb and MgFe ([MgFe]').  The *_infill amounts (A, positive) are ADDED to the
    Balmer indices for emission filling the absorption (hostspec.hdelta_infill); without them give fit() balmer='drop' unless
    the spectrum has no emission lines.  The spectrum's own resolution should be near SDSS's (2.5-3 A FWHM); smooth sharper
    spectra first (hostspec.smoothing_operator)."""
    from . import hostspec
    d = hostspec.dn4000(lam_rest_air, flux, var, good)
    out = {"Dn4000": (d["value"], d["err"])}
    L = {nm: hostspec.lick(lam_rest_air, flux, var, nm, good, return_gradient=nm not in BALMER) for nm in LICK_NAMES}
    for nm, add in (("HdA", hdelta_infill), ("HgA", hgamma_infill), ("Hb", hbeta_infill)):
        out[nm] = (L[nm]["value"] + add, L[nm]["err"])
    out["MgFe"] = hostspec.mgfe_from_indices(L, var)
    return {k: (float(v), float(e)) for k, (v, e) in out.items() if np.isfinite(v) and np.isfinite(e) and e > 0}


def _index_terms(indices, balmer, flags):
    """Validated (name, value, err) list for the likelihood; Balmer indices dropped with balmer='drop'."""
    use = []
    for k, v in (indices or {}).items():
        if k not in INDEX_KEYS:
            raise ValueError(f"index {k}: one of {INDEX_KEYS}")
        val, err = (float(v[0]), float(v[1])) if np.ndim(v) else (float(v), np.nan)
        if not (np.isfinite(val) and np.isfinite(err) and err > 0):
            continue
        if k in BALMER and balmer == "drop":
            flags.append(_flag("balmer_dropped", f"{k} left out: emission may fill the absorption (give it emission-corrected and balmer='corrected')", "note"))
            continue
        use.append((k, val, float(np.hypot(err, INDEX_FLOOR[k]))))
    return use


# ------------------------------------------------------------------ a prior shaped by the galaxy population
POP_FILE = DATA / "hostsed_v1" / "population_prior_gswlc_x2.npz"


@lru_cache(maxsize=2)
def population_prior(path=str(POP_FILE)):
    """p(log sSFR | log M) of GSWLC-X2 galaxies (docs/VALIDATION.md): dict logm_edges, lssfr_edges,
    log_density [n_m, n_s] (per dex), z_ref, meta."""
    with np.load(path, allow_pickle=False) as a:
        return dict(logm_edges=a["logm_edges"], lssfr_edges=a["lssfr_edges"], log_density=np.log(a["density"].astype(float)), z_ref=float(a["z_ref"]),
                    meta=json.loads(str(a["meta"])))


def mean_av(logm):
    """Mean A_V of the starlight of star-forming galaxies of a stellar mass: the H-alpha extinction of Garn & Best 2010 (SDSS, log M 8.5 to
    11.5, held at the ends), which later work finds little changed to z 1.5, with the Calzetti curve (k_Ha 3.33, R_V 4.05) and stars behind 0.44 of the gas's reddening."""
    x = np.clip(np.asarray(logm, float), 8.5, 11.5) - 10.0
    return (0.91 + 0.77 * x + 0.11 * x ** 2 - 0.09 * x ** 3) / 3.33 * 0.44 * 4.05


def ms_shift(logm, z, z_ref):
    """Change of the star-forming main sequence's log sSFR from z_ref to z at mass logm: Speagle+14 eq. 28,
    log SFR = (0.84 - 0.026 t) log M - (6.51 - 0.11 t), t = age of the universe in Gyr."""
    dt = float(age_universe_gyr(z)) - float(age_universe_gyr(z_ref))
    return dt * (0.11 - 0.026 * np.asarray(logm, float))


def _bin(x, edges):
    return np.clip(((np.asarray(x, float) - edges[0]) / (edges[1] - edges[0])).astype(np.intp), 0, len(edges) - 2)


# ------------------------------------------------------------------ verdicts and systematic errors
def _flag(code, text, level):
    return dict(code=code, text=text, level=level)


# Extra error (dex) added in quadrature to the statistical interval so that 68 / 95 % intervals cover independent references,
# by quantity and regime: ('uv' or 'nouv', 'sf' or 'passive', 'low' z < 0.12 or 'high').  Chosen on the development half of 446 REAL SDSS galaxies (z 0.01-0.30; GSWLC-X2 masses + 0.034 to
# Kroupa and SFRs with their own errors, about one overall offset: mass -0.04, star-forming SFR -0.06) and quoted on the other
# half (docs/VALIDATION.md 'coverage'); ages on SDSS fibre fits against Gallazzi+05 (docs/VALIDATION.md 'ages').
_R = [(u, c, z) for u in ("uv", "nouv") for c in ("sf", "passive") for z in ("low", "high")]
SYS = {
    "logm": {**{k: 0.05 for k in _R}, ("uv", "sf", "high"): 0.11, ("uv", "passive", "high"): 0.11},
    "log_sfr": {k: (0.45 if k[1] == "passive" else 0.05) for k in _R},
    "log_age_lw": {k: 0.10 for k in _R},
}
YOUNG_LIGHT = (-9.0, 0.4)      # log sSFR above which young stars hide the old ones; extra mass error (dex), set on the dev half
YOUNG_LIGHT_Z = 0.1            # median redshift of the galaxies above it; beyond, the limit rises with the main sequence (young_light_limit)
FAMILY_SHARE = 0.5             # the age's systematic term, and the mass's without a red band, add this share of the difference between the two history families
AGE_FAMILY_TYPICAL = 0.30      # dex: that difference when only the table is used (systematics='table'); median of SDSS fibre fits
MASS_FAMILY_TYPICAL = 0.30     # the same for log M without a red band: medians 0.24 to 0.40 dex at z 0.65 to 2.2 (REAL COSMOS2020 galaxies, u to y)
SYS_NOTE = """Systematic terms make the intervals cover an independent reference after its own errors and one overall scale
offset (GSWLC-X2 for mass and SFR; Gallazzi+05 for fibre ages): the scale offsets are in SCALE_OFFSETS and are not part of
the error.  A passive galaxy's SFR is close to an upper limit in every code; its term (0.45 dex) covers GSWLC's value."""
SCALE_OFFSETS = {"logm_minus_gswlc_x2_kroupa": -0.07, "logm_minus_gswlc_x2_kroupa_ir_off": -0.09, "logm_minus_mpa_jhu_dr8": +0.05,
                 "log_sfr_minus_gswlc_x2_star_forming": -0.01, "log_age_lw_fibre_minus_gallazzi05": +0.02}
GRADE_KEYS = ("logm", "log_sfr", "log_age_lw")
WEAK_MASS_DEX = 0.5            # 68 % interval of log M above this: 'weak'
BREAK_UM = 0.36                 # micron, rest: with no band beyond it (LSST above z 1.7) only stars younger than about 1 Gyr are seen, and a mass is 'weak'
WEAK_RATIO = 0.6               # posterior 68 % width / prior 68 % width above this: the prior, not the data, sets the value
CHI2_BAD, CHI2_CHECK = 1e-6, 1e-3      # chi-square tail probabilities of the best model (degrees of freedom n_bands - 2)
ML_COLOUR_DEX = (0.4, 0.7)             # |log M - colour-based mass (measure.stellar_mass)|: check, bad
ML_COLOUR_Z_MAX = 0.5                  # beyond it rest i leaves the optical bands and the colour mass itself fails (measure.stellar_mass)
FAINT_SNR = 5.0                        # all bands together: below this the galaxy's light is hardly seen and the mass is an upper limit
SYS_Z_MAX = 0.3                        # redshift range of the galaxies behind SYS
SEEN_SNR = 3.0                         # flux over total error from which a band counts as having seen the galaxy
REST_RED_UM = 0.6                      # micron: with no such band beyond this rest wavelength the prior on the history sets much of log M
RED_UM, RED_SNR = (0.55, 0.65), (3.0, 15.0)     # fit(prior='auto') passes from 'optical' to 'flat' between these rest wavelengths and signal-to-noise ratios
RED_UM_Z = (1.3, 1.6)                           # and at rest wavelengths 0.05 micron shorter from the second redshift on: with J and H at z 1.6 to 2 'flat' is right
REST_UV_UM = 0.3                       # micron: dust='auto' frees the ultraviolet slope when such a band lies below this rest wavelength
MASS_RANGE = (5.0, 12.5)


def young_light_limit(logm, z):
    """log sSFR (1/yr) above which young stars outshine the older ones enough to hide mass: YOUNG_LIGHT up to z 0.1, where it was
    measured (about 1 dex above the main sequence), and the same distance above the main sequence beyond (ms_shift)."""
    return YOUNG_LIGHT[0] + np.maximum(ms_shift(logm, z, YOUNG_LIGHT_Z), 0.0)


def _regime(out, has_uv, z):
    return ("uv" if has_uv else "nouv", "passive" if out.get("p_passive", 0) >= 0.5 else "sf", "low" if z < 0.12 else "high")


def _wtd_pct(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(np.asarray(q) / 100.0, c, x[o])


def _colour_mass(T, z_hel, z_cmb):
    """measure.stellar_mass (Taylor+11 colour recipe) from the table's Legacy Surveys bands, or nan."""
    from .measure import stellar_mass
    sysname = "north" if (T.band == "bass_g").any() else "south"
    names = {"south": {"g": "decam_g", "r": "decam_r", "i": "decam_i", "z": "decam_z"}, "north": {"g": "bass_g", "r": "bass_r", "z": "mzls_z"}}[sysname]
    f, e = {}, {}
    for k, b in names.items():
        r = T[(T.band == b) & (T.status == "ok")]
        if len(r):
            f[k], e[k] = float(r.flux.iloc[0]) / UJY_PER_NMGY, float(r["err" if "err" in r else "err_total"].iloc[0]) / UJY_PER_NMGY
    if len(f) < 3:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stellar_mass(f, e, z_hel, z_cmb, system=sysname, n_mc=0)["logm"])


def _assess(out, phot_checks, T, det, z_hel, z_cmb, has_uv, prior_w, systematics, ml_check):
    """Flags, per-quantity grades ('ok', 'weak', 'bad') and systematic-inclusive intervals, added to out in place."""
    flags = out["flags"]
    nd = out["n_bands"]
    dof = max(nd - 2, 1)
    from scipy.stats import chi2 as _chi2
    p = float(_chi2.sf(out["chi2_min"], dof))
    out["chi2_p"] = p
    bad_all = bool((phot_checks or {}).get("bad"))
    if bad_all:
        why = [f["text"] for f in phot_checks.get("flags", ()) if f.get("level") == "bad" and f.get("band") is None]
        flags.append(_flag("bad_photometry", "; ".join(why) or "the input photometry is flagged bad", "bad"))
    if p < CHI2_BAD:
        flags.append(_flag("chi2_high", f"no model fits the photometry (chi2 {out['chi2_min']:.0f} for {nd} bands): bands that do not describe the same light, or not a normal galaxy", "bad"))
        bad_all = True
    elif p < CHI2_CHECK:
        flags.append(_flag("chi2_high", f"the best model fits poorly (chi2 {out['chi2_min']:.1f} for {nd} bands)", "check"))
    lm = out.get("logm_p50", np.nan)
    if not (MASS_RANGE[0] <= lm <= MASS_RANGE[1]):
        flags.append(_flag("mass_out_of_range", f"log M = {lm:.1f} is outside {MASS_RANGE[0]}-{MASS_RANGE[1]}: the photometry is not the whole galaxy, or the distance is wrong", "bad"))
        bad_all = True
    if ml_check:
        cm = _colour_mass(T, z_hel, z_cmb)
        out["logm_colour"] = cm
        if np.isfinite(cm) and abs(lm - cm) > ML_COLOUR_DEX[0] and z_hel <= ML_COLOUR_Z_MAX:
            lev = "bad" if abs(lm - cm) > ML_COLOUR_DEX[1] else "check"
            flags.append(_flag("ml_colour", f"log M {lm:.2f} differs from the colour-based mass {cm:.2f} by {lm - cm:+.2f} dex: the bands disagree on the mass-to-light ratio", lev))
            bad_all |= lev == "bad"
    best = out.get("model_flux_best", {})
    pulls = {b: float((f - best[b]) / s) for b, f, s in zip(det.band, det.flux, det.err_total) if b in best}
    if pulls:
        wb = max(pulls, key=lambda b: abs(pulls[b]))
        out["worst_band"], out["worst_pull"] = wb, pulls[wb]
        if abs(pulls[wb]) > 5 and nd >= 4:
            flags.append(_flag("band_disagrees", f"{wb} is {pulls[wb]:+.1f} sigma from the best model: aperture, blend, AGN or a wrong match (check_bands tests each band)", "check"))
    c = phot_checks or {}
    w12 = c.get("w1_minus_w2_vega", out.get("w1_w2_vega", np.nan))
    agn = np.isfinite(_num({"x": w12}, "x")) and float(w12) > 0.8 and z_hel <= AGN_Z_MAX
    if agn:
        flags.append(_flag("agn_w1w2", f"W1 - W2 = {float(w12):.2f} (Vega) > 0.8: an AGN may light the UV, W1/W2 and the dust; star formation not usable", "bad"))
    if np.isfinite(_num({"x": w12}, "x")) and float(w12) > 0.8 and z_hel > AGN_Z_MAX:
        flags.append(_flag("agn_untested", f"W1 - W2 = {float(w12):.2f} (Vega): above z {AGN_Z_MAX} ordinary galaxies reach 1.2 to 1.3, so this colour cannot tell an AGN. "
                           "One as bright as the galaxy in W1 makes log M 0.5 dex too high (SYNTHETIC): compare with a fit without W1 and W2", "check"))
    for k, lim, lev in (("r_tractor_minus_sdss_cmodel_mag", (0.3, 0.75), None), ("r_tractor_minus_ps1_kron_mag", (0.4, 0.9), -0.1)):
        v = _num(c, k)
        if np.isfinite(v):
            d = abs(v - (lev or 0.0))
            if d > lim[0]:
                lv = "bad" if d > lim[1] else "check"
                flags.append(_flag("aperture_mismatch", f"{k} = {v:+.2f}: the catalogues do not see the same light (blend, shred or a piece of a larger galaxy)", lv))
                bad_all |= lv == "bad"
    if c.get("ls_type") == "PSF":
        flags.append(_flag("point_source", "the host is a point source in Legacy Surveys: compact galaxy, nucleus or star", "check"))
    if _num(c, "neighbour_flux_frac_2re") > 0.2 or _num(c, "fracflux_r") > 0.5:
        flags.append(_flag("blend", "neighbours' light overlaps the host's model (blend or shredded galaxy)", "check"))
    if _num(c, "shape_r") > 20 or c.get("ref_cat") == "L3":
        flags.append(_flag("large_galaxy", "large galaxy: catalogue model totals miss outer light and weight the centre", "check"))
    if "folded_from_sep_arcsec" in c:
        flags.append(_flag("folded", "the source at the position was a piece of a brighter galaxy: that galaxy was measured", "note"))
    # prior domination: posterior 68 % width against the grid's own prior width
    ratio = {}
    for k in ("log_ssfr", "log_age_lw"):
        pw = prior_w.get(k, np.nan)
        ratio[k] = float((out[k + "_p84"] - out[k + "_p16"]) / pw) if pw > 0 else np.nan
        out[k + "_prior_ratio"] = ratio[k]
    no_red = not out["rest_red_um"] >= REST_RED_UM
    if no_red:
        flags.append(_flag("no_red_band", f"no band beyond rest {REST_RED_UM} micron sees the galaxy (the reddest that does: {out['rest_red_um']:.2f}): log M hangs on the "
                           "prior on the star-formation history.  " + ("With prior='optical' REAL galaxies had the mass of a fit with Y to Ks within 0.03 dex to z 2 (scatter 0.06 to "
                           "0.17) and 0.1 above.  " if out.get("prior") == "optical" else "REAL galaxies with u to y alone came out 0.2 dex heavier at z 0.65 and 0.3 to 0.5 dex at z 1 to 2.5 "
                           "than with Y to Ks added; the default prior='auto' takes that off.  ") + "logm_sys holds half the difference of the two history families; a band redward is the cure", "check"))
    faint = out.get("snr", np.inf) < FAINT_SNR
    if faint:
        flags.append(_flag("faint", f"the galaxy's light is seen at only {out['snr']:.1f} sigma in all bands together: logm_p97.5 is an upper limit, "
                           "the lower percentiles of log M and log SFR mean nothing", "check"))
    g = {}
    blue = not out["rest_red_um"] >= BREAK_UM                       # ultraviolet light alone: a narrow interval is then the prior's
    g["logm"] = "bad" if bad_all or nd < 3 else ("weak" if faint or blue or out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX else "ok")
    g["log_sfr"] = "bad" if bad_all or agn else ("weak" if not ratio["log_ssfr"] <= WEAK_RATIO else "ok")
    g["log_age_lw"] = "bad" if bad_all else ("weak" if not ratio["log_age_lw"] <= WEAK_RATIO else "ok")
    if g["log_sfr"] == "weak":
        flags.append(_flag("sfr_prior", f"the star-formation rate is mostly the prior's (posterior {ratio['log_ssfr']:.0%} of the prior width): add the UV, the infrared or a spectrum", "check"))
    y_lim = float(young_light_limit(lm, z_hel))
    young = out.get("log_ssfr_p50", -99) > y_lim
    if young:
        flags.append(_flag("young_light", f"young stars outshine the older ones (log sSFR above {y_lim:.1f}, 1 dex above the main sequence): the mass is "
                           "often 0.2-0.5 dex low (GSWLC-X2 comparison); its systematic error includes this", "check"))
    if g["log_age_lw"] == "weak":
        flags.append(_flag("age_prior", f"the age is mostly the prior's (posterior {ratio['log_age_lw']:.0%} of the prior width)", "check"))
    out["grade"] = g
    for k, v in g.items():
        out["grade_" + k] = v
    if systematics:
        if z_cmb > SYS_Z_MAX:
            flags.append(_flag("sys_extrapolated", f"the systematic terms (*_sys) come from galaxies below z {SYS_Z_MAX}: at z {z_cmb:.2f} they are a lower bound", "note"))
        reg = _regime(out, has_uv, z_cmb)
        out["regime"] = "/".join(reg)
        for k in GRADE_KEYS:
            s = float(SYS[k][reg])
            if k == "log_age_lw":
                s = float(np.hypot(s, FAMILY_SHARE * out.get("family_age_dex", AGE_FAMILY_TYPICAL)))
            if k == "logm" and no_red:
                s = float(np.hypot(s, FAMILY_SHARE * out.get("family_mass_dex", MASS_FAMILY_TYPICAL)))
            if k == "logm" and young:
                s = float(np.hypot(s, YOUNG_LIGHT[1]))
            out[k + "_sys"] = s
            _add_systematic(out, k)
    return out


def _add_systematic(out, k):
    """<k>_p16_tot ... from the statistical percentiles and <k>_sys, in quadrature."""
    md, s = out[k + "_p50"], out[k + "_sys"]
    out[k + "_p16_tot"] = md - float(np.hypot(md - out[k + "_p16"], s))
    out[k + "_p84_tot"] = md + float(np.hypot(out[k + "_p84"] - md, s))
    out[k + "_p2.5_tot"] = md - float(np.hypot(md - out[k + "_p2.5"], 1.96 * s))
    out[k + "_p97.5_tot"] = md + float(np.hypot(out[k + "_p97.5"] - md, 1.96 * s))


ESS_MIN = 60                   # grid models (effective number) below which fit() widens the posterior


def _flatten(x, n):
    """exp(b x), x the log weights, with the power b < 1 at which n models carry the weight: larger errors by 1 / sqrt(b).
    SYNTHETIC galaxies from the fit's own prior, 68 / 95 % coverage without -> with it.  Errors of 1-2 % (180 galaxies, 5 models at the
    median): log M 0.52/0.78 -> 0.74/0.97, log SFR 0.46/0.72 -> 0.72/0.93, A_V 0.42/0.63 -> 0.77/0.99.  Default errors, Calzetti dust
    with GALEX (116 of 3,150 galaxies below 60 models): log M 0.65/0.91 -> 0.70/0.94, log SFR 0.59/0.85 -> 0.61/0.91."""
    def ess(b):
        w = np.exp(b * x)
        return w.sum() ** 2 / np.sum(w ** 2)
    lo, hi = -12.0, 0.0                       # log10 b; the effective number falls as b rises
    for _ in range(14):
        md = 0.5 * (lo + hi)
        lo, hi = (md, hi) if ess(10 ** md) > n else (lo, md)
    return np.exp(10 ** lo * x)


def _validate_grid(spec, family, n_draws, n_sfh, n_sigma_limit):
    for key, n in (("n_draws", n_draws), ("n_sfh", n_sfh)):
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not np.isfinite(n_sigma_limit) or n_sigma_limit <= 0:
        raise ValueError("n_sigma_limit must be finite and positive")
    if not np.isfinite(spec.eta) or spec.eta < 0:
        raise ValueError("eta must be finite and non-negative")
    if spec.av_scale is not None and spec.av_scale != "mass" and not (np.isfinite(spec.av_scale) and spec.av_scale > 0):
        raise ValueError("av_scale must be None, 'mass' or finite and positive")
    axes = ["logz", "av"]
    if spec.dust == "kc13":
        axes.append("delta")
    if family == "delayed":
        axes.append("log_tau")
        if not np.isfinite(spec.dlog_age) or spec.dlog_age <= 0:
            raise ValueError("dlog_age must be finite and positive")
    for key in axes:
        v = np.asarray(getattr(spec, key), float)
        if v.ndim != 1 or not v.size or not np.isfinite(v).all():
            raise ValueError(f"{key} needs a non-empty vector of finite grid points")
        if key == "av" and np.any(v < 0):
            raise ValueError("av must be non-negative")


def _red_light(rest_um, snr, z):
    """How well red light sees a galaxy at redshift z, 0 to 1: the share of the 'flat' prior in fit(prior='auto').  For each band the signal-to-noise ratio of
    all bands at least as red, from RED_SNR (0) to (1) in its logarithm, times the rest wavelength, from RED_UM (0) to (1); the largest product counts."""
    k, red = np.argsort(-rest_um), np.array(RED_UM) + np.interp(z, RED_UM_Z, (0.0, -0.05))
    together = np.sqrt(np.cumsum(np.clip(snr[k], 0, None) ** 2))
    strong = np.log(np.maximum(together, RED_SNR[0]) / RED_SNR[0]) / np.log(RED_SNR[1] / RED_SNR[0])
    return float(np.max(np.clip(strong, 0, 1) * np.clip((rest_um[k] - red[0]) / (red[1] - red[0]), 0, 1)))


def _between_priors(share, phot, z_hel, z_cmb, return_draws, n_draws, kw):
    """fit() with share of its draws from prior='flat' and the others from 'optical'.  The rest of the dict is that of the prior with the larger share."""
    t0 = time.time()
    two = [fit(phot, z_hel, z_cmb, prior=p, return_draws=True, n_draws=n_draws, **kw) for p in ("flat", "optical")]
    for r in two:
        if not isinstance(r, tuple):                       # no usable model
            return r
    (a, A), (b, B) = two
    n = round(share * n_draws)
    D = pd.concat([A.iloc[:n], B.iloc[:n_draws - n]], ignore_index=True)
    out = dict(a if share >= 0.5 else b)
    out.update(_summ(D, [c for c in D.columns if f"{c}_p50" in out]))
    lo, md, hi = (out[f"log_age_lw_{q}"] for q in ("p16", "p50", "p84"))
    out["log_age_lw_p16w"], out["log_age_lw_p84w"] = md - AGE_WIDEN * (md - lo), md + AGE_WIDEN * (hi - md)
    for k in GRADE_KEYS:
        if k + "_sys" in a and k + "_sys" in b:
            out[k + "_sys"] = share * a[k + "_sys"] + (1 - share) * b[k + "_sys"]
            _add_systematic(out, k)
    for k in ("family_mass_dex", "family_age_dex"):
        if k in a and k in b:
            out[k] = share * a[k] + (1 - share) * b[k]
    for k in ("logm_p50_other_family", "log_age_lw_p50_other_family"):
        out.pop(k, None)
    out.update(prior="mixed", family="mixed", flat_share=share, logm_p50_flat=a["logm_p50"], logm_p50_optical=b["logm_p50"], chi2_min=min(a["chi2_min"], b["chi2_min"]),
               log_evidence=float(np.logaddexp(np.log(share) + a["log_evidence"], np.log(1 - share) + b["log_evidence"])),
               p_passive=share * a["p_passive"] + (1 - share) * b["p_passive"])
    known = {f["code"] for f in b["flags"]} - {"optical_prior"}
    out["flags"] = [f for f in b["flags"] if f["code"] != "optical_prior"] + [f for f in a["flags"] if f["code"] not in known] + [_flag(
        "optical_prior", f"little red light sees the galaxy: {1 - share:.0%} of log M rests on priors for the star-formation rate, the dust and the history of galaxies of this "
        f"mass and redshift ({b['logm_p50']:.2f}), the rest on the default prior ({a['logm_p50']:.2f})", "note")]
    out["grade"] = dict(out["grade"])
    if out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX and out["grade_logm"] == "ok":
        out["grade"]["logm"] = out["grade_logm"] = "weak"
    out["seconds"] = round(time.time() - t0, 3)
    return (out, D) if return_draws else out


def fit(phot, z_hel, z_cmb=None, *, family="continuity", dust="auto", bands=None, predict_bands=(), spec=None, n_sigma_limit=3.0, n_draws=2000, seed=0,
        return_draws=False, g=None, n_sfh=3000, ir="auto", indices=None, sigma_kms=None, balmer="corrected", systematics=True, checks=None,
        ml_check=True, z_prior_logm=None, prior="auto", gas="sdss"):
    """Fast Bayesian grid fit (no heavy dependency).  phot: Photometry, or a table with band, flux, err_total, status
    ('ok' / 'limit'), limit (for non-detections), fit. Use one row per band. Rows outside the stellar wavelength grid
    are skipped and flagged. predict_bands: extra stellar bands to predict in model_flux_best and in flux_<band> draws.
    Their measurements are held out, including from the automatic infrared term and transferred colours.
    Keep the flags and statistical errors of assembled photometry. flux_cov and flux_cov_order in the result
    give the measurement covariance of fitted fluxes (microJy squared), excluding upper limits. Returns a dict:
    <key>_p16/p50/p84 (and _p2.5/_p97.5) for OUT_KEYS (statistical only),
    chi2_min, chi2_p, n_bands, z_hel, rest_blue_um and rest_red_um (rest wavelengths, micron, of the bluest and the reddest band with a flux above
    SEEN_SNR times its error; same_footing() compares them over a sample), snr (signal-to-noise ratio of all bands together, floors included; below FAINT_SNR flag 'faint': the
    mass is an upper limit), ess (effective number of grid models. Below ESS_MIN the posterior is widened to ESS_MIN if
    the grid has enough models, flag 'few_models'), p_passive (P(sSFR < 0.2 / t_U(z))), log_evidence (natural
    log of the likelihood exp(-chi2 / 2) x limits, infrared and indices, averaged over the grid models and integrated over ln mass.
    Left out: the Gaussian norms, the width of the flat mass prior and the norm of the metallicity prior; so only differences
    between history families, dust laws or grids on the SAME bands and extra data mean something), seconds; flags (list of
    dict(code, text, level), level 'bad' = do not use), grade = {logm, log_sfr, log_age_lw: 'ok' | 'weak' | 'bad'} (also grade_<key>), and with systematics
    <key>_sys (dex) and <key>_p16_tot/_p84_tot/_p2.5_tot/_p97.5_tot for logm, log_sfr, log_age_lw (statistical + systematic in
    quadrature; the statistical keys are unchanged).  systematics: True (default) = the SYS table by regime, plus for the age
    the difference to a second fit with the other history family (family_age_dex, log_age_lw_p50_other_family; ~0.2 s more), and half
    the same difference in log M (family_mass_dex, logm_p50_other_family) where no band beyond rest 0.6 micron sees the galaxy (flag 'no_red_band');
    'table' = the table only; False = none.  With return_draws also a DataFrame of draws.

    Likelihood: Gaussian in flux with err_total; a 'limit' row adds log Phi((n_sigma_limit x limit - model) / limit).
    The amplitude integral uses a Gaussian approximation about the positive best-fit mass, with the log-flat prior and
    flux limits evaluated at that mass. Weak detections can invalidate this approximation. Grid = GridSpec (the prior).
    family: 'continuity' (Bagpipes' continuity prior, 3,000 drawn histories, the default) or 'delayed' (delayed-tau grid).
    dust: 'calzetti' (Bagpipes' curve), 'kc13' (UV slope free, attenuation_curve; 5 times slower) or 'auto' = kc13 when the galaxy is seen in
    the ultraviolet, else calzetti: a GALEX band is detected (the optional detected column, else a positive GALEX catalogue
    flux), or another band below rest REST_UV_UM has a flux above SEEN_SNR times its error (LSST u above z 0.24, g above 0.6).
    Signed forced fluxes with status 'ok' enter the likelihood even for detected=False. Overrides spec.dust.
    ir: 'auto' (default; energy balance: each model's absorbed starlight against the dust luminosity from W4 or W3,
    ir_luminosity: two-sided where measured, a ceiling where old stars or an AGN could make the mid-infrared, off for
    W1 - W2 > 0.8), 'off', or dict(log_lir=..., err=..., mode='measured' | 'upper') for your own L_TIR (Lsun).
    indices: dict name -> (value, err) of Dn4000, HdA, HgA, Hb, MgFe ([MgFe]') measured on a spectrum (spectral_indices, or
    MPA-JHU galSpecIndx *_sub), multiplied in as Gaussians with INDEX_FLOOR added; the model indices come from the same SSPs
    at native resolution (IndexGrid), Dn4000 reddened by the model's dust.  sigma_kms: the stellar velocity dispersion (None:
    150 +- 75 km/s, one linearised Gaussian uncertainty shared by all indices).  balmer: 'corrected' (Balmer indices have
    the emission removed) or 'drop'.
    The spectrum must see the same light as the photometry: for a fibre spectrum fit fibre_photometry(); the age then
    describes the fibre (the centre), not the galaxy.  z_prior_logm: the mass the Gallazzi+05 metallicity prior is read at
    (default the fitted mass; give the galaxy's total mass for a fibre fit, since the relation is one of whole galaxies).
    prior: 'auto' (default), 'flat', 'optical' or 'population'.
    'auto': 'flat' where red light sees the galaxy, 'optical' where none does, and draws of both in between (prior 'mixed' in the result; flat_share holds
    the share of 'flat', _red_light() sets it).  'flat' alone: bands beyond rest 0.65 micron (0.6 from z 1.6 on) with a signal-to-noise ratio of 15 together.
    'optical' alone: no band beyond 0.55 micron (z 0.77 for LSST; 0.5 from z 1.6 on), or less than 3 sigma there.  With family='delayed' it is 'flat'.
    'flat': the history family's own prior.  Without red light it puts much of the mass into old stars that no band sees.
    'optical': three published priors instead: delayed histories (family is ignored), the 'population' prior on log sSFR, and A_V with the mean that
    star-forming galaxies of the mass have (mean_av; exponential).
    REAL COSMOS2020 galaxies, u to y minus a fit with Y to Ks, 'flat' -> 'optical': +0.24 -> 0.00 dex at z 0.8-1.1, +0.31 -> -0.02 at 1.1-1.5, +0.27 -> 0.00
    at 1.5-2, +0.44 -> +0.07 at 2-2.5, for passive and star-forming galaxies alike.  Not for galaxies with red light: 0.07 dex too low.  A switch from one to the
    other at rest 0.6 micron would move a mass by 0.16 dex, and one at 3 sigma in J by 0.2 (z 1): docs/VALIDATION.md.
    'population': the grid's prior on log sSFR is replaced by
    GSWLC-X2's p(log sSFR | log M) (population_prior; z < 0.3, moved along the main sequence with Speagle+14 beyond its
    median z).  It narrows sSFR where the data are weak (no UV) and pulls unusual galaxies (starbursts, post-starbursts,
    the green valley) toward the common ones: see the lessons before using it for them.
    checks: assemble()'s checks (taken from a Photometry automatically) for the aperture and AGN flags.
    gas: how strong the light of the ionised gas is (lines and continuum below 10 Myr).  'sdss' (default) = Bagpipes' Cloudy light
    times GAS_SDSS, the strength real spectra show; 'cloudy' = as Bagpipes adds it, 1.5 to 5 times too strong in star-forming
    galaxies (Lyman alpha more); 'off' = stars only; or a dict of factors (gas_scale), for a galaxy whose lines you have measured.  ew_ha_nii_p50 is
    the equivalent width of H-alpha + [N II] (rest, A) of the model: compare it with a spectrum of the same light.  Ignored with g.
    z_cmb: None takes z_hel moved to the CMB frame at the Photometry's position; a bare table has none, so the distance is then
    the one at z_hel (flag 'z_cmb_not_given').  Rows without a finite flux and a positive error or limit are left out (flag
    'dropped_nonfinite').  W3 and W4 cannot be fitted as starlight (ValueError): they enter through ir.
    Ages: without indices a ranking (AGE_NOTE); log_age_lw_p16w / _p84w are the 68 % interval widened by AGE_WIDEN.
    """
    t0 = time.time()
    g, spec = g or grid(gas=gas), spec or GridSpec()
    if dust not in ("auto", "calzetti", "kc13") or spec.dust not in ("calzetti", "kc13"):
        raise ValueError("dust: 'auto', 'calzetti' or 'kc13'")
    if spec.z_prior not in ("gallazzi05", "flat"):
        raise ValueError("z_prior: 'gallazzi05' or 'flat'")
    if prior not in ("flat", "population", "optical", "auto"):
        raise ValueError("prior: 'flat', 'population', 'optical' or 'auto'")
    if balmer not in ("corrected", "drop"):
        raise ValueError("balmer: 'corrected' or 'drop'")
    T = phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)
    if checks is None and isinstance(phot, Photometry):
        checks = phot.checks
    predict_bands = [predict_bands] if isinstance(predict_bands, str) else list(dict.fromkeys(predict_bands))
    T, checks = _withhold(T, predict_bands, checks)
    use = _selected(T, bands)
    z_hel = float(z_hel) if z_hel is not None else np.nan
    z_cmb, z_known = _z_cmb(phot, z_hel, z_cmb)
    z_ok = np.isfinite(z_hel) and z_hel > 0 and np.isfinite(z_cmb) and z_cmb > 0
    flags, ok = [], _usable(use)
    if not ok.all():                          # one such row would turn every model's weight into nan
        flags.append(_flag("dropped_nonfinite", f"{', '.join(use.band[~ok])} left out: a band needs a finite flux and a positive error, or a positive limit", "check"))
        use = use[ok]
    if z_ok:
        outside = [b for b in use.band if b not in CLUVER17 and not g.covers(b, z_hel)]
        if outside:
            flags.append(_flag("outside_grid", f"{', '.join(outside)} left out: incomplete stellar wavelength coverage at z={z_hel:g}", "check"))
            use = use[~use.band.isin(outside)]
    det = use[use.status == "ok"]
    lim = use[use.status == "limit"]
    out = {"z_hel": z_hel, "n_bands": int(len(det)), "n_limits": int(len(lim)), "bands": ",".join(use.band), "flags": flags,
           "grade": {k: "bad" for k in GRADE_KEYS}, **{"grade_" + k: "bad" for k in GRADE_KEYS}}
    if "aperture" in use:
        out["aperture"] = ",".join(sorted(set(use.aperture.astype(str))))
    if len(det) < 3 or not z_ok:
        flags.append(_flag("too_few_bands" if len(det) < 3 else "no_redshift", f"{len(det)} measured bands (3 needed)" if len(det) < 3 else
                           "redshifts must be finite and positive (bigphot.fit takes a measured distance)", "bad"))
        return out
    if not z_known:
        flags.append(_flag("z_cmb_not_given", f"distance taken at the heliocentric redshift (no z_cmb, no position): log M and log SFR can be off by about "
                           f"{2 * np.log10(1 + frames.V_SUN / sky.C_KMS / z_hel):.2f} dex", "note"))
    names = list(det.band) + list(lim.band) + predict_bands
    detected = det.detected.isin([True, "True", "true", "1"]) if "detected" in det else det.flux.to_numpy(float) > 0
    galex = det.band.str.startswith("galex").to_numpy(bool)
    has_uv = bool((galex & detected).any())
    rest = np.array([BANDS[b].lam_um for b in det.band]) / (1 + z_hel)
    seen = det.flux.to_numpy(float) > SEEN_SNR * det.err_total.to_numpy(float)
    out["rest_blue_um"], out["rest_red_um"] = (float(rest[seen].min()), float(rest[seen].max())) if seen.any() else (np.nan, np.nan)
    if prior == "auto":
        share = _red_light(rest, det.flux.to_numpy(float) / det.err_total.to_numpy(float), z_hel) if family == "continuity" else 1.0
        if 0 < share < 1:
            return _between_priors(share, phot, z_hel, z_cmb, return_draws, n_draws, dict(
                family=family, dust=dust, bands=bands, predict_bands=predict_bands, spec=spec, n_sigma_limit=n_sigma_limit, seed=seed, g=g, n_sfh=n_sfh, ir=ir,
                indices=indices, sigma_kms=sigma_kms, balmer=balmer, systematics=systematics, checks=checks, ml_check=ml_check, z_prior_logm=z_prior_logm))
        prior = "flat" if share == 1 else "optical"
    out["flat_share"] = float(prior != "optical")
    by_sfr = prior in ("population", "optical")
    if prior == "optical":
        family = "delayed"
        spec = GridSpec(**{**asdict(spec), "av_scale": spec.av_scale or "mass"})
    free_slope = has_uv or bool((seen & ~galex & (rest < REST_UV_UM)).any())
    if dust != "auto" or spec.dust != GridSpec.dust:
        spec = GridSpec(**{**asdict(spec), "dust": spec.dust if dust == "auto" else dust})
    else:
        spec = GridSpec(**{**asdict(spec), "dust": "kc13" if free_slope else "calzetti"})
    _validate_grid(spec, family, n_draws, n_sfh, n_sigma_limit)
    f, s = det.flux.to_numpy(float), det.err_total.to_numpy(float)
    C = flux_covariance(det)
    out.update(flux_cov_order=det.band.tolist(), flux_cov=C.tolist())
    whiten = None
    if np.any(np.triu(C, 1)):
        try:
            L = np.linalg.cholesky(C / s[:, None] / s[None, :])
        except np.linalg.LinAlgError as e:
            raise ValueError("flux covariance must be positive definite") from e
        whiten = np.linalg.solve(L, np.diag(1. / s))
        fw = whiten @ f
    sl = lim.limit.to_numpy(float) if len(lim) else np.empty(0)
    W = g.band_matrix(names, z_hel) * (g.lam ** 2 / C_AA)[:, None]
    dl = sky.COSMO.luminosity_mpc(z_cmb, z_hel) * MPC_CM
    W *= (1 + z_hel) * LSUN_CGS / (4 * np.pi * dl ** 2) / 1e-29
    tu = float(age_universe_gyr(z_hel))
    if family == "delayed":
        if not 0 < spec.min_age_gyr <= tu:
            raise ValueError("min_age_gyr must be positive and at most the age of the universe at z_hel")
        la = np.arange(np.log10(spec.min_age_gyr), np.log10(tu) + 1e-9, spec.dlog_age)
        A, Tau = (x.ravel() for x in np.meshgrid(10 ** la, 10 ** np.asarray(spec.log_tau), indexing="ij"))
        M = delayed_bins(A, Tau, g.edges)                                   # [n_sfh, n_age]
        sfr_frac, age_mw = delayed_sfr_frac(A, Tau), delayed_mass_age(A, Tau)
        extra = {"log_age_onset": np.log10(A), "log_tau": np.log10(Tau)}
    elif family == "continuity":
        M, sfr_frac, age_mw, _ = continuity_draws(round(tu, 2), n_sfh, edges_yr=tuple(g.edges))
        extra = {}
    else:
        raise ValueError("family: 'continuity' or 'delayed'")
    av = np.asarray(spec.av, float)
    dust = [(x, d) for d in (spec.delta if spec.dust == "kc13" else (0.0,)) for x in av]
    curves = {d: attenuation_curve(g.lam, d) if spec.dust == "kc13" else g.kcal for d in {d for _, d in dust}}
    atten = np.stack([10 ** (-0.4 * x * curves[d]) for x, d in dust])          # [n_dust, n_lam]
    extra_screen = None
    if spec.eta != 1.:
        if not (atten > 0).all():
            raise ValueError("av and delta give vanishing transmission on the stellar grid")
        extra_screen = atten ** (spec.eta - 1.)
    out["eta"] = float(spec.eta)
    log_av, av_by_mass = None, spec.av_scale == "mass"
    if spec.av_scale is not None:                                             # [mass node or 1, dust node]; mean weight 1 over the dust nodes: evidences stay comparable
        scale = mean_av(_LM_NODES[::20]) if av_by_mass else np.array([float(spec.av_scale)])
        log_av = -np.array([x for x, _ in dust]) / scale[:, None]
        log_av -= np.log(np.mean(np.exp(log_av), axis=1, keepdims=True))
    # infrared: dust luminosity
    if ir in (None, False, "off"):
        iri = dict(mode="off", reason="ir='off'")
    elif isinstance(ir, dict):
        iri = dict(mode=ir.get("mode", "measured"), log_lir=float(ir["log_lir"]), err=float(ir["err"]), band="given", reason="given")
        if iri["mode"] not in ("measured", "upper") or not (np.isfinite(iri["log_lir"]) and np.isfinite(iri["err"]) and iri["err"] > 0):
            raise ValueError("ir: mode 'measured' or 'upper', finite log_lir and positive finite err in dex")
    elif ir == "auto":
        iri = ir_luminosity(T, z_hel, z_cmb)
    else:
        raise ValueError("ir: 'auto', 'off' or dict(log_lir=, err=, mode=)")
    out.update(ir_mode=iri["mode"], ir_band=iri.get("band", ""), log_lir_obs=iri.get("log_lir", np.nan), log_lir_err=iri.get("err", np.nan),
               w1_w2_vega=iri.get("w1_w2_vega", np.nan))
    if iri["mode"] == "off" and ir == "auto" and "AGN" in iri.get("reason", ""):
        flags.append(_flag("ir_off_agn", iri["reason"], "check"))
    use_ir = iri["mode"] in ("measured", "upper")
    # spectral indices
    idx = _index_terms(indices, balmer, flags)
    if idx:
        IG, index_options = index_grid(), {}
        if extra_screen is not None:
            @lru_cache(maxsize=32)
            def relative(wave):
                return np.array([10. ** (-.4 * x * (spec.eta - 1.) * np.interp(wave, g.lam, curves[d])) for x, d in dust])

            index_options = dict(young=g.young, relative=relative)
        sig_nodes = (sigma_kms,) if sigma_kms is not None and np.isfinite(sigma_kms) else (75.0, 225.0)
        kd = np.array([[np.interp(w0, g.lam, curves[d]) for w0 in (3900.0, 4050.0)] for _, d in dust])
        dnfac = 10 ** (-0.4 * np.array([x for x, _ in dust]) * (kd[:, 1] - kd[:, 0]))      # [n_dust]: reddening raises Dn4000

        def index_model(i_s, j, i_a):
            """{index: (mean, half the difference) over the velocity dispersion} of histories i_s at metallicity j behind dust i_a."""
            used, at = (slice(None), i_s) if len(i_s) > len(M) else np.unique(i_s, return_inverse=True)
            lo, hi = (IG.composite(M[used], spec.logz[j], sg, **index_options) for sg in (sig_nodes[0], sig_nodes[-1]))
            out = {}
            for name, _, _ in idx:
                x, y = ((c[name][at] if c[name].ndim == 1 else c[name][at, i_a]) * (dnfac[i_a] if name == "Dn4000" else 1.0) for c in (lo, hi))
                out[name] = .5 * (x + y), .5 * (y - x)
            return out
    out["n_indices"] = len(idx)
    if by_sfr:
        PP = population_prior()
        se = PP["lssfr_edges"]
        lss_all = np.stack([np.log10(np.clip(sfr_frac / 1e8 / (M @ g.at_logz(lz)[1]), 1e-30, None)) for lz in spec.logz])
        hg = np.bincount(_bin(lss_all.ravel(), se), minlength=len(se) - 1).astype(float) + 0.5
        log_pgrid = np.log(hg / hg.sum() / (se[1] - se[0]))

        def population_weight(logm, log_ssfr):
            shifted = log_ssfr - ms_shift(logm, z_hel, PP["z_ref"])
            return PP["log_density"][_bin(logm, PP["logm_edges"]), _bin(shifted, se)] - log_pgrid[_bin(log_ssfr, se)]

        if prior == "optical":
            flags.append(_flag("optical_prior", "log M rests on priors for the star-formation rate, the dust and the history of galaxies of this mass and redshift", "note"))
        else:
            flags.append(_flag("population_prior", "sSFR prior from GSWLC-X2 galaxies" + (" (beyond its redshifts: moved along the main sequence)" if z_hel > 0.3 else "")
                               + ": unusual galaxies are pulled toward common ones", "note"))
    nd, n_dust, logz = len(det), len(dust), np.asarray(spec.logz, float)
    ssp, live, Lr = (np.stack(x) for x in zip(*(g.at_logz(lz) for lz in spec.logz)))            # [n_z, n_age (, n_lam)]
    screen_young = None if extra_screen is None else atten * extra_screen
    B = np.stack([_through_dust(ssp, w, atten, screen_young, g.young) for w in W.T], -1)        # [n_z, n_dust, n_age, n_band]
    live, age_lw = M @ live.T, np.stack([(M * x) @ g.age / (M @ x) / 1e9 for x in Lr], 1)       # [n_sfh, n_z]
    # Fluxes per Msun formed F, in units of the errors: the best mass of a model is Ff / FF with FF = sum F^2, Ff = sum F f, and it lowers chi2 by gain = Ff^2 / FF.
    white = np.diag(1 / s) if whiten is None else whiten
    fw = white @ f
    Bw = np.moveaxis(B[..., :nd] @ white.T, 2, 0).reshape(M.shape[1], -1, nd)                   # [n_age, n_z x n_dust, n_band]
    FF, Ff = np.zeros((len(M), Bw.shape[1])), M @ (Bw @ fw)                                     # [n_sfh, n_z x n_dust]
    for lo in range(0, len(M), 128):                                                            # in blocks that fit into the processor's cache
        for j in range(nd):
            FF[lo:lo + 128] += (M[lo:lo + 128] @ Bw[..., j]) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where((FF > 0) & (Ff > 0), Ff * Ff / FF, 0.0)
    chi2_none, top = float(fw @ fw), float(gain.max())
    if not top > 0:
        out["error"] = "no model with a positive amplitude"
        flags.append(_flag("no_model", "no model has a positive amplitude: the fluxes are not a galaxy's", "bad"))
        return out
    F_lim = [(M @ B[..., j].reshape(-1, M.shape[1]).T).ravel() for j in range(nd, len(use))]
    if use_ir:                                                                                  # Lsun absorbed by dust per Msun formed [n_sfh, n_z x n_dust]
        bol = g.lam * g.dlnlam
        LD = M @ ((ssp @ bol)[:, None] - _through_dust(ssp, bol, atten, screen_young, g.young)).reshape(-1, M.shape[1]).T
    by_mass = spec.z_prior == "gallazzi05" and z_prior_logm is None
    log_z = logz_prior(logz, z_prior_logm) if spec.z_prior == "gallazzi05" and not by_mass else np.zeros(len(logz))

    def parts(k):
        """(history, metallicity, dust node) of the models with flat numbers k."""
        i_s, i_m = np.divmod(k, FF.shape[1])
        return i_s, *np.divmod(i_m, n_dust)

    def log_weights(k):
        """Natural log of likelihood x prior of the models with flat numbers k, integrated over the mass."""
        i_s, i_z, i_a = parts(k)
        ga, amp = gain.ravel()[k], Ff.ravel()[k] / FF.ravel()[k]
        lw = -0.5 * (chi2_none - ga) - 0.5 * np.log(ga) + log_z[i_z]                            # sqrt(gain) = mass / its error
        for F, limit in zip(F_lim, sl):
            lw += log_ndtr((n_sigma_limit * limit - amp * F[k]) / limit)
        if by_mass or av_by_mass or by_sfr:
            logm = np.log10(amp * live[i_s, i_z])
        if by_mass:
            lw += _logz_prior_fast(spec.logz, i_z, logm)
        if log_av is not None:
            lw += log_av[np.clip(np.rint((logm - _LM_NODES[0]) / 0.1), 0, len(log_av) - 1).astype(np.intp) if av_by_mass else 0, i_a]
        if by_sfr:
            lw += population_weight(logm, np.log10(np.clip(sfr_frac[i_s] / 1e8 / live[i_s, i_z], 1e-30, None)))
        if use_ir:
            lmod = np.log10(np.clip(amp * LD.ravel()[k], 1e-30, None))
            if iri["mode"] == "measured":
                v = iri["err"] ** 2 + 1 / ga / np.log(10) ** 2
                lw += -0.5 * (lmod - iri["log_lir"]) ** 2 / v - 0.5 * np.log(v / iri["err"] ** 2)
            else:
                lw += log_ndtr((iri["log_lir"] - lmod) / iri["err"])
        for j in np.unique(i_z) if idx else ():
            # Whitening by the individual errors leaves I + u u^T: one uncertain dispersion, shared by all indices.
            here = np.flatnonzero(i_z == j)
            model = index_model(i_s[here], j, i_a[here])
            ci = ru = uu = 0.0
            for name, val, err in idx:
                r, u = (val - model[name][0]) / err, model[name][1] / err
                ci, ru, uu = ci + r * r, ru + r * u, uu + u * u
            lw[here] -= 0.5 * (ci - ru ** 2 / (1 + uu) + np.log1p(uu))
        return np.where(np.isfinite(lw), lw, -np.inf)

    # Most models miss the fluxes by far.  Their weights are bounded from above by the chi2 and the largest value of every other term; where all of
    # them together cannot reach 1e-9 of the total they are left out.
    most = log_z.max() + (0.0 if log_av is None else log_av.max())
    if by_mass:
        most += max(_logz_prior_table(float(x)).max() for x in spec.logz)
    if by_sfr:
        most += PP["log_density"].max() - log_pgrid.min()
    faintest = float(gain.min(where=gain > 0, initial=top))
    floor = max(top - 80.0, 0.0)                                                                # e^-40 below the best chi2
    while True:
        kept = np.flatnonzero(gain > floor)                                                     # flat numbers, increasing
        lw = log_weights(kept)
        mx = lw.max()
        if floor == 0:
            break
        room = mx + np.log(1e-9 / gain.size) - most + 0.5 * chi2_none                           # what 0.5 gain - 0.5 log(gain) of a model left out may be
        w = np.exp(lw - mx)
        if 0.5 * floor - 0.5 * np.log(floor) < room and -0.5 * np.log(faintest) < room and w.sum() ** 2 >= ESS_MIN * np.sum(w * w):
            break
        floor = 2 * room if 1 < 2 * room < floor else 0.0                                       # also 0 for _flatten(), which needs every model
    if not np.isfinite(mx):
        out["error"] = "no model with a positive amplitude"
        flags.append(_flag("no_model", "no model has a positive amplitude: the fluxes are not a galaxy's", "bad"))
        return out
    w = np.exp(lw - mx)
    out["log_evidence"] = float(mx + np.log(w.sum() / gain.size))
    out["ess"] = float(w.sum() ** 2 / np.sum(w ** 2))
    if out["ess"] < ESS_MIN:
        n_finite = int(np.isfinite(lw).sum())
        if n_finite > ESS_MIN:
            w = _flatten(lw - mx, ESS_MIN)
            note = f"intervals widened to an effective {ESS_MIN} models"
        else:
            note = f"only {n_finite} models have finite log weights, so intervals cannot be widened. Check a denser grid"
        flags.append(_flag("few_models", f"effective model count {out['ess']:.1f}: {note}", "check"))
    w /= w.sum()
    out["chi2_min"] = max(chi2_none - top, 0.0)
    rng = np.random.default_rng(seed)
    k = kept[rng.choice(w.size, n_draws, p=w)]
    i_s, i_z, i_a = parts(k)
    amp = Ff.ravel()[k] / FF.ravel()[k]
    ds = amp + rng.standard_normal(n_draws) / np.sqrt(FF.ravel()[k])
    ds = np.where(ds > 0, ds, amp)
    lm_f = np.log10(ds)
    D = pd.DataFrame({"logm": lm_f + np.log10(live[i_s, i_z]), "logm_formed": lm_f, "log_age_mw": np.log10(age_mw[i_s]),
                      "log_age_lw": np.log10(age_lw[i_s, i_z]), "av": np.array([dust[j][0] for j in i_a]), "dust_delta": np.array([dust[j][1] for j in i_a]),
                      "logz": np.asarray(spec.logz)[i_z], **{k: v[i_s] for k, v in extra.items()}})
    sfr = sfr_frac[i_s] * ds / 1e8
    D["log_sfr"] = np.log10(np.clip(sfr, 1e-30, None))
    if use_ir:
        D["log_ldust"] = np.log10(np.clip(ds * LD.ravel()[k], 1e-30, None))
    # Only sampled histories need line strengths. Preserve each draw's age, metallicity and dust node together.
    ew = {q: np.empty(n_draws) for q in (GAS_LINES if return_draws else ("ha_nii",))}
    for j in np.unique(i_z):
        rows = i_z == j
        tr = extra_screen[i_a[rows]] if extra_screen is not None else None
        lines = g.line_ew(M[i_s[rows]], spec.logz[j], young_transmission=tr)
        for q in ew:
            ew[q][rows] = lines[q]
    for q, values in ew.items():
        D["ew_" + q] = values
    if return_draws:
        Fk = np.einsum("nj,njb->nb", M[i_s], B[i_z, i_a])
        for j, b in enumerate(names):
            D["flux_" + b] = ds * Fk[:, j]
    D["log_ssfr"] = D.log_sfr - D.logm
    out.update(_summ(D, OUT_KEYS + (("dust_delta",) if spec.dust == "kc13" else ()) + (("log_ldust",) if use_ir else ()) + ("ew_ha_nii",)))
    out["p_passive"] = float(np.mean(D.log_ssfr < float(passive_threshold(z_hel))))
    best = kept[[np.argmax(lw)]]
    i_s, i_z, i_a = parts(best)
    out["snr"] = float(np.sqrt(gain.ravel()[best[0]]))
    out["model_flux_best"] = dict(zip(names, (Ff.ravel()[best] / FF.ravel()[best] * (M[i_s[0]] @ B[i_z[0], i_a[0]])).tolist()))
    if idx:
        out["index_model_best"], out["index_pull_best"] = {}, {}
        at_best = index_model(i_s, i_z[0], i_a)
        for k, v, e in idx:
            model, error = (float(x[0]) for x in at_best[k])
            out["index_model_best"][k] = model
            out["index_pull_best"][k] = float((v - model) / np.hypot(e, error))
    lo, md, hi = out["log_age_lw_p16"], out["log_age_lw_p50"], out["log_age_lw_p84"]
    out["log_age_lw_p16w"], out["log_age_lw_p84w"] = md - AGE_WIDEN * (md - lo), md + AGE_WIDEN * (hi - md)
    out["family"], out["dust"], out["prior"], out["gas"] = family, spec.dust, prior, dict(g.gas)
    # Compare widths against the same priors used in the fit, conditional on the fitted median mass.
    with np.errstate(divide="ignore"):
        pss = np.log10(np.clip(sfr_frac[:, None] / 1e8 / live, 1e-30, None))
    pw = np.ones_like(live)
    if spec.z_prior == "gallazzi05":
        mass = out["logm_p50"] if z_prior_logm is None else z_prior_logm
        pw *= np.exp(logz_prior(np.asarray(spec.logz), mass))
    if by_sfr:
        pw *= np.exp(population_weight(out["logm_p50"], pss))
    prior_w = {}
    for key, x in (("log_ssfr", pss), ("log_age_lw", np.log10(age_lw))):
        q = _wtd_pct(x.ravel(), pw.ravel(), [16, 84])
        prior_w[key] = float(q[1] - q[0])
    if systematics is True and "logm_p50" in out:
        o2 = fit(T, z_hel, z_cmb, family="delayed" if family == "continuity" else "continuity", dust=spec.dust, bands=list(use.band), spec=spec,
                 n_sigma_limit=n_sigma_limit, n_draws=500, seed=seed, g=g, n_sfh=n_sfh, ir=ir, indices=indices, sigma_kms=sigma_kms, balmer=balmer,
                 systematics=False, checks=checks, ml_check=False, z_prior_logm=z_prior_logm, prior="population" if by_sfr else "flat")
        if "log_age_lw_p50" in o2:
            out["log_age_lw_p50_other_family"] = o2["log_age_lw_p50"]
            out["family_age_dex"] = abs(out["log_age_lw_p50"] - o2["log_age_lw_p50"])
            out["logm_p50_other_family"] = o2["logm_p50"]
            out["family_mass_dex"] = abs(out["logm_p50"] - o2["logm_p50"])
    _assess(out, checks, T, det, z_hel, z_cmb, has_uv, prior_w, systematics, ml_check)
    out["seconds"] = round(time.time() - t0, 3)
    return (out, D) if return_draws else out


def pz_from_quantiles(prob, z, step=0.002):
    """(redshifts, density) for fit_pz() from the percentiles that a photometric-redshift catalogue lists for one galaxy.

    prob: increasing probabilities; z: the redshifts below which they lie.  At least two, for example for the Rubin DP2 catalogues (columns
    <algorithm>_z_...): pz_from_quantiles([0.025, 0.16, 0.5, 0.84, 0.975], [err95_lower, err68_lower, median, err68_upper, err95_upper]).
    Between them z runs linearly in the Gaussian quantile of prob, and on with the slopes at the ends to 3.5 sigma: two or three
    percentiles of a Gaussian give it back.  A second peak is lost, so take the tabulated p(z) where there is one.
    NOT for the 70, 90 and 95 % intervals of Euclid (phz_70_int ...): they are the smallest intervals, not percentiles; Euclid's phz_pdf is
    a table on z = 0, 0.01 ... 6 that fit_pz() takes as it is."""
    prob, z = floats(prob), floats(z)
    if prob.ndim != 1 or prob.shape != z.shape or len(z) < 2 or not (np.isfinite(z).all() and ((prob > 0) & (prob < 1)).all()):
        raise ValueError("give at least two probabilities between 0 and 1 with one finite redshift each")
    if not ((np.diff(prob) > 0).all() and (np.diff(z) > 0).all()):
        raise ValueError("probabilities and redshifts must both increase")
    x = ndtri(prob)
    slope = np.diff(z) / np.diff(x)
    lo, hi = min(x[0], -3.5), max(x[-1], 3.5)
    xk = np.r_[lo, x, hi] if lo < x[0] and hi > x[-1] else x
    zk = np.interp(xk, x, z) + slope[0] * np.minimum(xk - x[0], 0) + slope[-1] * np.maximum(xk - x[-1], 0)
    edges = np.arange(max(zk[0], 0.0), zk[-1] + step, step)
    cdf = ndtr(np.interp(edges, zk, xk))
    return 0.5 * (edges[1:] + edges[:-1]), np.diff(cdf) / step


def _z_cells(x, w, step, low=0.005):
    """Group numbers of increasing x with weights w: groups at least step wide, up to 10 steps while they hold less than low."""
    if step == 0:
        return np.arange(len(x))
    out, start, held, k = np.zeros(len(x), int), x[0], 0.0, 0
    for i in range(len(x)):
        wide = x[i] - start
        if wide >= 10 * step or (wide >= step and max(held, w[i]) >= low):
            start, held, k = x[i], 0.0, k + 1
        out[i] = k
        held += w[i]
    return out


def fit_pz(phot, z, pz, *, same_fluxes, z_cmb=None, n_draws=2000, seed=0, return_draws=False, min_share=1e-3, step=0.01, thresholds=(10.0,), **kw):
    """fit() with an uncertain redshift: one fit per redshift, added up with the weight of each redshift.

    z: increasing heliocentric redshifts; pz: the probability DENSITY there (any scale).  Take steps no wider than the narrowest
    peak's sigma; about 10 to 30 redshifts are enough.  A catalogue's table can be given as it is, for example Rubin's 301 values
    to z 3 or Euclid's 601 to z 6 (from percentiles: pz_from_quantiles): values closer than step in ln(1 + z) become one fit at their mean redshift
    with their summed weight, and stretches with less than 0.5 % of the probability one fit per 10 steps (step 0: every value is one fit).
    A galaxy with sigma_z = 0.03 (1 + z) and a floor of outliers from z 0 to 3 takes 25 to 30 fits.  z_cmb: the CMB redshifts of the same nodes (default as in fit()).
    same_fluxes: say where p(z) comes from, there is no default.  True: a photometric redshift made with the fluxes given here, so p(z)
    holds their information and is used as it is.  False: p(z) is independent of them (a spectrum, the supernova's light curve, a
    luminosity prior); each redshift is then also weighted by how well the galaxy fits there (log_evidence).
    A band that the models do not cover at some redshift is left out there, and with same_fluxes=False at all redshifts (flag 'outside_grid').
    Nodes with less than min_share of the probability are skipped.  Other keywords go to fit().

    Returns fit()'s dict of the most probable node, with the percentiles of every quantity, their *_tot intervals and p_passive replaced
    by those of the mixture; plus z_p2.5 ... z_p97.5, p_logm_above = {threshold: P(log M > threshold)}, n_z and z_nodes, z_weights.
    The errors of a measured redshift are inside the intervals, the systematic terms are fit()'s at the most probable node.
    Quantities that hang on the redshift (mass, distance) stay correlated: take the draws (column z) to use them together.

    1,032 SYNTHETIC hosts at z 0.3-1.6, sigma_z 0.03 (1 + z) and 5 % outliers, p(z) on Euclid's grid, prior='flat', truth inside the 68 / 95 % intervals of log M:
    LSST bands: 0.63 / 0.91 with the point redshift taken as exact, 0.67 / 0.96 here (true redshift 0.70 / 0.97); with Euclid's four bands 0.63 / 0.91
    and 0.71 / 0.97.  Percentiles instead of the table: 0.68 / 0.96.  An outlier stays one: half of the outliers with LSST bands are off by more
    than 0.5 dex with either method (0.10 of the same hosts at the true redshift).  What finds them is p(z) from another source, such as the supernova."""
    z, pz = floats(z), floats(pz)
    if z.ndim != 1 or z.shape != pz.shape or len(z) < 2 or not (np.isfinite(z).all() and (z >= 0).all() and (np.diff(z) > 0).all()):
        raise ValueError("z: at least two non-negative, increasing redshifts, with one density pz each")
    if not (np.isfinite(pz).all() and (pz >= 0).all() and pz.max() > 0):
        raise ValueError("pz must be finite, non-negative and somewhere positive")
    if not isinstance(same_fluxes, (bool, np.bool_)):
        raise ValueError("same_fluxes: True or False")
    if z_cmb is not None and floats(z_cmb).shape != z.shape:
        raise ValueError("z_cmb needs one redshift per node")
    if not step >= 0:
        raise ValueError("step must be 0 (every node is one fit) or positive")
    dz = np.diff(z)
    w = pz * 0.5 * (np.r_[dz, 0.0] + np.r_[0.0, dz])
    w /= w.sum()
    if z[0] == 0 and w[0] > min_share:
        raise ValueError(f"p(z) has {w[0]:.1%} of its probability at z 0, where no galaxy can be fitted")
    held = (w > 0) & (z > 0)
    z, w, zc = z[held], w[held], None if z_cmb is None else floats(z_cmb)[held]
    cell = _z_cells(np.log1p(z), w, step)
    share = np.bincount(cell, w)
    z = np.bincount(cell, w * z) / share
    zc = [None] * len(z) if zc is None else np.bincount(cell, w * zc) / share
    w = share
    g = kw.pop("g", None) or grid(gas=kw.get("gas", "sdss"))
    T = phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)
    bands = list(_selected(T, kw.pop("bands", None)).band)
    nodes = np.flatnonzero(w >= min_share * w.max())
    # The quality of the fits is only compared for same_fluxes=False: then every redshift needs the same bands.
    lost = [] if same_fluxes else [b for b in bands if b not in CLUVER17 and not all(g.covers(b, z[k]) for k in nodes)]
    bands = [b for b in bands if b not in lost]
    fits = {}
    for k in nodes:
        r = fit(phot, z[k], zc[k], bands=bands, g=g, return_draws=True, n_draws=n_draws, seed=seed + int(k), **{**kw, "systematics": False})
        if isinstance(r, tuple):
            fits[k] = r
    if not fits:
        return r
    lw = np.array([np.log(w[k]) + (0.0 if same_fluxes else o["log_evidence"]) for k, (o, _) in fits.items()])
    share = np.exp(lw - lw.max())
    share /= share.sum()
    keys = list(fits)
    top = max(zip(share.round(6), [fits[k][0]["log_evidence"] for k in keys], keys))[2]         # of equal weights the better fit
    rng = np.random.default_rng(seed)
    take = rng.multinomial(n_draws, share)
    D = pd.concat([fits[k][1].iloc[rng.choice(n_draws, n, replace=False)].assign(z=z[k]) for k, n in zip(keys, take) if n], ignore_index=True)
    # fit() at the most probable redshift gives the flags, the grades and the systematic terms
    out = fit(phot, z[top], zc[top], bands=bands, g=g, n_draws=n_draws, seed=seed + int(top), **kw)
    out.update(_summ(D, [c for c in D.columns if f"{c}_p50" in out] + ["z"]))
    for k in GRADE_KEYS:
        if k + "_sys" in out:
            _add_systematic(out, k)
    md = out["log_age_lw_p50"]
    out["log_age_lw_p16w"], out["log_age_lw_p84w"] = md - AGE_WIDEN * (md - out["log_age_lw_p16"]), md + AGE_WIDEN * (out["log_age_lw_p84"] - md)
    out["p_passive"] = float(sum(s * fits[k][0]["p_passive"] for s, k in zip(share, keys)))
    out["p_logm_above"] = {float(t): float(sum(s * np.mean(fits[k][1].logm > t) for s, k in zip(share, keys))) for t in thresholds}
    out.update(n_z=len(keys), z_nodes=z[keys].tolist(), z_weights=share.tolist())
    if out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX and out["grade_logm"] == "ok":
        out["grade"]["logm"] = out["grade_logm"] = "weak"
    if lost:
        out["flags"].append(_flag("outside_grid", f"{', '.join(lost)} left out: incomplete stellar wavelength coverage at some redshift of p(z)", "check"))
    return (out, D) if return_draws else out


# How much heavier fit(prior='flat') makes a galaxy when no band sees redder than a rest wavelength (micron), and the scatter of that (dex): log M of the same REAL
# galaxies (2,498 of COSMOS2020, z 0.2-2.5, i < 25) from u or g to i, z, y, J, H minus log M with all bands to Ks.  At one rest wavelength it stays within
# 0.1 dex from redshift to redshift (0.58 micron: 0.05, 0.16, 0.11, 0.02 at z 0.4, 0.65, 1.3, 1.8); it is 0.1 dex smaller above log M 10.3 and 0.1 larger
# below 9.  SYNTHETIC galaxies of three kinds of history give half of it at 0.3-0.4 micron, so its size belongs to real galaxies like these.
RED_SHIFT_UM = (0.28, 0.34, 0.39, 0.44, 0.49, 0.53, 0.585, 0.635, 0.685, 0.75, 0.85)
RED_SHIFT_DEX = (0.56, 0.33, 0.32, 0.28, 0.24, 0.19, 0.10, 0.04, 0.03, 0.01, 0.0)
RED_SHIFT_SCATTER = (0.27, 0.19, 0.16, 0.145, 0.15, 0.13, 0.10, 0.07, 0.07, 0.045, 0.02)
# The same for prior='optical': 1,308 other galaxies of that field with u to z and u to y.  The two halves of them agree within 0.03 dex.
OPTICAL_SHIFT_UM = (0.29, 0.335, 0.39, 0.45, 0.495, 0.535, 0.58, 0.65, 0.735)
OPTICAL_SHIFT_DEX = (0.10, 0.0, -0.02, -0.03, -0.01, -0.02, -0.03, -0.07, -0.07)
OPTICAL_SHIFT_SCATTER = (0.22, 0.18, 0.14, 0.13, 0.12, 0.09, 0.065, 0.07, 0.05)
FOOTING_DEX = 0.05             # same_footing(): a change of the mean shift between redshift bins above this is reported
FOOTING_BINS, FOOTING_MIN = 5, 30


def same_footing(fits, z=None, threshold=10.0, edges=None):
    """Do the masses of one sample mean the same at every redshift?  Compares the reddest rest wavelength that saw each host.

    fits: results of fit() (a list, or a table with the columns logm_p50 and rest_red_um; rest_blue_um, family, prior, flat_share and z_hel are used where present);
    z: redshifts, if the table has no z_hel; edges: redshift bins (default up to 5 of equal number, 30 hosts or more each).
    With LSST alone the reddest band slides from rest 0.9 micron at z 0.1 to 0.5 at z 1, and masses rise by 0.25 dex without any galaxy
    changing: more hosts pass log M 10, and a step at 10 is mixed with hosts from below it, so a constant step seems to shrink.

    Returns a dict: ok (the expected shift changes by less than FOOTING_DEX between the bins), shift_range (dex, largest minus smallest),
    share_range (the same for the share above threshold: false evolution), step_kept_min, notes, shift (one expected false offset of log M per
    host, positive = too heavy) and table, one row per redshift bin: z_lo, z_hi, n, z (median), rest_red_um (median), logm_shift, shift_sd (its spread about a
    straight line in z: hosts with different bands at one redshift), share_above, share_above_expected (with the shift taken off), step_kept (the part of a true step at the threshold that the
    called classes still show), share_nir (hosts seen beyond rest 1 micron), share_uv (below rest 0.3 micron).
    The shift comes from RED_SHIFT_DEX, measured on REAL field galaxies with prior='flat', and from OPTICAL_SHIFT_DEX for hosts fitted with
    prior='optical', mixed by flat_share where prior='auto' took both.  A table without the columns prior and flat_share counts as 'flat'.  Table from one half, tried on the other half with u to y and 'flat': the share
    above 10 at z 0.8-1.1 is 0.37, expected 0.28, with near-infrared bands 0.30; at z 1.1-1.5 0.45, 0.33 and 0.29; step_kept 0.77 and 0.71 against 0.80 and 0.65.
    On 91 other REAL galaxies (Euclid Q1), g r i z against g r i z VIS Y J H: -0.01, 0.04 and 0.13 dex at z 0.2, 0.4 and 0.6 (50, 31 and 8 galaxies), expected 0.01, 0.04, 0.13.
    It says how large the effect is.  The cure is the same rest-frame coverage for all hosts (near-infrared bands, or bands = those that all
    share) or fit()'s default prior='auto', not the subtraction."""
    T = fits if isinstance(fits, pd.DataFrame) else pd.DataFrame([{k: v for k, v in f.items() if np.isscalar(v)} for f in fits])
    if not {"logm_p50", "rest_red_um"} <= set(T.columns) or (z is None and "z_hel" not in T):
        raise ValueError("fits needs logm_p50 and rest_red_um (both from fit()), and redshifts: z_hel or z=")
    zz, m, red = floats(T["z_hel"] if z is None else z), floats(T.logm_p50), floats(T.rest_red_um)
    if zz.shape != m.shape:
        raise ValueError("give one redshift per fit")
    notes = []
    optical = np.isin(T.prior, ["optical"]) if "prior" in T else np.zeros(len(T), bool)
    other = np.isin(T.family, ["delayed"]) & ~optical if "family" in T else np.zeros(len(T), bool)
    flat = np.where(optical, 0.0, 1.0)
    if "flat_share" in T:                    # prior='auto' between the two
        flat = np.where(np.isfinite(floats(T.flat_share)), floats(T.flat_share), flat)
    shift = (1 - flat) * np.interp(red, OPTICAL_SHIFT_UM, OPTICAL_SHIFT_DEX) + flat * np.interp(red, RED_SHIFT_UM, RED_SHIFT_DEX)
    scatter = (1 - flat) * np.interp(red, OPTICAL_SHIFT_UM, OPTICAL_SHIFT_SCATTER) + flat * np.interp(red, RED_SHIFT_UM, RED_SHIFT_SCATTER)
    shift = np.where(np.isfinite(red) & ~other, shift, np.nan)
    use = np.isfinite(zz) & np.isfinite(m) & np.isfinite(shift)
    if other.any():
        notes.append(f"{other.sum()} hosts fitted with the delayed family are left out: their masses are 0.1 to 0.14 dex lower with a red band, and the shift is not known for them")
    if (~use & ~other).any():
        notes.append(f"{(~use & ~other).sum()} hosts without a mass, a redshift or a band above {SEEN_SNR:g} sigma are left out")
    empty = dict(ok=None, shift_range=np.nan, share_range=np.nan, step_kept_min=np.nan, shift=shift, table=pd.DataFrame())
    if edges is None:
        k = min(FOOTING_BINS, int(use.sum()) // FOOTING_MIN)
        if k < 2:
            return dict(empty, notes=notes + [f"{use.sum()} hosts: {2 * FOOTING_MIN} are needed for two redshift bins, or give edges"])
        edges = np.unique(np.quantile(zz[use], np.linspace(0, 1, k + 1)))
    edges = floats(edges)
    if edges.ndim != 1 or len(edges) < 2 or not (np.diff(edges) > 0).all():
        raise ValueError("edges: at least two increasing redshifts")
    b = np.where(use & (zz >= edges[0]) & (zz <= edges[-1]), np.clip(np.searchsorted(edges, zz, "right") - 1, 0, len(edges) - 2), -1)
    blue = floats(T.rest_blue_um) if "rest_blue_um" in T else np.full(len(T), np.nan)
    p_true = ndtr((m - shift - threshold) / scatter)
    rows = []
    for i in range(len(edges) - 1):
        q, high = b == i, m > threshold
        if not q.any():
            continue
        trend = np.polyval(np.polyfit(zz[q] - zz[q].mean(), shift[q], 1), zz[q] - zz[q].mean()) if q.sum() > 5 and np.ptp(zz[q]) > 0 else shift[q].mean()
        kept = p_true[q & high].mean() - p_true[q & ~high].mean() if (q & high).any() and (q & ~high).any() else np.nan
        rows.append(dict(z_lo=edges[i], z_hi=edges[i + 1], n=int(q.sum()), z=np.median(zz[q]), rest_red_um=np.median(red[q]), logm_shift=shift[q].mean(),
                         shift_sd=(shift[q] - trend).std(), share_above=high[q].mean(), share_above_expected=(m - shift > threshold)[q].mean(), step_kept=kept,
                         share_nir=(red[q] > 1.0).mean(), share_uv=(blue[q] < REST_UV_UM).mean() if np.isfinite(blue[q]).any() else np.nan))
    tab = pd.DataFrame(rows)
    if len(tab) < 2:
        return dict(empty, table=tab, notes=notes + ["fewer than two redshift bins hold hosts"])
    false_share = tab.share_above - tab.share_above_expected
    out = dict(ok=bool(np.ptp(tab.logm_shift) < FOOTING_DEX), shift_range=float(np.ptp(tab.logm_shift)), share_range=float(np.ptp(false_share)),
               step_kept_min=float(tab.step_kept.min()), shift=shift, table=tab, notes=notes)
    if not out["ok"]:
        hi, lo = tab.loc[tab.logm_shift.idxmax()], tab.loc[tab.logm_shift.idxmin()]
        step = f"{hi.step_kept:.0%} of a step at {threshold:g} is left (at z {lo.z:.2f}: {lo.step_kept:.0%})" if np.isfinite([hi.step_kept, lo.step_kept]).all() else "a step is diluted"
        notes.append(f"the hosts at z {hi.z:.2f} are seen to rest {hi.rest_red_um:.2f} micron, those at z {lo.z:.2f} to {lo.rest_red_um:.2f}: their masses are expected {out['shift_range']:.2f} dex "
                     f"heavier for that reason alone, the share above {threshold:g} is off by {false_share[hi.name]:+.2f}, and {step}.  "
                     "Do not compare a host step between these redshifts before all hosts have the same rest-frame bands")
    if tab.shift_sd.max() > FOOTING_DEX:
        w = tab.loc[tab.shift_sd.idxmax()]
        notes.append(f"near z {w.z:.2f} the expected shift differs by {w.shift_sd:.2f} dex (one sigma) from host to host: hosts with different bands are mixed")
    if np.ptp(tab.share_uv.dropna()) > 0.5 if tab.share_uv.notna().any() else False:
        notes.append("the share of hosts seen below rest 0.3 micron changes with redshift: star-formation rates and ages do not mean the same either")
    return out


def _summ(D, keys=OUT_KEYS):
    o = {}
    for c in keys:
        p = np.nanpercentile(D[c].to_numpy(float), [2.5, 16, 50, 84, 97.5])
        o.update({f"{c}_p2.5": p[0], f"{c}_p16": p[1], f"{c}_p50": p[2], f"{c}_p84": p[3], f"{c}_p97.5": p[4]})
    return o


def check_bands(phot, z_hel, z_cmb=None, pull_max=4.0, extra=("ps1_g", "ps1_r", "ps1_i", "ps1_z", "2mass_j", "2mass_h", "2mass_ks"), **kw):
    """Leave-one-out pulls: withhold a band's measurements and compare its flux with the prediction, in units
    of hypot(err_total, the spread of the prediction over the posterior).  Fitted bands and the `extra` check bands that
    were measured are tested, if they have a flux, an error and full wavelength coverage.  The worst band beyond pull_max
    is marked and left out, and the rest are tested again (one bad band otherwise drags its neighbours' pulls).  A suspect
    band does not describe the same light as the others: aperture, blend, shredded UV total, AGN or a wrong match.
    Returns a DataFrame band, flux, predicted, pred_sd, pull, suspect (last round; a suspect's pull is from its round)."""
    T = (phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)).copy()
    T = T[_usable(T)]                                      # fit() leaves the others out too: there is nothing to compare
    z_cmb = _z_cmb(phot, z_hel, z_cmb)[0]                 # the copies below have no position
    fitted = _selected(T, kw.get("bands"))
    test = list(T[(T.status == "ok") & (T.band.isin(fitted.band) | T.band.isin(extra))].band)
    if test:
        g = kw.get("g") or grid()
        test = [b for b in test if g.covers(b, z_hel)]
    out, bad = {}, []
    while True:
        rows = {}
        for b in [x for x in test if x not in bad]:
            T2, _ = _withhold(T, bad)
            r = fit(T2, z_hel, z_cmb, predict_bands=[b], return_draws=True, **kw)
            x = T[T.band == b].iloc[0]
            if not isinstance(r, tuple):
                rows[b] = dict(band=b, flux=x.flux, predicted=np.nan, pred_sd=np.nan, pull=np.nan, suspect=False)
                continue
            q = np.percentile(r[1]["flux_" + b], [16, 50, 84])
            sd = 0.5 * (q[2] - q[0])
            rows[b] = dict(band=b, flux=x.flux, predicted=q[1], pred_sd=sd, pull=(x.flux - q[1]) / np.hypot(x.err_total, sd), suspect=False)
        out.update(rows)
        worst = max(rows.values(), key=lambda d: abs(d["pull"]) if np.isfinite(d["pull"]) else -1, default=None)
        if worst is None or not abs(worst["pull"]) > pull_max or len(test) - len(bad) <= 4:
            break
        worst["suspect"] = True
        bad.append(worst["band"])
    return pd.DataFrame(list(out.values()), columns=["band", "flux", "predicted", "pred_sd", "pull", "suspect"])


# ------------------------------------------------------------------ star formation from the UV and 22 micron
def sfr_uv_ir(phot, z_cmb, z_hel=None):
    """log SFR (Msun/yr, Kroupa) from luminosities, no SED fit: FUV and NUV alone (no dust correction, Kennicutt & Evans 2012
    log C 43.35 / 43.17), W4 alone (24 micron calibration, log C 42.69, W4's 22 micron taken as 24), and the hybrids
    L_FUV + 3.89 L_24, L_NUV + 2.26 L_24 (Hao+11).  nu L_nu at the observed wavelength (no K correction; fine below z 0.1).
    W4 in passive galaxies holds dust heated by old stars: an upper bound there.  nan where a band is missing or not > 0."""
    T = phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)
    dl = sky.COSMO.luminosity_mpc(z_cmb, z_hel) * MPC_CM

    def L(band):
        r = T[(T.band == band) & (T.status == "ok")]
        if not len(r) or not r.flux.iloc[0] > 0:
            return np.nan
        return 4 * np.pi * dl ** 2 * (C_AA / (BANDS[band].lam_um * 1e4)) * r.flux.iloc[0] * 1e-29
    lf, ln, l4 = L("galex_fuv"), L("galex_nuv"), L("wise_w4")
    lg = lambda x: float(np.log10(x)) if np.isfinite(x) and x > 0 else np.nan
    return dict(log_sfr_fuv=lg(lf) - 43.35, log_sfr_nuv=lg(ln) - 43.17, log_sfr_w4=lg(l4) - 42.69,
                log_sfr_fuv_w4=lg(lf + 3.89 * l4) - 43.35, log_sfr_nuv_w4=lg(ln + 2.26 * l4) - 43.17)


# ------------------------------------------------------------------ Bagpipes backend (optional)
def continuity_bin_edges_myr(t_univ_gyr, n_log=4):
    """Leja+19-style edges (Myr): 0, 30, 100, then n_log log-spaced edges to 0.85 t_univ, then t_univ (7 bins)."""
    t = 1e3 * float(t_univ_gyr)
    e = np.concatenate([[0.0, 30.0, 100.0], np.logspace(2, np.log10(0.85 * t), n_log + 1)[1:], [t]])
    if np.any(np.diff(e) <= 0):
        raise ValueError("non-increasing continuity bin edges")
    return [float(x) for x in e]


def bagpipes_instructions(z_hel, family="continuity", dust="flat", logu=-3.0):
    """Bagpipes fit_instructions with checked settings: Calzetti A_V
    U[0, 3] ('flat') or Exp(0.3) ('exp03'), eta 1, t_bc 10 Myr, nebular logU -3, Z log-uniform 0.05-2.5 Zsun, mass formed
    10^6-10^13; 'continuity': 7 bins, Student-t (scale 0.3, df 2) on adjacent log SFR ratios; 'delayed': age 0.03 Gyr - t_U
    (uniform), tau 0.1-15 Gyr (log).  Redshift fixed at z_hel."""
    if family not in ("continuity", "delayed") or dust not in ("flat", "exp03"):
        raise ValueError("family: continuity or delayed; dust: flat or exp03")
    tu = float(age_universe_gyr(z_hel))
    fi = {"redshift": float(z_hel), "t_bc": 0.01, "nebular": {"logU": float(logu)},
          "dust": {"type": "Calzetti", "Av": (0.0, 3.0), "eta": 1.0} if dust == "flat" else
          {"type": "Calzetti", "Av": (0.0, 3.0), "Av_prior": "exponential", "Av_prior_scale": 0.3, "eta": 1.0}}
    met = (0.05, 2.5)
    if family == "delayed":
        fi["delayed"] = {"age": (0.03, round(tu, 4)), "tau": (0.1, 15.0), "tau_prior": "log_10", "massformed": (6.0, 13.0),
                         "metallicity": met, "metallicity_prior": "log_10"}
    else:
        e = continuity_bin_edges_myr(tu)
        c = {"massformed": (6.0, 13.0), "metallicity": met, "metallicity_prior": "log_10", "bin_edges": e}
        for i in range(1, len(e) - 1):
            c.update({f"dsfr{i}": (-10.0, 10.0), f"dsfr{i}_prior": "student_t", f"dsfr{i}_prior_scale": 0.3, f"dsfr{i}_prior_df": 2})
        fi["continuity"] = c
    return fi


def bagpipes_filters(folder, bands, g=None):
    """Write Bagpipes filter files (Angstrom, photon response) for `bands` into folder; returns their paths in order."""
    g, folder = g or grid(), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for b in bands:
        w, r = g.filter(BANDS[b].filt)
        p = folder / f"{BANDS[b].filt}.dat"
        np.savetxt(p, np.c_[w, r], fmt="%.4f %.6e")
        out.append(str(p))
    return out


def fit_bagpipes(phot, z_hel, z_cmb=None, *, family="continuity", dust="flat", n_live=400, n_posterior=500, seed=0, workdir="bagpipes_run",
                 run_id="host", bands=None, mass_norm_logsd=0.0, limits="drop"):
    """Run Bagpipes (needs bagpipes + nautilus; heavy: ~3-7 min per galaxy on one core) with bagpipes_instructions.
    Bagpipes has no censored likelihood.  limits='drop' (default) leaves 'limit' rows
    out; 'zero' enters them as flux 0 +- the 1-sigma limit, a Gaussian penalty that pulls a galaxy with a shallow GALEX
    non-detection to passive (one REAL case: log sSFR -9.8 -> -12.2, chi2 0.4 -> 22).  fit() treats limits properly
    (censored).  Masses and SFR are moved
    from Bagpipes' D_L(z_hel) to D_L = (1 + z_hel) D_M(z_cmb).  mass_norm_logsd: a band-common normalisation error (dex,
    e.g. sga_measurements' norm_mag_err x 0.4) added to logm and log_sfr draws only.  Returns (summary dict, draws DataFrame)."""
    try:
        import bagpipes as pipes
        from bagpipes.models.stellar_model import stellar
        from bagpipes import config as bcfg
    except ImportError as e:
        raise ImportError("fit_bagpipes needs bagpipes and nautilus-sampler (pip install bagpipes nautilus-sampler); "
                          "use fit() for the fast grid") from e
    import os
    T = phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)
    use = _selected(T, bands)
    use = use[use.status.isin(["ok", "limit"] if limits == "zero" else ["ok"])]
    if (use.status == "ok").sum() < 4:
        raise ValueError("fewer than four detected fit bands")
    z_cmb = _z_cmb(phot, z_hel, z_cmb)[0]
    work = Path(workdir).resolve()
    filt = bagpipes_filters(work / "filters", list(use.band))
    data = np.c_[np.where(use.status == "ok", use.flux, 0.0), np.where(use.status == "ok", use.err_total, use.get("limit", np.nan))]
    galaxy = pipes.galaxy(run_id, lambda _id: data, spectrum_exists=False, filt_list=filt, phot_units="mujy")
    fi = bagpipes_instructions(z_hel, family, dust)
    for sub in ("pipes/plots/r", "pipes/posterior/r", "pipes/cats", "pipes/pdfs/r"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    np.random.seed(seed)
    pipes.utils.working_dir = str(work)
    os.chdir(work)
    try:
        t0 = time.time()
        ft = pipes.fit(galaxy, fi, run="r", n_posterior=n_posterior)
        ft.fit(verbose=False, n_live=n_live, sampler="nautilus", use_MPI=False, pool=1)
        wall = time.time() - t0
        rows = np.array(ft.posterior.samples2d)
        rf = grid().filter("sdss2010-r")
        rw = np.arange(rf[0][0] - 50, rf[0][-1] + 50, 5.0)
        Lr = np.einsum("lza,l->za", stellar(rw).grid * np.interp(rw, rf[0], rf[1], 0, 0)[:, None, None] * rw[:, None, None], np.gradient(rw))
        dmass = 2 * np.log10(sky.COSMO.comoving_mpc(z_cmb) / sky.COSMO.comoving_mpc(z_hel))
        D = {k: np.zeros(len(rows)) for k in ("logm", "logm_formed", "log_age_mw", "log_age_lw", "log_sfr", "log_ssfr", "av", "logz", "chi2")}
        ft.fitted_model._update_model_components(rows[0])
        mg = pipes.model_galaxy(ft.fitted_model.model_components, filt_list=filt)
        obs, err = galaxy.photometry[:, 1], galaxy.photometry[:, 2]
        for i, r in enumerate(rows):
            ft.fitted_model._update_model_components(r)
            mg.update(ft.fitted_model.model_components)
            h = mg.sfh
            D["logm"][i], D["logm_formed"][i] = h.stellar_mass + dmass, h.formed_mass + dmass
            D["log_age_mw"][i] = np.log10(h.mass_weighted_age)
            wl = h.ceh.grid * Lr
            D["log_age_lw"][i] = np.log10((wl.sum(0) * bcfg.age_sampling).sum() / wl.sum() / 1e9)
            D["log_sfr"][i] = np.log10(h.sfr) + dmass if h.sfr > 0 else -99.0
            D["log_ssfr"][i] = h.ssfr if np.isfinite(h.ssfr) else -20.0
            mc = ft.fitted_model.model_components
            D["av"][i], D["logz"][i] = mc["dust"]["Av"], np.log10(mc[family]["metallicity"])
            D["chi2"][i] = float(np.sum((obs - mg.photometry) ** 2 / err ** 2))
        if mass_norm_logsd > 0:
            j = np.random.default_rng(seed + 7).normal(0, mass_norm_logsd, len(rows))
            D["logm"] += j; D["logm_formed"] += j; D["log_sfr"] += j
        D = pd.DataFrame(D)
        D["log_ssfr"] = np.maximum(D.log_ssfr, -20.0)
        out = dict(_summ(D), chi2_min=float(D.chi2.min()), n_bands=int((use.status == "ok").sum()), seconds=round(wall, 1), family=family, dust=dust,
                   n_live=n_live, seed=seed, distance_log_mass_shift=float(dmass), bagpipes=getattr(pipes, "__version__", "unknown"),
                   p_passive=float(np.mean(D.log_ssfr < passive_threshold(z_hel))), instructions=json.dumps(fi, default=str))
        return out, D
    finally:
        os.chdir(cwd)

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
import threading
import time
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr, ndtri

from . import _astrometry, _native, _ps1, _xsc, frames, query, sedgrids, sky
from ._arrays import floats
from ._gcat import gcat_measurements as gcat_measurements, validate_aperture as _validate_uv
from ._photometry import (conditional_flux as _conditional_flux, grid_joint as _grid_joint, grid_prediction as _grid_prediction,
                          mix_joint as _mix_joint, mix_predictions as _mix_predictions, photometry_hash as photometry_hash,
                          supplied_covariance as _supplied_covariance)
from ._redshifts import Z_MAX, Z_MIN, positive_flag
from .hostparams import age_universe_gyr, passive_threshold
from .measure import DATA, _thresholds, load_filter, posterior_above
from . import _amplitude, _fluxregion, _massgrid, _passbands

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
    if w[0] <= 0:
        raise ValueError("give positive wavelengths")
    if (r < 0).any() or not r.max() > 0:
        raise ValueError("the response must be non-negative and somewhere positive")
    if not w[-1] > 1000.0:
        raise ValueError(f"the filter ends at {w[-1]:g} Angstrom: check the unit")
    if not (np.isfinite(floor) and floor >= 0) or (mw is not None and not (np.isfinite(mw) and mw >= 0)):
        raise ValueError("floor and mw must be finite and non-negative")
    r = np.where(r > 1e-3 * r.max(), r, 0.0) / r.max()                # traces far from the band would ask for wavelengths the models lack
    w, r = _passbands.support(w, r)
    BANDS[name] = Band("added:" + name, None if mw is None else float(mw), float(floor), bool(fit),
                       _passbands.pivot(w, r) * 1e-4)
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
    """Nanomaggies (AB, zero point 22.5) to microJy. Errors need finite positive ivar (nmgy^-2). Keep signed fluxes."""
    f = floats(flux) * UJY_PER_NMGY
    if ivar is None:
        return f
    iv = floats(ivar)
    return f, UJY_PER_NMGY / np.sqrt(np.where(np.isfinite(iv) & (iv > 0), iv, np.nan))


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
    """One band from one catalogue in microJy. Set ab_offset=0 for AB and mw_transmission=1 for dereddened fluxes.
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


def _check_colour_inputs(measurements):
    """Check that shared terms really refer to the same measurements before applying any corrections."""
    anchors, denominator = {}, None
    for m in measurements:
        meta = m.flags or {}
        if m.status != "ok" or meta.get("colour_denominator") != "sdss_r" or "anchor_flux" not in meta:
            continue
        name = meta["anchor"]
        a = floats([meta["anchor_flux"], meta["anchor_err"], meta["anchor_transmission"], meta["anchor_ab_offset"]])
        r = floats([meta["model_r_flux"], meta["model_r_err_frac"]])
        if not np.array_equal(anchors.setdefault(name, a), a, equal_nan=True):
            raise ValueError(f"inconsistent {name} anchor in SDSS colours")
        if denominator is not None and not np.array_equal(denominator, r):
            raise ValueError("inconsistent SDSS r denominator in transferred colours")
        denominator = r
    if anchors:
        for m in measurements:
            if m.band in anchors:
                v = floats([m.flux, m.err, m.mw_transmission, m.ab_offset])
                if m.status != "ok" or not np.array_equal(anchors[m.band], v, equal_nan=True):
                    raise ValueError(f"{m.band} differs from the anchor used for the SDSS colours")


def combine(measurements, ebv_sfd, floors=None, fit=None):
    """Measurements to one table: AB offset once, Milky Way once (released transmission, else coefficient x E(B-V)_SFD98,
    never both), floors in quadrature after both.  Returns (table, ledger).

    table columns: band, flux, err (statistical), err_total, limit (1-sigma, non-detections), status, fit, source, aperture,
    floor, mw_mag, ab_offset, lam_um, flags.  A duplicate band raises; a non-finite 'ok' flux becomes 'dropped_nonfinite'.
    """
    floors, fit = floors or {}, fit or {}
    measurements = list(measurements)
    _check_colour_inputs(measurements)
    rows, ledger, seen = [], [], set()
    for m in measurements:
        if m.band not in BANDS:
            raise ValueError("unknown band " + m.band)
        if m.band in seen:
            raise ValueError("duplicate measurement for band " + m.band)
        seen.add(m.band)
        b = BANDS[m.band]
        meta = dict(m.flags or {})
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
            if meta.get("colour_denominator") == "sdss_r":
                # The raw transferred measurement is F_X * F_anchor / F_model,r.
                # The AB and foreground conversion above acts on X only. Record
                # the remaining factor on the model side of the likelihood.
                anchor_t = floats(meta.get("anchor_transmission")).item()
                if not np.isfinite(anchor_t):
                    anchor_t = 10 ** (-.4 * mw_coefficient(meta["anchor"]) * float(ebv_sfd))
                denom_t = 10 ** (-.4 * mw_coefficient("sdss_r") * float(ebv_sfd))
                if not 0 < anchor_t <= 1 or not 0 < denom_t <= 1:
                    raise ValueError("invalid Milky Way transmission in SDSS colour transfer")
                delta_ab = float(meta.get("anchor_ab_offset", 0.)) - SDSS_AB_OFFSET["r"]
                meta["transfer_factor"] = step["transfer_factor"] = float(anchor_t / denom_t * 10 ** (.4 * delta_ab))
        fl = floors.get(m.band, b.floor)
        if not (np.isfinite(fl) and fl >= 0):
            raise ValueError(f"need a finite nonnegative error floor for {m.band}")
        et = float(np.hypot(e, fl * abs(f))) if st == "ok" else (lim if st == "limit" else np.nan)
        step.update(floor_frac=fl, err_total_out=et)
        ledger.append(step)
        rows.append(dict(band=m.band, flux=f, err=e, err_total=et, limit=lim, status=st, fit=bool(fit.get(m.band, b.fit)) and st in ("ok", "limit"),
                         source=m.source, aperture=m.aperture, floor=fl, mw_mag=mw, ab_offset=m.ab_offset, lam_um=b.lam_um, flags=json.dumps(meta, default=str)))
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
        return frames.zcmb(z_hel, float(h["ra"]), float(h["dec"])), True
    return z_hel, False


def _usable(T):
    """Which rows the likelihood can take: 'ok' needs a finite flux and a positive error, 'limit' a positive limit."""
    f, e, l = (pd.to_numeric(T[c], errors="coerce").to_numpy(float) if c in T else np.full(len(T), np.nan) for c in ("flux", "err_total", "limit"))
    pos = lambda x: np.isfinite(x) & (x > 0)
    return ((T.status.isin(["ok"]).to_numpy(bool) & np.isfinite(f) & pos(e))
            | (T.status.isin(["limit"]).to_numpy(bool) & pos(l)))


def _band_names(bands):
    """Keep a one-pass selection stable through node, mixture and diagnostic refits."""
    if bands is None:
        return None
    return (bands,) if isinstance(bands, str) else tuple(bands)


def _refit_inputs(phot, options):
    # Each pass must see the same measurements, including any held-out rows.
    for name in ("bands", "predict_bands"):
        if name in options:
            options[name] = _band_names(options[name])
    for name in ("thresholds", "grid_quantiles"):
        if name in options and hasattr(options[name], "__next__"):
            options[name] = tuple(options[name])
    return phot if isinstance(phot, (Photometry, pd.DataFrame)) else pd.DataFrame(phot)


def _fit_table(phot, bands):
    """Discard inactive alternatives to selected rows before interpreting shared metadata.

    Keep single auxiliary measurements (including the W3/W4 constraints) and
    rejected placeholders. An explicit band list overrides 'fit', in which
    case conflicting measurements still need a choice from the caller.
    """
    t = phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)
    if bands is not None or "fit" not in t or not t.band.duplicated().any():
        return t
    valid = t.status.isin(["ok", "limit"])
    active = t.fit.isin([True, "True", "true", "1"])
    shadowed = valid & ~active & t.band.isin(t.band[valid & active])
    return t[~shadowed]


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


def _check_independent_limits(table):
    """A flux ratio tied to a measured total has no independent Gaussian depth."""
    limits = set(table.band[table.status == "limit"])
    if limits:
        for i, meta in _transfers(table).items():
            b, anchor = table.band.iloc[i], meta["anchor"]
            if b in limits:
                raise ValueError(f"{b} is a transferred colour and cannot supply an independent flux limit. "
                                 "Use the signed measurement or a native survey depth.")
            if anchor in limits:
                raise ValueError(f"{anchor} is a limit but {b} depends on its measured total. Reassemble the colours.")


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
                prefix = _R_APERTURES[survey][0]
                for suffix in ("_mag", "_min_snr", "_pull"):
                    checks.pop(prefix + suffix, None)
    return table[~drop], checks


def _transfer_anchor(table, i, meta):
    """A saved SDSS source name and its covariance metadata encode the same anchor."""
    anchor = meta["anchor"]
    if not isinstance(anchor, str) or not anchor:
        raise ValueError("invalid colour anchor")
    prefix = "SDSS_DR17_model_x_"
    if "source" in table:
        source = str(table.source.iloc[i])
        if source.startswith(prefix) and source != prefix + anchor:
            raise ValueError(f"inconsistent colour anchor for {table.band.iloc[i]} in source and flags")
    return anchor


def _check_shared_colours(table, transfers, where):
    """Reject contradictory colour metadata in saved or joined photometry."""
    recorded = {}
    for i, meta in transfers.items():
        name = _transfer_anchor(table, i, meta)
        if where.get(name) in transfers:
            raise ValueError("invalid or chained colour anchor")
        if meta.get("colour_denominator", "sdss_r") != "sdss_r":
            raise ValueError("unknown colour denominator")
        for key in ("anchor_flux", "anchor_err", "anchor_err_frac", "anchor_ab_offset",
                    "anchor_transmission", "transfer_factor", "model_r_flux", "model_r_err_frac"):
            if key not in meta:
                continue
            v = _num(meta, key)
            if key == "anchor_transmission" and np.isnan(v):
                continue  # E(B−V) correction applied by combine()
            if not np.isfinite(v) or (key != "anchor_ab_offset" and v <= 0.):
                raise ValueError(f"invalid colour field {key}")
            label = "SDSS r denominator" if key.startswith("model_r") else f"{name} anchor"
            if recorded.setdefault((label, key), v) != v:
                raise ValueError(f"inconsistent {label} in transferred colours ({key})")

        # Old tables lack some or all of these fields. Check the terms
        # actually present, allowing for rounding of calibrated CSV rows.
        def same(a, b):
            if not np.isclose(a, b, rtol=1.e-6, atol=1.e-12):
                raise ValueError(f"inconsistent {name} anchor in transferred colours")

        frac = _num(meta, "anchor_err_frac")
        if np.isfinite(frac) and {"anchor_flux", "anchor_err"} <= meta.keys():
            same(_num(meta, "anchor_err"), _num(meta, "anchor_flux")*frac)
        if name not in where:
            continue
        anchor = table.iloc[where[name]]
        if not _num(anchor, "flux") > 0.:
            raise ValueError(f"{name} colour anchor needs a positive flux")
        if np.isfinite(frac) and "err" in anchor:
            same(_num(anchor, "err"), _num(anchor, "flux")*frac)
        if "anchor_ab_offset" in meta and "ab_offset" in anchor:
            same(_num(anchor, "ab_offset"), _num(meta, "anchor_ab_offset"))
        transmission = _num(meta, "anchor_transmission")
        if np.isfinite(transmission) and "mw_mag" in anchor:
            same(_num(anchor, "mw_mag"), -2.5*np.log10(transmission))
        if "anchor_flux" in meta and "mw_mag" in anchor and "ab_offset" in anchor:
            with np.errstate(over="ignore"):
                scale = np.power(10., .4*(_num(anchor, "mw_mag")-_num(anchor, "ab_offset")))
            same(_num(anchor, "flux"), _num(meta, "anchor_flux")*scale)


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
    _check_shared_colours(T, transfers, where)
    # Columns are responses to a one-sigma fluctuation in the named measurement.
    shared = {}
    denominator = np.zeros(len(T))
    for i, meta in transfers.items():
        name = meta["anchor"]
        if T.band.iloc[i] == "sdss_r" or name == T.band.iloc[i]:
            raise ValueError("a transferred r/r colour duplicates its anchor. Reassemble the photometry")
        j = where.get(name)
        response = shared.setdefault(name, np.zeros(len(T)))
        frac = _num(meta, "anchor_err_frac") if "anchor_err_frac" in meta else None
        if j is not None:
            if frac is None and "err" in T and flux[j] > 0:
                frac = _num(T.iloc[j], "err") / flux[j]
            if frac is None or not np.isfinite(frac) or frac < 0:
                raise ValueError("missing statistical error of the shared anchor. Reassemble the photometry")
            response[j] = _num(T.iloc[j], "err") if "err" in T else flux[j] * frac
        if len(transfers) > 1 and (frac is None or "model_r_err_frac" not in meta):
            raise ValueError("multiple SDSS colour transfers need shared r errors. Reassemble the photometry")
        if frac is not None:
            response[i] = flux[i] * frac
        if "model_r_err_frac" in meta:
            denominator[i] = -flux[i] * _num(meta, "model_r_err_frac")
    J = np.column_stack([*shared.values(), denominator])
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


def _model_data(f, iv, n):
    """Require a measurement and, when provided, coverage of its central pixel."""
    return np.isfinite(f) & np.isfinite(iv) & (iv > 0) & (np.isnan(n) | (np.isfinite(n) & (n > 0)))


def _model_transmission(t):
    """Missing transmission may use E(B-V). A corrupt value cannot."""
    return np.isnan(t) | ((t > 0) & (t <= 1))


def _tractor_bands(north):
    return {"g": "bass_g" if north else "decam_g", "r": "bass_r" if north else "decam_r", "i": None if north else "decam_i",
            "z": "mzls_z" if north else "decam_z", "w1": "wise_w1", "w2": "wise_w2", "w3": "wise_w3", "w4": "wise_w4"}


def tractor_measurements(row, bands=("g", "r", "i", "z", "w1", "w2", "w3", "w4")):
    """Legacy Surveys Tractor row (DR9/DR10/DR11 column names) to Measurements: one model total for every band, WISE forced
    photometry included (catalogue WISE fluxes are already AB).  Releases in sky.LS_NORTH_RELEASES are BASS/MzLS (no i band), every
    other one is DECam: 9010 is DR9 SOUTH (read as north, an old galaxy's log M comes out 0.02-0.06 dex low)."""
    if isinstance(row, (dict, pd.Series)) and "release" not in row and "RELEASE" not in row:
        if {"TARGETID", "LS_ID", "PHOTSYS", "Z_RR", "ZWARN_RR"} <= {str(k).upper() for k in row.keys()}:
            raise ValueError("possible dust-corrected FastSpecFit METADATA, check the source and use fastspecfit_measurements")
    north = np.isfinite(_num(row, "release")) and int(_num(row, "release")) in sky.LS_NORTH_RELEASES
    names = _tractor_bands(north)
    src = f"LS_tractor_release_{int(_num(row, 'release')) if np.isfinite(_num(row, 'release')) else 'unknown'}"
    out = []
    for b in bands:
        band = names[b]
        if band is None:
            continue
        f, iv, t, n = (_num(row, k + b) for k in ("flux_", "flux_ivar_", "mw_transmission_", "nobs_"))
        if not _model_data(f, iv, n):
            out += missing([band], "no_data", src, "no central exposure, nonfinite flux or invalid inverse variance")
            continue
        if not _model_transmission(t):
            out += missing([band], "rejected", src, "invalid Milky Way transmission")
            continue
        fl = {k: _num(row, f"{k}_{b}") for k in ("fracflux", "fracmasked", "fracin", "nobs", "rchisq") if np.isfinite(_num(row, f"{k}_{b}"))}
        fu, eu = nmgy_to_ujy(f, iv)
        out.append(Measurement(band, float(fu), float(eu), src, "tractor_model_total", t if np.isfinite(t) else None, 0.0, "ok", flags=fl))
    return out


def _named_row(row, catalogue, case=str.lower):
    """One FITS, Astropy or pandas record. Preserve masked scalars and exact integer fields."""
    if isinstance(row, pd.DataFrame) or hasattr(row, "add_row") or getattr(row, "ndim", 0) > 1:
        raise ValueError(f"supply one {catalogue} row")
    keys = getattr(row, "colnames", None) or getattr(getattr(row, "dtype", None), "names", None)
    if keys is None:
        keys = row.keys() if hasattr(row, "keys") else getattr(getattr(row, "array", None), "names", None)
    if keys is None or isinstance(row, np.ndarray) and row.ndim:
        raise ValueError(f"supply one {catalogue} row with named fields")
    data = {}
    for key in keys:
        k = case(str(key))
        if k in data:
            raise ValueError(f"duplicate {catalogue} field {k}")
        data[k] = row[key]
    return data


def _matched_tractor(tractor, targetid, ls_id):
    """Accept diagnostics only from the exact imaging assignment of this DESI target."""
    data = _named_row(tractor, "Tractor", str.upper)
    expected = dict(TARGETID=targetid, LS_ID=ls_id, RELEASE=ls_id >> 40, BRICKID=(ls_id >> 16) & 0xffffff, OBJID=ls_id & 0xffff)
    for key, value in expected.items():
        if key not in data and key not in ("TARGETID", "LS_ID"):
            continue
        try:
            if _exact_ls_id(data.get(key)) != value:
                raise ValueError
        except ValueError:
            raise ValueError(f"Tractor {key} must exactly match the FastSpecFit imaging assignment") from None
    return data


def fastspecfit_measurements(row, bands=("g", "r", "z", "w1", "w2", "w3", "w4"), *, tractor=None):
    """DESI DR1 Iron FastSpecFit VAC v3.0 METADATA total photometry for one matched source.

    Use the original FITS row or a mapping with exact TARGETID, LS_ID and PHOTSYS (N or S).
    The released total FLUX_* and FLUX_IVAR_* are already corrected for the Milky Way.
    Preserve MW_TRANSMISSION_* only for audit. Exclude fibre and synthetic model fluxes.
    Call combine(measurements, np.nan) on these bands alone. They share Legacy Surveys
    imaging with Tractor, so never add them as independent detections of the same light.
    Optionally supply one matched DESI Tractor row with TARGETID and LS_ID to keep
    per-band FRACFLUX diagnostics. The optional row never replaces fluxes or errors.
    Check the galaxy identity and redshift separately. See the FastSpecFit data model
    at https://fastspecfit.readthedocs.io/en/latest/fastspec.html.
    """
    data = _named_row(row, "METADATA", str.upper)
    if not any("FLUX_" + k in data for k in ("G", "R", "Z", "W1", "W2", "W3", "W4")):
        raise ValueError("expected total flux columns from FastSpecFit METADATA")
    flags = dict(dereddened=True)
    for key in ("TARGETID", "LS_ID"):
        try:
            value = _exact_ls_id(data.get(key))
            if not value:
                raise ValueError
        except ValueError:
            raise ValueError(f"require an exact positive {key} in METADATA") from None
        flags[key.lower()] = str(value)
    system = data.get("PHOTSYS")
    system = (system.decode("ascii", errors="replace") if isinstance(system, bytes) else str(system)).strip().upper()
    if system not in ("N", "S"):
        raise ValueError("FastSpecFit PHOTSYS must be N or S")
    release = int(flags["ls_id"]) >> 40
    if release not in (9010, 9011, 9012):
        raise ValueError("expected a DR9 LS_ID for FastSpecFit Iron v3.0")
    if (system == "N") != (release == 9011):
        raise ValueError("FastSpecFit PHOTSYS disagrees with the DR9 LS_ID")
    flags["photsys"] = system
    qa = _matched_tractor(tractor, int(flags["targetid"]), int(flags["ls_id"])) if tractor is not None else {}
    names = _tractor_bands(system == "N")
    if isinstance(bands, str) and bands.lower() in names:
        bands = [bands]
    selected = [str(b).lower() for b in bands]
    if len(set(selected)) != len(selected) or any(b not in names or b == "i" for b in selected):
        raise ValueError("give each FastSpecFit band at most once from g, r, z, w1, w2, w3, w4")
    src, out = "DESI_DR1_Iron_FastSpecFit_v3.0", []
    for b in selected:
        f, iv, trans = (_num(data, k + b.upper()) for k in ("FLUX_", "FLUX_IVAR_", "MW_TRANSMISSION_"))
        meta = dict(flags, input_mw_transmission=trans if np.isfinite(trans) else None)
        if qa and np.isfinite(overlap := _num(qa, "FRACFLUX_" + b.upper())):
            meta["fracflux"] = overlap
        if not _model_data(f, iv, np.nan):
            m = missing([names[b]], "no_data", src, "missing flux or invalid inverse variance")[0]
            m.flags.update(meta)
        else:
            flux, err = nmgy_to_ujy(f, iv)
            m = Measurement(names[b], float(flux), float(err), src, "tractor_model_total", mw_transmission=1., flags=meta)
        out.append(m)
    return out


def _sga_bands(north):
    return {"G": "bass_g" if north else "decam_g", "R": "bass_r" if north else "decam_r", "I": None if north else "decam_i",
            "Z": "mzls_z" if north else "decam_z", "FUV": "galex_fuv", "NUV": "galex_nuv", "W1": "wise_w1", "W2": "wise_w2", "W3": "wise_w3", "W4": "wise_w4"}


def _sga_scale(mag_aperture, mag_total, min_fraction):
    """An enclosed flux must lie between min_fraction and 1 of the total. Test in log space before exponentiating."""
    if not 0 < mag_total < 50:
        return None
    log_scale = .4 * (mag_aperture - mag_total)
    hi = -np.log10(min_fraction)
    if not -1.e-12 <= log_scale <= hi + 1.e-12:
        return None
    return float(np.clip(10 ** np.clip(log_scale, 0., hi), 1., 1. / min_fraction))


def sga_measurements(ell, north, aperture="AP04", norm_band="R", bands=("FUV", "NUV", "G", "R", "I", "Z", "W1", "W2", "W3", "W4"),
                     max_norm_err=0.3, min_aperture_fraction=0.5, fallback_norm_err=0.2):
    """Siena Galaxy Atlas ellipse products (a dict with FLUX_AP04_<b>, FLUX_ERR_AP04_<b>, COG_MTOT_<b>, COG_MTOT_ERR_<b>,
    MW_TRANSMISSION_<b>): matched-aperture colours scaled to the curve-of-growth total in one band.
    The common normalisation error is NOT put on the bands (it would erase the colours): it is returned as norm_mag_err and
    belongs to extensive quantities such as mass and SFR. An invalid total, uncertainty, or aperture fraction
    outside [min_aperture_fraction, 1] leaves the aperture fluxes unscaled (fallback error 0.2 mag).
    Returns (meas, info). For the merged SGA-2020 tables use sga2020_measurements instead."""
    opt = _sga_bands(north)
    if not opt.get(norm_band):
        raise ValueError("unknown or unavailable normalisation band")
    if not (0. < min_aperture_fraction <= 1. and np.isfinite(max_norm_err) and max_norm_err >= 0. and
            np.isfinite(fallback_norm_err) and fallback_norm_err > 0.):
        raise ValueError("need an aperture fraction in (0, 1], nonnegative maximum and positive fallback errors")
    fap, eap, mcog, ecog = (_num(ell, k) for k in (f"FLUX_{aperture}_{norm_band}", f"FLUX_ERR_{aperture}_{norm_band}",
                                                 f"COG_MTOT_{norm_band}", f"COG_MTOT_ERR_{norm_band}"))
    if not np.isfinite(fap) or fap <= 0:
        return [], {}
    scale = _sga_scale(22.5 - 2.5 * np.log10(fap), mcog, min_aperture_fraction)
    if scale is not None and np.isfinite(eap) and eap > 0 and 0. < ecog <= max_norm_err:
        mode, nerr, reason = "cog_" + norm_band.lower(), float(ecog), ""
        label = f"matched_{aperture}_scaled_to_COG_{norm_band}"
    else:
        reason = "invalid total or aperture fraction" if scale is None else "invalid aperture or total error"
        mode, nerr, scale = "aperture_fallback", float(fallback_norm_err), 1.0
        label = f"matched_{aperture}_fallback"
    out = []
    for b in bands:
        band = opt.get(b)
        f, e = _num(ell, f"FLUX_{aperture}_{b}"), _num(ell, f"FLUX_ERR_{aperture}_{b}")
        if band is None or not (np.isfinite(f) and np.isfinite(e) and e > 0):
            continue
        t = _num(ell, "MW_TRANSMISSION_" + b)
        mask = _num(ell, f"FMASKED_{aperture}_{b}")
        out.append(Measurement(band, float(nmgy_to_ujy(f * scale)), float(nmgy_to_ujy(e * scale)), "SGA_ap_colour_cog_norm", label,
                               t if np.isfinite(t) else None, flags={"fmasked": mask if np.isfinite(mask) else None, "norm_mode": mode, "norm_mag_err": nerr}))
    return out, dict(norm_scale=scale, aperture_fraction=float(1 / scale), norm_mag_err=nerr, norm_mode=mode, norm_reason=reason)


def sga2020_measurements(ell, tractor, *, ebv_sfd=None, norm_mag_err=None):
    """Return (measurements, info) for one identified galaxy in the merged SGA-2020.fits ELLIPSE and TRACTOR extensions.

    Pass the two rows with original uppercase names. Confirm the host and SGA_ID independently before calling.
    See Moustakas et al. (2023), Appendix C. Do not use the single-galaxy files. Keep the matched grz aperture at
    the r-band 26 mag/arcsec^2 isophote by default. For a total estimate, supply a positive common error in mag
    from an independent assessment. This scales all three bands by the same r growth-curve factor, at most two.
    Return no measurements if the requested aperture or extrapolation is unavailable, with the reason in info.
    No WISE totals are inferred. Apply foreground correction once with combine. The aperture errors exclude any
    uncertainty in the extrapolation. Keep the common term for mass and SFR separately.
    """
    if ebv_sfd is not None and not (np.isfinite(ebv_sfd) and ebv_sfd >= 0):
        raise ValueError("need finite nonnegative ebv_sfd")
    if norm_mag_err is not None and not (np.isfinite(norm_mag_err) and norm_mag_err > 0):
        raise ValueError("norm_mag_err must be positive and finite")
    key, release = _num(ell, "SGA_ID"), _num(tractor, "RELEASE")
    if not (0 <= key < 2**31 and int(key) == key == _num(tractor, "SGA_ID")):
        raise ValueError("require the same integer SGA_ID in both extensions")
    def label(row, k):
        try:
            v = row[k]
        except (KeyError, TypeError, ValueError, IndexError):
            return ""
        return (v.decode("ascii", errors="replace") if isinstance(v, bytes) else str(v)).strip()
    if label(tractor, "REF_CAT") != "L3" or _num(tractor, "REF_ID") != key:
        raise ValueError("TRACTOR REF_CAT and REF_ID must identify the same SGA-2020 galaxy")
    if release not in (9010, 9011):
        raise ValueError("expected SGA-2020 DR9 RELEASE 9010 or 9011")
    a, b, x, y = (_num(v, k) for v in (ell, tractor) for k in ("RA", "DEC"))
    if not (0 <= a < 360 and 0 <= x < 360 and abs(b) <= 90 and abs(y) <= 90):
        raise ValueError("need valid SGA-2020 coordinates in both extensions")
    sep = float(sky.separation(a, b, x, y))
    if sep > 2.:
        raise ValueError("SGA-2020 ELLIPSE and TRACTOR positions differ by more than two arcsec")
    meta = dict(sga_id=int(key), release=int(release), sep_arcsec=sep, is_total=False, norm_mag_err=None)
    if _num(ell, "ELLIPSEBIT") not in (0, 1):   # bit 0 unused, bits 1-5 failed, small or rejected
        return [], dict(meta, why="invalid or rejected ELLIPSEBIT")
    if label(ell, "D26_REF") != "SB26":
        return [], dict(meta, why="D26_REF does not confirm the SB26 isophote")
    scale, mode = 1., "sb26"
    if norm_mag_err is not None:
        scale = _sga_scale(_num(ell, "R_MAG_SB26"), _num(ell, "R_COG_PARAMS_MTOT"), .5)
        chi = _num(ell, "R_COG_PARAMS_CHI2")
        if scale is None or not (np.isfinite(chi) and chi >= 0):
            return [], dict(meta, why="invalid r COG fit or aperture fraction")
        mode = "cog_r"
    opt = _sga_bands(release == 9011)
    out = []
    for b in "GRZ":
        name = b + "_MAG_SB26"
        mag, err = _num(ell, name), _num(ell, name + "_ERR")
        if not 0 < mag < 50:
            return [], dict(meta, why="missing " + name)
        if not 0 < err < 10:
            return [], dict(meta, why="missing " + name + "_ERR")
        tr = _num(tractor, "MW_TRANSMISSION_" + b)
        source = "tractor"
        if not 0 < tr <= 1:
            if ebv_sfd is None:
                return [], dict(meta, why="missing MW_TRANSMISSION_" + b)
            source = "coefficient"
            tr = float(10 ** (-.4 * mw_coefficient(opt[b]) * ebv_sfd))
            if tr <= 0:
                raise ValueError("invalid transmission at this ebv_sfd")
        f = UJY_PER_NMGY * 10 ** (.4 * (22.5 - mag)) * scale
        flags = dict(sga_id=int(key), release=int(release), norm_mode=mode, norm_mag_err=norm_mag_err, norm_scale=scale,
                     transmission_source=source, ebv_sfd=float(ebv_sfd) if source == "coefficient" else None)
        out.append(Measurement(opt[b], f, f * (.4 * np.log(10)) * err, "SGA-2020", "matched_SB26" + ("_scaled_to_COG_R" if mode == "cog_r" else ""),
                               tr, flags=flags))
    return out, dict(meta, norm_mode=mode, is_total=mode == "cog_r", norm_mag_err=norm_mag_err, norm_scale=scale, aperture_fraction=1 / scale)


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
    in-field row says so, also of a source seen in the other band only (flux -999). Require that the target lies in the
    usable field when pointing coordinates are available. But a source that these cuts leave out (flagged, at the
    edge of its tile, or up to GALEX_BLEND away) and that is brighter than 3 sigma of that limit was seen: the band is then
    'rejected', no flux and no limit (114 NUV and 88 FUV of 860 REAL positions).  Else 'not_covered'.
    Flags: survey, exptime, sep, n_visits, and 'pieces': other detections within 2 r_half carrying > 10 % of the flux
    (a shredded galaxy: the UV total is then too faint)."""
    _validate_uv(ra, dec, match_arcsec, max_fov, max_artifact, size_arcsec)
    out = []
    if tab is None or not len(tab):
        return missing(["galex_fuv", "galex_nuv"], "not_covered", "GALEX_GR67", "no GALEX source within the search radius")
    def numeric(key):
        return pd.to_numeric(tab[key], errors="coerce").to_numpy(float, na_value=np.nan)

    x, y = numeric("ra"), numeric("dec")
    valid = (x >= 0.) & (x < 360.) & (np.abs(y) <= 90.)
    sep = np.full(len(tab), np.inf)
    sep[valid] = sky.separation(ra, dec, x[valid], y[valid])
    # fov_radius refers to the catalogue source. A neighbour inside the
    # usable field need not put the target there, especially at the rim.
    pointing = "ra_cent" in tab or "dec_cent" in tab
    centre = np.full(len(tab), np.inf)
    if "ra_cent" in tab and "dec_cent" in tab:
        cx, cy = numeric("ra_cent"), numeric("dec_cent")
        ok = (cx >= 0.) & (cx < 360.) & (np.abs(cy) <= 90.)
        centre[ok] = sky.separation(ra, dec, cx[ok], cy[ok]) / 3600.
    inside = centre <= max_fov if pointing else np.ones(len(tab), dtype=bool)
    ids = image = None
    if "objID" in tab:
        ids = _native.exact_ids(tab.objID, "GALEX objID")
        if not ids.str.len().between(1, 20).all() or max(map(int, ids)) >= 2**64:
            raise ValueError("invalid GALEX objID")
        ids = ids.to_numpy(str)
        # GALEX global source ID. Only band (2 bits) and extraction (20 bits)
        # can vary within a given exposure and reduction.
        image = np.asarray(list(map(int, ids)), dtype=np.uint64) >> 22

    def coverage(k):
        if pointing:
            return dict(coverage_method="pointing", target_fov_deg=float(centre[k]))
        return dict(coverage_method="neighbour")

    survey = tab.survey.astype("string").fillna("").str.strip().to_numpy(str)
    for band, p in (("galex_fuv", "fuv"), ("galex_nuv", "nuv")):
        f, e = numeric(f"{p}_flux"), numeric(f"{p}_fluxerr")
        t, art, fov = numeric(f"{p}_exptime"), numeric(f"{p}_artifact"), numeric("fov_radius")
        live = valid & (t > 0) & np.isfinite(t)
        seen, exposed = live & (f > -900) & np.isfinite(f), live & inside & (fov >= 0) & (fov <= max_fov)
        good = seen & exposed & (e > 0) & np.isfinite(e) & (art >= 0) & (art <= max_artifact) & (art == np.floor(art))
        at = sep <= match_arcsec if (good & (sep <= match_arcsec)).any() else sep <= max(match_arcsec, 0.5 * size_arcsec)
        near = good & at
        texp = float(np.max(t[exposed])) if exposed.any() else 0.0
        lim = galex_limit(band, texp, size_arcsec) if texp else 0.0
        left_out = np.where(seen & (f > 3 * lim), sep, np.inf)                    # sources that contradict a limit
        k = int(np.argmin(left_out))
        if near.any():
            i = np.flatnonzero(near)
            tie = ids[i] if ids is not None else i
            k = i[np.lexsort((tie, sep[i], -t[i]))[0]]
            same = good & (np.abs(t - t[k]) < 1e-3) & (survey == survey[k]) & (sep <= 2 * max(size_arcsec, 1.5)) & (sep > match_arcsec)
            details = coverage(k)
            if image is not None:
                same &= image == image[k]
                details["objid"] = str(ids[k])
            if pointing:
                same &= (cx == cx[k]) & (cy == cy[k])
            same[k] = False
            pieces = float(f[same].sum() / f[k]) if same.any() and f[k] > 0 else 0.0
            out.append(Measurement(band, float(f[k]), float(e[k]), "GALEX_GR67_" + str(tab.survey.iloc[k]).strip(), "mag_auto", None, 0.0, "ok",
                                   flags=dict(survey=str(survey[k]), exptime=float(t[k]), sep=float(sep[k]), n_candidates=len(i),
                                              n_visits=len(np.unique(image[i])) if image is not None else len(i),
                                              artifact=float(art[k]), pieces_flux_frac=pieces, **details)))
        elif left_out[k] <= max(GALEX_BLEND, 0.5 * size_arcsec):
            out += missing([band], "rejected", "GALEX_GR67", f"a source of {f[k]:.3g} microJy lies {sep[k]:.1f}\" away (artifact flag {art[k]:.0f}, {fov[k]:.2f} deg from the "
                           f"tile centre), outside the cuts ({match_arcsec:g}\", {max_artifact}, {max_fov}): no flux, and no limit either")
        elif texp:
            k = np.flatnonzero(exposed & (t == texp))[0]
            out.append(Measurement(band, np.nan, np.nan, "GALEX_GR67", "limit", None, 0.0, "limit", lim,
                                   flags=dict(exptime=texp, limit_approx=True, **coverage(k))))
        else:
            out += missing([band], "not_covered", "GALEX_GR67", "no usable exposure established here from the catalogue")
    return out


def sdss_u_rule(phot_source, a_half_arcsec, sdss_sep_arcsec, max_sep=2.0, max_a_half=20.0):
    """May the SDSS u model colour be carried to this host's total?  Only for a Tractor-model total of modest size: not for
    SGA aperture photometry (median pull -1.5 sigma), not beyond a_half 20" (model fluxes shred), not when the
    SDSS match is more than 2" away.  Returns (allowed, reason)."""
    if not np.isfinite(_num({"x": sdss_sep_arcsec}, "x")) or float(sdss_sep_arcsec) < 0:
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
    the shared errors propagated by flux_covariance and for holding out an anchor in fit. Use the
    same measured anchor and SDSS r model for every colour, including when assembling separate bands.
    A different anchor band gives a flux product, not a native measurement of that band. Use
    colour_response=True to model the product and retain the metadata in flags."""
    out, ar = [], None
    if anchor is not None:
        if not np.isfinite(transfer_floor) or transfer_floor < 0:
            raise ValueError("transfer_floor must be finite and nonnegative")
        values = floats([anchor.flux, anchor.err])
        if anchor.status != "ok" or not np.all(np.isfinite(values) & (values > 0)):
            return missing([f"sdss_{b}" for b in bands], "rejected", "SDSS_DR17_model", "colour anchor needs a positive measurement and error")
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
                                          "anchor_flux": float(anchor.flux), "anchor_err": float(anchor.err), "model_r_flux": float(fr),
                                          "colour_denominator": "sdss_r", "anchor_transmission": anchor.mw_transmission,
                                          "anchor_ab_offset": anchor.ab_offset,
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
                          query._skyserver_check("sep", "objID", "ra", "dec", f"{kind}Flux_r"), suffix="csv")
        t = pd.read_csv(io.BytesIO(raw), comment="#", dtype={"objID": "Int64"})
        if not len(t):
            raise ValueError(f"no SDSS galaxy within {radius}\"")
        row = t.iloc[0]
    if ebv_sfd is None:
        ebv_sfd = _num(row, "extinction_r") / SDSS_EXT_PER_EBV_R if np.isfinite(_num(row, "extinction_r")) else query.irsa_ebv(ra, dec)["sfd"]
    table, ledger = combine(sdss_fibre_measurements(row, kind), ebv_sfd, fit={f"sdss_{b}": True for b in "ugriz"})
    return Photometry(table, ledger, {"warnings": [], "ebv_sfd": float(ebv_sfd), "aperture": kind}, {"ra": _num(row, "ra"), "dec": _num(row, "dec")})


def ps1_measurements(row, bands="grizy"):
    """Pan-STARRS DR2 stack row (<b>KronMag, <b>KronMagErr, AB, before extinction correction).
    Kron apertures may miss outer light and differ by band. Keep this scale separate from model totals."""
    if (("primaryDetection" in row and not positive_flag(pd.Series([row["primaryDetection"]])).iloc[0])
            or any(k in row and positive_flag(pd.Series([row[k]])).iloc[0] for k in ("ps1_conflict", "ps1_truncated"))):
        return missing([f"ps1_{b}" for b in bands], "rejected", "PS1_DR2_stack", "no unique stack primary")
    out = []
    for b in bands:
        m, e = _num(row, f"{b}KronMag"), _num(row, f"{b}KronMagErr")
        if _ps1.valid_magnitude(m) and _ps1.valid_error(e):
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


def _mer_model_flags(row):
    """DR1 MER Morphology Cookbook, parametric morphology. EXT uses the VIS profile."""
    meta, failed = {}, {}
    if "object_id" in row:
        from .hosts import _source_ids
        ident = _source_ids(pd.Series([row["object_id"]], name="object_id"))[0]
        if pd.notna(ident):
            meta["object_id"] = str(ident)
    if "spurious_flag" in row and positive_flag(pd.Series([row["spurious_flag"]])).iloc[0]:
        failed["visnir"] = "spurious MER detection"
    for group in ("visnir", "ext"):
        key = f"sersic_{group}_flags"
        if key in row:
            f = _num(row, key)
            if not (np.isfinite(f) and f >= 0 and f == np.floor(f)):
                failed[group] = f"invalid {key}"
                continue
            meta[key] = int(f)
            # Engine error, out of frame, insufficient data, unfitted parameters,
            # singular solution, or non-finite model. Keep other bits for inspection.
            if int(f) & (1 | 4 | 8 | 16 | 512 | 4096):
                failed[group] = f"{key} = {int(f)}: failed profile fit"
    return meta, failed


def euclid_measurements(row, ground=None):
    """A row of the Euclid MER catalogue (IRSA euclid_q1_mer_catalogue, euclid_dr1_mer_catalogue_*) to Measurements of VIS, Y, J and H, and with
    ground='decam' (southern fields) of DECam g r i z: flux_<b>_sersic, the totals of one Sersic model in all bands, microJy, AB,
    NOT corrected for Milky Way dust: give combine() E(B-V) on the SFD98 scale (gal_ebv comes from a Planck map).  A band that is saturated or cut by a
    border (flag_<b> 4 or 8) is 'rejected'; near or blended neighbours (1, 2) are named in flags; a negative flux is kept.
    Reject spurious detections. If local DR1 morphology flags are provided, a failed
    VIS+NIR profile also invalidates external fluxes. An external fit failure affects
    only the ground bands. IRSA's MER detection table does not include those fit flags.
    Keep object_id exact, including its sign. An absent band flag is explicitly recorded.
    Use DR1: in the first release (Q1) VIS is too faint.  181 REAL Q1 galaxies fitted in g r i z VIS Y J H: Y, J and H agree with the fit to the other bands
    to -0.05 to +0.02 mag, VIS lies 0.12 mag (NMAD 0.03) below at every colour, and so do stars.  In a DR1 field stars lie 0.03 mag off."""
    if ground not in (None, "decam"):
        raise ValueError("ground: None or 'decam' (the other ground bands of the catalogue have no filter curve here)")
    row = _named_row(row, "Euclid MER")
    meta, failed = _mer_model_flags(row)
    names = {b: f"euclid_{b}" for b in ("vis", "y", "j", "h")} | ({f"{b}_ext_decam": f"decam_{b}" for b in "griz"} if ground else {})
    out, src = [], "Euclid_MER_sersic"
    for c, band in names.items():
        f, e, flag = _num(row, f"flux_{c}_sersic"), _num(row, f"fluxerr_{c}_sersic"), _num(row, f"flag_{c}")
        bad = failed.get("visnir") or (failed.get("ext") if c.endswith("_ext_decam") else None)
        flags = dict(meta)
        if f"flag_{c}" not in row:
            flags["band_flag_missing"] = True
            flag = 0.
        good_flag = np.isfinite(flag) and flag >= 0 and flag == np.floor(flag)
        bits = int(flag) if good_flag else 0
        if bad:
            m = missing([band], "rejected", src, bad)[0]
        elif not (np.isfinite(f) and np.isfinite(e) and e > 0):
            m = missing([band], "no_data", src, "no flux or error")[0]
        elif not good_flag:
            m = missing([band], "rejected", src, f"invalid flag_{c}")[0]
        elif bits & 12:
            m = missing([band], "rejected", src, "saturated" if bits & 4 else "cut by a border")[0]
        else:
            m = Measurement(band, f, e, src, "sersic_total")
        if bits:
            flags["band_flag"] = bits
        if bits & 3:
            flags["neighbours"] = bits & 3
        m.flags.update(flags)
        out.append(m)
    return out


def twomass_measurements(row):
    """2MASS XSC extrapolated totals from VizieR VII/233 (J.ext, e_J.ext, ...) or the native catalogue
    (J_M_EXT, J_MSIG_EXT, ...). Keep Vega magnitudes until combine(). Flagged fragments, artifacts and
    visually non-extended objects are rejected. These shallow totals enter a fit only on request."""
    row = _named_row(row, "2MASS XSC")
    if any(_xsc.rejected(row.get(key, ""), row.get("vc")) for key in ("cc", "cc_flg")):
        return missing(["2mass_j", "2mass_h", "2mass_ks"], "rejected", "2MASS_XSC", "fragment, artifact or non-extended source")
    out = []
    for b, k in (("j", "j"), ("h", "h"), ("ks", "k")):
        if f"{k}.ext" in row:
            m, e = _num(row, f"{k}.ext"), _num(row, f"e_{k}.ext")
        else:
            m, e = _num(row, f"{k}_m_ext"), _num(row, f"{k}_msig_ext")
        if _xsc.valid_mag(m) and np.isfinite(e) and e > 0:
            f, fe = abmag_to_ujy(m, e)        # Vega magnitudes read as AB here; combine() applies the Vega-to-AB offset once
            out.append(Measurement(f"2mass_{b}", float(f), float(fe), "2MASS_XSC", "ext_total", None, TWOMASS_VEGA_TO_AB[f"2mass_{b}"]))
        else:
            out += missing([f"2mass_{b}"], "no_data", "2MASS_XSC", "no extrapolated total")
    return out


# ------------------------------------------------------------------ the archives (positions go to public services)
def _ls_rows(ra, dec, radius, ls_layer=None):
    """One Legacy Surveys catalogue including W3, W4 and the Tractor diagnostics."""
    return query._legacy_field(ra, dec, radius, ls_layer, all_columns=True)


def galex_catalog(ra, dec, radius=90.0):
    """MAST GALEX GR6/7 catalogue (every survey and visit) within radius arcsec; None when the archive answers with nothing."""
    fields = ["ra", "dec", "survey", "fov_radius"]
    fields += [p + "_" + k for p in ("nuv", "fuv") for k in ("flux", "fluxerr", "exptime", "artifact")]
    rows = query._mast_rows("Mast.Galex.Catalog", dict(ra=ra, dec=dec, radius=radius / 3600.), fields, "objID", timeout=60)
    t = pd.DataFrame(rows)
    return t if len(t) else None


def sdss_photometry(ra, dec, radius=3.0):
    """SDSS DR17 PhotoObj galaxies (type 3) within radius arcsec: model, cModel and Petrosian fluxes (nanomaggies) and r sizes."""
    cols = ",".join(f"p.{k}_{b}" for k in ("modelFlux", "modelFluxIvar", "cModelFlux", "cModelFluxIvar", "calibStatus") for b in "ugriz")
    sql = (f"SELECT n.distance*60 AS sep, p.objID, p.ra, p.dec, p.type, p.clean, p.petroR50_r, p.petroR90_r, {cols} "
           f"FROM dbo.fGetNearbyObjEq({query._ra(ra)},{dec:.6f},{radius / 60:.5f}) n JOIN PhotoObj p ON n.objID = p.objID WHERE p.type = 3 ORDER BY n.distance")
    raw = query.fetch("https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch", {"format": "csv", "cmd": sql},
                      query._skyserver_check("sep", "objID", "ra", "dec", "modelFlux_r"), suffix="csv")
    t = pd.read_csv(io.BytesIO(raw), comment="#", dtype={"objID": "Int64"})
    return t if "sep" in t else pd.DataFrame()


def ps1_kron(ra, dec, radius=3.0):
    """PS1 DR2 stack primaries within radius arcsec, with AB Kron magnitudes, errors and PSF magnitudes."""
    t = query._ps1_stack(ra, dec, radius)
    if _ps1.truncated(t):
        raise query.SourceDown("PS1 stack response truncated, cannot establish a unique photometric counterpart")
    return t


# ------------------------------------------------------------------ assembly
def _exact_ls_id(value):
    """Legacy Surveys identifiers can exceed the precision of a double."""
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        value = int(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and 0 <= int(value) < 2**63:
        return int(value)
    raise ValueError("ls_id must be a nonnegative integer or a string of digits, never a float")


def _exact_ps1_id(value):
    """Object identifiers in Stack tables are positive signed 64-bit integers."""
    try:
        if (oid := _exact_ls_id(value)) > 0:
            return oid
    except ValueError:
        pass
    raise ValueError("ps1_id must be a positive integer or a string of digits, never a float")


def _pinned(near, ls_id):
    """The unique matching row of a position-checked cone, or an empty table. Never compare rounded doubles."""
    if "ls_id" in near and len(near):
        try:
            keep = [pd.notna(v) and _exact_ls_id(v) == ls_id for v in near.ls_id]
        except ValueError:
            return near.iloc[:0]
        if sum(keep) == 1:
            return near.loc[keep]
    return near.iloc[:0]


def _unmatched_ls(ls_id, z, status, why):
    """No other archive can verify the identity of the requested Tractor row."""
    text = f"Legacy Surveys ls_id {ls_id}: {why}"
    meas = missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], status, "LS", text)
    table, ledger = combine(meas, np.nan)
    checks = dict(bad=True, flags=[_flag("ls_identity", text, "bad")], expected_ls_id=ls_id, warnings=[text], z=z)
    return Photometry(table, ledger, checks, {})


_ONLINE = object()


def _counterpart(t, ra, dec, radius, survey):
    """Use a single source about the selected centre, including after folding. Keep integer identifiers exact."""
    if not isinstance(t, pd.DataFrame) or t.columns.has_duplicates:
        raise ValueError(f"{survey} needs a DataFrame with unique columns")
    if t.empty:
        return None, "no_match"
    if not {"ra", "dec"} <= set(t):
        raise ValueError(f"{survey} needs ra and dec in degrees")
    x, y = floats(t.ra), floats(t.dec)
    sep = sky.separation(ra, dec, x, y)
    near = np.flatnonzero(np.isfinite(sep) & (np.abs(y) <= 90.) & (x >= 0.) & (x < 360.) & (sep <= radius))
    if len(near) != 1:
        return None, survey + ("_ambiguous" if len(near) else "_sep")
    i = near[0]
    row = {k: t[k].iloc[i] for k in t}
    row["sep"] = float(sep[i])
    if survey == "sdss":
        if _num(row, "type") != 3:
            return None, "sdss_type"
        if "clean" not in t or not positive_flag(t.clean).iloc[i]:
            return None, "sdss_clean"
    if survey == "sdss" or "objID" in row:
        try:
            row["objID"] = _exact_ls_id(row.get("objID"))
        except ValueError:
            return None, survey + "_id"
        if row["objID"] == 0:
            return None, survey + "_id"
    return row, "ok"


def _ps1_match(rows, ra, dec, radius, ps1_id):
    """Return the primary, outcome and number of primaries at the target. Validate before the spatial cut."""
    t = _ps1.stack(rows)
    if _ps1.truncated(t):
        return None, "ps1_truncated", 0
    if not len(t):
        return None, "no_match", 0
    sep = sky.separation(ra, dec, floats(t.ra), floats(t.dec))
    n = int(np.count_nonzero(sep <= radius))
    if ps1_id is not None:
        if "objID" not in t or not (keep := t.objID.eq(ps1_id).fillna(False)).any():
            return None, "ps1_id", n
        t = t.loc[keep]
    row, reason = _counterpart(t, ra, dec, radius, "ps1")
    if row is not None and row["ps1_conflict"]:
        return None, "ps1_conflict", n
    return row, reason, n


def _sdss_calibrated(row, band):
    """Require the photometric calibration bit where the flag is supplied (SkyServer)."""
    key = f"calibStatus_{band}"
    if key not in row:
        return True
    flag = _num(row, key)
    return np.isfinite(flag) and flag >= 0 and int(flag) == flag and bool(int(flag) & 1)


# Key prefix, nominal observed magnitude difference, review and veto thresholds.
_R_APERTURES = {"sdss": ("r_tractor_minus_sdss_cmodel", 0., .3, .75),
                "ps1": ("r_tractor_minus_ps1_kron", -.1, .4, .9)}


def _record_aperture(checks, survey, anchor, flux, err):
    """Compare in observed r. Near zero the uncertainty is better behaved in flux than in magnitudes."""
    if anchor is None:
        return
    values = np.asarray([anchor.flux, anchor.err, flux, err], float)
    if not np.all(np.isfinite(values) & (values > 0.)):
        return
    prefix, offset, _, _ = _R_APERTURES[survey]
    scale = 10.**(-.4 * offset)
    checks[prefix + "_mag"] = float(-2.5 * np.log10(anchor.flux / flux))
    checks[prefix + "_min_snr"] = float(min(anchor.flux / anchor.err, flux / err))
    checks[prefix + "_pull"] = float((anchor.flux - scale * flux) / np.hypot(anchor.err, scale * err))


def _aperture_issues(checks):
    """An uncertain large ratio calls for review. A well resolved flux difference still counts."""
    for prefix, offset, review, veto in _R_APERTURES.values():
        key = prefix + "_mag"
        mag = _num(checks, key)
        delta = abs(mag - offset)
        if not np.isfinite(delta) or delta <= review:
            continue
        snr, pull = _num(checks, prefix + "_min_snr"), _num(checks, prefix + "_pull")
        # Older saved checks have only a magnitude. Keep their original grading.
        uncertain = 0. < snr <= SEEN_SNR and abs(pull) <= SEEN_SNR
        why = (f"uncertain aperture comparison (lower r S/N {snr:.2f}, flux difference {pull:+.2f} sigma). Check the images"
               if uncertain else "the catalogues do not see the same light (blend, shred or different aperture)")
        yield f"{key} = {mag:+.2f}: {why}", delta > veto, uncertain


def _detected_sdss_colours(row, host, measurements, bands, floors, fit, checks):
    """Keep the SDSS colours together and use one detected optical Tractor model as their common scale."""
    def reject(reason):
        return missing([f"sdss_{b}" for b in bands], "rejected", "SDSS_DR17", reason)

    radius = _num(host, "shape_r")
    if not (np.isfinite(radius) and radius > 0 and str(host.get("type")).strip() in ("REX", "EXP", "DEV", "SER")):
        return reject("sdss_profile")
    if any("calibStatus_" + b not in row or not _sdss_calibrated(row, b) for b in "r" + bands):
        return reject("sdss_calib")
    fr, iv = _num(row, "modelFlux_r"), _num(row, "modelFluxIvar_r")
    snr = fr * np.sqrt(iv) if np.isfinite(fr) and np.isfinite(iv) and iv > 0 else np.nan
    if np.isfinite(snr):
        checks["sdss_model_r_snr"] = float(snr)
    if not np.isfinite(snr) or snr <= 10.:
        return reject("sdss_model_r_snr")

    # Extinction corrections scale the flux and error equally. Apply the
    # requested fractional floors here even when reddening is still pending.
    native = {m.band: m for m in measurements if m.status == "ok" and m.aperture == "tractor_model_total"}
    for name in ("decam_r", "bass_r", "decam_i", "decam_g", "bass_g", "decam_z", "mzls_z"):
        if name not in native or not fit.get(name, BANDS[name].fit):
            continue
        anchor = native[name]
        floor = (floors or {}).get(name, BANDS[name].floor)
        if anchor.flux > SEEN_SNR * np.hypot(anchor.err, floor * anchor.flux):
            colours = sdss_measurements(row, anchor, bands)
            if any(m.status != "ok" for m in colours):
                return reject("sdss_colour_data")
            checks["sdss_anchor"] = name
            return colours
    return reject("no_detected_anchor")


def assemble(ra, dec, z=None, *, sources=None, match_arcsec=2.0, ebv_sfd=None, floors=None,
             fit=None, sdss_bands="u", use_2mass=False, verbose=False, large="auto", ls_id=None, tractor=_ONLINE, sdss=_ONLINE, ls_layer=None,
             ps1=_ONLINE, ps1_id=None, gcat=_ONLINE, xsc=_ONLINE, sdss_anchor=None):
    """Collect, convert and check one galaxy's photometry from its position (the GALAXY's centre: identify the host first,
    e.g. query.find_host).  z: the heliocentric redshift; it chooses the route and sets the image route's flow distance.
    By default sends the position to Legacy Surveys, MAST, SkyServer and VizieR for 2MASS.

    tractor: supply a table of local Tractor rows (query.tractor_rows format) for a strictly offline
    measurement. Include neighbours within max(30, 4 * match_arcsec) arcsec for blend checks. No size catalogue,
    image measurement or dust service is queried. Check nearby large galaxies separately. A band lacking a
    transmission and usable reddening is rejected. Supply an empty table for a search with no detections.
    With tractor, optionally supply sdss, a local DataFrame in sdss_photometry format. Include all nearby
    galaxies, an exact integer or digit-string objID, ra, dec, type, clean, flux and inverse variance columns.
    Supply calibStatus_* when available. Retain an independent check of the photometric calibration if absent.

    gcat: local GALEX GCAT primary rows for the galex source. Both bands share the same clean NUV
    profile. Supply ebv_sfd or local Tractor reddening. See gcat_measurements for the native schema.
    ps1: local PS1 DR2 stack table, with or without a local tractor table. Supply all nearby primaries,
    stack coordinates, Kron magnitudes and errors, and exact objID if available. Supply ebv_sfd when
    no local Tractor reddening is available. Local tables disable all network calls.
    ps1_id: measure only this exact PS1 object within match_arcsec. Use PS1 alone, online or from ps1.
    This skips the large-galaxy image route. Check nearby galaxies for lost light or fragments.

    One total-light definition for optical + WISE: the Legacy Surveys Tractor model of the nearest non-DUP source within
    match_arcsec.  GALEX: MAG_AUTO of the deepest visit (or a limit).  SDSS u: model colour x Tractor r total when
    sdss_u_rule allows. Use SDSS and PS1 only for unique matches within match_arcsec (SDSS at most 2 arcsec).
    sdss_anchor="detected" opts into a common detected Tractor total in r, i, g, z order, above 3 sigma
    including floors. Requires an extended profile of known size, SDSS model r S/N > 10 and calibrated
    colours in all requested sdss_bands (e.g. "ui"). No cModel fallback in this mode. Use colour_response=True
    when fitting. The default keeps the original Tractor r or SDSS cModel behaviour.
    PS1 Kron grizy enter the fit only where Legacy Surveys has no optical data (else they are a check).
    2MASS XSC: one source within match_arcsec and no second XSC entry within max(5 arcsec, half
    the Tractor shape_r, match_arcsec). Supply a complete local xsc DataFrame with ra, dec or decl,
    designation, cc_flg, vc and extrapolated totals to avoid a remote search. Local tables must
    cover that cone around the selected centre, including after any move to a larger galaxy.
    Fitted only with use_2mass=True or an explicit fit override. A released transmission is
    always used first. Other bands use ebv_sfd when supplied, then the Tractor E(B-V)_SFD98, then IRSA.
    Returns Photometry; .checks lists warnings (point-like host, blend, large galaxy, aperture mismatch, UV pieces).

    ls_id: keep the identified Legacy Surveys galaxy. On the catalogue route require exactly one matching non-DUP row
    within match_arcsec and never replace it with a brighter neighbour. A missing or ambiguous match gives a flagged
    empty measurement. In large='auto' an image aperture must also be centred within match_arcsec of the target.
    Use large='never' to require Tractor photometry even for a large galaxy.
    ls_layer: request a single online Legacy Surveys catalogue, e.g. "ls-dr11". A DR9, DR10 or DR11
    profile ID selects its own catalogue automatically. Supply offline rows instead of ls_layer for local use.

    large: 'auto' measures the galaxy on images instead (bigphot.assemble: matched elliptical apertures, UV to W4, a distance
    in host['distance']) when a catalogued galaxy of D25/2 >= bigphot.LARGE_A25 holds the position and z is unknown or below
    bigphot.LARGE_Z_MAX: there the catalogue totals fail (M101 came out at log M 4.9, NGC 5584 at 8.8).  'never' keeps the
    catalogue route, 'always' forces images. In 'auto' a size catalogue failure allows the catalogue route with a warning.
    The image route's result has checks['method'] = 'bigphot'; fit it at its distance with bigphot.fit(phot, z_hel, phot.host['distance']).
    """
    if large not in ("auto", "never", "always"):
        raise ValueError("large: 'auto', 'never' or 'always'")
    if ps1 is not _ONLINE and not isinstance(ps1, pd.DataFrame):
        raise ValueError("ps1 needs a local DataFrame, possibly empty")
    if ps1_id is not None:
        ps1_id = _exact_ps1_id(ps1_id)
        if ls_id is not None or tractor is not _ONLINE or sdss is not _ONLINE or gcat is not _ONLINE or ls_layer is not None or large == "always":
            raise ValueError("ps1_id requires PS1 alone, without other catalogues or large='always'")
    if gcat is None:
        raise ValueError("gcat needs a local table, possibly empty")
    if xsc is not _ONLINE and not isinstance(xsc, pd.DataFrame):
        raise ValueError("xsc needs a local DataFrame, possibly empty")
    supplied = (("ls", tractor), ("sdss", sdss), ("ps1", ps1), ("galex", gcat), ("2mass", xsc))
    local_sources = {name for name, data in supplied if data is not _ONLINE}
    offline = bool(local_sources)
    if sdss is not _ONLINE and tractor is _ONLINE:
        raise ValueError("local sdss photometry requires a local tractor table")
    if sdss is None:
        raise ValueError("sdss needs a local DataFrame, possibly empty")
    if sources is None and ps1_id is not None:
        sources = {"ps1"}
    elif sources is None:
        sources = local_sources if offline else ("ls", "galex", "sdss", "ps1", "2mass")
    sources = {sources} if isinstance(sources, str) else set(sources)
    if sdss_anchor is not None:
        if not isinstance(sdss_anchor, str) or sdss_anchor != "detected":
            raise ValueError("sdss_anchor must be None or 'detected'")
        if not {"ls", "sdss"} <= sources or large == "always":
            raise ValueError("sdss_anchor='detected' requires the ls and sdss catalogues")
        if (not isinstance(sdss_bands, str) or not sdss_bands or len(set(sdss_bands)) != len(sdss_bands)
                or set(sdss_bands) - set("ugiz")):
            raise ValueError("sdss_bands must be a nonempty string of distinct colours from 'ugiz' with sdss_anchor='detected'")
    if ps1_id is not None and sources != {"ps1"}:
        raise ValueError("ps1_id requires sources={'ps1'}")
    if offline and (sources != local_sources or large == "always" or tractor is None):
        raise ValueError("tractor, ps1, gcat or xsc requires a local table, sources matching the local tables and large='auto' or 'never'")
    unknown = sources - {"ls", "sdss", "galex", "ps1", "2mass"}
    if unknown:
        raise ValueError(f"unknown photometry sources: {sorted(unknown)}")
    if not np.isfinite(match_arcsec) or match_arcsec <= 0:
        raise ValueError("give a finite positive match_arcsec")
    if ls_id is not None:
        ls_id = _exact_ls_id(ls_id)
        if "ls" not in sources or large == "always":
            raise ValueError("ls_id requires the ls source and large='auto' or 'never'")
    if ls_layer is not None and (offline or "ls" not in sources or large == "always"):
        raise ValueError("ls_layer requires the online ls catalogue route")
    if not offline:
        ls_layer = query._legacy_layer(ls_layer, ls_id)
    size_note = None
    from . import bigphot                     # here, not at the top: bigphot imports hostsed
    if large == "always":
        return bigphot.assemble(ra, dec, z, ebv_sfd=ebv_sfd, verbose=verbose)
    if large == "auto" and (offline or ps1_id is not None) and (z is None or not np.isfinite(z) or z < bigphot.LARGE_Z_MAX):
        size_note = "catalogue rows only: no galaxy size check. Review nearby large galaxies separately"
    elif large == "auto" and (z is None or not np.isfinite(z) or z < bigphot.LARGE_Z_MAX):
        try:
            g = bigphot.galaxy(ra, dec, deep=False)      # SGA-2020 lists only: fast; misses some dwarfs
        except query.SourceDown as e:
            g, size_note = None, f"galaxy size catalogues not reachable ({str(e)[:80]}): large galaxies are not detected"
        if bigphot.is_large(g):
            if ls_id is None or sky.separation(ra, dec, g["ra"], g["dec"]) <= match_arcsec:
                return bigphot.assemble(ra, dec, z, g=g, ebv_sfd=ebv_sfd, verbose=verbose)
            size_note = "the position is inside a larger galaxy with a different centre: keeping the selected ls_id, check for a blend"
    t0, meas, checks, host, warn = time.time(), [], {}, {}, []
    if offline:
        checks["offline"] = True
    if size_note:
        warn.append(size_note)
    fit = dict(fit or {})
    ls = None
    if "ls" in sources:
        try:
            radius = max(30.0, 4 * match_arcsec)
            cat = query.tractor_rows(ra, dec, tractor, radius) if offline else _ls_rows(ra, dec, radius, ls_layer)
            cand = cat[(cat.sep <= match_arcsec) & (cat.type.astype(str).str.strip() != "DUP")] if len(cat) else cat
            if ls_id is not None:
                if "ls_id" not in cand or not len(cand):
                    return _unmatched_ls(ls_id, z, "no_match", "no identified source at this position")
                cand = _pinned(cand, ls_id)
                if not len(cand):
                    return _unmatched_ls(ls_id, z, "rejected", f"expected one exact matching source within {match_arcsec:g} arcsec")
            if not len(cat):
                meas += missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], "not_covered", "LS", "no Legacy Surveys source within 30\"")
            elif not len(cand):
                meas += missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], "no_match", "LS", f"no Tractor source within {match_arcsec}\"")
            elif _astrometry.unfitted_gaia(cand.head(1))[0]:
                why = "Gaia position retained without a fitted Legacy Surveys optical model"
                if ls_id is not None:
                    return _unmatched_ls(ls_id, z, "rejected", why)
                warn.append(why)
                meas += missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], "rejected", "LS", why)
            else:
                ls, folded = _fold(cand.iloc[0], cat) if ls_id is None else (cand.iloc[0], False)
                if folded:
                    warn.append(f"the source at the position is a piece (or nucleus) of a galaxy >= {query_rules().frag_ratio:g}x brighter that holds it within "
                                f"{query_rules().frag_dlr:g} r_half: that galaxy is measured (hosts.Rules frag_ratio, frag_dlr)")
                    checks["folded_from_sep_arcsec"] = float(cand.iloc[0].sep)
                meas += tractor_measurements(ls)
                host = {k: (ls[k].item() if hasattr(ls[k], "item") else ls[k]) for k in ("ra", "dec", "type", "shape_r", "shape_e1", "shape_e2", "sersic", "ref_cat", "release", "sep", "ebv", "layer") if k in ls}
                host["ls_id"] = int(ls["ls_id"]) if "ls_id" in ls and pd.notna(ls["ls_id"]) else None
                checks.update(_ls_checks(ls, cat, warn))
        except query.SourceDown as e:
            if ls_id is not None:
                return _unmatched_ls(ls_id, z, "source_down", str(e)[:200])
            meas += missing(["decam_g", "decam_r", "decam_z", "wise_w1", "wise_w2"], "source_down", "LS", str(e)[:200])
    r_half = _num(host, "shape_r")
    if not (np.isfinite(r_half) and r_half > 0):
        r_half = 0.
    if host:                       # the other catalogues are matched to the measured galaxy's centre
        ra, dec = float(host["ra"]), float(host["dec"])
    if "galex" in sources:
        try:
            if offline:
                g = gcat_measurements(gcat, ra, dec, size_arcsec=r_half)
            else:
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
            s = sdss if offline else sdss_photometry(ra, dec)
            s0, why = _counterpart(s, ra, dec, min(2., match_arcsec), "sdss")
            if s0 is not None:
                _, why = sdss_u_rule("LS_tractor" if anchor is not None else "none", r_half, s0["sep"])
            if s0 is None or why != "ok":
                status = "no_match" if why == "no_match" else "rejected"
                meas += missing([f"sdss_{b}" for b in sdss_bands], status, "SDSS_DR17", why)
            else:
                use_r = _sdss_calibrated(s0, "r")
                checks["sdss_sep_arcsec"] = s0["sep"]
                if sdss_anchor == "detected":
                    part = _detected_sdss_colours(s0, host, meas, sdss_bands, floors, fit, checks)
                else:
                    part = []
                    for b in sdss_bands:
                        if (anchor is None or use_r) and _sdss_calibrated(s0, b):
                            part += sdss_measurements(s0, anchor, b)
                        else:
                            part += missing([f"sdss_{b}"], "rejected", "SDSS_DR17", "sdss_calib")
                if any(m.status == "ok" for m in part):
                    host["sdss_objid"] = s0["objID"]
                    host.setdefault("ra", float(s0["ra"]))
                    host.setdefault("dec", float(s0["dec"]))
                meas += part
                if use_r:
                    cr, ce = nmgy_to_ujy(_num(s0, "cModelFlux_r"), _num(s0, "cModelFluxIvar_r"))
                    _record_aperture(checks, "sdss", anchor, cr, ce)
        except query.SourceDown as e:
            meas += missing([f"sdss_{b}" for b in sdss_bands], "source_down", "SDSS_DR17", str(e)[:200])
    optical = any(m.status == "ok" and m.band.startswith(("decam_", "bass_", "mzls_")) for m in meas)
    if "ps1" in sources:
        p0 = None
        if not offline and dec <= -31:
            status, why = "not_covered", "south of the survey footprint"
        else:
            try:
                p = ps1 if offline else ps1_kron(ra, dec, radius=max(3., match_arcsec))
                p0, why, checks["ps1_nearby"] = _ps1_match(p, ra, dec, match_arcsec, ps1_id)
                status = "no_match" if why == "no_match" else "rejected"
            except query.SourceDown as e:
                status, why = "source_down", str(e)[:200]
        if p0 is None:
            if ps1_id is not None:
                text = f"no unique PS1 objID {ps1_id} at the selected position ({why})"
                checks.update(bad=True, expected_ps1_id=ps1_id, flags=[_flag("ps1_identity", text, "bad")])
                warn.append(text)
            meas += missing([f"ps1_{b}" for b in "grizy"], status, "PS1_DR2_stack", why)
        else:
            checks["ps1_sep_arcsec"] = p0["sep"]
            if "objID" in p0:
                host["ps1_objid"] = p0["objID"]
            if checks["ps1_nearby"] > 1:
                warn.append("another PS1 detection is nearby. Check the neighbour for a blend")
            pm = ps1_measurements(p0)
            if any(m.status == "ok" for m in pm):
                host.setdefault("ra", float(p0["ra"]))
                host.setdefault("dec", float(p0["dec"]))
                if not optical:
                    warn.append("PS1 Kron apertures may differ by band or miss outer light")
            if optical:
                fit.update({m.band: fit.get(m.band, False) for m in pm})
            if anchor is not None:
                pr = next((m for m in pm if m.band == "ps1_r" and m.status == "ok"), None)
                if pr is not None:
                    _record_aperture(checks, "ps1", anchor, pr.flux, pr.err)
                kp = _num(p0, "rPSFMag") - _num(p0, "rKronMag")
                checks["ps1_psf_minus_kron_r"] = float(kp)
            meas += pm
    if "2mass" in sources:
        try:
            radius = max(5., .5 * r_half, match_arcsec)
            x = xsc if offline else query.vizier("VII/233/xsc", ra, dec, radius, ("**",), id_columns=("2MASX", "cc"))
            if not offline and len(x) >= 2000:
                raise query.SourceDown("2MASS XSC row limit reached")
            try:
                row, why, checks["xsc_nearby"] = _xsc.photometry_match(x, ra, dec, radius, match_arcsec)
            except (TypeError, ValueError) as exc:
                if offline:
                    raise
                raise query.SourceDown(f"unusable 2MASS XSC cone: {exc}") from exc
            if row is None:
                status = "no_match" if why == "no_match" else "rejected"
                if status == "rejected":
                    warn.append(f"2MASS XSC: {why}, verify the centre and neighbours before using a total")
                meas += missing(["2mass_j", "2mass_h", "2mass_ks"], status, "2MASS_XSC", why)
            else:
                checks["xsc_sep_arcsec"] = row["sep"]
                part = twomass_measurements(row)
                for m in part:
                    if m.status == "ok":
                        m.flags["objid"] = row["designation"]
                        host["xsc_designation"] = row["designation"]
                        host.setdefault("ra", float(row["ra"]))
                        host.setdefault("dec", float(row["dec"]))
                meas += part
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
    warn.extend(text for text, _, _ in _aperture_issues(checks))
    meas = _dedupe(meas)
    need_mw = [m for m in meas if m.status in ("ok", "limit") and not np.isfinite(floats(m.mw_transmission).item())]
    if ebv_sfd is None:
        ebv_sfd = _num(host, "ebv")
        if need_mw and not offline and not (np.isfinite(ebv_sfd) and ebv_sfd >= 0):
            try:
                ebv_sfd = query.irsa_ebv(ra, dec)["sfd"]
            except query.SourceDown as e:
                ebv_sfd = np.nan
                warn.append(f"Milky Way E(B-V) unavailable: {str(e)[:120]}")
    if need_mw and not (np.isfinite(ebv_sfd) and ebv_sfd >= 0):
        warn.append("bands without a Milky Way transmission rejected: " + ", ".join(m.band for m in need_mw))
        # SDSS model colours always need E(B-V), even when the
        # Tractor total carries its own transmission.
        checks.pop("sdss_anchor", None)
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


def _model_r(rows):
    """Observed r for a flux ratio. Accept older position tables with no weight column."""
    if "flux_r" not in rows:
        return np.full(len(rows), np.nan) if isinstance(rows, pd.DataFrame) else np.nan
    f = floats(rows["flux_r"])
    iv = floats(rows.get("flux_ivar_r", 1.))
    n = floats(rows.get("nobs_r", np.nan))
    t = floats(rows.get("mw_transmission_r", np.nan))
    return np.where(_model_data(f, iv, n) & _model_transmission(t), f, np.nan)


def _large_galaxy(checks):
    tag = checks.get("ref_cat", "")
    if isinstance(tag, bytes):
        tag = tag.decode("ascii", errors="replace")
    return str(tag).strip() in ("L3", "L4") or _num(checks, "shape_r") > 20


def _fold(h, cat):
    """(row, folded): a Tractor source that is a piece of a galaxy at least frag_ratio brighter holding it within frag_dlr of
    that galaxy's half-light ellipse is replaced by the galaxy (the hosts.decide rule for knots and nuclei)."""
    R = query_rules()
    o = cat[~cat.type.astype(str).str.strip().isin(["PSF", "DUP"]) & (cat.index != h.name)]
    fr = float(_model_r(h))
    if not len(o) or not fr > 0:
        return h, False
    a, q, pa, _ = sky.tractor_ellipse(o.type, o.shape_r, o.shape_e1, o.shape_e2)
    dx, dy = sky.offsets(float(h.ra), float(h.dec), o.ra.to_numpy(float), o.dec.to_numpy(float))
    d = sky.ellipse_radius(dx, dy, a, q, pa)
    other = _model_r(o)
    ok = (other >= R.frag_ratio * fr) & (d <= R.frag_dlr)
    if not ok.any():
        return h, False
    return o.iloc[np.flatnonzero(ok)[np.argmax(other[ok])]], True


def _ls_checks(h, cat, warn):
    """Same galaxy, same light: point-like host, neighbours inside 2 r_half (blend or shred), host as a piece of a brighter
    galaxy, large galaxy (Tractor totals miss outer light), fraction of the model flux from other sources (fracflux)."""
    c = {}
    t = str(h.type).strip()
    r = max(float(h.shape_r) if np.isfinite(_num(h, "shape_r")) else 0.0, 1.0)
    fr = float(_model_r(h))
    others = cat[(cat.index != h.name) & ~cat.type.astype(str).str.strip().isin(["PSF", "DUP"])]
    d = sky.separation(float(h.ra), float(h.dec), others.ra.to_numpy(float), others.dec.to_numpy(float))
    other = _model_r(others)
    inside = other[d <= 2 * r]
    c["neighbour_r_missing_2re"] = int((~np.isfinite(inside)).sum())
    if c["neighbour_r_missing_2re"]:
        warn.append("missing r measurement for a neighbour inside 2 r_half: check for blending")
    measured = inside[np.isfinite(inside)]
    c["neighbour_flux_frac_2re"] = float(np.maximum(measured, 0).sum() / fr) if fr > 0 and (not len(inside) or len(measured)) else np.nan
    big = others[(fr > 0) & (other > 3 * fr) & (d <= 3 * others.shape_r.clip(lower=1.0))]
    c.update(ls_type=t, ls_sep_arcsec=float(h.sep), shape_r=float(_num(h, "shape_r")), fracflux_r=_num(h, "fracflux_r"), ref_cat=str(h.get("ref_cat", "")).strip())
    if t == "PSF":
        warn.append("host is a point source in Legacy Surveys: compact galaxy, nucleus or star")
    if c["neighbour_flux_frac_2re"] > 0.2:
        warn.append(f"other Tractor sources inside 2 r_half carry {c['neighbour_flux_frac_2re']:.0%} of the host's r flux: blend or shredded galaxy")
    if len(big):
        warn.append("a source 3x brighter holds this one inside 3 of its r_half: the host may be a piece of a larger galaxy")
    if _large_galaxy(c):
        warn.append("large galaxy: check Tractor totals for missed outer light and centre-weighted colours")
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

    def __init__(self, path=None, gas="sdss", *, projected=False):
        if projected and path is None:
            raise ValueError("supply a projected SSP file")
        filename, _ = sedgrids._grid_key("projected" if projected else "ssp", path)
        with np.load(filename, allow_pickle=False) as a:
            self.meta = json.loads(str(a["meta"]))
            self.lam, self.age, self.edges, self.Z = a["lam"].astype(float), a["age"], a["age_edges"], a["Z"]
            s, neb = a["stellar"].astype(float), a["nebular"].astype(float)
            self.live = a["live_frac"].astype(float)
            if projected:
                from . import _projection
                lines = np.atleast_1d(np.loadtxt(io.BytesIO(a["line_list"].tobytes())))
                keep = (lines > self.lam[0]) & (lines < self.lam[-1])
                at = np.searchsorted(self.lam, lines[keep])
                power = np.zeros_like(neb)
                power[:, :, at] = a["line_power"][:, :, keep]
                dlam = _projection.widths(self.lam)
                neb += power / dlam
        self.sampling = self.meta["sampling"] if projected else "standard-R200"
        self.logZ = np.log10(self.Z)
        stars_only = s.copy()
        ny = neb.shape[1]
        self.gas = gas_scale(gas)
        f = dict(self.gas)
        scale = np.full(self.lam.size, f["other"])
        if not projected:
            dlam = np.gradient(self.lam)
        self.young = np.arange(len(self.age)) < ny                       # same age bins as the nebular library
        self._lines = {}                                                  # group: (line pixels, pixels beside them, Lsun per Msun formed [Z, age, pixel])
        for k, windows in GAS_LINES.items():
            px = np.flatnonzero(np.any([(self.lam > lo) & (self.lam < hi) for lo, hi in windows], 0))
            scale[px] = f[k]
            side = np.setdiff1d(np.unique(np.concatenate([px - 2, px - 1, px + 1, px + 2])), px)
            L = np.zeros((*s.shape[:2], len(px)))
            if projected:
                L[:, :ny] = power[:, :, px] * f[k]
            else:
                L[:, :ny] = (neb[:, :, px] - neb[:, :, side].min(2, keepdims=True)).clip(0) * dlam[px] * f[k]
            self._lines[k] = (px, side, L)
        s[:, :ny] += neb * scale
        self.ssp = s
        self.dlnlam = dlam / self.lam if projected else float(np.mean(np.diff(np.log(self.lam))))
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
        return _passbands.stellar_weights(filt, self.lam * (1 + z))

    def covers(self, band, z):
        """Whether the stellar spectra cover the full interpolated throughput of the observed filter."""
        if band in ("wise_w3", "wise_w4"):
            return False
        w, _ = _passbands.support(*self.filter(BANDS[band].filt))
        lo, hi = self.lam[[0, -1]] * (1 + z)
        return bool(w[0] >= lo and w[-1] <= hi)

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
def _grid(path, stamp, gas, projected=False):
    return SSPGrid(path, gas, projected=projected)


def projected_grid(path, gas="sdss"):
    """Use the separate nonuniform grid built by sedgrids.build_projected.

    Pass the result as g= to fit, fit_pz or model_photometry. Recheck the
    chosen gas factors and empirical priors when changing sampling.
    """
    if path is None:
        raise ValueError("supply a projected SSP file")
    return _grid(*sedgrids._grid_key("projected", path), gas_scale(gas), True)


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


def _log_av_prior(av, i_a, scale):
    """Exponential weights of dust nodes, mean one for each template mass.

    All slope grids use the same A_V nodes in the same order. A common
    offset in A_V cancels and subtracting it keeps at least one unit weight.
    """
    n = len(av)
    x = av - np.min(av)
    selected = x[i_a % n]
    with np.errstate(over="ignore", under="ignore"):
        if np.ndim(scale) == 0:
            return -selected / scale - np.log(np.exp(-x / scale).mean())
        if n == 1 or x.max() == 0.:
            return np.zeros_like(selected)
        step = x[-1] / (n - 1)
        if step > 0. and np.max(abs(x - np.arange(n)*step)) <= 4.e-15:
            # Geometric series for a regular grid. expm1 also resolves fine spacing.
            u = -step / scale
            norm = np.expm1(n*u) / (n * np.expm1(u))
        else:
            # Preserve custom nonuniform nodes and multiplicities. Keep memory
            # bounded when there are millions of histories and dust combinations.
            norm = np.empty_like(scale)
            block = max(1, 262144 // n)
            for j in range(0, len(scale), block):
                sl = slice(j, j + block)
                norm[sl] = np.exp(-x / scale[sl, None]).mean(axis=1)
        return -selected / scale - np.log(norm)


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


def ir_luminosity(phot, z_hel, z_cmb=None, snr_min=3.0, agn_w1w2=(0.5, 0.8), n_sigma_upper=2.0, zero_point=None, *, band=None):
    """Total infrared (dust) luminosity, log10 Lsun, from WISE W4 or W3 with Cluver+17's relations (CLUVER17): the constraint
    fit() multiplies in (ir='auto').  Returns dict(mode, log_lir, err (dex), band, w1_w2_vega, reason, candidates):
    mode 'measured' (two-sided: the band is detected above snr_min after the starlight share of W1 is removed, it exceeds what
    old stars make (OLD_DUST_PER_W1), and W1 - W2 < 0.5 Vega); 'upper' (log_lir is a ceiling at measured + n_sigma_upper
    errors: not detected, no more than old stars make, or W1 - W2 0.5-0.8 where an AGN may add warm dust; err IR_UPPER_SIGMA);
    'off' (W1 - W2 > 0.8 below z 1.2: an AGN heats the dust; no W1; beyond z_max of both bands).  Of two measured bands the one with the
    smaller error wins.  W4 counts only where W3 is detected and W4/W3 is 0.5-15 (W4_PER_W3), or, measured on images (bigphot),
    where W3 was rejected. Set band to 'wise_w3' or 'wise_w4' to require that band, subject to all these cuts.
    Luminosity distance (1 + z_hel) D_M(z_cmb); nuL_nu at rest lambda_obs/(1+z), K-corrected to the band."""
    if band is not None and band not in CLUVER17:
        raise ValueError("band: 'wise_w3', 'wise_w4' or None")
    T = phot.table if isinstance(phot, Photometry) else pd.DataFrame(phot)
    # Keep the original table for explicit image rejections. A placeholder cannot mask a measured band.
    selected = _selected(T[_usable(T)], ("wise_w1", "wise_w2", "wise_w3", "wise_w4"))
    rows = {x.band: x for _, x in selected.iterrows()}
    z_cmb = _z_cmb(phot, z_hel, z_cmb)[0]

    out = dict(mode="off", log_lir=np.nan, err=np.nan, band="", w1_w2_vega=np.nan, reason="", candidates=[])
    w1, w2 = rows.get("wise_w1"), rows.get("wise_w2")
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
    w3, w4 = rows.get("wise_w3"), rows.get("wise_w4")
    w4_sane = (w3 is not None and w4 is not None and w3.status == w4.status == "ok" and w3.flux > snr_min * w3.err_total
               and W4_PER_W3[0] <= w4.flux / w3.flux <= W4_PER_W3[1])
    if w3 is None and w4 is not None and w4.status == "ok" and ((T.band == "wise_w3") & (T.status == "rejected")).any():
        w4_sane = str(w4.get("source", "")).startswith("IMG_")          # one aperture on the galaxy, not a forced flux at a point
    for b, c in CLUVER17.items():
        r = rows.get(b)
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
    if band is not None:
        cands = [c for c in cands if c["band"] == band]
    out["candidates"] = cands
    meas = [c for c in cands if c["mode"] == "measured"]
    best = min(meas, key=lambda c: c["err"]) if meas else (min(cands, key=lambda c: c["log_lir"]) if cands else None)
    if best is None:
        out["reason"] = f"no usable {band or 'W3 or W4'} (missing, rejected or beyond the redshift range)"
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


def spectral_indices(lam_rest_air, flux, var, good=None, hdelta_infill=0.0, hgamma_infill=0.0, hbeta_infill=0.0,
                     *, op=None, return_covariance=False):
    """Measure Dn4000, HdA, HgA, Hb and [MgFe]' for fit(indices=...) on a rest-frame air spectrum.
    Return a mapping from name to (value, error) for usable indices. Positive *_infill amounts
    (A) add back Balmer absorption lost to emission. Without corrections use balmer='drop'
    unless the spectrum has no emission. The model resolution is close to SDSS (2.5-3 A FWHM).
    For finer spectra pass op=hostspec.smoothing_operator(...) with the original arrays.
    With return_covariance=True return (indices, index_cov) for fit. This first-order pixel
    covariance assumes independent input pixels and fixed infill. It includes correlations
    from the supplied smoothing operator and shared pixels, including Dn4000 and HdA.
    It excludes model floors, stellar dispersion, calibration and infill uncertainty.
    """
    from . import hostspec
    d = hostspec.dn4000(lam_rest_air, flux, var, good, op, return_gradient=return_covariance)
    out = {"Dn4000": (d["value"], d["err"])}
    L = {nm: hostspec.lick(lam_rest_air, flux, var, nm, good, op, return_gradient=return_covariance or nm not in BALMER)
         for nm in LICK_NAMES}
    for nm, add in (("HdA", hdelta_infill), ("HgA", hgamma_infill), ("Hb", hbeta_infill)):
        out[nm] = (L[nm]["value"] + add, L[nm]["err"])
    v, e, mg_grad = hostspec.mgfe_from_indices(L, var, return_gradient=True)
    out["MgFe"] = (v, e)
    idx = {k: (float(v), float(e)) for k, (v, e) in out.items() if np.isfinite(v) and np.isfinite(e) and e > 0}
    if not return_covariance:
        return idx
    if not idx:
        return idx, pd.DataFrame(dtype=float)
    grad = {"Dn4000": d.get("grad"), "MgFe": mg_grad, **{k: L[k].get("grad") for k in BALMER}}
    g = np.stack([grad[k] for k in idx])
    use = np.any(g != 0, axis=0)
    cov = (g[:, use] * np.asarray(var, float)[use]) @ g[:, use].T
    return idx, pd.DataFrame(cov, index=list(idx), columns=list(idx))


def _index_measurement_cov(indices, index_cov):
    """Validate the complete labelled measurement before removing any Balmer lines."""
    if index_cov is None:
        return None
    names = list(indices or {})
    if (not isinstance(index_cov, pd.DataFrame) or not index_cov.index.is_unique or not index_cov.columns.is_unique
            or set(index_cov.index) != set(names) or set(index_cov.columns) != set(names)):
        raise ValueError("index_cov needs a DataFrame with each supplied index once on each axis")
    if not names:
        return None
    try:
        data = np.asarray([indices[k] for k in names], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("index_cov requires (value, error) pairs") from exc
    if data.shape != (len(names), 2) or not np.isfinite(data).all() or not (data[:, 1] > 0.).all():
        raise ValueError("index_cov requires finite measurements with positive finite errors")
    frame = index_cov.loc[names, names]
    if any(getattr(dtype, "kind", "") not in ("i", "u", "f") for dtype in frame.dtypes):
        raise ValueError("index_cov must be real numeric")
    c = frame.to_numpy(dtype=float, na_value=np.nan)
    # Check in correlation units so a large variance cannot mask a problem in a small one.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = c / data[:, 1, None] / data[None, :, 1]
    if not np.isfinite(r).all() or not np.allclose(np.diag(r), 1., atol=1e-7, rtol=1e-7):
        raise ValueError("index_cov must be finite with diagonal matching the squared measurement errors")
    if not np.allclose(r, r.T, atol=1e-10, rtol=1e-8) or np.linalg.eigvalsh(.5 * r + .5 * r.T).min() < -1e-10:
        raise ValueError("index_cov must be symmetric positive semidefinite")
    return pd.DataFrame(.5 * c + .5 * c.T, index=names, columns=names)


def index_repeatability(indices, index_cov, calibration, *, scale_covariance=False):
    """Return new (indices, index_cov) with an explicit repeat-observation error budget.

    Start with spectral_indices(..., return_covariance=True). For each calibrated
    index supply a pair (a, b) giving a standard error hypot(a * err, b), a >= 1,
    b >= 0 in that index's units. Use coefficients established for the same
    instrument, extraction and resolution. An empty mapping leaves errors alone.

    By default the additional variance is independent between indices. To rescale
    shared pixel noise as well, set scale_covariance=True for diag(a) C diag(a)
    plus the diagonal b**2 term. The model floor is still added by fit. Apply
    once to the original measurements. No survey calibration is assumed.
    """
    from collections.abc import Mapping
    from numbers import Real

    if not isinstance(scale_covariance, (bool, np.bool_)):
        raise ValueError("scale_covariance must be boolean")
    if not isinstance(indices, Mapping) or not set(indices) <= set(INDEX_KEYS):
        raise ValueError(f"indices must be a mapping of {INDEX_KEYS}")
    if not isinstance(calibration, Mapping) or not set(calibration) <= set(indices):
        raise ValueError("calibration must map supplied indices to (scale, floor) pairs")
    if index_cov is None:
        raise ValueError("index_cov from spectral_indices is required")
    cov = _index_measurement_cov(indices, index_cov)
    if not indices:
        return {}, pd.DataFrame(dtype=float)
    updated = {k: (float(v), float(s)) for k, (v, s) in indices.items()}
    scale = np.ones(len(indices))
    matrix = cov.to_numpy(copy=True)
    for i, name in enumerate(indices):
        if name not in calibration:
            continue
        pair = calibration[name]
        if (not isinstance(pair, (tuple, list, np.ndarray))
                or (isinstance(pair, np.ndarray) and pair.ndim != 1) or len(pair) != 2
                or any(isinstance(x, bool) or not isinstance(x, Real) for x in pair)):
            raise ValueError("calibration requires numeric (scale, floor) pairs")
        try:
            a, b = map(float, pair)
        except OverflowError as exc:
            raise ValueError("calibration requires finite scale and floor") from exc
        if not np.isfinite(a) or not np.isfinite(b) or a < 1. or b < 0.:
            raise ValueError("calibration requires finite scale >= 1 and floor >= 0")
        value, err = updated[name]
        scale[i] = a
        updated[name] = (value, float(np.hypot(a * err, b)))
    with np.errstate(over="ignore", invalid="ignore"):
        if scale_covariance:
            matrix *= scale[:, None]
            matrix *= scale[None, :]
        for i, name in enumerate(indices):
            if name in calibration:
                matrix[i, i] = np.square(updated[name][1])
    if not np.all(np.isfinite(matrix)):
        raise ValueError("calibration produced non-finite covariance")
    out = pd.DataFrame(matrix, index=cov.index, columns=cov.columns)
    return updated, _index_measurement_cov(updated, out)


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


_MS_INTERCEPT = .11
_MS_SLOPE = .026


def ms_shift(logm, z, z_ref):
    """Change of the star-forming main sequence's log sSFR from z_ref to z at mass logm: Speagle+14 eq. 28,
    log SFR = (0.84 - 0.026 t) log M - (6.51 - 0.11 t), t = age of the universe in Gyr."""
    dt = float(age_universe_gyr(z)) - float(age_universe_gyr(z_ref))
    return dt * (_MS_INTERCEPT - _MS_SLOPE * np.asarray(logm, float))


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
SPARSE_WISE_Z_MAX = 0.10                # nearby galaxies only: tested by withholding optical bands
REST_RED_UM = 0.6                      # micron: with no such band beyond this rest wavelength the prior on the history sets much of log M
RED_UM, RED_SNR = (0.55, 0.65), (3.0, 15.0)     # fit(prior='auto') passes from 'optical' to 'flat' between these rest wavelengths and signal-to-noise ratios
RED_UM_Z = (1.3, 1.6)                           # and at rest wavelengths 0.05 micron shorter from the second redshift on: with J and H at z 1.6 to 2 'flat' is right
REST_UV_UM = 0.3                       # micron: dust='auto' frees the ultraviolet slope when such a band lies below this rest wavelength
MASS_RANGE = (5.0, 12.5)


def young_light_limit(logm, z):
    """log sSFR (1/yr) above which young stars outshine the older ones enough to hide mass: YOUNG_LIGHT up to z 0.1, where it was
    measured (about 1 dex above the main sequence), and the same distance above the main sequence beyond (ms_shift)."""
    return YOUNG_LIGHT[0] + np.maximum(ms_shift(logm, z, YOUNG_LIGHT_Z), 0.0)


def _population_probabilities(w, kept, parts, FF, Ff, live, ssfr, z_hel):
    """Integrate passive and young-light classifications before finite sampling.

    Specific SFR is fixed for one history and metallicity. If it exceeds the
    young-light floor, the remaining condition is a cut on the mass because
    the main-sequence shift is affine in log mass. Use its fitted conditional
    distribution, including the replacement of nonpositive amplitudes.
    """
    limit = float(passive_threshold(z_hel))
    dt = float(age_universe_gyr(z_hel)) - float(age_universe_gyr(YOUNG_LIGHT_Z))
    passive = young = 0.
    for lo in range(0, len(w), 32768):
        sl = slice(lo, lo + 32768)
        ix, weight = kept[sl], w[sl]
        si, zi, _ = parts(ix)
        rate = ssfr[si, zi]
        passive += weight[rate < limit].sum()
        above = (rate > YOUNG_LIGHT[0]) & (weight > 0.)
        if not above.any():
            continue
        if dt == 0.:
            young += weight[above].sum()
            continue
        k = ix[above]
        ff, cross = FF.ravel()[k], Ff.ravel()[k]
        logm = np.log10(cross / ff) + np.log10(live[si[above], zi[above]])
        t = cross / np.sqrt(ff)
        # Invert ms_shift(logm, z_hel, YOUNG_LIGHT_Z) at the excess over the floor.
        cut = (_MS_INTERCEPT - (rate[above] - YOUNG_LIGHT[0]) / dt) / _MS_SLOPE
        with np.errstate(over="ignore"):
            x = t * np.expm1(np.log(10.) * (cut - logm))
        atom = ndtr(-t)
        p = ndtr(-x) if dt > 0. else ndtr(x) - atom
        # Test equality directly. Rounding an inverted cut could move the whole atom.
        boundary = YOUNG_LIGHT[0] + np.maximum(dt * (_MS_INTERCEPT - _MS_SLOPE * logm), 0.)
        p += atom * (rate[above] > boundary)
        young += weight[above] @ p
    return float(np.clip(passive, 0., 1.)), float(np.clip(young, 0., 1.))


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


def _tractor_fracflux(row):
    """Profile-weighted neighbour light relative to this source. May exceed one."""
    src = str(row.get("source"))
    if str(row.get("aperture")) != "tractor_model_total" or not (src.startswith("LS_tractor_release_") or src == "DESI_DR1_Iron_FastSpecFit_v3.0"):
        return np.nan
    flags = row.get("flags")
    if isinstance(flags, str):
        try:
            flags = json.loads(flags)
        except ValueError:
            return np.nan
    value = flags.get("fracflux") if isinstance(flags, dict) else None
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        return np.nan
    f = _num(flags, "fracflux")
    return f if np.isfinite(f) and f >= 0 else np.nan


def _assess(out, phot_checks, det, z_hel, z_cmb, has_uv, prior_w, systematics, ml_check, *, aperture_review=False):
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
    if "chi2_censored_min" in out:
        # At the true template and scale the sum of all Gaussian squared
        # errors has nd + n_limits degrees of freedom. Minimizing over the
        # missing fluxes, scale and grid can only reduce that discrepancy.
        df = nd + out["n_limits"]
        bound = float(_chi2.sf(out["chi2_censored_min"], df))
        out["chi2_censored_p_bound"] = bound
        out["chi2_censored_delta"] = out["chi2_censored_min"] - out["chi2_min"]
        # A loose limit can leave a poor measured fit unchanged. Use the
        # same full dimension on both sides when attributing a threshold
        # crossing to the limits. chi2_high already covers measured colours.
        cutoff = CHI2_BAD if bound < CHI2_BAD else CHI2_CHECK
        if bound < cutoff and p >= CHI2_BAD and _chi2.sf(out["chi2_min"], df) >= cutoff:
            level = "bad" if bound < CHI2_BAD else "check"
            flags.append(_flag("limits_inconsistent", f"Even after adjusting the amplitude and the unobserved fluxes below their limits, "
                               f"the best joint chi-square is {out['chi2_censored_min']:.1f} (tail bound {bound:.2g}). "
                               "Check the depths, coverage and apertures.", level))
            bad_all |= level == "bad"
        elif max(out["limit_excess_best"].values()) > 5.:
            key = max(out["limit_excess_best"], key=out["limit_excess_best"].get)
            flags.append(_flag("limit_exceeded", f"The posterior mode exceeds the {key} non-detection threshold by "
                               f"{out['limit_excess_best'][key]:.1f} sigma. Check the depth and coverage.", "check"))
    lm = out.get("logm_p50", np.nan)
    if not (MASS_RANGE[0] <= lm <= MASS_RANGE[1]):
        flags.append(_flag("mass_out_of_range", f"log M = {lm:.1f} is outside {MASS_RANGE[0]}-{MASS_RANGE[1]}: the photometry is not the whole galaxy, or the distance is wrong", "bad"))
        bad_all = True
    if ml_check:
        cm = _colour_mass(det, z_hel, z_cmb)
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
    if "flags" in det:
        overlap = {r.band: f for _, r in det[det.band.isin(("wise_w1", "wise_w2"))].iterrows() if (f := _tractor_fracflux(r)) > .5}
        if overlap:
            out["wise_overlap"] = overlap
            detail = ", ".join(f"{b} FRACFLUX = {v:.3g}" for b, v in overlap.items())
            flags.append(_flag("wise_overlap", f"neighbours overlap the WISE model ({detail}). Inspect the images and check_bands", "check"))
    if det.band.str.startswith("ps1_").any():
        flags.append(_flag("ps1_kron", "PS1 Kron apertures may differ by band or miss outer light", "check"))
        if _num(c, "ps1_nearby") > 1:
            flags.append(_flag("ps1_neighbour", "additional PS1 detection within the matching radius", "check"))
    w12 = c.get("w1_minus_w2_vega", out.get("w1_w2_vega", np.nan))
    agn = np.isfinite(_num({"x": w12}, "x")) and float(w12) > 0.8 and z_hel <= AGN_Z_MAX
    if agn:
        flags.append(_flag("agn_w1w2", f"W1 - W2 = {float(w12):.2f} (Vega) > 0.8: an AGN may light the UV, W1/W2 and the dust; star formation not usable", "bad"))
    if np.isfinite(_num({"x": w12}, "x")) and float(w12) > 0.8 and z_hel > AGN_Z_MAX:
        flags.append(_flag("agn_untested", f"W1 - W2 = {float(w12):.2f} (Vega): above z {AGN_Z_MAX} ordinary galaxies reach 1.2 to 1.3, so this colour cannot tell an AGN. "
                           "One as bright as the galaxy in W1 makes log M 0.5 dex too high (SYNTHETIC): compare with a fit without W1 and W2", "check"))
    weak_aperture = False
    for text, severe, uncertain in _aperture_issues(c):
        review = severe and uncertain and aperture_review
        reject = severe and not review
        if review:
            text += ". Diagnostic fit only, withhold pending aperture review"
        flags.append(_flag("aperture_mismatch", text, "bad" if reject else "check"))
        bad_all |= reject
        weak_aperture |= review
    if c.get("ls_type") == "PSF":
        flags.append(_flag("point_source", "the host is a point source in Legacy Surveys: compact galaxy, nucleus or star", "check"))
    if _num(c, "neighbour_flux_frac_2re") > 0.2 or _num(c, "fracflux_r") > 0.5:
        flags.append(_flag("blend", "neighbours' light overlaps the host's model (blend or shredded galaxy)", "check"))
    if _large_galaxy(c):
        flags.append(_flag("large_galaxy", "large galaxy: check model totals for missed outer light and centre-weighted colours", "check"))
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
    unresolved = out.get("snr", np.inf) < 1.
    out.update(faint_share=float(faint), limit_only=bool(faint), unresolved_share=float(unresolved), norm_unresolved=bool(unresolved))
    if unresolved:
        flags.append(_flag("faint", "Too little combined signal for a mass or star-formation measurement", "check"))
        flags.append(_flag("unresolved_norm", "Amplitude S/N below 1. The near-zero likelihood approximation is unreliable. "
                           "Do not use posterior mass or SFR percentiles, even as upper limits", "check"))
    elif faint:
        flags.append(_flag("faint", f"the galaxy's light is seen at only {out['snr']:.1f} sigma in all bands together: logm_p97.5 is an upper limit, "
                           "the lower percentiles of log M and log SFR mean nothing", "check"))
    g = {}
    blue = not out["rest_red_um"] >= BREAK_UM                       # ultraviolet light alone: a narrow interval is then the prior's
    # W1 and W2 together can constrain the normalization tightly even when
    # the fit has no optical colour to constrain the mass-to-light ratio.
    wise = {"wise_w1", "wise_w2"}
    sparse = False
    if z_hel <= SPARSE_WISE_Z_MAX and wise.issubset(det.band):
        seen = det.flux.to_numpy(float) > SEEN_SNR * det.err_total.to_numpy(float)
        sparse = len(set(det.band[seen]) - wise) < 2
        if sparse:
            flags.append(_flag("sparse_wise", f"fewer than two bands above {SEEN_SNR:g} sigma besides W1 and W2. "
                               "Check the mass with another optical band before using it for a mass cut", "check"))
    weak_mass = faint or blue or sparse or out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX
    g["logm"] = "bad" if bad_all or nd < 3 else ("weak" if weak_mass else "ok")
    g["log_sfr"] = "bad" if bad_all or agn else ("weak" if faint or not ratio["log_ssfr"] <= WEAK_RATIO else "ok")
    g["log_age_lw"] = "bad" if bad_all else ("weak" if not ratio["log_age_lw"] <= WEAK_RATIO else "ok")
    if g["log_sfr"] == "weak" and not ratio["log_ssfr"] <= WEAK_RATIO:
        flags.append(_flag("sfr_prior", f"the star-formation rate is mostly the prior's (posterior {ratio['log_ssfr']:.0%} of the prior width): add the UV, the infrared or a spectrum", "check"))
    y_lim = float(young_light_limit(lm, z_hel))
    young = out["p_young_light"] > .5 if "p_young_light" in out else out.get("log_ssfr_p50", -99) > y_lim
    if young:
        flags.append(_flag("young_light", f"most of the posterior exceeds the young-light threshold (log sSFR {y_lim:.1f} at the median mass). The mass is "
                           "often 0.2-0.5 dex low (GSWLC-X2 comparison); its systematic error includes this", "check"))
    if g["log_age_lw"] == "weak":
        flags.append(_flag("age_prior", f"the age is mostly the prior's (posterior {ratio['log_age_lw']:.0%} of the prior width)", "check"))
    if weak_aperture:
        out["aperture_review"] = True
        g = {k: "weak" if v == "ok" else v for k, v in g.items()}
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


def _mass_quantiles(values, scatter):
    """Quantiles of equally weighted draws with optional independent Gaussian noise."""
    from scipy.optimize import brentq
    from scipy.special import logsumexp

    levels = np.array([.025, .16, .50, .84, .975])
    if scatter == 0:
        x = np.quantile(values, levels)
    else:
        values = np.sort(values)
        lo, hi = np.min(values) - 8 * scatter, np.max(values) + 8 * scatter

        def residual(m, q):
            # The CDF can round to exactly q across a gap between two modes.
            # Sum the small tails separately instead of subtracting near-ones.
            k = values.searchsorted(m)
            delta = k - q * len(values)
            below = (values[:k] - m) / scatter
            above = (m - values[k:]) / scatter
            gain = ndtr(above).sum()
            loss = ndtr(below).sum()
            scale = abs(delta) + gain + loss
            if scale > 1.e-280:
                return (delta + gain - loss) / scale
            return np.tanh(.5 * (logsumexp(log_ndtr(above)) - logsumexp(log_ndtr(below))))

        x = [brentq(residual, lo, hi, args=(q,), xtol=1.e-13) for q in levels]
    return dict(zip(("p2.5", "p16", "p50", "p84", "p97.5"), map(float, x)))


def _mass_number(v, label, *, low=-np.inf, strict=False):
    from numbers import Real
    if (not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) or not np.isfinite(v)
            or v < low or (strict and v == low)):
        raise ValueError(f"invalid {label}")
    return float(v)


def _fixed_distance_draws(summary, draws, old):
    """Recover the nominal-distance posterior, keeping common photometric scale scatter."""
    if not isinstance(draws, pd.DataFrame) or draws.empty or not draws.columns.is_unique or "logm" not in draws:
        raise ValueError("give the full table of draws from a single stellar mass fit")
    if "z" in draws or summary.get("distance_method") == "redshift_mixture":
        raise ValueError("a redshift mixture needs its original redshift and distance law")

    def vector(key):
        x = pd.to_numeric(draws[key], errors="coerce").to_numpy(float, na_value=np.nan)
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite {key} in mass or distance draws")
        return x

    x = vector("logm")
    previous = _mass_number(summary.get("dist_dex_in_mass", 0.), "dist_dex_in_mass", low=0.)
    if "dist_mu_err" in summary:
        mag = _mass_number(summary["dist_mu_err"], "dist_mu_err", low=0.)
        if not np.isclose(previous, .4 * mag, atol=1.e-12, rtol=1.e-10):
            raise ValueError("inconsistent distance uncertainty metadata")
    if "dl_mpc" in draws:
        distances = vector("dl_mpc")
        if (distances <= 0).any() or (not previous and not np.allclose(distances, old, rtol=1.e-10, atol=0.)):
            raise ValueError("invalid distances for this fixed-redshift fit")
        x = x - 2. * (np.log10(distances) - np.log10(old))
    elif previous:
        raise ValueError("distance error was included but individual distance draws are missing")
    if "logm_nodist" in draws:
        nominal = vector("logm_nodist")
        if not np.allclose(nominal, x, atol=1.e-9, rtol=0.):
            raise ValueError("inconsistent mass and distance draws")
        x = nominal  # keep strict threshold ties exact
    for k, value in _mass_quantiles(x, 0.).items():
        q = "logm_" + k
        ref = summary.get(q + "_nodist", summary.get(q))
        if not np.isclose(value, _mass_number(ref, q), atol=1.e-8, rtol=0.):
            raise ValueError("mass draws do not match the original nominal-distance summary")
    return x


def mass_at_distance(summary, draws, dl_mpc, *, mu_err=0., thresholds=(10.,)):
    """Project one usable stellar-mass posterior to a different luminosity distance.

    Pass both results of hostsed.fit or bigphot.fit with return_draws=True, without
    rounding, subsampling or mixing objects. The wavelength redshift and all population
    weights stay fixed. The new distance in Mpc replaces the old one. mu_err is the
    new independent Gaussian distance-modulus uncertainty in mag (default zero).
    A previous sampled distance error is removed. Photometric scale scatter remains.

    For a point measurement the result includes conditional percentiles and
    P(log M > cut) on the original mass scale. A limit_only fit supplies only
    logm_p97.5 and its systematic variant when available. A norm_unresolved fit
    suppresses both. An existing grid upper bound scales at the nominal distance
    without any contribution from mu_err or the stellar population systematic. When logm_sys exists, *_tot and p_logm_above_sys include it as additional
    independent Gaussian scatter. Percentiles use the convolved distribution, including
    its median. A weak input remains weak. A new fit is needed to change redshift,
    photometry or mass-dependent priors. Do not apply this to a photo-z mixture or
    estimate the host distance from the very supernova being standardised.
    """
    grade = summary.get("grade_logm")
    if grade not in ("ok", "weak") or summary.get("grade", {}).get("logm", grade) != grade:
        raise ValueError("need a consistent ok or weak stellar mass grade")
    zh = _mass_number(summary.get("z_hel"), "z_hel", low=Z_MIN, strict=True)
    if zh >= Z_MAX:
        raise ValueError("invalid z_hel")
    old = _mass_number(summary.get("dl_mpc"), "original dl_mpc", low=0., strict=True)
    new = _mass_number(dl_mpc, "dl_mpc", low=0., strict=True)
    mu_err = _mass_number(mu_err, "mu_err", low=0.)
    cuts = _thresholds(thresholds)
    base = _fixed_distance_draws(summary, draws, old)
    shift = 2. * (np.log10(new) - np.log10(old))
    x = base + shift
    sd = .4 * mu_err
    out = dict(z_hel=zh, dl_mpc=new, original_dl_mpc=old, distance_method="fixed_weights",
               dist_mu_err=mu_err, dist_dex_in_mass=sd, delta_logm=float(shift), grade_logm=grade)
    out.update(faint_share=_faint_share(summary), unresolved_share=_unresolved_share(summary))
    out["norm_unresolved"] = out["unresolved_share"] >= MIXTURE_GRADE_FRACTION
    out["limit_only"] = out["norm_unresolved"] or out["faint_share"] >= MIXTURE_GRADE_FRACTION
    if out["limit_only"]:
        out["grade_logm"] = "weak"
    if summary.get("grid_upper_confidence") == .975 and "logm_grid_upper" in summary:
        out["logm_grid_upper"] = _mass_number(summary["logm_grid_upper"], "logm_grid_upper") + shift
        out["grid_upper_confidence"] = .975
    for key, suffix, extra in (("p_logm_above", "", 0.), ("p_logm_above_sys", "_tot", summary.get("logm_sys"))):
        if extra is None:
            continue
        if suffix:
            out["logm_sys"] = extra = _mass_number(extra, "logm_sys", low=0.)
        total = float(np.hypot(sd, extra))
        if out["norm_unresolved"]:
            continue
        values = _mass_quantiles(x, total)
        if out["limit_only"]:
            out["logm_p97.5" + suffix] = values["p97.5"]
            continue
        out.update({"logm_" + k + suffix: v for k, v in values.items()})
        out[key] = {cut: posterior_above(x, cut, extra_logsd=total) for cut in cuts}
    if not out["limit_only"] and out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX:
        out["grade_logm"] = "weak"
    return out


def _mass_probabilities(out, thresholds, components, distance_sd=0.):
    """Average over all conditional draws before resampling redshift nodes."""
    if not thresholds:
        return
    weights, samples = zip(*components)
    for name, sd in (("p_logm_above", 0.), ("p_logm_above_sys", out.get("logm_sys"))):
        if sd is None:
            continue
        extra = float(np.hypot(sd, distance_sd))
        out[name] = {}
        for cut in thresholds:
            probs = [posterior_above(d, cut, extra_logsd=extra) for d in samples]
            out[name][cut] = float(np.average(probs, weights=weights))


def _normalised_result(out, draws, logsd, seed, return_draws, thresholds, integrated=None):
    """A common scale changes extensive quantities together, preserving every colour and specific rate."""
    if logsd > 0:
        # Separate stream from model and distance selection, even when mixing two priors.
        shift = np.random.default_rng(seed).spawn(1)[0].normal(0., logsd, len(draws))
        draws["log_norm_shift"] = shift
        keys = [k for k in ("logm", "logm_formed", "log_sfr", "log_ldust") if k in draws]
        for k in keys:
            draws[k] += shift
        out["mass_norm_logsd"] = logsd
        out.update(_summ(draws, keys))
        for k in keys:
            if k + "_sys" in out:
                _add_systematic(out, k)
        if out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX and out["grade_logm"] == "ok":
            out["grade"]["logm"] = out["grade_logm"] = "weak"
        out["flags"].append(_flag("common_normalisation", f"common scale uncertainty of {logsd:.3g} dex included in mass and SFR", "note"))
    if integrated is not None:
        out.update(integrated.quantiles(out))
    if thresholds and integrated is not None and integrated.thresholds:
        out.update(integrated.evaluate(out, thresholds), threshold_method="grid")
    elif thresholds:
        _mass_probabilities(out, thresholds, [(1., draws.logm)])
    return (out, draws) if return_draws else out


MIXTURE_GRADE_FRACTION = .025          # one tail of the reported 95% interval


def _prediction_chunks(j, w, kept, FF, Ff, M, B, parts, transfer):
    """Conditional flux slopes per fitted shape, in bounded blocks."""
    joint = isinstance(j, list)
    block = min(8192, max(1, (1 << 22) // (B.shape[-2]*B.shape[-1]))) if joint else 8192

    def generate(beta):
        for start in range(0, len(kept), block):
            sl = slice(start, start + block)
            use = w[sl] > 0.
            k = kept[sl][use]
            if not len(k):
                continue
            i, z, dust = parts(k)
            root = np.sqrt(FF.ravel()[k])
            t = Ff.ravel()[k]/root
            if not transfer and not np.any(beta):
                stars = M[i]
                if joint:
                    response = np.column_stack([np.einsum("ij,ij->i", stars, B[z, dust, :, b]) for b in j])
                else:
                    response = np.einsum("ij,ij->i", stars, B[z, dust, :, j])
            else:
                flux = np.einsum("ij,ijk->ik", M[i], B[z, dust])
                if transfer:
                    flux = _response_fluxes(flux, transfer)
                response = flux[:, j]-flux[:, :len(beta)] @ beta
            yield w[sl][use], t, response/(root[:, None] if joint else root)
    return generate


def _held_limit_probability(j, sigma, threshold, w, kept, FF, Ff, M, B, parts):
    """Predict a held-out independent non-detection under the final template weights."""
    total = 0.
    for start in range(0, len(kept), 8192):
        sl = slice(start, start + 8192)
        use = w[sl] > 0
        k = kept[sl][use]
        if not len(k):
            continue
        i, z, dust = parts(k)
        root = np.sqrt(FF.ravel()[k])
        t = Ff.ravel()[k] / root
        signal = np.einsum("ij,ij->i", M[i], B[z, dust, :, j])
        with np.errstate(over="ignore", invalid="ignore"):
            rate = signal / root / sigma
        if not np.isfinite(signal).all() or not np.isfinite(t).all() or not np.all(t > 0.) or np.isnan(rate).any():
            return np.nan
        total += float(w[sl][use] @ _massgrid.nondetection(t, rate, threshold))
    return float(np.clip(total, 0., 1.))


def _mix_limit_predictions(out, components):
    """Mix over the retained components, including priors and redshift nodes."""
    if "flux_prediction_joint" in out:
        out["flux_prediction_joint"] = _mix_joint([(f, o.get("flux_prediction_joint", {})) for f, o in components])
    if "flux_prediction" in out:
        out["flux_prediction"] = {b: _mix_predictions([(f, o.get("flux_prediction", {}).get(b, {}))
                                                     for f, o in components]) for b in out["flux_prediction"]}
    if "p_nondetection" not in out:
        return
    out["p_nondetection"] = {
        b: float(np.clip(sum(f * o.get("p_nondetection", {}).get(b, np.nan) for f, o in components if f > 0.), 0., 1.))
        for b in out["p_nondetection"]
    }


def _censored_chi2(FF, Ff, chi2_none, F_lim, sl, n_sigma_limit):
    """Minimum complete-data chi-square allowed by the reported non-detections.

    For each omitted flux, allow any realized measurement below its threshold.
    At amplitude A its smallest contribution is max(A F / sigma - n, 0)^2.
    The shared, nonnegative amplitude is free to change. Sort by descending
    response to add the active quadratic pieces in breakpoint order.
    """
    den, num = FF.ravel(), Ff.ravel()
    if not (np.isfinite(chi2_none) and np.all(np.isfinite(sl)) and np.all(np.asarray(sl) > 0)):
        return None
    best = float(chi2_none)
    for first in range(0, len(den), 32768):
        block = slice(first, first + 32768)
        ff, fy = den[block], num[block]
        lim = np.stack([f[block] for f in F_lim])
        if not (np.isfinite(ff).all() and np.isfinite(fy).all() and np.isfinite(lim).all() and np.all(ff >= 0.)):
            return None
        # A flat template or a nonpositive projection has its minimum at zero.
        active = (ff > 0.) & (fy > 0.)
        if not active.any():
            continue
        root = np.sqrt(ff[active])
        t = fy[active] / root
        if not np.isfinite(t).all():
            return None
        # In units x = A sqrt(FF), the residual is chi2_perp + (x-t)^2.
        # Rescale x again by the largest slope to avoid squaring tiny or
        # enormous values when two bands have very different sensitivities.
        with np.errstate(divide="ignore", under="ignore"):
            log_rate = np.log(np.maximum(lim[:, active], 0.)) - np.log(sl)[:, None] - np.log(root)
            scale = np.maximum(0., np.max(log_rate, axis=0))
            rates = np.sort(np.exp(log_rate - scale), axis=0)[::-1]
            h = np.exp(-scale)
        b, d = t * h, h**2
        include = t * rates[0] > n_sigma_limit * h
        any_active = include
        for j, rate in enumerate(rates):
            if j:
                include = include & (b * rate > n_sigma_limit * d)
            if not include.any():
                break
            slope = np.where(include, rate, 0.)
            b += n_sigma_limit * slope
            d += slope**2
        u = np.divide(b, d, out=np.zeros_like(b), where=any_active)
        penalty = np.where(any_active, (t - u * h)**2, 0.)
        penalty += np.sum(np.maximum(rates * u - n_sigma_limit, 0.)**2, axis=0)
        value = np.maximum(0., chi2_none - t**2) + penalty
        if not np.isfinite(value).all():
            return None
        best = min(best, float(value.min()))
    return best


def _grid_limits(FF, Ff, live, sfr_frac):
    """One-sided Gaussian projection envelope, conditional on the grid, distance and covariance.

    Include signed projections for every template, even when its positive-mass
    likelihood peaks at zero. An unconstrained template makes the bound undefined.
    The detected flux rows here are all signed measurements, including negatives.
    Neither censored bands nor a population prior enter these normal equations.
    """
    if not (np.isfinite(live).all() and np.all(live >= 0.) and np.isfinite(sfr_frac).all() and np.all(sfr_frac >= 0.)):
        return {}
    n, count = FF.shape
    mass = rate = 0.
    critical = ndtri(.975)
    for lo in range(0, n, 128):
        rows = slice(lo, lo + 128)
        den, num = FF[rows], Ff[rows]
        if not (np.all(den > 0.) and np.isfinite(den).all() and np.isfinite(num).all()):
            return {}
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            amp = num / den + critical / np.sqrt(den)
        if not np.isfinite(amp).all():
            return {}
        # Dust is the fastest varying grid index. One live fraction per history and metallicity.
        by_z = amp.reshape(len(den), live.shape[1], count // live.shape[1]).max(axis=2)
        mass = max(mass, float(np.max(by_z * live[rows])))
        rate = max(rate, float(np.max(by_z.max(axis=1) * sfr_frac[rows])) / 1.e8)
    result = {}
    for key, value in (("logm", mass), ("log_sfr", rate)):
        if value > 0. and np.isfinite(value):
            result[key + "_grid_upper"] = float(np.log10(value))
    if result:
        result["grid_upper_confidence"] = .975
    return result


def _unresolved_share(summary):
    """Below unit amplitude S/N the Laplace weight exp(t²/2)/t increases towards zero."""
    share = summary.get("unresolved_share")
    if share is not None and 0. <= share <= 1.:
        return float(share)
    snr = summary.get("snr")
    return float(bool(summary.get("norm_unresolved")) or (snr is not None and snr < 1.))


def _mixture_limits(out, components, prefix):
    """No single-redshift grid bound for a redshift mixture or a partial set of grids."""
    share = min(1., float(sum(p * _unresolved_share(o) for p, o in components)))
    out.update(unresolved_share=share, norm_unresolved=share >= MIXTURE_GRADE_FRACTION)
    if out["norm_unresolved"] and not any(f["code"] == "unresolved_norm" for f in out["flags"]):
        out["flags"].append(_flag("unresolved_norm", f"{share:.1%} of the mixture has no resolved normalization. "
                                  "Do not use the posterior upper percentiles", "check"))
    out.pop("grid_upper_confidence", None)
    for key in ("logm_grid_upper", "log_sfr_grid_upper"):
        out.pop(key, None)
        parts = [o for p, o in components if p > 0.]
        if prefix == "prior" and parts and all(o.get("grid_upper_confidence") == .975 and np.isfinite(o.get(key, np.nan)) for o in parts):
            out[key] = max(o[key] for o in parts)
            out["grid_upper_confidence"] = .975


def _faint_share(summary):
    """Use the integrated weight, as a mixture's best model and its warnings need not represent it."""
    share = summary.get("faint_share")
    if share is not None and 0. <= share <= 1.:
        return float(share)
    # Single fits from older packages have no explicit fraction.
    snr = summary.get("snr")
    return float(bool(summary.get("limit_only")) or (snr is not None and snr < FAINT_SNR)
                 or any(f.get("code") == "faint" for f in summary.get("flags", ())))


def _grade_mixture(out, components, prefix, name):
    """Propagate per-quantity failures using component weights before finite resampling."""
    out["grade"] = dict(out["grade"])
    out["faint_share"] = min(1., float(sum(p * _faint_share(o) for p, o in components)))
    out["limit_only"] = out["faint_share"] >= MIXTURE_GRADE_FRACTION
    _mixture_limits(out, components, prefix)
    if out["limit_only"] and not out["norm_unresolved"] and not any(f["code"] == "faint" for f in out["flags"]):
        out["flags"].append(_flag("faint", f"{out['faint_share']:.1%} of the {name} mixture has low signal. "
                                  "Report only upper limits for mass and star-formation rate", "check"))
    out[prefix + "_bad"], out[prefix + "_weak"] = {}, {}
    for key in GRADE_KEYS:
        label = "grade_" + key
        for level in ("bad", "weak"):
            out[prefix + "_" + level][key] = float(sum(p for p, o in components if o[label] == level))
        bad = out[prefix + "_bad"][key]
        limited = bad + out[prefix + "_weak"][key]
        if bad >= MIXTURE_GRADE_FRACTION and out[label] != "bad":
            out["grade"][key] = out[label] = "bad"
            out["flags"].append(_flag(f"{prefix}_bad_{key}", f"{bad:.1%} of the {name} mixture has a bad {key} fit", "bad"))
        elif limited >= MIXTURE_GRADE_FRACTION and out[label] == "ok":
            out["grade"][key] = out[label] = "weak"
            out["flags"].append(_flag(f"{prefix}_weak_{key}", f"{limited:.1%} of the {name} mixture has a weak or bad {key} fit", "check"))
        if out["limit_only"] and key in ("logm", "log_sfr") and out[label] == "ok":
            out["grade"][key] = out[label] = "weak"


def _prior_diagnostics(out, a, b, share):
    """The lowest chi-square and the dominant posterior mode can come from different priors."""
    parts = [(share, a), (1. - share, b)]
    parts.sort(key=lambda item: -item[0])
    best = min((a, b), key=lambda o: o["chi2_min"])
    out.update(chi2_prior=best["prior"], chi2_min=best["chi2_min"], chi2_p=best["chi2_p"],
               model_prior=parts[0][1]["prior"])
    out["prior_components"] = {o["prior"]: dict(share=float(p), grade=dict(o["grade"]),
                                               chi2_min=o["chi2_min"], chi2_p=o["chi2_p"])
                               for p, o in parts}
    if "mass_region" in a:
        out["mass_region"] = _fluxregion.union(a["mass_region"], b["mass_region"])
        for _, o in parts:
            out["prior_components"][o["prior"]]["mass_region"] = o["mass_region"]
    if all("chi2_censored_min" in o for _, o in parts):
        best = min((a, b), key=lambda o: o["chi2_censored_min"])
        out["chi2_censored_prior"] = best["prior"]
        for key in ("chi2_censored_min", "chi2_censored_p_bound"):
            out[key] = best[key]
            for _, o in parts:
                out["prior_components"][o["prior"]][key] = o[key]
        for o in [out, *out["prior_components"].values()]:
            o["chi2_censored_delta"] = o["chi2_censored_min"] - o["chi2_min"]
    # Retain the most severe material warning of each type, preferring the
    # dominant mode on ties. Do not mutate either individual fit.
    by_code = {}
    rank = {"note": 0, "check": 1, "bad": 2}
    for p, o in parts:
        for f in o["flags"]:
            code = f["code"]
            if code == "optical_prior":
                continue
            level = f["level"]
            if level == "bad" and p < MIXTURE_GRADE_FRACTION:
                level = "check"
            if code not in by_code or rank[level] > rank[by_code[code]["level"]]:
                by_code[code] = dict(f, prior=o["prior"], level=level)
    out["flags"] = list(by_code.values())
    out["flags"].append(_flag("optical_prior", f"{1 - share:.1%} weight on the optical prior "
                              f"(log M {b['logm_p50']:.2f}) and {share:.1%} on the flat prior ({a['logm_p50']:.2f})", "note"))
    if all("p_young_light" in o for _, o in parts):
        out["p_young_light"] = float(sum(p * o["p_young_light"] for p, o in parts))
    _grade_mixture(out, parts, "prior", "prior")


def _between_priors(share, phot, z_hel, z_cmb, return_draws, n_draws, kw, mass_norm_logsd=0., thresholds=(), integrated=None):
    """fit() with share of its draws from prior='flat' and the others from 'optical'.  The rest of the dict is that of the prior with the larger share."""
    t0 = time.time()
    methods = ("draws", "draws") if integrated is None else (_massgrid.Grid(), _massgrid.Grid())
    cuts = thresholds if kw.get("amplitude_bounds") is not None else ()
    two = [fit(phot, z_hel, z_cmb, prior=p, return_draws=True, n_draws=n_draws, threshold_method=m, thresholds=cuts, **kw)
           for p, m in zip(("flat", "optical"), methods)]
    components = [item[0] if isinstance(item, tuple) else item for item in two]
    diagnostic = {}
    if kw.get("amplitude_bounds") is not None:
        diagnostic["amplitude_check"] = dict(status="separate_grids", flat=components[0]["amplitude_check"],
                                              optical=components[1]["amplitude_check"])
    for r in two:
        if not isinstance(r, tuple):                       # no usable model
            if "mass_region" in r:
                diagnostic["mass_region"] = _fluxregion.union(*(item["mass_region"] for item in components))
            return dict(r, **diagnostic)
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
    out.update(prior="mixed", family="mixed", flat_share=share, logm_p50_flat=a["logm_p50"], logm_p50_optical=b["logm_p50"],
               log_evidence=float(np.logaddexp(np.log(share) + a["log_evidence"], np.log(1 - share) + b["log_evidence"])),
               p_passive=share * a["p_passive"] + (1 - share) * b["p_passive"])
    out.update(diagnostic)
    _prior_diagnostics(out, a, b, share)
    _mix_limit_predictions(out, [(share, a), (1. - share, b)])
    if out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX and out["grade_logm"] == "ok":
        out["grade"]["logm"] = out["grade_logm"] = "weak"
    out["seconds"] = round(time.time() - t0, 3)
    if integrated is not None:
        integrated.include(methods[0], share)
        integrated.include(methods[1], 1. - share)
    return _normalised_result(out, D, mass_norm_logsd, kw["seed"], return_draws, thresholds, integrated)


def _distance_for_fit(phot, z_hel, z_cmb, dl_mpc):
    """Return the internal distance redshift and public provenance. A measured distance is not a measured z_cmb."""
    if dl_mpc is not None:
        from .bigphot import z_cmb_for_distance
        if z_cmb is not None:
            raise ValueError("give a luminosity distance dl_mpc or z_cmb, not both")
        d = float(dl_mpc)
        if not np.isfinite(d) or d <= 0:
            raise ValueError("dl_mpc must be finite and positive")
        z = z_cmb_for_distance(d, z_hel) if Z_MIN < z_hel < Z_MAX else np.nan
        return z, dict(dl_mpc=d, z_cmb=np.nan, z_cmb_equiv=z, distance_method="supplied_dl")
    z, known = _z_cmb(phot, z_hel, z_cmb)
    z = floats(z).item()
    d = float(sky.COSMO.luminosity_mpc(z, z_hel))
    method = ("supplied_z_cmb" if z_cmb is not None else "cmb_from_position") if known else "heliocentric_fallback"
    return z, dict(dl_mpc=d if d > 0 else np.nan, z_cmb=z if known else np.nan, distance_method=method)


def _colour_channels(table, names, limits, enabled=True):
    """Map a transferred flux to its anchor, denominator and known calibration factor.

    A held-out transferred band is predicted in the same units as its measurement. This uses
    filter and extinction metadata only. No measured flux enters the model transformation.
    """
    channels = list(names)
    transfer = {}
    if "source" not in table and "flags" not in table:
        return channels, transfer
    for row, meta in _transfers(table).items():
        b = table.band.iloc[row]
        if b not in names or table.status.iloc[row] != "ok":
            continue
        a, r = _transfer_anchor(table, row, meta), meta.get("colour_denominator")
        if not enabled:
            if b.startswith("sdss_") and not a.endswith("_r"):
                raise ValueError(f"{b} uses a {a} anchor with an SDSS r denominator. "
                                 "Use hostsed.fit with colour_response=True for cross-band transfers")
            continue
        factor = _num(meta, "transfer_factor")
        if not (np.isfinite(factor) and factor > 0 and r == "sdss_r" and a in BANDS and b.startswith("sdss_")):
            raise ValueError(f"{b} lacks the SDSS colour response metadata, reassemble the photometry")
        if b in limits or b in (a, r) or names.index(b) in transfer:
            raise ValueError(f"ambiguous SDSS colour transfer for {b}")
        for key in (a, r):
            if key not in channels:
                channels.append(key)
        transfer[names.index(b)] = (channels.index(a), channels.index(r), factor)
    if any(a in transfer or r in transfer for a, r, _ in transfer.values()):
        raise ValueError("a colour transfer cannot depend on another transferred flux")
    return channels, transfer


def _response_fluxes(native, transfer):
    """Apply the same colour transfer to a composite spectrum as to the observed galaxy."""
    flux = native.copy()
    for j, (a, r, factor) in transfer.items():
        anchor, denom = native[..., a], native[..., r]
        with np.errstate(invalid="ignore", divide="ignore"):
            flux[..., j] *= np.where((denom > 0) & (anchor > 0), factor * anchor / denom, np.nan)
    return flux


def _response_normal_equations(M, B, transfer, white, fw):
    """Nonlinear ratios must follow the sum over ages. Accumulate the GLS terms in small blocks."""
    n_band = B.shape[-1]
    n_model = B.shape[0] * B.shape[1]
    spectra = np.moveaxis(B, 2, 0).reshape(M.shape[1], -1)
    FF = np.empty((len(M), n_model))
    Ff = np.empty_like(FF)
    for start in range(0, len(M), 128):
        part = slice(start, start + 128)
        native = (M[part] @ spectra).reshape(-1, n_model, n_band)
        F = _response_fluxes(native, transfer)[..., :len(fw)] @ white.T
        FF[part] = np.einsum("ijk,ijk->ij", F, F)
        Ff[part] = F @ fw
    return FF, Ff


def fit(phot, z_hel, z_cmb=None, *, family="continuity", dust="auto", bands=None, predict_bands=(), spec=None, n_sigma_limit=3.0, n_draws=2000, seed=0,
        return_draws=False, g=None, n_sfh=3000, ir="auto", indices=None, index_cov=None, sigma_kms=None, sigma_kms_err=None, balmer="corrected", systematics=True, checks=None,
        ml_check=True, z_prior_logm=None, prior="auto", gas="sdss", dl_mpc=None, colour_response=False, mass_norm_logsd=0., thresholds=(), grid_limits=False,
        threshold_method="draws", grid_quantiles=(), flux_confidence=None, amplitude_bounds=None, flux_cov=None, predictive_grid=False,
        aperture_review=False):
    """Fast Bayesian grid fit (no heavy dependency).  phot: Photometry, or a table with band, flux, err_total, status
    ('ok' / 'limit'), limit (for non-detections), fit. Use one row per band. Rows outside the stellar wavelength grid
    are skipped and flagged. predict_bands: extra stellar bands to predict in model_flux_best and in flux_<band> draws.
    Their measurements are held out, including from the automatic infrared term and transferred colours.
    predictive_grid=True evaluates flux_prediction for measured held-out bands. For multiple measured
    holdouts, flux_prediction_joint adds conditional_noise_cov and predictive_cov (squared microJy)
    in the listed band order. The individual tails are marginal and need not be independent.
    It compares each measurement to the conditional distribution after fitting. Use only at fixed input
    covariance, which can itself depend on the measured fluxes. This comparison does not change the fit.
    With a unique valid limit row for a predicted band, p_nondetection gives the probability
    of a future independent flux measurement below its threshold, integrated over the final
    weights and the conditional amplitude distribution. This raw model diagnostic may be
    present on rejected fits. check_limits excludes failed and censored refits.
    With colour_response=True, forward-model SDSS model colours tied to a Tractor total. For a
    transferred band, model_flux_best and flux_<band> include the ratio of the anchor and SDSS r
    responses and their foreground and zero-point factors. A non-r anchor requires this option.
    model_flux_native and native_flux_<band>
    give the underlying untransferred fluxes, including the synthetic anchor and denominator.
    mass_norm_logsd is an additional independent uncertainty in the common luminosity scale (dex).
    After fitting, each draw receives one Gaussian log_norm_shift for logm, logm_formed, log_sfr and
    log_ldust. This broadens the inferred quantities at fixed photometry. It does not change colours,
    priors, model fluxes, redshift or distance. Avoid duplicating errors already in the likelihood.
    Keep the flags and statistical errors of assembled photometry. flux_cov and flux_cov_order in the result
    give the measurement covariance of fitted fluxes (microJy squared), excluding upper limits.
    Optionally supply flux_cov, the complete positive definite measurement covariance as a DataFrame indexed
    and columned by band name, with diagonal err_total squared. This replaces the automatic covariance, so
    include any shared colour errors and band floors exactly once. A superset of the measured bands is accepted.
    Omitted bands are marginalized. Limits and the separate dust likelihood remain independent. Returns a dict:
    <key>_p16/p50/p84 (and _p2.5/_p97.5) for OUT_KEYS (statistical only),
    chi2_min, chi2_p, n_bands, z_hel, rest_blue_um and rest_red_um (rest wavelengths, micron, of the bluest and the reddest band with a flux above
    SEEN_SNR times its error; same_footing() compares them over a sample), snr (signal-to-noise ratio of all bands together, floors included; below FAINT_SNR flag 'faint': the
    mass is an upper limit), faint_share (combined component weight below FAINT_SNR), limit_only
    (report only upper bounds for mass and SFR at faint_share >= 0.025. All raw medians and
    threshold probabilities then serve only as diagnostics), ess (effective number of grid models. Below ESS_MIN the posterior is widened to ESS_MIN if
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
    p_passive and p_young_light use final grid weights before random resampling.
    The latter gives P(log sSFR > young_light_limit(log M, z_hel)) conditional on
    a given redshift and nominal flux scale. Each prior component sets its young-light
    systematic if this fraction exceeds half. Mixed probabilities retain the actual
    component weights. This criterion does not measure the fraction of light from young stars.
    thresholds=(10.,) adds p_logm_above[10.] from the statistical draws, including
    mass_norm_logsd. With systematics enabled, p_logm_above_sys also integrates
    logm_sys as independent Gaussian scatter, a sensitivity check only. There is no
    empirical outlier tail. Check grade_logm and limit_only before use.
    threshold_method="draws" (default) uses the finite posterior draws.
    "grid" integrates over the final model weights and the sampler's conditional
    amplitude, including its point mass at the mode for nonpositive draws.
    It leaves the draws alone. The systematic term can still depend on the seed.
    grid_quantiles=(.16, .5, .84) adds logm_grid_quantiles for usable, uncensored
    masses. Supply distinct probabilities in [1e-8, 1-1e-8]. These statistical
    quantiles include mass_norm_logsd. A numerically ambiguous quantile is None
    with bounds in logm_grid_ambiguous. Sampled percentiles and grades are unchanged.

    Likelihood: Gaussian in flux with err_total. A 'limit' row adds log Phi((n_sigma_limit x limit - model) / limit).
    Limits need independent native depths. Keep a transferred colour as a signed measurement
    together with its measured anchor. A limit for either makes this ratio construction invalid.
    chi2_min and chi2_p still use signed flux measurements alone. With fitted limits, chi2_censored_min
    minimizes the joint discrepancy over the entire template grid, nonnegative amplitude and any
    unreported flux below its threshold. chi2_censored_p_bound is a conservative Gaussian tail
    bound for the complete experiment. Treating the reported covariance and independent limit
    errors as known, values below CHI2_BAD reject the fit. This check excludes the separate
    infrared term and spectral indices. chi2_censored_delta is the increase relative to
    chi2_min after re-optimization. limit_excess_best reports positive excesses of the
    posterior mode above the quoted thresholds, in units of the one-sigma limits.
    The amplitude integral uses a Gaussian approximation about the positive best-fit mass, with the log-flat prior and
    flux limits evaluated at that mass. Weak detections can invalidate this approximation. Grid = GridSpec (the prior).
    amplitude_bounds=(lo, hi) adds amplitude_check, a separate integration over this finite range of log10 living
    masses. It uses uniform shape weights on each fixed stellar grid, separately for mixed grids. Compare the
    "measured" and "joint" results without and with limits, under the "log" and "linear" mass priors. Includes
    mean_logm, sd_logm and p_above at thresholds. Excludes the separate IR, index and demographic terms, distance
    and normalization uncertainty, systematics and effective-count correction. Results only diagnose sensitivity.
    This can be much slower on dense grids. The fit and its quality grades remain unchanged.
    family: 'continuity' (Bagpipes' continuity prior, 3,000 drawn histories, the default) or 'delayed' (delayed-tau grid).
    dust: 'calzetti' (Bagpipes' curve), 'kc13' (UV slope free, attenuation_curve; 5 times slower) or 'auto' = kc13 when the galaxy is seen in
    the ultraviolet, else calzetti: a GALEX band is detected (the optional detected column, else a positive GALEX catalogue
    flux), or another band below rest REST_UV_UM has a flux above SEEN_SNR times its error (LSST u above z 0.24, g above 0.6).
    GCAT FUV is forced at the NUV position. Without an explicit detection flag, require SEEN_SNR in FUV as well.
    Signed forced fluxes with status 'ok' enter the likelihood even for detected=False. Overrides spec.dust.
    ir: 'auto' (default; energy balance: each model's absorbed starlight against the dust luminosity from W4 or W3,
    ir_luminosity: two-sided where measured, a ceiling where old stars or an AGN could make the mid-infrared, off for
    W1 - W2 > 0.8), 'wise_w3' or 'wise_w4' (use that band if usable), 'off', or
    dict(log_lir=..., err=..., mode='measured' | 'upper') for your own L_TIR (Lsun).
    indices: dict name -> (value, err) of Dn4000, HdA, HgA, Hb, MgFe ([MgFe]') measured on a spectrum (spectral_indices, or
    MPA-JHU galSpecIndx *_sub), multiplied in as Gaussians with INDEX_FLOOR added; the model indices come from the same SSPs
    at native resolution (IndexGrid), Dn4000 reddened by the model's dust.  sigma_kms: the stellar velocity dispersion (None:
    150 +- 75 km/s, one linearised Gaussian uncertainty shared by all indices).  balmer: 'corrected' (Balmer indices have
    the emission removed) or 'drop'. A negative or infinite dispersion is flagged and treated as unknown.
    For a measured dispersion on the library grid, sigma_kms_err in km/s gives an independent
    Gaussian uncertainty. The likelihood is integrated over dispersion conditional on the
    grid range. index_sigma_support gives its covered fraction. index_loglike_best records
    the mixture likelihood (in log units relative to the common measurement normalization).
    index_cov_best and index_chi2_best use its predictive moments at the best template.
    index_cov is an optional DataFrame labelled on both axes by all supplied indices, before
    dropping Balmer lines. Supply measurement covariance with the quoted errors squared
    on its diagonal. Model floors and the common uncertainty in velocity dispersion are
    added here. index_cov_best follows index_cov_order and includes both. index_pull_best
    is marginal for each index. index_chi2_best uses the joint covariance.
    The spectrum must see the same light as the photometry: for a fibre spectrum fit fibre_photometry(); the age then
    describes the fibre (the centre), not the galaxy.  z_prior_logm: the mass the Gallazzi+05 metallicity prior is read at
    (default the fitted mass; give the galaxy's total mass for a fibre fit, since the relation is one of whole galaxies).
    prior: 'auto' (default), 'flat', 'optical' or 'population'.
    'auto': 'flat' where red light sees the galaxy, 'optical' where none does, and draws of both in between (prior 'mixed' in the result; flat_share holds
    the share of 'flat', _red_light() sets it).  'flat' alone: bands beyond rest 0.65 micron (0.6 from z 1.6 on) with a signal-to-noise ratio of 15 together.
    A mixture reports prior_components, prior_bad and prior_weak by quantity. A share of 2.5% or more
    from a bad fit makes the quantity bad. The same fraction in weak or bad fits caps it at weak.
    chi2_prior identifies the component giving chi2_min and chi2_p. model_prior identifies the
    dominant component supplying the posterior mode and its residual diagnostics.
    chi2_censored_prior identifies the component giving the minimum joint discrepancy.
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
    aperture_review=True is a diagnostic only. For a normally disqualifying r aperture difference with both
    min(S/N) and the absolute flux difference in sigma at most 3, mark aperture_review and cap grades at weak.
    Other vetoes still apply. Inspect the images before considering use. The default retains the veto.
    gas: how strong the light of the ionised gas is (lines and continuum below 10 Myr).  'sdss' (default) = Bagpipes' Cloudy light
    times GAS_SDSS, the strength real spectra show; 'cloudy' = as Bagpipes adds it, 1.5 to 5 times too strong in star-forming
    galaxies (Lyman alpha more); 'off' = stars only; or a dict of factors (gas_scale), for a galaxy whose lines you have measured.  ew_ha_nii_p50 is
    the equivalent width of H-alpha + [N II] (rest, A) of the model: compare it with a spectrum of the same light.  Ignored with g.
    z_cmb: None takes z_hel moved to the CMB frame at the Photometry's position; a bare table has none, so the distance is then
    the one at z_hel (flag 'z_cmb_not_given'). Alternatively give a luminosity distance dl_mpc in Mpc, keeping
    the observed z_hel for the spectrum, including a nearby blueshift above -0.005. Use bigphot.fit to propagate
    its error. Outputs include dl_mpc, distance_method and z_cmb (nan for a direct distance or a fallback).
    At fixed wavelength redshift a change of distance alone rescales mass by D_L squared. A full refit can
    also change the prior and infrared weights. Rows without a finite flux and a positive error or limit are left out (flag
    'dropped_nonfinite').  W3 and W4 cannot be fitted as starlight (ValueError): they enter through ir.
    At z_hel <= 0.10 a fit including W1 and W2 with fewer than two other bands above SEEN_SNR has grade_logm at best
    'weak' (sparse_wise). The fluxes and posterior are unchanged.
    flux_confidence=.95 adds mass_region, an outer envelope of living log masses
    compatible with the measured stellar fluxes and fitted limits. Invert a full
    Gaussian ellipsoid at this confidence over all templates and nonnegative scales.
    Fixed distance, template grid and coverage, known noise. No independent dust
    luminosity or spectral indices. A diagnostic on any grade, never a posterior
    interval or an override of a bad grade. See docs/local-hosts.md for statuses.
    With grid_limits=True, or automatically for a low combined signal, logm_grid_upper
    and log_sfr_grid_upper give a conservative one-sided 97.5% Gaussian bound at fixed
    distance. This maximum over the whole template grid uses only signed fluxes and
    their covariance. It assumes a true template in the grid and exact Gaussian errors.
    No uncertainty in distance, common normalization or stellar models is included.
    A zero or undefined bound is omitted. Used as a diagnostic only, including on fits
    with no positive amplitude. A bad grade still excludes the result. When
    norm_unresolved is true (at least 2.5% weight at a mode below unit S/N), the
    raw posterior percentiles are unreliable even as upper limits.
    Ages: without indices a ranking (AGE_NOTE); log_age_lw_p16w / _p84w are the 68 % interval widened by AGE_WIDEN.
    """
    t0 = time.time()
    if amplitude_bounds is not None:
        amplitude_bounds = _amplitude.check(amplitude_bounds)
    if flux_confidence is not None:
        flux_confidence = _fluxregion.check(flux_confidence)
    if not isinstance(predictive_grid, (bool, np.bool_)):
        raise ValueError("predictive_grid must be boolean")
    if not isinstance(grid_limits, (bool, np.bool_)):
        raise ValueError("grid_limits must be boolean")
    g, spec = g or grid(gas=gas), spec or GridSpec()
    if dust not in ("auto", "calzetti", "kc13") or spec.dust not in ("calzetti", "kc13"):
        raise ValueError("dust: 'auto', 'calzetti' or 'kc13'")
    if spec.z_prior not in ("gallazzi05", "flat"):
        raise ValueError("z_prior: 'gallazzi05' or 'flat'")
    if prior not in ("flat", "population", "optical", "auto"):
        raise ValueError("prior: 'flat', 'population', 'optical' or 'auto'")
    if balmer not in ("corrected", "drop"):
        raise ValueError("balmer: 'corrected' or 'drop'")
    index_cov = _index_measurement_cov(indices, index_cov)
    if not isinstance(colour_response, (bool, np.bool_)):
        raise ValueError("colour_response: True or False")
    if not isinstance(aperture_review, (bool, np.bool_)):
        raise ValueError("aperture_review: True or False")
    thresholds = _thresholds(thresholds)
    integrated = _massgrid.request(threshold_method, thresholds, grid_quantiles)
    mass_norm_logsd = floats(mass_norm_logsd).item()
    if not 0 <= mass_norm_logsd < np.inf:
        raise ValueError("mass_norm_logsd must be finite and nonnegative")
    bands = _band_names(bands)
    T = _fit_table(phot, bands)
    if not isinstance(phot, Photometry):
        phot = T
    original = T
    if checks is None and isinstance(phot, Photometry):
        checks = phot.checks
    predict_bands = [predict_bands] if isinstance(predict_bands, str) else list(dict.fromkeys(predict_bands))
    if predict_bands and T.band.duplicated().any():
        # A held measurement can supply response, covariance or limit
        # metadata even though its flux is absent from the likelihood.
        _selected(T, predict_bands)
    T, checks = _withhold(T, predict_bands, checks)
    use = _selected(T, bands)
    z_hel = floats(z_hel).item()
    input_z_cmb = z_cmb
    z_cmb, distance = _distance_for_fit(phot, z_hel, input_z_cmb, dl_mpc)
    z_ok = ((Z_MIN if dl_mpc is not None else 0.) < z_hel < Z_MAX and np.isfinite(z_cmb) and z_cmb > 0
            and np.isfinite(distance["dl_mpc"]) and distance["dl_mpc"] > 0)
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
    supplied = None if flux_cov is None else _supplied_covariance(original, det, flux_cov)
    out = {"z_hel": z_hel, **distance, "stellar_grid": getattr(g, "sampling", "custom"),
           "n_bands": int(len(det)), "n_limits": int(len(lim)), "bands": ",".join(use.band), "flags": flags,
           "grade": {k: "bad" for k in GRADE_KEYS}, **{"grade_" + k: "bad" for k in GRADE_KEYS}}
    if flux_confidence is not None:
        out["mass_region"] = _fluxregion.unavailable(flux_confidence, len(use))
    if amplitude_bounds is not None:
        out["amplitude_check"] = dict(status="unavailable", bounds=list(amplitude_bounds))
    if "aperture" in use:
        out["aperture"] = ",".join(sorted(set(use.aperture.astype("string").fillna("unknown"))))
    if len(det) < 3 or not z_ok:
        flags.append(_flag("too_few_bands" if len(det) < 3 else "no_redshift", f"{len(det)} measured bands (3 needed)" if len(det) < 3 else
                           "need an observed wavelength redshift and a positive distance inside the cosmology grid", "bad"))
        return out
    if distance["distance_method"] == "heliocentric_fallback":
        flags.append(_flag("z_cmb_not_given", f"distance taken at the heliocentric redshift (no z_cmb, no position): log M and log SFR can be off by about "
                           f"{2 * np.log10(1 + frames.V_SUN / sky.C_KMS / z_hel):.2f} dex", "note"))
    names = list(det.band) + list(lim.band) + predict_bands
    if len(lim):
        _check_independent_limits(use)
    channels, transfer = _colour_channels(original, names, set(lim.band), enabled=colour_response)
    out["colour_response"] = bool(transfer)
    seen = det.flux.to_numpy(float) > SEEN_SNR * det.err_total.to_numpy(float)
    if "detected" in det:
        detected = det.detected.isin([True, "True", "true", "1"]).to_numpy(bool)
    else:
        detected = det.flux.to_numpy(float) > 0
        if "source" in det:
            forced = det.band.eq("galex_fuv") & det.source.isin(["GALEX_GCAT_GASC", "GALEX_GCAT_GMSC"])
            detected = np.where(forced.to_numpy(bool), seen, detected)
    galex = det.band.str.startswith("galex").to_numpy(bool)
    has_uv = bool((galex & detected).any())
    rest = np.array([BANDS[b].lam_um for b in det.band]) / (1 + z_hel)
    out["rest_blue_um"], out["rest_red_um"] = (float(rest[seen].min()), float(rest[seen].max())) if seen.any() else (np.nan, np.nan)
    if prior == "auto":
        share = _red_light(rest, det.flux.to_numpy(float) / det.err_total.to_numpy(float), z_hel) if family == "continuity" else 1.0
        if 0 < share < 1:
            return _between_priors(share, phot, z_hel, input_z_cmb, return_draws, n_draws, dict(dl_mpc=dl_mpc, colour_response=colour_response, grid_limits=grid_limits,
                amplitude_bounds=amplitude_bounds, flux_confidence=flux_confidence, flux_cov=flux_cov, predictive_grid=predictive_grid, family=family, dust=dust, bands=bands, predict_bands=predict_bands,
                spec=spec, n_sigma_limit=n_sigma_limit, seed=seed, g=g, n_sfh=n_sfh, ir=ir,
                indices=indices, index_cov=index_cov, sigma_kms=sigma_kms, sigma_kms_err=sigma_kms_err, balmer=balmer, systematics=systematics, checks=checks, ml_check=ml_check,
                aperture_review=aperture_review, z_prior_logm=z_prior_logm),
                mass_norm_logsd=mass_norm_logsd, thresholds=thresholds, integrated=integrated)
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
    if supplied is not None:
        C = supplied.to_numpy()
        out["flux_cov_source"] = "supplied"
    out.update(flux_cov_order=det.band.tolist(), flux_cov=C.tolist())
    whiten = None
    if np.any(np.triu(C, 1)):
        try:
            L = np.linalg.cholesky(C / s[:, None] / s[None, :])
        except np.linalg.LinAlgError as e:
            raise ValueError("flux_cov must be positive definite" if supplied is not None else
                             "flux covariance must be positive definite") from e
        whiten = np.linalg.solve(L, np.diag(1. / s))
        fw = whiten @ f
    sl = lim.limit.to_numpy(float) if len(lim) else np.empty(0)
    W = g.band_matrix(channels, z_hel) * (g.lam ** 2 / C_AA)[:, None]
    dl = distance["dl_mpc"] * MPC_CM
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
    av_by_mass = spec.av_scale == "mass"
    log_av = None
    if spec.av_scale is not None and not av_by_mass:
        log_av = _log_av_prior(av, np.arange(len(dust)), float(spec.av_scale))
    # infrared: dust luminosity
    if ir in (None, False, "off"):
        iri = dict(mode="off", reason="ir='off'")
    elif isinstance(ir, dict):
        iri = dict(mode=ir.get("mode", "measured"), log_lir=float(ir["log_lir"]), err=float(ir["err"]), band="given", reason="given")
        if iri["mode"] not in ("measured", "upper") or not (np.isfinite(iri["log_lir"]) and np.isfinite(iri["err"]) and iri["err"] > 0):
            raise ValueError("ir: mode 'measured' or 'upper', finite log_lir and positive finite err in dex")
    elif ir == "auto" or (isinstance(ir, str) and ir in CLUVER17):
        iri = ir_luminosity(T, z_hel, z_cmb, band=None if ir == "auto" else ir)
    else:
        raise ValueError("ir: 'auto', 'wise_w3', 'wise_w4', 'off' or dict(log_lir=, err=, mode=)")
    out.update(ir_mode=iri["mode"], ir_band=iri.get("band", ""), log_lir_obs=iri.get("log_lir", np.nan), log_lir_err=iri.get("err", np.nan),
               w1_w2_vega=iri.get("w1_w2_vega", np.nan))
    if iri["mode"] == "off" and "AGN" in iri.get("reason", ""):
        flags.append(_flag("ir_off_agn", iri["reason"], "check"))
    use_ir = iri["mode"] in ("measured", "upper")
    # spectral indices
    idx = _index_terms(indices, balmer, flags)
    if idx:
        from ._indexfit import IndexLikelihood
        IG, index_options = index_grid(), {}
        index_fit = IndexLikelihood(idx, index_cov, INDEX_FLOOR, IG, sigma_kms, sigma_kms_err, flags)
        if extra_screen is not None:
            @lru_cache(maxsize=32)
            def relative(wave):
                return np.array([10. ** (-.4 * x * (spec.eta - 1.) * np.interp(wave, g.lam, curves[d])) for x, d in dust])

            index_options = dict(young=g.young, relative=relative)
        kd = np.array([[np.interp(w0, g.lam, curves[d]) for w0 in (3900.0, 4050.0)] for _, d in dust])
        dnfac = 10 ** (-0.4 * np.array([x for x, _ in dust]) * (kd[:, 1] - kd[:, 0]))      # [n_dust]: reddening raises Dn4000

        def index_model(i_s, j, i_a):
            """One composite index prediction per dispersion shared by all requested indices."""
            used, at = (slice(None), i_s) if len(i_s) > len(M) else np.unique(i_s, return_inverse=True)
            histories = M[used]
            for sg in index_fit.nodes:
                c = IG.composite(histories, spec.logz[j], sg, **index_options)
                yield np.stack([(c[k][at] if c[k].ndim == 1 else c[k][at, i_a]) * (dnfac[i_a] if k == "Dn4000" else 1.)
                                for k in index_fit.names])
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
    if any(j < nd for j in transfer):
        FF, Ff = _response_normal_equations(M, B, transfer, white, fw)
    else:
        Bw = np.moveaxis(B[..., :nd] @ white.T, 2, 0).reshape(M.shape[1], -1, nd)               # [n_age, n_z x n_dust, n_band]
        FF, Ff = np.zeros((len(M), Bw.shape[1])), M @ (Bw @ fw)                                 # [n_sfh, n_z x n_dust]
        for lo in range(0, len(M), 128):                                                        # in blocks that fit into the processor's cache
            for j in range(nd):
                FF[lo:lo + 128] += (M[lo:lo + 128] @ Bw[..., j]) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where((FF > 0) & (Ff > 0), Ff * Ff / FF, 0.0)
    chi2_none, top = float(fw @ fw), float(gain.max())
    if grid_limits or top < FAINT_SNR ** 2:
        out.update(_grid_limits(FF, Ff, live, sfr_frac))
    F_lim = []
    if top > 0. or flux_confidence is not None or amplitude_bounds is not None:
        F_lim = [(M @ B[..., j].reshape(-1, M.shape[1]).T).ravel() for j in range(nd, len(use))]
    if amplitude_bounds is not None:
        out["amplitude_check"] = _amplitude.integrate(FF, Ff, chi2_none, live, F_lim, sl, n_sigma_limit,
                                                       amplitude_bounds, thresholds)
    if flux_confidence is not None:
        out["mass_region"] = _fluxregion.bounds(FF, Ff, chi2_none, live, F_lim, sl, n_sigma_limit, nd, flux_confidence)
    if not top > 0:
        out["error"] = "no model with a positive amplitude"
        flags.append(_flag("no_model", "no model has a positive amplitude: the fluxes are not a galaxy's", "bad"))
        return out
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
            lw += logz_prior(logz[i_z], logm)
        if av_by_mass:
            lw += _log_av_prior(av, i_a, mean_av(logm))
        elif log_av is not None:
            lw += log_av[i_a]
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
            here = np.flatnonzero(i_z == j)
            lw[here] += index_fit.loglike(index_model(i_s[here], j, i_a[here]))
        return np.where(np.isfinite(lw), lw, -np.inf)

    # Most models miss the fluxes by far.  Their weights are bounded from above by the chi2 and the largest value of every other term; where all of
    # them together cannot reach 1e-9 of the total they are left out.
    most = log_z.max() + (0.0 if log_av is None else log_av.max())
    if av_by_mass:
        most += np.log(len(av))                   # normalized to unit mean over these nodes
    if by_mass:
        most -= np.log(.1)                        # Gaussian log-density with sigma >= .1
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
    for band in predict_bands:
        held = original[original.band.eq(band) & original.status.isin(["ok", "limit"])]
        if predictive_grid and len(held) == 1 and held.status.eq("ok").all() and _usable(held)[0]:
            chunks = _prediction_chunks(names.index(band), w, kept, FF, Ff, M, B, parts, transfer)
            out.setdefault("flux_prediction", {})[band] = _predictive_details(
                original, band, out, None, flux_cov, chunks=chunks)
        if len(held) == 1 and held.status.eq("limit").all() and _usable(held)[0]:
            _check_independent_limits(held)
            sigma = _num(held.iloc[0], "limit")
            out.setdefault("p_nondetection", {})[band] = _held_limit_probability(
                names.index(band), sigma, n_sigma_limit, w, kept, FF, Ff, M, B, parts)
    measured = list(out.get("flux_prediction", {}))
    if len(measured) > 1:
        columns = [names.index(b) for b in measured]
        chunks = _prediction_chunks(columns, w, kept, FF, Ff, M, B, parts, transfer)
        out["flux_prediction_joint"] = _joint_prediction(original, measured, out, flux_cov, chunks)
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
        if transfer:
            for j, b in enumerate(channels):
                D["native_flux_" + b] = ds * Fk[:, j]
            Fk = _response_fluxes(Fk, transfer)
        for j, b in enumerate(names):
            D["flux_" + b] = ds * Fk[:, j]
    D["log_ssfr"] = D.log_sfr - D.logm
    out.update(_summ(D, OUT_KEYS + (("dust_delta",) if spec.dust == "kc13" else ()) + (("log_ldust",) if use_ir else ()) + ("ew_ha_nii",)))
    best = kept[[np.argmax(lw)]]
    i_s, i_z, i_a = parts(best)
    out["snr"] = float(np.sqrt(gain.ravel()[best[0]]))
    if out["snr"] < FAINT_SNR and top >= FAINT_SNR ** 2 and not grid_limits:
        out.update(_grid_limits(FF, Ff, live, sfr_frac))
    model = Ff.ravel()[best] / FF.ravel()[best] * (M[i_s[0]] @ B[i_z[0], i_a[0]])
    if transfer:
        out["model_flux_native"] = dict(zip(channels, model.tolist()))
        out["colour_factors"] = {names[j]: float(k * model[a] / model[r]) for j, (a, r, k) in transfer.items()}
        model = _response_fluxes(model, transfer)
    out["model_flux_best"] = dict(zip(names, model.tolist()))
    if F_lim:
        bound = _censored_chi2(FF, Ff, chi2_none, F_lim, sl, n_sigma_limit)
        if bound is None:
            flags.append(_flag("limits_unchecked", "Nonfinite template response. Joint upper-limit discrepancy unavailable.", "check"))
        else:
            out["chi2_censored_min"] = max(out["chi2_min"], bound)
            out["limit_excess_best"] = {b: max(0., float(out["model_flux_best"][b] / s - n_sigma_limit))
                                        for b, s in zip(lim.band, sl)}
    if idx:
        out.update(index_fit.diagnostics(index_model(i_s, i_z[0], i_a)))
    lo, md, hi = out["log_age_lw_p16"], out["log_age_lw_p50"], out["log_age_lw_p84"]
    out["log_age_lw_p16w"], out["log_age_lw_p84w"] = md - AGE_WIDEN * (md - lo), md + AGE_WIDEN * (hi - md)
    out["family"], out["dust"], out["prior"], out["gas"] = family, spec.dust, prior, dict(g.gas)
    # Compare widths against the same priors used in the fit, conditional on the fitted median mass.
    with np.errstate(divide="ignore"):
        pss = np.log10(np.clip(sfr_frac[:, None] / 1e8 / live, 1e-30, None))
    out["p_passive"], out["p_young_light"] = _population_probabilities(w, kept, parts, FF, Ff, live, pss, z_hel)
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
        o2 = fit(T, z_hel, z_cmb if dl_mpc is None else None, dl_mpc=dl_mpc, colour_response=colour_response, flux_cov=supplied,
                 family="delayed" if family == "continuity" else "continuity", dust=spec.dust, bands=list(use.band), spec=spec,
                 n_sigma_limit=n_sigma_limit, n_draws=500, seed=seed, g=g, n_sfh=n_sfh, ir=ir, indices=indices, index_cov=index_cov, sigma_kms=sigma_kms, sigma_kms_err=sigma_kms_err,
                 balmer=balmer, systematics=False, checks=checks, ml_check=False, aperture_review=aperture_review,
                 z_prior_logm=z_prior_logm, prior="population" if by_sfr else "flat")
        if "log_age_lw_p50" in o2:
            out["log_age_lw_p50_other_family"] = o2["log_age_lw_p50"]
            out["family_age_dex"] = abs(out["log_age_lw_p50"] - o2["log_age_lw_p50"])
            out["logm_p50_other_family"] = o2["logm_p50"]
            out["family_mass_dex"] = abs(out["logm_p50"] - o2["logm_p50"])
    _assess(out, checks, det, z_hel, z_cmb, has_uv, prior_w, systematics, ml_check, aperture_review=aperture_review)
    out["seconds"] = round(time.time() - t0, 3)
    if integrated is not None:
        integrated.add(w, kept, FF, Ff, live, parts)
    return _normalised_result(out, D, mass_norm_logsd, seed, return_draws, thresholds, integrated)


def pz_from_quantiles(prob, z, step=0.002, *, discrete=False, return_info=False):
    """(redshifts, density) for fit_pz() from the percentiles that a photometric-redshift catalogue lists for one galaxy.

    prob: increasing probabilities; z: the redshifts below which they lie.  At least two, for example for the Rubin DP2 catalogues (columns
    <algorithm>_z_...): pz_from_quantiles([0.025, 0.16, 0.5, 0.84, 0.975], [err95_lower, err68_lower, median, err68_upper, err95_upper]).
    Between them z runs linearly in the Gaussian quantile of prob, and on with the slopes at the ends to 3.5 sigma: two or three
    percentiles of a Gaussian give it back.  A second peak is lost, so take the tabulated p(z) where there is one.
    With discrete=True, return positive redshifts and the probability in each bin, for fit_pz(discrete=True).
    Bins end at the supplied percentiles and span at most step in z and 0.08 in Gaussian quantile.
    This also resolves sharply asymmetric distributions. If all quoted percentiles are positive,
    keep the extrapolated left tail above zero by shortening its slope if necessary. If a quoted
    percentile is nonpositive the result is conditional on positive z.
    With return_info=True a third result, a dict, reports 'nonpositive', the fraction removed
    from the finite reconstructed distribution by this conditioning. The short extrapolation
    for all-positive input removes no probability.
    NOT for the 70, 90 and 95 % intervals of Euclid (phz_70_int ...): they are the smallest intervals, not percentiles; Euclid's phz_pdf is
    a table on z = 0, 0.01 ... 6 that fit_pz() takes as it is."""
    if not isinstance(discrete, (bool, np.bool_)):
        raise ValueError("discrete: True or False")
    if not isinstance(return_info, (bool, np.bool_)):
        raise ValueError("return_info: True or False")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    prob, z = floats(prob), floats(z)
    if prob.ndim != 1 or prob.shape != z.shape or len(z) < 2 or not (np.isfinite(z).all() and ((prob > 0) & (prob < 1)).all()):
        raise ValueError("give at least two probabilities between 0 and 1 with one finite redshift each")
    if not ((np.diff(prob) > 0).all() and (np.diff(z) > 0).all()):
        raise ValueError("probabilities and redshifts must both increase")
    x = ndtri(prob)
    slope = np.diff(z) / np.diff(x)
    lo, hi = min(x[0], -3.5), max(x[-1], 3.5)
    xk = np.unique(np.r_[lo, x, hi])
    zk = np.interp(xk, x, z) + slope[0] * np.minimum(xk - x[0], 0) + slope[-1] * np.maximum(xk - x[-1], 0)
    if z[0] > 0 and zk[0] < 0:
        # Only an extrapolated endpoint is unphysical. Keep all the supplied
        # percentiles fixed instead of renormalising the central distribution.
        zk[0] = 0.
    start = max(zk[0], 0.)
    if not np.isfinite(zk).all() or not zk[-1] > start:
        raise ValueError("the inferred distribution needs support at positive redshift")
    info = ()
    if return_info:
        c0 = ndtr(np.interp(start, zk, xk))
        info = ({"nonpositive": float((c0 - ndtr(lo)) / (ndtr(hi) - ndtr(lo)))},)
    if (zk[-1] - start) / step > 1.e6:
        raise ValueError("step would create over one million bins, use a larger step")
    if discrete:
        # Changing variable to the normal quantile also accounts for the jump in dz/dx
        # at the median of an asymmetric interval. Integrate each bin before grouping.
        use = zk > start
        xs = np.r_[np.interp(start, zk, xk), xk[use]]
        zs = np.r_[start, zk[use]]
        n = np.ceil(np.maximum(np.diff(zs) / step, np.diff(xs) / .08)).astype(int).clip(1)
        xe = np.concatenate([np.linspace(a, b, m, endpoint=False) for a, b, m in zip(xs, xs[1:], n)] + [xs[-1:]])
        ze = np.interp(xe, xs, zs)
        weights = np.diff(ndtr(xe))
        nodes = (ze[1:] + ze[:-1]) * .5
        # Extremely close percentiles can be only one floating point value apart.
        q, take = np.unique(nodes, return_inverse=True)
        w = np.bincount(take, weights)
        good = (q > 0) & (w > 0)
        if good.sum() < 2:
            raise ValueError("percentiles do not resolve a distribution at positive redshift")
        return (q[good], w[good] / w[good].sum(), *info)
    # A narrow spectrum can fit entirely in one default bin. Preserve both tails and the peak.
    step = min(step, (zk[-1] - start) / 32.)
    edges = np.arange(start, zk[-1] + step, step)
    cdf = ndtr(np.interp(edges, zk, xk))
    return (0.5 * (edges[1:] + edges[:-1]), np.diff(cdf) / step, *info)


def _z_cells(x, w, step, low=0.005, distance=None):
    """Group nearby redshifts. Also bound the range of luminosity distance, especially close to zero."""
    if step == 0:
        return np.arange(len(x))
    out, start, held, k = np.zeros(len(x), int), x[0], 0.0, 0
    if distance is not None:
        lo = hi = distance[0]
    for i in range(1, len(x)):
        held += w[i - 1]
        wide = x[i] - start
        tail = max(held, w[i]) < low
        split = wide >= step * (10 if tail else 1)
        if distance is not None:
            d = distance[i]
            # Keep an invalid distance isolated so it cannot erase or shift a valid node.
            split |= not (0 < d < np.inf and 0 < lo <= hi < np.inf)
            lo, hi = min(lo, d), max(hi, d)
            split |= hi > lo * (1.05**10 if tail else 1.05)
        if split:
            start, held, k = x[i], 0.0, k + 1
            if distance is not None:
                lo = hi = d
        out[i] = k
    return out


def _common_pz_ir(phot, table, z, zc, nodes, max_z, options):
    """Choose a comparable IR likelihood when the redshift prior is independent.

    Return a replacement for ir only when the ordinary choices would differ or
    a compressed cell extends past a band's calibrated redshift range.
    """
    ir = options.get("ir", "auto")
    if not len(nodes) or not isinstance(ir, str) or ir not in ("auto", *CLUVER17):
        return None
    if not table.band.isin(CLUVER17).any():
        return None
    predicted = options.get("predict_bands", ())
    t, _ = _withhold(table, [predicted] if isinstance(predicted, str) else predicted)
    preferred, candidates = set(), []
    for k in nodes:
        frame, _ = _distance_for_fit(phot, z[k], zc[k], options.get("dl_mpc"))
        if not (np.isfinite(frame) and frame > 0):
            continue
        info = ir_luminosity(t, z[k], frame, band=None if ir == "auto" else ir)
        preferred.add((info["band"], info["mode"]))
        candidates.append({(c["band"], c["mode"]): c for c in info["candidates"] if max_z <= CLUVER17[c["band"]]["z_max"]})
    if not candidates or preferred == {("", "off")}:
        return None
    common = set.intersection(*(set(c) for c in candidates))
    if len(preferred) == 1 and preferred <= common:
        return None
    if not common:
        return "off"

    def priority(pair):
        # Prefer a detection with the smallest worst error, else the tightest worst ceiling.
        upper = pair[1] == "upper"
        return upper, max(c[pair]["log_lir" if upper else "err"] for c in candidates), pair[0]

    return min(common, key=priority)[0]


def _pz_log_weights(z, pz, discrete):
    """Normalized log probability. Combine a tiny prior with the likelihood before exponentiating."""
    logw = np.full_like(z, -np.inf, dtype=float)
    np.log(pz, out=logw, where=pz > 0.)
    if not discrete:
        # Trapezoid weights. The common factor 1/2 cancels in the normalization.
        span = np.log(np.diff(z))
        logw += np.logaddexp(np.r_[span, -np.inf], np.r_[-np.inf, span])
    logw -= logw.max()
    return logw - np.logaddexp.reduce(logw)


def fit_pz(phot, z, pz, *, same_fluxes, z_cmb=None, n_draws=2000, seed=0, return_draws=False, min_share=None, step=0.01, thresholds=(10.0,), discrete=False,
           threshold_method="draws", grid_quantiles=(), **kw):
    """fit() with an uncertain redshift: one fit per redshift, added up with the weight of each redshift.

    z: increasing heliocentric redshifts. By default pz is a probability DENSITY (any scale) integrated by the trapezoid rule.
    To integrate mass thresholds over the fitted model grids use threshold_method="grid".
    Each successful node is replayed separately at the final common systematic scatter.
    Optional grid_quantiles works as in fit(). It retains the conditional mass grids
    across all fitted nodes during inversion. Memory use grows with their total size.
    With discrete=True supply probability per node, for example pre-integrated bin weights or the probabilities
    of discrete redshift solutions. No bin-width factor is applied then. Take steps no wider than the narrowest
    peak's sigma; about 10 to 30 redshifts are enough.  A catalogue's table can be given as it is, for example Rubin's 301 values
    to z 3 or Euclid's 601 to z 6 (from percentiles: pz_from_quantiles): values closer than step in ln(1 + z) become one fit at their mean redshift
    with their summed weight. Cells span at most 5 % in luminosity distance. Only with same_fluxes=True,
    in tails with less than 0.5 % of the probability both limits expand tenfold in log space. Step 0 uses one fit per value.
    A galaxy with sigma_z = 0.03 (1 + z) and a floor of outliers from z 0 to 3 takes 25 to 30 fits.  z_cmb: the CMB redshifts of the same nodes (default as in fit()).
    same_fluxes: say where p(z) comes from, there is no default.  True: a photometric redshift made with the fluxes given here, so p(z)
    holds their information and is used as it is.  False: p(z) is independent of them (a spectrum, the supernova's light curve, a
    luminosity prior); each redshift is then also weighted by how well the galaxy fits there (log_evidence).
    A band that the models do not cover at some redshift is left out there, and with same_fluxes=False at all redshifts (flag 'outside_grid').
    An independent prior also requires a common W3 or W4 constraint. If necessary, select a band usable at all
    fitted redshifts or leave out the IR term everywhere (flag 'pz_ir_common'). Explicit IR data are kept.
    Cells with less than min_share times the largest input cell weight are skipped. Defaults to 0.001 with
    shared fluxes and 0 with an independent prior. A rare prior solution can dominate after the fit.
    Explicit prior pruning makes the result conditional and at best weak. A probability at z=0 greater
    than min_share (0.001 by default for this boundary check) is rejected. Other keywords go to fit().

    Returns fit()'s dict of the most probable node, with the percentiles of every quantity, their *_tot intervals and p_passive replaced
    by those of the mixture; plus z_p2.5 ... z_p97.5, p_logm_above = {threshold: P(log M > threshold)}, n_z and z_nodes, z_weights.
    The errors of a measured redshift are inside the intervals, the systematic terms are fit()'s at the most probable node.
    p_logm_above integrates every retained node before resampling. If logm_sys is present,
    p_logm_above_sys uses that same modal-node systematic for every node as a sensitivity check.
    pz_bad records the posterior share with bad fits for each quantity. At 2.5 % or more the mixture is
    also graded bad for that quantity. Use its statistics for diagnosis only.
    Quantities that hang on the redshift (mass, distance) stay correlated. Take the draws (columns z, z_cmb,
    dl_mpc) together. For several nodes the scalar z_hel labels the most probable node, z_p50 describes the mixture,
    and scalar z_cmb and dl_mpc are nan. See z_cmb_nodes and dl_mpc_nodes. pz_unfit and pz_pruned refer to
    fractions of the input probability lost to failed fits and pruning, before evidence weighting.

    1,032 SYNTHETIC hosts at z 0.3-1.6, sigma_z 0.03 (1 + z) and 5 % outliers, p(z) on Euclid's grid, prior='flat', truth inside the 68 / 95 % intervals of log M:
    LSST bands: 0.63 / 0.91 with the point redshift taken as exact, 0.67 / 0.96 here (true redshift 0.70 / 0.97); with Euclid's four bands 0.63 / 0.91
    and 0.71 / 0.97.  Percentiles instead of the table: 0.68 / 0.96.  An outlier stays one: half of the outliers with LSST bands are off by more
    than 0.5 dex with either method (0.10 of the same hosts at the true redshift).  What finds them is p(z) from another source, such as the supernova."""
    thresholds = _thresholds(thresholds)
    integrated = _massgrid.request(threshold_method, thresholds, grid_quantiles)
    for name in ("flux_confidence", "amplitude_bounds"):
        if kw.get(name) is not None:
            raise ValueError(f"{name} requires a fixed redshift and distance, use fit at each node")
    z, pz = floats(z), floats(pz)
    if z.ndim != 1 or z.shape != pz.shape or len(z) < 2 or not (np.isfinite(z).all() and (z >= 0).all() and (np.diff(z) > 0).all()):
        raise ValueError("z: at least two non-negative, increasing redshifts, with one density pz each")
    if not (np.isfinite(pz).all() and (pz >= 0).all() and pz.max() > 0):
        raise ValueError("pz must be finite, non-negative and somewhere positive")
    if not isinstance(same_fluxes, (bool, np.bool_)):
        raise ValueError("same_fluxes: True or False")
    if z_cmb is not None and floats(z_cmb).shape != z.shape:
        raise ValueError("z_cmb needs one redshift per node")
    if not np.isfinite(step) or not step >= 0:
        raise ValueError("step must be 0 (every node is one fit) or positive")
    zero_tol = 1.e-3 if min_share is None else min_share
    if min_share is None:
        min_share = 1.e-3 if same_fluxes else 0.
    if not np.isfinite(min_share) or not 0 <= min_share < 1:
        raise ValueError("min_share must be finite and in [0, 1)")
    if not isinstance(discrete, (bool, np.bool_)):
        raise ValueError("discrete: True or False")
    logw = _pz_log_weights(z, pz, discrete)
    zero = z[0] == 0 and pz[0] > 0
    zero_share = float(np.exp(logw[0])) if zero else 0.
    if zero and (zero_tol == 0 or zero_share > zero_tol):
        raise ValueError(f"p(z) has {zero_share:.1%} of its probability at z 0, where no galaxy can be fitted")
    held = (pz > 0) & (z > 0)
    z, logw, zc = z[held], logw[held], None if z_cmb is None else floats(z_cmb)[held]
    if kw.get("dl_mpc") is None:
        dl = sky.COSMO.luminosity_mpc(_z_cmb(phot, z, zc)[0], z)
    else:
        if zc is not None:
            raise ValueError("give a luminosity distance dl_mpc or z_cmb, not both")
        dl = np.full_like(z, float(kw["dl_mpc"]))
    cell = _z_cells(np.log1p(z), np.exp(logw), step, low=.005 if same_fluxes else 0., distance=dl)
    start = np.flatnonzero(np.r_[True, np.diff(cell) > 0])
    cell_min, cell_max = z[start], np.maximum.reduceat(z, start)
    log_cell = np.logaddexp.reduceat(logw, start)
    norm = np.exp(logw - log_cell[cell])
    z = np.bincount(cell, norm * z)
    zc = [None] * len(z) if zc is None else np.bincount(cell, norm * zc)
    valid = np.bincount(cell, np.isfinite(dl) & (dl > 0)) > 0
    w = np.exp(log_cell)
    g = kw.pop("g", None) or grid(gas=kw.get("gas", "sdss"))
    phot = _refit_inputs(phot, kw)
    requested = kw.pop("bands", None)
    T = _fit_table(phot, requested)
    bands = list(_selected(T, requested).band)
    # Each node receives an explicit common list. Retain the original choice
    # of *rows* when that list came from the input table's fit switches.
    phot = Photometry(T, phot.ledger, phot.checks, phot.host) if isinstance(phot, Photometry) else T
    skip = log_cell < log_cell.max() + np.log(min_share) if min_share else np.zeros(len(w), bool)
    nodes = np.flatnonzero(~skip)
    # The quality of the fits is only compared for same_fluxes=False: then every redshift needs the same bands.
    coverage_flags = []
    comparable = nodes[valid[nodes]]
    if not same_fluxes and len(comparable):
        # Both wavelength limits of the template grid move monotonically with (1+z).
        # Check the input support of the retained cells, including both ends of a merged cell.
        lo, hi = cell_min[comparable].min(), cell_max[comparable].max()
        lost = [b for b in bands if b not in CLUVER17 and not (g.covers(b, lo) and g.covers(b, hi))]
        if lost:
            bands = [b for b in bands if b not in lost]
            coverage_flags.append(_flag("outside_grid", f"{', '.join(lost)} left out: incomplete stellar wavelength coverage at some redshift of p(z)", "check"))
        ir_change = _common_pz_ir(phot, T, z, zc, comparable, hi, kw)
        if ir_change:
            kw["ir"] = ir_change
            action = "omitted the IR constraint" if ir_change == "off" else f"used {ir_change}"
            coverage_flags.append(_flag("pz_ir_common", f"IR coverage or preferred band varies with redshift, {action} at all nodes", "check"))
    fits = {}
    for k in nodes:
        r = fit(phot, z[k], zc[k], bands=bands, g=g, return_draws=True, n_draws=n_draws, seed=seed + int(k), **{**kw, "systematics": False})
        if isinstance(r, tuple):
            fits[k] = r
    unfit = float(sum(w[k] for k in nodes if k not in fits))
    pruned = zero_share + float(w[skip].sum())
    partial_prior = not same_fluxes and (zero or skip.any() or len(fits) != len(nodes))
    if not fits:
        for name in ("logm_grid_upper", "log_sfr_grid_upper", "grid_upper_confidence"):
            r.pop(name, None)
        r.update(pz_unfit=unfit, pz_pruned=pruned, pz_discrete=bool(discrete), n_z=0, z_nodes=[], z_weights=[], z_cmb_nodes=[], dl_mpc_nodes=[])
        r["flags"].extend(coverage_flags)
        return r
    lw = np.array([log_cell[k] + (0.0 if same_fluxes else o["log_evidence"]) for k, (o, _) in fits.items()])
    share = np.exp(lw - lw.max())
    share /= share.sum()
    keys = list(fits)
    top = max(zip(share.round(6), [fits[k][0]["log_evidence"] for k in keys], keys))[2]         # of equal weights the better fit
    rng = np.random.default_rng(seed)
    take = rng.multinomial(n_draws, share)
    D = pd.concat([fits[k][1].iloc[rng.choice(n_draws, n, replace=False)].assign(
        z=z[k], z_cmb=fits[k][0]["z_cmb"], dl_mpc=fits[k][0]["dl_mpc"]) for k, n in zip(keys, take) if n], ignore_index=True)
    # fit() at the most probable redshift gives the flags, the grades and the systematic terms
    out = fit(phot, z[top], zc[top], bands=bands, g=g, n_draws=n_draws, seed=seed + int(top), **kw)
    out.update(_summ(D, [c for c in D.columns if f"{c}_p50" in out] + ["z"]))
    for k in GRADE_KEYS:
        if k + "_sys" in out:
            _add_systematic(out, k)
    md = out["log_age_lw_p50"]
    out["log_age_lw_p16w"], out["log_age_lw_p84w"] = md - AGE_WIDEN * (md - out["log_age_lw_p16"]), md + AGE_WIDEN * (out["log_age_lw_p84"] - md)
    for name in ("p_passive", "p_young_light"):
        if all(name in fits[k][0] for k in keys):
            out[name] = float(np.clip(sum(s * fits[k][0][name] for s, k in zip(share, keys)), 0., 1.))
    _mix_limit_predictions(out, [(s, fits[k][0]) for s, k in zip(share, keys)])
    out["p_logm_above"] = {}
    if integrated is None or not integrated.thresholds:
        _mass_probabilities(out, thresholds, [(s, fits[k][1].logm) for s, k in zip(share, keys)])
    if integrated is not None:
        # Thresholds alone only need one grid at a time. Quantiles require
        # the conditional distributions of all retained redshift nodes.
        if integrated.thresholds:
            out["threshold_method"] = "grid"
        for fraction, k in zip(share, keys):
            if fraction <= 0.:
                continue
            node = _massgrid.Grid()
            fit(phot, z[k], zc[k], bands=bands, g=g, n_draws=n_draws, seed=seed + int(k),
                threshold_method=node, **{**kw, "systematics": False})
            if integrated.levels:
                integrated.include(node, float(fraction))
            if not integrated.thresholds:
                continue
            for name, values in node.evaluate(out, thresholds).items():
                dest = out.setdefault(name, {})
                for cut, value in values.items():
                    dest[cut] = dest.get(cut, 0.) + float(fraction) * value
        for name in ("p_logm_above", "p_logm_above_sys"):
            if name in out:
                out[name] = {cut: min(1., p) for cut, p in out[name].items()}
    out.update(n_z=len(keys), z_nodes=z[keys].tolist(), z_weights=share.tolist(), pz_unfit=unfit, pz_pruned=pruned, pz_discrete=bool(discrete),
               z_cmb_nodes=[fits[k][0]["z_cmb"] for k in keys], dl_mpc_nodes=[fits[k][0]["dl_mpc"] for k in keys])
    _grade_mixture(out, [(p, fits[k][0]) for k, p in zip(keys, share)], "pz", "redshift")
    if len(keys) > 1:
        out.update(z_cmb=np.nan, dl_mpc=np.nan, distance_method="redshift_mixture")
        if "z_cmb_equiv" in out:
            out["z_cmb_equiv"] = np.nan
    if partial_prior or unfit > 0 or pruned >= .025:
        out["flags"].append(_flag("pz_incomplete", f"input p(z) outside the fit: {unfit:.3%} unfit, {pruned:.3%} pruned. "
                                  "Results are conditional on the retained nodes", "check"))
        if partial_prior or unfit + pruned >= .025:    # the posterior share of a missing prior mode is unknown
            for key in GRADE_KEYS:
                if out["grade_" + key] == "ok":
                    out["grade"][key] = out["grade_" + key] = "weak"
    if out["logm_p84"] - out["logm_p16"] > WEAK_MASS_DEX and out["grade_logm"] == "ok":
        out["grade"]["logm"] = out["grade_logm"] = "weak"
    out["flags"].extend(coverage_flags)
    if integrated is not None:
        out.update(integrated.quantiles(out))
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
    The coverage count n includes weak masses. Only n_split hosts enter the hard
    shares and step_kept. Fits marked bad, unresolved, limit-only or spanning
    several redshift nodes are excluded. Legacy summaries without any grades
    retain their original behaviour and are counted in n_ungraded. n_blue is
    the number with known blue coverage, the denominator of share_uv.
    With thresholds=(threshold,) in fit(), share_prob and share_prob_sys
    are means of the reported statistical and model-scatter probabilities
    (n_prob and n_prob_sys available, respectively, including weak fits).
    These quantities are separate from the illustrative hard split. No
    probabilities are imputed from a median or a related catalogue.
    The shift comes from RED_SHIFT_DEX, measured on REAL field galaxies with prior='flat', and from OPTICAL_SHIFT_DEX for hosts fitted with
    prior='optical', mixed by flat_share where prior='auto' took both.  A table without the columns prior and flat_share counts as 'flat'.  Table from one half, tried on the other half with u to y and 'flat': the share
    above 10 at z 0.8-1.1 is 0.37, expected 0.28, with near-infrared bands 0.30; at z 1.1-1.5 0.45, 0.33 and 0.29; step_kept 0.77 and 0.71 against 0.80 and 0.65.
    On 91 other REAL galaxies (Euclid Q1), g r i z against g r i z VIS Y J H: -0.01, 0.04 and 0.13 dex at z 0.2, 0.4 and 0.6 (50, 31 and 8 galaxies), expected 0.01, 0.04, 0.13.
    It says how large the effect is.  The cure is the same rest-frame coverage for all hosts (near-infrared bands, or bands = those that all
    share) or fit()'s default prior='auto', not the subtraction."""
    from . import _footing
    threshold, = _thresholds((threshold,))
    keep = {"grade", "p_logm_above", "p_logm_above_sys"}
    T = fits if isinstance(fits, pd.DataFrame) else pd.DataFrame([{k: v for k, v in f.items() if np.isscalar(v) or k in keep} for f in fits])
    if not {"logm_p50", "rest_red_um"} <= set(T.columns) or (z is None and "z_hel" not in T):
        raise ValueError("fits needs logm_p50 and rest_red_um (both from fit()), and redshifts: z_hel or z=")
    zz, m, red = floats(T["z_hel"] if z is None else z), floats(T.logm_p50), floats(T.rest_red_um)
    if zz.shape != m.shape:
        raise ValueError("give one redshift per fit")
    notes = []
    flat, delayed = _footing.shares(T)
    bad, limit, mixture, weak, ungraded = _footing.quality(T)
    shift = (1 - flat) * np.interp(red, OPTICAL_SHIFT_UM, OPTICAL_SHIFT_DEX) + flat * np.interp(red, RED_SHIFT_UM, RED_SHIFT_DEX)
    scatter = (1 - flat) * np.interp(red, OPTICAL_SHIFT_UM, OPTICAL_SHIFT_SCATTER) + flat * np.interp(red, RED_SHIFT_UM, RED_SHIFT_SCATTER)
    use = np.ones(len(T), bool)
    missing = ~np.isfinite(zz) | (zz <= -1.) | ~np.isfinite(m) | ~np.isfinite(red) | (red <= 0.)
    for excluded, reason in (
        (delayed, "fitted with the delayed family without the calibrated optical prior"),
        (missing, f"without a mass, a redshift or a band above {SEEN_SNR:g} sigma"),
        (bad | (m < MASS_RANGE[0]) | (m > MASS_RANGE[1]), "with a bad or unrecognised mass grade or outside the mass range"),
        (limit, "with only an upper limit or unresolved flux scale"),
        (mixture, "without a single fitted redshift (rest-frame coverage at one node would misrepresent the mixture)"),
        (~np.isfinite(flat), "without a calibrated prior or an applicable mixture weight"),
    ):
        count = int((use & excluded).sum())
        if count:
            notes.append(f"{count} hosts {reason} are left out")
            use &= ~excluded
    shift = np.where(use, shift, np.nan)
    if (weak & use).any():
        notes.append(f"{(weak & use).sum()} weak masses contribute to wavelength coverage and available posterior probabilities only")
    prob = _footing.probabilities(T, "p_logm_above", threshold, use)
    prob_sys = _footing.probabilities(T, "p_logm_above_sys", threshold, use)
    empty = dict(ok=None, shift_range=np.nan, share_range=np.nan, step_kept_min=np.nan, shift=shift, table=pd.DataFrame())
    if edges is None:
        if use.sum() < 2 * FOOTING_MIN:
            return dict(empty, notes=notes + [f"{use.sum()} hosts: {2 * FOOTING_MIN} are needed for two redshift bins, or give edges"])
        edges = _footing.automatic_edges(zz[use], FOOTING_BINS, FOOTING_MIN)
        if edges is None:
            return dict(empty, notes=notes + [f"tied redshifts prevent two bins of at least {FOOTING_MIN} hosts"])
    edges = floats(edges)
    if edges.ndim != 1 or len(edges) < 2 or not (np.diff(edges) > 0).all():
        raise ValueError("edges: at least two increasing redshifts")
    inside = use & (zz >= edges[0]) & (zz <= edges[-1])
    if (use & ~inside).any():
        notes.append(f"{(use & ~inside).sum()} hosts fall outside the supplied edges")
    b = np.where(inside, np.clip(np.searchsorted(edges, zz, "right") - 1, 0, len(edges) - 2), -1)
    blue = floats(T.rest_blue_um) if "rest_blue_um" in T else np.full(len(T), np.nan)
    p_true = np.full(len(T), np.nan)
    split = inside & ~weak
    p_true[split] = ndtr((m[split] - shift[split] - threshold) / scatter[split])
    high = split & (m > threshold)

    def mean(a):
        return float(a.mean()) if a.size else np.nan

    rows = []
    for i in range(len(edges) - 1):
        q = b == i
        if not q.any():
            continue
        trend = np.polyval(np.polyfit(zz[q] - zz[q].mean(), shift[q], 1), zz[q] - zz[q].mean()) if q.sum() > 5 and np.ptp(zz[q]) > 0 else shift[q].mean()
        point = q & split
        kept = mean(p_true[q & high]) - mean(p_true[point & ~high])
        uv = q & np.isfinite(blue) & (blue > 0.)
        pp, ps = q & np.isfinite(prob), q & np.isfinite(prob_sys)
        rows.append(dict(z_lo=edges[i], z_hi=edges[i + 1], n=int(q.sum()), z=np.median(zz[q]), rest_red_um=np.median(red[q]), logm_shift=shift[q].mean(),
                         shift_sd=(shift[q] - trend).std(), n_weak=int((q & weak).sum()), n_ungraded=int((q & ungraded).sum()), n_split=int(point.sum()),
                         share_above=mean(high[point]), share_above_expected=mean(m[point] - shift[point] > threshold), step_kept=kept,
                         n_prob=int(pp.sum()), share_prob=mean(prob[pp]), n_prob_sys=int(ps.sum()), share_prob_sys=mean(prob_sys[ps]),
                         share_nir=(red[q] > 1.0).mean(), n_blue=int(uv.sum()), share_uv=mean(blue[uv] < REST_UV_UM)))
    tab = pd.DataFrame(rows)
    if len(tab) < 2:
        return dict(empty, table=tab, notes=notes + ["fewer than two redshift bins hold hosts"])
    false_share = tab.share_above - tab.share_above_expected
    measured = false_share.dropna().to_numpy()
    share_range = float(np.ptp(measured)) if len(measured) >= 2 else np.nan
    out = dict(ok=bool(np.ptp(tab.logm_shift) < FOOTING_DEX), shift_range=float(np.ptp(tab.logm_shift)), share_range=share_range,
               step_kept_min=float(tab.step_kept.min()), shift=shift, table=tab, notes=notes)
    if not out["ok"]:
        hi, lo = tab.loc[tab.logm_shift.idxmax()], tab.loc[tab.logm_shift.idxmin()]
        detail = ""
        if np.isfinite(false_share[hi.name]):
            detail += f"The share above {threshold:g} is off by {false_share[hi.name]:+.2f} in that bin. "
        if np.isfinite([hi.step_kept, lo.step_kept]).all():
            detail += f"{hi.step_kept:.0%} of a step at {threshold:g} is left, compared with {lo.step_kept:.0%} at z {lo.z:.2f}. "
        notes.append(f"the hosts at z {hi.z:.2f} are seen to rest {hi.rest_red_um:.2f} micron, those at z {lo.z:.2f} to {lo.rest_red_um:.2f}: their masses are expected {out['shift_range']:.2f} dex "
                     f"heavier for that reason alone. {detail}"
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


def check_limits(phot, z_hel, z_cmb=None, *, prob_min=CHI2_CHECK, **kw):
    """Hold out each fitted non-detection in turn and predict the chance of falling below its threshold.

    Use the same keyword arguments as fit, except predict_bands and return_draws.
    A row of status 'ok' reports the posterior-predictive probability under
    independent Gaussian noise at the recorded depth and predicted, the
    posterior mode template's flux in microJy. suspect means the probability
    is below prob_min. A low value calls for review of the depth, coverage,
    counterpart, template fit and apertures. No band is removed permanently.
    An invalid depth, unsupported filter, bad or censored refit gives no
    decision. Inspect the refit grade and flags before using any probability.
    """
    if "predict_bands" in kw or "return_draws" in kw:
        raise ValueError("check_limits handles predict_bands and return_draws internally")
    if not 0. < prob_min < 1.:
        raise ValueError("prob_min must be strictly between zero and one")
    n = kw.get("n_sigma_limit", 3.)
    if not 0. < n < np.inf:
        raise ValueError("n_sigma_limit must be finite and positive")
    columns = ["band", "status", "limit", "threshold", "predicted", "p_nondetection", "suspect",
               "n_bands", "n_other_limits", "grade_logm", "flags"]
    phot = _refit_inputs(phot, kw)
    table = phot.table if isinstance(phot, Photometry) else phot
    use = _selected(table, kw.get("bands"))
    z_hel = _num({"z": z_hel}, "z")
    rows = []
    for _, entry in use[use.status.eq("limit")].iterrows():
        b, sigma = entry.band, _num(entry, "limit")
        row = dict(band=b, status="invalid_depth", limit=sigma, threshold=np.nan, predicted=np.nan,
                   p_nondetection=np.nan, suspect=False, flags="")
        rows.append(row)
        if not 0. < sigma < np.inf:
            continue
        row["threshold"] = n * sigma
        if not (Z_MIN if kw.get("dl_mpc") is not None else 0.) < z_hel < Z_MAX:
            row.update(status="bad_refit", grade_logm="bad", flags="no_redshift")
            continue
        g = kw.get("g") or grid(gas=kw.get("gas", "sdss"))
        if b in CLUVER17 or not g.covers(b, z_hel):
            row["status"] = "outside_grid"
            continue
        result = fit(phot, z_hel, z_cmb, predict_bands=[b], **kw)
        row.update(n_bands=result["n_bands"], n_other_limits=result["n_limits"], grade_logm=result["grade_logm"],
                   flags="|".join(f["code"] for f in result["flags"]))
        p = result.get("p_nondetection", {}).get(b, np.nan)
        if result["grade_logm"] == "bad":
            row["status"] = "bad_refit"
        elif result.get("limit_only") or result.get("norm_unresolved"):
            row["status"] = "limit_only"
        elif not np.isfinite(p):
            row["status"] = "unavailable"
        else:
            row.update(status="ok", predicted=result["model_flux_best"][b], p_nondetection=p, suspect=bool(p < prob_min))
    return pd.DataFrame(rows, columns=columns)


_PULLS = ["band", "flux", "predicted", "pred_sd", "pull", "suspect"]
_PULL_DETAILS = ["iteration", "removed", "fitted", "source", "err_total", "dependents", "pred_p16", "pred_p84", "n_bands", "n_limits",
                 "bands", "z_hel", "z_cmb", "dl_mpc", "distance_method", "prior", "grade_logm", "flags", "chi2_min",
                 "baseline_grade_logm", "baseline_flags", "baseline_chi2_min", "photometry_flags", "logm_shift", "fracflux",
                 "chi2_censored_min", "chi2_censored_p_bound", "chi2_censored_delta",
                 "baseline_chi2_censored_min", "baseline_chi2_censored_p_bound", "baseline_chi2_censored_delta",
                 "predictive_method", "conditional_covariance", "conditional_mean", "conditional_noise_sd", "predictive_sd",
                 "conditional_pull", "predictive_cdf", "predictive_p", "log_predictive_p"]


def _prediction_inputs(table, bands, refit, supplied):
    """Check the joint measurement covariance against the block used for fitting."""
    fitted = refit["flux_cov_order"]
    names = [*fitted, *bands]
    if supplied is not None and not set(bands).issubset(supplied.index):
        return "incomplete", None, None
    measured = table[table.status.eq("ok") & table.band.isin(names)]
    measured = measured.set_index("band", drop=False).loc[names]
    if supplied is None:
        c = flux_covariance(measured)
    else:
        c = _supplied_covariance(measured, measured, supplied.loc[names, names]).to_numpy()
    if not np.allclose(c[:len(fitted), :len(fitted)], refit["flux_cov"], rtol=1.e-8, atol=0.):
        return "inconsistent", None, None
    return "supplied" if supplied is not None else "assembled", floats(measured.flux), c


def _joint_prediction(table, bands, refit, supplied, chunks):
    """Require a shared covariance including all the measured holdouts."""
    try:
        source, observed, c = _prediction_inputs(table, bands, refit, supplied)
        if c is None:
            return dict(conditional_covariance=source)
        return _grid_joint(bands, source, observed, c, chunks)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return dict(conditional_covariance="invalid")


def _predictive_details(table, band, refit, draws, supplied, grid=False, chunks=None):
    """Held-out noisy flux including any shared errors in the retained data."""
    if draws is None and chunks is None:
        return dict(conditional_covariance="no_model")
    if grid:
        return refit.get("flux_prediction", {}).get(band, dict(conditional_covariance="incomplete"))
    try:
        source, observed, c = _prediction_inputs(table, [band], refit, supplied)
        if c is None:
            return dict(conditional_covariance=source)
        if chunks is None:
            names = [*refit["flux_cov_order"], band]
            model = draws[["flux_"+b for b in names]].to_numpy(float)
            values = _conditional_flux(observed, c, model)
        else:
            values = _grid_prediction(observed, c, chunks)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return dict(conditional_covariance="invalid")
    return dict(conditional_covariance=source, **values)


def _pull_details(row, measurement, out, original, removed, dependencies, q):
    """Describe a diagnostic refit without reporting a mass from a failed fit."""
    codes = lambda fit: "|".join(f["code"] for f in fit["flags"])
    change = np.nan
    if "bad" not in (out["grade_logm"], original["grade_logm"]):
        change = out["logm_p50"] - original["logm_p50"]
    row.update(iteration=len(removed) + 1, removed=",".join(removed), source=measurement.get("source", ""),
               fracflux=_tractor_fracflux(measurement), err_total=float(measurement.err_total), dependents=",".join(dependencies), pred_p16=q[0], pred_p84=q[2],
               prior=out.get("prior", ""), flags=codes(out), chi2_min=out.get("chi2_min", np.nan),
               baseline_grade_logm=original["grade_logm"], baseline_flags=codes(original),
               baseline_chi2_min=original.get("chi2_min", np.nan), logm_shift=change)
    for key in ("chi2_censored_min", "chi2_censored_p_bound", "chi2_censored_delta"):
        row[key], row["baseline_" + key] = out.get(key, np.nan), original.get(key, np.nan)
    for key in ("n_bands", "n_limits", "bands", "z_hel", "z_cmb", "dl_mpc", "distance_method", "grade_logm"):
        row[key] = out[key]


def check_bands(phot, z_hel, z_cmb=None, pull_max=4.0, extra=("ps1_g", "ps1_r", "ps1_i", "ps1_z", "2mass_j", "2mass_h", "2mass_ks"),
                *, detailed=False, **kw):
    """Withhold one flux at a time. Pull = (observed - predicted median) / hypot(err_total, half the posterior 16-84 interval).

    Pass fit() options, including dl_mpc instead of z_cmb. A measurement needs a finite flux, a positive error
    and full stellar wavelength coverage. Leave out any colours tied to the withheld flux. Flag the worst fitted
    band beyond pull_max and repeat while at least four measured bands would remain. Extra comparison bands
    are flagged independently. Use pull_max=np.inf for just the first round. Pulls are diagnostics, not calibrated
    significances, particularly for correlated colours. Check apertures, neighbours and the model before changing data.

    Returns band, flux, predicted, pred_sd, pull, suspect from the last round testing each band. With detailed=True
    keep every round, the bands, prior, distance, grade and flag codes used in that refit, and the original grade and
    flag codes. photometry_flags records the original input checks. removed lists previous fitted suspects,
    dependents the colours removed with this band. logm_shift is the
    refit minus the original median, in dex, missing if either mass has grade bad. No changes to the input or fit().

    Detailed rows also compare the measured flux to the posterior predictive distribution conditional on the
    retained measurements. By default average over draws. Set predictive_grid=True to integrate over
    fitted shapes and amplitude noise. conditional_mean and predictive_sd include the effects of shared measurement noise
    at fixed covariance. conditional_noise_sd excludes the spread in model draws. predictive_cdf and the
    two-sided predictive_p and log_predictive_p use the full predictive mixture. These diagnostics do not affect
    suspect or pull. The covariance may itself use observed fluxes. The resulting tails are model checks,
    not false-positive rates. conditional_covariance reports the source or why the calculation was unavailable.
    """
    if not pull_max >= 0:
        raise ValueError("pull_max must be nonnegative")
    if "predict_bands" in kw or "return_draws" in kw:
        raise ValueError("check_bands handles predict_bands and return_draws internally")
    phot = _refit_inputs(phot, kw)
    z_hel = _num({"z": z_hel}, "z")
    t = _fit_table(phot, kw.get("bands"))
    fitted = set(_selected(t, kw.get("bands")).band)
    extra = {extra} if isinstance(extra, str) else set(extra)
    selected = _selected(t, fitted | extra)
    selected = selected[selected.status.eq("ok") & _usable(selected)]
    tests = {}
    if len(selected):
        g = kw.get("g") or grid(gas=kw.get("gas", "sdss"))
        # Keep diagnostic rows with no redshift so fit() can report the reason.
        valid_z = (Z_MIN if kw.get("dl_mpc") is not None else 0.) < z_hel < Z_MAX
        tests = {x.band: x for _, x in selected.iterrows() if x.band not in CLUVER17 and (not valid_z or g.covers(x.band, z_hel))}
    baseline = fit(phot, z_hel, z_cmb, **kw) if detailed and tests else None
    checks = kw.pop("checks", None)
    if checks is None and isinstance(phot, Photometry):
        checks = phot.checks
    phot_flags = "|".join(f["code"] for f in (checks or {}).get("flags", ()) if isinstance(f, dict) and f.get("code"))
    out, bad, history = {}, [], []
    while tests:
        t2, remaining = _withhold(t, bad, checks)
        # Preserve the original position and distance convention, including the no-position warning.
        data = Photometry(t2, phot.ledger, remaining, phot.host) if isinstance(phot, Photometry) else t2
        present = set(t2.band)
        if bad and kw.get("flux_cov") is not None:
            cov = kw["flux_cov"]
            names = [b for b in cov.index if b in present]
            kw["flux_cov"] = cov.loc[names, names]
        worst, enough = None, False
        for b, x in tests.items():
            if b not in present:
                continue
            result = fit(data, z_hel, z_cmb, checks=remaining, predict_bands=[b], return_draws=True, **kw)
            refit, draws = result if isinstance(result, tuple) else (result, None)
            q = np.percentile(draws["flux_" + b], [16, 50, 84]) if draws is not None else np.full(3, np.nan)
            sd = (q[2] - q[0]) / 2
            pull = (float(x.flux) - q[1]) / np.hypot(float(x.err_total), sd)
            exceeds = np.isfinite(pull) and abs(pull) > pull_max
            row = dict(band=b, flux=float(x.flux), predicted=q[1], pred_sd=sd, pull=pull,
                       fitted=b in fitted, suspect=bool(b not in fitted and exceeds))
            if detailed:
                row["photometry_flags"] = phot_flags
                deps = sorted(present - {b} - set(_withhold(t2, [b])[0].band))
                _pull_details(row, x, refit, baseline, bad, deps, q)
                grid_method = kw.get("predictive_grid", False)
                row["predictive_method"] = "grid" if grid_method else "draws"
                row.update(_predictive_details(t2, b, refit, draws, kw.get("flux_cov"), grid=grid_method))
                history.append(row)
            out[b] = row
            if b in fitted and exceeds and (worst is None or abs(pull) > abs(worst["pull"])):
                worst = row
                enough = refit["n_bands"] >= 4
        if worst is None or not enough:
            break
        worst["suspect"] = True
        bad.append(worst["band"])
    if detailed:
        return pd.DataFrame(history, columns=_PULLS + _PULL_DETAILS)
    return pd.DataFrame(list(out.values()), columns=_PULLS)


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


_BAGPIPES_LOCK = threading.RLock()


@contextmanager
def _bagpipes_session(workdir, seed):
    """Isolate relative output files, including incomplete sampler checkpoints."""
    import os
    import tempfile

    with _BAGPIPES_LOCK:
        cwd, rng = Path.cwd(), np.random.get_state()
        warn = os.environ.get("PYTHONWARNINGS")
        try:
            try:
                import bagpipes as pipes
                from bagpipes.models.stellar_model import stellar
                from bagpipes import config as bcfg
            except ImportError as e:
                raise ImportError("fit_bagpipes needs bagpipes and nautilus-sampler (pip install bagpipes nautilus-sampler); "
                                  "use fit() for the fast grid") from e
            root = Path(workdir).resolve()
            root.mkdir(parents=True, exist_ok=True)
            # Bagpipes looks up results by run and galaxy ID alone. Even if
            # those agree, the input photometry or model may have changed.
            work = Path(tempfile.mkdtemp(prefix="fit-", dir=root))
            for sub in ("pipes/plots/r", "pipes/posterior/r", "pipes/cats", "pipes/pdfs/r"):
                (work / sub).mkdir(parents=True, exist_ok=True)
            old_dir = pipes.utils.working_dir
            try:
                np.random.seed(seed)
                pipes.utils.working_dir = str(work)
                os.chdir(work)
                yield work, pipes, stellar, bcfg
            finally:
                pipes.utils.working_dir = old_dir
        finally:
            np.random.set_state(rng)
            if warn is None:
                os.environ.pop("PYTHONWARNINGS", None)
            else:
                os.environ["PYTHONWARNINGS"] = warn
            os.chdir(cwd)


def fit_bagpipes(phot, z_hel, z_cmb=None, *, family="continuity", dust="flat", n_live=400, n_posterior=500, seed=0, workdir="bagpipes_run",
                 run_id="host", bands=None, mass_norm_logsd=0.0, limits="drop"):
    """Run Bagpipes (needs bagpipes + nautilus; heavy: ~3-7 min per galaxy on one core) with bagpipes_instructions.
    Bagpipes has no censored likelihood.  limits='drop' (default) leaves 'limit' rows
    out; 'zero' enters them as flux 0 +- the 1-sigma limit, a Gaussian penalty that pulls a galaxy with a shallow GALEX
    non-detection to passive (one REAL case: log sSFR -9.8 -> -12.2, chi2 0.4 -> 22).  fit() treats limits properly
    (censored).  Masses and SFR are moved
    from Bagpipes' D_L(z_hel) to D_L = (1 + z_hel) D_M(z_cmb).  mass_norm_logsd: a band-common normalisation error (dex,
    e.g. sga_measurements' norm_mag_err x 0.4) added to logm and log_sfr draws only. Returns (summary dict, draws DataFrame).

    Each invocation samples afresh in a new folder under workdir. The summary's run_folder gives its name.
    run_id is the object name within that folder. Prior posteriors and sampler state are left untouched.
    Return the n_posterior rows selected by Bagpipes. seed controls their selection and the optional
    common scale scatter. Bagpipes 1.3.6 does not pass that seed to the Nautilus sampler.
    Use separate processes for concurrent tasks. Bagpipes needs a temporary change of working directory."""
    run_id = str(run_id)
    if not run_id.strip() or run_id in (".", "..") or any(c in run_id for c in ("/", "\\", "\0")):
        raise ValueError("run_id must be a non-empty object name without path separators")
    if limits not in ("drop", "zero"):
        raise ValueError("limits must be 'drop' or 'zero'")
    for key, count in (("n_live", n_live), ("n_posterior", n_posterior)):
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError(f"{key} must be a positive integer")
    mass_norm_logsd = _mass_number(mass_norm_logsd, "mass_norm_logsd", low=0.)
    z_hel = float(floats(z_hel).item())
    if not (0. < z_hel < Z_MAX and np.isfinite(sky.COSMO.comoving_mpc(z_hel))):
        raise ValueError("z_hel must be positive and inside the distance grid")
    z_cmb, distance = _distance_for_fit(phot, z_hel, z_cmb, None)
    if not (z_cmb > 0. and np.isfinite(distance["dl_mpc"])):
        raise ValueError("z_cmb must be positive and inside the distance grid")
    bands = _band_names(bands)
    use = _selected(_fit_table(phot, bands), bands)
    use = use[use.status.isin(["ok", "limit"] if limits == "zero" else ["ok"])]
    _check_independent_limits(use)
    _colour_channels(use, list(use.band), set(), enabled=False)
    valid = _usable(use)
    if not valid.all():
        raise ValueError(f"invalid flux, uncertainty or limit for {', '.join(use.band[~valid])}")
    if (use.status == "ok").sum() < 4:
        raise ValueError("fewer than four detected fit bands")
    data = np.c_[np.where(use.status == "ok", floats(use.flux), 0.0),
                 np.where(use.status == "ok", floats(use.err_total), floats(use.get("limit", np.nan)))]
    fi = bagpipes_instructions(z_hel, family, dust)
    with _bagpipes_session(workdir, seed) as (work, pipes, stellar, bcfg):
        filt = bagpipes_filters(work / "filters", list(use.band))
        galaxy = pipes.galaxy(run_id, lambda _id: data, spectrum_exists=False, filt_list=filt, phot_units="mujy")
        t0 = time.time()
        ft = pipes.fit(galaxy, fi, run="r", n_posterior=n_posterior)
        ft.fit(verbose=False, n_live=n_live, sampler="nautilus", use_MPI=False, pool=1)
        wall = time.time() - t0
        # The last equal-weight batch can overshoot the request. Use the
        # same rows and ordering as Bagpipes' derived quantities.
        rows = np.asarray(ft.posterior.samples2d)[ft.posterior.indices]
        if len(rows) != n_posterior:
            raise RuntimeError(f"Bagpipes returned {len(rows)} of {n_posterior} requested posterior draws")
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
        out.update(distance, z_hel=z_hel, run_folder=work.name, run_id=run_id, n_posterior=len(rows))
        return out, D

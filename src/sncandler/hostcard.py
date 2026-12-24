"""Everything about one host galaxy in one call: the two steps 'host' and 'hostspec' of dossier.build, and `sncandler host`.

    d = hostcard.host("SN 2011fe")                       # name -> position -> host -> measurements -> spectra
    d = hostcard.host(ra=210.774, dec=54.274, z=0.0008)  # a supernova position
    d = hostcard.host(ra=215.5993, dec=-0.3877, z=0.005464, at_host=True)      # the galaxy itself (no supernova)
    print(d.card("en")); d.save("out")

What is written (Dossier keys; each with error, unit, source and a note that says what the number stands for)
  which galaxy      host_class, host_p_host, host_name, ... (dossier._host; hosts.py decides)
  photometry        host_photometry ('images' for a large nearby galaxy: bigphot, one ellipse for every band, a measured
                    distance; else 'catalogues': Legacy Surveys model totals, GALEX, SDSS u; hostsed.assemble), host_bands
  mass              host_logm (Bayesian SED fit, hostsed.fit, Kroupa/Chabrier-like; error = statistical, systematic and distance:
                    the measured one's error, else redshift uncertainty and 300 km/s of peculiar velocity, 0.09 dex at z 0.01 and 0.03 at 0.03),
                    host_logm_scale (whose log M: 'hostsed' or 'taylor11', names of measure.MASS_SCALES; host_p_logm_above_10 is on
                    the same scale), host_logm_grade, host_logm_colour and host_logm_w1 (two quick cross-checks from the catalogue row)
  star formation    host_log_sfr, host_log_ssfr, host_p_passive, host_log_sfr_grade; host_log_sfr_uvir (FUV + 22 micron, no
                    fit) where 22 micron is detected (3 sigma; from catalogues also 12 micron, with a sane ratio); host_log_sfr_halpha
                    (the centre fibre's Halpha carried to the whole galaxy)
  age               host_log_age_lw (photometry only: a ranking, not a date), host_log_age_lw_grade;
                    hostspec_log_age_lw_fibre (fibre photometry + the spectrum's indices: the centre, far better constrained)
  size, site        host_re_arcsec / host_re_kpc / host_q, host_size_source; sn_d_dlr, sn_r_kpc, sn_light_inside, v_esc_sn
  spectra           hostspec_list (every public spectrum within 3" of the centre), hostspec_cubes (IFU cubes that hold the
                    centre or the supernova: listed, not downloaded), hostspec_class and per quantity one combined value for
                    the centre: hostspec_ew_halpha, _dn4000, _balmer_ebv, _log_sfr_ha_ap, _oh_pp04_o3n2, _lage_lw, _zh_lw, ...
                    For EW(Halpha) and aperture SFR the summary uses the aperture with the highest-S/N usable spectrum.
                    hostspec_by_aperture keeps the separate values, errors, radii and spectrum IDs.

Grades.  'ok', 'weak' (mostly the prior, or two methods disagree: use with its error, not for a close call) and 'bad'.
A 'bad' quantity is NOT written under its own key: host_logm is absent and host_logm_rejected holds the number with the
reason, so a table read by key never carries it.  The reasons are also in the dossier's notes.

Modes.  'quick': catalogue row only (colour mass, Tractor size; no extra archive, as in v0.3).  'standard' (default):
photometry by position (several archives, 10-60 s; a large nearby galaxy 1-4 min on images), SED fit, public spectra measured
with the built-in starlight fit.  'full': also a Sersic fit on the images (morph.from_legacy) and pPXF where installed.

What was checked is in docs/VALIDATION.md (sections on hostsed, bigphot, hostspectra and the end-to-end comparison with
published host tables).  Scales: a mass from the fit is about 0.16 dex above the Taylor+11 colour mass of the same galaxy (0.1 at
z 0.1-0.3) and near GSWLC / z0MGS; measure.convert_mass moves one to the other.  A table can hold both: read host_logm_scale.
"""
from __future__ import annotations

import json
import math
import textwrap
from types import SimpleNamespace

import numpy as np

from . import frames, sedgrids, sky
from ._redshifts import positive_flag
from .query import SourceDown

MODES = ("quick", "standard", "full")
FOUND, NONE, FAILED, NOT_ASKED = "found", "not_found", "service_failed", "not_asked"
SFR_DISAGREE = 0.5        # dex between the SED fit and FUV + 22 micron above which the SED rate is graded weak (dusty starbursts: M82)
MAX_SPECTRA = 8           # spectra measured per host (unflagged redshifts first, then flux calibration and S/N)
SPEC_KEYS = (("ew_ha", "ew_halpha", "A"), ("dn4000", "dn4000", ""), ("ebv_balmer", "balmer_ebv", "mag"), ("log_n2ha", "log_n2ha", "dex"),
             ("log_sfr_ha_ap", "log_sfr_ha_ap", "log10 Msun/yr"), ("oh_pp04_o3n2", "oh_pp04_o3n2", "12+log O/H"), ("oh_pp04_n2", "oh_pp04_n2", "12+log O/H"),
             ("oh_d16", "oh_d16", "12+log O/H"), ("hda", "hda", "A"), ("mgfe", "mgfe", "A"), ("lage_lw", "lage_lw", "log10 yr"), ("zh_lw", "zh_lw", "dex"),
             ("sigma_star", "sigma_star", "km/s"))
REGION = {"centre": "", "whole galaxy": "_whole", "supernova site": "_site", "off-centre": "_off"}


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def given_host(ra, dec, name=None):
    """The `hd` that body() and spectra() take, for a galaxy whose position is known (no supernova, no find_host)."""
    h = SimpleNamespace(ra=float(ra), dec=float(dec), name=name or "", catalog="given", source_id=None, zspec=np.nan, zspec_src="", zspec_state="", voters=[])
    return dict(decision=SimpleNamespace(host=h, klass="given"), tables={}, klass="given", zspec=None, zspec_err=None, state="", src="")


def _tractor_row(hd):
    h, ls = hd["decision"].host, hd["tables"].get("ls")
    if ls is None or not len(ls) or "ls_id" not in ls:
        return None
    if h.catalog == "LS" and h.source_id is not None:
        # These positions came from this very table. A rounded ID can select a different
        # profile, even when it identifies a unique row. Verify the centre as well.
        r = ls[ls.ls_id == h.source_id]
        if len(r):
            d = sky.separation(h.ra, h.dec, r.ra.to_numpy(float), r.dec.to_numpy(float))
            same = r[d < 0.01]
            if len(same) == 1:
                return same.iloc[0]
    return None


def _row_at(d, ra, dec):
    """quick mode at a galaxy's own position, where no host search has brought the rows: the Legacy Surveys row hostsed.assemble would take."""
    from . import hostsed
    try:
        t = hostsed._ls_rows(ra, dec, 30.0)
    except SourceDown as e:
        d.ask("host", "Legacy Surveys", FAILED, e)
        return None
    near = t[(t.sep <= 2.0) & (t.type.astype(str).str.strip() != "DUP")] if len(t) else t
    d.ask("host", "Legacy Surveys", FOUND if len(near) else NONE, "nearest source within 2\"" if len(near) else "no source within 2\" of the position")
    if not len(near):
        return None
    row, folded = hostsed._fold(near.iloc[0], t)
    if folded:
        _folded(d)
    return row


def _folded(d):
    """Say in the card of a galaxy at a given position that another galaxy was measured."""
    d.put("host_folded", True, source="hostsed", note="the source at this position lies in the light of a galaxy at least ten times brighter and was taken as a piece of it: "
          "photometry, mass and star formation are those of that galaxy")


def _grade_put(d, key, value, err, unit, source, note, grade, why):
    """Write a graded quantity: under its own key unless the grade is bad (then <key>_rejected, with the reason)."""
    d.put(f"{key}_grade", grade, source=source, note=why if grade != "ok" else "")
    if _f(value) is None:
        return False
    if grade == "bad":
        d.put(f"{key}_rejected", float(value), err, unit, source, "NOT usable: " + (why or "graded bad"))
        return False
    d.put(key, float(value), err, unit, source, note + (f"; grade weak: {why}" if grade == "weak" and why else ""))
    return True


def _above(d, logm, err, scale):
    """P(log M > 10) and the scale that 10 is on: the same galaxy is 0.16 dex lighter on 'taylor11' than on 'hostsed'."""
    from . import measure as M
    d.put("host_logm_scale", scale, source="measure.MASS_SCALES", note="of host_logm and host_p_logm_above_10; measure.convert_mass moves a mass to another scale")
    d.put("host_p_logm_above_10", float(M.prob_above(logm, err)), None, "", "measure.prob_above", f"from host_logm and its error; 10 on the scale '{scale}'")


def _why(flags, codes=None, levels=("bad",)):
    return "; ".join(f["text"] for f in flags if f.get("level") in levels and (codes is None or f.get("code") in codes))[:400]


# ------------------------------------------------------------------ mass, star formation, age
def _quick(d, row, z_hel, z_cmb):
    """Colour mass and W1 mass from the host's Legacy Surveys row (measure.mass_from_tractor): cross-checks, or the mass in quick mode."""
    from . import measure as M
    m = M.mass_from_tractor(row, z_hel, z_cmb, z_err=_f(d.err("z")) or 0.0)
    if _f(m["logm"]) is None:
        return None
    d.extra["host_colour_fit"] = m
    d.put("host_logm_colour", m["logm"], m["sig_total"], "log10 Msun", "measure.mass_from_tractor (Legacy Surveys)",
          "Taylor+11 g-i colour mass, Chabrier IMF, from the catalogue row: a cross-check (wrong for galaxies the catalogue splits)")
    d.put("host_logm_w1", m["logm_w1"], None, "log10 Msun", "measure.mass_from_tractor", "W1 light x 0.7 M/L: a cross-check, no error")
    return m


def _uv_ir(p, z_cmb, z_hel, big, dist=None):
    """(log SFR, error in dex, 'FUV + W4' or 'NUV + W4') from hostsed.sfr_uv_ir, or a text that says why there is none.  Raises
    SourceDown when the archive with the 22 micron flux did not answer: that is a failure, not a galaxy without dust.

    Only with a detected 22 micron flux: 3 sigma, and from catalogues (forced photometry, often not the galaxy's) the rule of
    hostsed.ir_luminosity: 12 micron detected too, W4/W3 within hostsed.W4_PER_W3.  Positive noise times 3.89 is not a rate: SYNTHETIC,
    dust-free at z .06 with the median Legacy Surveys noise, it turned log SFR -1.0 into -0.4."""
    from . import hostsed
    T = p.table
    flux = {}
    for b in ("galex_fuv", "galex_nuv", "wise_w3", "wise_w4"):
        r = T[(T.band == b) & (T.status == "ok")]
        flux[b] = (_f(r.flux.iloc[0]), _f(r.err_total.iloc[0])) if len(r) else (None, None)
    sn = {b: f / e if f is not None and e else 0.0 for b, (f, e) in flux.items()}
    if flux["wise_w4"][0] is None:
        r = T[T.band == "wise_w4"]
        st = str(r.status.iloc[0]) if len(r) else ""
        why = json.loads(r["flags"].iloc[0]) if len(r) and "flags" in r else {}
        why = f": {textwrap.shorten(str(why['why']), 200, placeholder=' ...')}" if isinstance(why, dict) and why.get("why") else ""
        if st == "source_down":
            raise SourceDown("22 micron" + why)
        return "22 micron not detected (upper limit)" if st == "limit" else f"22 micron flux {st.replace('_', ' ')}{why}" if st not in ("", "ok") else "no 22 micron flux"
    if sn["wise_w4"] <= 3:
        return f"22 micron not detected (S/N {sn['wise_w4']:.1f})"
    if not big:
        lo, hi = hostsed.W4_PER_W3
        if sn["wise_w3"] <= 3:
            return f"22 micron without 12 micron (S/N {sn['wise_w3']:.1f}): forced photometry of something else"
        if not lo <= (x := flux["wise_w4"][0] / flux["wise_w3"][0]) <= hi:
            return f"22 over 12 micron is {x:.2g}, outside {lo}-{hi}: not a galaxy's dust"
    s = hostsed.sfr_uv_ir(p, z_cmb, z_hel)
    b = next((b for b in ("fuv", "nuv") if _f(s.get(f"log_sfr_{b}_w4")) is not None), None)
    if b is None:
        return "no ultraviolet flux"
    v = float(s[f"log_sfr_{b}_w4"])
    uv = min(10 ** (_f(s.get(f"log_sfr_{b}")) - v), 1.0) if _f(s.get(f"log_sfr_{b}")) is not None else 0.0          # the ultraviolet's share of the rate
    e = [uv / sn[f"galex_{b}"] if uv else 0.0, (1 - uv) / sn["wise_w4"], 2 * dist["err_mpc"] / dist["mpc"] if dist else 0.0]
    return v, float(math.hypot(*[x / math.log(10) for x in e], 0.15)), f"{b.upper()} + W4"


def _flow_sigma(d):
    """Independent uncertainty in the adopted redshift plus 300 km/s of peculiar motion."""
    return math.hypot(300.0 / sky.C_KMS, max(0., _f(d.err("z")) or 0.))


def _flow_errors(d, z_cmb):
    """What the redshift error does to a galaxy at its flow distance, as errors of ln: (size in kpc, luminosity, luminosity / size).
    All three are sigma_z / z, 2 sigma_z / z and sigma_z / z nearby only.  At z 1 the angular scale hardly changes with redshift: a photometric
    redshift good to 0.06 moves a size in kpc by 1.5 %, not 6 %."""
    e = _flow_sigma(d)
    z = np.array([max(z_cmb - e, z_cmb / 3), z_cmb, z_cmb + e])         # an error as large as z itself: ln D has no lower end
    size, lum = np.log(sky.COSMO.kpc_per_arcsec(z)), 2 * np.log(sky.COSMO.luminosity_mpc(z))
    return tuple(float(np.ptp(x)) / 2 for x in (size, lum, lum - size))


def _flow_distance(d, h, z_hel, z_cmb):
    from . import bigphot
    dist = bigphot.distance(h.ra, h.dec, z_cmb, sources=(), z_hel=z_hel, sigma_v=sky.C_KMS * _flow_sigma(d))
    if dist and (_f(d.err("z")) or 0.) > 0:
        dist["source"] = f"Hubble flow at z_cmb = {z_cmb:.5f}, H0 {sky.COSMO.H0:g}, redshift error {d.err('z'):.3g} and 300 km/s peculiar velocity"
    return dist


def _sed(d, h, z_hel, z_cmb):
    """Photometry by position, then the SED fit.  Returns (Photometry or None, fit dict or None)."""
    from . import bigphot, hostsed
    zok = _f(z_hel) is not None and z_hel > 0
    try:
        p = hostsed.assemble(h.ra, h.dec, z_hel if zok else None)
    except SourceDown as e:
        d.ask("host", "host photometry", FAILED, e)
        return None, None
    big = p.checks.get("method") == "bigphot"
    if h.catalog == "given" and "folded_from_sep_arcsec" in p.checks:
        _folded(d)
    T = p.table
    used = T[(T.status == "ok") & T.fit.astype(bool)].band.tolist()
    lost = sorted({str(s) for s in T[T.status == "source_down"].source})
    for s in lost:
        d.ask("host", f"host photometry: {s}", FAILED, "archive did not answer; its bands are missing from the fit")
    d.ask("host", "host photometry", FOUND if used else NONE, f"{len(used)} bands to fit" if used else "no usable band at the host position")
    d.extra["host_phot"] = p
    flags = list(p.checks.get("flags", []))
    if big:
        g = p.host
        if p.host.get("catalogue_down"):
            d.notes.append(f"host photometry: {'; '.join(str(x).split(':')[0] for x in p.host['catalogue_down'])} did not answer, so the galaxy's ellipse comes from "
                           f"{p.host.get('size_source') or 'another catalogue'}: a later run can give a slightly different mass")
        d.put("host_photometry", "images", source="bigphot.assemble",
              note=f"large nearby galaxy {g.get('name', '')}: D25/2 = {g.get('a25_arcsec', np.nan):.0f}\" ({g.get('size_source', '')}); one ellipse of "
                   f"{_f(p.checks.get('aperture_arcsec')) or np.nan:.0f}\" for every band")
        if g.get("name") and not d.get("host_name", None):
            d.put("host_name", g["name"], source=str(g.get("size_source", "")))
        dist = g.get("distance")
        if dist and dist["kind"] == "hubble" and zok:
            dist = _flow_distance(d, h, z_hel, z_cmb)
            g["distance"] = dist
        if dist:
            d.put("host_distance_mpc", dist["mpc"], dist["err_mpc"], "Mpc", dist["source"], f"{dist['kind']}; used for mass, SFR and kpc")
        if p.checks.get("bad"):
            why = _why([x for x in flags if x.get("band") is None]) or "the image photometry is flagged bad"
            for k in ("host_logm", "host_log_sfr", "host_log_age_lw"):
                d.put(f"{k}_grade", "bad", source="bigphot.assemble", note=why)
            d.notes.append(f"host mass, star formation and age are NOT given: {why}")
            return p, None
    else:
        d.put("host_photometry", "catalogues", source="hostsed.assemble", note="Legacy Surveys model totals with GALEX and SDSS u matched by position")
    d.put("host_bands", used, source="bigphot.assemble" if big else "hostsed.assemble", note="bands in the fit")
    if not zok:
        d.ask("host", "SED fit", NOT_ASKED, "no redshift: mass, SFR and age need one")
        return p, None
    try:
        dist = p.host.get("distance") if big else None
        if dist is None:
            dist = _flow_distance(d, h, z_hel, z_cmb)
        if dist is None:
            d.ask("host", "SED fit", NOT_ASKED, "no measured distance or positive CMB redshift")
            return p, None
        o = bigphot.fit(p, z_hel, dist)
    except (SourceDown, sedgrids.Missing) as e:
        d.ask("host", "SED fit", FAILED, e)
        return p, None
    except ValueError as e:
        d.ask("host", "SED fit", NONE, str(e))
        return p, None
    o = o[0] if isinstance(o, tuple) else o
    fitted = _f(o.get("logm_p50")) is not None
    d.ask("host", "SED fit", FOUND if fitted else NONE, f"{o.get('n_bands')} bands, chi2 {o.get('chi2_min', np.nan):.1f}" if fitted else
          _why(o.get("flags", [])) or "no usable fit")
    d.extra["host_fit"] = o
    src = "bigphot.fit (hostsed.fit at the measured distance)" if big else "hostsed.fit"
    fl = list(o.get("flags", []))
    bad_why = _why(fl) or _why(flags)
    weak = {"logm": "the 68 % interval is wider than 0.5 dex", "log_sfr": _why(fl, ("sfr_prior",), ("check",)), "log_age_lw": _why(fl, ("age_prior",), ("check",))}
    g = {k: o.get(f"grade_{k}", "ok") for k in ("logm", "log_sfr", "log_age_lw")}
    why = {k: (bad_why if g[k] == "bad" else weak[k] if g[k] == "weak" else "") for k in g}
    uvir = None
    contaminated = _why(fl + flags, ("agn_w1w2", "aperture_mismatch"))
    if contaminated:
        d.ask("host", "UV + infrared star formation", NONE, contaminated)
    elif "galex_fuv" in used or "galex_nuv" in used or big:
        try:
            uvir = _uv_ir(p, o.get("z_cmb_equiv", z_cmb if _f(z_cmb) is not None else z_hel), z_hel, big, dist)
            if isinstance(uvir, str):
                d.ask("host", "UV + infrared star formation", NONE, uvir)
                uvir = None
        except Exception as e:
            d.ask("host", "UV + infrared star formation", FAILED, e if isinstance(e, SourceDown) else f"{type(e).__name__}: {e}")
    passive = (_f(o.get("p_passive")) or 0.0) > 0.5
    if uvir is not None:
        d.put("host_log_sfr_uvir", uvir[0], uvir[1], "log10 Msun/yr", "hostsed.sfr_uv_ir", f"{uvir[2]} hybrid (Hao+11), no fit; error: fluxes, distance, 0.15 dex calibration"
              + ("; an UPPER bound here: in a galaxy the fit calls passive, old stars heat the dust seen at 22 micron" if passive else ""))
        dv = _f(o.get("log_sfr_p50"))
        if not passive and g["log_sfr"] == "ok" and dv is not None and abs(dv - uvir[0]) > SFR_DISAGREE:
            g["log_sfr"] = "weak"
            why["log_sfr"] = (f"the fit and the UV + infrared rate differ by {dv - uvir[0]:+.2f} dex (heavy dust hides star formation from a fit "
                              "of UV to 4.6 micron): prefer host_log_sfr_uvir")
    def tot(k):
        lo, hi = o.get(f"{k}_p16_tot", o.get(f"{k}_p16")), o.get(f"{k}_p84_tot", o.get(f"{k}_p84"))
        return 0.5 * (hi - lo) if _f(lo) is not None and _f(hi) is not None else None
    scale = "Bayesian SED fit, Kroupa-like IMF (BC03); error = fit and systematic"
    scale += ", distance error included" if big else ", redshift error and 300 km/s of peculiar velocity"
    if _grade_put(d, "host_logm", o.get("logm_p50"), tot("logm"), "log10 Msun", src, scale, g["logm"], why["logm"]):
        _above(d, o["logm_p50"], max(tot("logm") or 0.1, 0.05), "hostsed")
    ok_sfr = _grade_put(d, "host_log_sfr", o.get("log_sfr_p50"), tot("log_sfr"), "log10 Msun/yr", src, "averaged over the last 100 Myr", g["log_sfr"], why["log_sfr"])
    if ok_sfr:
        lo, hi = o.get("log_ssfr_p16"), o.get("log_ssfr_p84")
        d.put("host_log_ssfr", o.get("log_ssfr_p50"), 0.5 * (hi - lo) if _f(lo) is not None and _f(hi) is not None else None, "log10 1/yr", src,
              "statistical error only" + (f"; weak like host_log_sfr: {why['log_sfr']}" if g["log_sfr"] == "weak" else ""))
        if _f(o.get("p_passive")) is not None:
            d.put("host_p_passive", float(o["p_passive"]), None, "", src, "P(sSFR < 0.2 / age of the universe at z)")
    _grade_put(d, "host_log_age_lw", o.get("log_age_lw_p50"), tot("log_age_lw"), "log10 Gyr", src,
               "light-weighted, photometry only: ranks galaxies, sensitive to the assumed star formation history", g["log_age_lw"], why["log_age_lw"])
    for f in fl + flags:
        if f.get("level") == "bad" or (f.get("level") == "check" and f.get("code") in ("young_light", "ml_colour", "aperture_mismatch", "blend", "point_source",
                                                                                     "no_optical", "size_from_image", "companion_masked")):
            t = f"host photometry: {f['text']}"
            if t not in d.notes:
                d.notes.append(t)
    return p, o


def mass_photoz(d, z, lo, hi):
    """Mass and star formation of the host averaged over its photometric redshift (hostsed.fit_pz), from the photometry that body() left in d.
    z, lo, hi: the most probable redshift and the 95 % limits; the probability is two half normal laws that meet at z.  Keys host_logm_pz,
    host_p_logm_above_10_pz and host_log_sfr_pz: a table never mixes them with masses at a measured redshift."""
    from . import hostsed
    p, svc = d.extra.get("host_phot"), "SED fit with a photometric redshift"
    if p is None or p.checks.get("bad") or not d.get("host_bands", None):
        d.ask("host", svc, NOT_ASKED, "no usable photometry")
        return
    if p.checks.get("method") == "bigphot":
        d.ask("host", svc, NOT_ASKED, "a large nearby galaxy: a photometric redshift says nothing about its distance")
        return
    left, right = max((z - lo) / 1.96, 2e-3), max((hi - z) / 1.96, 2e-3)
    q = np.unique(np.r_[z + left * np.linspace(-2.5, 0, 9), z + right * np.linspace(0, 2.5, 9)])
    q = q[q > 0.005]
    try:
        o = hostsed.fit_pz(p, q, np.exp(-0.5 * np.where(q < z, (q - z) / left, (q - z) / right) ** 2), same_fluxes=True)
    except (SourceDown, sedgrids.Missing) as e:
        d.ask("host", svc, FAILED, e)
        return
    except ValueError as e:
        d.ask("host", svc, NONE, str(e))
        return
    if _f(o.get("logm_p50")) is None:
        d.ask("host", svc, NONE, _why(o.get("flags", [])) or "no usable fit")
        return
    d.extra["host_fit_pz"] = o
    d.ask("host", svc, FOUND, f"{o.get('n_bands')} bands, {o['n_z']} redshifts, chi2 {o.get('chi2_min', np.nan):.1f}")
    note = "averaged over the photometric redshift, which was made with the same fluxes; Kroupa-like IMF (BC03); error = fit, redshift and systematic"
    for k, unit in (("logm", "log10 Msun"), ("log_sfr", "log10 Msun/yr")):
        a, b = o.get(f"{k}_p16_tot", o.get(f"{k}_p16")), o.get(f"{k}_p84_tot", o.get(f"{k}_p84"))
        g = o.get(f"grade_{k}", "ok")
        why = _why(o.get("flags", []), levels=("bad",) if g == "bad" else ("bad", "check")) or ("the 68 % interval is wide" if g == "weak" else "")
        _grade_put(d, f"host_{k}_pz", o.get(f"{k}_p50"), 0.5 * (b - a) if _f(a) is not None and _f(b) is not None else None, unit, "hostsed.fit_pz", note, g, why)
    if "host_logm_pz" in d.values:
        d.put("host_p_logm_above_10_pz", o["p_logm_above"][10.0], None, "", "hostsed.fit_pz", "share of the probability above log M = 10, redshift included")


# ------------------------------------------------------------------ size and where the supernova sits
def _ellipse(hd, row, p):
    """(type, r_half arcsec, e1, e2, sersic, ra, dec, source) of the host's half-light ellipse: images for a large galaxy, else Tractor."""
    if p is not None and p.checks.get("method") == "bigphot" and _f(p.host.get("r50_r_arcsec")) is not None:
        g = p.host
        q = float(np.clip(_f(g.get("q")) or 1.0, 0.05, 1.0))
        e, pa = (1 - q) / (1 + q), np.radians(_f(g.get("pa_deg")) or 0.0)
        return "EXP", float(g["r50_r_arcsec"]), e * math.cos(2 * pa), e * math.sin(2 * pa), np.nan, float(g["ra"]), float(g["dec"]), "image curve of growth in r (bigphot)", _f(g.get("r50_r_err"))
    src = "Legacy Surveys shape_r"
    if row is None and p is not None and p.host.get("shape_r") is not None:
        row = p.host                          # the Tractor source hostsed.assemble matched at the host position
    if row is None or _f(row.get("shape_r")) is None:
        return None
    return (str(row.get("type", "")).strip(), float(row.get("shape_r")), _f(row.get("shape_e1")) or 0.0, _f(row.get("shape_e2")) or 0.0,
            _f(row.get("sersic")) if _f(row.get("sersic")) is not None else np.nan, float(row.get("ra")), float(row.get("dec")), src, None)


def _site(d, hd, row, p, sn_ra, sn_dec, z_hel, z_cmb, pos_err, mode):
    from . import hostparams as HP
    has_sn = sn_ra is not None and sn_dec is not None
    dist = p.host.get("distance") if p is not None else None
    zk = _f(z_cmb)
    if dist:
        from . import bigphot
        zk = bigphot.z_cmb_for_distance(dist["mpc"], _f(z_hel) or 0.0)
    kpa = float(sky.COSMO.kpc_per_arcsec(zk))
    e_dist = dist["err_mpc"] / dist["mpc"] if dist else (_flow_errors(d, zk)[0] if np.isfinite(kpa) else np.nan)
    # A spectrum found after the match can change z. A measured distance can supersede z even without an ellipse.
    sep = _f(d.get("host_sep_arcsec"))
    if has_sn and sep is not None and np.isfinite(kpa):
        e_sep = _f(d.err("host_sep_arcsec")) or 0.0
        d.put("host_sep_kpc", sep * kpa, kpa * math.hypot(e_sep, sep * e_dist), "kpc", "find_host",
              "projected separation at the host distance" if dist else "projected separation at the adopted CMB redshift")
    elif has_sn and sep is not None:
        d.values.pop("host_sep_kpc", None)
    if mode == "full" and not (p is not None and p.checks.get("method") == "bigphot"):
        h = hd["decision"].host
        _sersic(d, h.ra, h.dec, zk)
    el = _ellipse(hd, row, p)
    if el is None:
        d.ask("host", "host size", NONE, "no catalogue or image shape for the host")
        return
    typ, r_half, e1, e2, sersic, hra, hdec, src, r_err = el
    big = src.startswith("image")
    d.put("host_model", typ if not big else "ellipse", source="Legacy Surveys Tractor" if not big else "bigphot", note="PSF/REX/EXP/DEV/SER" if not big else "catalogued axis ratio and angle")
    if typ in ("PSF", "DUP", "") or r_half <= 0:
        d.ask("host", "host size", NONE, f"host model {typ} has no measured size")
        return
    e_radius = r_err / r_half if r_err is not None and r_err > 0 else np.log(10) * .075
    d.put("host_re_arcsec", r_half, r_half * e_radius, "arcsec", src, "half-light semi-major axis")
    d.put("host_size_source", "images" if big else "catalogue", source=src)
    logm = _f(d.get("host_logm", None))
    try:
        pp = HP.sn_position(sn_ra if has_sn else hra, sn_dec if has_sn else hdec, hra, hdec, typ, r_half, e1, e2, sersic, zk, logm,
                            sigma_pos_arcsec=pos_err if _f(pos_err) is not None else 0.3, sigma_logre=e_radius / np.log(10),
                            sigma_e=0.03, n_mc=300).iloc[0]
    except (ValueError, TypeError, KeyError) as e:
        d.ask("host", "supernova position", FAILED, f"{type(e).__name__}: {e}")
        return
    if _f(pp.re_kpc) is None:
        d.ask("host", "physical size", NOT_ASKED, "no usable redshift or distance: kpc sizes need one")
    else:
        d.put("host_re_kpc", pp.re_kpc, pp.re_kpc * math.hypot(e_radius, e_dist), "kpc", src,
              "half-light semi-major axis; " + ("" if big else "error 0.075 dex (Tractor vs Euclid, z < 0.1) and ") +
              ("at the measured distance, with its error" if dist else "redshift error and 300 km/s of peculiar velocity"))
    d.put("host_q", pp.q, None, "", "catalogued ellipse" if big else "Legacy Surveys shape_e1/e2", "axis ratio; no error")
    if bool(HP.is_disc([typ], [sersic], [pp.q], [r_half])[0]) and not big:
        i, _ = HP.inclination(pp.q)
        d.put("host_inclination_deg", float(i), None, "deg", "hostparams.inclination", "thin disc q0 0.2; no error (q's error not propagated)")
    if not has_sn:
        return
    d.ask("host", "supernova position", FOUND, "hostparams.sn_position")
    note = "errors: SN position, half-light radius" + (" (image)" if big else " 0.075 dex (Euclid check)") + ", e1/e2 0.03 (assumed)"
    d.put("sn_d_dlr", pp.d_dlr, pp.get("d_dlr_err"), "", "hostparams.sn_position", note)
    d.put("sn_r_kpc", pp.r_sn_kpc, math.hypot(_f(pp.get("r_sn_kpc_err")) or 0.0, pp.r_sn_kpc * e_dist), "kpc", "hostparams.sn_position",
          "semi-major axis of the ellipse through the supernova: the radius in the plane of a disc seen at an angle; distance error included")
    d.put("sn_light_inside", pp.light_inside, pp.get("light_inside_err"), "", "hostparams.sn_position",
          "share of host light inside the SN's ellipse" + (" (exponential profile assumed)" if big else ""))
    if bool(pp.measured):
        d.put("sn_angle_major_deg", pp.angle_major, pp.get("angle_major_err"), "deg", "hostparams.sn_position", "0 = along the major axis")
    if logm is not None and "v_sn" in pp and _f(pp.v_sn) is not None:
        # The mass error already includes D^2. The same distance sets R, so M/R scales with D, not D^2 (with a redshift: D_L^2 / D_A).
        sigma_m = _f(d.err("host_logm")) or 0.1
        fit = d.extra.get("host_fit", {})
        distance_m = _f(fit.get("dist_dex_in_mass") if fit else d.extra.get("host_colour_fit", {}).get("sig_dist")) or 0.
        _, lum, ratio = (0., 2., 1.) if dist or not np.isfinite(kpa) else _flow_errors(d, zk)
        shared = np.log(10) * distance_m * ratio / lum
        sm = .5 * math.hypot(np.log(10) * math.sqrt(max(0., sigma_m**2 - distance_m**2)), shared)
        d.put("v_esc_sn", pp.v_sn, math.hypot(_f(pp.get("v_sn_err")) or 0, pp.v_sn * sm), "km/s", "hostparams.sn_position / measure.escape_speed",
              "stars only (no dark matter or gas); error includes the shared distance of mass and size")
        d.put("v_esc_re", pp.v_re, pp.v_re * math.hypot(sm, .5 * e_radius), "km/s", "measure.escape_speed",
              "at one half-light radius; error from mass and angular size, including their common distance")


def _sersic(d, ra, dec, z):
    """full mode: one Sersic profile fitted to the Legacy Surveys images (morph.from_legacy), beside the catalogue size."""
    from . import morph
    try:
        m = morph.from_legacy(ra, dec)
    except SourceDown as e:
        d.ask("host", "Sersic fit on images", FAILED, e)
        return
    except Exception as e:
        d.ask("host", "Sersic fit on images", FAILED, f"{type(e).__name__}: {e}")
        return
    re, edex = _f(m.get("re_arcsec")), _f(m.get("re_err_total_dex")) or _f(m.get("re_err_dex"))
    if m.get("status") in ("failed", "unresolved") or re is None:
        d.ask("host", "Sersic fit on images", NONE, f"{m.get('status', 'no fit')}: {'; '.join(str(x) for x in m.get('flags', []))[:150]}")
        return
    d.ask("host", "Sersic fit on images", FOUND, f"bands {m.get('bands_used', '')}, PSF from {m.get('psf_source', '')}")
    d.put("host_re_sersic_arcsec", re, re * np.log(10) * edex if edex else None, "arcsec", "morph.from_legacy",
          f"half-light semi-major axis of one Sersic profile, n = {_f(m.get('n')) or np.nan:.1f}; status {m.get('status', '')}")


def body(d, hd, sn_ra, sn_dec, z_hel, z_cmb, pos_err, mode="standard"):
    """Photometry, mass, star formation, age, size and the supernova's place for the host in hd (dossier._host's dict, or
    given_host(ra, dec)).  sn_ra, sn_dec None: the galaxy alone.  Writes into the Dossier d; never raises for a failed archive."""
    if mode not in MODES:
        raise ValueError(f"mode: one of {MODES}")
    row, h = _tractor_row(hd), hd["decision"].host
    if mode == "quick" and h.catalog == "given":
        row = _row_at(d, h.ra, h.dec)
    zok = _f(z_hel) is not None and z_hel > 0
    if zok and _f(z_cmb) is None:
        z_cmb = frames.zcmb(z_hel, h.ra, h.dec)
    quick, quick_failed = None, False
    try:
        if row is not None and zok:
            quick = _quick(d, row, z_hel, z_cmb)
    except (SourceDown, sedgrids.Missing) as e:
        d.ask("host", "colour mass", FAILED, e)
        quick_failed = True
    p = o = None
    if mode != "quick":
        p, o = _sed(d, h, z_hel, z_cmb)
    if "host_logm_grade" not in d.values:            # quick mode, or the photometry archives failed: the colour mass stands in
        if quick is not None:
            nearby = (_f(row.get("shape_r")) or 0) > 20 or z_hel < 0.003
            why = ("large nearby galaxy: the catalogue often splits it, so this mass can be far too small; run mode 'standard'" if nearby
                   else "colour mass from one catalogue row, no SED fit")
            if _grade_put(d, "host_logm", quick["logm"], quick["sig_total"], "log10 Msun", "measure.mass_from_tractor (Legacy Surveys)",
                          "Taylor+11 g-i colour mass, Chabrier IMF", "bad" if nearby and mode == "quick" and (_f(row.get("shape_r")) or 0) > 60 else "weak", why):
                _above(d, quick["logm"], quick["sig_total"], "taylor11")
            d.ask("host", "stellar mass", FOUND, f"colour mass, bands {quick['bands']}")
        elif mode == "quick" and not quick_failed:
            d.ask("host", "stellar mass", NONE if zok else NOT_ASKED, "no Legacy Surveys row with the bands for a colour mass" if zok else "no redshift")
    elif quick is not None and _f(d.get("host_logm", None)) is not None and abs(d.get("host_logm") - quick["logm"]) > 0.5:
        d.notes.append(f"the catalogue colour mass ({quick['logm']:.2f}) and the SED mass ({d.get('host_logm'):.2f}) differ by more than 0.5 dex: "
                       "the catalogue row is probably a piece of the galaxy; host_logm is the one to use")
    try:
        _site(d, hd, row, p, sn_ra, sn_dec, z_hel, z_cmb, pos_err, mode)
    except SourceDown as e:
        d.ask("host", "host size", FAILED, e)
    return p, o


# ------------------------------------------------------------------ spectra
def _order(rows):
    r = rows.copy()
    r["z_ok"], r["flux_calibrated"] = positive_flag(r.z_ok), positive_flag(r.flux_calibrated)
    return r.sort_values(["z_ok", "flux_calibrated", "snr", "sep_arcsec"], ascending=[False, False, False, True])


def _sfr_error(d, sigma, z_cmb):
    """Add the shared log(D^2) error once, after combining spectra or making the fibre correction."""
    distance = _f(d.extra.get("host_fit", {}).get("dist_dex_in_mass"))
    if distance is None and _f(d.get("host_distance_mpc")):
        if _f(d.err("host_distance_mpc")) is not None:
            distance = 2 * d.err("host_distance_mpc") / d.get("host_distance_mpc") / np.log(10)
    elif distance is None and (_f(z_cmb) or 0) > 0:
        distance = _flow_errors(d, z_cmb)[1] / np.log(10)
    if distance is None or _f(sigma) is None:
        return sigma, "; distance error unavailable"
    return math.hypot(sigma, distance), "; includes the shared distance error"


def _combined_values(d, best, use, z_cmb):
    """Store distinct apertures, with one summary value per quantity and region for the short card."""
    from .hostspectra import PER_APERTURE
    rank = {f"{r.survey}:{r.id}": i for i, r in enumerate(use.sort_values("snr_per_A", ascending=False).itertuples())}
    details, chosen = [], {}
    for b in best.itertuples():
        hit = next(((kk, u) for q, kk, u in SPEC_KEYS if q == b.quantity), None)
        region = b.represents.partition(" (aperture radius ")[0]
        if hit is None or _f(b.value) is None or b.flag == "bad" or region not in REGION:
            continue
        key = f"hostspec_{hit[0]}{REGION[region]}"
        ids = list(getattr(b, "used", ()))
        err, extra = _sfr_error(d, b.err, z_cmb) if b.quantity == "log_sfr_ha_ap" else (b.err, "")
        if b.quantity in PER_APERTURE:
            details.append(dict(region=region, quantity=b.quantity, apertures_arcsec=b.apertures, value=b.value, err=err,
                                unit=hit[1], used=ids, flag=b.flag, contradictions=b.contradictions))
        priority = min((rank.get(name, len(rank)) for name in ids), default=len(rank))
        if key in chosen and chosen[key][0] <= priority:
            continue
        aps = ", ".join(f"{a:g}\"" for a in sorted({float(x) for x in (b.apertures or []) if _f(x) is not None}))
        note = f"{region}, {int(b.n)} spectr{'um' if b.n == 1 else 'a'}" + (f", aperture radius {aps}" if aps else "")
        if b.flag == "check":
            note += "; flagged: see hostspec_flags"
        if b.contradictions:
            note += f"; spectra contradict each other: {b.contradictions}"
        chosen[key] = (priority, b.value, _f(err), hit[1], note + extra)
    for key, (_, value, err, unit, note) in chosen.items():
        d.put(key, float(value), err, unit, "hostspectra.combine", note)
    if details:
        d.put("hostspec_by_aperture", details, source="hostspectra.combine",
              note="Radii in arcsec. Each summary uses the aperture of the highest-S/N spectrum contributing to that quantity.")


def spectra(d, hd, sn_ra, sn_dec, z_hel, z_cmb, ebv_sf11, templates=None, mode="standard", z_err=None):
    """Every public spectrum of the host (hostspectra.search, radius 3"), downloaded and measured the same way, one combined
    value per quantity for the centre; cubes are listed with their size.  With an SDSS 3" fibre of a star-forming centre:
    the whole galaxy's Halpha SFR (fibre_to_total) and a joint age fit of the fibre's photometry and indices."""
    from . import hostspec as H
    from . import hostspectra as HSP
    if hd is None or hd["decision"].host is None:
        d.ask("hostspec", "search", NOT_ASKED, "no host")
        return None
    h = hd["decision"].host
    has_sn = sn_ra is not None and sn_dec is not None
    try:
        rows = HSP.search(h.ra, h.dec, radius=3.0, sn=(sn_ra, sn_dec) if has_sn else None)
    except SourceDown as e:
        d.ask("hostspec", "search", FAILED, e)
        return None
    down = rows.attrs.get("down", {}) or {}
    for s, why in (down.items() if isinstance(down, dict) else [(x, "archive down") for x in down]):
        d.ask("hostspec", str(s), FAILED, why)
    asked = [str(s) for s in rows.attrs.get("asked", []) or []]
    named = {"SDSS": ("SDSS", "BOSS", "eBOSS"), "DESI": ("DESI",), "LAMOST": ("LAMOST",), "MaNGA": ("MaNGA",), "CALIFA": ("CALIFA",), "MUSE": ("MUSE",), "NED": ("NED",)}
    rest = {x for v in named.values() for x in v}
    for s in asked:
        if s not in down:
            sv = rows.survey.astype(str) if len(rows) else []
            n = int(sum((x in named[s]) if s in named else (x not in rest) for x in sv))
            d.ask("hostspec", s, FOUND if n else NONE, f"{n} spectra or cubes" if n else "nothing within 3\" of the host centre (cubes: none covering it or the supernova)")
    if not len(rows):
        if not asked:
            d.ask("hostspec", "search", NONE, "no public spectrum within 3\" of the host centre and no cube covering it or the supernova")
        return None
    cubes, one = rows[rows.kind == "ifu"], _order(rows[rows.kind != "ifu"])
    if len(cubes):
        d.put("hostspec_cubes", [dict(survey=str(r.survey), id=str(r.id), size_mb=_f(r.size_mb), covers_sn=bool(r.covers_sn) if has_sn else None) for r in cubes.itertuples()],
              source="hostspectra.search", note="IFU cubes, not downloaded: hostspectra.site(row, sn_ra, sn_dec, z, max_mb=...) measures the supernova site")
    d.put("hostspec_list", [dict(survey=str(r.survey), id=str(r.id), sep=round(float(r.sep_arcsec), 2), aperture=_f(r.aperture_arcsec), snr=_f(r.snr), z=_f(r.z),
                                 z_ok=bool(r.z_ok), calibrated=bool(r.flux_calibrated)) for r in one.itertuples()], source="hostspectra.search",
          note=f"every public spectrum within 3\" of the host centre, up to {MAX_SPECTRA} measured")
    if not len(one):
        return None
    tabs = []
    for r in one.head(MAX_SPECTRA).to_dict("records"):
        try:
            tabs.append(HSP.fetch(r))
        except (SourceDown, ValueError, OSError, KeyError) as e:
            d.ask("hostspec", f"{r['survey']} {r['id']}", FAILED, f"spectrum file: {type(e).__name__}: {e}")
    if not tabs:
        return None
    method = "auto" if mode == "full" else "nnls"
    # Keep each spectrum's own wavelength redshift so another galaxy can still be recognised.
    # The luminosity distance, however, must be on the same scale as the host photometry.
    dist_mpc = _f(d.get("host_distance_mpc"))
    fitted_z = _f(d.extra.get("host_fit", {}).get("z_cmb_equiv"))
    if fitted_z is not None:
        z_cmb = fitted_z
    elif dist_mpc is not None and _f(z_hel) is not None:
        from . import bigphot
        z_cmb = bigphot.z_cmb_for_distance(dist_mpc, z_hel)
    elif _f(z_cmb) is None:
        z_cmb = frames.zcmb(z_hel, h.ra, h.dec) if _f(z_hel) is not None else None
    try:
        m = HSP.measure(tabs, z=None, z_cmb=z_cmb, ebv_mw=_f(ebv_sf11), templates_file=templates or "emiles", method=method,
                        n_draws=10, host=(h.ra, h.dec), sn=(sn_ra, sn_dec) if has_sn else None)
    except Exception as e:
        d.ask("hostspec", "measure", FAILED, f"{type(e).__name__}: {e}")
        return None
    d.extra["hostspec"] = m
    # A failed measurement (e.g. no archive redshift) keeps its ID and flags, but has no region or class.
    use = m[m.represents.notna()] if "represents" in m else m.iloc[:0]
    # a spectrum at another redshift than the adopted one is another object (or the host is not this galaxy): kept in the list, not combined
    from .hosts import z_tolerance
    if _f(z_hel) is not None and "z" in m:
        dz = _f(z_err) or 0.0                 # beyond 3 z_err it is another object; a photometric redshift allows more than z_tolerance
        tol = max(0.002, float(z_tolerance(dz or np.nan)), 3 * dz)
        off = use[(use.z.astype(float) - z_hel).abs() > tol]
        for r in off.itertuples():
            d.notes.append(f"the {r.survey} spectrum at the host position has z {float(r.z):.5f}, the adopted z is {z_hel:.5f}: not combined "
                           "(another object on the line of sight, or the adopted redshift or host is wrong)")
            if "log_sfr_ha_ap" in m:
                m.at[r.Index, "log_sfr_ha_ap_flag"] = "bad"
                bad = HSP.flag("log_sfr_ha_ap", "different_redshift", f"{r.survey} {r.id}: the host distance does not apply", "bad")
                m.at[r.Index, "flags"] = (r.flags if isinstance(r.flags, list) else []) + [bad]
        use = use.drop(index=off.index)
        # allowed by the error of a photometric redshift only: line ratios and indices stand, a luminosity at the adopted distance does not
        far = use[(use.z.astype(float) - z_hel).abs() > max(0.002, float(z_tolerance(dz or np.nan)))]
        for r in far.itertuples():
            d.notes.append(f"the {r.survey} spectrum of the host gives z {float(r.z):.5f}, the adopted z is {z_hel:.5f} +- {dz:.3g}: run again with the spectrum's redshift")
            if "log_sfr_ha_ap" in use:
                use = use.copy()
                use.loc[r.Index, "log_sfr_ha_ap"] = np.nan
        if dz > 0.02 and len(use) and use.z.max() - use.z.min() > 0.002:
            d.notes.append("host spectrum redshifts disagree and the adopted one is too uncertain to choose: spectra not combined")
            use = use.iloc[:0]
    elif "z" in use and use.z.max() - use.z.min() > 0.002:
        d.notes.append("host spectrum redshifts disagree and there is no adopted redshift: spectra not combined")
        use = use.iloc[:0]
    said = [f"{x['what']}: {x['text']}" for r in m.itertuples()
            for x in (r.flags if isinstance(getattr(r, "flags", None), list) else [])
            if x["level"] in ("check", "bad") or x.get("code") == "z_cmb_not_given"]
    if said:
        d.put("hostspec_flags", list(dict.fromkeys(said)), source="hostspectra.measure", note="flags from the measured and rejected spectra")
    if not len(use):
        d.ask("hostspec", "measure", NONE, "no usable spectrum at the host redshift")
        return m
    # the catalogued centre of a big galaxy is not known to an arcsecond: a spectrum within a tenth of the half-light radius is the centre
    re = _f(d.get("host_re_arcsec", None))
    if re is not None and "sep_centre_arcsec" in use:
        near = (use.represents == "off-centre") & (use.sep_centre_arcsec.astype(float) <= 0.1 * re)
        if near.any():
            use = use.copy()
            use.loc[near, "represents"] = "centre"
    c = use[use.represents == "centre"]
    bestrow = (c if len(c) else use).sort_values("snr_per_A", ascending=False).iloc[0]
    tb = next((t for t in tabs if str(t.attrs.get("id")) == str(bestrow.id) and str(t.attrs.get("survey")) == str(bestrow.survey)), None)
    if tb is not None and _f(bestrow.z) is not None:
        d.extra["hostspec_plot"] = (tb, float(bestrow.z), f"{bestrow.survey} {bestrow.id}")
    d.put("hostspec_file", f"{bestrow.survey} {bestrow.id}", source=str(bestrow.survey),
          note=f"best of {len(use)} measured; aperture radius {_f(bestrow.aperture_arcsec) or np.nan:.2g}\", S/N {_f(bestrow.snr_per_A) or np.nan:.1f} per A, "
               f"starlight removed with {bestrow.continuum_method}")
    known = (c if len(c) else use)
    known = known[known["class"].astype(str) != "unknown"].sort_values("snr_per_A", ascending=False)
    if len(known):
        k = known.iloc[0]
        others = sorted(set(known["class"].astype(str)) - {str(k["class"])})
        d.put("hostspec_class", str(k["class"]), source="hostspectra.measure",
              note=f"from {k.survey} {k.id}" + (f"; other spectra say {', '.join(others)} (different apertures or noise)" if others else ""))
        d.put("hostspec_bpt", str(k.bpt), source="hostspec.classify")
        d.put("hostspec_whan", str(k.whan), source="hostspec.classify")
    else:
        d.put("hostspec_class", "unknown", source="hostspectra.measure", note="no spectrum is good enough to tell")
    try:
        best = HSP.combine(use)
    except Exception as e:
        d.ask("hostspec", "combine", FAILED, f"{type(e).__name__}: {e}")
        return m
    d.extra["hostspec_best"] = best
    _combined_values(d, best, use, z_cmb)
    for end, what in (("lower", "95 % LOWER limit, no dust correction: Halpha is seen, Hbeta is not, so the dust is unknown"), ("upper", "95 % UPPER limit for no dust: Halpha below S/N 3")):
        q = f"log_sfr_ha_ap_{end}"
        for r in use[use[q].notna()].sort_values("snr_per_A", ascending=False).itertuples() if q in use else ():
            if getattr(r, "log_sfr_ha_ap_flag", "") == "bad":
                continue
            at = REGION.get(r.represents)
            if at is not None and not {f"hostspec_log_sfr_ha_ap{at}", f"hostspec_{q}{at}"} & set(d.values):            # a measured rate goes before a limit, the best spectrum before the others
                note = what
                if end == "upper" and str(getattr(r, "log_sfr_ha_ap_limit_kind", "")) == "agn_halpha":
                    note = "Conditional UPPER limit for AGN or composite gas if young stars power all Balmer-corrected Halpha"
                d.put(f"hostspec_{q}{at}", float(getattr(r, q)), None, "log10 Msun/yr", "hostspectra.measure", f"{note}; {r.survey} {r.id}, inside the aperture only")
    if has_sn and len(c) and _f(bestrow.aperture_arcsec) is not None:
        sep_sn = float(sky.separation(sn_ra, sn_dec, float(bestrow.ra), float(bestrow.dec))) if _f(getattr(bestrow, "ra", None)) is not None else _f(bestrow.sep_sn_arcsec)
        if sep_sn is not None:
            d.put("hostspec_sn_light_in_fibre", round(float(H.fibre_capture(sep_sn, float(bestrow.aperture_arcsec))), 4), None, "", "hostspec.fibre_capture",
                  f"share of a point source at the SN position ({sep_sn:.1f}\" from the aperture centre) that the aperture collects, 1.5\" seeing")
    sd = c[(c.survey.astype(str) == "SDSS") & (c.aperture_arcsec.astype(float).sub(1.5).abs() < 0.05) & c.flux_calibrated.astype(bool)] if len(c) else c
    if len(sd):
        try:
            _fibre(d, h, sd.sort_values("snr_per_A", ascending=False).iloc[0], z_hel, z_cmb)
        except SourceDown as e:
            d.ask("hostspec", "SDSS fibre photometry", FAILED, e)
        except Exception as e:
            d.ask("hostspec", "fibre to whole galaxy", FAILED, f"{type(e).__name__}: {e}")
    return m


def _flux(T, bands):
    for b in bands:
        r = T[(T.band == b) & (T.status == "ok")]
        if len(r) and _f(r.flux.iloc[0]) is not None and r.flux.iloc[0] > 0:
            return float(r.flux.iloc[0])
    return None


def _fibre(d, h, row, z_hel, z_cmb):
    """From one SDSS 3" fibre spectrum of the centre: the whole galaxy's Halpha SFR and gas O/H at R_e (fibre_to_total), and
    the centre's age from the fibre's own photometry fitted together with the spectrum's indices."""
    from . import hostsed
    from . import hostspectra as HSP
    p = d.extra.get("host_phot")
    try:
        fp = hostsed.fibre_photometry(h.ra, h.dec)
    except ValueError as e:
        d.ask("hostspec", "SDSS fibre photometry", NONE, str(e))
        return
    d.ask("hostspec", "SDSS fibre photometry", FOUND, "fiberFlux ugriz (SkyServer)")
    tot_r = _flux(p.table, ("decam_r", "bass_r", "ps1_r", "sdss_r")) if p is not None else None
    tot_g = _flux(p.table, ("decam_g", "bass_g", "ps1_g", "sdss_g")) if p is not None else None
    fib_r, fib_g = _flux(fp.table, ("sdss_r",)), _flux(fp.table, ("sdss_g",))
    if tot_r and fib_r and str(row["class"]) not in ("unknown",):
        frac = fib_r / tot_r
        col = None
        if tot_g and fib_g and tot_r > fib_r and tot_g > fib_g:
            col = -2.5 * math.log10((tot_g - fib_g) / (tot_r - fib_r))
        re = _f(d.get("host_re_arcsec", None))
        t = HSP.fibre_to_total(row, frac, colour_out=col, r_ap_over_re=1.5 / re if re else None)
        d.put("hostspec_fibre_light_fraction", frac, None, "", "SDSS fiberFlux_r / the host's total r", "share of the galaxy's r light inside the 3\" fibre")
        if _f(t.get("log_sfr_total")) is not None and t.get("log_sfr_total_flag", "ok") != "bad":
            err, extra = _sfr_error(d, t.get("log_sfr_total_err"), z_cmb)
            d.put("host_log_sfr_halpha", t["log_sfr_total"], err, "log10 Msun/yr", "hostspectra.fibre_to_total",
                  "the fibre's Balmer-corrected Halpha carried to the whole galaxy (held-out scatter 0.22 dex, in the error)" + extra
                  + ("; little light in the fibre: likely 0.15-0.2 dex low" if frac < 0.07 else ""))
        elif t.get("log_sfr_total_flag") == "bad" or _f(t.get("log_sfr_total")) is None:
            why = "; ".join(f["text"] for f in t.get("flags", []) if f.get("level") == "bad")[:200]
            d.ask("hostspec", "fibre to whole galaxy", NONE, why or f"centre is {row['class']}: its Halpha does not give a star-formation rate")
        if _f(t.get("oh_re")) is not None and t.get("oh_re_flag", "ok") != "bad":
            d.put("hostspec_oh_re", t["oh_re"], t.get("oh_re_err"), "12+log O/H", "hostspectra.fibre_to_total", "PP04 O3N2 moved from the fibre to one half-light radius with a mean gradient")
    idx = {k: (float(row[c]), float(row[c + "_err"])) for k, c in (("Dn4000", "dn4000_raw"), ("HdA", "hda_raw"), ("MgFe", "mgfe_raw"))
           if _f(row.get(c)) is not None and _f(row.get(c + "_err")) is not None and str(row.get(c + "_flag", "ok")) != "bad"}
    z = _f(row.get("z")) or z_hel
    if len(idx) >= 2 and _f(z) is not None:
        try:
            o = hostsed.fit(fp, z, z_cmb if _f(z_cmb) is not None else frames.zcmb(z, h.ra, h.dec), indices=idx,
                            sigma_kms=_f(row.get("sigma_star")), z_prior_logm=_f(d.get("host_logm", None)))
        except ValueError as e:
            d.ask("hostspec", "fibre age fit", NONE, str(e))
            return
        o = o[0] if isinstance(o, tuple) else o
        lo, hi = o.get("log_age_lw_p16_tot", o.get("log_age_lw_p16")), o.get("log_age_lw_p84_tot", o.get("log_age_lw_p84"))
        g = o.get("grade_log_age_lw", "ok")
        _grade_put(d, "hostspec_log_age_lw_fibre", o.get("log_age_lw_p50"), 0.5 * (hi - lo) if _f(lo) is not None and _f(hi) is not None else None, "log10 Gyr",
                   "hostsed.fit(fibre photometry + indices)", f"light-weighted age of the centre (3\" fibre): ugriz fibre fluxes with {', '.join(idx)}", g,
                   _why(o.get("flags", [])) if g == "bad" else _why(o.get("flags", []), ("age_prior",), ("check",)))


# ------------------------------------------------------------------ one call
def host(name=None, ra=None, dec=None, z=None, z_err=None, at_host=False, mode="standard", templates=None, refresh=False, photo_z=False):
    """Dossier of the host alone (steps name, dust, host, hostspec; no light curve, no supernova spectra).
    name: a supernova's name; or ra, dec of the supernova; or, with at_host=True, of the galaxy itself.  z heliocentric.
    photo_z: where nothing gives a redshift, use the photometric one of a firm host, under keys of its own (see dossier.build)."""
    from . import dossier as D
    return D.build(name, ra, dec, z, z_err, templates=templates, refresh=refresh, parts=("name", "dust", "host", "hostspec"), host_mode=mode, at_host=at_host, photo_z=photo_z)


def candidate_masses(c, outdir, workers=1, mode="standard", photo_z=True, **kw):
    """The stellar mass of every galaxy in hosts.candidate_table, by the same route as a card: `c` with logm, logm_err, logm_scale and logm_from added.

        c = hosts.candidate_table(query.find_hosts("sne.csv", "hosts.csv"))
        c = hostcard.candidate_masses(c, "masses")
        alt = hosts.alternatives(c, "logm", "logm_err", unseen="mass", zero=10)

    One dossier per galaxy goes to `outdir` (dossier.run_list with at_host: resumable, workers share the pace).  Each is measured at c.z.  A galaxy
    without one gets the spectrum at its centre or, with photo_z, its photometric redshift; logm_from says 'photo-z' then.
    nan where no usable mass came out, and where the card measured the brighter galaxy that a companion lies in (host_folded).  The hosts in doubt are
    often close pairs, for which the standard card gives no mass (bad grade); alternatives() counts what is lost.  mode 'quick' takes
    colour masses from catalogue rows: faster, fewer gaps, another scale (measure.MASS_SCALES).  Do not mix the two."""
    import pathlib

    import pandas as pd

    from . import dossier as D
    g = c[c.kind != "unseen"]
    c, out = c.assign(logm=np.nan, logm_err=np.nan, logm_scale="", logm_from=""), pathlib.Path(outdir)
    if not len(g):
        return c
    out.mkdir(parents=True, exist_ok=True)
    g[["name", "ra", "dec", "z"]].to_csv(out / "candidates.csv", index=False)
    D.run_list(out / "candidates.csv", out, workers=workers, at_host=True, host_mode=mode, photo_z=photo_z, **{"parts": ("name", "dust", "host"), **kw})
    m = pd.read_csv(out / "summary.csv", low_memory=False)              # one row per galaxy, in the order given
    other = m.host_folded.notna().to_numpy() if "host_folded" in m else np.zeros(len(m), bool)
    c.loc[g.index[other], "logm_from"] = "none: piece of a brighter galaxy"
    for tag, source in (("", "z"), ("_pz", "photo-z")):
        if f"host_logm{tag}" in m:
            v = pd.to_numeric(m[f"host_logm{tag}"], errors="coerce").to_numpy(float)
            e = pd.to_numeric(m.get(f"host_logm{tag}_err", np.nan), errors="coerce") if f"host_logm{tag}_err" in m else np.nan
            new = np.isfinite(v) & ~other & np.isnan(c.loc[g.index, "logm"].to_numpy(float))
            i = g.index[new]
            c.loc[i, "logm"], c.loc[i, "logm_err"], c.loc[i, "logm_from"] = v[new], np.broadcast_to(np.asarray(e, float), v.shape)[new], source
            c.loc[i, "logm_scale"] = m["host_logm_scale"].fillna("").to_numpy(str)[new] if tag == "" and "host_logm_scale" in m else "hostsed"
    return c

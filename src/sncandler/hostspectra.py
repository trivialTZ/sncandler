"""Every public spectrum of a host galaxy: find, download, measure the same way, combine, and say what each number stands for.

    rows = search(ra, dec, sn=(sn_ra, sn_dec))          # one row per public spectrum or cube; rows.attrs['down'] = archives that failed
    tabs = [fetch(r) for r in rows.itertuples() if r.kind != "ifu"]        # hostspec tables; cubes only with max_mb
    m = measure(tabs, z)                                 # one row per spectrum: lines, dust, SFR, metallicity, indices, ages, class
    best = combine(m)                                    # one value per quantity and per kind of region, with contradictions
    tot = fibre_to_total(m.iloc[0], 0.2, colour_out=0.55, r_ap_over_re=0.4)   # whole-galaxy SFR, gas O/H at R_e (SDSS fibre)
    s = site(row, sn_ra, sn_dec, z)                      # an IFU cube at the supernova

Sources (search) and what they hold.  Fibres: SDSS / BOSS / eBOSS DR17 (SkyServer SpecObj; spec-lite from the SAS), DESI DR1 and
EDR (NOIRLab SPARCL: find and retrieve over HTTP, JSON with the per-pixel LSF), LAMOST DR10 v2.0 (China-VO cone search; relative
flux), 6dFGS, 2dFGRS, GAMA DR4, OzDES DR2, SAMI DR3 aperture spectra and other AAT surveys (Data Central SSA; relative flux,
no variance).  IFU cubes (listed with size, downloaded only on request): MaNGA DR17 (SkyServer mangaDrpAll, SAS LOGCUBE),
CALIFA DR3 (VizieR J/A+A/594/A36, CAHA V500 cubes), MUSE (ESO archive TAP ObsCore).  Published slit spectra: NED (listed by
the NED name of the nearest galaxy).  Not here: SDSS-V DR19 (its CAS SpecObj holds the DR17 spectra; SDSS-V BOSS spectra are
mostly stars and quasars), SAMI cubes (Data Central needs the SAMI ID; the aperture spectra are listed).

What a number stands for (column `represents`): 'centre' (a fibre or aperture on the host centre: the light it holds is given
when known), 'whole galaxy' (an aperture holding most of the light, or fibre_to_total), 'supernova site' (an aperture on the
supernova), 'off-centre' (anything else).  combine never mixes these.

Units.  Line fluxes in the spectrum's flux unit x A (attrs['flux_unit'] erg/s/cm2/A or None = relative).
The measurement column flux_unit converts each line flux and its error to erg/s/cm2 (nan for relative flux).
EWs rest A, emission
positive; log SFR in Msun/yr (Kroupa, Kennicutt & Evans 2012) inside the aperture. For non-detections the 95 % limits without
dust correction are log_sfr_ha_ap_upper (Halpha not detected) or _lower (Halpha detected, Hbeta not). For AGN and composite
spectra _upper instead gives the conditional bound from attributing all Balmer-corrected Halpha to young stars,
marked log_sfr_ha_ap_limit_kind = 'agn_halpha'. log_sfr_ha_ap_unclipped lets the dust correction go
below zero with the noise (for means over many galaxies); E(B-V) mag (CCM89, Case B 2.86); 12+log O/H on
named calibrations; indices in rest-air A (Dn4000 dimensionless) at zero velocity dispersion and 2.51 A FWHM when a stellar
model exists (dn4000, hda, hbeta_abs, mgfe; the measured values as *_raw); ages log10 yr, [Z/H] dex, light-weighted over the
fitted range.  Every quantity q has q_err and q_flag (worst level of its flags); the flags column lists dict(what, code, text, level).

Starlight.  measure subtracts the stars before any line: pPXF with an SSP file when ppxf and a template file are available
(templates(...) says where, and downloads E-MILES on request), else hostspec.ssp_continuum (non-negative least squares on 52
FSPS templates; hostspec.ssp_mini builds that grid in the cache on first use, fetching 15 MB once: it is not shipped, see there;
if it cannot be had the lines are measured on a local continuum and the Balmer decrement and SFR are flagged bad).  Spectra without flux calibration get EWs, close line ratios, indices and ages,
but no Balmer decrement, SFR or Dn4000 that is trusted (flagged bad / check).

Checked on real spectra (tests/validate_hostspectra.py; docs/VALIDATION.md section 6):
  * SDSS against MPA-JHU (140 random galaxies, same spectra): log Ha/Hb +0.002 (NMAD 0.016) with pPXF, +0.009 (0.020)
    with the built-in fit, +0.128 (0.056) with a local continuum; [N II]/Ha +0.007, [O III]/Hb +0.007; Dn4000 -0.001;
    sigma - velDisp +4 km/s (9.6).  The built-in fit gives Hb 1.2 % below pPXF (E(B-V) +0.025 mag).
  * The same galaxy in SDSS (3") and DESI DR1 (1.5"), 339 pairs: Dn4000 -0.03 (0.11), log Ha/Hb +0.024 (0.057), [N II]/Ha
    -0.024 (0.050), age -0.03 (0.18), [Z/H] -0.01 (0.17), sigma (pPXF, 32 pairs) +3 km/s (12); FLOOR chosen on half.
  * DESI against FastSpecFit DR1 (140, same spectra): Ha flux -0.019 dex (0.026), log Ha/Hb -0.010 (0.038).
  * SDSS fibre against MaNGA (24 cubes, 1.5" radius at the fibre): Dn4000 +0.04 (0.06), sigma -9 km/s, log Ha/Hb +0.008.
  * fibre_to_total against MaNGA Pipe3D totals: see that function.
"""
from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import hostspec as H
from . import _env, query, sky
from ._arrays import floats
from ._redshifts import Z_MIN, positive_flag
from .query import SourceDown

SKYSERVER = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
SDSS_SAS = ("https://data.sdss.org", "https://dr17.sdss.org")
SPARCL = "https://astrosparcl.datalab.noirlab.edu/api"
DATACENTRAL = "https://datacentral.org.au/vo/ssa/query"
LAMOST = "https://www.lamost.org/dr10/v2.0"
ESO_TAP = "https://archive.eso.org/tap_obs/sync"
CALIFA = "https://califa.caha.es/FTP-PUB/reduced/{setup}/reduced_v2.2/{name}.{setup}.rscube.fits.gz"
MANGA_CUBE = "https://data.sdss.org/sas/dr17/manga/spectro/redux/v3_1_1/{plate}/stack/manga-{plateifu}-LOGCUBE.fits.gz"
MANGA_RADIUS = {19: 6.25, 37: 8.75, 61: 11.25, 91: 13.75, 127: 16.25}       # hexagon half-width, arcsec
MANGA_MB = {19: 35, 37: 60, 61: 95, 91: 140, 127: 200}                       # LOGCUBE.fits.gz, MB (approximate)
# Data Central collections: (survey, kind, fibre radius arcsec, wavelength frame, resolution R)
DC = {"6dfgs": ("6dFGS", "fibre", 3.35, "air", 1000.0), "2dfgrs": ("2dFGRS", "fibre", 1.05, "air", 1000.0),
      "gama": ("GAMA", "fibre", 1.0, "air", 1300.0), "ozdes": ("OzDES", "fibre", 1.05, "air", 1361.0),
      "sami": ("SAMI", "aperture", np.nan, "air", 4300.0), "wigglez": ("WiggleZ", "fibre", 1.05, "air", 1300.0),
      "2qz": ("2QZ", "fibre", 1.05, "air", 600.0), "2slaq": ("2SLAQ", "fibre", 1.05, "air", 1300.0)}
COLUMNS = ["survey", "release", "kind", "id", "ra", "dec", "sep_arcsec", "sep_sn_arcsec", "aperture_arcsec", "wave_min", "wave_max",
           "resolution", "snr", "z", "z_err", "z_ok", "primary", "flux_calibrated", "size_mb", "covers_centre", "covers_sn", "url", "access", "note",
           "coadd_id"]


def flag(what, code, text, level="note"):
    """One flag: dict(what, code, text, level); level 'note' | 'check' | 'bad' (bad = do not use the number)."""
    return dict(what=what, code=code, text=text, level=level)


# ------------------------------------------------------------------ HTTP POST with the query cache and its manners
def _post(url, body, check=None, timeout=60, suffix="json", refresh=False):
    """POST a JSON body; the reply is cached under the hash of URL + body in query.cache_dir(), checked before it is
    believed, and the host is spaced and marked down exactly as query.fetch does (SPARCL answers only POST)."""
    data = json.dumps(body, sort_keys=True).encode()
    host = urllib.parse.urlsplit(url).netloc
    path = query.cache_dir() / host / f"{hashlib.sha1(url.encode() + b'|' + data).hexdigest()}.{suffix}"
    if path.exists() and not (refresh or getattr(query._LOCAL, "refresh", False)):
        b = path.read_bytes()
        if not check or not check(b):
            return b
    if getattr(query._LOCAL, "cache_only", False):
        raise SourceDown(f"{host}: not in the cache")
    n_bad, t_bad = query._down.get(host, (0, 0.0))
    if n_bad >= query.DOWN_AFTER and time.time() - t_bad < query.DOWN_FOR:
        raise SourceDown(f"{host}: failed {n_bad} times in a row, not asked again for {query.DOWN_FOR:.0f} s")
    err, ours = "", False
    for k in range(2):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": query.AGENT, "Content-Type": "application/json"})
            with query._Slot(host):
                query._turn(host)
                with urllib.request.urlopen(req, timeout=timeout, context=query._tls()) as r:
                    b = r.read()
            err = check(b) if check else ""
            if not err:
                query._down.pop(host, None)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
                tmp.write_bytes(b)
                tmp.replace(path)
                with open(path.parent / "INDEX.jsonl", "a") as f:
                    f.write(json.dumps({"file": path.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "url": url, "post": body}) + "\n")
                return b
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError):
                e.close()
            err = f"{type(e).__name__}: {e}"
            ours = isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429
            if ours or "timed out" in str(e).lower():
                break
        time.sleep(1.5 * (k + 1))
    if not ours:
        query._down[host] = (n_bad + 1, time.time())
    raise SourceDown(f"{host}: {err[:200]}")


def _json_list(b):
    try:
        d = json.loads(b)
    except ValueError:
        return "not JSON: " + b[:120].decode("utf-8", "replace")
    return "" if isinstance(d, list) and d and isinstance(d[0], dict) and "HEADER" in d[0] else "unexpected SPARCL reply: " + b[:160].decode("utf-8", "replace")


def _sql(cmd, first):
    b = query.fetch(SKYSERVER, {"format": "csv", "cmd": cmd}, query._skyserver_check(first), suffix="csv", timeout=180)
    t = pd.read_csv(io.BytesIO(b), comment="#")
    if first not in t.columns:
        raise SourceDown(f"SkyServer reply missing column {first}")
    return t


def _votable(b):
    from astropy.io.votable import parse_single_table
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_single_table(io.BytesIO(b)).to_table(use_names_over_ids=True).to_pandas()


def _vot_ok(b):
    """The final status after TABLEDATA can supersede an earlier OK. Validate without building a tree."""
    from xml.parsers import expat

    root = None
    failure = ""

    def start(tag, attrs):
        nonlocal root, failure
        tag = tag.rsplit("}", 1)[-1].upper()
        if root is None:
            root = tag
        if tag in ("INFO", "PARAM"):
            a = {k.lower(): v.strip().upper() for k, v in attrs.items()}
            names = {a.get("name"), a.get("id")}
            if "ERROR" in names or ("QUERY_STATUS" in names and a.get("value") in ("ERROR", "OVERFLOW")):
                failure = "VOTable query failed or overflowed"

    parser = expat.ParserCreate(namespace_separator="}")
    parser.StartElementHandler = start
    try:
        parser.Parse(b, True)
    except expat.ExpatError as e:
        return f"incomplete or invalid VOTable: {e}"
    return failure if root == "VOTABLE" else "not a VOTable"


def _rows(t, **const):
    for k, v in const.items():
        t[k] = v
    for c in COLUMNS:
        if c not in t:
            t[c] = np.nan
    return t[COLUMNS]


# ------------------------------------------------------------------ sources
def _sdss(ra, dec, radius):
    t = _sql("SELECT specObjID, plate, mjd, fiberID, run2d, survey, instrument, ra, dec, z, zErr, zWarning, class, snMedian, sciencePrimary, wavemin, wavemax "
             f"FROM SpecObj WHERE {query._where(ra, dec, radius)} AND class <> 'STAR'", "plate")
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    boss = t.run2d.astype(str).str.startswith("v")
    t = t.assign(survey=np.where(boss, np.where(t.survey.astype(str).str.contains("eboss"), "eBOSS", "BOSS"), "SDSS"), release="DR17", kind="fibre",
                 id=[f"spec-{int(p):04d}-{int(m)}-{int(f):04d}" for p, m, f in zip(t.plate, t.mjd, t.fiberID)],
                 aperture_arcsec=np.where(boss, 1.0, 1.5), wave_min=t.wavemin, wave_max=t.wavemax, resolution=2000.0, snr=t.snMedian,
                 z_err=t.zErr, z_ok=t.zWarning == 0, primary=t.sciencePrimary == 1, flux_calibrated=True, size_mb=0.2, access="public",
                 url=[f"/sas/dr17/{'eboss' if bb else 'sdss'}/spectro/redux/{str(r).strip()}/spectra/lite/{int(p):04d}/spec-{int(p):04d}-{int(m)}-{int(f):04d}.fits"
                      for bb, r, p, m, f in zip(boss, t.run2d, t.plate, t.mjd, t.fiberID)],
                 note=["class " + str(c).strip() + ("" if w == 0 else f"; zWarning {w}") for c, w in zip(t["class"], t.zWarning)])
    return _rows(t)


def _sparcl_find(ra, dec, radius, releases=("DESI-DR1", "DESI-EDR")):
    a, b, c, d = query._box(ra, dec, radius)
    spans = [(0.0, 360.0)] if b - a >= 360 else [(a % 360, 360.0), (0.0, b % 360)] if a < 0 or b > 360 else [(a, b)]      # one RA range a request
    out = ["sparcl_id", "targetid", "ra", "dec", "redshift", "redshift_err", "redshift_warning", "spectype", "data_release", "survey", "program",
           "specprimary", "healpix", "wavemin", "wavemax"]
    rows = []
    for a, b in spans:
        body = {"outfields": out, "search": [["ra", f"{a:.6f}", f"{b:.6f}"], ["dec", f"{c:.6f}", f"{d:.6f}"], ["data_release"] + list(releases)]}
        rows += json.loads(_post(SPARCL + "/find/?limit=500", body, _json_list))[1:]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=out)


def _desi(ra, dec, radius):
    t = _sparcl_find(ra, dec, radius)
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    t = t[t.spectype.astype(str) != "STAR"].copy()
    t["sep"] = sky.separation(ra, dec, t.ra.to_numpy(float), t.dec.to_numpy(float))
    t = t[t.sep <= radius]
    t = t.assign(survey="DESI", release=t.data_release.str.replace("DESI-", ""), kind="fibre", id=t.sparcl_id, aperture_arcsec=H.FIBRE_RADIUS["desi"],
                 wave_min=t.wavemin, wave_max=t.wavemax, resolution=3000.0, z=t.redshift, z_err=t.redshift_err, z_ok=t.redshift_warning == 0,
                 primary=positive_flag(t.specprimary), flux_calibrated=True, size_mb=0.5, access="public", url=t.sparcl_id,
                 note=[f"targetid {x} {s}/{p} {c}" for x, s, p, c in zip(t.targetid, t.survey, t.program, t.spectype)])
    return _rows(t)


def _datacentral(ra, dec, radius):
    b = query.fetch(DATACENTRAL, {"POS": f"{query._ra(ra)},{dec:.6f}", "SIZE": f"{2 * radius / 3600:.6f}", "REQUEST": "queryData", "MAXREC": "500"}, _vot_ok, suffix="xml", timeout=90)
    t = _votable(b)
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    rows, combined = [], {}
    for r in t.itertuples():
        key = next((k for k in DC if str(r.obs_collection).lower().startswith(k)), None)
        sv, kind, ap, frame, R = DC.get(key, (str(r.obs_collection), "fibre", np.nan, "air", np.nan))
        sub = str(getattr(r, "dataproduct_subtype", "") or "")
        rows.append(dict(survey=sv, release=str(r.obs_collection), kind=kind, id=f"{r.target_name}:{sub}:{str(r.access_url).rsplit('IDX=', 1)[-1]}",
                         target_name=r.target_name,
                         ra=float(r.s_ra), dec=float(r.s_dec), aperture_arcsec=ap, wave_min=float(r.em_min) * 1e10, wave_max=float(r.em_max) * 1e10,
                         resolution=float(r.em_res_power) if np.isfinite(r.em_res_power) else R, snr=float(r.em_snr) if np.isfinite(r.em_snr) else np.nan,
                         z=float(r.redshift) if np.isfinite(r.redshift) and r.redshift > -1 else np.nan, z_ok=bool(np.isfinite(r.redshift) and r.redshift > -1),
                         primary=sub in ("combined", "") or kind == "aperture", flux_calibrated=False, size_mb=0.05, access="public", url=str(r.access_url),
                         note=f"{sub} {getattr(r, 'band_name', '') or ''} frame {frame}".strip()))
        if sub == "combined" and pd.notna(r.target_name) and str(r.target_name).strip():
            combined.setdefault((rows[-1]["release"], r.target_name), set()).add(rows[-1]["id"])
    for row in rows:
        parents = combined.get((row["release"], row["target_name"]), ())
        if not row["primary"] and len(parents) == 1:
            row["coadd_id"] = next(iter(parents))
            row["note"] += "; single epoch of a combined spectrum"
    return _rows(pd.DataFrame(rows))


def _lamost(ra, dec, radius):
    b = query.fetch(LAMOST + "/voservice/conesearch", {"ra": query._ra(ra), "dec": f"{dec:.6f}", "sr": f"{radius / 3600:.6f}"}, _vot_ok, suffix="xml", timeout=90)
    t = _votable(b)
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    low = {c.lower(): c for c in t}
    col = lambda n: t[low[n]] if n in low else pd.Series(np.nan, index=t.index)   # noqa: E731
    cls = col("class").astype(str)
    t = pd.DataFrame(dict(survey="LAMOST", release="DR10 v2.0", kind="fibre", id=pd.to_numeric(col("obsid"), errors="coerce").astype("Int64").astype(str), ra=col("ra").astype(float), dec=col("dec").astype(float),
                          aperture_arcsec=1.65, wave_min=3700.0, wave_max=9100.0, resolution=1800.0, snr=pd.to_numeric(col("snrr"), errors="coerce"),
                          z=pd.to_numeric(col("z"), errors="coerce"), z_err=pd.to_numeric(col("z_err"), errors="coerce"), z_ok=pd.to_numeric(col("z"), errors="coerce") > -1,
                          primary=True, flux_calibrated=False, size_mb=0.1, access="public", note="class " + cls))
    t = t[~cls.str.upper().str.startswith("STAR").to_numpy()]
    t["url"] = LAMOST + "/spectrum/fits/" + t.id
    return _rows(t)


def _manga(ra, dec, radius):
    t = _sql("SELECT plateifu, plate, ifudsgn, mangaid, objra, objdec, ifura, ifudec, ifudesignsize, nsa_z, z, drp3qual, rfwhm, mngtarg1, mngtarg3 FROM mangaDrpAll "
             f"WHERE {query._where(ra, dec, radius + 20.0, ('ifura', 'ifudec'))}", "plateifu")
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    size = t.ifudesignsize.astype(int).where(t.ifudesignsize > 0, (t.ifudsgn // 100).astype(int))
    t = t.assign(survey="MaNGA", release="DR17", kind="ifu", id=t.plateifu, ra=t.ifura, dec=t.ifudec, aperture_arcsec=size.map(MANGA_RADIUS),
                 wave_min=3622.0, wave_max=10354.0, resolution=2000.0, z=t.nsa_z.where(t.nsa_z > 0, t.z), z_ok=True, primary=t.drp3qual < 2 ** 30,
                 flux_calibrated=True, size_mb=size.map(MANGA_MB), url=[MANGA_CUBE.format(plate=int(p), plateifu=str(q).strip()) for p, q in zip(t.plate, t.plateifu)],
                 note=[f"{s} fibres, PSF FWHM {f:.1f}\"; drp3qual {q}" for s, f, q in zip(size, t.rfwhm, t.drp3qual)])
    t["access"] = [f"on request: {m:.0f} MB" for m in t.size_mb]
    return _rows(t)


def _califa(ra, dec, radius):
    t = query.vizier("J/A+A/594/A36", ra, dec, radius + 40.0, ("NAME", "ID", "RAJ2000", "DEJ2000", "V500", "V1200", "COMB"))
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    rows = []
    for r in t.itertuples():
        for setup in ("V500", "V1200", "COMB"):
            if str(getattr(r, setup, "")).strip():
                rows.append(dict(survey="CALIFA", release="DR3", kind="ifu", id=f"{r.NAME}.{setup}", ra=float(r.ra), dec=float(r.dec), aperture_arcsec=34.0,
                                 wave_min=3749.0 if setup != "V1200" else 3650.0, wave_max=7501.0 if setup != "V1200" else 4840.0,
                                 resolution=850.0 if setup == "V500" else 1650.0, z_ok=False, primary=setup == "V500", flux_calibrated=True, size_mb=80.0,
                                 url=CALIFA.format(setup=setup, name=str(r.NAME).strip()), access="on request: 80 MB",
                                 note="hexagon 74\" x 64\"; position from VizieR (1\" rounding)"))
    return _rows(pd.DataFrame(rows))


def _muse(ra, dec, radius, sn=None):
    pts = [(ra, dec)] + ([tuple(sn)] if sn is not None else [])
    cond = " OR ".join(f"INTERSECTS(CIRCLE('ICRS', {r:.6f}, {d:.6f}, {max(radius, 1.0) / 3600:.6f}), s_region) = 1" for r, d in pts)
    adql = ("SELECT dp_id, obs_id, access_url, access_estsize, s_ra, s_dec, s_fov, em_min, em_max, em_res_power, t_exptime, s_resolution, obs_release_date, "
            f"instrument_name, obstech, abmaglim FROM ivoa.ObsCore WHERE obs_collection = 'MUSE' AND dataproduct_type = 'cube' AND ({cond})")
    b = query.fetch(ESO_TAP, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                    query._csv_check("dp_id", "s_ra", "s_dec", "access_url"), suffix="csv", timeout=90)
    t = pd.read_csv(io.BytesIO(b))
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    t = t.assign(survey="MUSE", release="ESO Phase 3", kind="ifu", id=t.dp_id, ra=t.s_ra, dec=t.s_dec, aperture_arcsec=np.clip(t.s_fov * 1800.0, 3.0, 45.0),
                 wave_min=t.em_min * 1e10, wave_max=t.em_max * 1e10, resolution=t.em_res_power, z_ok=False, primary=True, flux_calibrated=True,
                 size_mb=t.access_estsize / 1024.0, url=t.access_url, note=[f"{o}; {e:.0f} s; image quality {s:.2f}\"; footprint {f * 3600:.0f}\"" for o, e, s, f in zip(t.obstech, t.t_exptime, t.s_resolution, t.s_fov)])
    t["access"] = [f"on request: {m:.0f} MB" for m in t.size_mb]
    return _rows(t)


def _ned(ra, dec, radius):
    t = query.tap("ned", "SELECT prefname, ra, dec, prefphytype FROM NEDTAP.objdir WHERE "
                  f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {query._ra(ra)}, {dec:.6f}, {max(radius, 3.0) / 3600:.6f})) = 1", "prefname")
    t = t[t.prefphytype.astype(str).str.strip().isin(["G", "QSO", "AGN"])] if len(t) else t      # not pairs or groups: their names hold no spectra
    if not len(t):
        return pd.DataFrame(columns=COLUMNS)
    t = t.assign(sep=sky.separation(ra, dec, t.ra.to_numpy(float), t.dec.to_numpy(float))).sort_values("sep")
    name = str(t.prefname.iloc[0]).strip()
    b = query.fetch("https://ned.ipac.caltech.edu/cgi-bin/NEDspectra", {"objname": name, "extend": "multi", "detail": "0", "preview": "0", "numpp": "50",
                    "refcode": "ANY", "bandpass": "ANY", "line": "ANY"}, lambda x: "" if b"Spectral data in NED" in x or b"No spectra" in x or b"no spectra" in x.lower() else "not a NED spectra page",
                    suffix="html", timeout=90).decode("utf-8", "replace")
    rows = []
    for blk in b.split("<tr>")[2:]:
        fit = re.search(r'href="([^"]+\.fits(?:\.gz)?)"', blk)
        if not fit:
            continue
        txt = " ".join(re.sub(r"<[^>]+>", " ", blk).split())
        ref = re.search(r"/spc1/\d{4}/([^/]+)/", fit.group(1))
        ap = re.search(r"(Slit|Fiber|Fibre|Aperture|Beam)[^0-9]*([0-9.]+)\s*(?:x\s*([0-9.]+))?\s*arcsec", txt, re.I)
        rng = re.search(r"([0-9]{3,5})\s*-\s*([0-9]{3,5})\s*A", txt)
        rows.append(dict(survey="NED", release=ref.group(1) if ref else "", kind="slit", id=fit.group(1).rsplit("/", 1)[-1], ra=float(t.ra.iloc[0]), dec=float(t.dec.iloc[0]),
                         aperture_arcsec=float(ap.group(2)) / 2 if ap else np.nan, wave_min=float(rng.group(1)) if rng else np.nan, wave_max=float(rng.group(2)) if rng else np.nan,
                         z_ok=False, primary=True, flux_calibrated=False, size_mb=0.1, url="https://ned.ipac.caltech.edu" + fit.group(1), access="public",
                         note=f"{name}: " + txt[:160]))
    return _rows(pd.DataFrame(rows)) if rows else pd.DataFrame(columns=COLUMNS)


SOURCES = {"SDSS": _sdss, "DESI": _desi, "DataCentral": _datacentral, "LAMOST": _lamost, "MaNGA": _manga, "CALIFA": _califa, "MUSE": _muse, "NED": _ned}


def search(ra, dec, radius=3.0, sn=None, surveys=tuple(SOURCES), ned=False):
    """Every public spectrum within `radius` arcsec of a host centre (ra, dec in degrees), and every IFU cube whose footprint
    holds the centre or the supernova (sn = (ra, dec)).  One row per spectrum (COLUMNS): survey, kind ('fibre', 'aperture',
    'ifu', 'slit'), id, position, sep_arcsec from the centre and sep_sn_arcsec from the supernova, aperture_arcsec (fibre or
    aperture RADIUS; for a cube its half-width), wavelength range (A), resolution R, snr (the archive's own median S/N where it
    gives one), z, z_ok, primary, flux_calibrated, size_mb, covers_centre / covers_sn (cubes), url, access, note,
    coadd_id (a Data Central epoch's combined spectrum when uniquely identified in the same collection).
    attrs['down'] = {source: reason} for archives that did not answer (not the same as 'nothing there'); attrs['asked'].
    NED (published slit spectra by object name) only with ned=True.  Positions are sent to public archives."""
    rows, down, asked = [], {}, []
    for k in surveys:
        if k == "NED" and not ned:
            continue
        asked.append(k)
        try:
            t = SOURCES[k](ra, dec, radius, sn=sn) if k == "MUSE" else SOURCES[k](ra, dec, radius)
        except (SourceDown, ValueError, KeyError, AttributeError, TypeError) as e:
            down[k] = f"{type(e).__name__}: {e}"[:300]
            continue
        if len(t):
            rows.append(t)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=COLUMNS)
    if len(out):
        out["sep_arcsec"] = sky.separation(ra, dec, out.ra.to_numpy(float), out.dec.to_numpy(float))
        if sn is not None:
            out["sep_sn_arcsec"] = sky.separation(sn[0], sn[1], out.ra.to_numpy(float), out.dec.to_numpy(float))
        ifu = out.kind == "ifu"
        out["covers_centre"], out["covers_sn"] = out["covers_centre"].astype(object), out["covers_sn"].astype(object)
        out.loc[ifu, "covers_centre"] = out.loc[ifu, "sep_arcsec"] <= 0.9 * out.loc[ifu, "aperture_arcsec"]
        out.loc[ifu, "covers_sn"] = out.loc[ifu, "sep_sn_arcsec"] <= 0.9 * out.loc[ifu, "aperture_arcsec"] if sn is not None else np.nan
        keep = (~ifu & (out.sep_arcsec <= radius)) | (ifu & (out.covers_centre.astype(bool) | (out.covers_sn.astype(bool) if sn is not None else False)))
        if "NED" in asked:
            keep |= out.survey == "NED"
        out = out[keep].sort_values(["kind", "survey", "sep_arcsec"]).reset_index(drop=True)
    out.attrs.update(down=down, asked=asked, ra=ra, dec=dec, sn=sn)
    return out


# ------------------------------------------------------------------ download
def _fits_ok(b):
    return "" if b[:6] == b"SIMPLE" or b[:2] == b"\x1f\x8b" else "not FITS: " + b[:80].decode("utf-8", "replace")


_SAS_ORDER = list(SDSS_SAS)


def _sas(path, timeout):
    """an SDSS file from the first mirror that has it in the cache, else from the mirror that answered last (a stalled
    data.sdss.org otherwise costs its full timeout on every file before the other mirror is asked)"""
    for u in SDSS_SAS:
        full = u + path
        if (query.cache_dir() / urllib.parse.urlsplit(full).netloc / f"{hashlib.sha1(full.encode()).hexdigest()}.fits").exists():
            return query.fetch(full, None, _fits_ok, suffix="fits", timeout=timeout)
    err = None
    for u in list(_SAS_ORDER):
        try:
            b = query.fetch(u + path, None, _fits_ok, suffix="fits", timeout=timeout)
            _SAS_ORDER.remove(u); _SAS_ORDER.insert(0, u)
            return b
        except SourceDown as e:
            err = e
    raise err


def fetch(row, max_mb=0.0, timeout=120):
    """Download one spectrum of search() and read it into a hostspec table (attrs: survey, id, kind, aperture_arcsec, ra, dec,
    flux_calibrated, frame_in, z).  A cube (kind 'ifu') is downloaded only when its size_mb <= max_mb and returned as a
    hostspec.read_cube dict; otherwise ValueError says the size.  Raises SourceDown when the archive fails."""
    r = row._asdict() if hasattr(row, "_asdict") else dict(row)
    sv = r["survey"]
    if r["kind"] == "ifu":
        if not (r.get("size_mb", np.inf) <= max_mb):
            raise ValueError(f"{sv} cube {r['id']} is about {r.get('size_mb', float('nan')):.0f} MB: pass max_mb to download it")
        b = query.fetch(r["url"], None, _fits_ok, suffix="fits.gz" if str(r["url"]).endswith(".gz") else "fits", timeout=max(timeout, 600))
        p = query.cache_dir() / urllib.parse.urlsplit(r["url"]).netloc / f"{hashlib.sha1(r['url'].encode()).hexdigest()}.{'fits.gz' if str(r['url']).endswith('.gz') else 'fits'}"
        cube = H.read_cube(p if p.exists() else io.BytesIO(b), {"MaNGA": "MaNGA", "CALIFA": "CALIFA", "MUSE": "MUSE"}[sv])
        cube.update(survey=sv, id=r["id"])
        return cube
    if sv in ("SDSS", "BOSS", "eBOSS"):
        b = _sas(r["url"], timeout)
        t = H.read_sdss(io.BytesIO(b))
    elif sv == "DESI":
        q = urllib.parse.urlencode(dict(include="sparcl_id,targetid,redshift,flux,ivar,mask,wavelength,wave_sigma", format="json", dataset_list=f"DESI-{r['release']}"))
        d = json.loads(_post(f"{SPARCL}/spectras/?{q}", [r["url"]], lambda x: "" if x[:1] == b"[" and b"wavelength" in x[:200000] else "no spectrum in the reply", timeout=timeout))
        matches = [x for x in d if isinstance(x, dict) and "flux" in x and str(x.get("sparcl_id")) == str(r["url"])]
        if len(matches) != 1:
            raise SourceDown(f"SPARCL returned {len(matches)} spectra for ID {r['url']}")
        t = H.read_desi(matches[0])
    elif sv == "LAMOST":
        b = query.fetch(r["url"], None, _fits_ok, suffix="fits", timeout=timeout)
        t = H.read_lamost(io.BytesIO(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b))
    elif sv == "NED":
        b = query.fetch(r["url"], None, _fits_ok, suffix="fits", timeout=timeout)
        p = query.cache_dir() / "ned.ipac.caltech.edu" / f"{hashlib.sha1(r['url'].encode()).hexdigest()}.fits"
        t = H.read_slit(p, "air")
        t.attrs["frame_note"] = "NED spectra do not state air or vacuum: air assumed"
    else:                                                           # Data Central SSA: datalink, then the extracted FITS
        frame = next((v[3] for k, v in DC.items() if str(r["release"]).lower().startswith(k)), "air")

        def get(refresh):
            lk = _votable(query.fetch(r["url"], None, _vot_ok, suffix="xml", timeout=timeout, refresh=refresh))
            if not {"semantics", "access_url"}.issubset(lk.columns):
                raise SourceDown(f"{sv}: incomplete DataLink reply")
            links = lk.loc[lk.semantics.astype(str) == "#this", "access_url"].dropna()
            if not len(links) or not str(links.iloc[0]).strip():
                raise SourceDown(f"{sv}: DataLink did not give a spectrum URL")
            u = str(links.iloc[0]).strip()
            return u, query.fetch(u, None, _fits_ok, suffix="fits", timeout=timeout)
        try:
            u, b = get(False)
        except SourceDown:                                          # the datalink's file URL is a session folder that expires
            u, b = get(True)
        p = query.cache_dir() / urllib.parse.urlsplit(u).netloc / f"{hashlib.sha1(u.encode()).hexdigest()}.fits"
        R = r.get("resolution")
        t = H.read_slit(p, frame, fwhm=(6000.0 / R) if R and np.isfinite(R) else np.nan)
    t.attrs.update(survey=sv, id=r["id"], kind=r["kind"], aperture_arcsec=r.get("aperture_arcsec"), ra=r.get("ra"), dec=r.get("dec"),
                   flux_calibrated=_positive(r.get("flux_calibrated")) and t.attrs.get("flux_unit") is not None,
                   z_archive=r.get("z"), z_ok=_positive(r.get("z_ok", True)), coadd_id=r.get("coadd_id"),
                   content=hashlib.sha1(np.ascontiguousarray(t["flux"].to_numpy(float)).tobytes()).hexdigest()[:16])
    return t


# ------------------------------------------------------------------ templates for pPXF
def templates(name="emiles", download=False):
    """Path of a pPXF SSP file (TEMPLATE_FILES: emiles, fsps, galaxev): $SNCANDLER_TEMPLATES (legacy $SNIAKIT_TEMPLATES), else <cache>/templates.  With
    download=True a missing file is fetched once from the pPXF data repository (GitHub micappe/ppxf_data: E-MILES 13.4 MB,
    FSPS 15.0 MB, GALAXEV 20.1 MB; cite the SPS authors, see that repository's README).  Without it a missing file raises
    FileNotFoundError naming the size and source.  The FSPS file is in vacuum wavelengths; sncandler converts it to air."""
    from . import starpop as SP
    fn = SP.TEMPLATE_FILES.get(name, name)
    try:
        return SP.template_path(None, name)
    except FileNotFoundError:
        pass
    local = query.cache_dir() / "templates" / fn
    if local.exists():
        return local
    size = {"spectra_emiles_9.0.npz": 13.4, "spectra_fsps_9.0.npz": 15.0, "spectra_galaxev_9.0.npz": 20.1}.get(fn, np.nan)
    url = f"https://raw.githubusercontent.com/micappe/ppxf_data/main/{fn}"
    if not download:
        raise FileNotFoundError(f"{fn} not found: templates('{name}', download=True) fetches it ({size:.1f} MB) from {url} into {local.parent}")
    if _env("NO_DOWNLOAD"):
        raise FileNotFoundError(f"{fn} not found locally and SNCANDLER_NO_DOWNLOAD forbids fetching it")
    b = query.fetch(url, None, lambda x: "" if x[:2] == b"PK" else "not an npz", suffix="npz", timeout=600)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_bytes(b)
    tmp.replace(local)
    cached = query.cache_dir() / "raw.githubusercontent.com" / f"{hashlib.sha1(url.encode()).hexdigest()}.npz"
    cached.unlink(missing_ok=True)                                 # keep one copy, under its own name
    return local


def _ppxf_ready(tpl):
    import importlib.util
    if importlib.util.find_spec("ppxf") is None:
        return None
    try:
        return templates(tpl) if not (isinstance(tpl, (str, Path)) and Path(str(tpl)).is_file()) else Path(tpl)
    except FileNotFoundError:
        return None


# ------------------------------------------------------------------ measuring
LINES = ("Halpha", "Hbeta", "NII6584", "OIII5007", "SII6716", "SII6731")
LINE_FLUXES = tuple("f_" + n for n in LINES)
COMBINED_FLUX_UNIT = 1e-17                            # erg/s/cm2
CLASS_MAP = {"SF": "star-forming", "N2SF": "star-forming", "COMP": "composite", "SEY": "AGN", "LINER": "AGN"}
INDEX_SYSTEM = "rest air; zero velocity dispersion and 2.51 A FWHM (MILES) when a stellar model exists; emission removed (Hbeta fit, Hdelta from Case B)"


def _gauss_model(lam, lines, z_lines=("Hbeta",)):
    lo, hi = H._edges(lam)
    m = np.zeros(lam.size)
    for n in z_lines:
        if n in lines.index and np.isfinite(lines.at[n, "flux"]):
            mu = H.LAM[n] * (1 + lines.at[n, "dv"] / H.C_KMS)
            m += lines.at[n, "flux"] * H._gauss_pix(lo, hi, mu, mu * lines.at[n, "sigma_kms"] / H.C_KMS)
    return m


def _indices(lam, f, var, good):
    r = {k: H.lick(lam, f, var, k, good, return_gradient=True) for k in ("HdA", "Hb", "Mgb", "Fe5270", "Fe5335")}
    r["Dn4000"] = H.dn4000(lam, f, var, good, return_gradient=True)
    return r


def _hdelta_measurement(indices, var, lines, cov, balmer):
    """HdA, its error, covariance with Dn4000 and optional emission correction.
    The Hbeta flux also enters the Balmer decrement. Differentiate the whole
    correction before adding the independent line and index-region variances.
    Hold the fitted stellar continuum model and emission detection fixed.
    """
    h = indices["HdA"]
    if "grad" not in h:
        return h["value"], h["err"], np.nan, None
    value, grad = h["value"], h["grad"]
    line_var, infill = 0., None
    if (lines.at["Hbeta", "det"] and 0 < lines.at["Hbeta", "flux"] < np.inf
            and 0 < h["cont"] < np.inf):
        beta, ebv = lines.at["Hbeta", "flux"], balmer["ebv"]
        infill = H.hdelta_infill(beta, ebv if np.isfinite(ebv) else 0., h["cont"])
        value += infill
        grad = grad - infill / h["cont"] * h["cont_grad"]
        # At the clipped or missing decrement keep the dust correction fixed at zero.
        if np.isfinite(ebv) and ebv > 0.:
            dk = H.k_lambda(H.LAM["Hdelta"]) - H.k_lambda(H.LAM["Hbeta"])
            derivative = (-.4 * np.log(10.) * dk * infill) * balmer["grad"]
            derivative.at["Hbeta"] += infill / beta
            d = derivative[derivative != 0]
            line_var = float(d @ cov.loc[d.index, d.index] @ d)
        else:
            line_var = (infill / beta)**2 * cov.at["Hbeta", "Hbeta"]
    active = grad != 0
    weighted = grad[active] * np.asarray(var, float)[active]
    err = float(np.sqrt(weighted @ grad[active] + line_var))
    dn = indices["Dn4000"].get("grad")
    shared = float(weighted @ dn[active]) if dn is not None else np.nan
    return value, err, shared, infill


def _sigma0(lam_t, T, w, sigma_kms, fwhm_extra_A):
    """Index corrections from a stellar model: values of the composite T @ w at template resolution and zero dispersion minus
    (Dn4000: over) the same composite broadened by sigma_kms and the extra instrumental FWHM (A, rest)."""
    from scipy.ndimage import gaussian_filter1d
    C0 = T @ w
    dv = 10.0
    ln = np.arange(np.log(lam_t[0]), np.log(lam_t[-1]), dv / H.C_KMS)
    c = np.interp(ln, np.log(lam_t), C0)
    sig = np.hypot(sigma_kms, H.C_KMS * fwhm_extra_A / H.FWHM / 5000.0) / dv
    c1 = np.interp(np.log(lam_t), ln, gaussian_filter1d(c, sig) if sig > 0.3 else c)
    v = np.ones(lam_t.size)
    g = np.ones(lam_t.size, bool)
    a, b = _indices(lam_t, C0, v, g), _indices(lam_t, c1, v, g)
    out = {k: a[k]["value"] - b[k]["value"] for k in ("HdA", "Hb", "Mgb", "Fe5270", "Fe5335")}
    out["Dn4000"] = a["Dn4000"]["value"] / b["Dn4000"]["value"]
    return out


def _represents(kind, sep_c, sep_sn, ap):
    if kind in ("ifu",):
        return "ifu cube"
    if kind == "aperture" and np.isfinite(ap) and ap >= 10:
        return "whole galaxy"
    if np.isfinite(sep_sn) and np.isfinite(ap) and sep_sn <= max(ap, 1.0) and not (np.isfinite(sep_c) and sep_c <= max(ap, 1.0)):
        return "supernova site"
    if not np.isfinite(sep_c) or sep_c <= max(1.0, ap if np.isfinite(ap) else 1.0):
        return "centre"
    return "off-centre"


def _oiii_agrees(lines):
    """May young stars make a detected [O III]?  The border falls with [N II]/Halpha, so a limit on [N II] tests all below it."""
    f = lambda k: lines.at[k, "flux"] if H._detected(lines, (k,), 3) else lines.at[k, "upper"]                    # noqa: E731
    if not H._detected(lines, ("OIII5007",), 3) or not np.isfinite(f("Hbeta")):
        return True
    return H.bpt_class([np.log10(f("NII6584") / f("Halpha"))], [np.log10(f("OIII5007") / f("Hbeta"))], [True], [9.0])[0] == "SF"


def _class(c, ew, dn, lines, ew_err=np.nan):
    """One word for the spectrum.  'passive' needs EW(Halpha) measured below 3 A.  'unknown' where the error is too large to rule
    out 3 A (2 sigma) and the lines give no class, where Halpha was not observed at all (z > 0.49 in DESI, 0.40 in SDSS), and
    where it stands on no positive continuum.  'star-forming' includes Halpha emitters whose [N II] is not seen but whose 95 %
    upper limit lies below log [N II]/Ha = -0.4, the WHAN border.  Without all four lines a detected [O III] must agree: 'unknown'
    where [O III]/Hbeta, with the 95 % limit of an Hbeta that is not seen, lies above the BPT border of star formation at that [N II]
    (an AGN with weak [N II], or metal-poor gas in a spectrum too poor to tell)."""
    b, w = c["bpt"], c["whan"]
    if not np.isfinite(ew):
        return "unknown"
    if b in ("SEY", "LINER") or (b == "N2UNK" and w in ("SAGN", "WAGN")):
        return "AGN" if ew >= 3 else "passive"
    if b == "COMP":
        return "composite"
    if ew >= 3:
        return "star-forming" if b == "SF" or ((b == "N2SF" or (b == "WEAK" and w == "SF")) and _oiii_agrees(lines)) else "unknown"
    if b not in ("SF", "N2SF") and np.isfinite(ew_err) and ew + 2 * ew_err >= 3:
        return "unknown"
    return "passive" if not (np.isfinite(dn) and dn < 1.45) else "unknown"


def measure(spectra, z=None, z_cmb=None, ebv_mw="auto", templates_file="emiles", method="auto", populations=True, n_draws=20,
            host=None, sn=None, light_fraction=None, oh=("PP04_O3N2", "PP04_N2", "D16"), seed=0):
    """Measure each spectrum the same way; one row per spectrum (see the module text for units and names).

    spectra: a hostspec table, a list of them, or a dict name -> table (fetch output; attrs give survey, id, kind,
    aperture_arcsec, position, flux_calibrated).  z: heliocentric redshift (default: each table's archive redshift unless z_ok
    marks it unreliable; give an independent z to override).  z_cmb for
    distances (default z).  ebv_mw: Milky Way E(B-V) on the SF11 scale, 'auto' = IRSA at the spectrum's position, None = not
    removed (flagged).  method: 'auto' (pPXF if ppxf and templates_file are available, else the built-in fit), 'ppxf', 'nnls',
    'local' (straight continuum with fixed Balmer troughs: biased Balmer decrement, flagged).  populations: stellar ages and
    [Z/H] (starpop.population with pPXF, n_draws noise draws; or the built-in fit).  host = (ra, dec) of the galaxy centre and
    sn = (ra, dec) decide what the spectrum represents; light_fraction = share of the galaxy's r light inside the aperture.
    Every quantity carries q_err and q_flag. flags lists dict(what, code, text, level).
    dn4000_hda_raw_cov gives the pixel covariance in A at native resolution after any
    Hdelta infill. hda_infill_status records corrected, no_detection, unreliable or
    unconstrained. The latter two retain the measurement for inspection and exclude
    HdA from the automatic hostcard fibre age fit."""
    if method not in ("auto", "ppxf", "nnls", "local"):
        raise ValueError("method must be 'auto', 'ppxf', 'nnls' or 'local'")
    if isinstance(spectra, pd.DataFrame):
        spectra = [spectra]
    items = list(spectra.items()) if isinstance(spectra, dict) else [(t.attrs.get("id", str(i)), t) for i, t in enumerate(spectra)]
    tpl = _ppxf_ready(templates_file) if method in ("auto", "ppxf") else None
    if method == "ppxf" and tpl is None:
        raise RuntimeError("method='ppxf' needs ppxf installed and a template file (hostspectra.templates(download=True))")
    return pd.DataFrame([_measure_one(name, t, z, z_cmb, ebv_mw, tpl, method, populations, n_draws, host, sn, light_fraction, oh, seed)
                         for name, t in items])


def _positive(value):
    """Parse a single archived flag, including CSV strings such as 'False'."""
    return bool(positive_flag(pd.Series([value])).iloc[0])


def _measure_one(name, t, z, z_cmb, ebv_mw, tpl, method, populations, n_draws, host, sn, light_fraction, oh, seed):
    a = t.attrs
    F, out = [], dict(name=name, survey=a.get("survey", a.get("source", "")), id=a.get("id", name), kind=a.get("kind", "fibre"),
                      id_known=a.get("id_known", "id" in a), coadd_id=a.get("coadd_id"),
                      aperture_arcsec=a.get("aperture_arcsec", a.get("fibre_radius", np.nan)), content=a.get("content"))
    if z is not None:
        zz = float(z)
    elif _positive(a.get("z_ok", True)):
        zs = pd.to_numeric(pd.Series([a.get("z_archive"), a.get("z")]), errors="coerce")
        zz = next((v for v in zs if np.isfinite(v) and v > Z_MIN), np.nan)
    else:
        zz = np.nan
    if not np.isfinite(zz) or zz <= -1:
        F.append(flag("all", "no_redshift", "no usable redshift given or in the archive", "bad"))
        return out | dict(flags=F)
    zz = float(zz)
    zc = float(z_cmb) if z_cmb is not None else zz
    if z_cmb is None:
        F.append(flag("log_sfr_ha_ap", "z_cmb_not_given", "distance from the heliocentric redshift (z_cmb not given)"))
    out.update(z=zz, z_cmb=zc)
    ra, dec = a.get("ra"), a.get("dec")
    sep_c = float(sky.separation(ra, dec, *host)) if host is not None and ra is not None else np.nan
    sep_sn = float(sky.separation(ra, dec, *sn)) if sn is not None and ra is not None else np.nan
    ap = float(out["aperture_arcsec"]) if out["aperture_arcsec"] is not None else np.nan
    out.update(sep_centre_arcsec=sep_c, sep_sn_arcsec=sep_sn, represents=a.get("represents") or _represents(out["kind"], sep_c, sep_sn, ap),
               light_fraction=light_fraction if light_fraction is not None else np.nan)
    if out["represents"] == "centre" and np.isfinite(sep_sn) and np.isfinite(ap):
        out["sn_light_in_aperture"] = float(H.fibre_capture(sep_sn, ap))
    unit = pd.to_numeric(a.get("flux_unit"), errors="coerce")
    calib = _positive(a.get("flux_calibrated", True)) and bool(np.isfinite(unit) and unit > 0)
    out["flux_calibrated"] = calib
    out["flux_unit"] = float(unit) if calib else np.nan
    if ebv_mw == "auto":
        try:
            ebv_mw = query.irsa_ebv(ra, dec)["sf11"] if ra is not None else None
        except (SourceDown, ValueError, AttributeError):
            ebv_mw = None
    if ebv_mw is not None and np.isfinite(ebv_mw):
        t = H.deredden_mw(t, float(ebv_mw))
        out["ebv_mw"] = float(ebv_mw)
    else:
        F.append(flag("all", "mw_dust_not_removed", "Milky Way dust not removed: Balmer decrement and Dn4000 biased by about E(B-V)_MW", "check"))
    if a.get("noise") == "noise_from_scatter":
        F.append(flag("all", "noise_from_scatter", "the file has no variance: errors from the scatter around a running median", "note"))
    # stellar continuum
    cont, info, how = None, {}, method
    if method in ("auto", "ppxf") and tpl is not None:
        try:
            cont, info = H.stellar_continuum(t, zz, tpl)
            how = "ppxf"
        except Exception as e:                                      # noqa: BLE001  a failed fit falls back, flagged
            F.append(flag("continuum", "ppxf_failed", f"pPXF continuum failed ({type(e).__name__}: {str(e)[:80]}); built-in fit used", "check"))
    nn = {}
    if how in ("auto", "nnls", "ppxf"):
        try:
            cn, nn = H.ssp_continuum(t, zz, n_draws=0 if (populations and tpl is not None) else n_draws, seed=seed)
        except (FileNotFoundError, SourceDown) as e:               # the SSP grid is neither here nor downloadable
            cn, nn = None, dict(ok=False, reason=f"no SSP grid for the built-in fit ({str(e)[:160]})")
        if cont is None and nn.get("ok"):
            cont, info, how = cn, nn, "nnls"
        elif cont is None:
            F.append(flag("continuum", "continuum_failed", "no stellar continuum fit: " + nn.get("reason", ""), "check"))
            how = "local"
    out["continuum_method"] = how if cont is not None else "local"
    out["snr_per_A"] = nn.get("snr_per_A", np.nan)
    # emission lines
    L, C = H.fit_lines(t, zz, continuum=cont, trough_ew=0.0 if cont is not None else 2.0)
    for n in LINES:
        if n in L.index:
            out[f"f_{n}"], out[f"f_{n}_err"] = L.at[n, "flux"], L.at[n, "err"]
    has_ha = np.isfinite(L.at["Halpha", "flux"])
    out["ew_ha"], out["ew_ha_err"] = (L.at["Halpha", "ew"], L.at["Halpha", "ew_err"]) if has_ha else (np.nan, np.nan)
    if not has_ha:
        F.append(flag("lines", "no_halpha_coverage", "Halpha not covered (or not fitted)", "note"))
    # chi2 alone grows with the signal-to-noise ratio: a normal line with a wing reaches 15 at S/N 50 per pixel while its flux is right to 1 %
    if has_ha and L.at["Halpha", "chi2nu"] > 3 and (L.at["Halpha", "left_over"] > 0.2 or "sig_at_bound" in L.at["Halpha", "flags"]):
        for q in ("lines", "ew_ha", "log_n2ha", "ebv_balmer"):
            F.append(flag(q, "line_profile", f"the lines around Halpha are not one narrow profile (chi2 per degree of freedom {L.at['Halpha', 'chi2nu']:.0f}, "
                          f"{100 * L.at['Halpha', 'left_over']:.0f} % of the light left over): a broad-line AGN, strong wings or a second galaxy. Fluxes and ratios can be off by factors", "check"))
    if has_ha and H._detected(L, ("Halpha",), 5):               # redshift check
        out["dv_gas_kms"] = float(L.at["Halpha", "dv"])
    v_star = info.get("v_star", info.get("v_star_kms", np.nan))
    out["dv_star_kms"] = float(v_star) if v_star is not None else np.nan
    dv = out.get("dv_gas_kms", out["dv_star_kms"])
    if np.isfinite(dv) and abs(dv) > 250:
        F.append(flag("z", "redshift_offset", f"lines or stars sit {dv:+.0f} km/s from the redshift used: check z (or a second galaxy)", "check"))
    # dust, SFR, metallicity, class
    be = H.balmer_ebv(L, C)
    out["ebv_balmer"], out["ebv_balmer_err"] = be["ebv"], be["err"]
    if not calib:
        F.append(flag("ebv_balmer", "relative_flux", "relative flux: the Balmer decrement spans 1700 A of unknown response", "bad"))
    elif be["reason"]:
        F.append(flag("ebv_balmer", "balmer_" + ("negative" if "negative" in be["reason"] else "undetected"), be["reason"], "check" if "negative" in be["reason"] else "note"))
    if out["continuum_method"] == "local":
        F.append(flag("ebv_balmer", "local_continuum", "no stellar model: Hbeta absorption under-corrected (Ha/Hb +0.145 dex on SDSS)", "bad"))
        F.append(flag("log_sfr_ha_ap", "local_continuum", "dust correction needs a reliable Balmer decrement", "bad"))
    dn = H.dn4000(*H.rest_frame(t, zz))
    ew = out["ew_ha"]
    c = H.classify(L)
    out.update(bpt=c["bpt"], whan=c["whan"])
    for q, pair in (("log_n2ha", ("NII6584", "Halpha")), ("log_o3hb", ("OIII5007", "Hbeta"))):
        out[q], out[q + "_err"], _ = H.log_combo(L, C, {pair[0]: 1, pair[1]: -1})
        if np.isfinite(out[q]) and (why := H._missing(L, pair)):
            F.append(flag(q, "line_undetected", f"{why}: the ratio is noise", "bad"))
    out["class"] = _class(c, ew, dn["value"], L, out["ew_ha_err"])
    s = H.sfr_halpha(L, C, zc, zz, dust=True, flux_unit=unit) if calib else dict(log_sfr=np.nan, err=np.nan, log_sfr_unclipped=np.nan)
    out["log_sfr_ha_ap"], out["log_sfr_ha_ap_err"], out["log_sfr_ha_ap_unclipped"] = s["log_sfr"], s["err"], s["log_sfr_unclipped"]
    bare = lambda f: np.log10(f) + H._sfr_conversion(zc, zz, unit) if f > 0 else np.nan   # noqa: E731
    if not calib:
        F.append(flag("log_sfr_ha_ap", "relative_flux", "relative flux: no SFR", "bad"))
    elif not zc > 0:
        F.append(flag("log_sfr_ha_ap", "no_distance", f"z_cmb = {zc:g} is no distance: no SFR (for a nearby galaxy give the z_cmb of its distance)", "bad"))
    elif out["class"] in ("AGN", "composite"):
        reason = f"{out['class']}: part of Halpha may be powered by an AGN"
        if np.isfinite(s["log_sfr"]):
            out["log_sfr_ha_ap_upper"] = s["log_sfr"]
            out["log_sfr_ha_ap_limit_kind"] = "agn_halpha"
            out["log_sfr_ha_ap"] = out["log_sfr_ha_ap_err"] = out["log_sfr_ha_ap_unclipped"] = np.nan
            reason += ". Assigning all Balmer-corrected Halpha to young stars gives a conditional upper limit"
        F.append(flag("log_sfr_ha_ap", "agn_halpha", reason, "check"))
    elif has_ha and not np.isfinite(s["log_sfr"]) and not H._detected(L, ("Halpha",), 3):
        out["log_sfr_ha_ap_upper"] = bare(L.at["Halpha", "upper"])
        out["log_sfr_ha_ap_limit_kind"] = "halpha_undetected"
        F.append(flag("log_sfr_ha_ap", "halpha_undetected", "Halpha below S/N 3: 95 % upper limit in log_sfr_ha_ap_upper, for no dust only (dust raises it)", "note"))
    elif has_ha and not np.isfinite(s["log_sfr"]) and out["class"] != "passive":   # Halpha seen, Hbeta not: often a dusty galaxy
        out["log_sfr_ha_ap_lower"] = bare(2 * L.at["Halpha", "flux"] - L.at["Halpha", "upper"])
        out["log_sfr_ha_ap_limit_kind"] = "hbeta_undetected"
        F.append(flag("log_sfr_ha_ap", "hbeta_undetected", f"Halpha detected, {s['reason']}: dust unknown; 95 % LOWER limit (no dust correction) in log_sfr_ha_ap_lower"
                      + ("" if out["class"] == "star-forming" else ", if young stars make all of Halpha (class unknown)"), "check"))
    if s.get("reason") and zc > 0:
        F.append(flag("log_sfr_ha_ap", "sfr_note", s["reason"], "note"))
    F.append(flag("log_sfr_ha_ap", "aperture_only", "SFR inside the fibre / aperture only: fibre_to_total for the whole galaxy", "note"))
    for name_ in oh:
        m = H.metallicity(L, C, name_, star_forming=out["class"] == "star-forming")
        k = "oh_" + name_.lower()
        out[k], out[k + "_err"] = m["oh"], m["err"]
        if m.get("reason"):
            F.append(flag(k, "oh_not_measured" if not np.isfinite(m["oh"]) else "oh_range", m["reason"], "note" if not np.isfinite(m["oh"]) else "check"))
    if not calib:
        F.append(flag("oh_d16", "relative_flux", "[S II] / Halpha is close in wavelength: fine without flux calibration", "note"))
    # absorption indices on the emission-cleaned spectrum
    lam, f, var, good = H.rest_frame(t, zz)
    fc = f - (_gauss_model(lam, L) if L.at["Hbeta", "det"] else 0.0)
    if cont is not None:                                        # [N I] 5198/5200 in the Mg b red band: the stellar model there
        cr = cont * (np.gradient(t["wave_vac"].to_numpy(float)) / np.gradient(lam))
        nmask = (np.abs(lam - 5199.1) < 8.0) & np.isfinite(cr)
        fc = np.where(nmask, cr, fc)
    R = _indices(lam, fc, var, good)
    out["dn4000_raw"], out["dn4000_raw_err"] = R["Dn4000"]["value"], R["Dn4000"]["err"]
    if not calib:
        F.append(flag("dn4000", "relative_flux", "relative flux: Dn4000 depends on the unknown response across 4000 A", "check"))
    hda, hda_e, out["dn4000_hda_raw_cov"], inf = _hdelta_measurement(R, var, L, C, be)
    if inf is not None:
        F.append(flag("hda", "infill_added", f"Hdelta emission from Hbeta (Case B, Balmer dust) added: {inf:+.2f} A", "note"))
        uncertain = (not np.isfinite(be["ebv"]) or any(f["what"] == "ebv_balmer" and
                     (f["level"] == "bad" or f["code"] == "line_profile") for f in F))
        state = "unreliable" if uncertain else "corrected"
    elif L.at["Halpha", "det"] or L.at["Hbeta", "det"] or not np.isfinite(L.at["Hbeta", "flux"]):
        state = "unconstrained"
    else:
        state = "no_detection"
    out["hda_infill_status"] = state
    if state in ("unconstrained", "unreliable") and np.isfinite(hda):
        for key in ("hda", "hda_raw"):
            F.append(flag(key, "uncertain_infill", f"Hdelta emission correction {state}. Omitted from the automatic fibre age fit.", "check"))
    hb, hb_e = R["Hb"]["value"], R["Hb"]["err"]
    if L.at["Hbeta", "det"] and np.isfinite(R["Hb"]["cont"]):
        hb_e = float(np.hypot(hb_e, L.at["Hbeta", "err"] / R["Hb"]["cont"]))
        F.append(flag("hbeta_abs", "emission_removed", f"fitted Hbeta emission removed ({L.at['Hbeta', 'flux'] / R['Hb']['cont']:.2f} A)", "note"))
    metal = H.mgfe_interval(R, var)
    mg, mg_e = metal["value"], metal["err"]
    out.update(mgb_raw=metal["mgb"], mgb_raw_err=metal["mgb_err"], fe_weighted_raw=metal["fe"], fe_weighted_raw_err=metal["fe_err"],
               mgb_fe_raw_cov=metal["cov"], mgfe_raw_product_debiased=metal["product_debiased"],
               mgfe_raw_lower95=metal["lower"], mgfe_raw_upper95=metal["upper"], mgfe_raw_status=metal["status"])
    if metal["status"] == "upper_limit":
        F.append(flag("mgfe_raw", "metal_limit", "[MgFe]' absorption is consistent with zero. Inspect the projected 95% upper limit.", "check"))
    elif metal["status"] == "incompatible":
        F.append(flag("mgfe_raw", "metal_negative", "The joint 95% ellipse misses nonnegative Mg and Fe absorption.", "bad"))
    out.update(hda_raw=hda, hda_raw_err=hda_e, hbeta_abs_raw=hb, hbeta_abs_raw_err=hb_e, mgfe_raw=mg, mgfe_raw_err=mg_e)
    # stellar populations
    pop = None
    if populations and tpl is not None:
        try:
            from . import starpop as SP
            pop = SP.population(t, zz, _templates(tpl), n_draws=n_draws, seed=seed)
        except Exception as e:                                  # noqa: BLE001
            F.append(flag("populations", "ppxf_population_failed", f"{type(e).__name__}: {str(e)[:100]}", "check"))
    if pop is not None and pop.get("status") != "fail" and "zh_lw" in pop:
        for k in ("zh_lw", "lage_lw", "zh_mw", "lage_mw"):
            out[k], out[k + "_err"] = pop[k], pop.get(f"err_{k}_total", np.nan)
        out["sigma_star"], out["sigma_star_err"] = pop["sigma_star"], pop.get("err_sigma_star", np.nan)
        out["population_method"] = f"ppxf {pop['templates']}"
        for r_ in pop.get("reasons", []):
            F.append(flag("populations", "population_flag", r_, "check"))
        for r_ in pop.get("notes", []):
            F.append(flag("sigma_star", "sigma_note", r_, "note"))
        TT = _templates(tpl)
        corr = _sigma0(TT.lam, TT.T0, np.asarray(pop["weights"], float).ravel() / np.median(TT.T0[(TT.lam > 3700) & (TT.lam < 6800)], axis=0),
                       pop.get("sigma_star_fit", pop["sigma_star"]), _extra_fwhm(t, zz, float(np.nanmedian(TT.fwhm)) if TT.fwhm is not None else 2.51))
    elif populations and pop is not None and pop.get("status") == "fail":
        F.append(flag("populations", "population_failed", "pPXF: " + "; ".join(pop.get("reasons", [])), "bad"))
        out["population_method"] = f"ppxf {pop.get('templates')} (failed)"
        for k in ("zh_lw", "lage_lw", "zh_mw", "lage_mw", "sigma_star"):
            out[k], out[k + "_err"] = np.nan, np.nan
        corr = None
    else:
        corr = None
    if populations and out.get("population_method") is None and nn.get("ok"):
        for k in ("zh_lw", "lage_lw", "zh_mw", "lage_mw"):
            out[k], out[k + "_err"] = nn[k], nn.get(f"err_{k}", np.nan)
        out["sigma_star"], out["sigma_star_err"] = nn["sigma_star"], 20.0           # empirical: NMAD 28 km/s between the SDSS and DESI spectra of one galaxy
        F.append(flag("sigma_star", "builtin_sigma", "built-in fit: error is the empirical 20 km/s per spectrum (pPXF: 12 km/s between surveys)", "check"))
        out["population_method"] = "built-in nnls (52 FSPS templates)"
        if not (nn.get("snr_per_A", 0) >= 10):
            F.append(flag("populations", "low_snr", f"S/N {nn.get('snr_per_A', np.nan):.1f} per A below 10", "bad"))
        F.append(flag("populations", "coarse_grid", "built-in fit on 13 ages x 4 [Z/H]: ranks populations; pPXF is the checked method", "check"))
        if nn.get("lsf_note"):
            F.append(flag("sigma_star", "lsf", nn["lsf_note"], "note"))
    if corr is None and nn.get("ok"):
        lamB, TB, *_ , fwB, _n = H._basis()
        corr = _sigma0(lamB, TB, np.asarray(nn["weights"]) / np.median(TB[(lamB > nn["rest_range"][0]) & (lamB < nn["rest_range"][1])], axis=0), nn.get("sigma_star_fit", nn["sigma_star"]), _extra_fwhm(t, zz, fwB))
    if corr is not None:
        out.update(dn4000=out["dn4000_raw"] * corr["Dn4000"], hda=hda + corr["HdA"], hbeta_abs=hb + corr["Hb"])
        R2 = {k: dict(R[k], value=R[k]["value"] + corr[k]) for k in ("Mgb", "Fe5270", "Fe5335")}
        out["mgfe"], mge = H.mgfe_from_indices(R2, var)
        sysf = 0.25                                                 # a quarter of the model correction as its own error
        out["dn4000_err"] = float(np.hypot(out["dn4000_raw_err"], sysf * abs(out["dn4000"] - out["dn4000_raw"])))
        out["hda_err"], out["hbeta_abs_err"] = float(np.hypot(hda_e, sysf * corr["HdA"])), float(np.hypot(hb_e, sysf * corr["Hb"]))
        out["mgfe_err"] = float(np.hypot(mge, sysf * abs(out["mgfe"] - mg))) if np.isfinite(out["mgfe"]) else np.nan
        F.append(flag("indices", "sigma0", f"corrected to zero dispersion at 2.51 A FWHM with the stellar model (HdA {corr['HdA']:+.2f}, Hb {corr['Hb']:+.2f}, "
                      f"Dn4000 x{corr['Dn4000']:.3f}); a quarter of each correction added to the error", "note"))
    else:
        out.update(dn4000=out["dn4000_raw"], dn4000_err=out["dn4000_raw_err"], hda=hda, hda_err=hda_e, hbeta_abs=hb, hbeta_abs_err=hb_e, mgfe=mg, mgfe_err=mg_e)
        F.append(flag("indices", "native_resolution", "no stellar model: indices at the spectrum's own resolution and dispersion", "check"))
    out["index_system"] = INDEX_SYSTEM
    if out["represents"] == "centre":
        F.append(flag("all", "centre_only", "a fibre / aperture on the centre: " + (f"{out['light_fraction']:.0%} of the r light" if np.isfinite(out["light_fraction"]) else "share of the light unknown"), "note"))
    out["flags"] = F
    for q in [k for k in out if f"{k}_err" in out]:
        lv = [x["level"] for x in F if x["what"] in (q, "all") or (x["what"] == "indices" and q in ("dn4000", "hda", "hbeta_abs", "mgfe"))
              or (x["what"] == "populations" and q in ("zh_lw", "lage_lw", "zh_mw", "lage_mw")) or (x["what"] == "lines" and q.startswith("f_"))]
        out[q + "_flag"] = "bad" if "bad" in lv else "check" if "check" in lv else "note" if "note" in lv else ""
    return out


_TPL = {}


def _templates(path):
    from . import starpop as SP
    key = str(path)
    if key not in _TPL:
        _TPL[key] = SP.Templates(path)
    return _TPL[key]


def _extra_fwhm(t, z, fwhm_t):
    fw = t["fwhm"].to_numpy(float) / (1 + z)
    fd = float(np.nanmedian(fw)) if np.isfinite(fw).any() else fwhm_t
    return float(np.sqrt(max(fd ** 2 - fwhm_t ** 2, 0.0)))


# ------------------------------------------------------------------ several spectra of one galaxy
QUANTITIES = ("log_sfr_ha_ap", "ebv_balmer", "oh_pp04_o3n2", "oh_pp04_n2", "oh_d16", "log_n2ha", "ew_ha", "dn4000", "hda", "hbeta_abs", "mgfe",
              "zh_lw", "lage_lw", "zh_mw", "lage_mw", "sigma_star")
# Excess scatter between surveys for the same galaxy centre, added in quadrature to each spectrum's error before combining:
# chosen on half A of 339 SDSS (3") / DESI (1.5") pairs of one galaxy (built-in fit; tests/validate_hostspectra.py section B)
# so that the median |difference| / error is 0.674; with it the held-out half B covers 76 / 95 % (Dn4000), 72 / 92 % (Balmer
# decrement), 65 / 89 % (age), 74 / 94 % ([Z/H]) at 68 / 95 %.  It holds calibration AND aperture (3" against 1.5"):
# the centre of a galaxy is not one number.  EW(Halpha) and the aperture SFR are combined only within one aperture size.
PER_APERTURE = ("log_sfr_ha_ap", "ew_ha") + LINE_FLUXES
FLOOR = dict(log_sfr_ha_ap=0.0, ebv_balmer=0.07, oh_pp04_o3n2=0.011, oh_pp04_n2=0.0, oh_d16=0.042, log_n2ha=0.012, ew_ha=0.0, dn4000=0.055,
             hda=0.4, hbeta_abs=0.2, mgfe=0.0, zh_lw=0.09, lage_lw=0.10, zh_mw=0.09, lage_mw=0.10, sigma_star=0.0)


def _independent(g, ok, names, levels, v, e):
    """Choose one usable estimate per observation for this quantity and region. Keep the reasons for every omission."""
    idx = np.flatnonzero(ok)
    if idx.size < 2:
        return idx, []

    def labels(column):
        if column not in g:
            return [None] * len(g)
        return [str(x) if pd.notna(x) and str(x).strip() else None for x in g[column]]

    ids, content, parents = labels("id"), labels("content"), labels("coadd_id")
    survey = labels("survey")
    if "id_known" in g:                            # positional names assigned by measure are not observation IDs
        for i in np.flatnonzero(g["id_known"].notna() & ~positive_flag(g["id_known"])):
            ids[i] = None
    available = {(survey[i], ids[i]) for i in idx if ids[i]}
    by_id, by_file, keep, left = {}, {}, [], []
    # The first usable copy wins. Prefer a clean measurement, then its quoted error, with stable ties.
    for i in sorted(idx, key=lambda i: (levels[i] == "check", e[i], ids[i] or "", names[i], v[i])):
        key = (survey[i], ids[i])
        if parents[i] and (survey[i], parents[i]) in available:
            left.append(f"{names[i]} (included in {survey[i]}:{parents[i]})")
        elif ids[i] and content[i] in by_file:
            left.append(f"{names[i]} (same file as {by_file[content[i]]})")
        elif key in by_id:
            left.append(f"{names[i]} (same observation as {by_id[key]})")
        else:
            keep.append(i)
            if ids[i]:
                by_id[key] = names[i]
                if content[i]:
                    by_file[content[i]] = names[i]
    return np.asarray(keep, int), left


def combine(measured, quantities=QUANTITIES, floor=None, contradiction=3.0):
    """One value per quantity and per region kind ('centre', 'whole galaxy', 'supernova site', ...) from several spectra of a
    galaxy (measure output).  Rows whose quantity is flagged bad, or that lack an error, are left out (and named).
    For MgFe measurements with an interval classification, use only two-sided
    native absorption detections. An upper limit is retained in the input row.
    Within each group a survey ID, an archived file under several names or a combined spectrum and its known epochs
    count once. Use the epochs if their coadd has no usable measurement. Anonymous spectra are assumed independent.
    Explicitly requested line fluxes (e.g. f_Halpha) use calibrated spectra only, by aperture, in units of 1e-17 erg/s/cm2
    (returned as flux_unit). Measured rows retain their native units.
    Weighted mean with weights 1 / (err^2 + floor^2) (floor: FLOOR, the excess scatter between surveys found on repeat galaxies);
    chi2nu of the values about it; the error is raised by sqrt(chi2nu) when chi2nu > 1, so the scatter between surveys is
    a check of the quoted errors; pairs that differ by more than `contradiction` sigma are listed.  Different apertures of
    one kind (e.g. SDSS 3" and DESI 1.5" centres) are combined but their aperture sizes are listed: a gradient makes them
    differ for a real reason.  Returns a DataFrame: represents, quantity, value, err, n, chi2nu, used, left_out,
    apertures, contradictions, flag."""
    columns = ["represents", "quantity", "value", "err", "n", "chi2nu", "used", "left_out", "apertures", "contradictions", "flag"]
    quantities = tuple(quantities)
    if any(q in LINE_FLUXES for q in quantities):
        columns.append("flux_unit")
    if not len(measured) or "represents" not in measured:          # no usable spectra, including the case of no redshifts
        return pd.DataFrame(columns=columns)
    measured = measured[measured["represents"].notna()]
    ap = pd.to_numeric(measured.get("aperture_arcsec", pd.Series(np.nan, measured.index)), errors="coerce")
    measured = measured.assign(aperture_arcsec=ap.astype(float))
    fl = FLOOR | (floor or {})
    out, groups = [], []
    for rep, g in measured.groupby("represents"):
        for q in quantities:
            if q not in g:
                continue
            if q in PER_APERTURE:                   # an SFR inside 3" is not an SFR inside 1.5": combined per aperture size only
                for ap, ga in g.groupby(g["aperture_arcsec"].round(2).fillna(-1)):
                    groups.append((f"{rep} (aperture radius {ap:g}\")" if ap >= 0 else rep, q, ga))
            else:
                groups.append((rep, q, g))
    for rep, q, g in groups:
        v, e = g[q].to_numpy(float), g.get(q + "_err", pd.Series(np.nan, g.index)).to_numpy(float)
        levels = g.get(q + "_flag", pd.Series("", g.index)).astype(str).to_numpy()
        bad = levels == "bad"
        metal_state = None
        if q in ("mgfe", "mgfe_raw") and "mgfe_raw_status" in g:
            metal_state = g["mgfe_raw_status"].fillna("two_sided").astype(str).to_numpy()
            bad |= metal_state != "two_sided"
        if q in LINE_FLUXES:
            unit = pd.to_numeric(g.get("flux_unit", pd.Series(np.nan, g.index)), errors="coerce").to_numpy(float)
            calibrated = np.isfinite(unit) & (unit > 0)
            if "flux_calibrated" in g:
                calibrated &= positive_flag(g["flux_calibrated"]).to_numpy(bool)
            bad |= ~calibrated
            scale = np.where(calibrated, unit / COMBINED_FLUX_UNIT, np.nan)
            v, e = v * scale, e * scale
        ok = np.isfinite(v) & np.isfinite(e) & (e > 0) & ~bad
        names = (g["survey"].astype(str) + ":" + g["id"].astype(str)).to_numpy()
        idx, left = _independent(g, ok, names, levels, v, e)
        for i in np.flatnonzero(~ok & (np.isfinite(v) | bad)):
            reason = "flagged bad" if bad[i] else "no value or error"
            if metal_state is not None and metal_state[i] != "two_sided":
                reason = f"native MgFe {metal_state[i]}"
            if q in LINE_FLUXES and not calibrated[i]:
                reason = "relative flux or missing unit"
            left.append(f"{names[i]} ({reason})")
        left.sort()
        if not idx.size:
            if left:
                out.append(dict(represents=rep, quantity=q, value=np.nan, err=np.nan, n=0, chi2nu=np.nan, used=[], left_out=left, apertures=[],
                                contradictions=[], flag="bad"))
            continue
        s2 = e[idx] ** 2 + fl.get(q, 0.0) ** 2
        w = 1 / s2
        m = float(np.sum(w * v[idx]) / np.sum(w))
        err = float(np.sqrt(1 / np.sum(w)))
        n = len(idx)
        chi = float(np.sum(w * (v[idx] - m) ** 2) / (n - 1)) if n > 1 else np.nan
        if n > 1 and chi > 1:
            err *= np.sqrt(chi)
        cons = []
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                a, b = idx[i], idx[j]
                d = (v[a] - v[b]) / np.sqrt(s2[i] + s2[j])
                if abs(d) > contradiction:
                    cons.append(f"{names[a]} {v[a]:.3g} against {names[b]} {v[b]:.3g}: {d:+.1f} sigma")
        levels = levels[idx]
        out.append(dict(represents=rep, quantity=q, value=m, err=err, n=n, chi2nu=chi, used=list(names[idx]), left_out=left,
                        apertures=sorted({float(x) for x in g["aperture_arcsec"].to_numpy(float)[idx] if np.isfinite(x)}),
                        contradictions=cons, flag="check" if cons or "check" in levels else ("note" if "note" in levels else "")))
    result = pd.DataFrame(out, columns=columns)
    if "flux_unit" in result:
        result["flux_unit"] = np.where(result.quantity.isin(LINE_FLUXES), COMBINED_FLUX_UNIT, np.nan)
    return result


# ------------------------------------------------------------------ an IFU cube at the supernova
PSF_FWHM = {"MaNGA": 2.5, "CALIFA": 2.5, "MUSE": 0.8}                  # arcsec, typical; MaNGA rows carry their own (note)


def site(cube, sn_ra, sn_dec, z, host=None, radius_kpc=1.0, radius_arcsec=None, register=True, max_mb=0.0, psf_fwhm=None,
         covariance="approx", **measure_kw):
    """Spectrum of an IFU cube at the supernova, measured like any other (represents 'supernova site'), and at the host centre.

    cube: a search() row of kind 'ifu' (downloaded when size_mb <= max_mb), or a hostspec.read_cube dict.  The aperture is a
    circle of radius_arcsec, or radius_kpc at z_cmb (default z; flat LCDM 70 / 0.3; a non-positive distance redshift
    requires radius_arcsec), but never smaller than half the PSF FWHM. The heliocentric z still sets the wavelength scale.
    Set covariance="drp" for MaNGA DRP spatial correlation matrices. The default uses the Law+16 approximation.
    Each region's coverage flags apply only to its own measurements.  register=True aligns the cube
    with the Legacy Surveys r image first (starpop.register_cube; archive MUSE WCS was off by 0.4-2.9").  Returns dict(site,
    centre: measure rows or None, registration, radius_arcsec, coverage, flags)."""
    from . import imphot, starpop as SP
    zd = z if measure_kw.get("z_cmb") is None else measure_kw["z_cmb"]
    scale = float(sky.COSMO.kpc_per_arcsec(zd))
    if radius_arcsec is None and not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"site: z = {zd} gives no distance, so radius_kpc has no size on the sky: give radius_arcsec")
    F = []
    if not isinstance(cube, dict) or "data" not in cube:
        r = cube._asdict() if hasattr(cube, "_asdict") else dict(cube)
        psf_fwhm = psf_fwhm or (float(re.search(r"FWHM ([0-9.]+)", r.get("note", "")).group(1)) if re.search(r"FWHM ([0-9.]+)", str(r.get("note", ""))) else None)
        cube = fetch(r, max_mb=max_mb)
    inst = cube.get("instrument", cube.get("survey"))
    if psf_fwhm is None and inst == "MaNGA" and cube.get("hdul") is not None and "RFWHM" in cube["hdul"][0].header:
        psf_fwhm = float(cube["hdul"][0].header["RFWHM"])                # the cube's own r-band PSF FWHM
    psf = psf_fwhm or PSF_FWHM.get(inst, 1.0)
    rad = radius_arcsec if radius_arcsec is not None else radius_kpc / scale
    if rad < psf / 2:
        F.append(flag("site", "aperture_below_psf", f"aperture {rad:.2f}\" is below half the PSF FWHM ({psf:.1f}\"): {psf / 2:.2f}\" used, "
                      f"{psf / 2 * scale:.2f} kpc", "check"))
        rad = psf / 2
    reg = None
    if register:
        try:
            c = imphot.legacy_cutout(sn_ra, sn_dec, size_arcsec=60.0, bands="r")
            image, iv = floats(c["image"][0]), floats(c["ivar"][0])
            ref = np.where(np.isfinite(iv) & (iv > 0.), image, np.nan)
            reg = SP.register_cube(cube, (ref, c["wcs"]))
        except Exception as e:                                       # noqa: BLE001  registration is a check, not a gate
            reg = dict(status=f"not done: {type(e).__name__}: {str(e)[:80]}")
        if reg.get("status") != "ok":
            F.append(flag("site", "not_registered", f"registration {reg.get('status')}: archive WCS used", "check"))
        elif reg.get("shift_as", 0) > psf / 2:
            F.append(flag("site", "registration_shift", f"cube moved by {reg['shift_as']:.2f}\" to match the image", "note"))
    s = SP.site_spectrum(cube, sn_ra, sn_dec, rad, registration=reg if reg is not None else dict(status="not attempted"),
                         centre=host, covariance=covariance)
    out = dict(registration=reg, radius_arcsec=rad, radius_kpc=rad * scale, coverage=s["site"].attrs.get("coverage"), flags=F.copy())
    for k in ("site", "centre"):
        t = s.get(k)
        if t is None:
            out[k] = None
            continue
        coverage, comp = t.attrs.get("coverage", 0), t["completeness"].to_numpy(float)
        issues = []
        if "covariance_supported" in t:
            unsupported = ~t["covariance_supported"].to_numpy(bool) & (comp >= H.MIN_COMPLETENESS)
            if unsupported.any():
                issues.append(flag(k, "spatial_covariance_missing",
                                   f"{unsupported.sum()} wavelengths masked for missing DRP correlation support", "check"))
        if not coverage >= 0.99:
            issues.append(flag(k, "partial_coverage", f"only {coverage:.0%} of the aperture is inside the cube", "bad"))
        masked = ~(comp >= H.MIN_COMPLETENESS)
        if masked.any():
            issues.append(flag(k, "incomplete", f"{masked.sum()} of {len(comp)} wavelengths masked for spaxel completeness below "
                               f"{H.MIN_COMPLETENESS:.0%}", "check" if np.median(comp) < H.MIN_COMPLETENESS else "note"))
        out["flags"].extend(issues)
        t.attrs.update(survey=cube.get("survey", inst), id=f"{cube.get('id', inst)}:{k}", id_known=pd.notna(cube.get("id")),
                       kind="aperture", aperture_arcsec=rad, flux_calibrated=True,
                       represents="supernova site" if k == "site" else "centre", ra=s["ra_used"] if k == "site" else (host[0] if host else None),
                       dec=s["dec_used"] if k == "site" else (host[1] if host else None))
        m = measure([t], z=z, host=host, sn=(sn_ra, sn_dec), **measure_kw)
        m["spatial_covariance"] = t.attrs.get("spatial_covariance")
        if "covariance_supported" in t:
            m["n_missing_spatial_covariance"] = int(unsupported.sum())
            m["n_edge_spatial_covariance"] = int(t["covariance_edge"].sum())
        m.at[0, "flags"] = list(m.at[0, "flags"]) + F + issues
        levels = {x["level"] for x in F + issues}
        if levels & {"bad", "check"}:
            for q in (c for c in m if c.endswith("_flag")):
                m.at[0, q] = "bad" if "bad" in levels or m.at[0, q] == "bad" else "check"
        out[k] = m.iloc[0]
    return out


# ------------------------------------------------------------------ from a fibre to the whole galaxy
# Calibrated on MaNGA DR17 Pipe3D totals (log_SFR_Ha, K98 Salpeter -> KE12 Kroupa -0.17 dex, distances from sky.COSMO) of star-forming
# galaxies with an SDSS 3" fibre spectrum (tests/validate_hostspectra.py section T; constants chosen on half A of the seeded
# sample, numbers quoted on half B).  log SFR_total = log SFR_fibre + a + b x + c (g-r)_out + d log10 EW(Ha)_fibre, with
# x = -log10 f (f: the fibre's share of the r light) and (g-r)_out the colour of the light outside the fibre; without that
# colour, a + b x only (a_x, b_x).  Error: hypot(fibre SFR error, s0 + s1 x).  The forms were compared by 5-fold
# cross-validation inside half A (NMAD 0.33 for b x alone, 0.29 with the inside-outside colour difference, 0.23 with the
# outer colour and the fibre EW).  Holds for SDSS 3" fibres (their PSF-magnitude flux scale is in a).
# Half A: 272 star-forming galaxies (seed 20261221).  Half B (271), predicted - Pipe3D: median -0.03 dex, NMAD
# 0.22, 73 % / 98 % within 1 / 2 quoted sigma; by light fraction f < 0.07: -0.18, 0.07-0.10: -0.09, 0.10-0.15: -0.02,
# 0.15-0.20: +0.05, > 0.20: +0.07 (the half-A bin below 0.07 was already +0.14 off: flagged 'check').  Light fraction alone:
# NMAD 0.34 with -0.24 ... +0.28 by f; the naive SFR / f is +0.27 too high.  Against MPA-JHU SFR_TOT: -0.10 (0.22); MPA
# against Pipe3D (both 'truths') +0.10 (0.21).  The Pipe3D IMF conversion (-0.17) is an assumption: a sits on it.
# O/H at R_e (PP04 O3N2; Pipe3D gradient fit at R_e): central + 0.044 - 0.126 (1 - r_fib/R_e); half B -0.004 (0.050),
# 70 / 94 %; N2: + 0.043 - 0.134 (1 - r/R_e), -0.002 (0.036), 73 / 96 %; the central value alone is +0.03 / +0.04 high.
TOTAL = dict(a=1.8813, b=0.4478, c=-1.6106, d=-0.6051, a_x=0.2122, b_x=0.483, s0=0.2428, s1=0.0, s0_x=0.1946, s1_x=0.1374, f_min=0.04,
             f_check=0.07, oh_a=0.0441, oh_b=-0.126, oh_s=0.0485, oh_a_n2=0.043, oh_b_n2=-0.1336, oh_s_n2=0.0372,
             note="MaNGA DR17 Pipe3D, half A of 543 star-forming SDSS-fibre galaxies, 2026-12-17")


def fibre_to_total(row, fibre_fraction, fibre_fraction_err=None, colour_out=None, r_ap_over_re=None, cal=None):
    """The whole galaxy's SFR and the gas metallicity at R_e from a spectrum of the centre.

    row: one measure() row of an SDSS-like centre fibre (log_sfr_ha_ap and its error, ew_ha, class, oh_pp04_o3n2 / _n2).
    fibre_fraction: the fibre's share of the galaxy's r light (hostspec.fibre_fraction_mag(fiberMag_r, cModelMag_r), or
    fibre_fraction_apflux); fibre_fraction_err its error (default 10 % of it).  colour_out: g - r (mag) of the light
    outside the fibre, from total and fibre magnitudes: -2.5 log10(10^(-0.4 m_tot) - 10^(-0.4 m_fib)) in g minus the same
    in r.  r_ap_over_re: fibre radius over the galaxy's half-light radius (metallicity gradient term).  cal: constants
    (TOTAL).  Returns dict(log_sfr_total, log_sfr_total_err, oh_re (PP04 O3N2), oh_re_err, oh_re_n2, oh_re_n2_err, flags,
    *_flag, method).

    Below cal['f_min'] of the light in the fibre the SFR is flagged bad; AGN, composite and passive centres give no SFR
    (their Halpha does not trace star formation, or is not detected)."""
    C = TOTAL | (cal or {})
    F, out = [], dict(method="fibre light fraction, outer colour and fibre EW (calibrated on MaNGA Pipe3D)")
    f = float(fibre_fraction) if fibre_fraction is not None else np.nan
    fe = float(fibre_fraction_err) if fibre_fraction_err is not None else 0.1 * f
    x = -np.log10(f) if f > 0 else np.nan
    s, se = float(row.get("log_sfr_ha_ap", np.nan)), float(row.get("log_sfr_ha_ap_err", np.nan))
    ew = float(row.get("ew_ha", np.nan))
    col = float(colour_out) if colour_out is not None else np.nan
    if np.isfinite(col) and np.isfinite(ew):
        v = s + C["a"] + C["b"] * x + C["c"] * col + C["d"] * np.log10(max(ew, 0.5))
        b, sc = C["b"], C["s0"] + C["s1"] * x
    else:
        v = s + C["a_x"] + C["b_x"] * x
        b, sc = C["b_x"], C["s0_x"] + C["s1_x"] * x
        F.append(flag("log_sfr_total", "no_colour", "no colour outside the fibre (or no EW): light-fraction term only, larger error", "check"))
    err = float(np.hypot(np.hypot(se, b * fe / (f * np.log(10)) if f > 0 else np.nan), sc))
    out.update(log_sfr_total=v, log_sfr_total_err=err, fibre_fraction=f)
    if not np.isfinite(x):
        F.append(flag("log_sfr_total", "no_fraction", "no light fraction for the fibre", "bad"))
    elif f < C["f_min"]:
        F.append(flag("log_sfr_total", "fraction_too_small", f"only {f:.0%} of the light in the fibre (below {C['f_min']:.0%}): untested, do not use", "bad"))
    elif f < C.get("f_check", 0.0):
        F.append(flag("log_sfr_total", "small_fraction", f"{f:.0%} of the light in the fibre: the calibration ran 0.15-0.2 dex low there", "check"))
    cls = row.get("class", "")
    if cls != "star-forming":
        F.append(flag("log_sfr_total", "not_star_forming", f"centre classed {cls}: Halpha does not trace the star formation", "bad"))
    if not np.isfinite(s):
        F.append(flag("log_sfr_total", "no_aperture_sfr", "no SFR in the fibre (Halpha or Hbeta not detected or not covered)", "bad"))
    if str(row.get("log_sfr_ha_ap_flag", "")) == "bad":
        F.append(flag("log_sfr_total", "aperture_sfr_bad", "the fibre SFR itself is flagged bad", "bad"))
    q = min(float(r_ap_over_re), 1.0) if r_ap_over_re is not None and np.isfinite(r_ap_over_re) else np.nan
    for key, col_, sfx in (("oh_pp04_o3n2", "oh_re", ""), ("oh_pp04_n2", "oh_re_n2", "_n2")):
        o, oe = float(row.get(key, np.nan)), float(row.get(key + "_err", np.nan))
        out[col_] = o + C["oh_a" + sfx] + (C["oh_b" + sfx] * (1 - q) if np.isfinite(q) else 0.0)
        out[col_ + "_err"] = float(np.hypot(oe, C["oh_s" + sfx]))
    if not np.isfinite(q):
        F.append(flag("oh_re", "no_size", "no R_e: the mean gradient term is left out", "check"))
    out["flags"] = F
    for k in ("log_sfr_total", "oh_re"):
        lv = [g["level"] for g in F if g["what"] == k]
        out[k + "_flag"] = "bad" if "bad" in lv else "check" if "check" in lv else "note" if "note" in lv else ""
    return out

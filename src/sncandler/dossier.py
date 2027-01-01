"""One supernova, by name: what public archives know about it, what sncandler can measure, and what was NOT found.

    d = dossier.build("SN 2011fe")         # or build(ra=, dec=, z=), or build("X", lc="my_lc.csv")
    print(d.card()); d.save("out/")        # JSON, CSV row, picture (use card("zh") for Chinese)

Steps, each service with a status found / not_found / service_failed / not_asked and the reason:
  1 name     TNS (bot marker and key from the environment), CDS Sesame (SIMBAD, NED), ALeRCE for ZTF names.  Positions and
             redshifts of the sources are compared, not silently merged.
  2 dust     Milky Way E(B-V) (SFD98 scale and SF11 = 0.86 x SFD98), CMB-frame redshift.
  3 host     query.find_host on position and redshift only; mass (measure, Taylor+11 scale), size, SN position, escape speed.
             A firm host's spectroscopic redshift replaces the supernova's when the two agree; the card says so.
  4 light    ZTF alert photometry through ALeRCE (difference-image PSF fluxes of >= 5 sigma detections: not survey-grade) and
             Rubin alert photometry (forced fluxes, nJy; the public alert stream), or a file (--lc); lcparams.peak per band; lightcurves.fit_salt with Milky Way dust applied once in the model.
             salt_quality and peak_quality_<band> say 'ok' or why not.  As for the hosts, a number that is not usable is kept
             out of its own key: salt_x1_rejected, not salt_x1, when a parameter sits at its fit limit, the date of maximum is not
             known or the fluxes do not start from zero (zero_level); dm15_<band>_rejected, t_max_<band>_rejected when
             lcparams.peak calls them unreliable.
  5 spectra  TNS and WISeREP public spectra listed with phase; the six nearest maximum downloaded and Si II 6355 measured
             (snspec) only when asked.
  6 hostspec SDSS DR17 fibre spectrum of the host: lines, BPT / WHAN class, Dn4000 (DESI DR1 spectra are noted, not fetched).

Rules.  The host and the redshift are chosen from position and redshift only, never from the light curve.  A service that
fails, or a step that could not run, is never reported as 'nothing there', and one missing part never stops the rest.  Every
number carries an error or says it has none, a unit and a source.  Names and positions are sent to public archives: use this
for public transients.
TNS: TNS_API_KEY, TNS_TNS_ID, TNS_MARKER_TYPE, TNS_MARKER_NAME are read inside this process, sent only to wis-tns.org,
never printed or cached (cache keys and files hold the public request and reply only).  Without them TNS is not_asked.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import http.client
import io
import json
import math
import os
import re
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from . import frames, query, sky
from ._redshifts import Z_MIN, host_spec_mask, spectrum_columns, spectrum_review
from .query import SourceDown

POSITION_NOTICE = ("note: the position is sent to public archives (CDS, TNS, WISeREP, ALeRCE, IRSA, Legacy Surveys, SDSS, NOIRLab, MAST, VizieR, NED); "
                   "do this only for supernovae that are already public")
FOUND, NONE, FAILED, NOT_ASKED = "found", "not_found", "service_failed", "not_asked"
STEPS = ("name", "dust", "host", "lightcurve", "spectra", "hostspec")
TNS = "https://www.wis-tns.org"
ALERCE = "https://api.alerce.online/ztf/v1"
ALERCE_LSST = "https://api-lsst.alerce.online"          # Rubin alerts, no key needed
RUBIN_FIRST_MJD = 60980.0      # ALeRCE holds Rubin alerts of transients from November 2025 on
NJY_ZP = 31.4                  # AB zero point of a flux in nJy
SESAME = ("https://cds.unistra.fr/cgi-bin/nph-sesame/-oxpI/SNVA?", "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oxpI/SNVA?")
SDSS_SAS = ("https://dr17.sdss.org", "https://data.sdss.org")
CATALOGUE_Z = ("GLADE", "voter_catalogue")       # compilations (find_host source names): nearby, GLADE+ zhelio can be flow-corrected
ZTF_BANDS = {1: "ztfg", 2: "ztfr", 3: "ztfi"}
ALERT_ZP = 25.0
ALERCE_ASTROMETRY = 0.15        # arcsec, both axes together: 39 supernovae with a ZTF and a Rubin mean position lie 0.17 apart (median), stated errors 0.01


# ------------------------------------------------------------------ names
_LSST = re.compile(r"^(?:(LSST[-_ ]?A?P[-_ ]?DO|LSST|Rubin|diaObject(?:Id)?)[\s:_-]*)?(\d{17,19})$", re.I)
_IAU = re.compile(r"^(?:(SN|AT|TDE|KN)\s*[-_]?\s*)?((?:1[6-9]|20)\d{2})\s*([A-Za-z]{1,5})$", re.I)
_SURVEY = (("ztf", r"^ZTF\s*(\d{2}[a-z]{7})$", "ZTF{}"), ("asassn", r"^ASAS-?SN\s*-?\s*(\d{2}[a-z]{1,3})$", "ASASSN-{}"),
           ("ptf", r"^PTF\s*-?\s*(\d{2}[a-z]{2,3})$", "PTF{}"), ("ptf", r"^iPTF\s*-?\s*(\d{2}[a-z]{2,3})$", "iPTF{}"),
           ("atlas", r"^ATLAS\s*(\d{2}[a-z]{2,5})$", "ATLAS{}"),
           ("ps", r"^PS1[\s-]+(\d{2}[a-z]{1,4})$", "PS1-{}"), ("ps", r"^PS\s*-?\s*(\d{2}[a-z]{1,4})$", "PS{}"),      # two surveys: PS1-10jh is not PS10jh
           ("gaia", r"^Gaia\s*(\d{2}[a-z]{1,3})$", "Gaia{}"))


def lsst_id(text):
    """The Rubin diaObjectId in a name, as text ('' if there is none): 'LSST-AP-DO-<18 digits>', the older 'LSST-P-DO-...', 'Rubin ...' or the bare
    number.  Ids of the data previews (LSST-DP1-DO-...) count other objects and give ''; a bare number of 19 digits is a ZTF alert, not an object."""
    m = _LSST.match(" ".join(str(text).split()))
    return m.group(2) if m and (m.group(1) or len(m.group(2)) < 19) else ""


def parse_name(text):
    """Normalise a transient name.  Returns dict(kind, name, iau, prefix, note).  kind: iau, lsst (a Rubin diaObjectId, see lsst_id), ztf, asassn, ptf,
    atlas, ps, gaia, ambiguous (e.g. a two-digit year) or other.  IAU suffixes: one letter upper case, two to five lower case (2021aefx)."""
    s = " ".join(str(text).split())
    if lsst_id(s):
        return dict(kind="lsst", name=f"LSST-AP-DO-{lsst_id(s)}", iau="", prefix="", note="")
    if re.match(r"^\d\.\d+e\+?1[678]$", s, re.I):
        return dict(kind="ambiguous", name=s, iau="", prefix="", note="an object id written as a floating-point number has lost its last digits: read id columns as text")
    m = _IAU.match(s)
    if m:
        letters = m.group(3).upper() if len(m.group(3)) == 1 else m.group(3).lower()
        iau = m.group(2) + letters
        note = "" if iau == m.group(2) + m.group(3) else f"suffix case changed to {letters} (IAU convention)"
        return dict(kind="iau", name=f"{(m.group(1) or 'SN').upper()} {iau}", iau=iau, prefix=(m.group(1) or "").upper(), note=note)
    if re.match(r"^(SN|AT)\s*\d{2}[a-z]{1,3}$", s, re.I):
        return dict(kind="ambiguous", name=s, iau="", prefix="", note="two-digit year: give the four-digit year (e.g. SN 2011fe)")
    for kind, pat, fmt in _SURVEY:
        m = re.match(pat, s, re.I)
        if m:
            name, note = fmt.format(m.group(1).lower()), ""
            for old, new, year in (("PS1-", "PS", 15), ("PTF", "iPTF", 13)):          # the older survey had ended: only the newer one gave names in that year
                if name.startswith(old) and int(m.group(1)[:2]) >= year:
                    name = new + name[len(old):]
                    note = f"read as {name}: {old.rstrip('-')} gave no names in 20{m.group(1)[:2]}"
            return dict(kind=kind, name=name, iau="", prefix="", note=note)
    return dict(kind="other", name=s, iau="", prefix="", note="")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "sn"


# ------------------------------------------------------------------ numbers
def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def round_err(v, e, sig=2):
    """(value, error) rounded to `sig` significant digits of the error; unchanged where the error is missing."""
    v, e = _f(v), _f(e)
    if v is None or e is None or e <= 0:
        return v, e
    k = sig - 1 - int(math.floor(math.log10(e)))
    return round(v, k), round(e, k)


def fmt(v, e=None, unit="", sig=2, none_text="no error given"):
    """Text for a value with its error at the error's precision; values without an error say so."""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if not isinstance(v, (int, float, np.integer, np.floating)):
        return str(v)
    if _f(v) is None:
        return "nan"
    u = f" {unit}" if unit else ""
    if _f(e) is not None and e > 0:
        k = sig - 1 - int(math.floor(math.log10(e)))
        d = max(k, 0)
        return f"{round(v, k):.{d}f} ± {round(e, k):.{d}f}{u}"
    txt = f"{float(v):.2f}" if unit == "MJD" else f"{float(v):.4g}"
    return f"{txt}{u} ({none_text})" if none_text else f"{txt}{u}"


def _clean(x):
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return _f(x)
    if x is pd.NA or x is None:
        return None
    return x


# ------------------------------------------------------------------ the record
class Dossier:
    """Everything found for one supernova: .asked (every service and its status), .values (key -> value, err, unit, source,
    note), .extra (tables for the picture; not saved)."""

    def __init__(self, query_text, given=None):
        self.input = dict(text=query_text, **(given or {}))
        self.asked, self.values, self.extra, self.notes = [], {}, {}, []
        self.created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def ask(self, step, service, status, note=""):
        self.asked.append(dict(step=step, service=service, status=status, note=str(note)[:300]))

    def put(self, key, value, err=None, unit="", source="", note=""):
        if isinstance(value, (float, np.floating)) and _f(value) is None:
            return
        num = isinstance(value, (float, np.floating)) and not isinstance(value, bool)
        v, e = value, err
        # Format these only on the card. Rounding log M or P(host) in a saved row can move it across a cut.
        if num and key not in ("z", "z_cmb", "z_phot", "ra", "dec", "ebv_sfd", "ebv_sf11") and not key.startswith(("salt_", "host_", "sn_")):
            if _f(err) is not None:
                v, e = round_err(value, err)
            elif unit not in ("deg", "MJD"):
                v = float(f"{float(value):.4g}")            # no error: keep 4 significant digits, not the float's 16
        self.values[key] = dict(value=_clean(v), err=_clean(e), unit=unit, source=source, note=note)

    def get(self, key, default=np.nan):
        return self.values[key]["value"] if key in self.values and self.values[key]["value"] is not None else default

    def err(self, key, default=np.nan):
        e = self.values.get(key, {}).get("err")
        return default if e is None else e

    def status(self, step):
        """found if any service of the step found something; else service_failed if one failed; else not_found; else not_asked.
        The host step is found only when a host was chosen: rows of other galaxies near the position are not one."""
        # A candidate ID returned by the cone search does not mean its photometry was retrieved.
        s = {a["status"] for a in self.asked if a["step"] == step and not (a["service"].endswith("cone search") and a["status"] == FOUND)}
        if step == "host" and self.get("host_class", "") in ("no_host", "incomplete"):
            s = (s - {FOUND}) | {NONE}
        return next((x for x in (FOUND, FAILED, NONE) if x in s), NOT_ASKED)

    def as_dict(self):
        import sncandler
        return _clean(dict(input=self.input, created_utc=self.created, sncandler=getattr(sncandler, "__version__", ""),
                           steps={s: self.status(s) for s in STEPS}, asked=self.asked, values=self.values, notes=self.notes))

    def row(self):
        return flat(self.as_dict())

    def card(self, lang="en"):
        return card(self.as_dict(), lang)

    def save(self, outdir, picture_too=True, theme="light"):
        """Write <name>.json, <name>.csv (one row) and, if matplotlib is present, <name>.png (theme: light or dark).  Returns the paths."""
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        base = out / _safe(self.get("name", self.input.get("text", "sn")))
        js, table, png = (base.with_name(base.name + x) for x in (".json", ".csv", ".png"))      # not with_suffix: J208.36+40.28 holds dots
        paths = [js, table]
        if picture_too:
            try:
                picture(self, png, theme=theme)
                paths.append(png)
            except ImportError:
                self.notes.append("picture not drawn: matplotlib or pillow is not installed")
            except Exception as e:                      # still save the numbers and the reason the picture is missing
                self.notes.append(f"picture not drawn: {type(e).__name__}: {e}")
        tmp = js.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.as_dict(), indent=1, ensure_ascii=False))
        tmp.replace(js)
        pd.DataFrame([self.row()]).to_csv(table, index=False)
        return paths


def flat(dct):
    """One flat row (dict) from Dossier.as_dict() or its JSON: step statuses, then value, value_err per key."""
    o = {"input": dct["input"].get("text"), **{f"step_{s}": v for s, v in dct["steps"].items()}}
    for k, v in dct["values"].items():
        x = v["value"]
        if isinstance(x, (list, dict)):
            x = json.dumps(x, ensure_ascii=False)
        o[k] = x
        if v.get("err") is not None and not isinstance(v["err"], (list, dict)):
            o[k + "_err"] = v["err"]
    o["failed_services"] = "|".join(sorted({a["service"] for a in dct["asked"] if a["status"] == FAILED}))
    return o


# ------------------------------------------------------------------ services: TNS (POST), Sesame, ALeRCE
TNS_HOST = "www.wis-tns.org"


def tns_ready():
    """True when the four TNS variables are set (checked by name; values never read here)."""
    return all(os.environ.get(k, "").strip() for k in ("TNS_API_KEY", "TNS_TNS_ID", "TNS_MARKER_TYPE", "TNS_MARKER_NAME"))


def _tns_agent():
    t = os.environ["TNS_TNS_ID"].strip()
    return "tns_marker" + json.dumps({"tns_id": int(t) if t.isdigit() else t, "type": os.environ["TNS_MARKER_TYPE"].strip(), "name": os.environ["TNS_MARKER_NAME"].strip()})


def _context():
    try:
        return query._tls()
    except AttributeError:
        import ssl
        return ssl.create_default_context()


def _cache_write(path, body, index):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(body)
    tmp.replace(path)
    with open(path.parent / "INDEX.jsonl", "a") as f:
        f.write(json.dumps({"file": path.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **index}) + "\n")


def _tns_wait():
    """One call after the other, whatever the number of processes."""
    query.shared_wait(TNS_HOST)


def tns_post(endpoint, data, refresh=False, timeout=40):
    """TNS API call (endpoint 'get/object' or 'get/search') -> the reply's 'data', or None for an object TNS does not know
    (TNS answers HTTP 400 for those).  Cached by the public request; the key never enters a cache key, file or message.
    Honours x-rate-limit headers; raises SourceDown when TNS cannot be asked (403 = bot identity refused, 429 = limit)."""
    public = json.dumps(data, sort_keys=True)
    path = query.cache_dir() / "www.wis-tns.org" / (hashlib.sha1((endpoint + public).encode()).hexdigest() + ".json")
    if path.exists() and not refresh:
        return json.loads(path.read_bytes())["data"]
    if not tns_ready():
        raise SourceDown("TNS: credentials not in the environment")
    body = urllib.parse.urlencode({"api_key": os.environ["TNS_API_KEY"], "data": public}).encode()
    for attempt in range(2):
        _tns_wait()
        req = urllib.request.Request(f"{TNS}/api/{endpoint}", data=body, headers={"User-Agent": _tns_agent()})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_context()) as r:
                rem, reset, raw = _f(r.headers.get("x-rate-limit-remaining")), _f(r.headers.get("x-rate-limit-reset")), query.read_body(r, 20_000_001)
            gap = 1.0 if rem is None or rem > 1 else (reset or 60) + 1.0
            query.shared_until(TNS_HOST, time.time() + gap)
            break
        except urllib.error.HTTPError as e:
            e.close()
            query.shared_until(TNS_HOST, time.time() + 1.0)
            if e.code == 400 and endpoint == "get/object":
                return None
            if e.code == 429 and attempt == 0:
                wait = _f(e.headers.get("x-rate-limit-reset", 60))
                if wait is not None and 0 <= wait <= 120:
                    query.shared_until(TNS_HOST, time.time() + wait + 2)
                    continue
            raise SourceDown(f"TNS {endpoint}: HTTP {e.code}" + (" (bot identity refused)" if e.code in (401, 403) else " (rate limit)" if e.code == 429 else "")) from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            raise SourceDown(f"TNS {endpoint}: {type(e).__name__}") from None
    if len(raw) > 20_000_000:
        raise SourceDown(f"TNS {endpoint}: reply exceeds 20 MB")
    try:
        j = json.loads(raw)
    except ValueError:
        raise SourceDown(f"TNS {endpoint}: reply is not JSON") from None
    # An error message can echo parts of the private POST request.
    code = j.get("id_code") if isinstance(j, dict) else None
    if code != 200 or "data" not in j:
        raise SourceDown(f"TNS {endpoint}: invalid reply" + (f" (code {code})" if isinstance(code, int) else ""))
    result = j["data"]
    if result and endpoint == "get/object" and not (isinstance(result, dict) and result.get("objname")):
        raise SourceDown("TNS get/object: missing object name")
    if result and endpoint == "get/search" and not (isinstance(result, list) and all(isinstance(r, dict) and r.get("objname") for r in result)):
        raise SourceDown("TNS get/search: invalid object list")
    _cache_write(path, json.dumps({"data": j["data"]}).encode(), {"url": f"{TNS}/api/{endpoint}", "data": public})
    return j["data"]


def tns_internal(name):
    """The get/search request for a survey name.  By itself TNS looks for the text anywhere in a name: PS26jl also found PS26jla and 25 others, and
    PS15cy, which TNS does not hold, gave the one supernova called PS15cy plus a letter.  A Rubin id is asked as the bare number, which finds both of
    its forms (LSST-P-DO and LSST-AP-DO); it has a fixed length, so it is no part of another one."""
    i = lsst_id(name)
    return {"internal_name": i} if i else {"internal_name": str(name).strip(), "internal_name_exact_match": "1"}


def _said(d, f, *a, **k):
    """f(*a, **k); what it warns of (an old reply that has to stand in, because the archive cannot be asked now) goes to the notes."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        got = f(*a, **k)
    d.notes.extend(t for w in said if issubclass(w.category, UserWarning) and (t := str(w.message)) not in d.notes)
    return got


def _tns(d, endpoint, data, refresh):
    """tns_post for the dossier.  An empty answer or a record without a type changes with time, so after a day it is asked again."""
    from . import services
    return _said(d, services._tns_ask, endpoint, data, refresh)[0]


def tns_file(url, refresh=False, timeout=60):
    """Bytes of a public TNS file. Distinct URLs can have the same basename (including 'spectrum.fits')."""
    if not url.startswith(TNS + "/"):
        raise ValueError("only wis-tns.org files are fetched here")
    public_url = urllib.parse.urlsplit(url)._replace(query="", fragment="").geturl()
    key = hashlib.sha256(url.encode()).hexdigest()
    path = query.cache_dir() / "www.wis-tns.org" / "files" / (key + "_" + _safe(public_url.rsplit("/", 1)[-1])[-160:])
    if path.exists() and not refresh:
        return path.read_bytes(), path
    if not tns_ready():
        raise SourceDown("TNS: credentials not in the environment")
    _tns_wait()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": _tns_agent()}), timeout=timeout, context=_context()) as r:
            b = query.read_body(r, 20_000_001)
    except urllib.error.HTTPError as e:
        e.close()
        raise SourceDown(f"TNS file: HTTP {e.code}") from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
        raise SourceDown(f"TNS file: {type(e).__name__}") from None
    finally:
        query.shared_until(TNS_HOST, time.time() + 1.5)
    if not b.strip() or len(b) > 20_000_000 or b[:200].lstrip().lower().startswith((b"<!doctype", b"<html", b"{")):
        raise SourceDown("TNS file: not a spectrum file")
    _cache_write(path, b, {"url": public_url})
    return b, path


def _sexa(jpos):
    """'14:03:05.71 +54:16:25.2' -> (ra, dec) degrees."""
    a, b = jpos.split()
    h, m, s = (float(x) for x in a.split(":"))
    sg = -1.0 if b.strip().startswith("-") else 1.0
    d, dm, ds = (abs(float(x)) for x in b.split(":"))
    return 15 * (h + m / 60 + s / 3600), sg * (d + dm / 60 + ds / 3600)


def _cell(text, column, name):
    """Number in a user's table cell: None for an empty cell (or nan, none, null, -), degrees for a sexagesimal ra (hours) or dec.
    Anything else raises ValueError with the row and the column: a position or redshift is never dropped in silence."""
    t = str(text).strip()
    if t.lower() in ("", "nan", "none", "null", "na", "n/a", "-", "--"):
        return None
    v = _f(t)
    if v is None and column in ("ra", "dec") and re.fullmatch(r"[-+\u2212]?\d+[:hd\u00b0 ]\s*\d+([:m' ]\s*\d+(\.\d*)?s?\"?)?", t):
        a = [float(x) for x in re.findall(r"\d+(?:\.\d*)?", t)]
        hours = column == "ra" and not ("d" in t or "°" in t)
        if all(x < 60 for x in a[1:]) and ("h" not in t or hours):
            v = (15 if hours else 1) * (-1 if t[0] in "-\u2212" else 1) * sum(x / 60 ** i for i, x in enumerate(a))
    lo, hi = {"ra": (0, 360), "dec": (-90, 90), "z": (Z_MIN, 20), "z_err": (0, 1)}[column]
    if column == "z" and v is not None and v <= Z_MIN:
        raise ValueError(f"{name}: z = '{t}' must be above {Z_MIN}; leave the cell empty if it is not known")
    if v is None or not lo <= v <= hi:
        raise ValueError(f"{name}: {column} = '{t}' is not {'a number' if v is None else f'between {lo} and {hi}'}; leave the cell empty if it is not known")
    return v


def sesame(name):
    """CDS Sesame (SIMBAD and NED).  Returns {resolver: dict or None (zero answers)}; resolvers that report an error are
    left out and listed under '_failed'.  Raises SourceDown when no mirror answers.

    A mirror whose copy of SIMBAD is off answers 'zero' for objects it does hold (seen 2026-12-23), so a zero or an error from SIMBAD
    or NED is asked of the next mirror too, and a position from any of them counts."""
    def ok(b):
        return "" if b"<Sesame" in b and b"</Sesame>" in b else "not a Sesame reply"
    out, failed, errs = {}, {}, []
    for u in SESAME:
        try:
            got = _sesame_reply(query.fetch(u + urllib.parse.quote(name), None, ok, suffix="xml"))
        except SourceDown as e:
            errs.append(str(e))
            continue
        for f in got.pop("_failed"):
            failed.setdefault(f.split(":")[0], f)
        for k, v in got.items():
            if out.get(k) is None:
                out[k] = v
        if all(out.get(k) for k in ("SIMBAD", "NED")):
            break
    if not out and not failed:
        raise SourceDown(" | ".join(errs))
    out["_failed"] = [f for k, f in failed.items() if k not in out]
    return out


def _sesame_reply(b):
    """One Sesame reply -> {resolver: dict or None}, '_failed': [texts]."""
    root = ET.fromstring(b[:b.index(b"</Sesame>") + 9])
    out, failed = {}, []
    for r in root.iter("Resolver"):
        key = {"S": "SIMBAD", "N": "NED", "V": "VizieR"}.get(r.get("name", "?")[:1], r.get("name", "?"))
        info = " ".join((i.text or "") for i in r.findall("INFO")).lower()
        if r.find("jpos") is None:
            if "zero" in info or "nothing" in info or "not found" in info:
                out[key] = None
            else:
                failed.append(f"{key}: {info.strip()[:100] or 'no position'}")
            continue
        ra, dec = _sexa(r.findtext("jpos"))
        e = [_f(r.findtext(k)) for k in ("errRAmas", "errDEmas")]
        z = r.find("z")
        out[key] = dict(ra=ra, dec=dec, err_arcsec=max(x for x in e) / 1000 if all(x is not None for x in e) else None,
                        otype=r.findtext("otype") or "", sptype=r.findtext("spType") or "", oname=r.findtext("oname") or "",
                        aliases=[a.text for a in r.findall("alias") if a.text], ref=r.findtext("refPos") or "",
                        z=_f(z.findtext("v")) if z is not None else None, z_err=_f(z.findtext("e")) if z is not None else None,
                        z_qual=z.findtext("q") if z is not None else "", z_ref=z.findtext("r") if z is not None else "")
    out["_failed"] = failed
    return out


def _json_check(key):
    def ok(b):
        try:
            j = json.loads(b)
        except ValueError:
            return "not JSON: " + b[:80].decode("utf-8", "replace")
        return "" if (key is None and isinstance(j, list)) or (isinstance(j, dict) and key in j) else f"no '{key}' in the reply"
    return ok


def alerce_objects(oid=None, ra=None, dec=None, radius=2.0, refresh=False, live=False):
    """ALeRCE ZTF objects by id or cone (radius arcsec): list of dicts with oid, meanra, meandec, sigmara/dec (alerce_position_error
    knows their two units), ndet, firstmjd.  live: an empty reply older than a day is asked again."""
    p = {"oid": oid, "page_size": 5} if oid else {"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius:g}", "page_size": 20}
    return _growing(f"{ALERCE}/objects/", p, _json_check("items"), refresh, _last_mjd("items"), live)["items"]


def alerce_position_error(o):
    """Error of an ALeRCE mean position in arcsec (RA and Dec together), or None.

    sigmara and sigmadec have two meanings in the same reply.  Objects made by the older pipeline (step_id_corr 'corr_bulk_...',
    'correction_...', '1.1.2') give the scatter of the single detections in DEGREES: 0.1 arcsec is 3e-5.  Later versions (24.5 to 27.6 were seen)
    give the error of the mean in ARCSEC: 0.07 / sqrt(ndet).  Checked on 175 light curves (2026-12-24).  A scatter above 5e-4 degrees (1.8 arcsec)
    is wider than the 1.5 arcsec in which detections are joined to an object, so such a value is in arcsec whatever the version says."""
    a, b = _f(o.get("sigmara")), _f(o.get("sigmadec"))
    if not a and not b:
        return None
    a = (a or 0.0) * math.cos(math.radians(_f(o.get("meandec")) or 0.0))          # both kinds are errors of the coordinate RA
    b = b or 0.0
    version = re.match(r"(\d+)\.", str(o.get("step_id_corr") or ""))
    if (version and int(version.group(1)) >= 2) or b > 5e-4:
        return math.hypot(a, b, ALERCE_ASTROMETRY)
    return math.hypot(a, b) * 3600 / math.sqrt(max(_f(o.get("ndet")) or 1, 1))


def alerce_lightcurve(oid, refresh=False):
    return _growing(f"{ALERCE}/objects/{oid}/lightcurve", None, _json_check("detections"), refresh, _last_mjd("detections"), live=True)


def _growing(url, params, check, refresh, newest, live=False):
    """query.fetch for a reply that grows while an object is observed.  newest(reply): MJD of its last epoch, None for an empty one.  A cached reply
    older than a day is asked again if its last epoch was less than 100 d old when it was stored, and an empty one if live.  When the archive cannot
    be asked again the old reply is returned with a warning that holds its date."""
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    p = query.cache_dir() / urllib.parse.urlsplit(full).netloc / (hashlib.sha1(full.encode()).hexdigest() + ".json")
    old = None
    if not refresh and p.exists() and time.time() - p.stat().st_mtime > 86400:
        b, stored = p.read_bytes(), p.stat().st_mtime
        if not check(b):
            last = newest(json.loads(b))
            if live if last is None else stored / 86400 + 40587 - last < 100:
                old, refresh = b, True
    try:
        new = json.loads(query.fetch(url, params, check, suffix="json", refresh=refresh))
        if old is None or newest(new) is not None or newest(json.loads(old)) is None:
            return new
        p.write_bytes(old)                          # an empty reply does not replace a light curve: keep the old one, ask again next time
        os.utime(p, (stored, stored))
        warnings.warn(f"{urllib.parse.urlsplit(full).netloc} now gives an empty reply; its reply of {time.strftime('%Y-%m-%d', time.gmtime(stored))} is used")
        return json.loads(old)
    except SourceDown as e:
        if old is None:
            raise
        warnings.warn(f"{urllib.parse.urlsplit(full).netloc} cannot be asked now ({str(e)[:80]}); its reply of {time.strftime('%Y-%m-%d', time.gmtime(stored))} is used")
        return json.loads(old)


def _last_mjd(key):
    """The newest epoch in reply[key]: detections or objects."""
    return lambda j: max((x for r in j.get(key) or [] if (x := _f(r.get("lastmjd", r.get("mjd")))) is not None), default=None)


def rubin_objects(oid=None, ra=None, dec=None, radius=1.0, refresh=False, live=False):
    """ALeRCE's Rubin objects by diaObjectId or cone (radius arcsec) -> list of dicts like alerce_objects; oid is an int of 18 digits."""
    if oid:
        try:
            return [_growing(f"{ALERCE_LSST}/object_api/object", {"oid": str(oid), "survey_id": "lsst"}, _json_check("oid"), refresh, lambda j: _f(j.get("lastmjd")))]
        except SourceDown as e:
            if _down_or_absent(e) == NONE:
                return []
            raise
    p = {"survey": "lsst", "ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius:g}", "page_size": 100}
    items = _growing(f"{ALERCE_LSST}/object_api/list_objects", p, _json_check("items"), refresh, _last_mjd("items"), live)["items"]
    return list({o["oid"]: o for o in items}.values())            # one row per classifier


def rubin_lightcurve(oid, refresh=False):
    """ALeRCE's reply for one Rubin object: dict(detections, non_detections, forced_photometry).  See rubin_fluxes."""
    return _growing(f"{ALERCE_LSST}/lightcurve_api/lightcurve", {"survey_id": "lsst", "oid": str(oid)}, _json_check("detections"), refresh, _last_mjd("detections"), live=True)


def rubin_class(oid, refresh=False):
    """The best class of ALeRCE's newest stamp classifier for a Rubin object: dict(class_name, probability, classifier_name) or None.  It sees the
    images of one alert (SN, AGN, VS, asteroid or bogus): neither a spectrum nor a light curve, and no supernova type."""
    rows = json.loads(query.fetch(f"{ALERCE_LSST}/probability_api/probability", {"oid": str(oid), "survey_id": "lsst"}, _json_check(None), suffix="json", refresh=refresh))
    rows = [r for r in rows if str(r.get("classifier_name", "")).startswith("stamp_classifier") and r.get("ranking") == 1 and _f(r.get("probability")) is not None]
    return max(rows, key=lambda r: _f(r.get("classifier_version")) or 0, default=None)


def rubin_fluxes(lc, min_reliability=0.3):
    """rubin_lightcurve reply -> (flux table, report): lightcurves.read_lsst, which says what is dropped and why."""
    from . import lightcurves as L
    return L.read_lsst({k: lc.get(k) or [] for k in ("detections", "forced_photometry")}, min_reliability=min_reliability)


def alerce_class(oid, refresh=False):
    return json.loads(query.fetch(f"{ALERCE}/objects/{oid}/probabilities", None, _json_check(None), suffix="json", refresh=refresh))


def _down_or_absent(e):
    """A 404 from a REST service that names the object in its path means 'no such record', not a failure."""
    return NONE if re.search(r"\bHTTP(?: Error)? 404\b", str(e)) else FAILED


def alert_fluxes(lc, min_drb=0.3, min_rb=0.2):
    """ALeRCE detections -> common flux table (zp 25, AB-like ZTF PSF magnitudes on the difference image).  Negative
    difference fluxes (isdiffpos false) are kept with a minus sign.  Drops 'dubious' rows and real-bogus scores below min_drb
    (deep real-bogus), or below min_rb where drb is missing: alerts issued before drb existed (until mid-2019) carry drb = 0,
    and cutting on that removed the whole peak of SN 2019ein.  The position is already known, so the cuts are loose.
    Returns (table, report); non-detections are only limits (diffmaglim), kept apart."""
    # A missing candid must not cast the other 64-bit IDs to float or merge unrelated detections.
    d = pd.DataFrame(lc.get("detections") or [], dtype=object)
    rep = dict(detections=len(d), dropped_dubious=0, dropped_realbogus=0, dropped_band=0, dropped_sign=0, dropped_invalid=0, dropped_repeats=0, kept=0)
    cols = ["mjd", "band", "flux", "flux_err", "zp", "candid"]
    if not len(d):
        return pd.DataFrame(columns=cols), rep
    d["band"] = pd.to_numeric(d["fid"], errors="coerce").map(ZTF_BANDS)
    dub = d.get("dubious", pd.Series(False, index=d.index)).astype(str).str.strip().str.lower().isin(["1", "1.0", "t", "true"])
    drb = pd.to_numeric(d["drb"], errors="coerce") if "drb" in d else pd.Series(np.nan, index=d.index)
    rb = pd.to_numeric(d["rb"], errors="coerce") if "rb" in d else pd.Series(np.nan, index=d.index)
    bad_rb = np.where(drb > 0, drb < min_drb, rb < min_rb)
    rep.update(dropped_dubious=int(dub.sum()), dropped_realbogus=int((~dub & bad_rb).sum()), dropped_band=int((~dub & ~bad_rb & d.band.isna()).sum()))
    d = d[~dub & ~bad_rb & d.band.notna()].copy()
    flag = d.get("isdiffpos", pd.Series("", index=d.index)).astype(str).str.strip().str.lower()
    sign = np.select([flag.isin(["1", "1.0", "t", "true"]), flag.isin(["-1", "-1.0", "0", "0.0", "f", "false"])], [1., -1.], default=np.nan)
    rep["dropped_sign"] = int(np.isnan(sign).sum())
    f = sign * 10 ** (-0.4 * (pd.to_numeric(d.magpsf, errors="coerce") - ALERT_ZP))
    ids = d.get("candid", pd.Series(index=d.index, dtype="string")).astype("string").str.strip()
    t = pd.DataFrame({"mjd": pd.to_numeric(d.mjd, errors="coerce"), "band": d.band, "flux": f,
                      "flux_err": np.abs(f) * pd.to_numeric(d.sigmapsf, errors="coerce") * np.log(10) / 2.5,
                      "zp": ALERT_ZP, "candid": ids.mask(ids.str.lower().isin(["", "nan", "null", "none"]))})
    t = t[np.isfinite(t.mjd) & np.isfinite(t.flux) & np.isfinite(t.flux_err) & (t.flux_err > 0)].sort_values("mjd", kind="stable")
    n = len(t)
    rep["dropped_invalid"] = len(d) - rep["dropped_sign"] - n
    t = t[t.candid.isna() | ~t.candid.duplicated()]
    t = t.drop_duplicates(["mjd", "band"]).reset_index(drop=True)          # ZTF can issue several alerts for one exposure
    rep["dropped_repeats"] = n - len(t)
    rep["kept"] = len(t)
    return t, rep


# ------------------------------------------------------------------ redshift and position choices (pure)
def choose_position(sources, user=None):
    """Adopted position: the user's, else the first source in the order given.  sources: list of dict(src, ra, dec, err_arcsec).
    Returns (adopted dict, offsets list of (src, arcsec), conflict text)."""
    pos = [dict(user, src="user")] if user else []
    for s in sources:
        if s:
            ra, dec = _f(s.get("ra")), _f(s.get("dec"))
            if ra is not None and dec is not None and 0 <= ra <= 360 and -90 <= dec <= 90:
                pos.append(dict(s, ra=ra, dec=dec))
    if not pos:
        return None, [], ""
    a = pos[0]
    off = [(s["src"], float(sky.separation(a["ra"], a["dec"], s["ra"], s["dec"]))) for s in pos[1:]]
    far = [f"{k} {x:.1f}\"" for k, x in off if x > 3.0]
    return a, off, ("sources disagree on the position: " + ", ".join(far)) if far else ""


def _zvalue(value):
    z = _f(value)
    return z if z is not None and z > Z_MIN else None


def _zerr(value):
    e = _f(value)
    return e if e is not None and e >= 0 else None


def choose_redshift(sn, host=None, user=None):
    """Adopted heliocentric redshift, chosen without any light-curve quantity.

    sn    supernova-side values in order of preference: dicts value, err, kind, source
    host  dict(klass, zspec, zspec_err, state, src) from find_host, or None
    user  dict(value, err) or None
    Order: the user's value; a FIRM host's spectroscopic z if it agrees with the supernova's (find_host state 'consistent')
    or no supernova z exists; else the first supernova value.  Returns (choice dict, disagreements list of text)."""
    sn = [dict(c, value=z, err=_zerr(c.get("err"))) for c in sn if (z := _zvalue(c.get("value"))) is not None]
    uz = _zvalue((user or {}).get("value"))
    given = dict(value=uz, err=_zerr(user.get("err")), kind="given by the user", source="user") if uz is not None else None
    compare = ([given] if given else []) + sn
    dis = []
    for i, a in enumerate(compare):
        for b in compare[i + 1:]:
            tol = max(0.003, 3 * math.hypot(_f(a.get("err")) or 0, _f(b.get("err")) or 0))
            if abs(a["value"] - b["value"]) > tol:
                dis.append(f"{a['source']} {a['value']:.5g} vs {b['source']} {b['value']:.5g}")
    if given:
        return given, dis
    h = dict(host or {})
    h.update(zspec=_zvalue(h.get("zspec")), zspec_err=_zerr(h.get("zspec_err")))
    review = spectrum_review(h["zspec"], h.get("src"), h.get("state"), h.get("zspec_review"))
    usable = h.get("klass") == "firm" and h["zspec"] is not None and not review and "sn_" not in str(h.get("src", ""))
    glade = str(h.get("src", "")).startswith(CATALOGUE_Z)
    if usable and glade and sn:
        usable = False           # GLADE+ is a compilation; nearby, its zhelio can be flow-corrected (M101: 0.00156 against 0.00080 measured)
    if usable and (h.get("state") == "consistent" or (not sn and h.get("state") == "no_transient_z")):
        why = ("galaxy catalogue GLADE+ (a compilation; nearby it may hold a flow-corrected value)" if glade else "host spectrum") + (
            "; agrees with the supernova's" if h["state"] == "consistent" else "; no supernova redshift to compare")
        return dict(value=h["zspec"], err=h.get("zspec_err"), kind=why, source=f"host ({h.get('src')})"), dis
    if glade and sn and _f(h.get("zspec")) is not None and abs(h["zspec"] - sn[0]["value"]) > max(0.001, 3 * math.hypot(_f(h.get("zspec_err")) or 0, _f(sn[0].get("err")) or 0)):
        dis.append(f"host catalogue {h['zspec']:.5g} ({h.get('src')}, not adopted: a compilation) vs {sn[0]['source']} {sn[0]['value']:.5g}")
    if _f(h.get("zspec")) is not None and h.get("state") == "inconsistent":
        dis.append(f"host spectrum {h['zspec']:.5g} ({h.get('src')}) vs supernova {sn[0]['value']:.5g}" if sn else "host spectrum without supernova z")
    return (dict(sn[0]) if sn else None), dis


def coverage(t, t0, z, snr=5.0, window=(-10.0, 40.0)):
    """Sampling rule in the spirit of ZTF DR2's coverage flag, on points with S/N >= snr in rest phase window around t0:
    at least 7 points, 2 bands, 2 before and 2 after t0.  The visits of one night in one band count as one point (counts: visits holds all).
    Returns (pass, reasons, counts)."""
    if t is None or not len(t) or _f(t0) is None:
        return False, ["no maximum"], {}
    if _zvalue(z) is None:
        return False, ["no redshift for rest-frame coverage"], {}
    from . import lightcurves as L
    # S/N is independent of the zero point. Keep supporting flux/error pairs in arbitrary common units.
    t, _, _ = L._fit_rows(t if "zp" in t else t.assign(zp=0.))
    p = (t.mjd.to_numpy(float) - float(t0)) / (1 + float(z))
    k = (t.flux.to_numpy(float) / t.flux_err.to_numpy(float) >= snr) & (p >= window[0]) & (p <= window[1])
    x = pd.DataFrame(dict(band=t.band.map(L._survey_band).to_numpy(), mjd=t.mjd.to_numpy(float), after=p >= 0))[k]
    x["night"] = x.groupby("band").mjd.transform(L.night_labels)
    x = x.groupby(["band", "night"]).after.first()            # twenty visits of one night in one band say as much as one
    c = dict(n=len(x), bands=int(x.index.get_level_values("band").nunique()), before=int((~x.astype(bool)).sum()), after=int(x.astype(bool).sum()), visits=int(k.sum()))
    why = [r for r, bad in (("fewer than 7 points", c["n"] < 7), ("one band only", c["bands"] < 2), ("fewer than 2 before maximum", c["before"] < 2),
                            ("fewer than 2 after maximum", c["after"] < 2)) if bad]
    return not why, why, c


def _rubin_table(t):
    """A csv of Rubin sources or forced sources (TAP, Fink's 'r:' columns, ALeRCE) -> (flux table in nJy, rows dropped by reason; see lightcurves.read_lsst),
    or None if it is not one."""
    from . import lightcurves as L
    names = {re.sub(r"^r:", "", str(c)).strip().lower() for c in t.columns}
    if "band" not in names or not any({f, f + "err"} <= names for f in ("psfflux", "psfdiffflux")):
        return None
    out, said = L.read_lsst(t)
    return out.assign(zpsys="ab"), {k: v for k, v in said.items() if k.startswith("dropped") and v}


def read_lc(path, t_discovery=None, *, position=None):
    """A light-curve file in a format lightcurves reads (SNANA text, ZTF DR2 csv, IPAC ZTF forced, ATLAS forced) or a plain
    csv with mjd, band, flux, flux_err, zp and optional zpsys (alias magsys, default AB), or a csv of Rubin sources in nJy (_rubin_table); .gz too.
    With position=(ra, dec) in degrees, reject IPAC files requested more than 3 arcsec away.
    Returns (table, source text)."""
    from . import lightcurves as L
    kind = ""
    with L._open(path) as f:                          # the line that names the columns decides, however long the header is
        for line in f:
            w = line.replace("###", "", 1).split()
            kind = ("snana" if w[:1] == ["VARLIST:"] else "ipac" if L._ipac_header(line) else "atlas" if {"MJD", "uJy"} <= set(w)
                    else "dr2" if re.search(r"mjd\s+filter\s+flux\s+flux_err", line) else "")
            if kind:
                break
    if kind == "snana":
        return L.read_snana(path)[1], "SNANA text file"
    if kind == "ipac":
        if _f(t_discovery) is None:
            raise ValueError("IPAC forced photometry needs a discovery date for its baseline: none known")
        with L._open(path) as f:
            ra, dec, raw = L.read_ztf_forced(f.read())
        if position is not None and np.isfinite([ra, dec]).all() and sky.separation(ra, dec, *position) > 3:
            raise ValueError("IPAC requested position is more than 3 arcsec from the adopted supernova position")
        t, rep = L.clean_ztf_forced(raw, t_discovery)
        few = [g["group"] for g in rep["groups"] if g["used"] and g["few_baseline"]]
        lost = [g["group"] for g in rep["groups"] if not g["used"]]
        return t, (f"IPAC ZTF forced photometry, cleaned (baseline before MJD {t_discovery - 20:.0f}; {rep['kept']} of {rep['rows']} rows"
                   + (f"; invalid status: {rep['lost_invalid_status']}" if rep.get("lost_invalid_status") else "")
                   + (f"; unknown codes: {rep['unknown_codes']}" if rep.get("unknown_codes") else "")
                   + (f"; retained warnings: {rep['kept_warnings']}" if rep.get("kept_warnings") else "")
                   + (f"; assumed 30 s exposure: {rep['assumed_exptime']}" if rep.get("assumed_exptime") else "")
                   + (f"; rows lost by status code {rep['lost_codes']}" if rep["lost_codes"] else "") + (f"; too few baseline epochs, dropped: {', '.join(lost)}" if lost else "")
                   + (f"; fewer than 30 baseline epochs: {', '.join(few)}" if few else "") + ")")
    if kind == "atlas":
        with L._open(path) as f:
            return L.read_atlas_forced(f.read()), "ATLAS forced photometry (template-change zero steps NOT removed)"
    if kind == "dr2":
        return L.read_ztf_dr2(path)[1], "ZTF DR2 light-curve file (flag & 31 == 0)"
    t = pd.read_csv(path, comment="#", dtype={"band": str})
    need = {"mjd", "band", "flux", "flux_err", "zp"}
    if not need <= set(t.columns):
        rubin = _rubin_table(t)
        if rubin is not None:
            t, lost = rubin
            return t, "Rubin table, PSF fluxes on difference images, nJy" + (f" (rows left out: {', '.join(f'{k[8:]} {v}' for k, v in lost.items())})" if lost else "")
        raise ValueError(f"unknown light-curve format; a plain csv needs columns {sorted(need)}")
    return t, "user table (mjd, band, flux, flux_err, zp)"


def zero_level(t, z=None):
    """(text, usable): the text says that the fluxes do not start from zero ('' when they do), usable is False when that spoils them.
    Not usable: over 30 % of the points of 5 sigma or more are negative (alerts are all such points); on REAL alerts that happened
    with .3 to .7 of the peak in the reference.  Doubtful: before the supernova (more than 30 rest days ahead of the brightest
    point) the median of a band that saw the supernova is beyond 1 sigma; not usable when it is also a tenth of the band's peak.  The
    noise of empty forced-photometry epochs, half of it negative, is neither.  A table that left out its negative fluxes (YSE DR1) has
    a positive median without any offset: doubtful, and nothing to subtract."""
    x = t.flux.to_numpy(float) / t.flux_err.to_numpy(float)
    big = np.abs(x) >= 5
    neg = float((x[big] < 0).mean()) if big.any() else 0.0
    if neg > 0.3:
        return (f"{neg:.0%} of the light-curve points above 5 sigma are negative: the reference image probably contains the supernova (or its host varies); "
                "the light curve cannot be used as it is"), False
    if (x >= 5).any():
        from . import lightcurves as L
        # Compare early fluxes to a peak on the same system, including when one passband has several systems.
        system = L.magnitude_systems(t).to_numpy(str)
        if len(np.unique(system)) > 1:
            checks = [zero_level(t.loc[system == s], z) for s in np.unique(system)]
            return "; ".join(note for note, _ in checks if note), all(ok for _, ok in checks)
        f = t.flux.to_numpy(float) * 10 ** (-0.4 * (t.zp.to_numpy(float) - 25))
        before = t.mjd.to_numpy(float) < t.mjd.to_numpy(float)[np.argmax(np.where(x >= 5, f, -np.inf))] - 30 * (1 + (_f(z) or 0.0))
        off = []
        for b in sorted(set(t.band[before])):
            here = (t.band == b).to_numpy()
            q, seen = x[before & here], here & ~before & (x >= 5)
            if len(q) >= 10 and abs(np.median(q)) > 1 and seen.any():
                off.append((abs(np.median(f[before & here])) / f[seen].max(),
                            f"the {b} fluxes before the supernova are not zero (median {np.median(q):+.1f} sigma of {len(q)} points): subtract a baseline first"))
        if off and (x >= 0).all() and (x < 2).sum() >= 3:
            return ("not one flux is negative, though several are within 2 sigma of zero: negative fluxes were probably left out of this table; "
                    "its faint epochs are too bright"), True
        if off:
            return max(off)[1], max(off)[0] < 0.1
    return "", True


def bloom_chance(sep, r_half, r_mag):
    """Chance that an unrelated galaxy of magnitude r or brighter lies within sep of a point (arcsec): Bloom+02, 1 - exp(-pi R^2 n),
    R^2 = sep^2 + 4 r_half^2, with the sky counts of Hogg+97, n = 10^(.334 (r - 22.963) + 4.320) / (3600^2 .334 ln 10)."""
    n = 10 ** (0.334 * (r_mag - 22.963) + 4.320) / (3600.0 ** 2 * 0.334 * math.log(10))
    return 1 - math.exp(-math.pi * (sep ** 2 + 4 * (_f(r_half) or 0.0) ** 2) * n)


# ------------------------------------------------------------------ the steps
def _resolve(d, name, refresh):
    pn = parse_name(name) if name else dict(kind="none", name="", iau="", prefix="", note="")
    d.put("name_parsed", pn["name"], source="sncandler names", note=pn["note"])
    if pn["kind"] == "ambiguous":
        d.notes.append(f"name '{name}' is ambiguous: {pn['note']}")
    pos, sn_z, types, aliases, st = {}, [], [], set(), dict(tns=None, ztf=pn["name"] if pn["kind"] == "ztf" else "", alias_src=set())

    def take_tns(o):
        st["tns"] = d.extra["tns"] = o
        d.put("iau_name", f"{o.get('name_prefix') or 'AT'} {o['objname']}", source="TNS")
        e = _f(o.get("radeg_err"))
        pos["TNS"] = dict(src="TNS", ra=_f(o.get("radeg")), dec=_f(o.get("decdeg")), err_arcsec=e * 3600 if e else None)
        types.append(("TNS", (o.get("object_type") or {}).get("name") or "unclassified"))
        aliases.update(x.strip() for x in str(o.get("internal_names") or "").split(","))
        st["alias_src"].add("TNS")
        if _f(o.get("host_redshift")) is not None:
            sn_z.append(dict(value=_f(o["host_redshift"]), err=None, kind="host galaxy as reported to TNS; how it was measured is not stated", source="TNS host_redshift"))
        if _f(o.get("redshift")) is not None:
            sn_z.append(dict(value=_f(o["redshift"]), err=None, kind="from the TNS classification; often a supernova-template fit", source="TNS redshift"))
        if o.get("hostname"):
            d.put("tns_hostname", o["hostname"], source="TNS")
        if o.get("discoverydate"):
            from astropy.time import Time
            try:
                mjd = float(Time(str(o["discoverydate"]).strip().replace(" ", "T")).mjd)
            except ValueError:
                d.notes.append("TNS discovery date could not be read; no date adopted")
            else:
                d.put("discovery_mjd", round(mjd, 3), None, "MJD", "TNS", "discovery date as reported")
        st["ztf"] = st["ztf"] or next((a for a in sorted(aliases) if a and parse_name(a)["kind"] == "ztf"), "")

    def ask_tns(objname, how):
        try:
            if not objname:
                hits = _tns(d, "get/search", tns_internal(pn["name"]), refresh)
                names = sorted({h["objname"] for h in hits or []})
                if len(names) > 1:
                    message = f"Multiple TNS events for {pn['name']}: {', '.join(names)}. Specify the IAU name and check the epoch."
                    d.ask("name", "TNS", FOUND, message)
                    d.notes.append(message)
                    d.put("tns_candidates", names, source="TNS")
                    return
                objname = names[0] if len(names) == 1 else ""
            o = _tns(d, "get/object", {"objname": objname, "spectra": "1", "photometry": "0"}, refresh) if objname else None
            o = o if isinstance(o, dict) and o.get("objname") else None
            d.ask("name", "TNS", FOUND if o else NONE, f"{o.get('name_prefix', '')} {o['objname']} ({how})" if o else f"TNS does not know {objname or pn['name']}")
            if o:
                take_tns(o)
        except SourceDown as e:
            d.ask("name", "TNS", FAILED, e)
    if not name:
        d.ask("name", "TNS", NOT_ASKED, "no name given")
    elif not tns_ready():
        d.ask("name", "TNS", NOT_ASKED, "TNS bot marker and key are not in the environment")
    elif pn["kind"] == "ambiguous":
        d.ask("name", "TNS", NOT_ASKED, "the name does not say which object it is")
    elif pn["kind"] == "other":
        pass                                                       # asked below: by the IAU name SIMBAD knows, else as a survey name
    else:
        ask_tns(pn["iau"], "by name" if pn["iau"] else "by survey name")
    # Resolving the same ambiguous alias via another service can mix different explosions.
    if d.get("tns_candidates", None):
        return [], []
    # Sesame: SIMBAD and NED
    tns = st["tns"]

    def ask_cds(want):
        for nm in want:
            try:
                with query._refreshing(refresh):
                    s = sesame(nm)
            except SourceDown as e:
                d.ask("name", "SIMBAD+NED (Sesame)", FAILED, e)
                break
            if not any(s.get(k) for k in ("SIMBAD", "NED")) and nm != want[-1] and not s["_failed"]:
                continue
            for f in s["_failed"]:
                d.ask("name", f.split(":")[0], FAILED, f)
            for k in ("SIMBAD", "NED"):
                if k not in s:
                    continue
                r = s[k]
                d.ask("name", k, FOUND if r else NONE, (f"{nm}: {r['otype']} {r['oname']}" if r else f"{nm}: zero answers"))
                if not r:
                    continue
                pos[k] = dict(src=k, ra=r["ra"], dec=r["dec"], err_arcsec=r["err_arcsec"])
                aliases.update(r["aliases"])
                st["alias_src"].add(k)
                if k == "SIMBAD":
                    types.append(("SIMBAD", f"{r['sptype']} (object type {r['otype']})" if r["sptype"] else f"object type {r['otype']}"))
                    if r["z"] is not None:
                        sn_z.append(dict(value=r["z"], err=r["z_err"], kind=f"SIMBAD quality {r['z_qual'] or '?'}, ref {r['z_ref'] or '?'}; host or supernova not stated",
                                         source="SIMBAD"))
            break
    if pn["kind"] == "iau":
        pre = (tns or {}).get("name_prefix") or pn["prefix"] or "SN"
        want = [f"{pre} {pn['iau']}", f"{'AT' if pre == 'SN' else 'SN'} {pn['iau']}"]
    else:
        want = [pn["name"]] if name and pn["kind"] not in ("ambiguous", "lsst") else []       # the CDS does not hold Rubin ids
        want += [f"{tns.get('name_prefix') or 'SN'} {tns['objname']}"] if tns else []
    if not want:
        d.ask("name", "SIMBAD", NOT_ASKED, "no usable name")
    ask_cds(want)
    if tns is None and name and tns_ready() and pn["kind"] != "iau":           # second chance: TNS by the IAU name SIMBAD knows
        iau = next((p["iau"] for p in map(parse_name, sorted(a for a in aliases if a)) if p["kind"] == "iau"), "")
        if iau:
            ask_tns(iau, "IAU name from SIMBAD")
        elif pn["kind"] == "other":
            ask_tns("", "by survey name")
            if d.get("tns_candidates", None):
                return [], []
            if st["tns"] and not pos.keys() & {"SIMBAD", "NED"}:
                ask_cds([f"{st['tns'].get('name_prefix') or 'SN'} {st['tns']['objname']}"])
    # ALeRCE by ZTF name (from the input, TNS or any alias)
    ztf = st["ztf"] or next((a for a in sorted(aliases) if a and parse_name(a)["kind"] == "ztf"), "")
    if ztf:
        ztf = parse_name(ztf)["name"]
        try:
            it = [o for o in _said(d, alerce_objects, oid=ztf, refresh=refresh) if parse_name(o.get("oid", ""))["name"] == ztf]
            d.ask("name", "ALeRCE", FOUND if it else NONE, ztf)
            if it:
                o = it[0]
                pos["ALeRCE"] = dict(src="ALeRCE", ra=_f(o["meanra"]), dec=_f(o["meandec"]), err_arcsec=alerce_position_error(o))
                d.extra["alerce_object"] = o
        except SourceDown as e:
            d.ask("name", "ALeRCE", FAILED, e)
    elif name:
        d.ask("name", "ALeRCE", NOT_ASKED, "no ZTF name from the input or TNS (asked by position in the light-curve step)")
    d.extra["ztf"] = ztf
    d.extra["rubin"] = rubin = sorted({i for i in map(lsst_id, [name or "", *aliases]) if i})
    if rubin:
        try:
            got = [o for i in rubin for o in _said(d, rubin_objects, i, refresh=refresh)]
            d.ask("name", "ALeRCE (Rubin)", FOUND if got else NONE, ", ".join(rubin))
            if got:
                o = max(got, key=lambda o: _f(o.get("n_det")) or 0)
                pos["Rubin"] = dict(src="ALeRCE (Rubin)", ra=_f(o["meanra"]), dec=_f(o["meandec"]), err_arcsec=alerce_position_error(dict(o, step_id_corr="27.")))
        except SourceDown as e:
            d.ask("name", "ALeRCE (Rubin)", FAILED, e)
    aliases.discard("")
    if aliases:
        d.put("other_names", sorted(aliases), source=", ".join(sorted(st["alias_src"])))
    if types:
        d.put("type", "; ".join(f"{t} ({s})" for s, t in types), source=", ".join(s for s, _ in types))
        from .labels import family
        other = [f"{t} ({s})" for s, t in types if family(re.sub(r"\s*\(object type.*", "", t)) == "non-Ia"]
        if other:
            d.notes.append(f"classified as {', '.join(other)}: a SALT fit and a Si II velocity only have a meaning for Type Ia supernovae")
    order = [pos[k] for k in ("Rubin", "ALeRCE", "TNS", "SIMBAD", "NED") if k in pos]
    # SIMBAD (value, error, reference) first; TNS host_redshift last: on ZTF DR2 it was the wrong one in 3 of 4 disagreements (2020kdb 0.24, DR2 0.124)
    sn_z.sort(key=lambda c: {"SIMBAD": 0, "TNS redshift": 1, "TNS host_redshift": 2}.get(c["source"], 3))
    sim = next((t for s_, t in types if s_ == "SIMBAD"), "")            # SIMBAD's codes: ev is any transient (PS1-10jh), gB a gamma-ray burst, No* a nova
    if st["tns"] is None and "SIMBAD" in pos and not re.search(r"object type (SN|AT|Transient|Candidate_SN|\?|ev\b|gB\b|KN|No[*?])", sim):
        d.extra["not_transient"] = f"{name} is not a transient in TNS, and SIMBAD calls it '{sim}'"
    return order, sn_z


def _tns_cone(d, ra, dec, refresh, radius=3.0):
    """IAU name of the one TNS object within `radius` arcsec of a given position, else None (several are listed, not chosen)."""
    svc = f"TNS by position ({radius:g}\")"
    if not tns_ready():
        d.ask("name", svc, NOT_ASKED, "TNS bot marker and key are not in the environment")
        return None
    try:
        hits = _tns(d, "get/search", {"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius:g}", "units": "arcsec"}, refresh)
    except SourceDown as e:
        d.ask("name", svc, FAILED, e)
        return None
    names = sorted({f"{h.get('prefix') or 'AT'} {h['objname']}" for h in hits or []})
    d.ask("name", svc, FOUND if names else NONE, ", ".join(names) or "no TNS object there")
    if len(names) > 1:
        d.put("tns_candidates", names, source="TNS")
        d.notes.append(f"{len(names)} TNS objects within {radius:g}\" of the position: {', '.join(names)}; none adopted")
    return names[0] if len(names) == 1 else None


def _dust(d, ra, dec, z, z_err, refresh, parts=STEPS):
    # A host measurement needs the CMB-frame distance redshift even when the dust query is disabled.
    if _f(z) is not None and {"dust", "host", "hostspec"}.intersection(parts):
        zc = frames.zcmb(z, ra, dec)
        ec = z_err * (1 + zc) / (1 + z) if _f(z_err) is not None else None
        d.ask("dust", "CMB frame", FOUND, "frames.zcmb (Planck 2018 dipole)")
        d.put("z_cmb", zc, ec, "", "frames.zcmb", "from the adopted heliocentric z; peculiar velocity not removed")
    else:
        d.ask("dust", "CMB frame", NOT_ASKED, "no redshift" if _f(z) is None else "step switched off")
    if "dust" not in parts:
        d.ask("dust", "Milky Way E(B-V)", NOT_ASKED, "step switched off")
        return
    try:
        from . import _env
        if _env("SFD"):
            e = {"sfd": frames.ebv(ra, dec, "sfd"), "sf11": frames.ebv(ra, dec, "sf11")}
            src = "SFD98 maps on disk ($SNCANDLER_SFD)"
        else:
            with query._refreshing(refresh):
                e, src = query.irsa_ebv(ra, dec), "IRSA dust service (SFD98 at the reference pixel)"
        d.ask("dust", "Milky Way E(B-V)", FOUND, src)
        d.put("ebv_sfd", e["sfd"], 0.16 * e["sfd"], "mag", src, "SFD98 scale; error = SFD98's stated 16 %")
        d.put("ebv_sf11", e["sf11"], 0.16 * e["sf11"], "mag", src, "0.86 x SFD98 (Schlafly & Finkbeiner 2011): the value for an F99 R_V 3.1 law")
    except (SourceDown, FileNotFoundError, OSError) as x:
        d.ask("dust", "Milky Way E(B-V)", FAILED, x)


def _independent_spectra(t, direct):
    keep = host_spec_mask(t, default=direct)
    if "pedigree" in t:
        keep &= ~t.pedigree.astype("string").str.strip().str.lower().str.startswith("sn_", na=False)
    return t[keep]


def _record_spectrum_review(d, hd):
    """Do not equate a firm position with a usable source of redshift."""
    review = spectrum_review(hd["zspec"], hd.get("src"), hd.get("state"), hd.get("zspec_review"))
    hd["zspec_review"] = review
    old = d.values.pop("host_zspec_review", {}).get("note")
    if old and old in d.notes:
        d.notes.remove(old)
    if not review:
        return
    message = ("Very low 6dFGS redshift. Check the spectrum and distance independently before use."
               if review == "nearby_6df" else f"Check the host spectrum before use ({review}).")
    d.put("host_zspec_review", review, source=hd.get("src", ""), note=message)
    if message not in d.notes:
        d.notes.append(message)


def _host(d, ra, dec, z, z_err, pos_err, refresh):
    opts = {k: d.input[k] for k in ("ls_layer", "southern_spectra") if d.input.get(k)}
    try:
        r, bad, T = query.find_host(ra, dec, z if _f(z) is not None else np.nan, z_err if _f(z_err) is not None else np.nan,
                                    refresh=refresh, **opts)
    except Exception as e:          # a bug or an unwrapped network error must not stop the dossier
        d.ask("host", "find_host", FAILED, f"{type(e).__name__}: {e}")
        return None
    services_checked = ("ls", "ps1", "sga", "sdss", "desi", "sixdf", "twodf", "ned", "glade", "leda", "gaia", "nsc", "xsc")
    for k in services_checked:
        name = {"ls": "Legacy Surveys", "ps1": "Pan-STARRS1", "sga": "Siena Galaxy Atlas", "sdss": "SDSS spectra", "desi": "DESI DR1 spectra",
                "sixdf": "6dFGS spectra", "twodf": "2dFGRS spectra",
                "ned": "NED", "glade": "GLADE+", "leda": "HyperLEDA (galaxy sizes)", "gaia": "Gaia DR3 (stars)",
                "nsc": "NOIRLab Source Catalog DR2", "xsc": "2MASS extended sources"}[k]
        if k in bad:
            d.ask("host", name, FAILED, bad[k])
        elif T.get(k) is not None:
            d.ask("host", name, FOUND if len(T[k]) else NONE, f"{len(T[k])} rows near the position")
    for k in sorted(set(bad).difference(services_checked)):
        d.ask("host", k, FAILED, bad[k])
    d.extra["host_tables"] = T
    if getattr(r, "review_flags", None):
        d.put("host_review_flags", r.review_flags, source="find_host")
    if getattr(r, "nearby_spectra", None):
        d.put("host_nearby_spectra", r.nearby_spectra, source="find_host", note="unassigned, check fibre positions")

    if r.host is None:
        d.put("host_class", r.klass, source="find_host", note="no candidate selected" if not bad else "no candidate selected, some archives failed")
        if _f(getattr(r, "p_none", None)) is not None:
            d.put("host_p_none", r.p_none, None, "", "find_host", "probability that the host is fainter than every catalogue asked")
        return None
    h = r.host
    ph = _f(getattr(r, "p_host", None))
    if h.catalog in ("PS1", "LS") and isinstance(getattr(h, "source_id", None), (int, np.integer)):
        d.put(f"host_requested_{h.catalog.lower()}_id", str(h.source_id), source="find_host", note="profile selected by the host search")
    d.put("host_class", r.klass, source="find_host", note=(f"p_host {ph:.2f}, " if ph is not None else "") + f"score {r.score:g}/10")
    if ph is not None:
        d.put("host_p_host", ph, None, "", "find_host", "probability that the named galaxy is the host (calibrated on planted positions; firm >= 0.95)")
    if _f(getattr(r, "p_none", None)) is not None:
        d.put("host_p_none", r.p_none, None, "", "find_host", "probability that the host is fainter than every catalogue asked")
    if h.name:
        d.put("host_name", h.name, source="HyperLEDA")
    d.put("host_ra", h.ra, unit="deg", source=h.catalog, note="catalogue position, no error given")
    d.put("host_dec", h.dec, unit="deg", source=h.catalog)
    fam = sorted(getattr(h, "families", None) or [])
    d.put("host_named_by", sorted(set(h.voters)), source="find_host", note=f"{len(fam)} independent: {', '.join(fam)} (CAT: all galaxy catalogues together, they share data; DLR: nearest in units of the galaxy's size)" if fam else "")
    d.put("host_reasons", [f"{w} ({p:+g})" for w, p in r.reasons], source="find_host")
    d.put("host_sep_arcsec", r.sep_arcsec, pos_err, "arcsec", "find_host", "error = supernova position error only" if _f(pos_err) is not None else "")
    if _f(r.sep_kpc) is not None:
        d.put("host_sep_kpc", r.sep_kpc, None, "kpc", "find_host", "at the redshift given to find_host")
    d.put("host_d_dlr_catalogue", r.d_dlr, None, "", "find_host", "catalogue ellipse; see sn_d_dlr for the error")
    if _f(r.x_d25) is not None:
        d.put("host_x_d25", r.x_d25, None, "", "find_host", "distance in units of the galaxy's isophotal radius D25 / 2 (HyperLEDA)")
    if getattr(h, "r_proxy", ""):
        d.put("host_r_proxy", h.r_proxy, source="find_host",
              note="bands used to estimate missing r for the image vote only. No measured r for a magnitude-based chance estimate.")
    elif (fr := _f(getattr(h, "flux_r", None))) is not None and fr > 0:
        rm = 22.5 - 2.5 * math.log10(fr)
        d.put("host_p_chance", bloom_chance(r.sep_arcsec, getattr(h, "r_half", None), rm), None, "", "dossier.bloom_chance",
              f"chance alignment with a galaxy this bright (r {rm:.1f}), Bloom+02 with the mean sky counts")
    if _f(r.p_chance) is not None:
        d.put("host_p_chance_local", r.p_chance, None, "", "find_host", "from a count of sources within 60 arcsec, never below half a source: crowding, "
              "one of the inputs of host_p_host; near 1 for any bright host far out")
    if r.runner_up is not None:
        u = r.runner_up
        d.put("host_runner_up", dict(name=u.name or None, ra=round(float(u.ra), 6), dec=round(float(u.dec), 6), named_by=sorted(set(u.voters)),
                                         light_share=round(s, 2) if (s := _f(r.runner_up_light_share)) is not None else None,
                                         zspec=round(zs, 5) if (zs := _f(u.zspec)) is not None else None), source="find_host")
    # Match once, with exactly the spectrum selection and aperture that supplied the redshift.
    zerr = _zerr(getattr(h, "zspec_err", None))
    if _f(h.zspec) is not None:
        d.put("host_zspec", h.zspec, zerr, "", f"{h.zspec_src}", f"heliocentric; against the supernova's: {h.zspec_state}")
    hd = dict(decision=r, tables=T, klass=r.klass, zspec=_f(h.zspec), zspec_err=zerr, state=h.zspec_state, src=h.zspec_src,
              zspec_review=getattr(h, "zspec_review", ""))
    _record_spectrum_review(d, hd)
    return hd


def _host_centre_z(d, hd, z_sn, z_sn_err, refresh=False):
    """Check the galaxy centre in direct surveys, then GLADE+ if needed. The spectra search of find_host
    is centred on the supernova, so a big galaxy whose centre lies outside it (M101 for SN 2011fe) otherwise has no redshift."""
    from .hosts import RULES, redshift_state
    h = hd["decision"].host
    glade = str(hd.get("src", "")).startswith(CATALOGUE_Z)
    site = "sn_pedigree" in str(hd.get("src", ""))
    if hd["klass"] != "firm" or (_f(hd["zspec"]) is not None and not (glade or site)):
        return
    matches = []
    leads = getattr(hd["decision"], "nearby_spectra", [])
    sources = [("DESI DR1", query.desi_redshifts), ("SDSS", query.sdss_redshifts)]
    if d.input.get("southern_spectra"):
        sources.extend([("2dFGRS", query.twodf_redshifts), ("6dFGS", query.sixdf_redshifts)])
    for name, f in [*sources, ("GLADE+", query.vizier_redshifts)]:
        # Only use a compilation as fallback. Never let it mask a direct spectrum.
        if name == "GLADE+" and (glade or matches):
            continue
        svc = f"{name} at the host centre"
        try:
            with query._refreshing(refresh):
                t = f(h.ra, h.dec, 5.)
        except SourceDown as e:
            d.ask("host", svc, FAILED, e)
            continue
        direct = name in ("SDSS", "DESI DR1")
        if direct:
            t = spectrum_columns(t.assign(src=name.split()[0]))
        t = _independent_spectra(t, direct)
        if len(t):
            t = t.assign(z=pd.to_numeric(t.z), sep=pd.to_numeric(t.sep)).sort_values("sep")
        if not len(t):
            d.ask("host", svc, NONE, "no eligible spectrum within 5 arcsec")
            continue
        d.ask("host", svc, FOUND, ", ".join(f"z {r.z:.6g} at {r.sep:.2f} arcsec" for r in t.itertuples()))
        for row in t.itertuples():
            if row.sep <= RULES.spec_arcsec:
                matches.append((name, float(row.z), _zerr(getattr(row, "z_err", None))))
            else:
                lead = f"{name} z={row.z:.7g} at {row.sep:.2f} arcsec"
                if lead not in leads:
                    leads.append(lead)
    if leads:
        d.put("host_nearby_spectra", leads, source="host centre", note="unassigned, check fibre positions")
    if not matches:
        return
    name, z, ze = matches[0]
    svc = f"{name} at the host centre"
    state = redshift_state(z, np.nan if _f(z_sn) is None else z_sn, z_sn_err if _f(z_sn_err) is not None else np.nan)
    conflict = np.ptp([m[1] for m in matches]) > RULES.spec_agree
    if glade and _f(hd["zspec"]) is not None:
        d.put("host_zspec_catalogue", hd["zspec"], hd.get("zspec_err"), "", f"{hd.get('src')} (find_host)", "compilation value")
        conflict |= abs(z - hd["zspec"]) > RULES.spec_tol_min
    if site and _f(hd["zspec"]) is not None:
        d.put("host_zspec_site", hd["zspec"], hd.get("zspec_err"), "", hd.get("src"), "transient-related, retained for inspection")
    if conflict:
        state, z, ze = "ambiguous", None, None
        name = "conflicting spectra"
        svc = "host centre"
    h.zspec, h.zspec_src, h.zspec_state = z if z is not None else np.nan, f"{name}, host centre", state
    h.zspec_err = ze if ze is not None else np.nan
    hd.update(zspec=z, zspec_err=ze, state=state, src=f"{name}, host centre", zspec_review="")
    _record_spectrum_review(d, hd)
    if state in ("ambiguous", "inconsistent"):
        decision = hd["decision"]
        d.notes.append(f"{svc}: {state} redshift, review required")
        if h.catalog != "given":
            decision.flag_redshift_conflict()
            hd["klass"] = decision.klass
            d.put("host_class", decision.klass, source=svc, note=d.notes[-1])
            d.put("host_review_flags", decision.review_flags, source=svc)
            d.put("host_reasons", [f"{w} ({p:+g})" for w, p in decision.reasons], source=svc)
            for key in ("host_p_host", "host_p_none"):
                d.values.pop(key, None)
        if state == "ambiguous":
            d.values.pop("host_zspec", None)
            return
    d.put("host_zspec", z, ze, "", svc, f"heliocentric; against the supernova's: {state}")


def _photo_z(d, hd, refresh=False):
    """build(photo_z=True), and no redshift was found: the photometric redshift of a firm host, under z_phot, as (value, lower and upper 95 % limit)
    or None.  It is never copied to z: what is computed with it has keys of its own (salt_pz_*, host_*_pz)."""
    from . import _astrometry, hostcard, hostsed
    from ._redshifts import Z_MAX
    h, svc = hd["decision"].host, "photometric redshift"
    if hd["klass"] not in ("firm", "given"):
        d.ask("host", svc, NOT_ASKED, f"the host is {hd['klass']}: only that of a firm host is used")
        return None
    lo, mid, hi, src = *(_f(getattr(h, k, None)) for k in ("zphot_lo", "zphot", "zphot_hi")), h.catalog
    profile = None
    if h.catalog == "PS1" or getattr(h, "ps1_id", None) is not None:
        d.ask("host", svc, NOT_ASKED, "no matched photometric redshift for this PS1 primary")
        return None
    if h.catalog == "EUCLID":
        d.ask("host", svc, NOT_ASKED, "Euclid shortest intervals cannot supply equal-tail quantiles. Use the matched phz_pdf with hostsed.fit_pz.")
        return None
    if hd["klass"] == "given":               # no host search brought the rows
        try:
            with query._refreshing(refresh):
                layer = query._legacy_layer(d.input.get("ls_layer"), getattr(h, "ls_id", None))
                t = query._legacy_field(h.ra, h.dec, 5.0, layer, photo_z=True)
        except SourceDown as e:
            d.ask("host", svc, FAILED, e)
            return None
        if t.attrs.get("down"):
            d.ask("host", svc, FAILED, t.attrs["down"][0])
            return None
        r = t[(t.sep <= 1.5) & (t["type"].astype(str).str.strip() != "DUP")] if len(t) and "z_phot_median" in t else t.head(0)
        if getattr(h, "ls_id", None) is not None:
            r = hostsed._pinned(r, h.ls_id)
        else:
            r = r.head(1)
        profile = r.iloc[0] if len(r) and not _astrometry.unfitted_gaia(r)[0] else None
        lo, mid, hi, src = *(_f(profile.get(k)) if profile is not None else None for k in ("z_phot_l95", "z_phot_median", "z_phot_u95")), "LS"
    elif h.catalog == "LS" and hd.get("tables", {}).get("ls") is not None:
        profile = hostcard._tractor_row(hd)
    if None in (lo, mid, hi) or not (-1 < lo and max(lo, 0) < mid < hi < Z_MAX):
        d.ask("host", svc, NONE, f"{src} has none for the host")
        return None
    if profile is not None:
        try:
            identity = hostsed._exact_ls_id(profile.get("ls_id"))
        except ValueError:
            identity = None
        if identity is not None:
            d.put("z_phot_ls_id", str(identity), source=src, note="Legacy Surveys profile with the photometric redshift")
        outer = [_f(profile.get(k)) for k in ("z_phot_l95", "z_phot_median", "z_phot_u95")]
        a, b = (_f(profile.get(k)) for k in ("z_phot_l68", "z_phot_u68"))
        if outer == [lo, mid, hi] and a is not None and b is not None and lo < a < mid < b < hi:
            d.put("z_phot_68", [a, b], source=src, note="catalogue 68 % interval from the same profile before conditioning on positive z")
    if lo < 0:
        d.put("z_phot_95_catalogue", [lo, hi], source=src, note="catalogue limits before clipping the lower edge at zero")
    lo = max(lo, 0.0)
    err = (hi - lo) / 3.92
    d.ask("host", svc, FOUND, f"{src}: {mid:.3f}, 95 % {lo:.3f} to {hi:.3f}")
    d.put("z_phot", mid, err, "", f"{src} photometric redshift of the host", f"NOT a measured redshift; error = the 95 % interval ({lo:.3f} to {hi:.3f}) / 3.92"
          + ("" if err <= 0.05 * (1 + mid) else "; wider than 0.05 (1 + z), the widest that fit_salt_photoz was tested with"))
    d.put("z_phot_95", [lo, hi], source=src, note="95 % interval")
    return mid, lo, hi


def _salt_photoz(d, t, zp, ebv_sf11, salt, offset=False, usable=True):
    """SALT with the redshift free inside the photometric one: keys salt_pz_*, beside nothing else, so that a table never mixes them with fits
    at a measured redshift."""
    from . import lightcurves as L
    mid, lo, hi = zp
    svc, src = "SALT fit with a photometric redshift", "lightcurves.fit_salt_photoz"
    try:
        f = L.fit_salt_photoz(t, mid, (hi - lo) / 3.92, ebv_sf11, model=salt[0], version=salt[1])
    except Exception as e:
        d.ask("lightcurve", svc, FAILED, f"could not run: {type(e).__name__}: {e}")
        return
    d.extra["salt_photoz"] = f
    q = f["quality"] if f.get("converged") else "no_fit"
    if offset and f.get("converged"):
        q = "zero_level" if q == "ok" else q + ";zero_level"
    d.put("salt_pz_quality", q, source=src, note="" if f.get("converged") else f.get("reason", ""))
    if not f.get("converged"):
        d.ask("lightcurve", svc, NONE, f.get("reason", "did not converge"))
        return
    d.ask("lightcurve", svc, FOUND, f"{f['n']} points, chi2 {f['chi2']:.1f} / {f['ndof']}, z {f['z']:.3f}" + ("" if q == "ok" else f"; {q}"))
    d.put("salt_pz_model", f"{f.get('model')} {f.get('model_version')} (sncosmo {f.get('sncosmo_version', '')}); MW dust F99 R_V 3.1 E(B-V)_SF11 {ebv_sf11:.3f}; "
          f"redshift free, prior {mid:.3f} +- {(hi - lo) / 3.92:.3f}", source=src)
    bad = q if f["at_bound"] or not usable or any(w in q for w in ("t0_ambiguous", "z_ambiguous", "z_prior_tension")) else ""
    e = np.sqrt(np.diag(np.asarray(f["cov_z"], float)))
    for k, v, err, unit, note in (("z", f["z"], e[0], "", "from the light curve and the photometric redshift together, for a type Ia supernova only"), ("t0", f["t0"], f["t0_err"], "MJD", ""),
                                  ("x1", f["x1"], e[2], "", ""), ("c", f["c"], e[3], "mag", ""), ("mB", f["mB"], e[1], "mag", "SNANA convention 10.635 - 2.5 log10 x0 - 0.27"),
                                  ("cov_z_mB_x1_c", np.asarray(f["cov_z"], float).tolist(), None, "", "covariance of (z, mB, x1, c): the redshift moves all of them")):
        _keep(d, f"salt_pz_{k}", v, err, unit, src, "; ".join(x for x in (note, "error includes that of the redshift" * (k in ("x1", "c", "mB"))) if x), bad)


def _rubin_alerts(d, ra, dec, disc, year, refresh):
    """Public Rubin alert photometry of the supernova through ALeRCE: (flux table, source text), an empty table when there is none.  The objects are
    those that the names give, else the one within 1 arcsec first seen at the right time.  Rubin can give one supernova several object ids: all named ones are used."""
    svc, none = "ALeRCE (Rubin)", pd.DataFrame()
    ids = list(d.extra.get("rubin") or [])
    if not ids:
        if dec > 35:
            d.ask("lightcurve", svc, NOT_ASKED, "north of Rubin's sky (dec > 35)")
            return none, ""
        if disc < RUBIN_FIRST_MJD if disc is not None else year and int(year) < 2025:
            d.ask("lightcurve", svc, NOT_ASKED, "discovered before Rubin's alerts began (November 2025)")
            return none, ""
        try:
            now = time.time() / 86400 + 40587
            it = _said(d, rubin_objects, ra=ra, dec=dec, radius=1.0, refresh=refresh, live=disc is None or now - disc < 200)
        except SourceDown as e:
            d.ask("lightcurve", svc + " cone search", FAILED, e)
            return none, ""
        ok = [o for o in it if disc is None or -100 <= (_f(o.get("firstmjd")) or 0) - disc <= 150]
        if len(ok) > 1:
            why = f"Multiple Rubin objects at the position: {', '.join(str(o['oid']) for o in ok)}. Give the one you mean by its id or supply its light curve."
            d.notes.append(why)
            d.ask("lightcurve", svc, NOT_ASKED, why)
            return none, ""
        d.ask("lightcurve", svc + " cone search", FOUND if ok else NONE, f"{len(it)} Rubin objects within 1\"" + ("" if ok or not it else ", none at the right time"))
        ids = [str(o["oid"]) for o in ok]
    got = []
    for i in ids:
        try:
            t, rep = rubin_fluxes(_said(d, rubin_lightcurve, i, refresh))
        except SourceDown as e:
            d.ask("lightcurve", svc, _down_or_absent(e), e)
            continue
        d.ask("lightcurve", svc, FOUND if len(t) else NONE, f"{i}: {rep['kept']} visits kept of {rep['detections']} detections and {rep['forced']} forced fluxes (flagged {rep['dropped_flag']}, "
              f"unreliable {rep['dropped_reliability']}, no difference image {rep['dropped_no_difference']}, failed {rep['dropped_failed']})")
        if len(t):
            got.append(t)
            d.put("rubin_ids", [f"LSST-AP-DO-{x}" for x in ids], source="ALeRCE")
            try:
                c = rubin_class(i, refresh)
                if c:
                    d.put("alerce_rubin_class", c["class_name"], None, "", f"ALeRCE {c['classifier_name']}", f"probability {c['probability']:.2f}; from the images of one alert, not a spectrum or a type")
            except SourceDown as e:
                d.ask("lightcurve", svc + " classifier", _down_or_absent(e), e)
            d.put("lc_rubin_counts", {**d.get("lc_rubin_counts", {}), i: rep}, source="ALeRCE", note="Rubin alert photometry kept and lost at each cut")
    if not got:
        return none, ""
    t = pd.concat(got, ignore_index=True)
    t = t[~t.duplicated(["visit", "mjd", "band"])].sort_values("mjd", kind="stable").reset_index(drop=True)
    return t, f"Rubin alerts via ALeRCE ({', '.join(ids)}): forced PSF fluxes on difference images, nJy; the template may hold supernova light; calibrated in minutes, not survey-grade"


def _lightcurve(d, name_ztf, ra, dec, z, ebv_sf11, lc_file, band_map, salt, refresh, z_phot=None):
    from . import lightcurves as L
    t, src = None, ""
    if lc_file is not None:
        d.ask("lightcurve", "ALeRCE", NOT_ASKED, "a light-curve file was given")
        try:
            t, src = read_lc(lc_file, d.get("discovery_mjd", None), position=(ra, dec))
            if band_map:
                t = t.assign(band=t.band.map(lambda b: band_map.get(b, b)))
            n = len(t)
            t, lost, _ = L._fit_rows(t)
            L.magnitude_systems(t)                    # never fit a table with a partial/contradictory declaration
            d.ask("lightcurve", "user file", FOUND if n else NONE, f"{src}: {n} points")
        except (ValueError, OSError, KeyError) as e:
            d.ask("lightcurve", "user file", FAILED, f"{type(e).__name__}: {e}")
            return None
    else:
        d.ask("lightcurve", "user file", NOT_ASKED, "no --lc file")
        oid = name_ztf
        disc = d.get("discovery_mjd", None)
        year = parse_name(d.get("name", ""))["iau"][:4]
        if not oid and dec < -31:
            d.ask("lightcurve", "ALeRCE", NOT_ASKED, "south of ZTF's sky (dec < -31)")
        elif not oid and (disc < 58119 if disc is not None else year and int(year) < 2018):
            d.ask("lightcurve", "ALeRCE", NOT_ASKED, "discovered before ZTF's alert stream began (2018)")
        elif not oid:
            try:
                it = _said(d, alerce_objects, ra=ra, dec=dec, radius=2.0, refresh=refresh, live=disc is None or time.time() / 86400 + 40587 - disc < 200)
                for o in it:
                    o["sep"] = float(sky.separation(ra, dec, o["meanra"], o["meandec"]))
                ok = [o for o in it if o["sep"] <= 2.0 and (disc is None or -100 <= (o.get("firstmjd") or 0) - disc <= 150)]
                ok.sort(key=lambda o: o["sep"])
                if len(ok) > 1:
                    why = f"Multiple ZTF objects at the position: {', '.join(o['oid'] for o in ok)}. Specify the event or supply its light curve."
                    d.notes.append(why)
                    d.ask("lightcurve", "ALeRCE", NOT_ASKED, why)
                elif ok:
                    oid = ok[0]["oid"]
                    d.put("ztf_name", oid, source="ALeRCE cone 2\"", note=f"matched by position ({ok[0]['sep']:.2f}\")")
                d.ask("lightcurve", "ALeRCE cone search", FOUND if ok else NONE, f"{len(it)} ZTF objects within 2\"" + ("" if ok or not it else ", none at the right time"))
            except SourceDown as e:
                d.ask("lightcurve", "ALeRCE cone search", FAILED, e)
        if oid:
            try:
                lc = _said(d, alerce_lightcurve, oid, refresh)
                t, rep = alert_fluxes(lc)
                d.put("lc_alert_counts", rep, source="ALeRCE", note="alert detections kept and lost at each cut")
                d.extra["limits"] = pd.DataFrame(lc.get("non_detections") or [])
                src = (f"ZTF alerts via ALeRCE ({oid}): difference-image PSF photometry of >= 5 sigma detections; non-detections are limits only; "
                       "reference may hold host or SN light; per-epoch zero points; not survey-grade")
                d.ask("lightcurve", "ALeRCE", FOUND if len(t) else NONE, f"{oid}: {rep.get('kept', 0)} of {rep['detections']} detections kept "
                      f"(dubious {rep['dropped_dubious']}, real-bogus {rep['dropped_realbogus']}, unknown flux sign {rep['dropped_sign']}); {len(d.extra['limits'])} limits")
                if name_ztf:
                    d.put("ztf_name", oid, source="ALeRCE")
            except SourceDown as e:
                d.ask("lightcurve", "ALeRCE", _down_or_absent(e), e)
            try:
                c = [x for x in alerce_class(oid, refresh) if x.get("classifier_name") == "lc_classifier" and x.get("ranking") == 1]
                if c:
                    d.put("alerce_lc_class", c[0]["class_name"], None, "", f"ALeRCE {c[0]['classifier_name']} {c[0].get('classifier_version', '')}",
                          f"probability {c[0]['probability']:.2f}; a light-curve classifier, not a spectrum")
            except SourceDown as e:
                d.ask("lightcurve", "ALeRCE classifier", _down_or_absent(e), e)
        x, xsrc = _rubin_alerts(d, ra, dec, disc, year, refresh)
        if len(x):
            t, src = (x, xsrc) if t is None or not len(t) else (pd.concat([t, x], ignore_index=True), f"{src}; with {xsrc}")
        if t is None or not len(t):
            return None
        t, lost = L.good_rows(t)
    lost = ", ".join(f"{k} {n}" for k, n in lost.items())
    if not len(t):
        d.ask("lightcurve", "usable points", NONE, f"every row was dropped: {lost}")
        return None
    t = t.assign(band=t.band.map(L._survey_band))
    d.extra["lc"], d.extra["lc_source"] = t, src
    zero, usable = zero_level(t, z)
    if zero:
        d.notes.append(zero)
    d.put("lc_source", src, source="")
    d.put("lc_zpsys", sorted(L.magnitude_systems(t).unique()), source="light curve" if {"zpsys", "magsys"} & set(t) else "AB assumed")
    d.put("lc_points", int(len(t)), source="", note="per band: " + ", ".join(f"{b} {n}" for b, n in t.band.value_counts().items()) + (f"; rows dropped: {lost}" if lost else ""))
    tm, why = _peaks(d, t, z, bool(zero), usable)
    d.ask("lightcurve", "peak per band", FOUND if tm else NONE, "; ".join([", ".join(tm)] * bool(tm) + why) or "no band with 5 points")
    if _f(z) is None:
        d.ask("lightcurve", "SALT fit", NOT_ASKED, "no redshift")
        if z_phot is not None and _f(ebv_sf11) is not None:
            _salt_photoz(d, t, z_phot, ebv_sf11, salt, bool(zero), usable)
    elif _f(ebv_sf11) is None:
        d.ask("lightcurve", "SALT fit", NOT_ASKED, "no Milky Way E(B-V)")
    else:
        _salt(d, t, z, ebv_sf11, salt, bool(zero), usable)
    t0 = d.get("salt_t0", None) or tm.get("ztfg") or (next(iter(tm.values())) if tm else None)
    ok, why, c = coverage(t, t0, z)
    d.put("lc_coverage_pass", bool(ok), source="dossier.coverage", note=("; ".join(why) or "7+ points, 2 bands, 2 before and 2 after maximum")
          + (f"; S/N >= 5 at -10..+40 d: {c['n']} points, {c['bands']} bands, {c['before']} before, {c['after']} after" if c else ""))
    return t0


def _keep(d, key, value, err, unit, source, note, bad):
    """A light-curve number under its own key, or under <key>_rejected when bad says why it is not usable."""
    d.put(key + "_rejected" if bad else key, value, err, unit, source, f"NOT usable: {bad}" + (f"; {note}" if note else "") if bad else note)


def _peaks(d, t, z, offset=False, usable=True):
    """lcparams.peak per band.  Returns ({band: MJD of a usable maximum}, [why the other bands have none]).
    offset, usable: from zero_level.  A constant offset does not move the maximum; it changes the magnitude and dm15."""
    from . import lcparams as LP
    from . import lightcurves as L
    tm, none = {}, []
    for b, x in t.groupby("band"):
        systems = L.magnitude_systems(x).unique()
        if len(systems) > 1:
            why = f"{b}: mixed magnitude systems ({', '.join(systems)}), no single native peak"
            none.append(why)
            d.put(f"peak_quality_{b}", "mixed_magnitude_systems", source="dossier", note=why)
            continue
        if len(x) < 5:
            none.append(f"{b}: {len(x)} points")
            continue
        zp = float(x.zp.iloc[0]) if x.zp.nunique() == 1 else 25.0          # a zero point per epoch: bring the band to one
        s = 10 ** (-0.4 * (x.zp - zp))
        C = L.flux_covariance(x)
        p = LP.peak(x.mjd, x.flux * s, x.flux_err * s, z if _f(z) is not None else 0.0, zp=zp, flux_cov=None if C is None else C * np.outer(s, s))
        day = (x.mjd - p["t_max_mjd"]) / (1 + (_f(z) or 0.0))
        early = not day.between(-10, -1).any()
        d.put(f"peak_quality_{b}", ";".join(x for x in (p["reason"], "" if p["reason"] or p["bracketed"] else "not_bracketed", "zero_level" * offset) if x) or "ok", source="lcparams.peak",
              note="" if p["reason"] or p["bracketed"] else "no point 1-10 d before the maximum: a first point 1 d before to 5 d after it puts t_max off by 1-2 d and dm15 by .1-.15 mag (SYNTHETIC, rms)"
              if early else "no point 1-10 d after the maximum")
        if _f(p["t_max_mjd"]) is None:
            none.append(f"{b}: {p['reason']}")
            continue
        bad = [r for r in p["reason"].split(";") if r in ("max_at_window_edge", "no_snr5_within_3d_of_tmax", "lt3_points_in_m10_p25")]      # no maximum was seen
        # The curve through a gap can swing far above the points: 3.6 mag for SN 2026amom in r, with an error of 1.9 mag
        bad = ";".join(bad + ["peak_not_constrained"] * ((_f(p["peak_mag_err"]) or 0) > 0.5))
        if bad:
            none.append(f"{b}: {bad}")
        else:
            tm[b] = p["t_max_mjd"]
        days, spoilt = "" if _f(z) is not None else "no redshift: observer days", "" if usable else "zero_level"
        _keep(d, f"t_max_{b}", p["t_max_mjd"], p["t_max_err"], "MJD", "lcparams.peak (GP)", days, bad)
        _keep(d, f"dm15_{b}", p["dm15"], p["dm15_err"], "mag", "lcparams.peak", "; ".join(x for x in ("observer band, no K-correction", days) if x), p["reason"] or spoilt)
        system = systems[0] if {"zpsys", "magsys"} & set(x) else "AB assumed"
        _keep(d, f"peak_mag_{b}", p["peak_mag"], p["peak_mag_err"], "mag", "lcparams.peak", f"{system}; NOT corrected for Milky Way dust", bad or spoilt)
    return tm, none


def _salt(d, t, z, ebv_sf11, salt, offset=False, usable=True):
    """The SALT fit and its keys; offset, usable: from zero_level.  A fit that could not run (no sncosmo, no template, unknown band)
    is a failure; one the data do not allow is 'not found' with the reason."""
    from . import lightcurves as L
    model, version = salt
    try:
        f = L.fit_salt(t, z, ebv_sf11, model=model, version=version)
    except Exception as e:
        d.ask("lightcurve", "SALT fit", FAILED, f"could not run: {type(e).__name__}: {e}")
        return
    d.extra["salt"] = f
    tag = (f"{f.get('model') or model} {f.get('model_version') or version or 'default'} (sncosmo {f.get('sncosmo_version', '')}); "
           f"MW dust F99 R_V 3.1 E(B-V)_SF11 {ebv_sf11:.3f} in the model, once; z fixed at {z:.5f}")
    d.put("salt_model", tag, source="lightcurves.fit_salt")
    if f.get("t0_other"):
        d.put("salt_t0_other", f["t0_other"], unit="MJD", source="lightcurves.fit_salt", note="other possible dates of maximum")
    q = f.get("quality", "ok" if f.get("converged") else "no_fit")
    if offset and f.get("converged"):
        q = "zero_level" if q == "ok" else q + ";zero_level"
    d.put("salt_quality", q, source="fit_salt", note="" if f.get("converged") else f.get("reason", ""))
    if not f.get("converged"):
        d.ask("lightcurve", "SALT fit", NONE, f.get("reason", "did not converge"))
        return
    d.ask("lightcurve", "SALT fit", FOUND, f"{f['n']} points, chi2 {f['chi2']:.1f} / {f['ndof']}" + ("" if q == "ok" else f"; {q}"))
    bad = q if f["at_bound"] or "t0_ambiguous" in q or not usable else ""
    if q != "ok":
        d.notes.append(f"the SALT fit is {'NOT usable' if bad else 'doubtful'}: {q} (see lightcurves.fit_salt" + (" and dossier.zero_level)" if offset else ")"))
    C, src = np.asarray(f["cov"], float), "fit_salt"
    e = np.sqrt(np.diag(C))
    flag = "" if q == "ok" or bad else f"doubtful: {q}"
    for k, v, err, unit, note in (("t0", f["t0"], f.get("t0_err"), "MJD", ""), ("x1", f["x1"], e[1], "", ""), ("c", f["c"], e[2], "mag", "redshift error not propagated"),
                                  ("mB", f["mB"], e[0], "mag", "SNANA convention 10.635 - 2.5 log10 x0 - 0.27"), ("x0", f["x0"], e[0] * f["x0"] * np.log(10) / 2.5, "", ""),
                                  ("cov_mB_x1_c", C.tolist(), None, "", "covariance of (mB, x1, c), model covariance included")):
        _keep(d, f"salt_{k}", v, err, unit, src, "; ".join(x for x in (note, flag) if x), bad)
    d.put("salt_chi2_ndof", f"{f['chi2']:.1f} / {f['ndof']}", source=src, note=("bands dropped: " + ", ".join(f["bands_dropped"])) if f["bands_dropped"] else "")
    if "chi2_prob" in f:
        d.put("salt_chi2_prob", f["chi2_prob"], source=src, note="nominal chi-square tail probability, inspect even when quality is ok")
    for k in ("first_phase", "last_phase", "n_eligible", "n", "n_outside_phase", "n_missing_phase"):
        if k in f:
            d.put("salt_" + k, f[k], unit="rest days" if k in ("first_phase", "last_phase") else "", source=src)
    outside, missing = f.get("n_outside_phase", 0), f.get("n_missing_phase", 0)
    if outside or missing:
        d.notes.append(f"SALT at the fitted t0 used {outside} points outside the phase window and omitted {missing} eligible points inside it")


def _tns_rows(d, z, t_peak):
    """The spectra TNS lists for the object (the reply is already in hand from the name step)."""
    from . import services
    tns = d.extra.get("tns")
    if not tns:
        failed = any(a["step"] == "name" and a["service"].startswith("TNS") and a["status"] == FAILED for a in d.asked)
        d.ask("spectra", "TNS spectra", FAILED if failed else NOT_ASKED, "no TNS object record")
        return []
    sp, now, rows = tns.get("spectra") or [], time.time(), []
    d.ask("spectra", "TNS spectra", FOUND if sp else NONE, f"{len(sp)} listed")
    for s in sp:
        mjd = (_f(s.get("jd")) or np.nan) - 2400000.5
        pub = services._spectrum_public(s, now)
        path = (services._file_name(s.get("asciifile")) or services._file_name(s.get("fitsfile"))) if pub else None
        rows.append(dict(mjd=round(mjd, 3), phase=_phase(mjd, z, t_peak), instrument=(s.get("instrument") or {}).get("name"),
                         group=(s.get("source_group") or {}).get("name") or s.get("source_group_name"), public=pub, file=path))
    if rows:
        d.put("spectra_tns", rows, source="TNS", note=_phase_note(rows))
    return rows


def _phase(mjd, z, t_peak):
    # Rounding here can bring a spectrum outside a calibrated phase interval back inside.
    return (mjd - t_peak) / (1 + z) if _f(mjd) is not None and _f(t_peak) is not None and _f(z) is not None else None


def _phase_note(rows):
    return "phase in rest days from the light-curve maximum" if any(r["phase"] is not None for r in rows) else "phase requires date, maximum and redshift"


def _wiserep_rows(d, z, t_peak, refresh):
    """Public spectra WISeREP lists: by IAU name, else in a 3" cone.  Returns (rows, table for services.wiserep_download)."""
    from . import services
    name = parse_name(d.get("iau_name", None) or d.get("name", ""))
    iau = name["name"] if name["iau"] else None
    ra, dec = d.get("ra", None), d.get("dec", None)
    try:
        t = services.wiserep_spectra(name=iau, refresh=refresh) if iau else services.wiserep_spectra(ra=ra, dec=dec, radius=3.0, refresh=refresh)
    except SourceDown as e:
        d.ask("spectra", "WISeREP", FAILED, e)
        return [], None
    t = t.loc[t.public.eq(True)]
    if iau and "name" in t and len(t):
        # An IAU year + suffix identifies the event even when its prefix changed from AT to SN.
        desig = t.name.map(lambda s: parse_name(s)["iau"])
        if desig.ne("").any():
            t = t[desig == name["iau"]]
    if ("objid" in t and t.objid.nunique() > 1) or ("name" in t and t.name.nunique() > 1 and not iau):
        names = t.name.dropna().unique() if "name" in t else []
        ids = t.objid.dropna().unique() if "objid" in t else []
        why = f"Multiple WISeREP objects ({', '.join(map(str, names))}, IDs {', '.join(map(str, ids))}). No spectra assigned. Specify the IAU name."
        d.notes.append(why)
        d.ask("spectra", "WISeREP", FOUND, why)
        d.ask("spectra", "WISeREP files", NOT_ASKED, why)
        return [], None
    t = t.reset_index(drop=True)
    d.ask("spectra", "WISeREP", FOUND if len(t) else NONE, f"{len(t)} public spectra" + ("" if iau else ' within 3"'))
    rows = [dict(mjd=round(r.mjd, 3) if _f(r.mjd) is not None else None, phase=_phase(r.mjd, z, t_peak), instrument=r.instrument, group=r.group, public=True,
                 spec_id=int(r.spec_id)) for r in t.itertuples()]
    if rows:
        d.put("spectra_wiserep", rows, source="WISeREP", note=_phase_note(rows) + "; many repeat TNS's")
    return rows, t


RISE = 13.0            # days: a nearby SN Ia is usually found about this long before maximum; only chooses which spectra to fetch


def _spectra(d, z, t_peak, download, refresh, at_most=6):
    """List the public spectra; with download, read the at_most nearest to maximum and measure Si II 6355 on them.  The nearest one
    with a velocity gives si6355_v, a stable velocity before one that measure_line flags mc_unstable.  Without a maximum date (no light curve) maximum is guessed RISE days after discovery, and
    the most precise velocity within 3 days of the best date is taken; the phase stays unknown."""
    from . import snspec as S
    rows = _tns_rows(d, z, t_peak)
    wrows, wtab = _wiserep_rows(d, z, t_peak, refresh)
    if not download:
        if rows or wrows:
            d.ask("spectra", "Si II 6355", NOT_ASKED, "spectra not downloaded (use --spectra)")
        return
    if _f(z) is None:
        d.ask("spectra", "Si II 6355", NOT_ASKED, "no redshift")
        return
    pool = [dict(r, archive="TNS") for r in rows if r["public"] and r["file"]]
    # Close times alone do not make spectra from different instruments duplicates.
    seen = [(r["mjd"], r["instrument"]) for r in pool if r["instrument"]]
    pool += [dict(r, archive="WISeREP") for r in wrows if r["mjd"] is None or not any(r["instrument"] == i and abs(r["mjd"] - m) < 0.05 for m, i in seen)]
    start = _f(d.get("discovery_mjd", None)) or min((r["mjd"] for r in pool if _f(r["mjd"]) is not None), default=None)
    guess = None if start is None else start + RISE * (1 + z)

    def away(r):
        return abs(r["phase"]) if r["phase"] is not None else abs(r["mjd"] - guess) if _f(r["mjd"]) is not None and guess is not None else 999.0
    use = sorted(pool, key=away)[:at_most]
    tables = {}
    ids = [r["spec_id"] for r in use if r["archive"] == "WISeREP"]
    if ids:
        from . import services
        try:
            tables = {int(r["spec_id"]): (t, why) for r, t, why in services.wiserep_download(wtab[wtab.spec_id.isin(ids)], refresh=refresh)}
        except SourceDown as e:
            d.ask("spectra", "WISeREP files", FAILED, e)
    best, n = None, 0
    for r in use:
        try:
            if r["archive"] == "WISeREP":
                t, path = tables.get(r["spec_id"], (None, "not downloaded"))
                if t is None:
                    raise ValueError(path)
            else:
                _, path = tns_file(r["file"], refresh)
                t = S.read_spectrum(path)
            m = S.measure_line(t.wave_obs.to_numpy(), t.flux.to_numpy(), t.err.to_numpy(), z, "Si6355", medium=t.attrs["medium"], phase=r["phase"],
                               z_err=d.err("z", 0.0))
        except SourceDown as e:
            d.ask("spectra", "TNS spectrum file", FAILED, e)
            continue
        except (ValueError, OSError, IndexError) as e:
            d.ask("spectra", "Si II 6355", NONE, f"{r['instrument']} {r['mjd']}: {type(e).__name__}: {e}")
            continue
        n += 1
        r.update(v_si=_f(m["v"]), v_si_err=_f(m["v_err_rec"]) or _f(m["v_err"]), pew_si=_f(m["pew"]), si_reason=m["reason"],
                 si_unstable="mc_unstable" in str(m["flags"]), si_flags=m["flags"], medium=t.attrs["medium"], path=str(path))
        d.extra.setdefault("sn_spectra", []).append((r, t))
    good = sorted((r for r in use if r.get("v_si") is not None), key=lambda r: r["si_unstable"])         # keeps the order in time within each kind
    good = [r for r in good if r["si_unstable"] == good[0]["si_unstable"]]
    if good:
        best = good[0] if good[0]["phase"] is not None else min(good, key=lambda r: (max(away(r) - away(good[0]) - 3, 0), r["v_si_err"] or 1e9))
        d.extra["sn_spectra"].sort(key=lambda x: x[0] is not best)           # the measured one first: the picture shows it
    d.ask("spectra", "Si II 6355", FOUND if best else NONE, f"{n} public spectra measured" if n else "no public spectrum file read")
    if best:
        late = best["mjd"] - d.get("discovery_mjd") if _f(best["mjd"]) is not None and _f(d.get("discovery_mjd", None)) is not None else None
        d.put("si6355_v", best["v_si"], best["v_si_err"], "km/s", f"snspec.measure_line ({best['archive']}, {best['instrument']}, MJD {best['mjd']})",
              (f"at phase {best['phase']:+.1f} d" if best["phase"] is not None else "phase unknown (no maximum)" + (f", {late:.0f} d after discovery" if late is not None else ""))
              + ("; unstable: the minimum moves with the noise, do not trust it alone" if best["si_unstable"] else "")
              + ("; error includes the repeat floor" if best["v_si_err"] else "") + "; positive = blueshift"
              + (f"; {best['si_flags']}" if best["si_flags"] else ""))
        if best["phase"] is not None and best["v_si_err"] is not None:
            v, e, why = S.phase_correct(best["v_si"], best["v_si_err"], best["phase"], "Si6355", "v")
            if _f(v) is not None:
                d.put("si6355_v_at_max", v, e, "km/s", "snspec.phase_correct", "population slope; one slope for every SN")
    d.put("spectra_measured", [{k: v for k, v in r.items() if k != "path"} for r in use], source="TNS / WISeREP + snspec")


# ------------------------------------------------------------------ the whole thing
def build(name=None, ra=None, dec=None, z=None, z_err=None, lc=None, band_map=None, spectra=False, templates=None,
          salt=("salt3", None), host=True, refresh=False, parts=None, host_mode="standard", at_host=False, photo_z=False, host_ls_id=None, ls_layer=None,
          host_ps1_id=None, southern_spectra=False):
    """Dossier for one supernova.  name: any form parse_name reads; or ra, dec (degrees, ICRS) with optional z (heliocentric).
    A position given here is used as is; the archives' positions are still listed with their offsets.  lc: a light-curve file
    instead of ZTF alerts.  spectra: download public TNS and WISeREP spectra and measure Si II 6355.  templates: pPXF SPS npz for the
    host spectrum's stars.  salt: (model, version) for sncosmo, e.g. ('salt2', 'T21'). Use lightcurves.fit_salt
    directly to match a survey's phase range or Milky Way dust convention.
    parts: the steps to run (default all of STEPS; hostcard.host runs name, dust, host, hostspec).  host_mode: 'quick' (catalogue
    row only), 'standard' (photometry by position, SED fit, public spectra; a large nearby galaxy takes minutes) or 'full'
    (also a Sersic fit on images, pPXF where installed); see hostcard.  at_host: ra, dec are the GALAXY's centre, not a
    supernova's: no host search and no supernova-site numbers. With at_host, host_ls_id requests an exact Legacy Surveys
    catalogue entry for the photometry and its photometric redshift. Give an integer or digit string.
    host_ps1_id: with at_host, measure this exact PS1 DR2 objID using Kron photometry. No LS colour mass or photo-z.
    ls_layer: select one online Legacy Surveys catalogue for the host search and measurements, e.g. "ls-dr11".
    southern_spectra: also consult 6dFGS and 2dFGRS for host identification and redshift checks.
    photo_z: where nothing gives a redshift, use the photometric one of a firm host (or of the galaxy at_host).  It goes under z_phot, the light-curve
    fit under salt_pz_* (fit_salt_photoz) and the mass under host_*_pz (hostsed.fit_pz); z, salt_* and host_logm stay empty."""
    from . import hostcard
    parts = tuple(STEPS if parts is None else parts)
    if host_mode not in hostcard.MODES:
        raise ValueError(f"host_mode: one of {hostcard.MODES}")
    if at_host and (ra is None or dec is None):
        raise ValueError("at_host needs ra and dec (the galaxy's centre)")
    if host_ls_id is not None:
        if not at_host:
            raise ValueError("host_ls_id requires at_host=True")
        from .hostsed import _exact_ls_id
        host_ls_id = _exact_ls_id(host_ls_id)
    if host_ps1_id is not None:
        if not at_host:
            raise ValueError("host_ps1_id requires at_host=True")
        if host_ls_id is not None:
            raise ValueError("give either host_ls_id or host_ps1_id")
        from .hostsed import _exact_ps1_id
        host_ps1_id = _exact_ps1_id(host_ps1_id)
    if (ra is None) != (dec is None):
        raise ValueError("give both ra and dec")
    if ra is not None:
        ra, dec = _cell(ra, "ra", name), _cell(dec, "dec", name)
        if ra is None or dec is None:
            raise ValueError("give both ra and dec as finite coordinates")
    z, z_err = _cell(z, "z", name), _cell(z_err, "z_err", name)
    given = {k: v for k, v in dict(ra=ra, dec=dec, z=z, z_err=z_err, lc=lc, salt=f"{salt[0]} {salt[1] or ''}".strip()).items() if v is not None}
    if band_map:
        given["band_map"] = dict(band_map)
    if at_host:
        given["at_host"] = True
        if host_ls_id is not None:
            given["host_ls_id"] = str(host_ls_id)
        if host_ps1_id is not None:
            given["host_ps1_id"] = str(host_ps1_id)
    if photo_z:
        given["photo_z"] = True
    if ls_layer is not None:
        given["ls_layer"] = query._legacy_layer(ls_layer, host_ls_id)
    if not isinstance(southern_spectra, (bool, np.bool_)):
        raise ValueError("southern_spectra: True or False")
    if southern_spectra:
        given["southern_spectra"] = True
    d = Dossier(name or f"{ra} {dec}", given)
    if at_host:
        return _build_galaxy(d, name, float(ra), float(dec), z, z_err, templates, host_mode, parts, refresh, photo_z)
    resolve = "name" in parts or ra is None or dec is None          # without the 'name' step a given position is used and nobody is asked who it is
    if not resolve:
        d.ask("name", "resolver", NOT_ASKED, "step switched off: the position and name are used as given")
    if not name and ra is not None and dec is not None and resolve:
        name = _tns_cone(d, float(ra), float(dec), refresh)
    try:
        pos, sn_z = _resolve(d, name, refresh) if name and resolve else ([], [])
    except Exception as e:
        d.ask("name", "resolver", FAILED, f"{type(e).__name__}: {e}")
        pos, sn_z = [], []
    user = dict(ra=float(ra), dec=float(dec), err_arcsec=None) if ra is not None and dec is not None else None
    a, off, conflict = choose_position(pos, user)
    if d.extra.get("not_transient") and user is None:
        d.notes.append(d.extra["not_transient"] + ": its position is not a supernova's, so nothing else was asked (give a supernova name, or --ra --dec)")
        a = None
    if a is None:
        d.notes.append("no position: nothing else can be asked")
        for s in ("dust", "host", "lightcurve", "spectra", "hostspec"):
            d.ask(s, "all", NOT_ASKED, "no position")
        return d
    d.put("name", (d.get("iau_name", None) or d.get("name_parsed", None) or name or f"J{a['ra']:.5f}{a['dec']:+.5f}"), source="")
    d.put("ra", a["ra"], None, "deg", a["src"], f"position error {a['err_arcsec']:.2g}\"" if a.get("err_arcsec") else "no position error given")
    d.put("dec", a["dec"], None, "deg", a["src"])
    pe = a.get("err_arcsec")
    if pe:
        d.put("pos_err_arcsec", pe, None, "arcsec", a["src"])
    if off:
        d.put("position_offsets_arcsec", {k: round(x, 2) for k, x in off}, None, "arcsec", "", "other sources' positions against the adopted one")
    if conflict:
        d.notes.append(conflict)
    zu = dict(value=float(z), err=z_err) if z is not None else None
    z0, dis = choose_redshift(sn_z, None, zu)
    d.put("z_supernova_side", [dict(c) for c in sn_z], source=", ".join(sorted({c["source"].split()[0] for c in sn_z})) or "none",
          note="every redshift the resolvers gave, with its kind")
    hd = None
    host = host and "host" in parts
    if host:
        hd = _host(d, a["ra"], a["dec"], z0["value"] if z0 else None, z0.get("err") if z0 else None, pe, refresh)
        if hd is not None and hd["decision"].host is not None:
            try:
                _host_centre_z(d, hd, z0["value"] if z0 else None, z0.get("err") if z0 else None, refresh=refresh)
            except Exception as e:
                d.ask("host", "redshift at the host centre", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("host", "find_host", NOT_ASKED, "host step switched off")
    zc, dis = choose_redshift(sn_z, hd, zu)
    for x in dis:
        d.notes.append("redshifts disagree: " + x)
    if zc:
        d.put("z", zc["value"], zc.get("err"), "", zc["source"], f"heliocentric; {zc['kind']}")
        if zc["source"].startswith("host") and z0 and abs(z0["value"] - zc["value"]) > 0:
            d.notes.append(f"redshift taken from the firm host's spectrum ({zc['value']:.5f}) instead of {z0['source']} ({z0['value']:.5g})")
    zh, zer = (zc["value"], zc.get("err")) if zc else (None, None)
    zp = None
    if photo_z and hd is not None and hd["decision"].host is not None:
        if zh is None:
            zp = _photo_z(d, hd, refresh)
        else:
            d.ask("host", "photometric redshift", NOT_ASKED, "a redshift is adopted already")
    try:
        _dust(d, a["ra"], a["dec"], zh, zer, refresh, parts)
    except Exception as e:
        d.ask("dust", "Milky Way E(B-V)", FAILED, f"{type(e).__name__}: {e}")
    if hd is not None and hd["decision"].host is not None:
        try:
            with query._refreshing(refresh):
                hostcard.body(d, hd, a["ra"], a["dec"], zh, d.get("z_cmb", None), pe, host_mode)
                if zp is not None:
                    hostcard.mass_photoz(d, *zp)
        except Exception as e:
            d.ask("host", "host measurements", FAILED, f"{type(e).__name__}: {e}")
    t_peak = None
    ambiguous = bool(d.get("tns_candidates", None))
    if ambiguous and lc is None:
        d.ask("lightcurve", "light curve", NOT_ASKED, "multiple TNS events, specify the event first")
    elif "lightcurve" in parts:
        try:
            t_peak = _lightcurve(d, d.extra.get("ztf", ""), a["ra"], a["dec"], zh, d.get("ebv_sf11", None), lc, band_map, salt, refresh, zp)
        except Exception as e:
            d.ask("lightcurve", "light curve", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("lightcurve", "light curve", NOT_ASKED, "step switched off")
    if ambiguous:
        d.ask("spectra", "spectra", NOT_ASKED, "multiple TNS events, specify the event first")
    elif "spectra" in parts:
        try:
            _spectra(d, zh, t_peak, spectra, refresh)
        except Exception as e:
            d.ask("spectra", "spectra", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("spectra", "spectra", NOT_ASKED, "step switched off")
    if "hostspec" in parts and host_mode != "quick":
        try:
            with query._refreshing(refresh):
                hostcard.spectra(d, hd, a["ra"], a["dec"], zh, d.get("z_cmb", None), d.get("ebv_sf11", None), templates, host_mode, zer)
        except Exception as e:
            d.ask("hostspec", "host spectrum", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("hostspec", "search", NOT_ASKED, "step switched off" if "hostspec" not in parts else "quick mode: no spectra are fetched")
    return d


def _build_galaxy(d, name, ra, dec, z, z_err, templates, host_mode, parts, refresh, photo_z=False):
    """build(at_host=True): the galaxy at (ra, dec) itself.  No name resolver, no host search, no supernova."""
    from . import hostcard
    d.put("name", name or f"galaxy J{ra:.5f}{dec:+.5f}", source="")
    d.ask("name", "resolver", NOT_ASKED, "the position given is the galaxy's own")
    for s in ("lightcurve", "spectra"):
        d.ask(s, "all", NOT_ASKED, "no supernova: the galaxy alone")
    hd = hostcard.given_host(ra, dec, name, ls_id=d.input.get("host_ls_id"), ps1_id=d.input.get("host_ps1_id"))
    for key in ("ls_id", "ps1_id"):
        if "host_" + key in d.input:
            d.put("host_requested_" + key, d.input["host_" + key], source="input")
    d.put("host_class", "given", source="input", note="the position was given as the galaxy's centre: no host search")
    d.put("host_ra", ra, unit="deg", source="input")
    d.put("host_dec", dec, unit="deg", source="input")
    zh, zer = (_f(z), _f(z_err)) if _f(z) is not None else (None, None)
    if zh is None:                    # no redshift given: a spectroscopic one at the centre, if an archive has it
        hd["decision"].klass = hd["klass"] = "firm"
        try:
            _host_centre_z(d, hd, None, None, refresh=refresh)
        except Exception as e:
            d.ask("host", "redshift at the host centre", FAILED, f"{type(e).__name__}: {e}")
        hd["decision"].klass = hd["klass"] = "given"
        if not hd.get("zspec_review"):
            zh, zer = hd.get("zspec"), hd.get("zspec_err")
    zp = _photo_z(d, hd, refresh) if photo_z and zh is None else None
    if zh is not None:
        d.put("z", zh, zer, "", "input" if _f(z) is not None else str(hd.get("src")), "heliocentric")
    try:
        _dust(d, ra, dec, zh, zer, refresh, parts)
    except Exception as e:
        d.ask("dust", "Milky Way E(B-V)", FAILED, f"{type(e).__name__}: {e}")
    if "host" in parts:
        try:
            with query._refreshing(refresh):
                hostcard.body(d, hd, None, None, zh, d.get("z_cmb", None), None, host_mode)
                if zp is not None:
                    hostcard.mass_photoz(d, *zp)
        except Exception as e:
            d.ask("host", "host measurements", FAILED, f"{type(e).__name__}: {e}")
    if "hostspec" in parts and host_mode != "quick":
        try:
            with query._refreshing(refresh):
                hostcard.spectra(d, hd, None, None, zh, d.get("z_cmb", None), d.get("ebv_sf11", None), templates, host_mode, zer)
        except Exception as e:
            d.ask("hostspec", "host spectrum", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("hostspec", "search", NOT_ASKED, "step switched off" if "hostspec" not in parts else "quick mode: no spectra are fetched")
    return d


@functools.lru_cache(1)
def _code():
    """Digest of the package's files.  A saved row is made again after any change of the code or its tables, not only with a new version
    number: a rule that changed in between would otherwise leave old and new rows in one summary."""
    here, h = Path(__file__).parent, hashlib.sha256()
    for p in sorted(p for x in ("*.py", "data/**/*") for p in here.glob(x) if p.is_file()):
        h.update(p.relative_to(here).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def _list_signature(row, kw):
    """Record the effective inputs without persisting local configuration or credentials."""
    from . import _env, sedgrids
    from .hosts import NEARBY
    options = {k: v for k, v in kw.items() if k != "refresh"}
    options.update(row)
    files = []
    for source in (options.get("lc"), options.get("templates") or _env("TEMPLATES"), _env("SFD"), _env("SSP_MINI")):
        if isinstance(source, (str, os.PathLike)) and source:
            p = Path(source).expanduser().absolute()
            try:
                stat = p.stat()
                files.append((p, stat.st_size, stat.st_mtime_ns))
            except OSError:
                files.append((p, None, None))
    # Follow sedgrids.find's search order without opening, downloading or requiring valid
    # templates for a job that might not even get as far as a fit. Only the digest is saved.
    if options.get("host_mode") != "quick" and (options.get("parts") is None or {"host", "hostspec"}.intersection(options["parts"])):
        dirs = [Path(_env("SED")).expanduser()] if _env("SED") else []
        try:
            dirs.append(sedgrids.cache_folder())
        except OSError:
            return None
        for filename in (sedgrids.SSP, sedgrids.INDEX):
            for folder in dirs:
                try:
                    path, stamp = sedgrids._file_key(folder / filename)
                except FileNotFoundError:
                    continue
                except OSError:
                    return None
                files.append((path, [v.hex() if isinstance(v, bytes) else v for v in stamp]))
                break
    return query._batch_signature((options, files, tns_ready(), NEARBY, _code()))


def _list_checksum(record):
    # Top-level free-form user notes and formatting can change independently of the results.
    return query._result_checksum({k: record.get(k) for k in ("input", "sncandler", "steps", "asked", "values")})


def _list_record(out, name, used, signature=None):
    """Keep separate rows for duplicate names, case variants and filename sanitisation collisions."""
    stem = _safe(name)
    rebuilding = False
    n = 1
    while True:
        js = out / (stem + (f"__{n}" if n > 1 else "") + ".json")
        n += 1
        key = js.name.casefold()
        if key in used:
            continue
        try:
            old = json.loads(js.read_text())
        except (FileNotFoundError, ValueError):
            old = None
        # An unrelated single-object dossier may share the directory.
        if isinstance(old, dict) and isinstance(old.get("input"), dict) and old["input"].get("list_name") != name:
            continue
        used.add(key)
        if isinstance(old, dict):
            inputs = old.get("input")
            same_run = signature and isinstance(inputs, dict) and inputs.get("list_key") == signature
            if ("list_checksum" in old or same_run) and old.get("list_checksum") != _list_checksum(old):
                # Preserve edits without taking the next candidate's numbered slot.
                if not rebuilding:
                    stem, n, rebuilding = js.stem + "__rebuilt", 1, True
                continue
        return js, old


def _resume_record(old, signature):
    if not signature or not isinstance(old, dict):
        return None
    try:
        if (old["input"].get("list_key") == signature and old.get("list_checksum") == _list_checksum(old)
                and not any(a["status"] == FAILED for a in old["asked"])):
            return flat(old)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass  # partial or obsolete output
    return None


def _list_one(job):
    """One row of run_list, perhaps in a process of its own: build, picture, JSON.  Returns (flat record, status of each step)."""
    js, name, signature, picture_too, theme, kw = job
    d = build(**kw)
    d.input.update(list_name=name, list_key=signature)
    if picture_too:
        try:
            picture(d, js.with_suffix(".png"), theme=theme)
            d.input["list_picture"] = theme
        except Exception as e:                      # also without matplotlib: one picture must not cost the list its numbers
            d.notes.append(f"picture not drawn: {type(e).__name__}: {e}")
    record = d.as_dict()
    record["list_checksum"] = _list_checksum(record)
    tmp = js.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    tmp.replace(js)
    return flat(record), " ".join(f"{s}={d.status(s)}" for s in STEPS)


def run_list(path, outdir, picture_too=False, theme="light", workers=1, *, return_summary=False, **kw):
    """One JSON per row (and with picture_too a .png in the theme, light or dark). Resume successful rows while
    inputs, options, saved measurements and the package's own code are unchanged, unless refresh=True.
    Editing the measurements in a checked JSON preserves that copy under its original name.
    Use list_file to identify the rebuilt row. Adding top-level notes alone allows reuse.

    Returns (number built, number of rows). With return_summary=True, also return the current summary
    DataFrame as a third element, preserving floating point values and exact IDs without rereading CSV.
    The summary covers only the current list in input order. The list_file column identifies each JSON even when
    several rows have the same name. A row's z replaces both the default z and its uncertainty. A list-wide
    z_err supplied without a default z applies to individual redshifts with no quoted error.
    workers > 1 starts spawned processes (guard script calls with if __name__ == "__main__").  They share the cache folder and through it the
    pace: no archive sees more calls per second, or more at once, than from one process (query.MIN_GAP, AT_ONCE, shared_wait), so what is gained is
    the time for fits and pictures and the waiting for slow replies.  Where the system has no file locks (Windows) use one.
    """
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers is a positive number of processes")
    rows = table_rows(path)
    for key in ("z", "z_err"):
        if key in kw:
            kw[key] = _cell(kw[key], key, "list default")
    for r in rows:
        if kw.get("at_host") and (r.get("ra", kw.get("ra")) is None or r.get("dec", kw.get("dec")) is None):
            raise ValueError(f"{r['name']}: --at-host needs both ra and dec for every galaxy")
        if kw.get("z") is not None and "z" in r:
            r.setdefault("z_err", None)
    if kw.get("lc") is not None and len({(parse_name(r["name"])["name"], r.get("ra"), r.get("dec")) for r in rows}) > 1:
        raise ValueError("one --lc light curve cannot be used for different objects; pass each file to its own supernova")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    used, rows_out, jobs = set(), [], []
    for r in rows:
        signature = _list_signature(r, kw)
        js, old = _list_record(out, r["name"], used, signature)
        png = js.with_suffix(".png")
        previous = None if kw.get("refresh") else _resume_record(old, signature)
        if previous is not None and (not picture_too or (old["input"].get("list_picture") in ((True, theme) if theme == "light" else (theme,)) and png.is_file())):
            rows_out.append(dict(previous, list_file=js.name))
            continue
        jobs.append((len(rows_out), (js, r["name"], signature, picture_too, theme, {**kw, **r})))
        rows_out.append(None)

    def collect(results):
        for (i, job), (record, said) in zip(jobs, results):
            rows_out[i] = dict(record, list_file=job[0].name)
            print(f"{job[1]}: {said}", flush=True)
    if workers > 1 and len(jobs) > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(min(workers, len(jobs))) as p:
            collect(p.imap(_list_one, [j for _, j in jobs], chunksize=1))
    else:
        collect(map(_list_one, [j for _, j in jobs]))
    done = len(jobs)
    tmp = out / f"summary.csv.tmp{os.getpid()}"
    summary = pd.DataFrame(rows_out) if rows_out else pd.DataFrame(columns=["input", "list_file"])
    summary.to_csv(tmp, index=False)
    tmp.replace(out / "summary.csv")
    return (done, len(rows_out), summary) if return_summary else (done, len(rows_out))


def table_rows(path):
    """Rows of a user table: name plus optional ra, dec (degrees, or 14:03:05.7 +54:16:25), z, z_err and
    host_ls_id or host_ps1_id (at_host only); comma- or tab-separated with
    a 'name' header.  An empty cell means 'not given'; one that cannot be read raises ValueError.  Plain text: one name per line."""
    lines = [x for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip() and not x.lstrip().startswith("#")]
    if not lines:
        raise ValueError("empty list: give one name per line or a table with a name header")
    sep = "\t" if "\t" in lines[0] else ","
    try:
        reader = csv.reader(lines, delimiter=sep, skipinitialspace=True, strict=True)
        fields = [k.strip().lower() for k in next(reader)]
        if "name" not in fields:
            # Never send a malformed header or an entire CSV row to the name resolvers.
            if any(re.search(r"[,;|\t]", x) for x in lines) or re.match(r"\s*name\s+(?:ra|dec|z)\b", lines[0], re.I):
                raise ValueError("a comma- or tab-separated table needs a name header")
            return [{"name": x.strip()} for x in lines]
        if not all(fields) or len(set(fields)) != len(fields):
            raise ValueError("blank or duplicate column name")
        if ("ra" in fields) != ("dec" in fields):
            raise ValueError("give both ra and dec columns")
        rows = []
        for i, cells in enumerate(reader, 2):
            if len(cells) != len(fields):
                raise ValueError(f"row {i}: expected {len(fields)} columns, got {len(cells)}")
            row = dict(zip(fields, cells))
            name = row["name"].strip()
            if not name:
                raise ValueError(f"row {i}: missing name")
            if "\t" in name:
                raise ValueError(f"row {i}: tab inside name, check the table delimiter")
            values = {k: v for k in ("ra", "dec", "z", "z_err") if k in row and (v := _cell(row[k], k, name)) is not None}
            if row.get("host_ls_id", "").strip():
                from .hostsed import _exact_ls_id
                values["host_ls_id"] = _exact_ls_id(row["host_ls_id"])
            if row.get("host_ps1_id", "").strip():
                if "host_ls_id" in values:
                    raise ValueError(f"{name}: give either host_ls_id or host_ps1_id")
                from .hostsed import _exact_ps1_id
                values["host_ps1_id"] = _exact_ps1_id(row["host_ps1_id"])
            if ("ra" in values) != ("dec" in values):
                raise ValueError(f"{name}: give both ra and dec")
            rows.append(dict(name=name, **values))
        return rows
    except csv.Error as e:
        raise ValueError(f"invalid table: {e}") from e


# ------------------------------------------------------------------ the card
WORDS = {
    "zh": dict(step={"name": "1 名字、位置、红移", "dust": "2 银河消光与 CMB 红移", "host": "3 宿主", "lightcurve": "4 光变曲线",
                     "spectra": "5 超新星光谱", "hostspec": "6 宿主光谱"},
               status={FOUND: "找到", NONE: "没找到", FAILED: "服务故障", NOT_ASKED: "没问"}, missing="没找到、问不到、没问的",
               notes="要注意", given="输入", none="无误差",
               sub={"which": "是哪个星系", "phot": "测光", "mass": "恒星质量", "sfr": "恒星形成", "age": "恒星年龄", "size": "大小和形状", "site": "超新星在宿主里的位置",
                    "speclist": "有哪些光谱", "specval": "中心处的测量（各光谱合并）", "specmore": "其他区域和由光纤推到整个星系"},
               region={"_off": "（偏离中心）", "_site": "（超新星处）", "_whole": "（整个星系）"}),
    "en": dict(step={"name": "1 Name, position, redshift", "dust": "2 Milky Way dust and CMB redshift", "host": "3 Host",
                     "lightcurve": "4 Light curve", "spectra": "5 Supernova spectra", "hostspec": "6 Host spectrum"},
               status={FOUND: "found", NONE: "not found", FAILED: "SERVICE FAILED", NOT_ASKED: "not asked"}, missing="Not found, failed or not asked",
               notes="Watch out", given="input", none="no error given",
               sub={"which": "which galaxy", "phot": "photometry", "mass": "stellar mass", "sfr": "star formation", "age": "stellar age", "size": "size and shape",
                    "site": "where the supernova sits", "speclist": "spectra that exist", "specval": "measured at the centre (spectra combined)",
                    "specmore": "other regions, and the fibre carried to the whole galaxy"},
               region={"_off": " (off-centre)", "_site": " (SN site)", "_whole": " (whole galaxy)"})}
LABELS = {
    "zh": dict(ra="赤经", dec="赤纬", pos_err_arcsec="位置误差", position_offsets_arcsec="各来源位置差", iau_name="IAU 名", other_names="别名",
               type="类型", z="采用的红移", z_phot="宿主的测光红移（不是测得的红移）", z_phot_95="测光红移 95 % 区间", host_logm_pz="恒星质量（用测光红移）", host_logm_pz_rejected="恒星质量（用测光红移，不能用）", host_logm_pz_grade="质量评级（测光红移）",
               host_p_logm_above_10_sed="P(log M > 10)（SED，含距离误差）", host_p_logm_above_10_sed_sys="P(log M > 10)（SED，加模型系统误差）",
               host_p_logm_above_10_pz_sys="P(log M > 10)（测光红移，加模型系统误差）",
               host_p_logm_above_10_pz="P(log M > 10)（测光红移）", host_log_sfr_pz="恒星形成率（用测光红移）", host_log_sfr_pz_rejected="恒星形成率（测光红移，不能用）", host_log_sfr_pz_grade="恒星形成率评级（测光红移）", salt_pz_quality="SALT 质量标记（测光红移）", salt_pz_model="SALT 模型（测光红移）",
               **{f"salt_pz_{k}{r}": f"{n}（测光红移{w}）" for k, n in (("z", "光变加测光得到的红移"), ("t0", "SALT t0"), ("x1", "x1"), ("c", "c"), ("mB", "mB"), ("cov_z_mB_x1_c", "协方差 (z, mB, x1, c)")) for r, w in (("", ""), ("_rejected", "，不能用"))}, z_supernova_side="解析器给的红移", tns_hostname="TNS 记的宿主名", discovery_mjd="发现日期",
               ebv_sfd="E(B-V) SFD", ebv_sf11="E(B-V) SF11", z_cmb="CMB 红移", host_class="宿主可信度", host_name="宿主名", host_x_d25="几倍 D25 半径", host_ra="宿主赤经", host_dec="宿主赤纬",
               host_named_by="哪些来源指认", host_reasons="扣分理由", host_sep_arcsec="与宿主中心距离", host_sep_kpc="投影距离",
               host_d_dlr_catalogue="d_DLR（星表椭圆）", host_p_chance="偶然重合概率", host_p_chance_local="附近源的拥挤程度", host_runner_up="次选", host_zspec="宿主光谱红移",
               host_zspec_review="红移待核对", host_zspec_site="瞬变位置光谱红移（仅供核对）",
               host_logm_grid_upper="模板质量上限（固定距离）", host_log_sfr_grid_upper="模板恒星形成率上限（固定距离）",
               host_logm_upper="质量上限", host_logm_upper_tot="质量上限（含系统项）", host_logm_pz_upper="测光红移下的质量上限", host_logm_pz_upper_tot="测光红移下的质量上限（含系统项）",
               host_log_sfr_upper="恒星形成率上限", host_log_sfr_upper_tot="恒星形成率上限（含系统项）", host_log_sfr_pz_upper="测光红移下的恒星形成率上限", host_log_sfr_pz_upper_tot="测光红移下的恒星形成率上限（含系统项）",
               host_logm="恒星质量", host_logm_w1="W1 质量（核对）", host_p_logm_above_10="P(log M > 10)（摘要与离群模型）", host_model="宿主模型",
               host_re_kpc="半光半径", host_re_arcsec="半光半径（角）", host_q="轴比", sn_d_dlr="d_DLR", sn_r_kpc="超新星离中心", sn_light_inside="内侧光比例",
               sn_angle_major_deg="与长轴夹角", host_inclination_deg="倾角", v_esc_sn="超新星处逃逸速度", v_esc_re="半光半径处逃逸速度",
               ztf_name="ZTF 名", rubin_ids="Rubin 编号", alerce_lc_class="ALeRCE 光变分类", alerce_rubin_class="ALeRCE 图像分类（Rubin）", lc_source="光变来源", lc_points="点数", lc_zpsys="星等系统", salt_model="SALT 模型", salt_t0="SALT t0", salt_t0_other="其他可能的极大日期",
               salt_x1="x1", salt_c="c", salt_mB="mB", salt_x0="x0", salt_chi2_ndof="chi2 / 自由度", salt_quality="SALT 质量标记", salt_chi2_prob="卡方右尾概率", **{f"salt_{k}_rejected": f"{k}（不能用）" for k in ("t0", "x1", "c", "mB", "x0")}, salt_cov_mB_x1_c="协方差 (mB, x1, c)",
               lc_coverage_pass="采样是否够", spectra_tns="TNS 光谱", spectra_wiserep="WISeREP 光谱", si6355_v="Si II 6355 速度", si6355_v_at_max="极大时 Si II 速度",
               spectra_measured="测过的光谱", hostspec_file="宿主光谱文件", hostspec_bpt="BPT 分类", hostspec_whan="WHAN 分类", hostspec_dn4000="Dn4000",
               hostspec_ew_halpha="Hα 等值宽度", hostspec_log_n2ha="log [N II]/Hα", hostspec_balmer_ebv="Balmer E(B-V)",
               hostspec_oh_pp04_o3n2="金属丰度 O3N2", hostspec_sn_light_in_fibre="光纤看到超新星处的比例", name_parsed="解析出的名字", name="名字",
               host_review_flags="待复核项目", host_nearby_spectra="附近未归属光谱",
               host_p_host="是宿主的概率", host_p_none="宿主太暗没被收录的概率", host_zspec_catalogue="汇编表里的红移", host_photometry="测光方式", host_folded="测的是旁边更亮的星系", host_bands="用到的波段",
               host_distance_mpc="距离", host_logm_rejected="恒星质量（不能用）", host_logm_grade="质量评级", host_logm_colour="颜色质量（核对）",
               host_log_sfr="恒星形成率", host_log_sfr_rejected="恒星形成率（不能用）", host_log_sfr_grade="恒星形成率评级", host_log_ssfr="比恒星形成率",
               host_p_passive="不形成恒星的概率", host_p_young_light="超过年轻恒星主导阈值的概率", host_log_sfr_uvir="紫外+红外恒星形成率", host_log_sfr_halpha="Hα 恒星形成率（整个星系）",
               host_log_age_lw="恒星年龄（光加权）", host_log_age_lw_rejected="恒星年龄（不能用）", host_log_age_lw_grade="年龄评级",
               host_re_sersic_arcsec="半光半径（图像拟合）", host_size_source="大小来自", hostspec_list="公开光谱", hostspec_cubes="积分视场数据",
               hostspec_class="光谱分类", hostspec_hda="Hδ 吸收", hostspec_mgfe="[MgFe]'", hostspec_log_sfr_ha_ap="光纤内 Hα 恒星形成率",
               hostspec_log_sfr_ha_ap_lower="光纤内 Hα 恒星形成率（下限）", hostspec_log_sfr_ha_ap_upper="光纤内 Hα 恒星形成率（上限）", host_logm_scale="质量用的标度",
               hostspec_oh_pp04_n2="金属丰度 N2", hostspec_oh_d16="金属丰度 D16", hostspec_lage_lw="光谱年龄（光加权）", hostspec_zh_lw="恒星金属丰度 [Z/H]",
               hostspec_sigma_star="恒星速度弥散", hostspec_flags="标记的原因 (hostspec_flags)", hostspec_fibre_light_fraction="光纤内的光占比", hostspec_oh_re="半光半径处金属丰度",
               hostspec_log_age_lw_fibre="中心年龄（光纤测光+谱指数）", hostspec_log_age_lw_fibre_rejected="中心年龄（不能用）", hostspec_log_age_lw_fibre_grade="中心年龄评级"),
    "en": dict(ra="RA", dec="Dec", pos_err_arcsec="position error", position_offsets_arcsec="offsets of other sources", iau_name="IAU name",
               other_names="other names", z="adopted redshift", z_phot="photometric redshift of the host", z_phot_95="its 95 % interval", host_logm_pz="stellar mass (photo-z)", host_logm_pz_rejected="stellar mass (photo-z, NOT usable)",
               host_p_logm_above_10_sed="P(log M > 10) (SED, incl. distance)", host_p_logm_above_10_sed_sys="P(log M > 10) (SED + model scatter)",
               host_p_logm_above_10_pz_sys="P(log M > 10) (photo-z + model scatter)",
               host_logm_pz_grade="mass grade (photo-z)", host_p_logm_above_10_pz="P(log M > 10) (photo-z)", host_log_sfr_pz="star formation rate (photo-z)", host_log_sfr_pz_rejected="star formation rate (photo-z, NOT usable)",
               host_log_sfr_pz_grade="star formation grade (photo-z)", salt_pz_quality="SALT quality flags (photo-z)", salt_pz_model="SALT model (photo-z)",
               **{f"salt_pz_{k}{r}": f"{n} (photo-z{w})" for k, n in (("z", "redshift from light curve and photo-z"), ("t0", "SALT t0"), ("x1", "x1"), ("c", "c"), ("mB", "mB"), ("cov_z_mB_x1_c", "cov (z, mB, x1, c)")) for r, w in (("", ""), ("_rejected", ", NOT usable"))}, z_supernova_side="redshifts from resolvers", tns_hostname="host named in TNS",
               discovery_mjd="discovery", ebv_sfd="E(B-V) SFD", ebv_sf11="E(B-V) SF11", z_cmb="CMB redshift", host_class="host class", host_name="host name", host_x_d25="in D25 radii",
               host_named_by="named by", host_reasons="points lost", host_sep_arcsec="SN to host centre", host_sep_kpc="projected distance",
               host_d_dlr_catalogue="d_DLR (catalogue)", host_p_chance="chance alignment", host_p_chance_local="local crowding", host_runner_up="runner-up", host_zspec="host spec-z",
               host_zspec_review="redshift needs review", host_zspec_site="transient site redshift (review only)",
               host_logm_grid_upper="mass grid upper limit (fixed distance)", host_log_sfr_grid_upper="SFR grid upper limit (fixed distance)",
               host_logm_upper="mass upper limit", host_logm_upper_tot="mass upper limit (incl. systematics)", host_logm_pz_upper="photo-z mass upper limit", host_logm_pz_upper_tot="photo-z mass upper limit (incl. systematics)",
               host_log_sfr_upper="SFR upper limit", host_log_sfr_upper_tot="SFR upper limit (incl. systematics)", host_log_sfr_pz_upper="photo-z SFR upper limit", host_log_sfr_pz_upper_tot="photo-z SFR upper limit (incl. systematics)",
               host_logm="stellar mass", host_logm_w1="W1 mass (check)", host_p_logm_above_10="P(log M > 10) (summary + tail)", host_model="host model",
               host_re_kpc="half-light radius", host_re_arcsec="half-light radius", host_q="axis ratio", host_inclination_deg="inclination",
               sn_d_dlr="d_DLR", sn_r_kpc="SN radius", sn_light_inside="light inside SN", sn_angle_major_deg="angle to major axis",
               v_esc_sn="escape speed at SN", v_esc_re="escape speed at R_e", ztf_name="ZTF name", rubin_ids="Rubin objects", alerce_lc_class="ALeRCE class", alerce_rubin_class="ALeRCE class (Rubin)",
               lc_source="light curve from", lc_points="points", lc_coverage_pass="coverage enough", lc_zpsys="magnitude systems", salt_model="SALT model", salt_t0_other="other possible maxima",
               salt_quality="SALT quality flags", salt_chi2_prob="chi2 tail probability", **{f"salt_{k}_rejected": f"SALT {k} (NOT usable)" for k in ("t0", "x1", "c", "mB", "x0")}, salt_chi2_ndof="chi2 / dof", salt_cov_mB_x1_c="cov (mB, x1, c)", spectra_tns="TNS spectra", spectra_wiserep="WISeREP spectra", si6355_v="Si II 6355 velocity",
               si6355_v_at_max="Si II at maximum", hostspec_file="spectrum file", hostspec_bpt="BPT class", hostspec_whan="WHAN class",
               hostspec_ew_halpha="EW(Halpha)", hostspec_log_n2ha="log [N II]/Ha", hostspec_balmer_ebv="Balmer E(B-V)",
               hostspec_oh_pp04_o3n2="12+log O/H (O3N2)", hostspec_sn_light_in_fibre="SN site in fibre", name_parsed="parsed name",
               host_review_flags="Review flags", host_nearby_spectra="Unassigned spectra nearby",
               host_p_host="P(this is the host)", host_p_none="P(host not catalogued)", host_zspec_catalogue="compilation redshift", host_photometry="photometry from", host_folded="a brighter neighbour was measured",
               host_bands="bands fitted", host_distance_mpc="distance", host_logm_rejected="stellar mass (NOT usable)", host_logm_grade="mass grade",
               host_logm_colour="colour mass (check)", host_log_sfr="log SFR", host_log_sfr_rejected="log SFR (NOT usable)", host_log_sfr_grade="SFR grade",
               host_log_ssfr="log sSFR", host_p_passive="P(passive)", host_p_young_light="P(above young-light threshold)", host_log_sfr_uvir="log SFR, UV + IR", host_log_sfr_halpha="log SFR, Halpha (whole galaxy)",
               host_log_age_lw="age (light-weighted)", host_log_age_lw_rejected="age (NOT usable)", host_log_age_lw_grade="age grade",
               host_re_sersic_arcsec="half-light radius (image fit)", host_size_source="size from", hostspec_list="public spectra", hostspec_cubes="IFU cubes",
               hostspec_class="spectral class", hostspec_dn4000="Dn4000", hostspec_hda="HdA", hostspec_mgfe="[MgFe]'", hostspec_log_sfr_ha_ap="log SFR in the aperture",
               hostspec_log_sfr_ha_ap_lower="log SFR in the aperture >", hostspec_log_sfr_ha_ap_upper="log SFR in the aperture <", host_logm_scale="mass scale",
               hostspec_oh_pp04_n2="12+log O/H (N2)", hostspec_oh_d16="12+log O/H (D16)", hostspec_lage_lw="age from the spectrum", hostspec_zh_lw="[Z/H] of the stars",
               hostspec_sigma_star="stellar dispersion", hostspec_flags="why flagged (hostspec_flags)", hostspec_fibre_light_fraction="light inside the fibre", hostspec_oh_re="12+log O/H at R_e",
               hostspec_log_age_lw_fibre="age of the centre (fibre + indices)", hostspec_log_age_lw_fibre_rejected="age of the centre (NOT usable)",
               hostspec_log_age_lw_fibre_grade="centre age grade"),
}
ORDER = {"name": ("name", "iau_name", "name_parsed", "ra", "dec", "pos_err_arcsec", "position_offsets_arcsec", "type", "z", "z_phot", "z_phot_95", "z_supernova_side",
                  "other_names", "tns_hostname", "discovery_mjd"),
         "dust": ("ebv_sfd", "ebv_sf11", "z_cmb"),
         "host": ("#which", "host_class", "host_p_host", "host_p_none", "host_name", "host_ra", "host_dec", "host_named_by", "host_reasons", "host_sep_arcsec", "host_sep_kpc",
                  "host_review_flags", "host_nearby_spectra", "host_d_dlr_catalogue", "host_x_d25", "host_p_chance", "host_p_chance_local", "host_runner_up", "host_zspec", "host_zspec_review", "host_zspec_site", "host_zspec_catalogue",
                  "#phot", "host_photometry", "host_folded", "host_bands", "host_distance_mpc",
                  "#mass", "host_logm", "host_logm_upper", "host_logm_upper_tot", "host_logm_grid_upper", "host_logm_rejected", "host_logm_grade", "host_logm_scale", "host_p_logm_above_10",
                  "host_p_logm_above_10_sed", "host_p_logm_above_10_sed_sys", "host_logm_colour", "host_logm_w1",
                  "host_logm_pz", "host_logm_pz_upper", "host_logm_pz_upper_tot", "host_logm_pz_rejected", "host_logm_pz_grade", "host_p_logm_above_10_pz", "host_p_logm_above_10_pz_sys",
                  "#sfr", "host_log_sfr", "host_log_sfr_upper", "host_log_sfr_upper_tot", "host_log_sfr_grid_upper", "host_log_sfr_rejected", "host_log_sfr_grade", "host_log_ssfr", "host_p_passive", "host_p_young_light", "host_log_sfr_uvir", "host_log_sfr_halpha", "host_log_sfr_pz", "host_log_sfr_pz_upper", "host_log_sfr_pz_upper_tot", "host_log_sfr_pz_rejected", "host_log_sfr_pz_grade",
                  "#age", "host_log_age_lw", "host_log_age_lw_rejected", "host_log_age_lw_grade",
                  "#size", "host_model", "host_re_arcsec", "host_re_kpc", "host_re_sersic_arcsec", "host_size_source", "host_q", "host_inclination_deg",
                  "#site", "sn_d_dlr", "sn_r_kpc", "sn_light_inside", "sn_angle_major_deg", "v_esc_sn", "v_esc_re"),
         "lightcurve": ("ztf_name", "rubin_ids", "alerce_lc_class", "alerce_rubin_class", "lc_source", "lc_zpsys", "lc_points", "lc_coverage_pass", "salt_model", "salt_quality", "salt_t0_other",
                        *(k + x for x in ("", "_rejected") for k in ("salt_t0", "salt_x1", "salt_c", "salt_mB")), "salt_chi2_ndof", "salt_chi2_prob", "salt_cov_mB_x1_c",
                        "salt_pz_model", "salt_pz_quality", *(k + x for x in ("", "_rejected") for k in ("salt_pz_z", "salt_pz_t0", "salt_pz_x1", "salt_pz_c", "salt_pz_mB", "salt_pz_cov_z_mB_x1_c"))),
         "spectra": ("spectra_tns", "spectra_wiserep", "si6355_v", "si6355_v_at_max"),
         "hostspec": ("#speclist", "hostspec_list", "hostspec_cubes", "hostspec_file",
                      "#specval", "hostspec_class", "hostspec_bpt", "hostspec_whan", "hostspec_ew_halpha", "hostspec_dn4000", "hostspec_hda", "hostspec_mgfe",
                      "hostspec_log_n2ha", "hostspec_balmer_ebv", "hostspec_log_sfr_ha_ap", "hostspec_log_sfr_ha_ap_lower", "hostspec_log_sfr_ha_ap_upper", "hostspec_oh_pp04_o3n2", "hostspec_oh_pp04_n2", "hostspec_oh_d16",
                      "hostspec_lage_lw", "hostspec_zh_lw", "hostspec_sigma_star", "hostspec_sn_light_in_fibre", "hostspec_flags",
                      "#specmore", "hostspec_fibre_light_fraction", "hostspec_oh_re", "hostspec_log_age_lw_fibre", "hostspec_log_age_lw_fibre_rejected",
                      "hostspec_log_age_lw_fibre_grade")}


def _show(k, v, w):
    x = v["value"]
    if k == "z_supernova_side":
        return "; ".join(f"{c['source']} {fmt(c['value'], c.get('err'), none_text=w['none'])}" for c in x) or "-"
    if k in ("spectra_tns", "spectra_wiserep"):
        x = sorted(x, key=lambda r: abs(r["phase"]) if r.get("phase") is not None else 999)
        return f"{len(x)}: " + "; ".join(f"{r['instrument']} MJD {r['mjd'] or float('nan'):.0f}" + (f" ({r['phase']:+.0f} d)" if r.get("phase") is not None else "")
                                         + ("" if r["public"] else " [not public]") for r in x[:8]) + (" ..." if len(x) > 8 else "")
    if k == "salt_cov_mB_x1_c" or k.startswith("salt_pz_cov"):
        return "[" + "; ".join(" ".join(f"{c:.3g}" for c in row) for row in x) + "]"
    if k == "hostspec_list":
        return f"{len(x)}: " + "; ".join(f"{r['survey']} {r['id']} ({r['sep']:g}\"" + (f", S/N {r['snr']:.3g}" if r.get("snr") is not None else "")
                                         + ("" if r.get("calibrated", True) else ", relative flux") + ")" for r in x[:8]) + (" ..." if len(x) > 8 else "")
    if k == "hostspec_cubes":
        return f"{len(x)}: " + "; ".join(f"{r['survey']} {r['id']}" + (f" ({r['size_mb']:.0f} MB)" if r.get("size_mb") is not None else "")
                                         + (" covers the SN" if r.get("covers_sn") else "") for r in x[:6]) + (" ..." if len(x) > 6 else "")
    if k == "hostspec_flags":
        return "; ".join(x)
    if isinstance(x, list):
        return ", ".join(str(i) for i in x[:12]) + (" ..." if len(x) > 12 else "") if x else "-"
    if isinstance(x, dict):
        return ", ".join(f"{a} {b}" for a, b in x.items() if b is not None) + (f" {v['unit']}" if v.get("unit") else "")
    if k in ("ra", "dec", "host_ra", "host_dec") and _f(x) is not None:
        return f"{x:.6f}"
    return fmt(x, v.get("err"), v.get("unit", ""), none_text=w["none"] if isinstance(x, float) and not k.endswith("err_arcsec") else "")


def card(dct, lang="en"):
    """Plain-text summary of Dossier.as_dict() (or its JSON): per step, what was found with errors and sources, then every
    service that found nothing, failed or was not asked, then the warnings."""
    w = WORDS.get(lang, WORDS["en"])
    lab = LABELS.get(lang, {})
    V = dct["values"]
    lines = [f"{V.get('name', {}).get('value') or dct['input'].get('text')}   ({w['given']}: {dct['input'].get('text')})", ""]
    for s in STEPS:
        lines.append(f"[{w['step'][s]}]  {w['status'][dct['steps'][s]]}")
        keys = [k for k in ORDER[s] if k in V or k[0] == "#"] + sorted(k for k in V if k.startswith(("t_max_", "dm15_", "peak_mag_", "peak_quality_")) and s == "lightcurve")
        keys += sorted(k for k in V if k.startswith("hostspec_") and k not in ORDER["hostspec"] and s == "hostspec")       # other regions: _site, _whole, _off
        keys = [k for i, k in enumerate(keys) if k[0] != "#" or (i + 1 < len(keys) and keys[i + 1][0] != "#")]              # a sub-heading only above something
        for k in keys:
            if k[0] == "#":
                lines.append(f"  - {w.get('sub', {}).get(k[1:], k[1:])}")
                continue
            v = V[k]
            if (k.endswith("_grade") or k.startswith("peak_quality_")) and v["value"] == "ok":
                continue
            src = f"  [{v['source']}]" if v.get("source") else ""
            note = f"  ({v['note']})" if v.get("note") and k not in ("ra",) else ""
            name = lab.get(k) or next((lab[k[:-len(x)]] + t for x, t in w.get("region", {}).items() if k.endswith(x) and k[:-len(x)] in lab), k.replace("_", " "))
            lines.append(f"  {name:<22s} {_show(k, v, w)}{src}{note}")
        lines.append("")
    miss = [a for a in dct["asked"] if a["status"] != FOUND]
    if miss:
        lines.append(f"[{w['missing']}]")
        for a in sorted(miss, key=lambda a: (a["status"] != FAILED, STEPS.index(a["step"]) if a["step"] in STEPS else 9)):
            lines.append(f"  {w['status'][a['status']]:<8s} {w['step'].get(a['step'], a['step'])[2:]} / {a['service']}: {a['note']}")
        lines.append("")
    if dct.get("notes"):
        lines.append(f"[{w['notes']}]")
        lines += [f"  - {n}" for n in dct["notes"]]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------ the picture
HOST_LINES = (("[O II]", 3728.8, 8), ("Ca H, K", 3952.2, 32), ("G band", 4305.6, 18), ("Hβ", 4862.7, 10), ("[O III]", 5008.2, 8), ("Mg b", 5176.6, 18),
              ("Na D", 5895.6, 9), ("Hα, [N II]", 6572.0, 24), ("[S II]", 6725.5, 15), ("Ca II", 8544.4, 12))       # name, vacuum A, half width A
CHART_LARGE = 150.0            # arcsec: wider fields hold a big galaxy, whose light the Legacy Surveys' sky subtraction eats


def _jpeg(b):
    return "" if b[:2] == b"\xff\xd8" else "not a JPEG"


def _chart(ra, dec, size, pixels=640):
    """Colour image of a field (north up, east left).  Returns (RGB array or None, archive, {archive that failed: why}).  Wide
    fields ask SDSS first, small ones the deeper Legacy Surveys; then Pan-STARRS1 and the all-sky DSS2.  An image with a quarter
    of its area empty, or 1 % of it burnt out, is used only if no archive has a better one."""
    from PIL import Image
    p = f"{size / pixels:.4f}"
    hips = lambda h: query.fetch("https://alasky.cds.unistra.fr/hips-image-services/hips2fits", dict(hips=h, width=pixels, height=pixels, fov=f"{size / 3600:.6f}",      # noqa: E731
                                 projection="TAN", coordsys="icrs", ra=f"{ra:.6f}", dec=f"{dec:.6f}", format="jpg"), _jpeg, suffix="jpg", timeout=40)
    ask = {"SDSS": lambda: query.fetch("https://skyserver.sdss.org/dr18/SkyServerWS/ImgCutout/getjpeg", dict(ra=f"{ra:.6f}", dec=f"{dec:.6f}", scale=p, width=pixels,
                                       height=pixels), _jpeg, suffix="jpg"),
           "Legacy Surveys": lambda: query.cutout(ra, dec, size, pixels, layers=("ls-dr10",)),
           "Pan-STARRS1": lambda: hips("CDS/P/PanSTARRS/DR1/color-i-r-g"), "DSS2": lambda: hips("CDS/P/DSS2/color")}
    order = list(ask) if size > CHART_LARGE else ["Legacy Surveys", "SDSS", "Pan-STARRS1", "DSS2"]
    best, failed = (0.9, None, ""), {}
    for name in order:
        try:
            b = ask[name]()
        except SourceDown as e:
            if "outside the SDSS footprint" not in str(e) and "HTTP Error 404" not in str(e):
                failed[name] = str(e)
            continue
        if not b:
            continue
        x = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), float) / 255
        n = len(x) // 16 * 16
        empty = float((x[:n, :n].mean(axis=2).reshape(n // 16, 16, n // 16, 16).std(axis=(1, 3)) < 1e-3).mean())       # sky has noise, a gap has none
        burnt = float((x.min(axis=2) > 0.98).mean()) if empty < 0.9 else 0.0
        if empty + burnt < best[0]:
            best = (empty + burnt, x, name)
        if empty < 0.25 and burnt < 0.01:
            break
    return best[1], best[2], failed


def _field(d, size=None):
    """(centre ra, dec, width) of the finding chart: supernova and host both inside, and the host whole where its size is known."""
    ra, dec, hra, hdec = (d.get(k, None) for k in ("ra", "dec", "host_ra", "host_dec"))
    if ra is None:
        ra, dec, hra, hdec = hra, hdec, None, None
    if ra is None:
        return None
    dx, dy = sky.offsets(hra, hdec, ra, dec) if hra is not None else (0.0, 0.0)
    sep, x25, re50 = float(np.hypot(dx, dy)), _f(d.get("host_x_d25", None)), _f(d.get("host_re_arcsec", None))
    r = sep / x25 if x25 and sep > 5 else 3.0 * (re50 or 0.0)                     # the galaxy's radius on the sky
    half = size / 2 if size else float(np.clip(min(0.5 * sep + 1.15 * r, 1.4 * sep + 120), max(0.75 * sep + 8, 20), 900))
    f = min(0.5, 0.7 * half / sep) if sep > 0 else 0.0                              # half-way to the host, unless that puts the supernova outside
    return ra + f * dx / 3600 / math.cos(math.radians(dec)), dec + f * dy / 3600, 2 * half


def _nice(name):
    """'NGC5353' -> 'NGC 5353'."""
    return re.sub(r"^(NGC|IC|UGC|UGCA|PGC|ESO|MCG|Mrk|CGCG|VCC|DDO)(?=\d)", r"\1 ", str(name))


def _host_label(d):
    """The host's name, with its Messier number when the TNS gives both; None without a host."""
    n = d.get("host_name", None)
    if n is None:
        if d.get("host_ra", None) is None:
            return None
        from astropy.coordinates import SkyCoord
        c = SkyCoord(d.get("host_ra"), d.get("host_dec"), unit="deg")
        return "J" + c.ra.to_string("hour", sep="", precision=1, pad=True) + _pm(c.dec.to_string(sep="", precision=0, alwayssign=True, pad=True))
    other = [x.strip() for x in str(d.get("tns_hostname", "")).split(",")]
    m = next((x for x in other if re.match(r"^M\s?\d+$", x)), None) if n in other else None
    return f"{m.replace(' ', '')} ({_nice(n)})" if m else _nice(n)


def _clean_spectrum(w, f, ivar=None, step=5.0):
    """Wavelength and flux for drawing: no bad pixels (no weight, exactly zero, not finite), means in steps of 5 A."""
    w, f = np.asarray(w, float), np.asarray(f, float)
    ok = np.isfinite(w) & np.isfinite(f) & (f != 0)
    if ivar is not None:
        ok &= np.asarray(ivar, float) > 0
    w, f = w[ok], f[ok]
    if len(w) < 10 or np.median(np.diff(w)) > 0.6 * step:
        return w, f
    k = ((w - w[0]) // step).astype(int)
    n = np.bincount(k)
    return np.bincount(k, w)[n > 0] / n[n > 0], np.bincount(k, f)[n > 0] / n[n > 0]


def _lines_seen(w, f, lines=HOST_LINES):
    """The lines that stand out of a galaxy spectrum: (name, wavelength, +1 emission or -1 absorption)."""
    out = []
    for name, l0, h in lines:
        near = np.abs(w - l0)
        a, side = near <= h, (near > 1.3 * h) & (near < 1.3 * h + 45)
        if a.sum() < 2 or side.sum() < 8 or np.ptp(np.sign(w[side] - l0)) == 0:
            continue
        cont, noise = np.median(f[side]), 1.48 * np.median(np.abs(f[side] - np.median(f[side])))
        up, down = f[a].max() - cont, cont - f[a].min()
        s = 1 if up > down else -1
        if max(up, down) > max((4 if s > 0 else 2.5) * noise, 0.08 * abs(cont)) and (s > 0 or (cont - f[a]).mean() > 3 * noise / math.sqrt(a.sum())):
            out.append((name, l0, s))
    return out


def _missing(d, step, what):
    """Why a panel is not there: (text, True if an archive failed); None when the step was switched off or does not apply."""
    rows = [a for a in d.asked if a["step"] == step]
    bad = [a["service"] for a in rows if a["status"] == FAILED]
    if bad:
        return f"{what} missing: {', '.join(dict.fromkeys(bad))} failed. This does not mean that nothing is there; run it again later.", True
    rows = [a for a in rows if a["service"] != "user file"]
    if not rows or any("switched off" in a["note"] or "no supernova" in a["note"] or "quick mode" in a["note"] for a in rows):
        return None
    a = next((a for a in reversed(rows) if a["status"] == NOT_ASKED), None)
    if a:
        return f"No {what.lower()}: {a['note']}.", False
    return f"No {what.lower()}: the archives answered and have none.", False


def _head(ax, title, sub=""):
    ax.annotate(title, (0, 1), (0, 24), xycoords="axes fraction", textcoords="offset points", fontsize=13, weight="bold", va="bottom")
    ax.annotate(sub, (0, 1), (0, 9), xycoords="axes fraction", textcoords="offset points", fontsize=10.5, va="bottom", color=ax.xaxis.label.get_color())


def _pm(x):
    return str(x).replace("-", "−")


def _draw_chart(ax, d, c, img, field, archive):
    from matplotlib import patheffects

    from . import _style
    ra0, dec0, size = field
    top = np.percentile(img.max(axis=2), 99.8)
    _style.sky_axis(ax, np.clip(img / max(top, 0.3), 0, 1) ** 0.9, size)
    edge, amber = [patheffects.withStroke(linewidth=2.5, foreground="#000000b0")], _style.colours("dark").amber
    marks = []
    if d.get("ra", None) is not None:
        marks.append((*sky.offsets(d.get("ra"), d.get("dec"), ra0, dec0), str(d.get("name", "supernova")), amber))
    if d.get("host_ra", None) is not None:
        marks.append((*sky.offsets(d.get("host_ra"), d.get("host_dec"), ra0, dec0), _host_label(d), "white"))
    marks = [(float(x), float(y), n, k) for x, y, n, k in marks if max(abs(x), abs(y)) < size / 2]
    u = size / 100
    for i, (x, y, name, k) in enumerate(marks):
        if k == amber:
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ax.plot([x + 1.6 * u * a, x + 5 * u * a], [y + 1.6 * u * b, y + 5 * u * b], color=k, lw=2.2, path_effects=edge, solid_capstyle="butt")
        else:
            ax.plot(x, y, "o", ms=13, mfc="none", mec=k, mew=1.6, path_effects=edge)
        up = y >= marks[1 - i][1] if len(marks) == 2 else y < 0
        if abs(y + (9 if up else -9) * u) > 47 * u:
            up = not up
        ha = "center" if abs(x) < 32 * u else "left" if x > 0 else "right"
        ax.text(x if ha == "center" else math.copysign(48 * u, x), y + (6.5 if up else -6.5) * u, name, color=k, weight="bold", fontsize=12, ha=ha,
                va="bottom" if up else "top", path_effects=edge)
    ax.text(-0.92 * size / 2, -0.90 * size / 2, f"{archive}, north up", color="white", fontsize=9, ha="right", va="bottom")
    for t in ax.texts:
        t.set_path_effects(edge)
        t.set_fontsize(max(t.get_fontsize(), 10))


def _draw_lightcurve(ax, d, c, scale):
    from . import _style
    t = d.extra["lc"]
    f = d.extra.get("salt") or {}
    f = f if f.get("converged") and "salt_x1" in d.values else {}                    # a rejected fit is not drawn as a measurement
    y, e = t.flux * scale, t.flux_err * scale
    t0 = f.get("t0") or float(t.mjd.iloc[np.argmax(y)])
    use = (t.mjd - t0).between(-25, 80)
    use = use if use.any() else use | True
    unit, name = (1e-3, "mJy") if y[use].max() > 2000 else (1.0, "µJy")
    x, y, e, z = t.mjd - t0, y * unit, e * unit, d.get("z", 0.0)
    look, taken = {}, set()
    for b in sorted(set(t.band[use]), key=lambda b: ("ubgcvroizyjhk".find(str(b)[-1].lower()), str(b))):
        k, m = _style.band(b, c)
        if (k, m) in taken:                                                        # B and b of two cameras: same colour, another marker
            m = next((q for q in "osD^vP*Xph<>" if (k, q) not in taken), m)
        taken.add((k, m))
        look[b] = (k, m)
    top = [float(np.nanpercentile(y[use], 99.5))]
    if f:
        import sncosmo
        m, v = (str(d.input.get("salt", "salt3")).split(" ") + [None])[:2]
        mod = sncosmo.Model(sncosmo.get_source(m, version=v or None), effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
        mod.set(z=z, mwebv=d.get("ebv_sf11"), t0=t0, x0=f["x0"], x1=f["x1"], c=f["c"])
        tt = np.linspace(-15 * (1 + z), 45 * (1 + z), 300)
        for b in look:
            try:
                yy = mod.bandflux(b, t0 + tt, zp=25, zpsys="ab") * 0.36308 * unit
            except Exception:               # a band the model does not cover
                continue
            ax.plot(tt, yy, color=look[b][0], lw=1.8, zorder=2)
            top.append(float(yy.max()))
    seen, first = [], float(x[use].min())
    for b, (k, m) in look.items():
        q = use & (t.band == b)
        label = {"ztf": "ZTF ", "atlas": "ATLAS ", "lsst": "Rubin "}.get(b[:-1], b[:-1] + " " if len(b) > 1 else "") + b[-1]
        seen.append(ax.errorbar(x[q], y[q], e[q], fmt=m, ms=5.5, color=k, mec=c.surface, mew=0.6, elinewidth=1, label=label, zorder=3))
    lim = d.extra.get("limits")
    if lim is not None and len(lim) and {"mjd", "fid", "diffmaglim"} <= set(lim.columns):
        xl, yl = lim.mjd.astype(float) - t0, 10 ** (-0.4 * (lim.diffmaglim.astype(float) - 25)) * 0.36308 * unit
        q = xl.between(-22, x[use].min())                                              # before the first detection: when it was not there yet
        if q.any():
            first = min(first, xl[q].min())
            seen.append(ax.plot(xl[q], yl[q], "v", ms=5, mfc="none", mec=c.muted, mew=1, label="not seen (limit)", zorder=1)[0])
    ax.axhline(0, color=c.edge, lw=0.8, zorder=0)
    ax.set_xlim(max(-25, min(-17, first - 2)), min(80, max(20, x[use].max() + 3)))
    ax.set_ylim(min(-0.04 * max(top), 1.1 * float(np.nanpercentile(y[use], 1))), 1.1 * max(top))
    ax.set_xlabel("Days from maximum light" if f else "Days from the brightest point")
    ax.set_ylabel(f"Flux ({name})")
    ax.legend(loc="upper right", handles=seen, ncols=1 + (len(look) > 5))
    src = str(d.extra.get("lc_source", ""))
    src = " and ".join(x for x in ("ZTF alerts", "Rubin alerts") if x in src) if src.startswith(("ZTF alerts", "Rubin alerts")) else src.split(":")[0].split("(")[0].strip()[:40]
    if f:
        _head(ax, f"Light curve and {str(d.input.get('salt', 'salt3')).split(' ')[0].upper()} fit",
              f"width $x_1$ = {_pm(fmt(d.get('salt_x1'), d.err('salt_x1')))}, colour $c$ = {_pm(fmt(d.get('salt_c'), d.err('salt_c')))}; "
              + (src if d.get("salt_quality", "ok") == "ok" else str(d.get("salt_quality")).replace("_", " ").replace(";", ", ")))
    else:
        why = next((a["note"] for a in d.asked if a["service"] == "SALT fit" and a["status"] != FOUND), "") or f"not usable, {str(d.get('salt_quality')).replace('_', ' ').replace(';', ', ')}" * ("salt_x1_rejected" in d.values)
        _head(ax, "Light curve", f"{src}; no SALT fit: {why}"[:75] if why else src)


def _draw_sn_spectrum(ax, d, c):
    from astropy.time import Time
    from . import snspec
    r, s = next((x for x in d.extra["sn_spectra"] if x[0].get("v_si") is not None), d.extra["sn_spectra"][0])
    z = d.get("z", 0.0)
    w, f = _clean_spectrum(s.wave_obs, s.flux)
    w = snspec.rest_wave(w, z, s.attrs.get("medium"))
    q = (w > 3300) & (w < 9800)
    w, f = (w[q], f[q]) if q.sum() > 50 else (w, f)
    smooth = pd.Series(f).rolling(21, center=True, min_periods=5).median().to_numpy()                 # over 100 A: what a broad line is, a bad pixel is not
    f, smooth = f / np.nanmax(smooth), smooth / np.nanmax(smooth)
    q = np.abs(f - smooth) < 0.5
    w, f = w[q], f[q]
    ax.plot(w, f, color=c.ink, lw=1.2)
    lo, hi = float(np.nanpercentile(f, 0.5)), max(1.12, float(f.max()) + 0.04)
    v = r.get("v_si")
    if v is not None:
        lam = 6355.0 * math.sqrt((1 - v / 299792.458) / (1 + v / 299792.458))
        red = f[(w > 5900)]
        y = min(max(float(np.nanpercentile(red, 99.5)) + 0.10, 0.5), 1.0) if len(red) else 0.8
        y0 = float(np.interp(lam, w, f))
        ax.plot([lam, lam], [y0, y], color=c.amber, lw=1.6)
        ax.plot([6355, 6355], [float(np.interp(6355, w, f)), y], color=c.muted, lw=1, ls=(0, (3, 2)))
        ax.annotate("", (lam, y), (6355, y), arrowprops=dict(arrowstyle="-|>", color=c.amber, lw=1.6, shrinkA=0, shrinkB=0))
        v2, e2 = round_err(v, r.get("v_si_err"))
        ax.annotate(f"Si II 6355 Å\n{v2:,.0f}" + (f" ± {e2:,.0f}" if e2 else "") + " km/s" + (" (unstable)" if r.get("si_unstable") else ""),
                    (6355, y), (8, 0), textcoords="offset points", va="center", fontsize=11, linespacing=1.35)
    ax.set_xlim(w.min(), w.max())
    ax.set_ylim(min(0.0, lo) - 0.02, hi)
    ax.set_xlabel("Rest wavelength (Å)")
    ax.set_ylabel("Relative flux")
    ax.set_yticks([0, 0.5, 1])
    p, disc, mjd = r.get("phase"), _f(d.get("discovery_mjd", None)), _f(r.get("mjd"))
    if p is not None:
        when = ", at maximum light" if abs(p) < 0.5 else f", {abs(p):.0f} day{'s' * (round(abs(p)) != 1)} {'before' if p < 0 else 'after'} maximum"
    else:
        when = f", {mjd - disc:.0f} days after discovery" if mjd and disc is not None and mjd - disc >= 0.5 else ""
    _head(ax, "Supernova spectrum" + when, ", ".join(str(x) for x in ("" if r.get("instrument") == "Other" else r.get("instrument"), Time(mjd, format="mjd").strftime("%Y-%m-%d") if mjd else None,
                                                                      f"from {r.get('archive', 'a public archive')}") if x))


def _draw_host_spectrum(ax, d, c):
    g, z, label = d.extra["hostspec_plot"]
    w, f = _clean_spectrum(g.wave_vac, g.flux, g.ivar)
    w, f = w / (1 + z), f / np.nanmedian(f)
    lo, hi = np.nanpercentile(f, [0.5, 99.5])
    seen = _lines_seen(w, f)
    for name, l0, s in seen:
        if s > 0:
            hi = max(hi, float(f[np.abs(w - l0) < 25].max()))
    lo, hi = min(lo, 0.0) if lo < 0.35 * hi else lo, float(hi)
    room, span = hi - lo, w.max() - w.min()
    ok = (f > lo - 0.5 * room) & (f < hi + 0.1 * room)                                       # far off the scale of light and lines: bad pixels
    ax.plot(w[ok], f[ok], color=c.ink, lw=1.0)
    dips = [float(f[np.abs(w - l0) < 25].min()) for _, l0, s in seen if s < 0]
    ax.set_xlim(w.min(), w.max())
    ax.set_ylim(min([lo - 0.04 * room] + [y - 0.22 * room for y in dips]), hi + (0.15 if any(s > 0 for *_, s in seen) else 0.08) * room)
    pt = 72 * ax.get_position().height * ax.figure.get_figheight() / np.ptp(ax.get_ylim())         # points per unit of flux
    before = {1: (-1e9, 0.0), -1: (-1e9, 0.0)}
    for name, l0, s in seen:
        h = f[np.abs(w - l0) < 25]
        y, close = float(h.max() if s > 0 else h.min()), l0 - before[s][0] < 0.09 * span
        drop = y * pt - before[s][1] + 14 if close and s < 0 and abs(y * pt - 8 - before[s][1]) < 12 else 8.0       # not on the label before it
        if s < 0 and y * pt - drop - 12 < ax.get_ylim()[0] * pt:
            continue
        before[s] = (l0, y * pt - drop)
        ha = "left" if (close and s > 0) or l0 - w.min() < 0.05 * span else "right" if w.max() - l0 < 0.05 * span else "center"
        ax.annotate(name, (l0, y), (0, s * drop), textcoords="offset points", ha=ha, va="bottom" if s > 0 else "top", fontsize=10.5, color=c.blue if s > 0 else c.amber,
                    arrowprops=dict(arrowstyle="-", color=c.edge, lw=0.8, shrinkA=0, shrinkB=2, relpos=(0.5 if ha == "center" else float(ha == "right"), 0.5)))
    ax.set_xlabel("Rest wavelength (Å)")
    ax.set_ylabel("Relative flux")
    k = str(d.get("hostspec_class", "unknown"))
    _head(ax, f"Spectrum of the host: {k}" if k != "unknown" else "Spectrum of the host", re.sub(r"\s[0-9a-f]{8}-[0-9a-f-]{27}$", "", str(label)))


def _numbers(d):
    """The strip of key numbers: [(label, value, small print)]."""
    out = []
    ty = str(d.get("type", "")).split(";")[0]                  # 'SN Ia (TNS)', 'SNIa (object type SN*) (SIMBAD)'
    if ty:
        out.append(("Type", re.sub(r"^SN(?=I)", "SN ", ty.split(" (")[0]), f"from {ty.rsplit('(', 1)[1].rstrip(')')}" if "(" in ty else ""))
    if _f(d.get("z", None)) is not None:
        v, _, e = fmt(d.get("z"), d.err("z"), none_text="").strip().partition(" ± ")
        out.append(("Redshift", v, (f"± {e}, " if e else "") + ("host" if str(d.values["z"]["source"]).startswith("host") else str(d.values["z"]["source"])[:14])))
    host, klass = _host_label(d), str(d.get("host_class", ""))
    if klass:
        sep = _f(d.get("host_sep_arcsec", None))
        out.append(("Host galaxy", host or "none found", f'{sep:.0f}" from the supernova' if host and sep is not None else ""))
    if (ph := _f(d.get("host_p_host", None))) is not None:
        out.append(("Probability it is the host", f"{ph:.2f}" if ph < 0.995 else "> 0.99", f"rated {klass}"))
    if _f(d.get("host_logm", None)) is not None:
        e = _f(d.err("host_logm"))
        out.append(("Host mass, log $M/M_\\odot$", f"{d.get('host_logm'):.2f}", f"± {e:.2f} dex, stars only" if e else "stars only, no error given"))
    elif host and _f(d.get("host_logm_upper", None)) is not None:
        out.append(("Host mass upper limit", f"< {d.get('host_logm_upper'):.2f}", "log mass, 97.5th percentile"))
    elif host and "host_logm_rejected" in d.values:
        out.append(("Host mass, log $M/M_\\odot$", "not usable", "see the text output"))
    if _f(d.get("ebv_sf11", None)) is not None:
        v, _, e = fmt(d.get("ebv_sf11"), d.err("ebv_sf11"), none_text="").strip().partition(" ± ")
        out.append(("Milky Way E(B−V)", f"{v} mag", f"± {e} mag" if e else ""))
    return out


def picture(d, path, size_arcsec=None, theme="light"):
    """One page on a supernova: key numbers, finding chart (north up, east left), light curve with the SALT fit, the supernova
    spectrum nearest maximum and the host spectrum.  Only what exists is drawn; what is missing is named below, and an archive
    that failed is told from one that has nothing.  size_arcsec: width of the chart (default: supernova and host both inside).
    theme: 'light' or 'dark'.  path: .png or .webp (or .pdf, .svg).  Needs matplotlib and pillow."""
    from matplotlib.figure import Figure

    from . import _style
    field, img, archive, failed, notes = _field(d, size_arcsec), None, "", {}, []
    if field:
        img, archive, failed = _chart(*field)
        if img is None:
            notes.append((f"Image missing: {', '.join(failed)} failed. This does not mean that nothing is there; run it again later.", True) if failed
                         else ("No image: no archive covers this position.", False))
    lc, X = d.extra.get("lc"), d.extra
    charts, shown = [], set()
    for ok, draw, step, what in ((lc is not None and len(lc), _draw_lightcurve, "lightcurve", "Light curve"), (X.get("sn_spectra"), _draw_sn_spectrum, "spectra", "Supernova spectrum"),
                                 (X.get("hostspec_plot"), _draw_host_spectrum, "hostspec", "Host spectrum")):
        if ok:
            args = ()
            if draw is _draw_lightcurve:
                from . import lightcurves
                try:
                    args = (lightcurves.ab_flux_scale(lc) * 0.36308,)       # AB zp=25 to microjansky
                except (ImportError, ValueError, OSError) as e:
                    notes.append((f"Light curve omitted, could not convert to µJy: {e}", True))
                    continue
            charts.append((draw, args))
            shown.add(step)
        elif (why := _missing(d, step, what)) is not None:
            notes.append(why)
    other = list(dict.fromkeys(a["service"] for a in d.asked if a["status"] == FAILED and (a["step"] in shown or a["step"] in ("name", "dust", "host"))))
    if other:
        notes.append(("Archives that failed: " + ", ".join(other) + ". What they hold may be missing here; run it again later.", True))
    with _style.theme(theme) as c:
        W, m, numbers, n, chart = 11.17, 0.12, _numbers(d), len(charts), img is not None                    # inches; m: outer margin
        over, under, gap, left = 0.6, 0.62, 0.9, 0.62                    # above, below and left of a pair of axes: titles and tick labels
        rows = {(True, 3): [3.7, 2.5], (True, 2): [4.6], (True, 1): [3.7], (True, 0): [4.6], (False, 3): [2.8, 2.5], (False, 2): [2.8], (False, 1): [3.2]}.get((chart, n), [])
        notes = [(line, bad) for text, bad in notes for line in textwrap.wrap(text, 150)]
        alone = chart and not n                                          # the chart alone: the numbers stand beside it, not above
        head = 0.65 if alone else 1.5
        H = head + sum(rows) + (over + (under if n else 0.1)) * len(rows) + 0.2 * len(notes) + m
        fig = Figure(figsize=(W, H))

        def box(x, top, w, h):
            return fig.add_axes((x / W, (H - top - h) / H, w / W, h / H))
        fig.text(m / W, 1 - 0.36 / H, str(d.get("name", d.input.get("text", ""))), fontsize=24, weight="bold", va="center")
        for i, (label, value, small) in enumerate(numbers):
            x, y = (5.8 + i % 2 * 2.7, 1.1 + i // 2 * 1.2) if alone else (m + i * (W - m) / max(len(numbers), 5), 0.84)
            fig.text(x / W, 1 - y / H, label, fontsize=10.5, color=c.muted, va="center")
            fig.text(x / W, 1 - (y + 0.24) / H, value, fontsize=15 if len(value) < 14 else 12.5, weight="bold", va="center")
            fig.text(x / W, 1 - (y + 0.47) / H, small, fontsize=10, color=c.muted, va="center")
        where, y = [], head
        if chart:                                            # the chart as tall as what stands beside it, titles included
            side = rows[0] + over - 0.1
            _draw_chart(box(m, y + 0.1, side, side), d, c, img, field, archive)
            x0 = m + side + gap
            k = min(n, 2) if n < 3 else 1
            h = (rows[0] - (k - 1) * (over + under)) / max(k, 1)
            where = [(x0, y + over + i * (h + over + under), W - x0 - 0.22, h) for i in range(k)]
        elif n in (1, 3):
            where = [(left, y + over, W - left - 0.22, rows[0])]
        w = (W - 2 * left - 0.22 - 0.2) / 2
        where += [(left + i * (w + left + 0.2), H - m - 0.2 * len(notes) - under - rows[-1], w, rows[-1]) for i in range(n - len(where))]
        for (draw, args), a in zip(charts, where):
            draw(box(*a), d, c, *args)
        for i, (text, bad) in enumerate(reversed(notes)):
            fig.text(m / W, (m + 0.2 * i) / H, text, fontsize=10, color=c.bad if bad else c.muted, va="center")
        if Path(path).suffix.lower() in (".png", ".webp"):
            _style.save(fig, path, width_px=1676, colours_png=None)
        else:
            fig.savefig(path)
    return path

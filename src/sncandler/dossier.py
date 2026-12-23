"""One supernova, by name: what public archives know about it, what sncandler can measure, and what was NOT found.

    d = dossier.build("SN 2011fe")         # or build(ra=, dec=, z=), or build("X", lc="my_lc.csv")
    print(d.card()); d.save("out/")        # JSON, CSV row, picture (use card("zh") for Chinese)

Steps, each service with a status found / not_found / service_failed / not_asked and the reason:
  1 name     TNS (bot marker and key from the environment), CDS Sesame (SIMBAD, NED), ALeRCE for ZTF names.  Positions and
             redshifts of the sources are compared, not silently merged.
  2 dust     Milky Way E(B-V) (SFD98 scale and SF11 = 0.86 x SFD98), CMB-frame redshift.
  3 host     query.find_host on position and redshift only; mass (measure, Taylor+11 scale), size, SN position, escape speed.
             A firm host's spectroscopic redshift replaces the supernova's when the two agree; the card says so.
  4 light    ZTF alert photometry through ALeRCE (difference-image PSF fluxes of >= 5 sigma detections: not survey-grade),
             or a file (--lc); lcparams.peak per band; lightcurves.fit_salt with Milky Way dust applied once in the model.
  5 spectra  TNS and WISeREP public spectra listed with phase; the six nearest maximum downloaded and Si II 6355 measured
             (snspec) only when asked.
  6 hostspec SDSS DR17 fibre spectrum of the host: lines, BPT / WHAN class, Dn4000 (DESI DR1 spectra are noted, not fetched).

Rules.  The host and the redshift are chosen from position and redshift only, never from the light curve.  A service that
fails is never reported as 'nothing there', and one missing part never stops the rest.  Every number carries an error or
says it has none, a unit and a source.  Names and positions are sent to public archives: use this for public transients.
TNS: TNS_API_KEY, TNS_TNS_ID, TNS_MARKER_TYPE, TNS_MARKER_NAME are read inside this process, sent only to wis-tns.org,
never printed or cached (cache keys and files hold the public request and reply only).  Without them TNS is not_asked.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from . import frames, query, sky
from ._redshifts import host_spec_mask
from .query import SourceDown

POSITION_NOTICE = ("note: the position is sent to public archives (CDS, TNS, WISeREP, ALeRCE, IRSA, Legacy Surveys, SDSS, NOIRLab, MAST, VizieR, NED); "
                   "do this only for supernovae that are already public")
FOUND, NONE, FAILED, NOT_ASKED = "found", "not_found", "service_failed", "not_asked"
STEPS = ("name", "dust", "host", "lightcurve", "spectra", "hostspec")
TNS = "https://www.wis-tns.org"
ALERCE = "https://api.alerce.online/ztf/v1"
SESAME = ("https://cds.unistra.fr/cgi-bin/nph-sesame/-oxpI/SNVA?", "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oxpI/SNVA?")
SDSS_SAS = ("https://dr17.sdss.org", "https://data.sdss.org")
CATALOGUE_Z = ("GLADE", "voter_catalogue")       # compilations (find_host source names): nearby, GLADE+ zhelio can be flow-corrected
ZTF_BANDS = {1: "ztfg", 2: "ztfr", 3: "ztfi"}
ALERT_ZP = 25.0


# ------------------------------------------------------------------ names
_IAU = re.compile(r"^(?:(SN|AT|TDE|KN)\s*[-_]?\s*)?((?:1[6-9]|20)\d{2})\s*([A-Za-z]{1,5})$", re.I)
_SURVEY = (("ztf", r"^ZTF\s*(\d{2}[a-z]{7})$", "ZTF{}"), ("asassn", r"^ASAS-?SN\s*-?\s*(\d{2}[a-z]{1,3})$", "ASASSN-{}"),
           ("ptf", r"^(?:i?PTF)\s*-?\s*(\d{2}[a-z]{2,3})$", "PTF{}"), ("atlas", r"^ATLAS\s*(\d{2}[a-z]{2,5})$", "ATLAS{}"),
           ("ps", r"^PS1?\s*-?\s*(\d{2}[a-z]{1,4})$", "PS{}"), ("gaia", r"^Gaia\s*(\d{2}[a-z]{1,3})$", "Gaia{}"))


def parse_name(text):
    """Normalise a transient name.  Returns dict(kind, name, iau, prefix, note).  kind: iau, ztf, asassn, ptf, atlas, ps, gaia,
    ambiguous (e.g. a two-digit year) or other.  IAU suffixes: one letter upper case, two to five lower case (2021aefx)."""
    s = " ".join(str(text).split())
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
            return dict(kind=kind, name=fmt.format(m.group(1).lower()), iau="", prefix="", note="")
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
        v, e = round_err(value, err) if _f(err) is not None and num else (value, err)
        if num and _f(err) is None and unit not in ("deg", "MJD"):
            v = float(f"{float(value):.4g}")            # no error: keep 4 significant digits, not the float's 16
        self.values[key] = dict(value=_clean(v), err=_clean(e), unit=unit, source=source, note=note)

    def get(self, key, default=np.nan):
        return self.values[key]["value"] if key in self.values and self.values[key]["value"] is not None else default

    def err(self, key, default=np.nan):
        e = self.values.get(key, {}).get("err")
        return default if e is None else e

    def status(self, step):
        """found if any service of the step found something; else service_failed if one failed; else not_found; else not_asked."""
        s = {a["status"] for a in self.asked if a["step"] == step}
        return next((x for x in (FOUND, FAILED, NONE) if x in s), NOT_ASKED)

    def as_dict(self):
        import sncandler
        return _clean(dict(input=self.input, created_utc=self.created, sncandler=getattr(sncandler, "__version__", ""),
                           steps={s: self.status(s) for s in STEPS}, asked=self.asked, values=self.values, notes=self.notes))

    def row(self):
        return flat(self.as_dict())

    def card(self, lang="en"):
        return card(self.as_dict(), lang)

    def save(self, outdir, picture_too=True):
        """Write <name>.json, <name>.csv (one row) and, if matplotlib is present, <name>.png.  Returns the paths."""
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        base = out / _safe(self.get("name", self.input.get("text", "sn")))
        js = base.with_suffix(".json")
        tmp = js.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.as_dict(), indent=1, ensure_ascii=False))
        tmp.replace(js)
        pd.DataFrame([self.row()]).to_csv(base.with_suffix(".csv"), index=False)
        paths = [js, base.with_suffix(".csv")]
        if picture_too:
            try:
                picture(self, base.with_suffix(".png"))
                paths.append(base.with_suffix(".png"))
            except ImportError:
                self.notes.append("picture not drawn: matplotlib is not installed")
        return paths


def flat(dct):
    """One flat row (dict) from Dossier.as_dict() or its JSON: step statuses, then value, value_err per key."""
    o = {"input": dct["input"].get("text"), **{f"step_{s}": v for s, v in dct["steps"].items()}}
    for k, v in dct["values"].items():
        x = v["value"]
        if isinstance(x, (list, dict)):
            x = json.dumps(x, ensure_ascii=False)[:500]
        o[k] = x
        if v.get("err") is not None and not isinstance(v["err"], (list, dict)):
            o[k + "_err"] = v["err"]
    o["failed_services"] = "|".join(sorted({a["service"] for a in dct["asked"] if a["status"] == FAILED}))
    return o


# ------------------------------------------------------------------ services: TNS (POST), Sesame, ALeRCE
_tns_next = [0.0]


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
    w = _tns_next[0] - time.time()
    if w > 0:
        time.sleep(w)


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
                rem, reset, raw = r.headers.get("x-rate-limit-remaining"), r.headers.get("x-rate-limit-reset"), r.read()
            gap = 1.0 if rem is None or int(rem) > 1 else float(reset or 60) + 1.0
            _tns_next[0] = time.time() + gap
            break
        except urllib.error.HTTPError as e:
            _tns_next[0] = time.time() + 1.0
            if e.code == 400 and endpoint == "get/object":
                return None
            if e.code == 429 and attempt == 0:
                wait = float(e.headers.get("x-rate-limit-reset", 60) or 60)
                if wait <= 120:
                    _tns_next[0] = time.time() + wait + 2
                    continue
            raise SourceDown(f"TNS {endpoint}: HTTP {e.code}" + (" (bot identity refused)" if e.code in (401, 403) else " (rate limit)" if e.code == 429 else "")) from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            raise SourceDown(f"TNS {endpoint}: {type(e).__name__}") from None
    try:
        j = json.loads(raw)
    except ValueError:
        raise SourceDown(f"TNS {endpoint}: reply is not JSON") from None
    if j.get("id_code") != 200 or "data" not in j:
        raise SourceDown(f"TNS {endpoint}: {j.get('id_code')} {str(j.get('id_message'))[:80]}")
    _cache_write(path, json.dumps({"data": j["data"]}).encode(), {"url": f"{TNS}/api/{endpoint}", "data": public})
    return j["data"]


def tns_file(url, refresh=False, timeout=60):
    """Bytes of a public TNS file (spectrum), with the bot marker, cached under its own name."""
    if not url.startswith(TNS + "/"):
        raise ValueError("only wis-tns.org files are fetched here")
    path = query.cache_dir() / "www.wis-tns.org" / "files" / _safe(url.rsplit("/", 1)[-1])
    if path.exists() and not refresh:
        return path.read_bytes(), path
    if not tns_ready():
        raise SourceDown("TNS: credentials not in the environment")
    _tns_wait()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": _tns_agent()}), timeout=timeout, context=_context()) as r:
            b = query.read_body(r, 20_000_001)
    except urllib.error.HTTPError as e:
        raise SourceDown(f"TNS file: HTTP {e.code}") from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
        raise SourceDown(f"TNS file: {type(e).__name__}") from None
    finally:
        _tns_next[0] = time.time() + 1.5
    if len(b) > 20_000_000 or b[:200].lstrip().lower().startswith((b"<!doctype", b"<html")):
        raise SourceDown("TNS file: not a spectrum file")
    _cache_write(path, b, {"url": url})
    return b, path


def _sexa(jpos):
    """'14:03:05.71 +54:16:25.2' -> (ra, dec) degrees."""
    a, b = jpos.split()
    h, m, s = (float(x) for x in a.split(":"))
    sg = -1.0 if b.strip().startswith("-") else 1.0
    d, dm, ds = (abs(float(x)) for x in b.split(":"))
    return 15 * (h + m / 60 + s / 3600), sg * (d + dm / 60 + ds / 3600)


def sesame(name):
    """CDS Sesame (SIMBAD and NED).  Returns {resolver: dict or None (zero answers)}; resolvers that report an error are
    left out and listed under '_failed'.  Raises SourceDown when no mirror answers."""
    def ok(b):
        return "" if b"<Sesame" in b and b"</Sesame>" in b else "not a Sesame reply"
    q = urllib.parse.quote(name)
    b = query.first_that_works(*[lambda u=u: query.fetch(u + q, None, ok, suffix="xml") for u in SESAME])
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


def alerce_objects(oid=None, ra=None, dec=None, radius=2.0, refresh=False):
    """ALeRCE ZTF objects by id or cone (radius arcsec): list of dicts with oid, meanra, meandec, sigmara/dec (deg), ndet, firstmjd."""
    p = {"oid": oid, "page_size": 5} if oid else {"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius:g}", "page_size": 20}
    return json.loads(query.fetch(f"{ALERCE}/objects/", p, _json_check("items"), suffix="json", refresh=refresh))["items"]


def alerce_lightcurve(oid, refresh=False):
    return json.loads(query.fetch(f"{ALERCE}/objects/{oid}/lightcurve", None, _json_check("detections"), suffix="json", refresh=refresh))


def alerce_class(oid, refresh=False):
    return json.loads(query.fetch(f"{ALERCE}/objects/{oid}/probabilities", None, _json_check(None), suffix="json", refresh=refresh))


def _down_or_absent(e):
    """A 404 from a REST service that names the object in its path means 'no such record', not a failure."""
    return NONE if "404" in str(e) else FAILED


def alert_fluxes(lc, min_drb=0.3, min_rb=0.2):
    """ALeRCE detections -> common flux table (zp 25, AB-like ZTF PSF magnitudes on the difference image).  Negative
    difference fluxes (isdiffpos false) are kept with a minus sign.  Drops 'dubious' rows and real-bogus scores below min_drb
    (deep real-bogus), or below min_rb where drb is missing: alerts issued before drb existed (until mid-2019) carry drb = 0,
    and cutting on that removed the whole peak of SN 2019ein.  The position is already known, so the cuts are loose.
    Returns (table, report); non-detections are only limits (diffmaglim), kept apart."""
    d = pd.DataFrame(lc.get("detections") or [])
    rep = dict(detections=len(d), dropped_dubious=0, dropped_realbogus=0, dropped_band=0)
    cols = ["mjd", "band", "flux", "flux_err", "zp", "candid"]
    if not len(d):
        return pd.DataFrame(columns=cols), rep
    d["band"] = pd.to_numeric(d["fid"], errors="coerce").map(ZTF_BANDS)
    dub = d.get("dubious", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    drb = pd.to_numeric(d["drb"], errors="coerce") if "drb" in d else pd.Series(np.nan, index=d.index)
    rb = pd.to_numeric(d["rb"], errors="coerce") if "rb" in d else pd.Series(np.nan, index=d.index)
    bad_rb = np.where(drb > 0, drb < min_drb, rb < min_rb)
    rep.update(dropped_dubious=int(dub.sum()), dropped_realbogus=int((~dub & bad_rb).sum()), dropped_band=int((~dub & ~bad_rb & d.band.isna()).sum()))
    d = d[~dub & ~bad_rb & d.band.notna()].copy()
    sign = np.where(d.isdiffpos.astype(str).str.lower().isin(["1", "t", "true"]), 1.0, -1.0)
    f = sign * 10 ** (-0.4 * (d.magpsf.astype(float) - ALERT_ZP))
    t = pd.DataFrame({"mjd": d.mjd.astype(float), "band": d.band, "flux": f, "flux_err": np.abs(f) * d.sigmapsf.astype(float) * np.log(10) / 2.5,
                      "zp": ALERT_ZP, "candid": d.candid.astype(str)})
    t = t[np.isfinite(t.flux) & (t.flux_err > 0)].drop_duplicates("candid").sort_values("mjd").reset_index(drop=True)
    rep["kept"] = len(t)
    return t, rep


# ------------------------------------------------------------------ redshift and position choices (pure)
def choose_position(sources, user=None):
    """Adopted position: the user's, else the first source in the order given.  sources: list of dict(src, ra, dec, err_arcsec).
    Returns (adopted dict, offsets list of (src, arcsec), conflict text)."""
    pos = ([dict(user, src="user")] if user else []) + [s for s in sources if s and _f(s.get("ra")) is not None]
    if not pos:
        return None, [], ""
    a = pos[0]
    off = [(s["src"], float(sky.separation(a["ra"], a["dec"], s["ra"], s["dec"]))) for s in pos[1:]]
    far = [f"{k} {x:.1f}\"" for k, x in off if x > 3.0]
    return a, off, ("sources disagree on the position: " + ", ".join(far)) if far else ""


def choose_redshift(sn, host=None, user=None):
    """Adopted heliocentric redshift, chosen without any light-curve quantity.

    sn    supernova-side values in order of preference: dicts value, err, kind, source
    host  dict(klass, zspec, zspec_err, state, src) from find_host, or None
    user  dict(value, err) or None
    Order: the user's value; a FIRM host's spectroscopic z if it agrees with the supernova's (find_host state 'consistent')
    or no supernova z exists; else the first supernova value.  Returns (choice dict, disagreements list of text)."""
    sn = [c for c in sn if _f(c.get("value")) is not None]
    dis = []
    for i in range(len(sn)):
        for j in range(i + 1, len(sn)):
            a, b = sn[i], sn[j]
            tol = max(0.003, 3 * math.hypot(_f(a.get("err")) or 0, _f(b.get("err")) or 0))
            if abs(a["value"] - b["value"]) > tol:
                dis.append(f"{a['source']} {a['value']:.5g} vs {b['source']} {b['value']:.5g}")
    if user and _f(user.get("value")) is not None:
        return dict(value=user["value"], err=user.get("err"), kind="given by the user", source="user"), dis
    h = host or {}
    usable = h.get("klass") == "firm" and _f(h.get("zspec")) is not None and "sn_" not in str(h.get("src", ""))
    glade = str(h.get("src", "")).startswith(CATALOGUE_Z)
    if usable and glade and sn:
        usable = False           # GLADE+ is a compilation; nearby, its zhelio can be flow-corrected (M101: 0.00156 against 0.00080 measured)
    if usable and h.get("state") in ("consistent", "no_transient_z"):
        why = ("galaxy catalogue GLADE+ (a compilation; nearby it may hold a flow-corrected value)" if glade else "host spectrum") + (
            "; agrees with the supernova's" if h["state"] == "consistent" else "; no supernova redshift to compare")
        return dict(value=h["zspec"], err=h.get("zspec_err"), kind=why, source=f"host ({h.get('src')})"), dis
    if glade and sn and abs(h["zspec"] - sn[0]["value"]) > max(0.001, 3 * math.hypot(_f(h.get("zspec_err")) or 0, _f(sn[0].get("err")) or 0)):
        dis.append(f"host catalogue {h['zspec']:.5g} ({h.get('src')}, not adopted: a compilation) vs {sn[0]['source']} {sn[0]['value']:.5g}")
    if _f(h.get("zspec")) is not None and h.get("state") == "inconsistent":
        dis.append(f"host spectrum {h['zspec']:.5g} ({h.get('src')}) vs supernova {sn[0]['value']:.5g}" if sn else "host spectrum without supernova z")
    return (dict(sn[0]) if sn else None), dis


def coverage(t, t0, z, snr=5.0, window=(-10.0, 40.0)):
    """Sampling rule in the spirit of ZTF DR2's coverage flag, on points with S/N >= snr in rest phase window around t0:
    at least 7 points, 2 bands, 2 before and 2 after t0.  Returns (pass, reasons, counts)."""
    if t is None or not len(t) or _f(t0) is None:
        return False, ["no maximum"], {}
    p = (t.mjd.to_numpy(float) - t0) / (1 + (z if _f(z) is not None else 0.0))
    k = (t.flux.to_numpy(float) / t.flux_err.to_numpy(float) >= snr) & (p >= window[0]) & (p <= window[1])
    c = dict(n=int(k.sum()), bands=int(t.band[k].nunique()), before=int((k & (p < 0)).sum()), after=int((k & (p >= 0)).sum()))
    why = [r for r, bad in (("fewer than 7 points", c["n"] < 7), ("one band only", c["bands"] < 2), ("fewer than 2 before maximum", c["before"] < 2),
                            ("fewer than 2 after maximum", c["after"] < 2)) if bad]
    return not why, why, c


def read_lc(path, t_discovery=None):
    """A light-curve file in a format lightcurves reads (SNANA text, ZTF DR2 csv, IPAC ZTF forced, ATLAS forced) or a plain
    csv with mjd, band, flux, flux_err, zp.  Returns (table, source text)."""
    from . import lightcurves as L
    head = Path(path).read_text(errors="replace")[:6000]
    if "VARLIST:" in head:
        return L.read_snana(path)[1], "SNANA text file"
    if "sindex" in head:
        if _f(t_discovery) is None:
            raise ValueError("IPAC forced photometry needs a discovery date for its baseline: none known")
        t, rep = L.clean_ztf_forced(L.read_ztf_forced(path)[2], t_discovery)
        return t, f"IPAC ZTF forced photometry, cleaned (baseline before MJD {t_discovery - 20:.0f}; {rep['kept']} of {rep['rows']} rows)"
    if "uJy" in head and "MJD" in head:
        return L.read_atlas_forced(path), "ATLAS forced photometry (template-change zero steps NOT removed)"
    if re.search(r"mjd\s+filter\s+flux\s+flux_err", head):
        return L.read_ztf_dr2(path)[1], "ZTF DR2 light-curve file (flag & 31 == 0)"
    t = pd.read_csv(path, comment="#")
    need = {"mjd", "band", "flux", "flux_err", "zp"}
    if not need <= set(t.columns):
        raise ValueError(f"unknown light-curve format; a plain csv needs columns {sorted(need)}")
    return t, "user table (mjd, band, flux, flux_err, zp)"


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
            d.put("discovery_mjd", round(float(Time(o["discoverydate"].replace(" ", "T")).mjd), 3), None, "MJD", "TNS", "discovery date as reported")
        st["ztf"] = st["ztf"] or next((a for a in sorted(aliases) if a and parse_name(a)["kind"] == "ztf"), "")

    def ask_tns(objname, how):
        try:
            if not objname:
                hits = tns_post("get/search", {"internal_name": pn["name"]}, refresh)
                names = sorted({h["objname"] for h in hits or []})
                if len(names) > 1:
                    message = f"Multiple TNS events for {pn['name']}: {', '.join(names)}. Specify the IAU name and check the epoch."
                    d.ask("name", "TNS", FOUND, message)
                    d.notes.append(message)
                    d.put("tns_candidates", names, source="TNS")
                    return
                objname = names[0] if len(names) == 1 else ""
            o = tns_post("get/object", {"objname": objname, "spectra": "1", "photometry": "0"}, refresh) if objname else None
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
    elif pn["kind"] in ("ambiguous", "other"):
        d.ask("name", "TNS", NOT_ASKED, f"name form not searchable on TNS ({pn['kind']}); asked again if SIMBAD gives an IAU name")
    else:
        ask_tns(pn["iau"], "by name" if pn["iau"] else "by survey name")
    # Resolving the same ambiguous alias via another service can mix different explosions.
    if d.get("tns_candidates", None):
        return [], []
    # Sesame: SIMBAD and NED
    tns = st["tns"]
    if pn["kind"] == "iau":
        pre = (tns or {}).get("name_prefix") or pn["prefix"] or "SN"
        want = [f"{pre} {pn['iau']}", f"{'AT' if pre == 'SN' else 'SN'} {pn['iau']}"]
    else:
        want = [pn["name"]] if name and pn["kind"] != "ambiguous" else []
        want += [f"{tns.get('name_prefix') or 'SN'} {tns['objname']}"] if tns else []
    if not want:
        d.ask("name", "SIMBAD", NOT_ASKED, "no usable name")
    for nm in want:
        try:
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
    if tns is None and name and tns_ready() and pn["kind"] != "iau":           # second chance: TNS by the IAU name SIMBAD knows
        iau = next((p["iau"] for p in map(parse_name, sorted(a for a in aliases if a)) if p["kind"] == "iau"), "")
        if iau:
            ask_tns(iau, "IAU name from SIMBAD")
    # ALeRCE by ZTF name (from the input, TNS or any alias)
    ztf = st["ztf"] or next((a for a in sorted(aliases) if a and parse_name(a)["kind"] == "ztf"), "")
    if ztf:
        try:
            it = alerce_objects(oid=ztf, refresh=refresh)
            d.ask("name", "ALeRCE", FOUND if it else NONE, ztf)
            if it:
                o = it[0]
                n = max(int(o.get("ndet") or 1), 1)
                s = math.hypot(_f(o.get("sigmara")) or 0, _f(o.get("sigmadec")) or 0) * 3600 / math.sqrt(n)
                pos["ALeRCE"] = dict(src="ALeRCE", ra=_f(o["meanra"]), dec=_f(o["meandec"]), err_arcsec=s or None)
                d.extra["alerce_object"] = o
        except SourceDown as e:
            d.ask("name", "ALeRCE", FAILED, e)
    elif name:
        d.ask("name", "ALeRCE", NOT_ASKED, "no ZTF name from the input or TNS (asked by position in the light-curve step)")
    d.extra["ztf"] = ztf
    aliases.discard("")
    if aliases:
        d.put("other_names", sorted(aliases), source=", ".join(sorted(st["alias_src"])))
    if types:
        d.put("type", "; ".join(f"{t} ({s})" for s, t in types), source=", ".join(s for s, _ in types))
    order = [pos[k] for k in ("ALeRCE", "TNS", "SIMBAD", "NED") if k in pos]
    # SIMBAD (value, error, reference) first; TNS host_redshift last: on ZTF DR2 it was the wrong one in 3 of 4 disagreements (2020kdb 0.24, DR2 0.124)
    sn_z.sort(key=lambda c: {"SIMBAD": 0, "TNS redshift": 1, "TNS host_redshift": 2}.get(c["source"], 3))
    sim = next((t for s_, t in types if s_ == "SIMBAD"), "")
    if st["tns"] is None and "SIMBAD" in pos and not re.search(r"object type (SN|AT|Transient|Candidate_SN|\?)", sim):
        d.extra["not_transient"] = f"{name} is not a transient in TNS, and SIMBAD calls it '{sim}'"
    return order, sn_z


def _tns_cone(d, ra, dec, refresh, radius=3.0):
    """IAU name of the one TNS object within `radius` arcsec of a given position, else None (several are listed, not chosen)."""
    svc = f"TNS by position ({radius:g}\")"
    if not tns_ready():
        d.ask("name", svc, NOT_ASKED, "TNS bot marker and key are not in the environment")
        return None
    try:
        hits = tns_post("get/search", {"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius:g}", "units": "arcsec"}, refresh)
    except SourceDown as e:
        d.ask("name", svc, FAILED, e)
        return None
    names = sorted({f"{h.get('prefix') or 'AT'} {h['objname']}" for h in hits or []})
    d.ask("name", svc, FOUND if names else NONE, ", ".join(names) or "no TNS object there")
    if len(names) > 1:
        d.put("tns_candidates", names, source="TNS")
        d.notes.append(f"{len(names)} TNS objects within {radius:g}\" of the position: {', '.join(names)}; none adopted")
    return names[0] if len(names) == 1 else None


def _dust(d, ra, dec, z, z_err, refresh):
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
    if _f(z) is not None:
        d.ask("dust", "CMB frame", FOUND, "frames.zcmb (Planck 2018 dipole)")
        d.put("z_cmb", frames.zcmb(z, ra, dec), z_err, "", "frames.zcmb", "from the adopted heliocentric z; peculiar velocity not removed")
    else:
        d.ask("dust", "CMB frame", NOT_ASKED, "no redshift")


def _host(d, ra, dec, z, z_err, pos_err, refresh):
    try:
        r, bad, T = query.find_host(ra, dec, z if _f(z) is not None else np.nan, z_err if _f(z_err) is not None else np.nan,
                                    refresh=refresh)
    except Exception as e:          # a bug or an unwrapped network error must not stop the dossier
        d.ask("host", "find_host", FAILED, f"{type(e).__name__}: {e}")
        return None
    services_checked = ("ls", "ps1", "sga", "sdss", "desi", "ned", "glade", "leda", "gaia", "nsc", "xsc")
    for k in services_checked:
        name = {"ls": "Legacy Surveys", "ps1": "Pan-STARRS1", "sga": "Siena Galaxy Atlas", "sdss": "SDSS spectra", "desi": "DESI DR1 spectra",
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
    d.put("host_class", r.klass, source="find_host", note=(f"p_host {ph:.2f}, " if ph is not None else "") + f"score {r.score:g}/10")
    if ph is not None:
        d.put("host_p_host", ph, None, "", "find_host", "probability that the named galaxy is the host (calibrated on planted positions; firm >= 0.95)")
    if _f(getattr(r, "p_none", None)) is not None:
        d.put("host_p_none", r.p_none, None, "", "find_host", "probability that the host is fainter than every catalogue asked")
    if h.name:
        d.put("host_name", h.name, source="HyperLEDA")
    d.put("host_ra", h.ra, unit="deg", source=h.catalog, note="catalogue position, no error given")
    d.put("host_dec", h.dec, unit="deg", source=h.catalog)
    d.put("host_named_by", sorted(set(h.voters)), source="find_host")
    d.put("host_reasons", [f"{w} ({p:+g})" for w, p in r.reasons], source="find_host")
    d.put("host_sep_arcsec", r.sep_arcsec, pos_err, "arcsec", "find_host", "error = supernova position error only")
    if _f(r.sep_kpc) is not None:
        d.put("host_sep_kpc", r.sep_kpc, None, "kpc", "find_host", "at the redshift given to find_host")
    d.put("host_d_dlr_catalogue", r.d_dlr, None, "", "find_host", "catalogue ellipse; see sn_d_dlr for the error")
    if _f(r.x_d25) is not None:
        d.put("host_x_d25", r.x_d25, None, "", "find_host", "distance in units of the galaxy's isophotal radius D25 / 2 (HyperLEDA)")
    if _f(r.p_chance) is not None:
        d.put("host_p_chance", r.p_chance, None, "", "find_host", "chance alignment (Bloom+02)")
    if r.runner_up is not None:
        u = r.runner_up
        d.put("host_runner_up", dict(name=u.name or None, ra=round(float(u.ra), 6), dec=round(float(u.dec), 6), named_by=sorted(set(u.voters)),
                                         light_share=round(s, 2) if (s := _f(r.runner_up_light_share)) is not None else None,
                                         zspec=round(zs, 5) if (zs := _f(u.zspec)) is not None else None), source="find_host")
    zerr = None
    if _f(h.zspec) is not None:
        key = {"DESI": "desi", "SDSS": "sdss", "GLADE": "glade", "NED": "ned"}.get(str(h.zspec_src).split(":")[0])
        t = T.get(key) if key else None
        if t is not None and len(t) and "z_err" in t:
            t = t[host_spec_mask(t, default=key in ("desi", "sdss"))]
            s = sky.separation(h.ra, h.dec, t.ra.to_numpy(float), t.dec.to_numpy(float))
            if len(s) and s.min() <= 1.5:
                zerr = _f(t.z_err.iloc[int(np.argmin(s))])
        d.put("host_zspec", h.zspec, zerr, "", f"{h.zspec_src}", f"heliocentric; against the supernova's: {h.zspec_state}")
    return dict(decision=r, tables=T, klass=r.klass, zspec=_f(h.zspec), zspec_err=zerr, state=h.zspec_state, src=h.zspec_src)


def _host_centre_z(d, hd, z_sn, z_sn_err, refresh=False):
    """A firm host with no matched spectrum: look at its own centre (SDSS, DESI DR1, GLADE+).  The spectra search of find_host
    is centred on the supernova, so a big galaxy whose centre lies outside it (M101 for SN 2011fe) otherwise has no redshift."""
    from .hosts import RULES, z_tolerance
    h = hd["decision"].host
    glade = str(hd.get("src", "")).startswith(CATALOGUE_Z)
    if hd["klass"] != "firm" or (_f(hd["zspec"]) is not None and not glade):
        return
    matches = []
    leads = getattr(hd["decision"], "nearby_spectra", [])
    for name, f in (("DESI DR1", query.desi_redshifts), ("SDSS", query.sdss_redshifts), ("GLADE+", query.vizier_redshifts)):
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
        t = t[host_spec_mask(t, default=name in ("SDSS", "DESI DR1"))]
        if len(t):
            t = t[np.isfinite(pd.to_numeric(t.z, errors="coerce"))].sort_values("sep")
        if not len(t):
            d.ask("host", svc, NONE, "no eligible spectrum within 5 arcsec")
            continue
        d.ask("host", svc, FOUND, ", ".join(f"z {r.z:.6g} at {r.sep:.2f} arcsec" for r in t.itertuples()))
        for row in t.itertuples():
            if row.sep <= RULES.spec_arcsec:
                matches.append((name, float(row.z), _f(getattr(row, "z_err", None))))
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
    tol = z_tolerance(z_sn_err if _f(z_sn_err) is not None else np.nan)
    state = "no_transient_z" if _f(z_sn) is None else "consistent" if abs(z - z_sn) <= tol else "inconsistent"
    conflict = np.ptp([m[1] for m in matches]) > RULES.spec_agree
    if glade and _f(hd["zspec"]) is not None:
        d.put("host_zspec_catalogue", hd["zspec"], hd.get("zspec_err"), "", f"{hd.get('src')} (find_host)", "compilation value")
        conflict |= abs(z - hd["zspec"]) > RULES.spec_tol_min
    if conflict:
        state, z, ze = "ambiguous", None, None
        name = "conflicting spectra"
        svc = "host centre"
    h.zspec, h.zspec_src, h.zspec_state = z if z is not None else np.nan, f"{name}, host centre", state
    hd.update(zspec=z, zspec_err=ze, state=state, src=f"{name}, host centre")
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


def _lightcurve(d, name_ztf, ra, dec, z, ebv_sf11, lc_file, band_map, salt, refresh):
    from . import lcparams as LP
    from . import lightcurves as L
    t, src = None, ""
    if lc_file:
        try:
            t, src = read_lc(lc_file, d.get("discovery_mjd", None))
            if band_map:
                t = t.assign(band=t.band.map(lambda b: band_map.get(b, b)))
            d.ask("lightcurve", "user file", FOUND, f"{src}: {len(t)} points")
        except (ValueError, OSError, KeyError) as e:
            d.ask("lightcurve", "user file", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("lightcurve", "user file", NOT_ASKED, "no --lc file")
    oid = name_ztf
    if t is not None:
        d.ask("lightcurve", "ALeRCE", NOT_ASKED, "a light-curve file was given")
    else:
        disc = d.get("discovery_mjd", None)
        if not oid and dec < -31:
            d.ask("lightcurve", "ALeRCE", NOT_ASKED, "south of ZTF's sky (dec < -31)")
        elif not oid and disc is not None and disc < 58119:
            d.ask("lightcurve", "ALeRCE", NOT_ASKED, "discovered before ZTF's alert stream began (2018)")
        elif not oid:
            try:
                it = alerce_objects(ra=ra, dec=dec, radius=2.0, refresh=refresh)
                for o in it:
                    o["sep"] = float(sky.separation(ra, dec, o["meanra"], o["meandec"]))
                ok = [o for o in it if o["sep"] <= 2.0 and (disc is None or -100 <= (o.get("firstmjd") or 0) - disc <= 150)]
                ok.sort(key=lambda o: o["sep"])
                if ok:
                    oid = ok[0]["oid"]
                    d.put("ztf_name", oid, source="ALeRCE cone 2\"", note=f"matched by position ({ok[0]['sep']:.2f}\")" + (f"; also {', '.join(o['oid'] for o in ok[1:])}" if len(ok) > 1 else ""))
                d.ask("lightcurve", "ALeRCE cone search", FOUND if ok else NONE, f"{len(it)} ZTF objects within 2\"" + ("" if ok or not it else ", none at the right time"))
            except SourceDown as e:
                d.ask("lightcurve", "ALeRCE cone search", FAILED, e)
        if oid:
            try:
                lc = alerce_lightcurve(oid, refresh)
                t, rep = alert_fluxes(lc)
                d.extra["limits"] = pd.DataFrame(lc.get("non_detections") or [])
                src = (f"ZTF alerts via ALeRCE ({oid}): difference-image PSF photometry of >= 5 sigma detections; non-detections are limits only; "
                       "reference may hold host or SN light; per-epoch zero points; not survey-grade")
                d.ask("lightcurve", "ALeRCE", FOUND if len(t) else NONE, f"{oid}: {rep.get('kept', 0)} of {rep['detections']} detections kept "
                      f"(dubious {rep['dropped_dubious']}, real-bogus {rep['dropped_realbogus']}); {len(d.extra['limits'])} limits")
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
    if t is None or not len(t):
        return None
    d.extra["lc"], d.extra["lc_source"] = t, src
    neg = float((t.flux < 0).mean())
    if neg > 0.3:
        d.notes.append(f"{neg:.0%} of the light-curve fluxes are negative: the reference image probably contains the supernova (or its host varies); "
                       "the light curve cannot be used as it is")
    d.put("lc_source", src, source="")
    d.put("lc_points", int(len(t)), source="", note="per band: " + ", ".join(f"{b} {n}" for b, n in t.band.value_counts().items()))
    zh = z if _f(z) is not None else 0.0
    tm = {}
    for b, x in t.groupby("band"):
        if len(x) < 5 or x.zp.nunique() != 1:
            continue
        p = LP.peak(x.mjd, x.flux, x.flux_err, zh, zp=float(x.zp.iloc[0]))
        if _f(p["t_max_mjd"]) is None:
            continue
        tm[b] = p["t_max_mjd"]
        nt = "; ".join(x for x in ("" if p["ok"] else "not reliable: " + p["reason"], "" if _f(z) is not None else "no redshift: observer days") if x)
        d.put(f"t_max_{b}", p["t_max_mjd"], p["t_max_err"], "MJD", "lcparams.peak (GP)", nt)
        d.put(f"dm15_{b}", p["dm15"], p["dm15_err"], "mag", "lcparams.peak", "; ".join(x for x in ("observer band, no K-correction", nt) if x))
        d.put(f"peak_mag_{b}", p["peak_mag"], p["peak_mag_err"], "mag", "lcparams.peak", "zero point of the source; NOT corrected for Milky Way dust")
    d.ask("lightcurve", "peak per band", FOUND if tm else NONE, ", ".join(tm) or "no band with 5 points and a maximum")
    if _f(z) is None:
        d.ask("lightcurve", "SALT fit", NOT_ASKED, "no redshift")
    elif _f(ebv_sf11) is None:
        d.ask("lightcurve", "SALT fit", NOT_ASKED, "no Milky Way E(B-V)")
    else:
        model, version = salt
        try:
            f = L.fit_salt(t, z, ebv_sf11, model=model, version=version)
        except Exception as e:           # sncosmo: unknown band names, degenerate data
            f = dict(converged=False, reason=f"{type(e).__name__}: {e}")
        d.extra["salt"] = f
        tag = f"{model} {version or 'default'} (sncosmo); MW dust F99 R_V 3.1 E(B-V)_SF11 {ebv_sf11:.3f} in the model, once; z fixed at {z:.5f}"
        d.put("salt_model", tag, source="lightcurves.fit_salt")
        if f.get("converged"):
            d.ask("lightcurve", "SALT fit", FOUND, f"{f['n']} points, chi2 {f['chi2']:.1f} / {f['ndof']}")
            C = np.asarray(f["cov"])
            d.put("salt_t0", f["t0"], f.get("t0_err"), "MJD", "fit_salt")
            d.put("salt_x1", f["x1"], math.sqrt(C[1, 1]), "", "fit_salt", "at the bound: not usable" if f["at_bound"] else "")
            d.put("salt_c", f["c"], math.sqrt(C[2, 2]), "mag", "fit_salt", "redshift error not propagated")
            d.put("salt_mB", f["mB"], math.sqrt(C[0, 0]), "mag", "fit_salt", "SNANA convention 10.635 - 2.5 log10 x0 - 0.27")
            d.put("salt_x0", f["x0"], math.sqrt(C[0, 0]) * f["x0"] * np.log(10) / 2.5, "", "fit_salt")
            d.put("salt_cov_mB_x1_c", np.round(C, 8).tolist(), None, "", "fit_salt", "covariance of (mB, x1, c), model covariance included")
            d.put("salt_chi2_ndof", f"{f['chi2']:.1f} / {f['ndof']}", source="fit_salt", note=("bands dropped: " + ", ".join(f["bands_dropped"])) if f["bands_dropped"] else "")
        else:
            d.ask("lightcurve", "SALT fit", NONE, f.get("reason", "did not converge"))
    t0 = d.get("salt_t0", None) or tm.get("ztfg") or (next(iter(tm.values())) if tm else None)
    ok, why, c = coverage(t, t0, z)
    d.put("lc_coverage_pass", bool(ok), source="dossier.coverage", note=("; ".join(why) or "7+ points, 2 bands, 2 before and 2 after maximum")
          + (f"; S/N >= 5 at -10..+40 d: {c['n']} points, {c['bands']} bands, {c['before']} before, {c['after']} after" if c else ""))
    return t0


def _tns_rows(d, z, t_peak):
    """The spectra TNS lists for the object (the reply is already in hand from the name step)."""
    tns = d.extra.get("tns")
    if not tns:
        d.ask("spectra", "TNS spectra", NOT_ASKED if d.status("name") != FAILED else FAILED, "no TNS object record")
        return []
    sp, now, rows = tns.get("spectra") or [], time.time(), []
    d.ask("spectra", "TNS spectra", FOUND if sp else NONE, f"{len(sp)} listed")
    for s in sp:
        mjd = (_f(s.get("jd")) or np.nan) - 2400000.5
        end = s.get("end_prop_period")
        pub = bool(s.get("public", 1)) and (not end or time.mktime(time.strptime(str(end)[:10], "%Y-%m-%d")) < now)
        rows.append(dict(mjd=round(mjd, 3), phase=_phase(mjd, z, t_peak), instrument=(s.get("instrument") or {}).get("name"),
                         group=(s.get("source_group") or {}).get("name") or s.get("source_group_name"), public=pub, file=s.get("asciifile") or s.get("fitsfile")))
    if rows:
        d.put("spectra_tns", rows, source="TNS", note=_phase_note(rows))
    return rows


def _phase(mjd, z, t_peak):
    return round((mjd - t_peak) / (1 + z), 1) if _f(mjd) is not None and _f(t_peak) is not None and _f(z) is not None else None


def _phase_note(rows):
    return "phase in rest days from the light-curve maximum" if any(r["phase"] is not None for r in rows) else "no maximum: no phase"


def _wiserep_rows(d, z, t_peak, refresh):
    """Public spectra WISeREP lists: by IAU name, else in a 3" cone.  Returns (rows, table for services.wiserep_download)."""
    from . import services
    iau, ra, dec = d.get("iau_name", None), d.get("ra", None), d.get("dec", None)
    try:
        t = services.wiserep_spectra(name=iau, refresh=refresh) if iau else services.wiserep_spectra(ra=ra, dec=dec, radius=3.0, refresh=refresh)
    except SourceDown as e:
        d.ask("spectra", "WISeREP", FAILED, e)
        return [], None
    t = t[t.public].reset_index(drop=True)
    d.ask("spectra", "WISeREP", FOUND if len(t) else NONE, f"{len(t)} public spectra" + ("" if iau else ' within 3"'))
    rows = [dict(mjd=round(r.mjd, 3) if _f(r.mjd) is not None else None, phase=_phase(r.mjd, z, t_peak), instrument=r.instrument, group=r.group, public=True,
                 spec_id=int(r.spec_id)) for r in t.itertuples()]
    if rows:
        d.put("spectra_wiserep", rows, source="WISeREP", note=_phase_note(rows) + "; many repeat TNS's")
    return rows, t


def _spectra(d, z, t_peak, download, refresh, at_most=6):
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
    seen = [r["mjd"] for r in pool]
    pool += [dict(r, archive="WISeREP") for r in wrows if r["mjd"] is None or not any(abs(r["mjd"] - m) < 0.05 for m in seen)]
    use = sorted(pool, key=lambda r: abs(r["phase"]) if r["phase"] is not None else 99)[:at_most]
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
            m = S.measure_line(t.wave_obs.to_numpy(), t.flux.to_numpy(), t.err.to_numpy(), z, "Si6355", medium=t.attrs["medium"])
        except SourceDown as e:
            d.ask("spectra", "TNS spectrum file", FAILED, e)
            continue
        except (ValueError, OSError, IndexError) as e:
            d.ask("spectra", "Si II 6355", NONE, f"{r['instrument']} {r['mjd']}: {type(e).__name__}: {e}")
            continue
        n += 1
        r.update(v_si=_f(m["v"]), v_si_err=_f(m["v_err_rec"]) or _f(m["v_err"]), pew_si=_f(m["pew"]), si_reason=m["reason"], path=str(path))
        d.extra.setdefault("sn_spectra", []).append((r, t))
        if best is None and r["v_si"] is not None:
            best = r
    d.ask("spectra", "Si II 6355", FOUND if best else NONE, f"{n} public spectra measured" if n else "no public spectrum file read")
    if best:
        d.put("si6355_v", best["v_si"], best["v_si_err"], "km/s", f"snspec.measure_line ({best['archive']}, {best['instrument']}, MJD {best['mjd']})",
              (f"at phase {best['phase']:+.1f} d" if best["phase"] is not None else "phase unknown (no maximum)") + "; error includes the repeat floor; positive = blueshift")
        if best["phase"] is not None:
            v, e, why = S.phase_correct(best["v_si"], best["v_si_err"], best["phase"], "Si6355", "v")
            if _f(v) is not None:
                d.put("si6355_v_at_max", v, e, "km/s", "snspec.phase_correct", "population slope; one slope for every SN")
    d.put("spectra_measured", [{k: v for k, v in r.items() if k != "path"} for r in use], source="TNS / WISeREP + snspec")


# ------------------------------------------------------------------ the whole thing
def build(name=None, ra=None, dec=None, z=None, z_err=None, lc=None, band_map=None, spectra=False, templates=None,
          salt=("salt3", None), host=True, refresh=False, parts=None, host_mode="standard", at_host=False):
    """Dossier for one supernova.  name: any form parse_name reads; or ra, dec (degrees, ICRS) with optional z (heliocentric).
    A position given here is used as is; the archives' positions are still listed with their offsets.  lc: a light-curve file
    instead of ZTF alerts.  spectra: download public TNS and WISeREP spectra and measure Si II 6355.  templates: pPXF SPS npz for the
    host spectrum's stars.  salt: (model, version) for sncosmo, e.g. ('salt2', '2.4') to compare with ZTF DR2.
    parts: the steps to run (default all of STEPS; hostcard.host runs name, dust, host, hostspec).  host_mode: 'quick' (catalogue
    row only), 'standard' (photometry by position, SED fit, public spectra; a large nearby galaxy takes minutes) or 'full'
    (also a Sersic fit on images, pPXF where installed); see hostcard.  at_host: ra, dec are the GALAXY's centre, not a
    supernova's: no host search and no supernova-site numbers."""
    from . import hostcard
    parts = tuple(STEPS if parts is None else parts)
    if host_mode not in hostcard.MODES:
        raise ValueError(f"host_mode: one of {hostcard.MODES}")
    if at_host and (ra is None or dec is None):
        raise ValueError("at_host needs ra and dec (the galaxy's centre)")
    given = {k: v for k, v in dict(ra=ra, dec=dec, z=z, z_err=z_err, lc=lc, salt=f"{salt[0]} {salt[1] or ''}".strip()).items() if v is not None}
    if at_host:
        given["at_host"] = True
    d = Dossier(name or f"{ra} {dec}", given)
    if at_host:
        return _build_galaxy(d, name, float(ra), float(dec), z, z_err, templates, host_mode, parts, refresh)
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
    try:
        _dust(d, a["ra"], a["dec"], zh, zer, refresh)
    except Exception as e:
        d.ask("dust", "Milky Way E(B-V)", FAILED, f"{type(e).__name__}: {e}")
    if hd is not None and hd["decision"].host is not None:
        try:
            hostcard.body(d, hd, a["ra"], a["dec"], zh, d.get("z_cmb", None), pe, host_mode)
        except Exception as e:
            d.ask("host", "host measurements", FAILED, f"{type(e).__name__}: {e}")
    t_peak = None
    ambiguous = bool(d.get("tns_candidates", None))
    if ambiguous and lc is None:
        d.ask("lightcurve", "light curve", NOT_ASKED, "multiple TNS events, specify the event first")
    elif "lightcurve" in parts:
        try:
            t_peak = _lightcurve(d, d.extra.get("ztf", ""), a["ra"], a["dec"], zh, d.get("ebv_sf11", None), lc, band_map, salt, refresh)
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
            hostcard.spectra(d, hd, a["ra"], a["dec"], zh, d.get("z_cmb", None), d.get("ebv_sf11", None), templates, host_mode, zer)
        except Exception as e:
            d.ask("hostspec", "host spectrum", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("hostspec", "search", NOT_ASKED, "step switched off" if "hostspec" not in parts else "quick mode: no spectra are fetched")
    return d


def _build_galaxy(d, name, ra, dec, z, z_err, templates, host_mode, parts, refresh):
    """build(at_host=True): the galaxy at (ra, dec) itself.  No name resolver, no host search, no supernova."""
    from . import hostcard
    d.put("name", name or f"galaxy J{ra:.5f}{dec:+.5f}", source="")
    d.ask("name", "resolver", NOT_ASKED, "the position given is the galaxy's own")
    for s in ("lightcurve", "spectra"):
        d.ask(s, "all", NOT_ASKED, "no supernova: the galaxy alone")
    hd = hostcard.given_host(ra, dec, name)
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
        zh, zer = hd.get("zspec"), hd.get("zspec_err")
    if zh is not None:
        d.put("z", zh, zer, "", "input" if _f(z) is not None else str(hd.get("src")), "heliocentric")
    try:
        _dust(d, ra, dec, zh, zer, refresh)
    except Exception as e:
        d.ask("dust", "Milky Way E(B-V)", FAILED, f"{type(e).__name__}: {e}")
    if "host" in parts:
        try:
            hostcard.body(d, hd, None, None, zh, d.get("z_cmb", None), None, host_mode)
        except Exception as e:
            d.ask("host", "host measurements", FAILED, f"{type(e).__name__}: {e}")
    if "hostspec" in parts and host_mode != "quick":
        try:
            hostcard.spectra(d, hd, None, None, zh, d.get("z_cmb", None), d.get("ebv_sf11", None), templates, host_mode, zer)
        except Exception as e:
            d.ask("hostspec", "host spectrum", FAILED, f"{type(e).__name__}: {e}")
    else:
        d.ask("hostspec", "search", NOT_ASKED, "step switched off" if "hostspec" not in parts else "quick mode: no spectra are fetched")
    return d


def _list_signature(row, kw):
    """Record the effective inputs without persisting local configuration or credentials."""
    from . import _env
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
    return query._batch_signature((options, files, tns_ready(), NEARBY))


def _list_record(out, name, used):
    """Keep separate rows for duplicate names, case variants and filename sanitisation collisions."""
    stem = _safe(name)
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
        return js, old


def _resume_record(old, signature):
    if not signature or not isinstance(old, dict):
        return None
    try:
        if old["input"].get("list_key") == signature and not any(a["status"] == FAILED for a in old["asked"]):
            return flat(old)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass  # partial or obsolete output
    return None


def run_list(path, outdir, picture_too=False, **kw):
    """One JSON per row. Resume successful rows with unchanged inputs and options unless refresh=True.

    The summary covers only the current list in input order. The list_file column identifies each JSON even when
    several rows have the same name. A row's z and z_err take precedence over list-wide defaults.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows = table_rows(path)
    used, rows_out = set(), []
    done = 0
    for r in rows:
        js, old = _list_record(out, r["name"], used)
        png = js.with_suffix(".png")
        signature = _list_signature(r, kw)
        previous = None if kw.get("refresh") else _resume_record(old, signature)
        if previous is not None and (not picture_too or (old["input"].get("list_picture") and png.is_file())):
            rows_out.append(dict(previous, list_file=js.name))
            continue
        d = build(**{**kw, **r})
        d.input.update(list_name=r["name"], list_key=signature)
        if picture_too:
            try:
                picture(d, png)
                d.input["list_picture"] = True
            except ImportError:
                pass
        record = d.as_dict()
        tmp = js.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False))
        tmp.replace(js)
        rows_out.append(dict(flat(record), list_file=js.name))
        done += 1
        print(f"{r['name']}: " + " ".join(f"{s}={d.status(s)}" for s in STEPS), flush=True)
    tmp = out / f"summary.csv.tmp{os.getpid()}"
    summary = pd.DataFrame(rows_out) if rows_out else pd.DataFrame(columns=["input", "list_file"])
    summary.to_csv(tmp, index=False)
    tmp.replace(out / "summary.csv")
    return done, len(rows_out)


def table_rows(path):
    """Rows of a user table: name plus optional ra, dec (degrees), z and z_err; comma- or tab-separated with a 'name' header.
    Plain text: one name per line."""
    lines = [x for x in Path(path).read_text(errors="replace").splitlines() if x.strip() and not x.startswith("#")]
    sep = "\t" if lines and "\t" in lines[0] else ","
    if lines and "name" in [c.strip().lower() for c in lines[0].split(sep)]:
        t = pd.read_csv(path, sep=sep, comment="#", dtype=str, keep_default_na=False)
        t.columns = [c.strip().lower() for c in t.columns]
        rows = [{"name": str(r["name"]).strip(), **{k: _f(r[k]) for k in ("ra", "dec", "z", "z_err") if k in t and _f(r[k]) is not None}}
                for _, r in t.iterrows() if str(r["name"]).strip()]
        for r in rows:
            if ("ra" in r) != ("dec" in r):
                raise ValueError(f"{r['name']}: give both ra and dec")
        return rows
    return [{"name": x.strip()} for x in lines]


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
               type="类型", z="采用的红移", z_supernova_side="解析器给的红移", tns_hostname="TNS 记的宿主名", discovery_mjd="发现日期",
               ebv_sfd="E(B-V) SFD", ebv_sf11="E(B-V) SF11", z_cmb="CMB 红移", host_class="宿主可信度", host_name="宿主名", host_x_d25="几倍 D25 半径", host_ra="宿主赤经", host_dec="宿主赤纬",
               host_named_by="哪些来源指认", host_reasons="扣分理由", host_sep_arcsec="与宿主中心距离", host_sep_kpc="投影距离",
               host_d_dlr_catalogue="d_DLR（星表椭圆）", host_p_chance="偶然重合概率", host_runner_up="次选", host_zspec="宿主光谱红移",
               host_logm="恒星质量", host_logm_w1="W1 质量（核对）", host_p_logm_above_10="质量 > 10 的概率", host_model="宿主模型",
               host_re_kpc="半光半径", host_re_arcsec="半光半径（角）", host_q="轴比", sn_d_dlr="d_DLR", sn_r_kpc="超新星离中心", sn_light_inside="内侧光比例",
               sn_angle_major_deg="与长轴夹角", host_inclination_deg="倾角", v_esc_sn="超新星处逃逸速度", v_esc_re="半光半径处逃逸速度",
               ztf_name="ZTF 名", alerce_lc_class="ALeRCE 光变分类", lc_source="光变来源", lc_points="点数", salt_model="SALT 模型", salt_t0="SALT t0",
               salt_x1="x1", salt_c="c", salt_mB="mB", salt_x0="x0", salt_chi2_ndof="chi2 / 自由度", salt_cov_mB_x1_c="协方差 (mB, x1, c)",
               lc_coverage_pass="采样是否够", spectra_tns="TNS 光谱", spectra_wiserep="WISeREP 光谱", si6355_v="Si II 6355 速度", si6355_v_at_max="极大时 Si II 速度",
               spectra_measured="测过的光谱", hostspec_file="宿主光谱文件", hostspec_bpt="BPT 分类", hostspec_whan="WHAN 分类", hostspec_dn4000="Dn4000",
               hostspec_ew_halpha="Hα 等值宽度", hostspec_log_n2ha="log [N II]/Hα", hostspec_balmer_ebv="Balmer E(B-V)",
               hostspec_oh_pp04_o3n2="金属丰度 O3N2", hostspec_sn_light_in_fibre="光纤看到超新星处的比例", name_parsed="解析出的名字", name="名字",
               host_review_flags="待复核项目", host_nearby_spectra="附近未归属光谱",
               host_p_host="是宿主的概率", host_p_none="宿主太暗没被收录的概率", host_zspec_catalogue="汇编表里的红移", host_photometry="测光方式", host_bands="用到的波段",
               host_distance_mpc="距离", host_logm_rejected="恒星质量（不能用）", host_logm_grade="质量评级", host_logm_colour="颜色质量（核对）",
               host_log_sfr="恒星形成率", host_log_sfr_rejected="恒星形成率（不能用）", host_log_sfr_grade="恒星形成率评级", host_log_ssfr="比恒星形成率",
               host_p_passive="不形成恒星的概率", host_log_sfr_uvir="紫外+红外恒星形成率", host_log_sfr_halpha="Hα 恒星形成率（整个星系）",
               host_log_age_lw="恒星年龄（光加权）", host_log_age_lw_rejected="恒星年龄（不能用）", host_log_age_lw_grade="年龄评级",
               host_re_sersic_arcsec="半光半径（图像拟合）", host_size_source="大小来自", hostspec_list="公开光谱", hostspec_cubes="积分视场数据",
               hostspec_class="光谱分类", hostspec_hda="Hδ 吸收", hostspec_mgfe="[MgFe]'", hostspec_log_sfr_ha_ap="光纤内 Hα 恒星形成率",
               hostspec_oh_pp04_n2="金属丰度 N2", hostspec_oh_d16="金属丰度 D16", hostspec_lage_lw="光谱年龄（光加权）", hostspec_zh_lw="恒星金属丰度 [Z/H]",
               hostspec_sigma_star="恒星速度弥散", hostspec_fibre_light_fraction="光纤内的光占比", hostspec_oh_re="半光半径处金属丰度",
               hostspec_log_age_lw_fibre="中心年龄（光纤测光+谱指数）", hostspec_log_age_lw_fibre_rejected="中心年龄（不能用）", hostspec_log_age_lw_fibre_grade="中心年龄评级"),
    "en": dict(ra="RA", dec="Dec", pos_err_arcsec="position error", position_offsets_arcsec="offsets of other sources", iau_name="IAU name",
               other_names="other names", z="adopted redshift", z_supernova_side="redshifts from resolvers", tns_hostname="host named in TNS",
               discovery_mjd="discovery", ebv_sfd="E(B-V) SFD", ebv_sf11="E(B-V) SF11", z_cmb="CMB redshift", host_class="host class", host_name="host name", host_x_d25="in D25 radii",
               host_named_by="named by", host_reasons="points lost", host_sep_arcsec="SN to host centre", host_sep_kpc="projected distance",
               host_d_dlr_catalogue="d_DLR (catalogue)", host_p_chance="chance alignment", host_runner_up="runner-up", host_zspec="host spec-z",
               host_logm="stellar mass", host_logm_w1="W1 mass (check)", host_p_logm_above_10="P(log M > 10)", host_model="host model",
               host_re_kpc="half-light radius", host_re_arcsec="half-light radius", host_q="axis ratio", host_inclination_deg="inclination",
               sn_d_dlr="d_DLR", sn_r_kpc="SN radius", sn_light_inside="light inside SN", sn_angle_major_deg="angle to major axis",
               v_esc_sn="escape speed at SN", v_esc_re="escape speed at R_e", ztf_name="ZTF name", alerce_lc_class="ALeRCE class",
               lc_source="light curve from", lc_points="points", lc_coverage_pass="coverage enough", salt_model="SALT model",
               salt_chi2_ndof="chi2 / dof", salt_cov_mB_x1_c="cov (mB, x1, c)", spectra_tns="TNS spectra", spectra_wiserep="WISeREP spectra", si6355_v="Si II 6355 velocity",
               si6355_v_at_max="Si II at maximum", hostspec_file="spectrum file", hostspec_bpt="BPT class", hostspec_whan="WHAN class",
               hostspec_ew_halpha="EW(Halpha)", hostspec_log_n2ha="log [N II]/Ha", hostspec_balmer_ebv="Balmer E(B-V)",
               hostspec_oh_pp04_o3n2="12+log O/H (O3N2)", hostspec_sn_light_in_fibre="SN site in fibre", name_parsed="parsed name",
               host_review_flags="Review flags", host_nearby_spectra="Unassigned spectra nearby",
               host_p_host="P(this is the host)", host_p_none="P(host not catalogued)", host_zspec_catalogue="compilation redshift", host_photometry="photometry from",
               host_bands="bands fitted", host_distance_mpc="distance", host_logm_rejected="stellar mass (NOT usable)", host_logm_grade="mass grade",
               host_logm_colour="colour mass (check)", host_log_sfr="log SFR", host_log_sfr_rejected="log SFR (NOT usable)", host_log_sfr_grade="SFR grade",
               host_log_ssfr="log sSFR", host_p_passive="P(passive)", host_log_sfr_uvir="log SFR, UV + IR", host_log_sfr_halpha="log SFR, Halpha (whole galaxy)",
               host_log_age_lw="age (light-weighted)", host_log_age_lw_rejected="age (NOT usable)", host_log_age_lw_grade="age grade",
               host_re_sersic_arcsec="half-light radius (image fit)", host_size_source="size from", hostspec_list="public spectra", hostspec_cubes="IFU cubes",
               hostspec_class="spectral class", hostspec_dn4000="Dn4000", hostspec_hda="HdA", hostspec_mgfe="[MgFe]'", hostspec_log_sfr_ha_ap="log SFR in the aperture",
               hostspec_oh_pp04_n2="12+log O/H (N2)", hostspec_oh_d16="12+log O/H (D16)", hostspec_lage_lw="age from the spectrum", hostspec_zh_lw="[Z/H] of the stars",
               hostspec_sigma_star="stellar dispersion", hostspec_fibre_light_fraction="light inside the fibre", hostspec_oh_re="12+log O/H at R_e",
               hostspec_log_age_lw_fibre="age of the centre (fibre + indices)", hostspec_log_age_lw_fibre_rejected="age of the centre (NOT usable)",
               hostspec_log_age_lw_fibre_grade="centre age grade"),
}
ORDER = {"name": ("name", "iau_name", "name_parsed", "ra", "dec", "pos_err_arcsec", "position_offsets_arcsec", "type", "z", "z_supernova_side",
                  "other_names", "tns_hostname", "discovery_mjd"),
         "dust": ("ebv_sfd", "ebv_sf11", "z_cmb"),
         "host": ("#which", "host_class", "host_p_host", "host_p_none", "host_name", "host_ra", "host_dec", "host_named_by", "host_reasons", "host_sep_arcsec", "host_sep_kpc",
                  "host_review_flags", "host_nearby_spectra", "host_d_dlr_catalogue", "host_x_d25", "host_p_chance", "host_runner_up", "host_zspec", "host_zspec_catalogue",
                  "#phot", "host_photometry", "host_bands", "host_distance_mpc",
                  "#mass", "host_logm", "host_logm_rejected", "host_logm_grade", "host_p_logm_above_10", "host_logm_colour", "host_logm_w1",
                  "#sfr", "host_log_sfr", "host_log_sfr_rejected", "host_log_sfr_grade", "host_log_ssfr", "host_p_passive", "host_log_sfr_uvir", "host_log_sfr_halpha",
                  "#age", "host_log_age_lw", "host_log_age_lw_rejected", "host_log_age_lw_grade",
                  "#size", "host_model", "host_re_arcsec", "host_re_kpc", "host_re_sersic_arcsec", "host_size_source", "host_q", "host_inclination_deg",
                  "#site", "sn_d_dlr", "sn_r_kpc", "sn_light_inside", "sn_angle_major_deg", "v_esc_sn", "v_esc_re"),
         "lightcurve": ("ztf_name", "alerce_lc_class", "lc_source", "lc_points", "lc_coverage_pass", "salt_model", "salt_t0", "salt_x1", "salt_c",
                        "salt_mB", "salt_chi2_ndof", "salt_cov_mB_x1_c"),
         "spectra": ("spectra_tns", "spectra_wiserep", "si6355_v", "si6355_v_at_max"),
         "hostspec": ("#speclist", "hostspec_list", "hostspec_cubes", "hostspec_file",
                      "#specval", "hostspec_class", "hostspec_bpt", "hostspec_whan", "hostspec_ew_halpha", "hostspec_dn4000", "hostspec_hda", "hostspec_mgfe",
                      "hostspec_log_n2ha", "hostspec_balmer_ebv", "hostspec_log_sfr_ha_ap", "hostspec_oh_pp04_o3n2", "hostspec_oh_pp04_n2", "hostspec_oh_d16",
                      "hostspec_lage_lw", "hostspec_zh_lw", "hostspec_sigma_star", "hostspec_sn_light_in_fibre",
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
    if k == "salt_cov_mB_x1_c":
        return "[" + "; ".join(" ".join(f"{c:.3g}" for c in row) for row in x) + "]"
    if k == "hostspec_list":
        return f"{len(x)}: " + "; ".join(f"{r['survey']} {r['id']} ({r['sep']:g}\"" + (f", S/N {r['snr']:.3g}" if r.get("snr") is not None else "")
                                         + ("" if r.get("calibrated", True) else ", relative flux") + ")" for r in x[:8]) + (" ..." if len(x) > 8 else "")
    if k == "hostspec_cubes":
        return f"{len(x)}: " + "; ".join(f"{r['survey']} {r['id']}" + (f" ({r['size_mb']:.0f} MB)" if r.get("size_mb") is not None else "")
                                         + (" covers the SN" if r.get("covers_sn") else "") for r in x[:6]) + (" ..." if len(x) > 6 else "")
    if isinstance(x, list):
        return ", ".join(str(i) for i in x[:12]) + (" ..." if len(x) > 12 else "") if x else "-"
    if isinstance(x, dict):
        return ", ".join(f"{a} {b}" for a, b in x.items() if b is not None)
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
        keys = [k for k in ORDER[s] if k in V or k[0] == "#"] + sorted(k for k in V if k.startswith(("t_max_", "dm15_", "peak_mag_")) and s == "lightcurve")
        keys += sorted(k for k in V if k.startswith("hostspec_") and k not in ORDER["hostspec"] and s == "hostspec")       # other regions: _site, _whole, _off
        keys = [k for i, k in enumerate(keys) if k[0] != "#" or (i + 1 < len(keys) and keys[i + 1][0] != "#")]              # a sub-heading only above something
        for k in keys:
            if k[0] == "#":
                lines.append(f"  - {w.get('sub', {}).get(k[1:], k[1:])}")
                continue
            v = V[k]
            if k.endswith("_grade") and v["value"] == "ok":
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
def picture(d, path, size_arcsec=None):
    """Finding chart (SN cross, host circle, north up, east left), light curve with the SALT model, host spectrum and the
    best supernova spectrum, as far as each exists.  Needs matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = ax.ravel()
    ra, dec = d.get("ra"), d.get("dec")
    hra, hdec = d.get("host_ra", None), d.get("host_dec", None)
    sep = float(sky.separation(ra, dec, hra, hdec)) if hra is not None else 0.0
    size = size_arcsec or float(np.clip(4 * sep + 30, 40, 400))
    try:
        jpg = query.cutout(ra, dec, size, 256)
    except SourceDown:
        jpg = None
    if jpg:
        from PIL import Image
        ax[0].imshow(Image.open(io.BytesIO(jpg)), extent=(size / 2, -size / 2, -size / 2, size / 2))
        ax[0].plot(0, 0, "+", ms=16, mew=2, color="#ff3030")
        if hra is not None:
            dx, dy = sky.offsets(hra, hdec, ra, dec)
            ax[0].plot(dx, dy, "o", ms=18, mfc="none", mew=1.5, color="#30c0ff")
        ax[0].set_xlabel("east offset (arcsec)")
        ax[0].set_ylabel("north offset (arcsec)")
        ax[0].set_title(f"{d.get('name', '')}  host: {d.get('host_class', '-')}", fontsize=10)
    else:
        ax[0].text(0.5, 0.5, "no image (Legacy Surveys / SDSS)", ha="center", transform=ax[0].transAxes)
    t = d.extra.get("lc")
    col = {"ztfg": "#2a9d4b", "ztfr": "#d1495b", "ztfi": "#6a4c93", "atlasc": "#1f77b4", "atlaso": "#ff7f0e"}
    if t is not None and len(t):
        t0 = d.get("salt_t0", None) or float(t.mjd[t.flux.idxmax()])
        for b, x in t.groupby("band"):
            s = 10 ** (-0.4 * (x.zp.to_numpy(float) - 25))
            ax[1].errorbar(x.mjd - t0, x.flux / s, x.flux_err / s, fmt="o", ms=3, color=col.get(b), label=b)
        f = d.extra.get("salt") or {}
        if f.get("converged"):
            import sncosmo
            m, v = d.input.get("salt", "salt3").split(" ")[0], (d.input.get("salt", "").split(" ") + [None])[1] or None
            mod = sncosmo.Model(sncosmo.get_source(m, version=v), effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
            mod.set(z=d.get("z"), mwebv=d.get("ebv_sf11"), t0=f["t0"], x0=f["x0"], x1=f["x1"], c=f["c"])
            tt = np.linspace(f["t0"] - 15 * (1 + d.get("z")), f["t0"] + 45 * (1 + d.get("z")), 300)
            for b in t.band.unique():
                try:
                    ax[1].plot(tt - t0, mod.bandflux(b, tt, zp=25, zpsys="ab"), color=col.get(b), lw=1)
                except Exception:
                    pass
        lim = d.extra.get("limits")
        if lim is not None and len(lim) and {"mjd", "fid", "diffmaglim"} <= set(lim.columns):
            for fid, x in lim.groupby("fid"):
                ax[1].plot(x.mjd - t0, 10 ** (-0.4 * (x.diffmaglim.astype(float) - 25)), "v", ms=4, alpha=0.4, color=col.get(ZTF_BANDS.get(int(fid))))
        ax[1].set_xlim(-30, 90)
        ax[1].axhline(0, color="0.6", lw=0.5)
        ax[1].set_xlabel("observer days from t0")
        ax[1].set_ylabel("flux (zero point 25)")
        ax[1].legend(fontsize=8)
        ax[1].set_title(str(d.extra.get("lc_source", ""))[:60], fontsize=8)
    else:
        ax[1].text(0.5, 0.5, "no light curve", ha="center", transform=ax[1].transAxes)
    hs = d.extra.get("hostspec_plot")
    if hs:
        g, z, _ = hs
        w, f, iv = g.wave_vac.to_numpy(float) / (1 + z), g.flux.to_numpy(float), g.ivar.to_numpy(float)
        ax[2].plot(w, np.where(iv > 0, f, np.nan), lw=0.5, color="0.2")
        for l0 in (4862.7, 5008.2, 6564.6, 6585.3):
            ax[2].axvline(l0, color="#d1495b", lw=0.5, alpha=0.5)
        ax[2].set_xlabel("rest wavelength, vacuum (A)")
        ax[2].set_title(f"host spectrum {d.get('hostspec_file', '')}: {d.get('hostspec_class', '')}", fontsize=9)
    else:
        ax[2].text(0.5, 0.5, "no host spectrum fetched", ha="center", transform=ax[2].transAxes)
    sp = d.extra.get("sn_spectra")
    if sp:
        r, s = next(((r, s) for r, s in sp if r.get("v_si") is not None), sp[0])
        z = d.get("z")
        ax[3].plot(s.wave_obs / (1 + z), s.flux, lw=0.6, color="0.2")
        ax[3].axvline(6355.0, color="0.6", lw=0.5)
        if r.get("v_si") is not None:
            ax[3].axvline(6355.0 * np.sqrt((1 - r["v_si"] / 299792.458) / (1 + r["v_si"] / 299792.458)), color="#d1495b", lw=1)
        ax[3].set_xlabel("rest wavelength (A)")
        ax[3].set_title(f"{r['instrument']} MJD {r['mjd']:.0f} phase {r['phase']}: Si II {fmt(r.get('v_si'), r.get('v_si_err'), 'km/s', none_text='')}", fontsize=9)
    else:
        ax[3].text(0.5, 0.5, "no supernova spectrum downloaded", ha="center", transform=ax[3].transAxes)
    for a in ax:
        if not a.has_data() and not a.images:
            a.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path

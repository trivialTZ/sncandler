"""Cached, polite clients for public catalogues.  Every function takes a position and returns a DataFrame.

Why a layer of our own: archives fail in ways that look like answers.  NOIRLab returns HTTP 200 with an error
document when its pool is full; VizieR serves a web page when it is down; MAST refuses POST.  So every reply is
checked before it is believed, only checked replies are cached, and an archive that fails raises SourceDown.
An empty table therefore always means "asked, and nothing is there", never "could not ask".

These calls send the position to a public archive.  For unpublished targets use tables on disk instead.

Cache: $SNCANDLER_CACHE (or legacy $SNIAKIT_CACHE), default ~/.cache/sncandler.  Delete a file there to ask again.  Politeness holds across processes: a lock
file per archive in the cache keeps MIN_GAP between calls and at most AT_ONCE calls in flight, whatever the number of workers.

Hosts: find_host(ra, dec, z) = gather() (every table, once) + decide_tables() (the decision, offline).  gather(z_also=...) fetches
for several trial redshifts at once and decide_tables cuts the tables to each one's radii, so trying another redshift costs nothing.
find_hosts(table, out) runs a list, resumably, and asks again for rows whose archives were down.
VizieR tries the available mirrors in turn. NOIRLab's TAP pool can fill when more than three calls are in flight.
"""
from __future__ import annotations

import csv
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass

import numpy as np
import pandas as pd

from . import __version__, _astrometry, _ps1, sky
from ._arrays import check_float_ids
from ._redshifts import (DESI_DELTACHI2_MIN, GLADE_ZMIN, SOUTHERN_FIELDS, Z_MAX, Z_MIN, glade_spectroscopic, host_spec_mask,
                         mrs_error, mrs_origin, mrs_spectrum, ned_spectroscopic, positive_flag, southern_quality, spectrum_columns)

MIN_GAP = {"default": 0.5, "www.legacysurvey.org": 1.0, "datalab.noirlab.edu": 1.0}     # seconds between calls to one host
AT_ONCE = {"default": 4, "datalab.noirlab.edu": 3}     # calls in flight to one host from all processes (NOIRLab's pool fills up)
_last: dict = {}
_down: dict = {}                 # host: (failures in a row, time of the last one)
_LOCAL = threading.local()       # cache_only: first_that_works' first pass
DOWN_AFTER, DOWN_FOR = 3, 300.0   # a dead archive must not stall a long list, but one hiccup must not silence it either
AGENT = f"sncandler/{__version__} (research script)"


class SourceDown(RuntimeError):
    """The archive did not give a usable answer.  This is not the same as 'no source there'."""


class _InterruptedTable(SourceDown):
    """The server started a valid table and failed while streaming its rows."""


@contextmanager
def _refreshing(refresh):
    """Bypass cached catalogue replies within a lookup, including nested mirror calls."""
    previous = getattr(_LOCAL, "refresh", False)
    _LOCAL.refresh = previous or refresh
    try:
        yield
    finally:
        _LOCAL.refresh = previous


def _tls():
    """Verified TLS.  Some Python builds ship without root certificates; use certifi's or the system's, never switch checking off."""
    c = ssl.create_default_context()
    files = ["/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"]
    try:
        import certifi
        files.insert(0, certifi.where())
    except ImportError:
        pass
    for f in files:
        if os.path.exists(f):
            c.load_verify_locations(f)
    return c


def read_body(r, limit):
    """Up to `limit` bytes of an open HTTP reply.  Python's read(n) returns a reply that broke off half-way as if it were
    whole; here that is an IncompleteRead, as read() without a limit makes it."""
    b = r.read(limit)
    if len(b) < limit and getattr(r, "length", None):
        raise http.client.IncompleteRead(b, r.length)
    return b


def _read(url, timeout):
    """Bytes of a URL.  Where Python's root list is too old for a new certificate, the system curl asks instead: it checks
    the certificate against the operating system's own trust store.  Checking is never switched off."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(req, timeout=timeout, context=_tls()) as r:
            return r.read()
    except urllib.error.URLError as e:
        if "CERTIFICATE" not in str(e) or not shutil.which("curl"):
            raise
    p = subprocess.run(["curl", "-sSL", "--fail", "--max-time", str(int(timeout)), "-A", AGENT, "--url", url], capture_output=True)
    if p.returncode:
        raise ConnectionError("curl: " + p.stderr.decode("utf-8", "replace").strip()[:200])
    return p.stdout


def cache_dir():
    from . import _user_dir
    d = _user_dir("CACHE", ".cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _turn(host):
    """Wait until MIN_GAP seconds have passed since the last call to this host from any process sharing the cache folder, so
    parallel workers do not multiply the load on an archive.  Without file locks (Windows) the gap holds per process only."""
    gap = MIN_GAP.get(host, MIN_GAP["default"])
    try:
        import fcntl
        p = cache_dir() / host / ".last_call"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            try:
                last = float(f.read().strip() or 0.0)
            except ValueError:
                last = 0.0
            wait = gap - (time.time() - max(last, _last.get(host, 0.0)))
            if wait > 0:
                time.sleep(min(wait, gap))
            _last[host] = time.time()
            f.seek(0)
            f.truncate()
            f.write(f"{_last[host]:.3f}")
            f.flush()
    except (ImportError, OSError):
        wait = gap - (time.time() - _last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.time()


_next: dict = {}                 # shared_wait without file locks


def shared_wait(host, gap=1.0):
    """Wait until the time that shared_until set for this host, in any process sharing the cache folder, then claim the next `gap` seconds.
    For services that tell how long to wait (TNS).  The lock is held while waiting, so parallel workers queue up one behind the other."""
    _shared_clock(host, lambda t: (time.sleep(max(t - time.time(), 0.0)), time.time() + gap)[1])


def shared_until(host, t):
    """Nobody calls this host before the time t (seconds, time.time())."""
    _shared_clock(host, lambda old: max(old, t))


def _shared_clock(host, change):
    try:
        import fcntl
        p = cache_dir() / host / ".next_call"
        p.parent.mkdir(parents=True, exist_ok=True)
        f = open(p, "a+")
    except (ImportError, OSError):
        _next[host] = change(_next.get(host, 0.0))
        return
    with f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        try:
            t = float(f.read().strip() or 0.0)
        except ValueError:
            t = 0.0
        t = change(t if t < time.time() + 3600 else 0.0)             # a clock that jumped must not stop everybody
        f.seek(0)
        f.truncate()
        f.write(f"{t:.3f}")
        f.flush()


class _Slot:
    """Hold one of AT_ONCE[host] lock files in the cache folder while a call is in flight (no limit without file locks)."""

    def __init__(self, host):
        self.host, self.f = host, None

    def __enter__(self):
        try:
            import fcntl
        except ImportError:
            return self
        d = cache_dir() / self.host
        d.mkdir(parents=True, exist_ok=True)
        n = AT_ONCE.get(self.host, AT_ONCE["default"])
        t0 = time.time()
        while time.time() - t0 < 600:
            for k in range(n):
                f = open(d / f".slot{k}", "a+")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    f.close()
                    continue
                self.f = f
                return self
            time.sleep(0.2)
        return self

    def __exit__(self, *a):
        if self.f is not None:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()


def fetch(url, params=None, check=None, timeout=25, tries=2, refresh=False, suffix="txt"):
    """GET with a disk cache.  check(bytes) returns an error text, or '' if the reply is sound.  A cached reply that fails the
    check (stored under an older, laxer check) is asked again."""
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    key = hashlib.sha1(full.encode()).hexdigest()
    host = urllib.parse.urlsplit(full).netloc
    path = cache_dir() / host / f"{key}.{suffix}"
    if path.exists() and not (refresh or getattr(_LOCAL, "refresh", False)):
        body = path.read_bytes()
        if not check or not check(body):
            return body
    if getattr(_LOCAL, "cache_only", False):
        raise SourceDown(f"{host}: not in the cache")
    n_bad, t_bad = _down.get(host, (0, 0.0))
    if n_bad >= DOWN_AFTER and time.time() - t_bad < DOWN_FOR:
        raise SourceDown(f"{host}: failed {n_bad} times in a row, not asked again for {DOWN_FOR:.0f} s")
    err, ours = "", False            # ours: the fault is in the request or this machine, so the archive is not marked down
    for k in range(tries):
        try:
            with _Slot(host):
                _turn(host)
                body = _read(full, timeout)
            err = check(body) if check else ""
            if not err:
                _down.pop(host, None)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f"{path.name}.tmp{os.getpid()}.{threading.get_ident()}")
                try:
                    tmp.write_bytes(body)
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
                with open(path.parent / "INDEX.jsonl", "a") as f:
                    f.write(json.dumps({"file": path.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "url": full}) + "\n")
                return body
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:   # HTTPException: cut off half-way
            if isinstance(e, urllib.error.HTTPError):
                e.close()
            err = f"{type(e).__name__}: {e}"
            ours = (isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429) or "CERTIFICATE" in str(e)
            if ours or "timed out" in str(e).lower():       # asking a stalled service again at once only doubles the wait
                break
        time.sleep(1.5 * (k + 1))
    if not ours:
        _down[host] = (n_bad + 1, time.time())
    raise SourceDown(f"{host}: {err[:200]}")


def _mast_rows(service, params, columns, identity, *, timeout=25, pagesize=2000, distinct_records=False):
    """Read complete MAST JSON pages, including when a cached page is truncated.

    https://mast.stsci.edu/api/v0/md_result_formats.html
    """
    required = set(columns) | {identity}
    rows, ids = [], set()
    page, count, pages, size = 1, None, 1, None

    def row_key(row):
        # A single product can occur under several group descriptions.
        if service == "Mast.Galex.Catalog" and identity == "objID":
            return str(int(row[identity]))
        return json.dumps(row, sort_keys=True) if distinct_records else str(row[identity]).strip()

    def validate(data):
        if data["status"] != "COMPLETE":
            return "MAST query is incomplete"
        fields = [f["name"] for f in data["fields"]]
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            return "missing or ambiguous MAST columns"
        p = data["paging"]
        if not all(type(p[k]) is int and p[k] >= 0 for k in ("page", "pageSize", "pagesFiltered", "rows", "rowsFiltered", "rowsTotal")):
            return "invalid MAST page metadata"
        n, each = p["rowsFiltered"], p["pageSize"]
        batch = data["data"]
        if not isinstance(batch, list) or len(batch) != p["rows"] or n > p["rowsTotal"]:
            return "inconsistent MAST row count"
        if not n and page == 1 and p["page"] in (0, 1) and p["pagesFiltered"] in (0, 1) and not batch:
            return ""
        if not n or not each or p["page"] != page or p["pagesFiltered"] != (n + each - 1) // each:
            return "inconsistent MAST pagination"
        if count is not None and (n != count or each != size):
            return "MAST result changed between pages"
        if len(batch) != min(each, n - (page - 1) * each):
            return "truncated MAST page"
        current = set()
        for row in batch:
            if not isinstance(row, dict) or not required.issubset(row):
                return "incomplete MAST record"
            key = row[identity]
            if type(key) not in (str, int) or not str(key).strip():
                return "missing or inexact MAST identifier"
            if service == "Mast.Galex.Catalog" and identity == "objID":
                value = str(key).strip()
                if not re.fullmatch("[0-9]{1,20}", value) or not 0 < int(value) < 2**64:
                    return "invalid GALEX object identifier"
            key = row_key(row)
            if key in current or key in ids:
                return "duplicate MAST identifier"
            current.add(key)
        return ""

    def check(body):
        try:
            return validate(json.loads(body))
        except (KeyError, TypeError, ValueError, AttributeError):
            return "malformed MAST JSON response"

    while page <= pages:
        request = dict(service=service, params=params, format="json", pagesize=pagesize, page=page)
        raw = fetch("https://mast.stsci.edu/api/v0/invoke", {"request": json.dumps(request)}, check, timeout=timeout, suffix="json")
        data = json.loads(raw)
        info = data["paging"]
        pages, count, size = info["pagesFiltered"], info["rowsFiltered"], info["pageSize"]
        rows.extend(data["data"])
        ids.update(row_key(r) for r in data["data"])
        page += 1
    return rows


def _csv_check(first, *others):
    """Validate the whole response before trusting or caching any rows, including a header-only result."""
    def f(b):
        # A TAP job can start streaming CSV, then append an XML error after thousands of good rows.
        if b"<" in b and re.search(br"(?i)<(?:\?xml\b|html\b|!doctype\s+html\b|(?:[\w.-]+:)?(?:votable\b|info\b[^>]*query_status))", b):
            return "error page instead of a table: " + " ".join(b[-240:].decode("utf-8", "replace").split())[-160:]
        if b"\0" in b:
            return "zero byte in a CSV reply"
        try:
            with io.TextIOWrapper(io.BytesIO(b), encoding="utf-8-sig", newline="") as text:
                rows = csv.reader(text, strict=True)
                header = next((row for row in rows if row and (len(row) > 1 or row[0].strip())), [])
                names = {c.strip().lower() for c in header}
                for c in (first, *others):
                    if c.lower() not in names:
                        return f"column {c} not in the reply: {b[:120]!r}"
                for row in rows:
                    if len(row) != len(header) and row and (len(row) != 1 or row[0].strip()):
                        return f"wrong number of CSV fields at line {rows.line_num}"
        except (csv.Error, UnicodeDecodeError) as e:
            return f"invalid CSV reply: {e}"
        return ""
    return f


def _skyserver_check(first, *others):
    """Require one complete SkyServer CSV table following its #Table label."""
    valid = _csv_check(first, *others)

    def check(raw):
        if not raw.startswith(b"#Table"):
            return "not a table: " + raw[:100].decode("utf-8", "replace")
        return valid(raw.partition(b"\n")[2])
    return check


def patient(url, params, check, suffix="json", timeout=60, waits=(20, 60, 120)):
    """fetch, but an archive that answers 'too many requests' (HTTP 429; the Legacy Surveys viewer does this to parallel clients) is
    waited for and asked again (20, 60, 120 s) instead of being reported down at once.  Other failures raise SourceDown."""
    host = urllib.parse.urlsplit(url).netloc
    for k, w in enumerate((0,) + tuple(waits)):
        if w:
            time.sleep(w)
            _down.pop(host, None)                  # the throttle is not an outage
        try:
            return fetch(url, params, check, suffix=suffix, timeout=timeout)
        except SourceDown as e:
            if "429" not in str(e) and "not asked again" not in str(e) or k == len(waits):
                raise


def first_that_works(*calls):
    """Try equivalent sources in order; raise SourceDown only if all of them fail.  A reply already in the cache from any of them is
    used before any archive is asked, so changing the order never asks again what an earlier run answered."""
    prev = getattr(_LOCAL, "cache_only", False)
    _LOCAL.cache_only = True
    try:
        for c in calls:
            try:
                return c()
            except SourceDown:
                pass
    finally:
        _LOCAL.cache_only = prev
    errs = []
    for c in calls:
        try:
            return c()
        except SourceDown as e:
            errs.append(str(e))
    raise SourceDown(" | ".join(errs))


def _ra(ra, digits=6):
    """Right ascension as text in [0, 360).  Pan-STARRS answers an empty table to ra = -0.002, as if nothing were there."""
    return f"{float(f'{ra:.{digits}f}') % 360:.{digits}f}"


def _cone(t, ra, dec, radius):
    if not len(t):
        return t.assign(sep=pd.Series(dtype=float))
    t = t.assign(sep=sky.separation(ra, dec, t["ra"].to_numpy(float), t["dec"].to_numpy(float)))
    return t[t.sep <= radius].sort_values("sep").reset_index(drop=True)


def _box(ra, dec, radius):
    """(ra_lo, ra_hi, dec_lo, dec_hi) in degrees around a circle.  The RA limits may lie below 0 or above 360 (see _where); they
    span 360 when the circle holds a pole."""
    ra, h, c = ra % 360, radius / 3600.0, np.cos(np.radians(dec))
    if abs(dec) + h >= 90:
        w = 180.0
    elif h / c < 5:                     # do not refine: these limits are part of the names of cached replies
        w = h / c
    else:                               # near a pole the circle is wider in RA than h / cos(dec)
        w = np.degrees(np.arcsin(np.sin(np.radians(h)) / c))
    return ra - w, ra + w, dec - h, dec + h


def _where(ra, dec, radius, cols=("ra", "dec")):
    """_box as an SQL condition on two columns.  Across RA 0h the box is two ranges: BETWEEN alone loses everything on the other side."""
    a, b, c, d = _box(ra, dec, radius)
    x, lim = cols[0], f"{cols[1]} BETWEEN {c:.6f} AND {d:.6f}"
    if b - a >= 360:
        return lim
    if a < 0 or b > 360:
        return f"({x} >= {a % 360:.6f} OR {x} <= {b % 360:.6f}) AND {lim}"
    return f"{x} BETWEEN {a:.6f} AND {b:.6f} AND {lim}"


# ------------------------------------------------------------------ generic services
def tap(service, adql, must_have, *, id_columns=(), recover_partial=False, **kw):
    """Read TAP CSV. Name exact identifier columns to preserve their digits even next to empty cells."""
    url = {"noirlab": "https://datalab.noirlab.edu/tap/sync", "ned": "https://ned.ipac.caltech.edu/tap/sync",
           "simbad": "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"}.get(service, service)
    columns = (must_have,) if isinstance(must_have, str) else tuple(must_have)
    valid = _csv_check(*columns)

    def check(body):
        issue = valid(body)
        if issue and recover_partial and b"\n" in body and not valid(body.partition(b"\n")[0]):
            # Let the caller request smaller tables. The malformed bytes must never be cached.
            raise _InterruptedTable(f"{service}: interrupted TAP reply")
        return issue

    b = fetch(url, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, check, suffix="csv", **kw)
    dtype = {}
    if id_columns:
        ids = {k.lower() for k in id_columns}
        header = pd.read_csv(io.BytesIO(b), nrows=0).columns
        dtype = {k: "string" for k in header if k.strip().lower() in ids}
    t = pd.read_csv(io.BytesIO(b), low_memory=False, dtype=dtype)
    expected = {c.lower(): c for c in columns}
    return t.rename(columns=lambda c: expected.get(c.strip().lower(), c))


VIZIER = ("https://vizier.idia.ac.za", "https://vizier.cfa.harvard.edu", "https://vizier.cds.unistra.fr", "https://vizier.nao.ac.jp")
_VIZIER_COORDS = {"_RAJ2000": "ra", "_RAJ": "ra", "_DEJ2000": "dec", "_DEJ": "dec"}


def _vizier_check(b):
    """Reject malformed ASU TSV before caching. A real empty cone can have column metadata only."""
    if not b.startswith(b"#") or b"VizieR" not in b[:3000]:
        return "not a VizieR table: " + " ".join(b[:180].decode("utf-8", "replace").split())[:120]
    if b.count(b"\n#Table") != 1:
        return "expected one VizieR table block"
    status = br"(?im)^#INFO[ \t]+(?:error[ \t]*=|query_status[ \t]*=[ \t]*(?:error|overflow))"
    if b"\n#ERROR" in b or b"not currently reachable" in b or re.search(status, b):
        return "VizieR reported a server-side failure"
    data = [x for x in b.splitlines() if x and not x.startswith(b"#") and x.strip()]
    if not data:
        cols = re.findall(br"(?m)^#Column[ \t]+(\S+)", b)
        coords = {_VIZIER_COORDS.get(k.decode("ascii", "ignore")) for k in cols}
        return "" if {"ra", "dec"} <= coords else "VizieR sent an incomplete empty table"
    names = [_VIZIER_COORDS.get(k, k) for k in data[0].decode("utf-8", "replace").split("\t")]
    if len(names) != len(set(names)) or not {"ra", "dec"} <= set(names):
        return "VizieR table lacks unique sky coordinates"
    if len(data) < 3 or not all(re.fullmatch(b"-+", x) for x in data[2].split(b"\t")):
        return "incomplete VizieR table header"
    if any(x.count(b"\t") != len(names) - 1 for x in data[1:]):
        return "VizieR row has the wrong number of fields"
    i, j = names.index("ra"), names.index("dec")
    units = data[1].split(b"\t")
    if units[i].strip() != b"deg" or units[j].strip() != b"deg":
        return "expected sky coordinates in degrees"
    for row in data[3:]:
        fields = row.split(b"\t", max(i, j) + 1)
        try:
            if not (0 <= float(fields[i]) <= 360 and -90 <= float(fields[j]) <= 90):
                raise ValueError
        except ValueError:
            return "invalid VizieR sky coordinates"
    return ""


def vizier(table, ra, dec, radius, columns=("*",), row_limit=2000, where=(), *, id_columns=()):
    """Cone search of one VizieR table, trying the mirrors in turn.  Values come back as numbers where they parse.

    where: column constraints in VizieR's syntax, e.g. (("f_dL", ">1"),).
    Ask one table per call. A combined -source list can silently drop a table.
    Set id_columns to a sequence of field names for exact text, including leading zeros and missing IDs.
    A cached answer from any mirror takes priority unless refreshing.
    """
    q = [("-source", table), ("-c", f"{_ra(ra)} {dec:+.6f}"), ("-c.rs", f"{radius:g}"), ("-out.max", str(row_limit)), ("-out.add", "_RAJ,_DEJ")]
    q += [("-out", c) for c in columns] + list(where)

    b = first_that_works(*[lambda m=m: fetch(m + "/viz-bin/asu-tsv", q, _vizier_check, suffix="tsv", tries=2) for m in VIZIER])
    lines = [x for x in b.decode("utf-8", "replace").splitlines() if x.strip() and not x.startswith("#")]
    if len(lines) < 4:
        return pd.DataFrame()
    names = lines[0].split("\t")
    rows = [r.split("\t") for r in lines[3:]]
    t = pd.DataFrame([[v.strip() for v in r] for r in rows], columns=names)
    ids = {id_columns} if isinstance(id_columns, str) else set(id_columns)
    for c in t:
        if c in ids:
            t[c] = t[c].astype("string").replace("", pd.NA)
            continue
        v = pd.to_numeric(t[c], errors="coerce")
        if v.notna().sum() == (t[c] != "").sum():
            t[c] = v
    if len(t) >= row_limit:
        warnings.warn(f"{table}: row limit {row_limit} reached, the list is cut")
    return t.rename(columns=_VIZIER_COORDS)


# ------------------------------------------------------------------ images-based catalogues
TRACTOR = ("release brickid brickname objid ls_id_dr11 brick_primary type ra dec ref_cat ref_id ebv maskbits fracflux_g fracflux_r fracflux_z fracflux_w1 fracflux_w2 "
           "flux_g flux_r flux_i flux_z flux_w1 flux_w2 flux_ivar_g flux_ivar_r flux_ivar_i flux_ivar_z flux_ivar_w1 flux_ivar_w2 "
           "nobs_g nobs_r nobs_i nobs_z nobs_w1 nobs_w2 mw_transmission_g mw_transmission_r mw_transmission_i mw_transmission_z "
           "mw_transmission_w1 mw_transmission_w2 shape_r shape_e1 shape_e2 sersic psfsize_r psfdepth_r galdepth_r "
           "pmra pmdec parallax pmra_ivar pmdec_ivar parallax_ivar gaia_phot_g_mean_mag").split()


def fits_table(b, columns=None):
    """FITS table bytes to DataFrame in native byte order (big-endian columns break pandas silently or loudly)."""
    from astropy.io import fits
    with fits.open(io.BytesIO(b), memmap=False) as h:
        d = h[1].data
        out = {}
        for c in d.names:
            if columns is not None and c not in columns:
                continue
            a = np.asarray(d[c])
            if a.ndim == 1:
                out[c] = np.char.strip(a.astype(str)) if a.dtype.kind in "SU" else a.astype(a.dtype.newbyteorder("="))
    return pd.DataFrame(out)


def _tractor_frame(rows):
    """Scalar columns from a local DataFrame, Astropy Table or structured array in native byte order."""
    if rows is None:
        raise ValueError("tractor rows are unavailable. Supply a table, possibly empty")
    if isinstance(rows, pd.DataFrame):
        t = rows.copy(deep=False)
    elif hasattr(rows, "colnames") or getattr(getattr(rows, "dtype", None), "names", None):
        cols = {}
        for k in (rows.colnames if hasattr(rows, "colnames") else rows.dtype.names):
            col = rows[k]
            if col.ndim != 1:
                continue
            v = np.asarray(col)
            v = v.astype(v.dtype.newbyteorder("="), copy=False)
            mask = np.ma.getmaskarray(col)
            if mask.any():
                # Some Table.to_pandas versions route even unmasked IDs through doubles
                # if another row in the same integer column is masked.
                if v.dtype.kind in "iu":
                    v = pd.array(v, dtype="UInt64" if v.dtype.kind == "u" else "Int64", copy=True)
                    v[mask] = pd.NA
                else:
                    v = v.astype(object if v.dtype.kind in "OSU" else float)
                    v[mask] = np.nan
            cols[k] = v
        t = pd.DataFrame(cols)
    else:
        raise TypeError("give Tractor rows as a DataFrame, Astropy Table or structured array")
    t.columns = [str(k).lower() for k in t]
    if t.columns.has_duplicates:
        raise ValueError("duplicate Tractor columns after converting names to lower case")
    for k in t:
        dt = t[k].dtype
        if isinstance(dt, np.dtype) and not dt.isnative:
            t[k] = t[k].to_numpy().astype(dt.newbyteorder("="))
    for k in ("type", "ref_cat", "brickname", "survey", "brick_primary"):
        if k in t and not pd.api.types.is_numeric_dtype(t[k]):
            t[k] = t[k].map(lambda x: (x.decode("ascii") if isinstance(x, bytes) else str(x)).strip() if pd.notna(x) else "")
    return t


def tractor_rows(ra, dec, rows, radius=60.0):
    """A Legacy Surveys cone from local rows. No network access. The radius and sep are in arcsec.

    Supply one imaging layer per field (DataFrame, Astropy Table or structured array). Recompute separations even
    when the rows were gathered about a different position. Retain primary rows including DUP, as legacy_surveys
    does. Only use a catalogue representing a single solution for each galaxy. Never combine releases as votes.
    """
    from . import hosts
    ra, dec = hosts._position(ra, dec)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("give a finite positive search radius")
    t = _tractor_frame(rows)
    if t.empty:
        return t.assign(sep=pd.Series(dtype=float))
    missing = {"ra", "dec", "type"} - set(t.columns)
    if missing:
        raise ValueError(f"missing Tractor columns {sorted(missing)}")
    if "brick_primary" in t:
        t = t[positive_flag(t.brick_primary)]
    t = _cone(t[hosts._valid_positions(t)], ra, dec, radius)
    if not len(t):
        return t
    ids = hosts._tractor_ids(t) if {"release", "brickid", "objid"} <= set(t) else None
    for name in ("ls_id_dr11", "ls_id"):
        if name in t:
            values = hosts._source_ids(t[name])
            if ids is None:
                ids = values
            else:
                known = ~pd.isna(values) & ~pd.isna(ids)
                if np.any(values[known] != ids[known]):
                    raise ValueError(f"{name} disagrees with the other Legacy Surveys identifiers")
                absent = ids.isna()
                ids[absent] = values[absent]
    if ids is not None:
        t["ls_id"] = ids
    for k in ("flux_r", "shape_r", "shape_e1", "shape_e2"):
        if k not in t:
            t[k] = np.nan
    return t


def legacy_surveys(ra, dec, radius=60.0, layers=("ls-dr10", "ls-dr9-south", "ls-dr9-north"), photo_z=False, *, all_columns=False):
    """Tractor sources (nanomaggies, not dereddened).  Adds ls_id, sep, layer.  Empty where the survey has no coverage.

    all_columns=True keeps every scalar column, including W3, W4 and model diagnostics.
    The viewer's ls-dr10 layer also holds the DR9 north. Supply a single layer or an ordered list of alternatives.
    Try the next reduction only after a failure, including when it already has a cached reply.
    photo_z=True also joins the photo-z median, 68 and 95 percent intervals and reference z_spec from NOIRLab for the nearest 80. If that service fails the sources
    are still returned, without them, and attrs['down'] says so.
    """
    a, b, c, d = _box(ra, dec, radius)

    def ok(x):      # "No catalog sources" is an answer, not a failure
        return "" if x[:6] == b"SIMPLE" or x[:18] == b"No catalog sources" else "not a FITS table: " + x[:100].decode("utf-8", "replace")

    def ask(lay):
        return lay, fetch(f"https://www.legacysurvey.org/viewer/{lay}/cat.fits",
                          {"ralo": f"{a:.6f}", "rahi": f"{b:.6f}", "declo": f"{c:.6f}", "dechi": f"{d:.6f}"}, ok, suffix="fits")
    # Different reductions are not equivalent mirrors. A cached DR9 reply must not replace DR10.
    errors = []
    for layer in (layers,) if isinstance(layers, str) else layers:
        try:
            lay, raw = ask(layer)
            break
        except SourceDown as e:
            errors.append(str(e))
    else:
        if errors:
            raise SourceDown(" | ".join(errors))
        raise ValueError("layers needs a Legacy Surveys viewer layer")
    out = fits_table(raw, None if all_columns else set(TRACTOR)) if raw[:6] == b"SIMPLE" else pd.DataFrame()
    if len(out):
        out = _cone(out[positive_flag(out.brick_primary)] if "brick_primary" in out else out, ra, dec, radius)
    if len(out):
        from . import hosts
        out["ls_id"] = hosts._tractor_ids(out)
        out["layer"] = lay
    if photo_z and len(out):
        out = _legacy_photo_z(out)
    out.attrs["layer"] = lay
    return out


def _legacy_layer(ls_layer, ls_id=None):
    """Select a viewer layer for a host, including its later photometry. DR10 includes DR9 north."""
    choices = ("ls-dr9-south", "ls-dr9-north", "ls-dr10", "ls-dr11")
    if ls_layer is not None and ls_layer not in choices:
        raise ValueError(f"ls_layer must be one of {choices} or None")
    if ls_id is None:
        return ls_layer
    from .hostsed import _exact_ls_id
    key = _exact_ls_id(ls_id)
    r = key >> 40
    if 11000 <= key >> 42 < 12000:
        required = "ls-dr11"
    elif 10000 <= r < 11000:
        required = "ls-dr10"
    elif 9000 <= r < 10000:
        required = "ls-dr9-north" if r in sky.LS_NORTH_RELEASES else "ls-dr9-south"
    else:
        return ls_layer  # unknown provenance, still require an exact positional and ID match
    if ls_layer is not None and ls_layer != required and (ls_layer, required) != ("ls-dr10", "ls-dr9-north"):
        raise ValueError(f"ls_layer conflicts with the profile ID from {required}")
    return ls_layer or required


def _legacy_field(ra, dec, radius, ls_layer=None, **kw):
    """Keep each additional cutout on the same reduction. A mismatched reply is an archive error."""
    if ls_layer is None:
        return legacy_surveys(ra, dec, radius, **kw)
    t = legacy_surveys(ra, dec, radius, layers=(_legacy_layer(ls_layer),), **kw)
    if len(t) and "release" in t:
        release = pd.to_numeric(t.release, errors="coerce")
        dr = release // 1000
        north = release.isin(sky.LS_NORTH_RELEASES)
        allowed = {"ls-dr9-north": (dr == 9) & north, "ls-dr9-south": (dr == 9) & ~north,
                   "ls-dr10": (dr == 10) | ((dr == 9) & north), "ls-dr11": dr == 11}
        if not allowed[ls_layer].fillna(False).all():
            raise SourceDown(f"wrong Legacy Surveys release for {ls_layer}")
    return t


def _legacy_photo_z(out):
    """Join the nearest 80 positions by exact ID in the release that measured each one."""
    from . import hosts
    top = out.iloc[:80]
    release = np.clip(top.release.to_numpy(np.int64) // 1000, 9, 11)
    tables, down = [], []
    for dr in np.unique(release):
        key = "ls_id_dr11" if dr == 11 else "ls_id"
        ids = ",".join(str(int(x)) for x in top.ls_id[release == dr])
        parts = ["release", "brickid", "objid"]
        cols = (key, *parts, "z_phot_l95", "z_phot_l68", "z_phot_median", "z_phot_u68", "z_phot_u95", "z_spec", "survey")
        try:
            p = tap("noirlab", f"SELECT {', '.join(cols)} FROM ls_dr{dr}.photo_z WHERE {key} IN ({ids})", cols, id_columns=(key,), timeout=45)
            p = p.rename(columns={key: "ls_id"})
            p["ls_id"] = hosts._source_ids(p["ls_id"])
            if p.ls_id.isna().any() or p.ls_id.duplicated().any() or not p.ls_id.isin(top.ls_id[release == dr]).all():
                raise SourceDown("ambiguous or unrequested Legacy Surveys ID")
            if not set(parts) <= set(p) or not np.array_equal(hosts._tractor_ids(p), p.ls_id.to_numpy(np.int64)):
                raise SourceDown("Legacy Surveys ID disagrees with the returned release, brickid or objid")
            tables.append(p.drop(columns=parts))
        except (SourceDown, ValueError) as e:
            warnings.warn(f"no photo-z for DR{dr}: {e}")
            down.append(f"photo-z: DR{dr}: {e}")
    if tables:
        out = out.merge(pd.concat(tables, ignore_index=True), on="ls_id", how="left", validate="many_to_one")
    if down:
        out.attrs["down"] = down
    return out


PS1_PAGES = (5000, 50000)        # rows asked for: the second only if the first page is full (120" on NGC 5584 hold 6841)


def panstarrs(ra, dec, radius=60.0):
    """PS1 DR2 stack sources with r Kron photometry. KronRad in arcsec, magnitudes AB before extinction correction.
    ps1_conflict marks inconsistent primary rows, ps1_truncated an incomplete cone. Use candidates_from_ps1 for voting."""
    t = _ps1_stack(ra, dec, radius)
    return t[t.KronMag.notna()].reset_index(drop=True) if len(t) else t


def _ps1_stack(ra, dec, radius):
    """MAST cuts at the page size, in arbitrary order. Retry with a larger page before filtering rows."""
    cut = False
    required = ("objID", "raStack", "decStack", "primaryDetection", "rKronMag", "rKronRad", "rPSFMag")
    valid = _csv_check(*required)
    for page in PS1_PAGES:
        b = fetch("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/stack.csv",
                  {"ra": _ra(ra), "dec": f"{dec:.6f}", "radius": f"{radius / 3600:.6f}", "columns": "[" + ",".join(_ps1.COLUMNS) + "]", "pagesize": page},
                  lambda x: valid(x) if x.strip() else "", suffix="csv")
        if not b.strip():
            return pd.DataFrame()
        try:
            t = pd.read_csv(io.BytesIO(b), dtype={"objID": "string"})
        except ValueError as e:
            raise SourceDown(f"PS1 invalid stack table: {e}") from e
        if not set(required) <= set(t):
            raise SourceDown("PS1 stack response lacks required columns")
        if len(t) < page:
            break
    else:
        cut = True
        warnings.warn(f"Pan-STARRS1: row limit {page} reached, the list is cut; ask for a smaller radius")
    try:
        out = _cone(_ps1.stack(t), ra, dec, radius)
    except ValueError as e:
        raise SourceDown(f"PS1 invalid stack response: {e}") from e
    out["ps1_truncated"] = cut
    out.attrs["ps1_truncated"] = cut
    return out


def gaia(ra, dec, radius=60.0):
    """Gaia DR3 sources with pm_snr and plx_snr.  Below 20 in both, do not call a source a star on Gaia alone.  NOIRLab, else VizieR."""
    def viz():
        return vizier("I/355/gaiadr3", ra, dec, radius, ("RA_ICRS", "DE_ICRS", "Plx", "e_Plx", "pmRA", "e_pmRA", "pmDE", "e_pmDE", "Gmag", "RUWE"))

    def noirlab():
        t = tap("noirlab", "SELECT ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, phot_g_mean_mag, ruwe FROM gaia_dr3.gaia_source "
                f"WHERE {_where(ra, dec, radius)}", "ra")
        return t.rename(columns={"ra": "RA_ICRS", "dec": "DE_ICRS", "parallax": "Plx", "parallax_error": "e_Plx", "pmra": "pmRA", "pmra_error": "e_pmRA",
                                 "pmdec": "pmDE", "pmdec_error": "e_pmDE", "phot_g_mean_mag": "Gmag", "ruwe": "RUWE"})
    t = first_that_works(noirlab, viz)
    if not len(t):
        return t
    t["plx_snr"] = _astrometry.significance(t.Plx, t.e_Plx)
    t["pm_snr"] = _astrometry.motion(_astrometry.significance(t.pmRA, t.e_pmRA), _astrometry.significance(t.pmDE, t.e_pmDE))
    return _cone(t.drop(columns=["ra", "dec"], errors="ignore").rename(columns={"RA_ICRS": "ra", "DE_ICRS": "dec"}), ra, dec, radius)

def nsc(ra, dec, radius=60.0):
    """NOIRLab Source Catalog DR2 objects (all-sky DECam, Mosaic3 and 90Prime): ra, dec, {g,r,i,z}mag (AB, 99 = none), asemi, bsemi
    (second-moment semi-axes, arcsec), theta (degrees), fwhm (arcsec), class_star, ndet.  It cuts big galaxies into pieces."""
    columns = "ra dec gmag rmag imag zmag asemi bsemi theta fwhm class_star ndet".split()
    t = tap("noirlab", f"SELECT {', '.join(columns)} FROM nsc_dr2.object WHERE " + _where(ra, dec, radius), columns)
    return _cone(t, ra, dec, radius)


def twomass_xsc(ra, dec, radius=120.0):
    """2MASS extended sources, including the original cc_flg and vc quality flags. NOIRLab or VizieR
    VII/233. Radii are in arcsec (r_k20fe is the K20 semi-major axis, j_r_eff the J half-light radius),
    sup_phi in degrees east of north, k_m_k20fe in Vega mag. Use hosts.candidates_from_xsc to filter."""
    cols = "ra dec designation r_k20fe sup_ba sup_phi j_r_eff k_m_k20fe j_m_k20fe cc_flg vc".split()

    def checked(t, name):
        if not len(t):
            return pd.DataFrame(columns=cols)
        if not set(cols) <= set(t):
            raise SourceDown(f"{name} 2MASS XSC reply lacks required columns")
        t = t[cols].copy()
        ids = t["designation"].astype("string").str.strip()
        if ids.fillna("").eq("").any() or ids.duplicated().any():
            raise SourceDown(f"{name} 2MASS XSC reply has blank or duplicate designations")
        t["designation"] = ids
        for k in cols:
            if k in ("cc_flg", "designation"):
                continue
            try:
                t[k] = pd.to_numeric(t[k])
            except (TypeError, ValueError) as exc:
                raise SourceDown(f"{name} 2MASS XSC invalid {k}") from exc
        if not (t.ra.ge(0.) & t.ra.lt(360.) & t.dec.abs().le(90.)).fillna(False).all():
            raise SourceDown(f"{name} 2MASS XSC invalid position")
        return t

    def primary():
        t = tap("noirlab", f"SELECT {', '.join(cols)} FROM twomass.xsc WHERE " + _where(ra, dec, radius),
                cols, id_columns=("designation", "cc_flg"))
        return checked(t, "NOIRLab")

    def alternate():
        fields = ("2MASX", "r.K20e", "Sb/a", "Spa", "Jr.eff", "K.K20e", "J.K20e", "cc", "vc")
        t = vizier("VII/233/xsc", ra, dec, radius, fields, id_columns=("2MASX", "cc"))
        if len(t) >= 2000:
            raise SourceDown("VizieR 2MASS XSC row limit reached")
        return checked(t.rename(columns=dict(zip(fields, cols[2:]))), "VizieR")

    return _cone(first_that_works(primary, alternate), ra, dec, radius)


IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
EUCLID_DEEP = ((269.73, 66.02), (52.93, -28.09), (61.24, -48.42))       # centres of the Deep Fields North, Fornax and South, degrees
EUCLID = ("object_id ra dec tileid vis_det spurious_flag point_like_prob det_quality_flag gaia_id gal_ebv semimajor_axis position_angle ellipticity fwhm "
          "flux_detection_total fluxerr_detection_total flux_vis_sersic fluxerr_vis_sersic flux_y_sersic fluxerr_y_sersic flux_j_sersic fluxerr_j_sersic "
          "flux_h_sersic fluxerr_h_sersic").split()
EUCLID += ["flag_vis", "flag_y", "flag_j", "flag_h"]
EUCLID_DECAM = [f"{prefix}{b}_ext_decam{suffix}" for b in "griz" for prefix, suffix in (("flux_", "_sersic"), ("fluxerr_", "_sersic"), ("flag_", ""))]
EUCLID_FIRST_Z = 0.1
EUCLID_PHZ = "object_id phz_median phz_70_int_1 phz_70_int_2 phz_95_int_1 phz_95_int_2 phz_flags phz_classification".split()


def _euclid_photo_z(t, layer):
    """Attach redshift evidence only if MER and PHZ both identify one of the requested rows."""
    from .hosts import _source_ids
    down = []
    if t.phz_ambiguous.any():
        down.append("Euclid photo-z: repeated or missing MER object_id")
    top = t.iloc[:80]
    wanted = top.loc[~top.phz_ambiguous, "object_id"]
    if len(wanted):
        try:
            ids = ",".join(str(int(x)) for x in wanted)
            name = "deep_survey" if layer == "deep" else "wide"
            p = tap(IRSA_TAP, f"SELECT {', '.join(EUCLID_PHZ)} FROM euclid_dr1_phz_photo_z_{name} WHERE object_id IN ({ids})",
                    EUCLID_PHZ, id_columns=("object_id",), timeout=180)
            p = p.assign(object_id=_source_ids(p.object_id))
            asked = p.object_id.isin(wanted)
            if not asked.all():
                down.append("Euclid photo-z: ignored unrequested or missing PHZ object_id")
            repeated = p.object_id.duplicated(keep=False) & asked
            if repeated.any():
                down.append("Euclid photo-z: repeated PHZ object_id")
                t.loc[t.object_id.isin(p.loc[repeated, "object_id"]), "phz_ambiguous"] = True
            t = t.merge(p[asked & ~repeated], on="object_id", how="left", validate="many_to_one")
        except (SourceDown, ValueError) as e:
            warnings.warn(f"no photo-z: {e}")
            down.append(f"Euclid photo-z: {e}")
    if down:
        t.attrs["down"] = down
    return t


def euclid(ra, dec, radius=60.0, photo_z=True, *, ground=None):
    """Euclid DR1 sources from IRSA: positions, sizes (pixels of 0.1"), fluxes in VIS, Y, J and H (microJy, AB, dust not removed) and photometric
    redshifts of the nearest 80.  Adds sep and layer ('deep' or 'wide').  Empty where DR1 has no coverage (about 1,900 square degrees).
    Returns MER Sersic total fluxes with errors and per-band flags. With ground='decam'
    request the external g r i z measurements for the same profiles where available.

    Slow: 20 s for the sources and 40 s more for the redshifts (December 2026), so find_host asks only with euclid=True.  If the redshifts fail
    the sources are still returned, and attrs['down'] says so.  object_id is an 18-digit integer, negative in the south, and the
    archive says that it need not be unique. Repeated or missing keys in this field
    have phz_ambiguous set and do not receive a PHZ join. Terms: CC BY-NC 3.0 IGO, with ESA's credit line for DR1."""
    from .hosts import _source_ids
    if ground not in (None, "decam"):
        raise ValueError("ground: None or 'decam'")
    cols = EUCLID + (EUCLID_DECAM if ground else [])
    ra, dec = float(ra), float(dec)
    layers = ("deep", "wide") if any(sky.separation(ra, dec, x, y) < 5 * 3600 for x, y in EUCLID_DEEP) else ("wide",)
    t = pd.DataFrame()
    for layer in layers:             # aliases: a bare position_angle is a reserved word to this service
        t = tap(IRSA_TAP, f"SELECT {', '.join('m.' + c for c in cols)} FROM euclid_dr1_mer_catalogue_{layer}_survey m WHERE "
                f"CONTAINS(POINT('ICRS', m.ra, m.dec), CIRCLE('ICRS', {_ra(ra)}, {dec:.6f}, {radius / 3600:.6f})) = 1", ("object_id", "ra", "dec"),
                id_columns=("object_id", "gaia_id"), timeout=180)
        if len(t):
            break
    if not len(t):
        return pd.DataFrame()
    try:
        t = t.assign(object_id=_source_ids(t.object_id), layer=layer)
    except ValueError as e:
        raise SourceDown(f"Euclid MER: {e}") from None
    amb = t.object_id.isna() | t.object_id.duplicated(keep=False)
    t = _cone(t.assign(phz_ambiguous=amb), ra, dec, radius)
    return _euclid_photo_z(t, layer) if photo_z and len(t) else t


_euclid = euclid         # gather and find_host have an argument of this name


def dr11_mask_galaxies(rows, *, hemisphere):
    """Geometry from one DR11 SGA2025-ellipse-v1.6 masking file (extension 1).

    Pass a local cutout and hemisphere="north" or "south". Return L4 galaxy
    centres and mask semi-axes for comparison with hosts.isophote_vote. A mask
    carries neither a measured isophotal magnitude nor a redshift. Inspect
    separately from the SGA-2020 vote. No queries are made.

    https://www.legacysurvey.org/dr11/external/
    https://github.com/legacysurvey/legacypipe/blob/main/py/legacypipe/reference.py
    """
    from . import _native

    if hemisphere not in ("north", "south"):
        raise ValueError("hemisphere must be north or south")
    fields = "ra dec diam ba pa fitmode type ref_cat ref_id".split()
    t = _native.columns(rows, fields, "DR11 masks", ("hem", "hemisphere"))
    for name in ("hem", "hemisphere"):
        if name in t and not _native.text(t[name]).str.lower().eq(hemisphere).all():
            raise ValueError("input mixes layers or has the wrong hemisphere")
    # The same file includes other sources fitted in these fields.
    t = t.loc[_native.text(t.ref_cat).eq("L4")].copy()
    for name in ("ra", "dec", "diam", "ba", "pa", "fitmode"):
        t[name] = pd.to_numeric(t[name], errors="coerce").astype(float)
    t["type"] = _native.text(t.type)
    t["ref_id"] = _native.exact_ids(t.ref_id, "ref_id")
    galaxy = t.type.isin(["DEV", "EXP", "REX", "SER"]) | (t.type.eq("") & t.fitmode.eq(2))
    select = galaxy & t.fitmode.isin([0, 1, 2]) & t.ref_id.ne("")
    select &= t.ra.between(0., 360., inclusive="left") & t.dec.abs().le(90.)
    select &= np.isfinite(t.diam) & t.diam.gt(0.) & t.ba.between(0., 1., inclusive="right") & t.pa.between(0., 180.)
    t = t.loc[select].reset_index(drop=True)
    if t.ref_id.str.lstrip("0").duplicated().any():
        raise ValueError("duplicate L4 ref_id within one hemisphere")
    return pd.DataFrame(dict(ra=t.ra, dec=t.dec, a_arcsec=30. * t.diam, q=t.ba, pa_deg=t.pa % 180.,
                             ref_id=t.ref_id, ref_cat="L4", fitmode=t.fitmode.astype(int), type=t.type,
                             hemisphere=hemisphere, z=np.nan))


def galaxy_atlas(ra, dec, radius=1800.0):
    """Siena Galaxy Atlas 2020 (D > 20", Legacy Surveys sky): ra, dec, a_arcsec (D26 / 2), q, pa_deg, z (HyperLEDA's, not always a
    spectrum), galaxy.  VizieR, else NOIRLab."""
    def viz():
        t = vizier("J/ApJS/269/3/sga2020", ra, dec, radius, ("**",))
        if not len(t):
            return t
        low = {c.lower(): c for c in t}

        def col(*names):
            return next((pd.to_numeric(t[low[n]], errors="coerce") for n in names if n in low), pd.Series(np.nan, index=t.index))
        name = low.get("galaxy") or low.get("name")
        o = pd.DataFrame({"galaxy": t[name] if name else "", "ra": t.ra.astype(float), "dec": t.dec.astype(float), "a_arcsec": col("d26") * 30,     # arcmin diameter
                          "q": col("b/a", "ba"), "pa_deg": col("pa"), "z": col("z-leda", "zleda", "z_leda", "z")})
        d25 = col("d25-leda", "d25leda", "d25")
        o["a_arcsec"] = o.a_arcsec.where(o.a_arcsec > 0, d25.where(d25 > 0) * 30)
        return o

    def noirlab():
        t = tap("noirlab", "SELECT galaxy, ra, dec, d26, d25_leda, ba, pa, z_leda FROM sga2020.ellipse WHERE "
                + _where(ra, dec, radius), "galaxy")
        if not len(t):
            return pd.DataFrame(columns=["galaxy", "ra", "dec", "a_arcsec", "q", "pa_deg", "z"])
        d26 = t.d26.where(t.d26 > 0, t.d25_leda.where(t.d25_leda > 0))
        return pd.DataFrame({"galaxy": t.galaxy.astype(str), "ra": t.ra.astype(float), "dec": t.dec.astype(float), "a_arcsec": d26 * 30, "q": t.ba,
                             "pa_deg": t.pa, "z": t.z_leda.where(t.z_leda > -0.01)})     # -1: none; blueshifts of nearby galaxies are real
    o = first_that_works(viz, noirlab)
    return _cone(o, ra, dec, radius) if len(o) else o


def _glade_matches(leda, aliases, glade):
    """Assign a GLADE+ record to at most one galaxy, by PGC, alias or an unambiguous position."""
    by_id, by_name, matches = {}, {}, {}
    for i, r in enumerate(leda.itertuples()):
        if pd.notna(r.pgc) and r.pgc > 0:
            by_id.setdefault(r.pgc, set()).add(i)
        for name in aliases.iat[r.row].split():
            if name.lower() not in ("nan", "none", "-", "--", "<na>"):
                by_name.setdefault(name, set()).add(i)
    ra, dec = leda.ra.to_numpy(float), leda.dec.to_numpy(float)
    for r in glade.itertuples():
        rows, priority = by_id.get(r.pgc), 0
        if not rows:
            rows, priority = by_name.get(str(getattr(r, "HyperLEDA", "")).strip()), 1
        if not rows:
            rows, priority = np.flatnonzero(sky.separation(r.ra, r.dec, ra, dec) <= 5.), 2
        if len(rows) != 1:
            continue
        i = next(iter(rows))
        pgc = leda.pgc.iat[i]
        if pd.notna(pgc) and pgc > 0 and pd.notna(r.pgc) and r.pgc > 0 and r.pgc != pgc:
            continue                 # proximity cannot overrule two distinct identifiers
        matches.setdefault(i, []).append((priority, r.f_dL != 3, float(r.zhelio), float(r.ra), float(r.dec)))
    for i, choices in matches.items():
        best = min(choices)[:2]      # identity first, then spectra before distances
        rows = {r[2:] for r in choices if r[:2] == best}
        if len(rows) == 1:          # disagreeing entries have no distinguished first row
            leda.loc[i, ["z", "z_ra", "z_dec"]] = rows.pop()
            leda.loc[i, ["z_kind", "z_src"]] = "distance" if best[1] else "spec", "GLADE+"


def _mrs_matches(leda, rows):
    """Assign a 2MRS measurement to one optical core. A shared 2MASS centre can lie between two nuclei."""
    m = rows.copy()
    for k in ("ID", "n_cz", "r_cz"):
        m[k] = m[k].astype("string").fillna("").str.strip() if k in m else ""
    m["n_cz"] = mrs_origin(m.n_cz)
    m["usable"] = mrs_spectrum(m.n_cz)
    m["cz"] = pd.to_numeric(m.cz, errors="coerce").astype(float)
    m["e_cz"] = pd.to_numeric(m.e_cz, errors="coerce").astype(float) if "e_cz" in m else np.nan
    m = m[(m.cz / sky.C_KMS).between(Z_MIN, Z_MAX, inclusive="neither")]
    core = np.maximum(6., .25 * leda.a_arcsec.to_numpy(float))
    positions = leda.ra.to_numpy(float), leda.dec.to_numpy(float)
    got = {}
    for r in m.itertuples():
        u = sky.separation(r.ra, r.dec, *positions) / core
        u = np.where(np.isfinite(u), u, np.inf)
        i = int(np.argmin(u))
        if u[i] <= 1 and leda.z_kind.iat[i] != "spec" and np.isclose(u, u[i], rtol=0, atol=1e-10).sum() == 1:
            got.setdefault(i, []).append((u[i], r))
    for i, choices in got.items():
        best = min(d for d, _ in choices)
        closest = [r for d, r in choices if d - best <= 1e-10]
        if len({(r.ra, r.dec, r.cz, r.ID, r.n_cz, r.r_cz) for r in closest}) != 1:
            continue
        r = closest[0]
        leda.loc[i, ["mrs_id", "mrs_code", "mrs_ref", "mrs_cz"]] = r.ID, r.n_cz, r.r_cz, r.cz
        if np.isfinite(r.e_cz) and all(x.e_cz == r.e_cz for x in closest):
            leda.loc[i, "mrs_e_cz"] = r.e_cz
        if not r.usable and leda.z_kind.iat[i] == "distance":
            continue
        leda.loc[i, ["z", "z_ra", "z_dec"]] = r.cz / sky.C_KMS, float(r.ra), float(r.dec)
        leda.loc[i, ["z_kind", "z_src"]] = "spec" if r.usable else "review", "2MRS"
    leda["z_err"] = mrs_error(leda.mrs_e_cz).where(leda.z_src.eq("2MRS") & leda.z_kind.eq("spec"))


def nearby_galaxies(ra, dec, radius=1800.0):
    """Catalogued galaxies with isophotal sizes, all sky: HyperLEDA (VizieR VII/237), with a heliocentric redshift from GLADE+
    (VII/291, spectroscopic) or else 2MRS (J/ApJS/199/26, K < 11.75) or else GLADE+ (computed from a distance).  GLADE+ values
    below GLADE_ZMIN are not used (see vizier_redshifts).

    Columns: name, pgc, ra, dec, a_arcsec (D25 / 2, B = 25 mag/arcsec^2), q (b/a), pa_deg (J2000 north through east, NaN if
    unknown), pa_b1950_deg (original VII/237 angle, note 3),
    z, z_kind ('spec', 'distance', 'review', '' = none), z_src, z_ra, z_dec (original redshift position), sep.
    mrs_id, mrs_code, mrs_ref, mrs_cz, mrs_e_cz retain the original 2MRS entry. z_err is the quoted uncertainty
    in redshift units for a usable 2MRS spectrum. A 6dFGS copy or unknown source is for inspection only.
    Rows without a D25 are dropped.  attrs['down'] lists redshift tables that
    failed (the sizes are still returned); SourceDown if HyperLEDA fails.  HyperLEDA reaches B of about 18: complete for the
    hosts of nearby transients, not for dwarfs.  Three requests to VizieR.
    """
    from .frames import b1950_axis
    t = vizier("VII/237", ra, dec, radius, ("PGC", "OType", "logD25", "logR25", "PA", "ANames"), row_limit=5000)
    cols = ["name", "pgc", "ra", "dec", "a_arcsec", "q", "pa_deg", "pa_b1950_deg", "z", "z_kind", "z_src", "z_ra", "z_dec",
            "z_err", "mrs_id", "mrs_code", "mrs_ref", "mrs_cz", "mrs_e_cz", "sep"]
    if not len(t) or "logD25" not in t:
        return pd.DataFrame(columns=cols)
    d25 = pd.to_numeric(t.logD25, errors="coerce")
    aliases = t.get("ANames", pd.Series("", index=t.index)).astype("string").fillna("")
    o = pd.DataFrame({"name": aliases.str.split().str[0].astype("string").fillna(""), "pgc": pd.to_numeric(t.PGC, errors="coerce"),
                      "ra": t.ra.astype(float), "dec": t.dec.astype(float), "a_arcsec": 3.0 * 10 ** d25,       # log of D25 in 0.1 arcmin
                      "q": 10 ** -pd.to_numeric(t.logR25, errors="coerce").fillna(0.0)})
    angle = pd.to_numeric(t.PA, errors="coerce").astype(float)
    o["pa_b1950_deg"] = angle.where(angle.between(0., 180.))
    o["pa_deg"] = b1950_axis(o.ra, o.dec, o.pa_b1950_deg)
    o["row"] = np.arange(len(o))
    o = o[d25.notna().to_numpy()].reset_index(drop=True)
    o.loc[o.name.isin(["", "nan", "-", "--"]) & o.pgc.gt(0), "name"] = "PGC" + o.pgc.astype("Int64").astype(str)
    o["z"], o["z_kind"], o["z_src"], down = np.nan, "", "", []
    o["z_ra"], o["z_dec"] = np.nan, np.nan
    o["mrs_id"], o["mrs_code"], o["mrs_ref"] = "", "", ""
    o["mrs_cz"], o["mrs_e_cz"], o["z_err"] = np.nan, np.nan, np.nan
    try:
        g = vizier("VII/291/gladep", ra, dec, radius, ("PGC", "HyperLEDA", "zhelio", "f_dL"), row_limit=5000, where=(("f_dL", ">1"),))
    except SourceDown as e:
        g, down = pd.DataFrame(), down + [f"GLADE+: {e}"]
    if len(o) and len(g) and {"zhelio", "f_dL"} <= set(g):
        g = g.assign(f_dL=pd.to_numeric(g.f_dL, errors="coerce"), zhelio=pd.to_numeric(g.zhelio, errors="coerce"))
        g = g[g.f_dL.isin([2, 3]) & g.zhelio.ge(GLADE_ZMIN) & g.zhelio.lt(Z_MAX)]
        led = pd.to_numeric(g.HyperLEDA, errors="coerce") if "HyperLEDA" in g else np.nan       # the PGC number for galaxies without a common name
        g = g.assign(pgc=pd.to_numeric(g.PGC, errors="coerce").fillna(led) if "PGC" in g else led).reset_index(drop=True)
        _glade_matches(o, aliases, g)
    if len(o) and (o.z_kind != "spec").any():
        try:
            m2 = vizier("J/ApJS/199/26/table3", ra, dec, radius, ("ID", "cz", "e_cz", "n_cz", "r_cz"),
                        row_limit=5000, id_columns=("ID", "n_cz", "r_cz"))
        except SourceDown as e:
            m2, down = pd.DataFrame(), down + [f"2MRS: {e}"]
        if len(m2) and "cz" in m2:
            _mrs_matches(o, m2)
    o = _cone(o[cols[:-1]], ra, dec, radius)
    o.attrs["down"] = down
    return o


# ------------------------------------------------------------------ redshifts
def sdss_redshifts(ra, dec, radius=60.0):
    """SDSS DR17 spectra with ZWARNING = 0: ra, dec, z, z_err, class.  Heliocentric."""
    check = _skyserver_check("ra", "dec", "z")
    sql = f"SELECT ra, dec, z, zErr AS z_err, class FROM SpecObj WHERE {_where(ra, dec, radius)} AND zWarning = 0 AND class <> 'STAR'"
    raw = fetch("https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch", {"format": "csv", "cmd": sql}, check, suffix="csv")
    t = pd.read_csv(io.BytesIO(raw), comment="#")
    t.columns = t.columns.str.strip().str.lower()
    return _cone(t, ra, dec, radius)


def desi_redshifts(ra, dec, radius=60.0):
    """DESI DR1 primary spectra, ZWARN = 0, galaxies and quasars, DELTACHI2 > 40.  Heliocentric (redrock z)."""
    t = tap("noirlab", "SELECT mean_fiber_ra AS ra, mean_fiber_dec AS dec, z, zerr AS z_err, spectype FROM desi_dr1.zpix WHERE "
            + _where(ra, dec, radius, ("mean_fiber_ra", "mean_fiber_dec")) + " AND zwarn = 0 AND zcat_primary = 't' "
            f"AND spectype <> 'STAR' AND deltachi2 > {DESI_DELTACHI2_MIN}", ("ra", "dec", "z", "z_err", "spectype"))
    return _cone(t, ra, dec, radius)


def _southern_rows(rows, survey):
    """Keep the archival diagnostics, including rows unsuitable as independent evidence."""
    t = pd.DataFrame(rows).copy()
    if not len(t):
        empty = pd.DataFrame({k: pd.Series(dtype=float) for k in ("ra", "dec", "z", "z_err", "rank", *SOUTHERN_FIELDS[survey])})
        return empty.assign(src=pd.Series(dtype="string"), source_id=pd.Series(dtype="string"), is_spec=pd.Series(dtype=bool))
    t = t.rename(columns=_VIZIER_COORDS)
    if not t.columns.is_unique:
        raise ValueError(f"{survey}: ambiguous column names")
    six = survey == "6dFGS"
    identity = "Target" if six else "SeqNum"
    missing = {"ra", "dec", identity, *SOUTHERN_FIELDS[survey]} - set(t)
    if not six and "z" not in t:
        missing.add("z")
    if missing:
        raise ValueError(f"{survey} needs {', '.join(sorted(missing))} from the VizieR table")
    if "src" in t and not t.src.astype("string").str.strip().eq(survey).fillna(False).all():
        raise ValueError(f"{survey}: source label does not match the table")
    t["src"], t["rank"] = survey, SPEC_RANK[survey]
    if not six and not t[identity].map(lambda v: isinstance(v, str)).all():
        raise ValueError("read 2dFGRS SeqNum directly as text to preserve leading zeros")
    ids = t[identity].astype("string").str.strip()
    pattern = r"[0-9]+" if six else r"[A-Za-z0-9]{6}"
    if not ids.str.fullmatch(pattern, na=False).all():
        raise ValueError(f"{survey}: invalid {identity}")
    if six:
        ids = ids.str.lstrip("0")
        if ids.eq("").any():
            raise ValueError("6dFGS: invalid Target")
    t["source_id"] = ids
    for k in ("ra", "dec", *SOUTHERN_FIELDS[survey]):
        t[k] = pd.to_numeric(t[k], errors="coerce").astype(float)
    if six:
        t["z"] = t.cz / sky.C_KMS
        t["z_err"] = (t.e_cz / sky.C_KMS).where(np.isfinite(t.e_cz) & (t.e_cz > 0))
    else:
        t["z"] = pd.to_numeric(t.z, errors="coerce").astype(float)
        t["z_err"] = np.nan
    eligible = ~ids.duplicated(keep=False)
    t["review_only"] = (eligible & southern_quality(t, survey, review_only=True)).astype(bool)
    if "is_spec" in t:
        eligible &= positive_flag(t.is_spec)
    t["is_spec"] = (eligible & southern_quality(t, survey)).astype(bool)
    return t.reset_index(drop=True)


def sixdf_rows(rows):
    """Final Release of 6dFGS, Jones et al. 2004 and 2009. VizieR VII/259/6dfgs.

    Supply decimal-degree ra, dec or _RAJ2000, _DEJ2000, Target, Nz, q_cz, r_cz,
    f_cz, cz and e_cz. Velocities are in km/s. Only native 6dFGS sources of quality
    4, with a contributing measurement and no reported disagreement, can
    supply evidence. Other rows remain in the table with is_spec=False.
    review_only marks otherwise eligible quality 3 measurements for inspection.
    """
    return _southern_rows(rows, "6dFGS")


def twodf_rows(rows):
    """Best 2dFGRS observations, Colless et al. 2001. VizieR VII/250/2dfgrs.

    Supply decimal-degree ra, dec or _RAJ2000, _DEJ2000, original text SeqNum,
    heliocentric z and q_z. Require quality 4 or 5. Keep otherwise eligible
    quality 3 spectra under review_only with is_spec=False. Withhold z < 0.002 for
    separate review because this sample includes stars. Never substitute z.obs
    or assign a survey-wide RMS to an individual spectrum.
    """
    return _southern_rows(rows, "2dFGRS")


def _southern_cone(table, columns, identity, convert, ra, dec, radius):
    t = vizier(table, ra, dec, radius, columns, id_columns=(identity,))
    if len(t) >= 2000:
        raise SourceDown(f"{table}: VizieR row limit reached, coverage incomplete")
    try:
        return _cone(convert(t), ra, dec, radius)
    except (ValueError, TypeError) as exc:
        raise SourceDown(f"{table}: {exc}") from exc


def sixdf_redshifts(ra, dec, radius=60.0):
    """6dFGS final catalogue, with origin, quality and is_spec as in sixdf_rows."""
    cols = ("6dFGS", "Target", "Nm", "Nz", "cz", "e_cz", "f_cz", "r_cz", "q_cz")
    return _southern_cone("VII/259/6dfgs", cols, "Target", sixdf_rows, ra, dec, radius)


def twodf_redshifts(ra, dec, radius=60.0):
    """2dFGRS best observations, with quality and is_spec as in twodf_rows."""
    cols = ("Name", "SeqNum", "z", "z.obs", "q_z")
    return _southern_cone("VII/250/2dfgrs", cols, "SeqNum", twodf_rows, ra, dec, radius)


_NED_FIELDS = "prefname, prefphytype, ra, dec, z, zunc, zflag, z_bibcode"
_NED_COLUMNS = ("prefname", "prefphytype", "ra", "dec", "z", "zflag")


def _ned_quadrants(ra, dec, radius):
    """Recover an interrupted cone with disjoint cuts and verify completeness against a separate count."""
    base = ("FROM NEDTAP.objdir WHERE z IS NOT NULL AND prefphytype IN ('G','QSO','AGN') AND "
            f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {_ra(ra)}, {dec:+.6f}, {radius / 3600:.6f})) = 1")
    check = tap("ned", "SELECT COUNT(*) AS n " + base, "n", timeout=90, tries=1)
    count = pd.to_numeric(check.n, errors="coerce")
    if len(count) != 1 or not np.isfinite(count.iat[0]) or count.iat[0] < 0 or count.iat[0] % 1:
        raise SourceDown("invalid NED cone count")
    mid = float(_ra(ra)) or 180.  # split both sides of the zero meridian
    parts = []
    for x in ("<", ">="):
        for y in ("<", ">="):
            sql = f"SELECT {_NED_FIELDS} {base} AND ra {x} {mid:.6f} AND dec {y} {dec:.6f}"
            part = tap("ned", sql, _NED_COLUMNS, timeout=90, tries=1)
            for col, op, cut in (("ra", x, mid), ("dec", y, dec)):
                values = pd.to_numeric(part[col], errors="coerce").to_numpy(float, na_value=np.nan)
                # Allow for rounding at the dividing meridian and parallel.
                if not np.all(np.isfinite(values) & (values <= cut + 1.e-6 if op == "<" else values >= cut - 1.e-6)):
                    raise SourceDown("NED returned an object outside its partition")
            parts.append(part)
    t = pd.concat(parts, ignore_index=True)
    if len(t) != int(count.iat[0]) or t.prefname.isna().any() or not t.prefname.is_unique:
        raise SourceDown("NED partitions did not give the expected number of distinct objects")
    return t


def _ned_table(ra, dec, radius):
    def original():
        return tap("ned", f"SELECT {_NED_FIELDS} FROM NEDTAP.objdir WHERE z IS NOT NULL AND "
                   f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {_ra(ra)}, {dec:.6f}, {radius / 3600:.6f})) = 1",
                   _NED_COLUMNS, recover_partial=True)

    # Read a complete cached recovery before repeating a failed request. A generic outage or a
    # valid empty cone must never cause four more network lookups.
    prev = getattr(_LOCAL, "cache_only", False)
    _LOCAL.cache_only = True
    try:
        for cached in (original, lambda: _ned_quadrants(ra, dec, radius)):
            try:
                return cached()
            except SourceDown:
                pass
    finally:
        _LOCAL.cache_only = prev
    if prev:
        raise SourceDown("NED: no complete cached cone")
    try:
        return original()
    except _InterruptedTable:
        return _ned_quadrants(ra, dec, radius)


def ned_redshifts(ra, dec, radius=60.0):
    """NED galaxies with a redshift: name, ra, dec, z, z_err, zflag, is_spec, bibcode.

    is_spec describes the technique. Host matching also checks the method and quality in zflag.
    An interrupted CSV stream is recovered only if four disjoint queries match an independent object count.

    Read the bibcode before trusting a lone value: NED folds in redshifts measured from the supernova itself.  Pairs, triples and
    groups are left out: their position is a centroid (an HI beam for HIPASS J1521-07, between the two galaxies of SN 2005cf),
    not a galaxy.
    """
    t = _ned_table(ra, dec, radius)
    t = t[t.prefphytype.astype(str).str.strip().isin(["G", "QSO", "AGN"])]
    t = t.rename(columns={"prefname": "name", "zunc": "z_err", "z_bibcode": "bibcode"})
    t["is_spec"] = ned_spectroscopic(t.zflag) if "zflag" in t else False
    return _cone(t, ra, dec, radius)


def vizier_redshifts(ra, dec, radius=60.0):
    """GLADE+ (VII/291) through VizieR: ra, dec, z, z_err, is_spec.  f_dL: 3 = spectroscopic, 2 = from a distance, 1 = photometric.

    is_spec is False below z = GLADE_ZMIN whatever the flag: there the heliocentric value tracks a flow-corrected distance,
    not the measured velocity, so it must not count for or against a host.
    """
    t = vizier("VII/291/gladep", ra, dec, radius, ("RAJ2000", "DEJ2000", "zhelio", "e_zhelio", "f_dL"))
    if not len(t) or "zhelio" not in t:
        return pd.DataFrame(columns=["ra", "dec", "z", "z_err", "is_spec", "sep"])
    t["is_spec"] = glade_spectroscopic(t.f_dL, t.zhelio) if "f_dL" in t else False
    t = t.rename(columns={"zhelio": "z", "e_zhelio": "z_err"})
    return _cone(t[t.z.notna()], ra, dec, radius)


# ------------------------------------------------------------------ dust and images
def irsa_ebv(ra, dec):
    """Milky Way E(B-V) from the IRSA service: {'sfd': SFD98 scale, 'sf11': 0.86 x SFD98}, at the reference pixel."""
    b = fetch("https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust", {"locstr": f"{_ra(ra, 5)} {dec:.5f} equ j2000"},
              lambda x: "" if b"refPixelValueSFD" in x else "no E(B-V) in the reply", suffix="xml").decode("utf-8", "replace")

    def val(k):
        return float(re.search(rf"<{k}>\s*([0-9.eE+-]+)", b).group(1))
    return {"sfd": val("refPixelValueSFD"), "sf11": val("refPixelValueSandF")}


def cutout(ra, dec, size_arcsec=60.0, pixels=256, layers=("ls-dr10", "sdss")):
    """Colour JPEG bytes from the Legacy Surveys viewer, SDSS where it has none (north up, east left).  None without coverage."""
    for lay in layers:
        b = patient("https://www.legacysurvey.org/viewer/jpeg-cutout", {"ra": _ra(ra), "dec": f"{dec:.6f}", "layer": lay, "pixscale": f"{size_arcsec / pixels:.5f}",
                  "size": pixels}, lambda x: "" if x[:2] == b"\xff\xd8" else "not a JPEG", suffix="jpg", timeout=25)
        if len(b) > 2000 * (pixels / 256) ** 2:          # an uncovered field is a flat tile that compresses to almost nothing
            return b
    return None


# ------------------------------------------------------------------ everything around one position
SPEC_RANK = {"DESI": 0, "SDSS": 1, "2dFGRS": 1.25, "6dFGS": 1.5, "GLADE": 2, "NED": 3}


def radii(z, images=None):
    """Search radii in arcsec that find_host uses at heliocentric redshift z (nan allowed): image catalogues ('images'), the big-galaxy
    atlas ('atlas'), spectroscopic redshifts ('spectra': at least 30 kpc, at most 600") and, below z = .03, galaxies with catalogued
    sizes ('leda': 150 kpc, 300-1800"; 0 without a redshift).  images overrides the image radius."""
    ok = z is not None and np.isfinite(z)
    r = images or (120.0 if ok and z < 0.02 else 60.0)
    return dict(images=r, atlas=1800.0 if ok and z < 0.01 else 600.0,
                spectra=min(max(r, 30.0 / sky.COSMO.kpc_per_arcsec(max(z, 1e-3))) if ok else r, 600.0),
                leda=float(np.clip(150.0 / sky.COSMO.kpc_per_arcsec(max(z, 1e-3)), 300.0, 1800.0)) if ok else 0.0)


def local_tables(ra, dec, z, tractor, *, tables=None, z_err=np.nan, ls_radius=None, ls_centres=(), nearby=True, rules=None):
    """Build decide_tables input at this z from local cutouts. Never sends a position to a service.

    Supply one complete Tractor layer covering radii(z)['images'] arcsec, or declare its actual ls_radius.
    Omitted archives and None are unavailable. Empty tables mean searched and empty. In tables pass the
    other normalised gather tables (sdss, desi, sga, ...), each covering the relevant radius. List any
    additional circles covered by the supplied Tractor rows as (ra, dec, radius_arcsec) in ls_centres.
    A large galaxy whose centre was not covered requires review. Rebuild for each trial z, especially
    for nearby galaxies. Coverage and inputs can differ from a live search.
    """
    from . import hosts as H
    ra, dec = H._position(ra, dec)
    z = H.known_z(z)
    rules = rules or (H.NEARBY if nearby else H.RULES)
    R = dict(radii(z), leda=radii(H.lowest_z(z, z_err))["leda"])
    r = R["images"] if ls_radius is None else float(ls_radius)
    if not np.isfinite(r) or r < R["images"]:
        raise ValueError(f"the Tractor radius for this z must cover at least {R['images']:g} arcsec")
    T = dict(tables or {})
    if "ls" in T:
        raise ValueError("supply the Tractor rows once, as tractor")
    down = set(T.get("down", ()))
    near = nearby and H.is_nearby(z, rules, z_err)
    for k in ("ps1", "sga", "sdss", "desi", "ned", "glade", "leda"):
        if T.get(k) is None and (k != "leda" or near):
            down.add(k)
    T.update(z_err=z_err, radii=R, ls_centres=[], ls=None)
    if tractor is None:
        down.add("ls")
    circles = [(ra, dec, r)]
    for x, y, size in ls_centres:
        if not np.isfinite(size) or size <= 0:
            raise ValueError("each ls_centres radius must be finite and positive")
        circles.append((*H._position(x, y), float(size)))
    centres = []
    if _rows(T.get("sga")):
        big = H.isophote_vote(ra, dec, _cone(T["sga"], ra, dec, R["atlas"]))
        if big:
            centres.append((big.ra, big.dec, 5., "atlas"))
    if near and _rows(T.get("leda")):
        c = H.catalogued(ra, dec, z, _cone(T["leda"], ra, dec, R["leda"]), z_err=z_err, rules=rules)
        c = c[(c.x <= rules.near_pair * rules.near_x_max) & (c.zstate != "inconsistent")]
        centres += [(v.ra, v.dec, max(5., rules.near_core * v.a_arcsec), "leda") for v in c.head(3).itertuples()]
    reach = R["images"]
    for x, y, size, tag in centres:
        covered = tractor is not None and any(sky.separation(x, y, a, b) + size <= d + 1e-6 for a, b, d in circles)
        T["ls_centres"].append((x, y, size, tag, covered))
        if covered:
            reach = max(reach, sky.separation(ra, dec, x, y) + size + 1e-6)
        else:
            down.add("ls_centre")
    if tractor is not None:
        ls = tractor_rows(ra, dec, tractor, reach)
        tag = np.where(ls.sep <= R["images"], "cone", "").astype(object)
        for x, y, size, name, covered in T["ls_centres"]:
            if covered and len(ls):
                inside = sky.separation(x, y, ls.ra.to_numpy(float), ls.dec.to_numpy(float)) <= size + 1e-6
                tag[(tag == "") & inside] = name
        T["ls"] = ls.assign(fetched=tag).loc[tag != ""].reset_index(drop=True)
        if ls.attrs.get("down"):
            down.add("photo_z")
    T["down"] = sorted(down)
    return T


def surroundings(ra, dec, z=np.nan, radius=None, photo_z=True, verbose=False, z_also=(), *, ls_layer=None, southern_spectra=False):
    """Collect every public source the host decision can use.  Returns (dict of tables, dict of problems).

    A source that is down is reported in problems, so a thin answer can be told from a confident one.
    Optional southern_spectra adds 6dFGS and 2dFGRS. Inspect is_spec before using a row.
    z_also: more trial redshifts (nan allowed) whose search radii are covered too, so one set of replies serves several.
    """
    ls_layer = _legacy_layer(ls_layer)
    rr = [radii(x, radius) for x in (z, *z_also)]
    R = {k: max(d[k] for d in rr) for k in rr[0]}
    jobs = {"ls": lambda: _legacy_field(ra, dec, R["images"], ls_layer, photo_z=photo_z), "ps1": lambda: panstarrs(ra, dec, R["images"]),
            "sga": lambda: galaxy_atlas(ra, dec, R["atlas"]), "sdss": lambda: sdss_redshifts(ra, dec, R["spectra"]),
            "desi": lambda: desi_redshifts(ra, dec, R["spectra"]), "ned": lambda: ned_redshifts(ra, dec, R["spectra"]),
            "glade": lambda: vizier_redshifts(ra, dec, R["spectra"])}
    if not isinstance(southern_spectra, (bool, np.bool_)):
        raise ValueError("southern_spectra: True or False")
    if southern_spectra:
        jobs.update(sixdf=lambda: sixdf_redshifts(ra, dec, R["spectra"]), twodf=lambda: twodf_redshifts(ra, dec, R["spectra"]))
    out, bad = {}, {}

    # A worker has its own thread-local storage. Forward both settings from the caller.
    refresh = getattr(_LOCAL, "refresh", False)
    cache_only = getattr(_LOCAL, "cache_only", False)

    def run(k):
        _LOCAL.cache_only = cache_only
        try:
            with _refreshing(refresh):
                return k, jobs[k](), None
        except SourceDown as e:
            return k, None, str(e)
    from concurrent.futures import ThreadPoolExecutor      # different archives at once; each archive still sees one call at a time from here
    with ThreadPoolExecutor(len(jobs)) as ex:
        for k, t, e in ex.map(run, list(jobs)):
            out[k] = t
            if e is not None:
                bad[k] = e
            if k == "ls" and t is not None and t.attrs.get("down"):      # the sources came without photo-z, which the image vote weighs
                bad["photo_z"] = " | ".join(t.attrs["down"])
            if k == "ps1" and _ps1.truncated(t):
                bad["ps1"] = "PS1 stack response truncated"
            if verbose:
                print(f"  {k}: {'down' if k in bad else len(out[k])}")
    return out, bad


def _rows(t):
    return t is not None and len(t) > 0


def gather(ra, dec, z=np.nan, z_err=np.nan, photo_z=True, verbose=False, nearby=True, rules=None, z_also=(), extras=True, euclid=False, *, ls_layer=None, southern_spectra=False):
    """Every reply find_host needs, without deciding: (tables, problems).  decide_tables(ra, dec, z, tables) decides offline.

    z_also: more trial redshifts (nan allowed) covered by the same replies (z_err should then be the largest of their errors), so
    one gathering serves decide_tables at each.  Rows of tables['ls'] carry `fetched`: 'cone' around the transient, or 'atlas' /
    'leda' around the centre of a big galaxy whose centre lies outside the cone (its knots cannot be folded back otherwise).
    'ls_centres' lists those circles as (ra, dec, radius, tag, answered); one that failed is in problems as 'ls_centre'.
    'down' keeps the failed archive names so an offline replay can distinguish missing coverage from an empty field.
    'z_err' keeps the transient's redshift uncertainty for offline replay.
    ls_layer: select one Legacy Surveys reduction for the main search and all remote galaxy centres.
    southern_spectra: also ask the 6dFGS and 2dFGRS best-redshift catalogues. Off by default.
    extras: where Legacy Surveys has no source, or a gap at the transient (hosts.image_gap), ask Gaia DR3 ('gaia': proper motions and
    parallaxes mark the stars); where Pan-STARRS1 has none either, ask the NOIRLab Source Catalog DR2 ('nsc') and the 2MASS
    extended-source catalogue ('xsc').  'radii' holds the search radii covered.  find_host(nearby=False) leaves the extras out, as the
    original rule did.  euclid: also ask Euclid DR1 ('euclid', with 'gaia' where it answers with sources): slow, off by default.
    """
    from . import hosts as H
    ra, dec = H._position(ra, dec)
    rules = rules or (H.NEARBY if nearby else H.RULES)
    z, *z_also = zs = [H.known_z(x) for x in (z, *z_also)]
    opts = {"ls_layer": _legacy_layer(ls_layer)} if ls_layer is not None else {}
    if southern_spectra is not False:
        opts["southern_spectra"] = southern_spectra
    T, bad = surroundings(ra, dec, z, photo_z=photo_z, verbose=verbose, z_also=z_also, **opts)
    if T["ls"] is not None and ls_layer is None:
        ls_layer = T["ls"].attrs.get("layer")
    T["ls_layer"] = ls_layer
    T["z_err"] = z_err
    if _rows(T["ls"]):
        T["ls"] = T["ls"].assign(fetched="cone")
    big = H.isophote_vote(ra, dec, T["sga"]) if T["sga"] is not None else None
    centres = [(big.ra, big.dec, 5.0, "atlas")] if big else []
    near = [x for x in zs if nearby and H.is_nearby(x, rules, z_err)]
    if near:
        try:
            T["leda"] = nearby_galaxies(ra, dec, max(radii(H.lowest_z(x, z_err))["leda"] for x in near))
            if T["leda"].attrs.get("down"):
                bad["leda_z"] = " | ".join(T["leda"].attrs["down"])
            for x in near:
                c = H.catalogued(ra, dec, x, T["leda"], z_err=z_err, rules=rules)
                c = c[(c.x <= rules.near_pair * rules.near_x_max) & (c.zstate != "inconsistent")]
                centres += [(r.ra, r.dec, max(5.0, rules.near_core * r.a_arcsec), "leda") for r in c.head(3).itertuples()]
        except SourceDown as e:
            T["leda"], bad["leda"] = None, str(e)
    T["radii"] = {k: max(radii(x)[k] for x in zs) for k in ("images", "atlas", "spectra", "leda")}
    T["radii"]["leda"] = max([T["radii"]["leda"]] + [radii(H.lowest_z(x, z_err))["leda"] for x in near])
    r_img, T["ls_centres"] = T["radii"]["images"], []
    for cra, cdec, rad, tag in centres:
        if T["ls"] is None:
            T["ls_centres"].append((cra, cdec, rad, tag, False))
            continue
        have = [(ra, dec, r_img)] + [c[:3] for c in T["ls_centres"] if c[4]]         # circles asked, not the farthest row: that one may lie elsewhere
        ok = any(sky.separation(cra, cdec, x, y) + rad <= r for x, y, r in have)
        if not ok:
            try:    # the centre of a very large galaxy lies outside the search circle: fetch it, or its knots cannot be folded back
                extra, ok = _legacy_field(cra, cdec, rad, ls_layer), True
                if _rows(extra):          # sep from the supernova, like every other row
                    extra = extra.assign(fetched=tag, sep=sky.separation(ra, dec, extra.ra.to_numpy(float), extra.dec.to_numpy(float)))
                    T["ls"] = (pd.concat([T["ls"], extra], ignore_index=True) if _rows(T["ls"]) else extra).drop_duplicates("ls_id")
            except SourceDown as e:
                bad["ls_centre"] = " | ".join(filter(None, [bad.get("ls_centre"), f"{cra:.5f} {cdec:+.5f}: {e}"]))
        T["ls_centres"].append((cra, cdec, rad, tag, ok))
    if euclid:
        try:
            T["euclid"] = _euclid(ra, dec, r_img)
            if T["euclid"].attrs.get("down"):
                bad["euclid_photo_z"] = " | ".join(T["euclid"].attrs["down"])
        except SourceDown as e:
            T["euclid"], bad["euclid"] = None, str(e)
    if not extras:
        T["down"] = sorted(bad)
        return T, bad
    gap = not _rows(T["ls"])
    ps = H.candidates_from_ps1(T["ps1"]) if _rows(T["ps1"]) else None
    if not gap:
        ls = H.candidates_from_tractor(T["ls"])
        gap = not _rows(ls) or any(H.image_gap(ra, dec, ls, ps, x, rules) for x in zs)
    if gap or _rows(T.get("euclid")):
        try:
            T["gaia"] = gaia(ra, dec, r_img)
        except SourceDown as e:
            T["gaia"], bad["gaia"] = None, str(e)
    if gap and not _rows(ps):
        for k, f in (("nsc", lambda: nsc(ra, dec, r_img)), ("xsc", lambda: twomass_xsc(ra, dec, max(r_img, 120.0)))):
            try:
                T[k] = f()
            except SourceDown as e:
                T[k], bad[k] = None, str(e)
    T["down"] = sorted(bad)
    return T, bad


def _review_stars(d, tables):
    """Check the selected centre across catalogues, even for a blended or extended candidate."""
    h = d.host
    if h is None:
        return

    def nearby(table, radius):
        sep = sky.separation(h.ra, h.dec, table.ra.to_numpy(float), table.dec.to_numpy(float))
        return table.assign(offset_arcsec=sep).loc[sep <= radius]

    # A real extended galaxy can have a foreground star on it. Keep both hypotheses.
    for key in ("gaia", "ls"):
        t = tables.get(key)
        if not _rows(t):
            continue
        t = nearby(t, 1.)
        if not len(t):
            continue
        if key == "gaia":
            pm, plx = _astrometry.finite(t.pm_snr), _astrometry.finite(t.plx_snr)
        else:
            x, y, plx = _astrometry.tractor_significance(t)
            pm = _astrometry.motion(x, y)
        if ((pm >= 20) | (plx >= 20)).any():
            d.require_review("stellar_overlap", f"significant motion or parallax within 1 arcsec of centre ({key})")
            break


def _ps1_issues(t, cut, ra, dec, rules):
    """Nearby primary conflicts can hide a source. Missing size uses only the minimum allowed image radius."""
    if cut:
        yield "ps1_truncated", "PS1 stack response truncated"
    if not _rows(t):
        return
    ambiguous = t[t.KronMag.notna() & (t.ps1_conflict | t.KronRad.isna())]
    if not len(ambiguous):
        return
    radii = np.maximum(.5, ambiguous.KronRad.fillna(0.).to_numpy(float) / 2)
    sep = sky.separation(ra, dec, ambiguous.ra.to_numpy(float), ambiguous.dec.to_numpy(float))
    near = ambiguous[sep <= rules.dlr_max * radii]
    if near.ps1_conflict.any():
        yield "ps1_conflict", "conflicting PS1 primary detections near the transient"
    if near.KronRad.isna().any():
        yield "ps1_geometry", "no valid PS1 Kron radius near the transient"


def decide_tables(ra, dec, z, T, z_err=None, extra_votes=(), nearby=True, *, supplementary_votes=(), **kw):
    """The host decision from replies gather collected: offline and fast.  Returns a HostDecision.

    extra_votes come first in trust order, supplementary_votes after the built-in votes. Use the latter
    for a catalogue position that should not take priority over the measured image centre. Both enter
    the same family and redshift checks. Neither argument supplies a spectrum table.

    The tables are first cut to the search radii find_host uses at this z, so replies gathered for several trial redshifts (gather's
    z_also) give at each the answer of a fresh find_host.  Tables made elsewhere (no 'radii' entry) are used as they are.
    Uses the uncertainty saved by gather unless a new z_err is supplied. Pass np.nan to request the default tolerance.
    Excluding NEDLVS, GLADE or LEDA removes that catalogue's redshift evidence too. Other compilations may share its inputs.
    """
    from . import hosts as H
    ra, dec = H._position(ra, dec)
    rules = kw.pop("rules", H.NEARBY if nearby else H.RULES)
    z = H.known_z(z)
    T = dict(T)
    if isinstance(z_err, dict):        # documented shorthand: decide_tables(ra, dec, z, *gather(...))
        T["down"], z_err = sorted(z_err), None
    if z_err is None:
        z_err = T.get("z_err", np.nan)
    near = bool(nearby and H.is_nearby(z, rules, z_err))
    R = dict(radii(z), leda=radii(H.lowest_z(z, z_err))["leda"])
    exclude = kw["exclude"] = set(kw.get("exclude", ()))
    omitted = {key for key, voter in (("ned", "NEDLVS"), ("glade", "GLADE"), ("sga", "SGA"), ("leda", "LEDA")) if voter in exclude}
    omitted.update(key for key, src in (("sixdf", "6dFGS"), ("twodf", "2dFGRS")) if src in exclude)
    for key in omitted:
        T.pop(key, None)
    tags = {"atlas"} if "sga" not in omitted else set()
    if near and "leda" not in omitted:
        tags.add("leda")
    centres = [c for c in T.get("ls_centres", ()) if c[3] in tags]
    ps_cut = _ps1.truncated(T.get("ps1"))
    if _rows(T.get("ps1")):
        T["ps1"] = _ps1.stack(T["ps1"])
    if isinstance(T.get("radii"), dict):        # gathered, perhaps for several redshifts: keep what a search at this z would have found
        def cut(t, rad):
            return t[sky.separation(ra, dec, t.ra.to_numpy(float), t.dec.to_numpy(float)) <= rad + 1e-6] if _rows(t) else t
        for k, rad in (("ps1", R["images"]), ("sga", R["atlas"]), ("sdss", R["spectra"]), ("desi", R["spectra"]), ("ned", R["spectra"]),
                       ("sixdf", R["spectra"]), ("twodf", R["spectra"]), ("glade", R["spectra"]), ("leda", R["leda"]), ("gaia", R["images"]), ("nsc", R["images"]),
                       ("xsc", max(R["images"], 120.)), ("euclid", R["images"])):
            if k in T:
                T[k] = cut(T[k], rad)
        if _rows(T.get("ls")) and "fetched" in T["ls"]:
            ls, f = T["ls"], T["ls"].fetched.astype(str).to_numpy()
            inside = sky.separation(ra, dec, ls.ra.to_numpy(float), ls.dec.to_numpy(float)) <= R["images"] + 1e-6
            for c in centres:       # a centre inside the wider cone of another trial redshift: a search at this z would have fetched it
                inside |= sky.separation(c[0], c[1], ls.ra.to_numpy(float), ls.dec.to_numpy(float)) <= c[2] + 1e-6
            T["ls"] = ls[((f == "cone") & inside) | np.isin(f, list(tags))]
    more = rules.extras              # the original rule knew no Gaia test and no fallback catalogues
    cands, votes, later = [], list(extra_votes), list(supplementary_votes)
    tried = {v.family for v in (*votes, *later)}
    big = H.isophote_vote(ra, dec, T["sga"]) if T.get("sga") is not None else None
    star = (lambda c: H.mark_gaia_stars(c, T["gaia"])) if more and _rows(T.get("gaia")) else (lambda c: c)
    ls = star(H.candidates_from_tractor(T["ls"], star_snr=rules.star_snr)) if _rows(T.get("ls")) else None
    if not _rows(ls):
        ls = None
    ps = H._ps1_candidates(T["ps1"]) if _rows(T.get("ps1")) else None
    ps = star(ps) if _rows(ps) else None
    fb = [star(f(T[k])) for k, f in (("nsc", H.candidates_from_nsc), ("xsc", H.candidates_from_xsc)) if more and _rows(T.get(k))]
    fb = [c for c in fb if _rows(c)]
    cands = [c for c in (ls, ps, *fb) if c is not None]
    gap = more and ls is not None and any(H.image_gap(ra, dec, ls, c, z, rules) for c in cands[1:2])
    if gap:                                  # the next image catalogue votes and is searched first
        cands = [*cands[1:], ls]
    eu = star(H.candidates_from_euclid(T["euclid"])) if _rows(T.get("euclid")) else None
    if eu is not None:                       # deeper than all others, but it cuts big galaxies into pieces: nearby it comes last
        cands = [*cands, eu] if cands and np.isfinite(z) and z < EUCLID_FIRST_Z else [eu, *cands]
    rows = []
    for key, src in (("desi", "DESI"), ("sdss", "SDSS"), ("twodf", "2dFGRS"), ("sixdf", "6dFGS"), ("glade", "GLADE"), ("ned", "NED")):
        t = T.get(key)
        if t is not None and len(t):
            t = t[host_spec_mask(t.assign(src=src), default=key in ("desi", "sdss"))]
            if key in ("desi", "sdss"):
                t = spectrum_columns(t)
            if src in SOUTHERN_FIELDS:
                if len(t):
                    rows.append(t[["ra", "dec", "z", *SOUTHERN_FIELDS[src]]].assign(
                        src=src, rank=SPEC_RANK[src], pedigree=t.get("pedigree", "independent")))
                continue
            rows.append(pd.DataFrame({"ra": t.ra, "dec": t.dec, "z": t.z, "z_err": t.get("z_err", np.nan), "src": src, "rank": SPEC_RANK[src],
                                      "spectype": t.get("spectype", t.get("class")), "pedigree": t.get("pedigree", "independent")}))
    spec = H.SpecZ(pd.concat(rows, ignore_index=True) if rows else None)
    prim = ls if not gap and ls is not None and H._eligible(ls).any() else ps if ps is not None else next(iter(fb), None)
    if eu is not None and (prim is None or cands[0] is eu):
        prim = eu
    v, _ = H.dlr_vote(ra, dec, prim, z, max_blend=rules.blend_limit, rules=rules, specz=spec, z_err=z_err)
    if v:
        votes.append(v)
    if T.get("sga") is not None:
        tried.add("CAT")
        if big:
            votes.append(big)
    for key, name in (("glade", "GLADE"), ("ned", "NEDLVS")):
        if T.get(key) is not None:
            tried.add("CAT")
            s = H.redshift_vote(ra, dec, z, T[key], voter=name, rules=rules, z_err=z_err)
            if s:
                votes.append(s)
    votes.extend(later)
    if not near:
        decision = H.decide(ra, dec, z, votes, cands, spec, z_err=z_err, tried=tried, rules=rules, **kw)
    else:
        decision = H.decide_nearby(ra, dec, z, votes, cands, spec, T.get("leda"), z_err=z_err, tried=tried, rules=rules, **kw)
    if gap:
        decision.reasons.append((f"Legacy Surveys has a gap here: {prim.catalog.iloc[0]} gives the image vote", 0.0))
    decision.image_catalog = "" if prim is None else str(prim.catalog.iloc[0]) + (":ls_gap" if gap else "")
    if rules.calibrated:
        if not all(c[4] for c in centres):
            decision.require_review("centre_not_fetched", "Legacy Surveys did not answer around the centre of a large galaxy")
        _review_stars(decision, T)
    missing = set(T.get("down", ())) - {"photo_z", "euclid_photo_z"} - omitted    # photo-z affects which candidate, not whether there is one
    # Do not veto a separate LS identification when PS1 would not have given the image vote.
    depends = ls is None or gap or (prim is not None and prim is ps) or (decision.host is not None and decision.host.catalog == "PS1")
    for key, reason in _ps1_issues(T.get("ps1"), ps_cut, ra, dec, rules):
        missing.add(key)
        if depends:
            decision.require_review(key, reason)
    if "leda" not in tags:
        missing -= {"leda", "leda_z"}
    if not more:
        missing -= {"gaia", "nsc", "xsc"}
    if T.get("ls_centres") and all(c[4] for c in centres):
        missing.discard("ls_centre")
    if missing and decision.host is None:
        decision.status = decision.klass = "incomplete"
        decision.p_host = decision.p_none = np.nan
        decision.reasons.append(("incomplete archive coverage: " + ", ".join(sorted(missing)), 0.))
    decision.wise = _selected_wise(T.get("ls"), ls, decision.host)
    return decision


def _selected_wise(raw, candidates, host):
    """Signed AB nanomaggies and statistical errors for cross-reduction review only."""
    if (host is None or host.catalog != "LS" or pd.isna(host.source_id) or candidates is None or raw is None
            or not ("flux_w1" in raw or "flux_w2" in raw)):
        return {}
    # candidates_from_tractor drops DUP and retains order. Select via its validated integer IDs.
    match = np.flatnonzero(candidates.source_id.eq(host.source_id).fillna(False))
    if len(match) != 1:
        return {}
    if len(raw) != len(candidates):
        raw = raw[raw.type.astype(str).str.strip().ne("DUP")]
    i = int(match[0])
    if len(raw) != len(candidates) or raw.ra.iat[i] != host.ra or raw.dec.iat[i] != host.dec:
        return {}
    result = {}
    for b in ("w1", "w2"):
        def read(prefix):
            col = prefix + "_" + b
            return _num(raw[col].iat[i]) if col in raw else np.nan
        flux, iv, trans, n = (read(k) for k in ("flux", "flux_ivar", "mw_transmission", "nobs"))
        if not (np.isfinite(flux) and iv > 0 and 0 < trans <= 1 and n > 0):
            continue
        with np.errstate(over="ignore", divide="ignore"):
            f, err = np.divide(flux, trans), 1. / (np.sqrt(iv) * trans)
        if np.isfinite(f) and np.isfinite(err) and err > 0:
            result["flux_" + b] = float(f)
            result[f"flux_{b}_err"] = float(err)
            overlap = read("fracflux")
            if overlap >= 0:
                result["fracflux_" + b] = overlap
    return result


def find_host(ra, dec, z=np.nan, z_err=np.nan, extra_votes=(), photo_z=True, verbose=False, nearby=True, refresh=False, euclid=False,
              *, ls_layer=None, southern_spectra=False, supplementary_votes=(), **kw):
    """One call from a position to an identified host, using public archives.

    Returns (HostDecision, problems, tables).  problems lists the archives that did not answer.
    extra_votes are supplied first in trust order. Pass supplementary_votes for lower-priority catalogue positions.
    z: heliocentric; negative for the nearest galaxies.  nan, None or a sentinel such as -9, -99 or 99 is no redshift.
    z_cmb: optional redshift for physical separation and mass proxy. Both use z as an approximation if omitted.
    refresh=True asks for fresh catalogue replies, including from the parallel position queries.
    ls_layer selects a single Legacy Surveys catalogue, e.g. "ls-dr11". By default try the DR10 viewer layer
    (including DR9 north) first. The DR9 alternatives are tried if that service does not answer.
    nearby: below hosts.NEARBY.near_zmax (z = .03) also ask HyperLEDA, GLADE+ and 2MRS for catalogued galaxies with D25 sizes and
    redshifts (table 'leda') and let them review the answer (hosts.decide_nearby); at any z a host named by galaxy catalogues
    alone is at most fair.  nearby=False is the original decision rule (hosts.decide with RULES).  A failed 'leda' leaves the
    answer of hosts.decide and is listed in problems.  Same as decide_tables(ra, dec, z, *gather(ra, dec, z)).
    euclid=True also asks Euclid DR1 (about 1,900 square degrees; a minute more per transient): fainter hosts, photometric redshifts and near-infrared
    fluxes.  From z = EUCLID_FIRST_Z on, or without a redshift, it then gives the image vote.
    southern_spectra=True asks VizieR for 6dFGS and 2dFGRS. These spectra provide evidence at existing galaxy
    positions. Inspect the fibre positions in close pairs. Neither catalogue adds a vote.
    """
    from . import hosts as H
    rules = kw.pop("rules", H.NEARBY if nearby else H.RULES)
    if not isinstance(southern_spectra, (bool, np.bool_)):
        raise ValueError("southern_spectra: True or False")
    opts = {"ls_layer": ls_layer} if ls_layer is not None else {}
    if southern_spectra:
        opts["southern_spectra"] = True
    with _refreshing(refresh):
        T, bad = gather(ra, dec, z, z_err, photo_z=photo_z, verbose=verbose, nearby=nearby, rules=rules, extras=rules.extras, euclid=euclid, **opts)
    decision = decide_tables(ra, dec, z, dict(T, down=sorted(bad)), z_err, extra_votes, nearby=nearby,
                             supplementary_votes=supplementary_votes, rules=rules, **kw)
    return decision, bad, T


def _find_one(args):
    r, kw = args
    t0 = time.time()
    o = {k: r.get(k) for k in ("name", "ra", "dec", "z", "z_err")}
    if "_z_cmb" in r:
        o["_z_cmb"] = r["_z_cmb"]
        kw = dict(kw, z_cmb=r["_z_cmb"])
    try:
        if not all(np.isfinite(_num(r[k])) for k in ("ra", "dec")):
            raise ValueError("finite ra and dec required")
        d, bad, tables = find_host(float(r["ra"]), float(r["dec"]), _num(r.get("z")), _num(r.get("z_err")), **kw)
        o.update(d.row())
        o["ls_layer"] = (tables or {}).get("ls_layer")
        o["down"] = "|".join(sorted(bad))
        o["problems"] = " | ".join(f"{k}: {v[:120]}" for k, v in sorted(bad.items()))
    except Exception as e:          # one bad row must not stop a long list; it is kept with the error and asked again next time
        o.update(status="error", down="error", problems=f"{type(e).__name__}: {e}"[:300])
    o["secs"] = round(time.time() - t0, 2)
    return o


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


RULES_REVISION = 42      # raise it with every change of the host rules or of what is fetched: rows saved under another number are decided again


def _batch_signature(options):
    """Cache only a digest of the version and analysis options. Unrecognised inputs disable reuse."""
    def encode(x):
        if is_dataclass(x):
            return asdict(x)
        if isinstance(x, (set, frozenset)):
            return sorted(x)
        if isinstance(x, (np.generic, np.ndarray)):
            return x.tolist()
        if isinstance(x, os.PathLike):
            return os.fspath(x)
        raise TypeError

    try:
        raw = json.dumps([RULES_REVISION, __version__, options], sort_keys=True, default=encode)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(raw.encode()).hexdigest()


def _host_key(row):
    return (str(row["name"]), *(_plain(_num(row.get(k))) for k in ("ra", "dec", "z", "z_err", "_z_cmb")))


def _result_checksum(record):
    """Detect edits or omissions in a JSON checkpoint, independent of key order and spacing."""
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _host_results(parts, signature):
    """A CSV alone cannot establish the options or the full-precision input of an earlier run."""
    last = {}
    if not parts.exists():
        return last
    with parts.open("rb") as src:
        for i, line in enumerate(src, 1):
            try:
                row = json.loads(line)
                check = row.pop("_checksum", None)
                valid = check is not None and check == _result_checksum(row)
                saved = row.pop("_options", None)
                key = _host_key(row)
                if valid and signature and signature == saved and "status" in row and "down" in row:
                    last[key] = row
                else:
                    last.pop(key, None)
            except (ValueError, KeyError, AttributeError, TypeError):
                warnings.warn(f"Ignoring malformed host result in {parts.name}, line {i}")
            if not line.endswith(b"\n"):
                # Keep an interrupted final write separate from the next completed record.
                with parts.open("ab") as dst:
                    dst.write(b"\n")
                break
    return last


def find_hosts(table, out, workers=1, retry_down=True, verbose=True, *, z_cmb_column=None, **kw):
    """find_host for a list of transients, one row each in the csv `out`; resumable.

    table: DataFrame or csv path with name, ra, dec (degrees) and optional z, z_err (heliocentric). Each finished transient is
    appended at once to <out>.parts.jsonl. Reuse requires matching name, ra, dec, z, z_err, options and package version.
    Each new checkpoint also has a checksum. Recompute rows that have been edited or have no checksum.
    Set z_cmb_column to the name of a distance-redshift column to use it per row, including in the cache key.
    Missing entries then give no physical separation or mass proxy. By default extra columns, even one named z_cmb,
    are copied only and find_host uses z as an approximation unless given a scalar z_cmb.
    Identical inputs share a lookup. The CSV preserves every input row in order, including duplicate names.
    With retry_down, rows whose `down` column names a failed archive (or 'error') are asked again. refresh=True also
    bypasses the reply cache. Old records without option metadata or from an older RULES_REVISION are recomputed. Columns: name, ra,
    dec, z, z_err, HostDecision.row() (host_class, p_host, p_other, p_none, host and runner-up ...), ls_layer, down, problems, secs (seconds for
    that transient) and last every other column of the input, unchanged (text, if table is a file; 'in_' before a name that is taken).
    workers > 1 starts spawned processes. Guard script calls with if __name__ == "__main__".
    kw goes to find_host (nearby, photo_z, rules ...).
    """
    from pathlib import Path
    from . import hosts as H
    T = (pd.read_csv(table, dtype=str, keep_default_na=False)
         if isinstance(table, (str, Path)) else pd.DataFrame(table))
    if not {"name", "ra", "dec"} <= set(T.columns):
        raise ValueError("table needs columns name, ra, dec (and optional z, z_err)")
    if T.name.isna().any() or (T.name.astype(str).str.strip() == "").any():
        raise ValueError("each row needs a name")
    check_float_ids(T.name, "names")
    T = T.assign(name=T.name.astype(str))
    for col in ("ra", "dec", "z", "z_err"):
        if col in T:
            T[col] = T[col].map(_num)
    rows = T[[k for k in ("name", "ra", "dec", "z", "z_err") if k in T]].to_dict("records")
    if z_cmb_column is not None:
        if z_cmb_column not in T or "z_cmb" in kw:
            raise ValueError("z_cmb_column must name an input column and cannot be combined with z_cmb")
        for row, value in zip(rows, T[z_cmb_column]):
            row["_z_cmb"] = _num(value)
    keys = [_host_key(r) for r in rows]
    unique = dict(zip(keys, rows))
    options = {k: v for k, v in kw.items() if k != "refresh"}
    if z_cmb_column is not None:
        options["z_cmb_column"] = z_cmb_column
    options.setdefault("rules", H.NEARBY if kw.get("nearby", True) else H.RULES)
    signature = _batch_signature(options)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = out.with_name(out.name + ".parts.jsonl")
    last = _host_results(parts, signature)
    todo = [r for key, r in unique.items() if kw.get("refresh") or key not in last or (retry_down and last[key]["down"])]
    if verbose:
        print(f"{len(T)} transients: {len(unique) - len(todo)} cached, {len(todo)} distinct lookups to ask", flush=True)
    if todo:
        jobs = [(r, kw) for r in todo]
        if workers > 1:
            from multiprocessing import get_context
            with get_context("spawn").Pool(workers) as p:
                _collect(p.imap(_find_one, jobs, chunksize=1), parts, last, verbose, len(todo), signature)
        else:
            _collect(map(_find_one, jobs), parts, last, verbose, len(todo), signature)
    # Mixed integer IDs and missing rows otherwise pass through float64 before CSV output.
    records = [last[k] for k in keys]
    res = pd.DataFrame(records).drop(columns="_z_cmb", errors="ignore") if rows else T.copy()
    for col in ("host_source_id", "alt_source_id"):
        if col in res:
            res[col] = pd.array([r.get(col) for r in records], dtype="string")
    if rows:
        for col in T.columns.difference(["name", "ra", "dec", "z", "z_err"], sort=False):       # by position: names may repeat
            new = col
            while new in res:
                new = f"in_{new}"
            res[new] = T[col].array       # nullable integer IDs must not cross float64
    res.to_csv(out, index=False)
    return res


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    if v is None or v is pd.NA or isinstance(v, (bool, np.bool_)) or isinstance(v, (int, str)):
        return None if v is None or v is pd.NA else (bool(v) if isinstance(v, np.bool_) else v)
    return str(v)


def _collect(it, parts, last, verbose, n, signature):
    for k, o in enumerate(it):
        o = {a: _plain(b) for a, b in o.items()}
        with open(parts, "a") as f:
            record = dict(o, _options=signature)
            record["_checksum"] = _result_checksum(record)
            f.write(json.dumps(record) + "\n")
        last[_host_key(o)] = o
        if verbose:
            p = o.get("p_host")
            print(f"  {k + 1}/{n} {o['name']}: {o.get('host_class') or o.get('status')}{f' p_host {p:.2f}' if p is not None else ''} {o['secs']:.0f} s"
                  f"{' (asked again next run: ' + o['down'] + ')' if o['down'] else ''}", flush=True)

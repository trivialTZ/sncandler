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
find_hosts(table, out) runs a list, resumably, and asks again for rows whose archives were down.  Seen in use: the VizieR mirror
at CfA answers "database not reachable" about one call in three on some days (asked up to four times, then the next mirror);
NOIRLab's TAP pool fills when more than about three calls are in flight and then times out.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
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

from . import __version__, sky
from ._redshifts import DESI_DELTACHI2_MIN, GLADE_ZMIN, glade_spectroscopic, host_spec_mask, ned_spectroscopic, positive_flag

MIN_GAP = {"default": 0.5, "www.legacysurvey.org": 1.0, "datalab.noirlab.edu": 1.0}     # seconds between calls to one host
AT_ONCE = {"default": 4, "datalab.noirlab.edu": 3}     # calls in flight to one host from all processes (NOIRLab's pool fills up)
_last: dict = {}
_down: dict = {}                 # host: (failures in a row, time of the last one)
_LOCAL = threading.local()       # cache_only: first_that_works' first pass
DOWN_AFTER, DOWN_FOR = 3, 300.0   # a dead archive must not stall a long list, but one hiccup must not silence it either
AGENT = f"sncandler/{__version__} (research script)"


class SourceDown(RuntimeError):
    """The archive did not give a usable answer.  This is not the same as 'no source there'."""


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


def _csv_check(first, *others):
    """The reply is a table with each required column.  The name inside a sentence does not count: 'operation timed out' and
    'temporarily unavailable' hold the letters of 'ra', and a message read as a header is an empty sky."""
    def f(b):
        head = b[:4000].decode("utf-8", "replace").lower()
        if "<html" in head or "<!doctype" in head or "query_status\" value=\"error" in head or "<votable" in head:
            return "error page instead of a table: " + " ".join(head.split())[-160:]
        names = next((x for x in head.splitlines() if x.strip()), "").split(",")
        names = {c.strip().strip('"') for c in names}
        for c in (first, *others):
            if c.lower() not in names:
                return f"column {c} not in the reply: {head[:120]!r}"
        return ""
    return f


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
def tap(service, adql, must_have, **kw):
    url = {"noirlab": "https://datalab.noirlab.edu/tap/sync", "ned": "https://ned.ipac.caltech.edu/tap/sync",
           "simbad": "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"}.get(service, service)
    columns = (must_have,) if isinstance(must_have, str) else tuple(must_have)
    b = fetch(url, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, _csv_check(*columns), suffix="csv", **kw)
    t = pd.read_csv(io.BytesIO(b), low_memory=False)
    expected = {c.lower(): c for c in columns}
    return t.rename(columns=lambda c: expected.get(c.strip().lower(), c))


VIZIER = ("https://vizier.cfa.harvard.edu", "https://vizier.cds.unistra.fr", "https://vizier.nao.ac.jp")


def vizier(table, ra, dec, radius, columns=("*",), row_limit=2000, where=()):
    """Cone search of one VizieR table, trying the mirrors in turn.  Values come back as numbers where they parse.

    where: column constraints in VizieR's syntax, e.g. (("f_dL", ">1"),).
    Ask one table per call: a combined -source list silently dropped a table in the past.  The first mirror is asked four times:
    on some days half its replies say its database is not reachable.
    """
    q = [("-source", table), ("-c", f"{_ra(ra)} {dec:+.6f}"), ("-c.rs", f"{radius:g}"), ("-out.max", str(row_limit)), ("-out.add", "_RAJ,_DEJ")]
    q += [("-out", c) for c in columns] + list(where)

    def ok(b):      # an overloaded VizieR answers with a header and no '#Table' block: that is a failure, not an empty sky
        t = b[:3000].decode("utf-8", "replace")
        if not (t.startswith("#") and "VizieR" in t):
            return "not a VizieR table: " + " ".join(t.split())[:120]
        if b"\n#ERROR" in b or b"not currently reachable" in b:
            return "VizieR reported a server-side failure"
        return "" if b"\n#Table" in b else "VizieR sent no table block (server-side failure)"
    b = first_that_works(*[lambda m=m: fetch(m + "/viz-bin/asu-tsv", q, ok, suffix="tsv", tries=4 if m == VIZIER[0] else 2) for m in VIZIER])
    lines = [x for x in b.decode("utf-8", "replace").splitlines() if x.strip() and not x.startswith("#")]
    if len(lines) < 4:
        return pd.DataFrame()
    names = lines[0].split("\t")
    rows = [r.split("\t") for r in lines[3:] if len(r.split("\t")) == len(names)]
    t = pd.DataFrame([[v.strip() for v in r] for r in rows], columns=names)
    for c in t:
        v = pd.to_numeric(t[c], errors="coerce")
        if v.notna().sum() == (t[c] != "").sum():
            t[c] = v
    if len(t) >= row_limit:
        warnings.warn(f"{table}: row limit {row_limit} reached, the list is cut")
    return t.rename(columns={"_RAJ2000": "ra", "_RAJ": "ra", "_DEJ2000": "dec", "_DEJ": "dec"})


# ------------------------------------------------------------------ images-based catalogues
TRACTOR = ("release brickid brickname objid brick_primary type ra dec ref_cat ref_id ebv maskbits fracflux_g fracflux_r fracflux_z "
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


def legacy_surveys(ra, dec, radius=60.0, layers=("ls-dr10", "ls-dr9-south", "ls-dr9-north"), photo_z=False, *, all_columns=False):
    """Tractor sources (nanomaggies, not dereddened).  Adds ls_id, sep, layer.  Empty where the survey has no coverage.

    all_columns=True keeps every scalar column, including W3, W4 and model diagnostics.
    The viewer's ls-dr10 layer also holds the DR9 north.  The other layers are asked only if it fails to answer.
    photo_z=True also joins z_phot_l95/median/u95 and z_spec from NOIRLab for the nearest 80.  If that service fails the sources
    are still returned, without them, and attrs['down'] says so.
    """
    a, b, c, d = _box(ra, dec, radius)

    def ok(x):      # "No catalog sources" is an answer, not a failure
        return "" if x[:6] == b"SIMPLE" or x[:18] == b"No catalog sources" else "not a FITS table: " + x[:100].decode("utf-8", "replace")

    def ask(lay):
        return lay, fetch(f"https://www.legacysurvey.org/viewer/{lay}/cat.fits",
                          {"ralo": f"{a:.6f}", "rahi": f"{b:.6f}", "declo": f"{c:.6f}", "dechi": f"{d:.6f}"}, ok, suffix="fits")
    lay, raw = first_that_works(*[lambda y=y: ask(y) for y in layers])
    out = fits_table(raw, None if all_columns else set(TRACTOR)) if raw[:6] == b"SIMPLE" else pd.DataFrame()
    if len(out):
        out = _cone(out[positive_flag(out.brick_primary)] if "brick_primary" in out else out, ra, dec, radius)
    if len(out):
        out["ls_id"] = pd.array([(int(x) << 40) | (int(y) << 16) | int(z) for x, y, z in zip(out.release, out.brickid, out.objid)], dtype="Int64")
        out["layer"] = lay
    if photo_z and len(out):
        dr = "ls_dr10" if int(out.release.iloc[0]) >= 10000 else "ls_dr9"
        try:
            ids = ",".join(str(int(x)) for x in out.ls_id[:80])          # nearest 80: a longer list overflows the URL
            p = tap("noirlab", f"SELECT ls_id, z_phot_l95, z_phot_median, z_phot_u95, z_spec, survey FROM {dr}.photo_z WHERE ls_id IN ({ids})",
                    ("ls_id", "z_phot_l95", "z_phot_median", "z_phot_u95", "z_spec", "survey"))
            out = out.merge(p.astype({"ls_id": "Int64"}), on="ls_id", how="left")
        except SourceDown as e:
            warnings.warn(f"no photo-z: {e}")
            out.attrs["down"] = [f"photo-z: {e}"]
    return out


PS1_PAGES = (5000, 50000)        # rows asked for: the second only if the first page is full (120" on NGC 5584 hold 6841)


def panstarrs(ra, dec, radius=60.0):
    """PS1 DR2 stack sources: ra, dec, {grizy}KronMag, {grizy}PSFMag (AB, not dereddened), KronMag and KronRad in r, is_star.
    MAST cuts a long list at the page size, not by distance, so a full page is asked again as a longer one."""
    cols = ["objID", "raStack", "decStack", "primaryDetection"] + [f"{b}{k}" for b in "grizy" for k in ("KronMag", "PSFMag")] + ["rKronRad"]
    for page in PS1_PAGES:
        b = fetch("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/stack.csv",
                  {"ra": _ra(ra), "dec": f"{dec:.6f}", "radius": f"{radius / 3600:.6f}", "columns": "[" + ",".join(cols) + "]", "pagesize": page},
                  lambda x: "" if (not x.strip() or x[:5] == b"objID") else "not a table: " + x[:100].decode("utf-8", "replace"), suffix="csv")
        if not b.strip():
            return pd.DataFrame()
        t = pd.read_csv(io.BytesIO(b), dtype={"objID": "string"})
        if len(t) < page:
            break
    else:
        warnings.warn(f"Pan-STARRS1: row limit {page} reached, the list is cut; ask for a smaller radius")
    t = t.replace(-999.0, np.nan).rename(columns={"raStack": "ra", "decStack": "dec"})
    t = t[(t.primaryDetection == 1) & t.rKronMag.notna() & t.ra.notna()]
    t["KronMag"], t["KronRad"] = t.rKronMag, t.rKronRad
    t["is_star"] = (t.rKronMag < 21) & (t.rPSFMag - t.rKronMag < 0.05)
    return _cone(t, ra, dec, radius)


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
    t["plx_snr"] = t.Plx / t.e_Plx.where(t.e_Plx > 0)
    t["pm_snr"] = np.hypot(t.pmRA / t.e_pmRA.where(t.e_pmRA > 0), t.pmDE / t.e_pmDE.where(t.e_pmDE > 0))
    return _cone(t.drop(columns=["ra", "dec"], errors="ignore").rename(columns={"RA_ICRS": "ra", "DE_ICRS": "dec"}), ra, dec, radius)

def nsc(ra, dec, radius=60.0):
    """NOIRLab Source Catalog DR2 objects (all-sky DECam, Mosaic3 and 90Prime): ra, dec, {g,r,i,z}mag (AB, 99 = none), asemi, bsemi
    (second-moment semi-axes, arcsec), theta (degrees), fwhm (arcsec), class_star, ndet.  It cuts big galaxies into pieces."""
    t = tap("noirlab", "SELECT ra, dec, gmag, rmag, imag, zmag, asemi, bsemi, theta, fwhm, class_star, ndet FROM nsc_dr2.object WHERE "
            + _where(ra, dec, radius), "ra")
    return _cone(t, ra, dec, radius)


def twomass_xsc(ra, dec, radius=120.0):
    """2MASS extended sources (all sky, K < ~13.5): ra, dec, designation, r_k20fe (K 20 mag/arcsec^2 isophote, semi-major axis, arcsec),
    sup_ba, sup_phi (degrees east of north), j_r_eff (J half-light radius, arcsec), k_m_k20fe (K, Vega)."""
    t = tap("noirlab", "SELECT ra, dec, designation, r_k20fe, sup_ba, sup_phi, j_r_eff, k_m_k20fe, j_m_k20fe FROM twomass.xsc WHERE "
            + _where(ra, dec, radius), "ra")
    return _cone(t, ra, dec, radius)


IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
EUCLID_DEEP = ((269.73, 66.02), (52.93, -28.09), (61.24, -48.42))       # centres of the Deep Fields North, Fornax and South, degrees
EUCLID = ("object_id ra dec tileid vis_det spurious_flag point_like_prob det_quality_flag gaia_id gal_ebv semimajor_axis position_angle ellipticity fwhm "
          "flux_detection_total fluxerr_detection_total flux_vis_sersic fluxerr_vis_sersic flux_y_sersic fluxerr_y_sersic flux_j_sersic fluxerr_j_sersic "
          "flux_h_sersic fluxerr_h_sersic").split()
EUCLID_FIRST_Z = 0.1
EUCLID_PHZ = "object_id phz_median phz_70_int_1 phz_70_int_2 phz_95_int_1 phz_95_int_2 phz_flags phz_classification".split()


def euclid(ra, dec, radius=60.0, photo_z=True):
    """Euclid DR1 sources from IRSA: positions, sizes (pixels of 0.1"), fluxes in VIS, Y, J and H (microJy, AB, dust not removed) and photometric
    redshifts of the nearest 80.  Adds sep and layer ('deep' or 'wide').  Empty where DR1 has no coverage (about 1,900 square degrees).

    Slow: 20 s for the sources and 40 s more for the redshifts (December 2026), so find_host asks only with euclid=True.  If the redshifts fail
    the sources are still returned, and attrs['down'] says so.  object_id is an 18-digit integer, negative in the south, and the
    archive says that it need not be unique.  Terms: CC BY-NC 3.0 IGO, with ESA's credit line for DR1."""
    ra, dec = float(ra), float(dec)
    layers = ("deep", "wide") if any(sky.separation(ra, dec, x, y) < 5 * 3600 for x, y in EUCLID_DEEP) else ("wide",)
    t = pd.DataFrame()
    for layer in layers:             # aliases: a bare position_angle is a reserved word to this service
        t = tap(IRSA_TAP, f"SELECT {', '.join('m.' + c for c in EUCLID)} FROM euclid_dr1_mer_catalogue_{layer}_survey m WHERE "
                f"CONTAINS(POINT('ICRS', m.ra, m.dec), CIRCLE('ICRS', {_ra(ra)}, {dec:.6f}, {radius / 3600:.6f})) = 1", ("object_id", "ra", "dec"), timeout=180)
        if len(t):
            break
    if not len(t):
        return pd.DataFrame()
    t = _cone(t.assign(object_id=t.object_id.astype("Int64"), layer=layer), ra, dec, radius)
    if photo_z and len(t):
        try:
            ids = ",".join(str(int(x)) for x in t.object_id[:80])
            p = tap(IRSA_TAP, f"SELECT {', '.join(EUCLID_PHZ)} FROM euclid_dr1_phz_photo_z_{'deep_survey' if layer == 'deep' else 'wide'} WHERE object_id IN ({ids})",
                    EUCLID_PHZ, timeout=180)
            t = t.merge(p.astype({"object_id": "Int64"}).drop_duplicates("object_id", keep=False), on="object_id", how="left")
        except SourceDown as e:
            warnings.warn(f"no photo-z: {e}")
            t.attrs["down"] = [f"Euclid photo-z: {e}"]
    return t


_euclid = euclid         # gather and find_host have an argument of this name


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


def nearby_galaxies(ra, dec, radius=1800.0):
    """Catalogued galaxies with isophotal sizes, all sky: HyperLEDA (VizieR VII/237), with a heliocentric redshift from GLADE+
    (VII/291, spectroscopic) or else 2MRS (J/ApJS/199/26, K < 11.75) or else GLADE+ (computed from a distance).  GLADE+ values
    below GLADE_ZMIN are not used (see vizier_redshifts).

    Columns: name, pgc, ra, dec, a_arcsec (D25 / 2, B = 25 mag/arcsec^2), q (b/a), pa_deg (north through east; NaN if unknown),
    z, z_kind ('spec', 'distance', '' = none), z_src, z_ra, z_dec (original redshift position), sep.
    Rows without a D25 are dropped.  attrs['down'] lists redshift tables that
    failed (the sizes are still returned); SourceDown if HyperLEDA fails.  HyperLEDA reaches B of about 18: complete for the
    hosts of nearby transients, not for dwarfs.  Three requests to VizieR.
    """
    t = vizier("VII/237", ra, dec, radius, ("PGC", "OType", "logD25", "logR25", "PA", "ANames"), row_limit=5000)
    cols = ["name", "pgc", "ra", "dec", "a_arcsec", "q", "pa_deg", "z", "z_kind", "z_src", "z_ra", "z_dec", "sep"]
    if not len(t) or "logD25" not in t:
        return pd.DataFrame(columns=cols)
    d25 = pd.to_numeric(t.logD25, errors="coerce")
    aliases = t.get("ANames", pd.Series("", index=t.index)).astype("string").fillna("")
    o = pd.DataFrame({"name": aliases.str.split().str[0].astype("string").fillna(""), "pgc": pd.to_numeric(t.PGC, errors="coerce"),
                      "ra": t.ra.astype(float), "dec": t.dec.astype(float), "a_arcsec": 3.0 * 10 ** d25,       # log of D25 in 0.1 arcmin
                      "q": 10 ** -pd.to_numeric(t.logR25, errors="coerce").fillna(0.0), "pa_deg": pd.to_numeric(t.PA, errors="coerce")})
    o["row"] = np.arange(len(o))
    o = o[d25.notna().to_numpy()].reset_index(drop=True)
    o.loc[o.name.isin(["", "nan", "-", "--"]) & o.pgc.gt(0), "name"] = "PGC" + o.pgc.astype("Int64").astype(str)
    o["z"], o["z_kind"], o["z_src"], down = np.nan, "", "", []
    o["z_ra"], o["z_dec"] = np.nan, np.nan
    try:
        g = vizier("VII/291/gladep", ra, dec, radius, ("PGC", "HyperLEDA", "zhelio", "f_dL"), row_limit=5000, where=(("f_dL", ">1"),))
    except SourceDown as e:
        g, down = pd.DataFrame(), down + [f"GLADE+: {e}"]
    if len(o) and len(g) and {"zhelio", "f_dL"} <= set(g):
        g = g.assign(f_dL=pd.to_numeric(g.f_dL, errors="coerce"), zhelio=pd.to_numeric(g.zhelio, errors="coerce"))
        g = g[g.f_dL.isin([2, 3]) & np.isfinite(g.zhelio) & g.zhelio.ge(GLADE_ZMIN)]
        led = pd.to_numeric(g.HyperLEDA, errors="coerce") if "HyperLEDA" in g else np.nan       # the PGC number for galaxies without a common name
        g = g.assign(pgc=pd.to_numeric(g.PGC, errors="coerce").fillna(led) if "PGC" in g else led).reset_index(drop=True)
        _glade_matches(o, aliases, g)
    if len(o) and (o.z_kind != "spec").any():
        try:
            m2 = vizier("J/ApJS/199/26/table3", ra, dec, radius, ("cz",), row_limit=5000)
        except SourceDown as e:
            m2, down = pd.DataFrame(), down + [f"2MRS: {e}"]
        if len(m2) and "cz" in m2:      # 2MASS centres a merging pair between its nuclei: give each entry to the galaxy whose core holds it
            m2 = m2[np.isfinite(pd.to_numeric(m2.cz, errors="coerce"))]
            core = np.maximum(6.0, 0.25 * o.a_arcsec.to_numpy(float))
            got = {}
            for r in m2.itertuples():
                u = sky.separation(r.ra, r.dec, o.ra.to_numpy(float), o.dec.to_numpy(float)) / core
                u = np.where(np.isfinite(u), u, np.inf)
                i = int(np.argmin(u))
                if u[i] <= 1 and o.z_kind.iat[i] != "spec" and np.isclose(u, u[i], rtol=0, atol=1e-10).sum() == 1:
                    got.setdefault(i, []).append((u[i], float(r.cz) / sky.C_KMS, float(r.ra), float(r.dec)))
            for i, rows in got.items():
                best = min(rows)[0]
                closest = {r[1:] for r in rows if abs(r[0] - best) <= 1e-10}
                if len(closest) == 1:
                    o.loc[i, ["z", "z_ra", "z_dec"]] = closest.pop()
                    o.loc[i, ["z_kind", "z_src"]] = "spec", "2MRS"
    o = _cone(o[cols[:-1]], ra, dec, radius)
    o.attrs["down"] = down
    return o


# ------------------------------------------------------------------ redshifts
def sdss_redshifts(ra, dec, radius=60.0):
    """SDSS DR17 spectra with ZWARNING = 0: ra, dec, z, z_err, class.  Heliocentric."""
    def check(raw):
        if not raw.startswith(b"#Table"):
            return "not a table: " + raw[:100].decode("utf-8", "replace")
        header = b"\n".join(line for line in raw[:4000].splitlines() if not line.startswith(b"#"))
        return _csv_check("ra", "dec", "z")(header)

    sql = f"SELECT ra, dec, z, zErr AS z_err, class FROM SpecObj WHERE {_where(ra, dec, radius)} AND zWarning = 0 AND class <> 'STAR'"
    raw = fetch("https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch", {"format": "csv", "cmd": sql}, check, suffix="csv")
    t = pd.read_csv(io.BytesIO(raw), comment="#")
    t.columns = t.columns.str.strip().str.lower()
    return _cone(t, ra, dec, radius)


def desi_redshifts(ra, dec, radius=60.0):
    """DESI DR1 primary spectra, ZWARN = 0, galaxies and quasars, DELTACHI2 > 40.  Heliocentric (redrock z)."""
    t = tap("noirlab", "SELECT mean_fiber_ra AS ra, mean_fiber_dec AS dec, z, zerr AS z_err, spectype FROM desi_dr1.zpix WHERE "
            + _where(ra, dec, radius, ("mean_fiber_ra", "mean_fiber_dec")) + " AND zwarn = 0 AND zcat_primary = 't' "
            f"AND spectype <> 'STAR' AND deltachi2 > {DESI_DELTACHI2_MIN}", ("ra", "dec", "z"))
    return _cone(t, ra, dec, radius)


def ned_redshifts(ra, dec, radius=60.0):
    """NED galaxies with a redshift: name, ra, dec, z, z_err, zflag, is_spec, bibcode.

    is_spec describes the technique. Host matching also checks the method and quality in zflag.

    Read the bibcode before trusting a lone value: NED folds in redshifts measured from the supernova itself.  Pairs, triples and
    groups are left out: their position is a centroid (an HI beam for HIPASS J1521-07, between the two galaxies of SN 2005cf),
    not a galaxy.
    """
    t = tap("ned", "SELECT prefname, prefphytype, ra, dec, z, zunc, zflag, z_bibcode FROM NEDTAP.objdir WHERE z IS NOT NULL AND "
            f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {_ra(ra)}, {dec:.6f}, {radius / 3600:.6f})) = 1",
            ("prefname", "prefphytype", "ra", "dec", "z", "zflag"))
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
    import re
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
SPEC_RANK = {"DESI": 0, "SDSS": 1, "GLADE": 2, "NED": 3}


def radii(z, images=None):
    """Search radii in arcsec that find_host uses at heliocentric redshift z (nan allowed): image catalogues ('images'), the big-galaxy
    atlas ('atlas'), spectroscopic redshifts ('spectra': at least 30 kpc, at most 600") and, below z = .03, galaxies with catalogued
    sizes ('leda': 150 kpc, 300-1800"; 0 without a redshift).  images overrides the image radius."""
    ok = z is not None and np.isfinite(z)
    r = images or (120.0 if ok and z < 0.02 else 60.0)
    return dict(images=r, atlas=1800.0 if ok and z < 0.01 else 600.0,
                spectra=min(max(r, 30.0 / sky.COSMO.kpc_per_arcsec(max(z, 1e-3))) if ok else r, 600.0),
                leda=float(np.clip(150.0 / sky.COSMO.kpc_per_arcsec(max(z, 1e-3)), 300.0, 1800.0)) if ok else 0.0)


def surroundings(ra, dec, z=np.nan, radius=None, photo_z=True, verbose=False, z_also=()):
    """Collect every public source the host decision can use.  Returns (dict of tables, dict of problems).

    A source that is down is reported in problems, so a thin answer can be told from a confident one.
    z_also: more trial redshifts (nan allowed) whose search radii are covered too, so one set of replies serves several.
    """
    rr = [radii(x, radius) for x in (z, *z_also)]
    R = {k: max(d[k] for d in rr) for k in rr[0]}
    jobs = {"ls": lambda: legacy_surveys(ra, dec, R["images"], photo_z=photo_z), "ps1": lambda: panstarrs(ra, dec, R["images"]),
            "sga": lambda: galaxy_atlas(ra, dec, R["atlas"]), "sdss": lambda: sdss_redshifts(ra, dec, R["spectra"]),
            "desi": lambda: desi_redshifts(ra, dec, R["spectra"]), "ned": lambda: ned_redshifts(ra, dec, R["spectra"]),
            "glade": lambda: vizier_redshifts(ra, dec, R["spectra"])}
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
            if verbose:
                print(f"  {k}: {'down' if k in bad else len(out[k])}")
    return out, bad


def _rows(t):
    return t is not None and len(t) > 0


def gather(ra, dec, z=np.nan, z_err=np.nan, photo_z=True, verbose=False, nearby=True, rules=None, z_also=(), extras=True, euclid=False):
    """Every reply find_host needs, without deciding: (tables, problems).  decide_tables(ra, dec, z, tables) decides offline.

    z_also: more trial redshifts (nan allowed) covered by the same replies (z_err should then be the largest of their errors), so
    one gathering serves decide_tables at each.  Rows of tables['ls'] carry `fetched`: 'cone' around the transient, or 'atlas' /
    'leda' around the centre of a big galaxy whose centre lies outside the cone (its knots cannot be folded back otherwise).
    'ls_centres' lists those circles as (ra, dec, radius, tag, answered); one that failed is in problems as 'ls_centre'.
    'down' keeps the failed archive names so an offline replay can distinguish missing coverage from an empty field.
    'z_err' keeps the transient's redshift uncertainty for offline replay.
    extras: where Legacy Surveys has no source, or a gap at the transient (hosts.image_gap), ask Gaia DR3 ('gaia': proper motions and
    parallaxes mark the stars); where Pan-STARRS1 has none either, ask the NOIRLab Source Catalog DR2 ('nsc') and the 2MASS
    extended-source catalogue ('xsc').  'radii' holds the search radii covered.  find_host(nearby=False) leaves the extras out, as the
    original rule did.  euclid: also ask Euclid DR1 ('euclid', with 'gaia' where it answers with sources): slow, off by default.
    """
    from . import hosts as H
    ra, dec = H._position(ra, dec)
    rules = rules or (H.NEARBY if nearby else H.RULES)
    z, *z_also = zs = [H.known_z(x) for x in (z, *z_also)]
    T, bad = surroundings(ra, dec, z, photo_z=photo_z, verbose=verbose, z_also=z_also)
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
                extra, ok = legacy_surveys(cra, cdec, rad), True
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
    if not gap:
        ls, ps = H.candidates_from_tractor(T["ls"]), H.candidates_from_ps1(T["ps1"]) if _rows(T["ps1"]) else None
        gap = any(H.image_gap(ra, dec, ls, ps, x, rules) for x in zs)
    if gap or _rows(T.get("euclid")):
        try:
            T["gaia"] = gaia(ra, dec, r_img)
        except SourceDown as e:
            T["gaia"], bad["gaia"] = None, str(e)
    if gap and not _rows(T["ps1"]):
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
        if key == "gaia":
            pm, plx = t.pm_snr.astype(float), t.plx_snr.astype(float)
        elif {"pmra", "pmdec", "parallax", "pmra_ivar", "pmdec_ivar", "parallax_ivar"} <= set(t):
            def significance(col):
                return t[col].astype(float) * np.sqrt(t[col + "_ivar"].astype(float).clip(lower=0))
            pm, plx = np.hypot(significance("pmra"), significance("pmdec")), significance("parallax")
        else:
            continue
        if ((pm >= 20) | (plx >= 20)).any():
            d.require_review("stellar_overlap", f"significant motion or parallax within 1 arcsec of centre ({key})")
            break


def decide_tables(ra, dec, z, T, z_err=None, extra_votes=(), nearby=True, **kw):
    """The host decision from replies gather collected: offline and fast.  Returns a HostDecision.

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
    for key in omitted:
        T.pop(key, None)
    tags = {"atlas"} if "sga" not in omitted else set()
    if near and "leda" not in omitted:
        tags.add("leda")
    centres = [c for c in T.get("ls_centres", ()) if c[3] in tags]
    if isinstance(T.get("radii"), dict):        # gathered, perhaps for several redshifts: keep what a search at this z would have found
        def cut(t, rad):
            return t[sky.separation(ra, dec, t.ra.to_numpy(float), t.dec.to_numpy(float)) <= rad + 1e-6] if _rows(t) else t
        for k, rad in (("ps1", R["images"]), ("sga", R["atlas"]), ("sdss", R["spectra"]), ("desi", R["spectra"]), ("ned", R["spectra"]),
                       ("glade", R["spectra"]), ("leda", R["leda"]), ("gaia", R["images"]), ("nsc", R["images"]), ("euclid", R["images"])):
            if k in T:
                T[k] = cut(T[k], rad)
        if _rows(T.get("ls")) and "fetched" in T["ls"]:
            ls, f = T["ls"], T["ls"].fetched.astype(str).to_numpy()
            inside = sky.separation(ra, dec, ls.ra.to_numpy(float), ls.dec.to_numpy(float)) <= R["images"] + 1e-6
            for c in centres:       # a centre inside the wider cone of another trial redshift: a search at this z would have fetched it
                inside |= sky.separation(c[0], c[1], ls.ra.to_numpy(float), ls.dec.to_numpy(float)) <= c[2] + 1e-6
            T["ls"] = ls[((f == "cone") & inside) | np.isin(f, list(tags))]
    more = rules.extras              # the original rule knew no Gaia test and no fallback catalogues
    cands, votes, tried = [], list(extra_votes), {v.family for v in extra_votes}
    big = H.isophote_vote(ra, dec, T["sga"]) if T.get("sga") is not None else None
    star = (lambda c: H.mark_gaia_stars(c, T["gaia"])) if more and _rows(T.get("gaia")) else (lambda c: c)
    ls = star(H.candidates_from_tractor(T["ls"], star_snr=rules.star_snr)) if _rows(T.get("ls")) else None
    ps = star(H.candidates_from_ps1(T["ps1"])) if _rows(T.get("ps1")) else None
    fb = [star(f(T[k])) for k, f in (("nsc", H.candidates_from_nsc), ("xsc", H.candidates_from_xsc)) if more and _rows(T.get(k))]
    cands = [c for c in (ls, ps, *fb) if c is not None]
    gap = more and ls is not None and any(H.image_gap(ra, dec, ls, c, z, rules) for c in cands[1:2])
    if gap:                                  # the next image catalogue votes and is searched first
        cands = [*cands[1:], ls]
    eu = star(H.candidates_from_euclid(T["euclid"])) if _rows(T.get("euclid")) else None
    if eu is not None:                       # deeper than all others, but it cuts big galaxies into pieces: nearby it comes last
        cands = [*cands, eu] if cands and np.isfinite(z) and z < EUCLID_FIRST_Z else [eu, *cands]
    rows = []
    for key, src in (("desi", "DESI"), ("sdss", "SDSS"), ("glade", "GLADE"), ("ned", "NED")):
        t = T.get(key)
        if t is not None and len(t):
            t = t[host_spec_mask(t.assign(src=src), default=key in ("desi", "sdss"))]
            rows.append(pd.DataFrame({"ra": t.ra, "dec": t.dec, "z": t.z, "src": src, "rank": SPEC_RANK[src],
                                      "spectype": t.get("spectype", t.get("class")), "pedigree": t.get("pedigree", "independent")}))
    spec = H.SpecZ(pd.concat(rows, ignore_index=True) if rows else None)
    prim = ls if not gap and ls is not None and (~ls.is_star.astype(bool)).any() else ps if ps is not None else next(iter(fb), None)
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
    return decision


def find_host(ra, dec, z=np.nan, z_err=np.nan, extra_votes=(), photo_z=True, verbose=False, nearby=True, refresh=False, euclid=False, **kw):
    """One call from a position to an identified host, using public archives.

    Returns (HostDecision, problems, tables).  problems lists the archives that did not answer.
    z: heliocentric; negative for the nearest galaxies.  nan, None or a sentinel such as -9, -99 or 99 is no redshift.
    z_cmb: optional redshift for physical separation and mass proxy. Both use z as an approximation if omitted.
    refresh=True asks for fresh catalogue replies, including from the parallel position queries.
    nearby: below hosts.NEARBY.near_zmax (z = .03) also ask HyperLEDA, GLADE+ and 2MRS for catalogued galaxies with D25 sizes and
    redshifts (table 'leda') and let them review the answer (hosts.decide_nearby); at any z a host named by galaxy catalogues
    alone is at most fair.  nearby=False is the original decision rule (hosts.decide with RULES).  A failed 'leda' leaves the
    answer of hosts.decide and is listed in problems.  Same as decide_tables(ra, dec, z, *gather(ra, dec, z)).
    euclid=True also asks Euclid DR1 (about 1,900 square degrees; a minute more per transient): fainter hosts, photometric redshifts and near-infrared
    fluxes.  From z = EUCLID_FIRST_Z on, or without a redshift, it then gives the image vote.
    """
    from . import hosts as H
    rules = kw.pop("rules", H.NEARBY if nearby else H.RULES)
    with _refreshing(refresh):
        T, bad = gather(ra, dec, z, z_err, photo_z=photo_z, verbose=verbose, nearby=nearby, rules=rules, extras=rules.extras, euclid=euclid)
    decision = decide_tables(ra, dec, z, dict(T, down=sorted(bad)), z_err, extra_votes, nearby=nearby, rules=rules, **kw)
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
        d, bad, _ = find_host(float(r["ra"]), float(r["dec"]), _num(r.get("z")), _num(r.get("z_err")), **kw)
        o.update(d.row())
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


RULES_REVISION = 8       # raise it with every change of the host rules or of what is fetched: rows saved under another number are decided again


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


def _host_results(parts, signature):
    """A CSV alone cannot establish the options or the full-precision input of an earlier run."""
    last = {}
    if not parts.exists():
        return last
    with parts.open("rb") as src:
        for i, line in enumerate(src, 1):
            try:
                row = json.loads(line)
                saved = row.pop("_options", None)
                key = _host_key(row)
                if signature and signature == saved and "status" in row and "down" in row:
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
    Set z_cmb_column to the name of a distance-redshift column to use it per row, including in the cache key.
    Missing entries then give no physical separation or mass proxy. By default extra columns, even one named z_cmb,
    are copied only and find_host uses z as an approximation unless given a scalar z_cmb.
    Identical inputs share a lookup. The CSV preserves every input row in order, including duplicate names.
    With retry_down, rows whose `down` column names a failed archive (or 'error') are asked again. refresh=True also
    bypasses the reply cache. Old records without option metadata or from an older RULES_REVISION are recomputed. Columns: name, ra,
    dec, z, z_err, HostDecision.row() (host_class, p_host, p_other, p_none, host and runner-up ...), down, problems, secs (seconds for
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
    if any(isinstance(v, (float, np.floating)) and abs(v) >= 2**53 for v in T.name):
        raise ValueError("names are floating-point numbers too large to be exact. Read ids as strings or integers")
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
            f.write(json.dumps(dict(o, _options=signature)) + "\n")
        last[_host_key(o)] = o
        if verbose:
            p = o.get("p_host")
            print(f"  {k + 1}/{n} {o['name']}: {o.get('host_class') or o.get('status')}{f' p_host {p:.2f}' if p is not None else ''} {o['secs']:.0f} s"
                  f"{' (asked again next run: ' + o['down'] + ')' if o['down'] else ''}", flush=True)

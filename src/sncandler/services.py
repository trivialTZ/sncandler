"""Getting data from the supernova services: ATLAS and ZTF (IPAC) forced photometry, TNS, WISeREP.

One small layer serves all four:
  * Secrets come from environment variables or from a file the user names (KEY=VALUE lines or netrc entries).  They go
    only to the service's own host and never into output, logs, ledgers, cache keys or exceptions: redact() masks every
    value this process has read, and the dry-run printout masks them too.
  * Pacing per method; HTTP 429 waits for Retry-After; a GET or DELETE is retried after a network error, a POST never is
    (it may have created a job); redirects are followed by hand, never to another host with credentials or a body; reads
    are bounded.
  * dry_run=True prints exactly what would be sent (secrets masked) and sends nothing, writes nothing.
  * Forced photometry keeps a ledger on disk: one JSON per item, written atomically, one process at a time.  A stopped
    run resumes without submitting anything twice.
  * A service that fails raises query.SourceDown (Refused when it refuses us).  Failure is never "no data".

These calls send names and positions to the services: use them for public transients.  ATLAS and IPAC run under the
user's personal account: nothing here submits a request unless asked.  The two state machines were tested on a
local fake server and their parsers on saved real replies, not by live submission.

Units: ra, dec in degrees; ATLAS windows in MJD; IPAC windows in JD (mjd_min / mjd_max are converted, JD = MJD + 2400000.5).
"""
from __future__ import annotations

import base64
import calendar
import fcntl
import hashlib
import http.client
import io
import json
import os
import re
import socket
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
import zlib
from collections import Counter
from contextlib import contextmanager
from html.parser import HTMLParser
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import query, sky
from .query import SourceDown

_SECRETS: set = set()
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


class Refused(SourceDown):
    """The service refused us (credentials, a request it rejects, a limit that did not clear).  Stop and look."""


class NoSecret(RuntimeError):
    """A credential is not in the environment or the secrets file.  The message names the variable, never a value."""


class Busy(RuntimeError):
    """Another process holds this work folder."""


def _utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _age(utc):
    """Seconds since a UTC stamp written by _utc()."""
    return time.time() - calendar.timegm(time.strptime(utc, "%Y-%m-%dT%H:%M:%SZ"))


# ------------------------------------------------------------------ secrets
def _register(v):
    if v and len(v) >= 4:
        _SECRETS.add(v)
    return v


def redact(text):
    """Text with every secret this process has read (and its URL-encoded forms) replaced by <redacted>, and the value of
    any api_key= / personal_api_key= / userpass= / password= / token= field masked whatever it holds."""
    s = str(text)
    for v in sorted(_SECRETS, key=len, reverse=True):
        for f in {v, urllib.parse.quote(v, safe=""), urllib.parse.quote_plus(v)}:
            s = s.replace(f, "<redacted>")
    return re.sub(r"(?i)\b(api_key|personal_api_key|userpass|password|token)=([^&\s\"']+)", r"\1=<redacted>", s)


def read_secrets(path):
    """A secrets file -> dict.  KEY=VALUE lines ('export ' and quotes stripped) and netrc entries 'machine HOST login L
    password P', read as HOST.login and HOST.password.  Lines that start with '#' are skipped; after a value, ' #' starts a
    comment.  Warns if others can read the file."""
    p = Path(path).expanduser()
    if p.stat().st_mode & 0o077:
        warnings.warn(f"{p} can be read by other users: chmod 600 it")
    lines, d = [x.strip() for x in p.read_text().splitlines() if not x.lstrip().startswith("#")], {}
    toks, host, i = [(t, n) for n, x in enumerate(lines) for t in x.split()], None, 0
    while i < len(toks) - 1:
        (t, n), (v, _) = toks[i], toks[i + 1]
        if t.startswith("#"):                             # not a value (those are stepped over): the rest of the line is a comment
            i = next((j for j in range(i, len(toks)) if toks[j][1] != n), len(toks))
            continue
        if t == "machine":
            host = v
        elif t in ("login", "password", "account") and host:
            d[f"{host}.{t}"] = v
        i += 2 if t in ("machine", "login", "password", "account") else 1
    for line in lines:
        if "=" in line:
            k, v = line.split("=", 1)
            q = re.match(r"\s*(['\"])(.*?)\1\s*(?:#.*)?$", v)
            d[re.sub(r"^export\s+", "", k.strip())] = q.group(2) if q else re.split(r"\s+#", v.strip())[0].strip("'\"")
    for v in d.values():
        _register(v)
    return d


def secret(*names, file=None, what="", required=True):
    """The first non-empty value among names: environment variables first, then the secrets file.  Registered for redaction."""
    for n in names:
        v = os.environ.get(n, "").strip()
        if v:
            return _register(v)
    if file:
        d = read_secrets(file)
        for n in names:
            if d.get(n):
                return d[n]
    if required:
        raise NoSecret(f"{what or names[0]}: set {names[0]} in the environment or name a secrets file that holds it")
    return None


# ------------------------------------------------------------------ HTTP
class Reply(NamedTuple):
    status: int | None
    body: bytes
    headers: dict
    kind: str        # ok | http_error | no_response (it may have reached the server) | connect_error (it did not) | too_big | dry_run


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _opener():
    try:
        ctx = query._tls()
    except Exception:                    # noqa: BLE001
        import ssl
        ctx = ssl.create_default_context()
    return urllib.request.build_opener(_NoRedirect, urllib.request.HTTPSHandler(context=ctx))


def _retry_after(h):
    try:
        return max(float(h.get("Retry-After") or h.get("retry-after")), 1.0)
    except (TypeError, ValueError):
        return 30.0


def _not_sent(e):
    r = getattr(e, "reason", e)
    return isinstance(r, (ConnectionRefusedError, socket.gaierror)) or any(w in str(r).lower() for w in ("refused", "name or service", "nodename", "unreachable", "resolution"))


class Client:
    """HTTP for one service.  auth: headers sent only to the base host.  gaps: seconds between requests (GET apart from
    the writing methods).  dry_run: print every request, secrets masked, and send nothing."""

    def __init__(self, base, auth=None, headers=None, gaps=None, timeout=60, dry_run=False, sleep=time.sleep, retries=5, max_429=30):
        sp = urllib.parse.urlsplit(base)
        self.base, self.origin = base.rstrip("/"), (sp.scheme, sp.netloc)
        self.auth, self.headers = dict(auth or {}), {"User-Agent": query.AGENT, **(headers or {})}
        self.gaps = {"GET": 0.25, "POST": 2.0, "DELETE": 2.0, **(gaps or {})}
        self.timeout, self.dry_run, self.sleep, self.retries, self.max_429 = timeout, dry_run, sleep, retries, max_429
        self._last, self.count, self.sent, self._op = {}, Counter(), [], None

    def same_host(self, url):
        sp = urllib.parse.urlsplit(url)
        return (sp.scheme, sp.netloc) == self.origin

    def _pace(self, method):
        k = "GET" if method == "GET" else "write"
        wait = self.gaps.get(method, 2.0) - (time.monotonic() - self._last.get(k, -1e9))
        if wait > 0:
            self.sleep(wait)
        self._last[k] = time.monotonic()

    def request(self, method, url, data=None, params=None, max_bytes=50_000_000, _hops=0):
        full = url + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
        body = urllib.parse.urlencode(data).encode() if data is not None else None
        hdr = {**self.headers, **(self.auth if self.same_host(full) else {})}
        if body is not None:
            hdr["Content-Type"] = "application/x-www-form-urlencoded"
        if self.dry_run:
            shown = {k: "<redacted>" if k in self.auth or k.lower() == "authorization" else v for k, v in hdr.items()}
            line = redact(f"DRY-RUN {method} {full}\n  headers {json.dumps(shown)}" + (f"\n  body    {body.decode()}" if body else ""))
            print(line)
            self.sent.append(line)
            return Reply(None, b"", {}, "dry_run")
        self._op = self._op or _opener()
        n429 = nnet = 0
        while True:
            self._pace(method)
            self.count[method] += 1
            try:
                with self._op.open(urllib.request.Request(full, data=body, headers=hdr, method=method), timeout=self.timeout) as r:
                    b = query.read_body(r, max_bytes + 1)
                    return Reply(r.status, b, dict(r.headers), "ok") if len(b) <= max_bytes else Reply(r.status, b"", dict(r.headers), "too_big")
            except urllib.error.HTTPError as e:
                h = dict(e.headers or {})
                nxt = urllib.parse.urljoin(full, h.get("Location", "")) if e.code in (301, 302, 303, 307, 308) and h.get("Location") else None
                if nxt and _hops < 3 and (self.same_host(nxt) or method == "GET"):     # never carry a body or credentials elsewhere
                    e.close()
                    keep = e.code in (307, 308) and self.same_host(nxt)
                    return self.request(method if keep else "GET", nxt, data if keep else None, None, max_bytes, _hops + 1)
                if e.code == 429 and n429 < self.max_429:
                    e.close()
                    n429 += 1
                    self.sleep(min(_retry_after(h), 900.0) + 1.0)
                    continue
                try:
                    eb = e.read(20000)
                except Exception:        # noqa: BLE001
                    eb = b""
                finally:
                    e.close()
                return Reply(e.code, eb, h, "http_error")
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:
                nnet += 1
                if method == "POST" or nnet > self.retries:       # a POST may have created a job: never send it twice
                    return Reply(None, type(e).__name__.encode(), {}, "connect_error" if _not_sent(e) else "no_response")
                self.sleep(min(30.0 * 2 ** (nnet - 1), 600.0))


# ------------------------------------------------------------------ ledger
class Ledger:
    """work/ledger/<key>.json, one per item, written atomically (mode 600); work/state.json; work/log.txt (redacted);
    lock() lets one process at a time change the folder.  create=False (a dry run): reads, prints, writes nothing."""

    def __init__(self, root, create=True):
        self.root, self.frozen = Path(root).expanduser(), not create
        self.dir = self.root / "ledger"
        if create:
            self.dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.dir, 0o700)

    def load(self):
        out = {}
        for p in sorted(self.dir.glob("*.json")):
            try:
                out[p.stem] = json.loads(p.read_text())
            except ValueError:
                raise RuntimeError(f"ledger record {p.name} cannot be read: look at it before running again") from None
        return out

    def _write(self, p, obj):
        if self.frozen:
            return
        tmp = p.with_name("." + p.name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)

    def put(self, key, rec):
        if not _KEY.fullmatch(key):
            raise ValueError(f"ledger key {key!r}: letters, digits, _ . - only (64 at most)")
        self._write(self.dir / f"{key}.json", rec)

    def drop(self, key):
        if not self.frozen:
            (self.dir / f"{key}.json").unlink(missing_ok=True)

    def state(self):
        p = self.root / "state.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save_state(self, s):
        self._write(self.root / "state.json", s)

    def log(self, msg, echo=True):
        line = f"{_utc()} {redact(msg)}"
        if echo:
            print(line, flush=True)
        if not self.frozen:
            with open(self.root / "log.txt", "a") as f:
                f.write(line + "\n")

    @contextmanager
    def lock(self):
        if self.frozen:
            yield
            return
        fh = open(self.dir / ".lock", "a+")
        try:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.seek(0)
                raise Busy(f"another process works in {self.root}: {fh.read().strip()[:80]}") from None
            fh.seek(0)
            fh.truncate()
            fh.write(f"{socket.gethostname()} pid {os.getpid()} since {_utc()}\n")
            fh.flush()
            yield
        finally:
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            finally:
                fh.close()


def _write_bytes(path, data):
    # Workers asking for the same spectrum must not share the temporary file.
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp as f:
            f.write(data)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _targets(t, window):
    """Target table -> DataFrame(tag, ra, dec, *window), checked.  Tags are the user's ids; they name files and appear in
    the job comment sent to the server, so use plain ids (letters, digits, _ . -)."""
    d = (t if isinstance(t, pd.DataFrame) else pd.DataFrame(t)).copy()
    if {"mjd_min", "mjd_max"} <= set(d) and window[0] == "jdstart" and not set(window).intersection(d):
        d["jdstart"], d["jdend"] = d.mjd_min.astype(float) + 2400000.5, d.mjd_max.astype(float) + 2400000.5
    miss = [c for c in ("tag", "ra", "dec", *window) if c not in d]
    if miss:
        raise ValueError(f"targets need columns {miss}")
    if d.tag.isna().any():
        raise ValueError("every target needs a tag")
    d["tag"] = d.tag.astype(str)
    bad = [g for g in d.tag if not _KEY.fullmatch(g)]
    if bad or d.tag.duplicated().any():
        raise ValueError(f"tags must be unique and plain (letters, digits, _ . -): {bad[:3] or list(d.tag[d.tag.duplicated()][:3])}")
    for c in ("ra", "dec", *window):
        d[c] = d[c].astype(float)
    off = ~(d.ra.between(0, 360, inclusive="left") & d.dec.between(-90, 90) & (d[window[0]] < d[window[1]])
            & np.isfinite(d[window[0]]) & np.isfinite(d[window[1]]))
    if off.any():
        raise ValueError(f"targets out of range (ra 0-360, dec -90-90, window start < end): {list(d.tag[off][:3])}")
    return d.reset_index(drop=True)


# ------------------------------------------------------------------ ATLAS forced photometry
ATLAS_URL = "https://fallingstar-data.com/forcedphot"
_DONE = ("collected", "failed", "lost", "rejected", "cancelled")


def looks_like_atlas(data):
    """True for an ATLAS forced-photometry text reply (first line '###MJD ... uJy ...')."""
    head = data[:2000].decode("utf-8", "replace").lstrip()
    first = head.splitlines()[0] if head else ""
    return first.startswith("###") and "MJD" in first and "uJy" in first


def _same_request(rec, pay):
    """Does a server task, or a ledger payload, ask for the position (1e-5 deg), window (1e-4 d) and images of `pay`?
    None when the record does not say."""
    keys = ("ra", "dec", "mjd_min", "mjd_max")
    if any(k not in rec for k in keys):
        return None
    if rec.get("mpc_name") or any(rec[k] is None for k in keys):          # a moving target, or an open window: not ours
        return False
    try:
        d = [abs(float(rec[k]) - float(pay[k])) for k in keys]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(d).all():
        return None
    return max(d[:2]) <= 1e-5 and max(d[2:]) <= 1e-4 and str(rec.get("use_reduced", False)).lower() == str(pay.get("use_reduced", False)).lower()


class AtlasForced:
    """ATLAS forced photometry for many positions, resumable.  Read the replies with lightcurves.read_atlas_forced.

        a = AtlasForced("work/atlas", secrets_file="~/.my_secrets")       # token: env ATLAS_FP_TOKEN or the file
        a.run(targets)          # tag, ra, dec, mjd_min, mjd_max; submit, wait, collect, delete until every target ends
        a.status()              # counts from the ledger only; no network, no token
        a.retry(tag)            # send a target again that ended without a light curve (failed, lost, rejected, cancelled)

    Server facts (API guide, /api/schema/ and the atlasserver source, read 2026-11-01): POST /queue/ -> 201 with id and
    url; GET /queue/<id>/ (finishtimestamp, error_msg, result_url); DELETE /queue/<id>/ -> 204; GET /queuepositions.json
    lists this account's unfinished tasks; 60 writes and 600 reads a minute per user, 429 with Retry-After; more than 500
    queued tasks -> HTTP 400 'too many queued tasks'; result_url is short-lived, so a result is fetched as soon as its task
    finishes, and the task is then deleted from the server, as the guide asks.
    Safety: a 'submitting' record is written before each POST.  A POST without a clear answer is never re-sent: it is
    settled from the server's own task listing (each task carries the comment '<prefix> <tag>'), which also rebuilds a
    lost ledger: nothing is submitted before that listing has answered.  A task is taken over only if its position, window
    and images are those asked for; any other task under the same tag is counted and left alone.  Two work folders
    that ask for the same thing under the same prefix share a task, and the first to collect it deletes it: give each its prefix.
    A tag stands for one request: with another position or window it is refused, never answered with the old light curve
    (to follow a supernova further, use a new tag or folder).
    A target the server rejects (400 / 422) is not retried; a refused token (401 / 403) stops everything.
    The token (env ATLAS_FP_TOKEN, or ATLAS_FP_TOKEN / a netrc entry for fallingstar-data.com in the secrets file) is
    checked for shape locally and sent only to the API host.  Files: work/ledger/<tag>.json, work/raw/<tag>.txt, work/log.txt.
    Checked offline against a local fake server: resume, throttle, queue caps, uncertain POST, lost ledger, a listing
    that fails, the same tag for another position, a stop at every write, refused token, foreign redirect, lock, dry run.
    That the listing carries ra, dec, mjd_min and mjd_max was read in the atlasserver source (2026-12-23), not live.
    """

    def __init__(self, work, secrets_file=None, base=ATLAS_URL, dry_run=False, prefix="sncandler", max_queued=400, submit_gap=2.0,
                 read_gap=0.25, max_result_bytes=5_000_000, sleep=time.sleep):
        self.led, self.base, self.dry_run, self.prefix = Ledger(work, create=not dry_run), base.rstrip("/"), dry_run, prefix
        self.raw = self.led.root / "raw"
        if not dry_run:
            self.raw.mkdir(exist_ok=True)
        self.secrets_file, self.max_queued, self.max_bytes, self.sleep = secrets_file, max_queued, max_result_bytes, sleep
        self.gaps = {"GET": read_gap, "POST": submit_gap, "DELETE": submit_gap}
        self._c = None

    def _client(self):
        if self._c is None:
            if self.dry_run:
                tok = "<ATLAS_FP_TOKEN>"
            else:
                tok = secret("ATLAS_FP_TOKEN", urllib.parse.urlsplit(self.base).netloc + ".password", file=self.secrets_file, what="ATLAS token")
                if not re.fullmatch(r"[A-Za-z0-9]{20,128}", tok):
                    raise NoSecret("the ATLAS token does not look like an API token (value not shown)")
            self._c = Client(self.base, auth={"Authorization": "Token " + tok}, headers={"Accept": "application/json"}, gaps=self.gaps,
                             dry_run=self.dry_run, sleep=self.sleep)
        return self._c

    def payload(self, t):
        return {"ra": f"{t['ra']:.7f}", "dec": f"{t['dec']:.7f}", "mjd_min": f"{t['mjd_min']:.5f}", "mjd_max": f"{t['mjd_max']:.5f}",
                "use_reduced": "false", "send_email": "false", "comment": f"{self.prefix} {t['tag']}"}

    def _get(self, url):
        r = self._client().request("GET", url)
        if r.status in (401, 403):
            raise Refused(f"ATLAS refused the token (HTTP {r.status}); nothing was changed")
        try:
            return r.status, json.loads(r.body.decode("utf-8", "replace")) if r.status == 200 else None
        except ValueError:
            return r.status, None

    def _queue(self):
        """{task id: position} of the account's unfinished tasks, or None if the server did not answer."""
        d = self._get(self.base + "/queuepositions.json")[1]
        if not isinstance(d, dict) or not isinstance(d.get("queuepositions"), dict):
            return None
        return {int(k): int(v) if v is not None else -1 for k, v in d["queuepositions"].items()}

    def _listing(self):
        """{tag: [task record]} of this prefix's light-curve tasks on the server (all pages), or None on failure."""
        url, found, rx = self.base + "/queue/?format=json&pagesize=100", {}, re.compile(re.escape(self.prefix) + r" (\S+)$")
        for _ in range(500):
            d = self._get(url)[1]
            if not isinstance(d, dict) or not isinstance(d.get("results"), list):
                return None
            for t in d["results"]:
                if not isinstance(t, dict):
                    return None
                m = rx.match(str(t.get("comment") or ""))
                if m and (t.get("request_type") or "FP") == "FP":
                    if not str(t.get("id")).isdigit() or not t.get("url") or not self._client().same_host(t["url"]):
                        return None                         # cannot conclude that an unanswered POST created no task
                    found.setdefault(m.group(1), []).append(dict(t, id=int(t["id"])))
            url = d.get("next")
            if not url:
                return found
            if not self._client().same_host(url):
                return None
        return None

    def _reconcile(self, led, T, only_uncertain=False):
        """Adopt this round's server tasks that the ledger lacks; settle 'submitting' records left by an unanswered POST."""
        c, unsure = Counter(), [g for g, r in led.items() if r.get("state") == "submitting"]
        if only_uncertain and not unsure:
            return c
        if any(led[g]["payload"].get("comment") != f"{self.prefix} {g}" for g in unsure):
            raise ValueError("ATLAS: resume an unanswered POST with its original prefix so the task can be found")
        found = self._listing()
        if found is None:
            c["listing_failed"] += 1
            return c
        want = {**{g: led[g]["payload"] for g in unsure}, **{t["tag"]: self.payload(t) for t in T.to_dict("records")}}
        for tag, tasks in sorted(found.items()):
            if tag not in want:
                continue                                  # not in this target list: not ours to touch
            rec = led.get(tag)
            if rec is not None and rec.get("id") is not None:
                c["ledger_id_differs_from_server"] += all(rec["id"] != t["id"] for t in tasks)
                continue
            if rec is not None and rec.get("state") != "submitting":
                continue
            same = [_same_request(t, want[tag]) for t in tasks]
            if None in same:
                raise SourceDown("ATLAS: the task list gives no position or window, so it cannot be told whose tasks carry our tags; nothing was "
                                 "submitted.  Delete those tasks by hand or use another prefix")
            c["same_tag_other_request"] += same.count(False)    # sent from another folder or by another user: neither adopted nor deleted
            tasks = sorted((t for t, k in zip(tasks, same) if k), key=lambda t: t["id"])
            if not tasks:
                continue
            c["duplicate_tag_on_server"] += len(tasks) > 1      # reported, never deleted automatically
            led[tag] = dict(tag=tag, payload=want[tag], state="queued", id=tasks[0]["id"], url=tasks[0].get("url"), adopted_utc=_utc(), compared=True)
            self.led.put(tag, led[tag])
            c["adopted"] += 1
        for tag in unsure:
            if led.get(tag, {}).get("state") == "submitting":      # not on the server: the POST created nothing
                self.led.drop(tag)
                del led[tag]
                c["uncertain_cleared"] += 1
        return c

    def _other_file(self, r, data=None):
        """Check a returned curve against the target (2 arcsec) and window. Recheck old files only for tasks adopted by tag alone."""
        if data is None and (r.get("state") != "collected" or not r.get("adopted_utc") or r.get("compared")):
            return False
        try:
            if data is None:
                data = (self.raw / f"{r['tag']}.txt").read_bytes()
            w = [x.split() for x in data.decode("utf-8", "replace").splitlines() if x.strip()]
            i, j = w[0].index("RA"), w[0].index("Dec")
            mjd, ra, dec = np.array([[float(x[k]) for k in (0, i, j)] for x in w[1:]]).T
        except (OSError, ValueError, IndexError):          # no file, or no epoch in it: nothing to compare
            return False
        q = {k: float(v) for k, v in r["payload"].items() if k in ("ra", "dec", "mjd_min", "mjd_max")}
        return bool((sky.separation(q["ra"], q["dec"], ra, dec) > 2).any() or mjd.min() < q["mjd_min"] - 1 or mjd.max() > q["mjd_max"] + 1)

    def _load(self, write=False):
        """The ledger; a light curve that belongs to another request counts as failed, so retry(tag) can send the target."""
        led = self.led.load()
        for g, r in led.items():
            if self._other_file(r):
                r.update(state="failed", other_id=r.pop("id", None), reason="the stored light curve is for another position or window (taken over by an earlier version)")
                if write:
                    self.led.put(g, r)
        return led

    def _differs(self, led, T):
        """Tags whose ledger record holds another position or window than this table."""
        return [t["tag"] for t in T.to_dict("records") if t["tag"] in led and _same_request(led[t["tag"]].get("payload") or {}, self.payload(t)) is False]

    def _checked(self, T):
        """The ledger, after refusing a table that asks for something else under a known tag."""
        led = self._load(write=not self.dry_run)
        bad = self._differs(led, T)
        if bad:
            old, new = led[bad[0]]["payload"], self.payload(T[T.tag == bad[0]].iloc[0])
            raise ValueError(f"{len(bad)} tags are in the ledger with another position or window, e.g. {bad[0]}: " + ", ".join(f"{k} {old[k]} -> {new[k]}" for k in ("ra", "dec", "mjd_min", "mjd_max") if old[k] != new[k])
                             + ".  Nothing was sent: give a new request a new tag or another work folder, or call retry(tag) first if the old one ended without a light curve.  collect() still fetches what was sent before")
        return led

    def _submit(self, led, T, max_submit):
        c = Counter()
        todo = [t for t in T.to_dict("records") if t["tag"] not in led]
        c["unsubmitted_before"] = len(todo)
        if any(r.get("state") == "submitting" for r in led.values()):
            c["uncertain_pending"] = sum(r.get("state") == "submitting" for r in led.values())
            return c                                        # settle those first: never risk a duplicate
        if not todo:
            return c
        qp = self._queue()
        n_open = len(qp) if qp is not None else sum(r.get("state") == "queued" for r in led.values())
        c["queuepositions_unavailable"] += qp is None
        c["account_unfinished"] = n_open
        for t in todo[:max(0, min(self.max_queued - n_open, max_submit))]:
            rec = dict(tag=t["tag"], payload=self.payload(t), state="submitting", submit_started_utc=_utc())
            if self.dry_run:
                self._client().request("POST", self.base + "/queue/", data=rec["payload"])
                c["would_submit"] += 1
                continue
            self.led.put(t["tag"], rec)
            led[t["tag"]] = rec
            r = self._client().request("POST", self.base + "/queue/", data=rec["payload"])
            try:
                d = json.loads(r.body.decode("utf-8", "replace")) if r.body else {}
            except ValueError:
                d = {}
            d = d if isinstance(d, dict) else {}
            if r.status in (200, 201) and d.get("id") is not None and d.get("url"):
                ok = self._client().same_host(d["url"])
                rec.update(state="queued" if ok else "rejected", id=int(d["id"]), url=d["url"], submit_http=r.status, submitted_utc=_utc(),
                           **({} if ok else {"reason": "task url on another host"}))
                self.led.put(t["tag"], rec)
                c["submitted" if ok else "rejected"] += 1
                continue
            text = (json.dumps(d) if d else r.body.decode("utf-8", "replace"))[:300]
            if r.status == 400 and "too many queued tasks" in text.lower():
                self.led.drop(t["tag"])
                del led[t["tag"]]
                c["server_queue_cap"] += 1
                break
            if r.status in (401, 403):
                self.led.drop(t["tag"])
                del led[t["tag"]]
                raise Refused(f"ATLAS refused the token (HTTP {r.status}); nothing was submitted")
            if r.status in (400, 422):
                rec.update(state="rejected", submit_http=r.status, reason=redact(text))
                self.led.put(t["tag"], rec)
                c["rejected"] += 1
                continue
            rec.update(submit_http=r.status, submit_answer=r.kind)    # 5xx or no answer: maybe queued; the listing settles it
            self.led.put(t["tag"], rec)
            c["submit_uncertain"] += 1
            break
        return c

    def _delete(self, r, c):
        # A retry of an old deletion can bypass both the queue check and the check of the downloaded file.
        if r.get("adopted_utc") and not r.get("compared"):
            st, d = self._get(r["url"])
            if st != 404:
                if not isinstance(d, dict):
                    c["task_read_failed"] += 1
                    return
                if self._not_ours(r, d, c):
                    return
        x = self._client().request("DELETE", r["url"])
        r.update(delete_http=x.status, deleted=x.status in (200, 202, 204, 404))
        self.led.put(r["tag"], r)
        c["deleted" if r["deleted"] else "delete_retry"] += 1

    def _gone(self, r, why, c):
        """The server no longer has this task: 'collected' if its file was written after the task was sent (an earlier run
        stopped between the delete and the ledger), else 'lost'."""
        p, sent = self.raw / f"{r['tag']}.txt", r.get("submitted_utc") or r.get("adopted_utc")
        recent = sent and p.is_file() and time.time() - p.stat().st_mtime <= _age(sent) + 1
        if recent and looks_like_atlas(data := p.read_bytes()) and not self._other_file(r, data):
            r.update(state="collected", collected_utc=_utc(p.stat().st_mtime), deleted=True, note="the task was gone, its file was here")
            c["collected"] += 1
        else:
            r.update(state="lost", lost_utc=_utc(), reason=why)
            c["lost"] += 1
        self.led.put(r["tag"], r)

    def _not_ours(self, r, d, c):
        """A task for another position or window, taken over by an earlier version: its result is not stored, and it is not deleted."""
        same = _same_request(d, r["payload"])
        if same is None and r.get("adopted_utc") and not r.get("compared"):
            raise SourceDown("ATLAS: the position or window of an old adopted task cannot be verified")
        if same is not False:
            if same and r.get("adopted_utc"):
                r["compared"] = True
            return False
        r.update(state="failed", other_id=r.pop("id"), reason="the server task is for another position or window")
        self.led.put(r["tag"], r)
        c["failed"] += 1
        return True

    def _collect(self, led):
        c = Counter()
        open_ = sorted((r for r in led.values() if r.get("state") == "queued"), key=lambda x: x["tag"])
        undel = [r for r in led.values() if r.get("state") in ("collected", "failed") and r.get("id") and not r.get("deleted")]
        c["queued_before"] = len(open_)
        qp = self._queue() if open_ else {}
        c["queuepositions_unavailable"] += qp is None
        for r in open_:
            if qp is not None and r["id"] in qp:
                c["still_in_queue"] += 1
                continue
            st, d = self._get(r["url"])
            if st == 404:
                self._gone(r, "task 404 before collection", c)
                continue
            if not isinstance(d, dict):
                c["task_read_failed"] += 1
                continue
            if self._not_ours(r, d, c):
                continue
            if not d.get("finishtimestamp"):
                c["running" if d.get("starttimestamp") else "queued_not_listed"] += 1
                continue
            r.update({k: d[k] for k in ("timestamp", "starttimestamp", "finishtimestamp", "waittime", "runtime", "attempt_count") if k in d})
            err, ru = d.get("error_msg"), d.get("result_url")
            if err or not ru:
                r.update(state="failed", reason=f"server error_msg: {redact(err)[:300]}" if err else "finished without result_url")
                self.led.put(r["tag"], r)                 # before every delete: a stop in between must not lose the outcome
                c["failed"] += 1
                self._delete(r, c)
                continue
            x = self._client().request("GET", urllib.parse.urljoin(r["url"], ru), max_bytes=self.max_bytes)
            if x.status == 200 and x.kind == "ok" and looks_like_atlas(x.body):
                if self._other_file(r, x.body):
                    raise SourceDown(f"ATLAS: the light curve for {r['tag']} is for another position or window. Kept the task for collect()")
                _write_bytes(self.raw / f"{r['tag']}.txt", x.body)
                r.update(state="collected", collected_utc=_utc(), result_bytes=len(x.body),
                         result_rows=sum(1 for ln in x.body.decode("utf-8", "replace").splitlines()[1:] if ln.strip()))
                self.led.put(r["tag"], r)
                c["collected"] += 1
                self._delete(r, c)
                continue
            r["download_attempts"] = int(r.get("download_attempts", 0)) + 1
            r["download_problem"] = "oversize" if x.kind == "too_big" else "not ATLAS text" if x.status == 200 else f"http {x.status} {x.kind}"
            if x.status in (404, 410) or r["download_attempts"] >= 5:
                r.update(state="failed", reason="result download: " + r["download_problem"])
                self.led.put(r["tag"], r)
                c["failed"] += 1
                self._delete(r, c)
                continue
            self.led.put(r["tag"], r)
            c["download_retry"] += 1
        for r in undel:
            self._delete(r, c)
        return c

    def submit(self, targets, max_submit=100):
        """Send targets not yet in the ledger: at most max_submit POSTs, and only while the account has fewer than
        max_queued unfinished tasks.  Nothing is sent while the server's task list does not answer (listing_failed).
        ValueError if a tag is known with another position or window.  Returns counts."""
        T = _targets(targets, ("mjd_min", "mjd_max"))
        if self.dry_run:
            led = self._checked(T)
            self._reconcile(led, T)
            return dict(self._submit(led, T, max_submit))
        with self.led.lock():
            led = self._checked(T)
            c = self._reconcile(led, T)
            if not c["listing_failed"]:
                c = c + self._submit(led, T, max_submit)
            self.led.log("submit: " + _fmt(c))
            return dict(c)

    def collect(self):
        """Fetch every finished task's result into raw/<tag>.txt and delete the task from the server.  Idempotent."""
        if self.dry_run:
            undel = [r for r in self._load().values() if r.get("state") in ("collected", "failed") and r.get("id") and not r.get("deleted")]
            for r in undel:
                self._client().request("DELETE", r["url"])
            return {"would_retry_delete": len(undel)}
        with self.led.lock():
            c = self._collect(self._load(write=True))
            self.led.log("collect: " + _fmt(c))
            return dict(c)

    def cancel(self, force=False):
        """Delete this round's tasks that have not started (all unfinished ones if force); they become 'cancelled'."""
        c = Counter()
        if self.dry_run:                                  # the server is not asked which have started: all queued ones are shown
            for r in (r for r in self.led.load().values() if r.get("state") == "queued"):
                self._client().request("DELETE", r["url"])
                c["would_cancel"] += 1
            return dict(c)
        with self.led.lock():
            for r in sorted((r for r in self.led.load().values() if r.get("state") == "queued"), key=lambda x: x["tag"]):
                st, d = self._get(r["url"])
                if st == 404:
                    self._gone(r, "task 404 at cancel", c)
                    continue
                if not isinstance(d, dict):
                    c["task_read_failed"] += 1
                    continue
                if self._not_ours(r, d, c):
                    continue
                if d.get("finishtimestamp") or (d.get("starttimestamp") and not force):
                    c["left_running_or_finished"] += 1
                    continue
                x = self._client().request("DELETE", r["url"])
                if x.status in (200, 202, 204, 404):
                    r.update(state="cancelled", cancelled_utc=_utc(), deleted=True, delete_http=x.status)
                    self.led.put(r["tag"], r)
                    c["cancelled"] += 1
                else:
                    c["cancel_retry"] += 1
            self.led.log("cancel: " + _fmt(c))
        return dict(c)

    def retry(self, tag):
        """Forget a target that ended without a light curve (failed, lost, rejected, cancelled) or whose file is no longer in
        raw/: the next submit or run sends it again.  ValueError for any other state, and for a failed task still to be
        deleted on the server (collect does it)."""
        with self.led.lock():
            r = self._load().get(tag) or {}
            no_file = r.get("state") == "collected" and not (self.raw / f"{tag}.txt").exists()
            if (r.get("state") not in ("failed", "lost", "rejected", "cancelled") and not no_file) or (r["state"] in ("failed", "collected") and r.get("id") and not r.get("deleted")):
                raise ValueError(f"{tag}: {r.get('state', 'not in the ledger')}" + (", not yet deleted on the server: collect() first" if r.get("state") == "failed" or no_file else ""))
            self.led.drop(tag)
            self.led.log(f"retry {tag}: was {r['state']} ({r.get('reason', '')})")

    def status(self, targets=None):
        """Counts from the ledger and raw/ only: no network, no token.  finished = nothing left to submit, wait for or delete.
        request_differs: targets whose tag is known with another position or window (never finished)."""
        led = self._load()
        T = _targets(targets, ("mjd_min", "mjd_max")) if targets is not None else None
        tags = set(T.tag) if T is not None else set(led)
        st = Counter(r.get("state") for r in led.values())
        raw = {p.stem for p in self.raw.glob("*.txt")}
        s = dict(targets=len(tags), unsubmitted=len(tags - set(led)), request_differs=0 if T is None else len(self._differs(led, T)), submitting_uncertain=st["submitting"], queued_or_running=st["queued"],
                 collected=st["collected"], failed=st["failed"], lost=st["lost"], rejected=st["rejected"], cancelled=st["cancelled"],
                 not_deleted_on_server=sum(r.get("state") in ("collected", "failed") and bool(r.get("id")) and not r.get("deleted") for r in led.values()),
                 raw_files=len(raw), collected_without_raw=sum(r.get("state") == "collected" and g not in raw for g, r in led.items()))
        s["finished"] = s["unsubmitted"] == s["request_differs"] == s["submitting_uncertain"] == s["queued_or_running"] == s["not_deleted_on_server"] == 0
        return s

    def results(self):
        """{tag: path of the raw reply} for every collected target.  A file for another position or window than the ledger's
        (see retry) is left out with a warning."""
        led, now = self.led.load(), self._load()
        other = [g for g in led if led[g].get("state") == "collected" != now[g].get("state")]
        if other:
            warnings.warn(f"{len(other)} light curves in {self.raw} are for another position or window than their tag and are left out: {other[:10]}; retry(tag) sends the target again")
        paths = {g: self.raw / f"{g}.txt" for g, r in now.items() if r.get("state") == "collected"}
        missing = [g for g, p in paths.items() if not p.is_file()]
        if missing:
            warnings.warn(f"{len(missing)} collected light curves are missing from {self.raw}: {missing[:10]}. Use retry(tag) to send a target again")
            for g in missing:
                del paths[g]
        return paths

    def run(self, targets, max_submit=100, cycle_s=300.0, max_hours=336.0):
        """submit + collect in a loop until every target is collected or ended (failed / lost / rejected; a warning counts
        those, retry(tag) sends one again).  Returns 'finished' or 'max_hours' (run again to continue: nothing is sent twice).
        ValueError if a tag is known with another position or window."""
        T = _targets(targets, ("mjd_min", "mjd_max"))
        if self.dry_run:
            return dict(submit=self.submit(T, max_submit), collect=self.collect())
        t_end = time.time() + 3600.0 * max_hours
        with self.led.lock():
            self._checked(T)
            self.led.log(f"run start: {len(T)} targets, max_queued {self.max_queued}, cycle {cycle_s:g} s")
            listed = False                                # the whole list must answer once before anything is submitted
            while True:
                led = self.led.load()
                rc = self._reconcile(led, T, only_uncertain=listed)
                listed = listed or not rc["listing_failed"]
                cc = self._collect(led)
                sc = self._submit(led, T, max_submit) if listed else Counter(waiting_for_the_task_list=1)
                s = self.status(T)
                self.led.log(f"collect: {_fmt(cc)} | submit: {_fmt(sc)}" + (f" | reconcile: {_fmt(rc)}" if rc else ""))
                if s["finished"]:
                    self.led.log("finished: " + _fmt(s))
                    none = {k: s[k] for k in ("failed", "lost", "rejected", "cancelled", "collected_without_raw") if s[k]}
                    if none:
                        warnings.warn(f"{sum(none.values())} targets in {self.led.root} ended without a light curve ({_fmt(none)}); the ledger has the reasons, retry(tag) sends one again")
                    return "finished"
                if time.time() > t_end:
                    self.led.log("stopped at max_hours; run again to continue (nothing is resubmitted)")
                    return "max_hours"
                self.sleep(cycle_s)


def _fmt(c):
    return " ".join(f"{k}={v}" for k, v in sorted(dict(c).items()))


# ------------------------------------------------------------------ ZTF forced photometry at IPAC (ZFPS)
ZFPS_HOST = "https://ztfweb.ipac.caltech.edu"
JD_FLOOR = 2458194.5        # the service refused earlier start dates (HTTP 456, 2026-11-04)
_LC_PATH = re.compile(r"/ztf/ops.+?lc\.txt\b")
_LC_NAME = re.compile(r"batchfp_req\d+_lc\.txt")
_EMPTY = {"", "none", "null", "nan", "-", "n/a", "na"}
_POSTED = ("posting", "accepted", "ambiguous", "check", "complete")
_UNCLEAR = ("posting", "ambiguous", "check")                       # the service may hold these jobs: only a person sends them again
_UNSENT = ("planned", "refused", "failed", "retry_wait")           # these never reached the service


class _Table(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._row, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = {"text": "", "href": []}
        elif tag == "a" and self._cell is not None:
            self._cell["href"] += [v for k, v in attrs if k == "href" and v]

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if not self.tables:
                self.tables.append([])
            self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell["text"] += data


def _num(x):
    try:
        return float(str(x).strip())
    except ValueError:
        return None


def parse_zfps_status(text):
    """The ZFPS status page ('All recent jobs') -> list of rows: ra, dec, startjd, endjd, reqid, ended, exitcode, lc
    (the light-curve path or None).  Only jobs the service has taken in are listed: queued requests do not appear.
    Checked on saved real pages."""
    return _zfps_table(text)[1]


def _zfps_table(text):
    """(is there a job table on the page, its rows).  A page without the table is no answer, not an empty table."""
    tp = _Table()
    tp.feed(text)
    rows, found = [], False
    for tab in tp.tables:
        keys = [[re.sub(r"[^a-z0-9]", "", c["text"].lower()) for c in r] for r in tab]
        h = next((i for i, k in enumerate(keys) if "ra" in k and "dec" in k), None)
        if h is None:
            continue
        cols = keys[h]

        def col(*names):
            return next((cols.index(n) for n in names if n in cols), None)
        ci = dict(ra=col("ra"), dec=col("dec"), startjd=col("startjd", "jdstart"), endjd=col("endjd", "jdend"), reqid=col("reqid", "requestid", "id"),
                  ended=col("ended", "endtime"), exitcode=col("exitcode", "exit"), lightcurve=col("lightcurve", "lc", "lightcurvefile"))
        if ci["reqid"] is None or all(ci[k] is None for k in ("ended", "exitcode", "lightcurve")):
            continue
        found = True
        for r in tab[h + 1:]:
            def cell(n):
                j = ci[n]
                return r[j] if j is not None and j < len(r) else {"text": "", "href": []}
            ra, de = _num(cell("ra")["text"]), _num(cell("dec")["text"])
            if ra is None and de is None and not cell("reqid")["text"].strip().isdigit():
                continue
            if ra is None or de is None or not (0 <= ra < 360 and -90 <= de <= 90):
                return False, []                          # a partial job list cannot safely clear a new submission
            lc = None
            for src in [cell("lightcurve")["text"], *cell("lightcurve")["href"], *(c["text"] for c in r), *(h_ for c in r for h_ in c["href"])]:
                m = _LC_PATH.search(src or "")
                if m:
                    lc = m.group(0)
                    break
            rows.append(dict(ra=ra, dec=de, startjd=_num(cell("startjd")["text"]), endjd=_num(cell("endjd")["text"]), reqid=cell("reqid")["text"].strip(),
                             ended=cell("ended")["text"].strip(), exitcode=cell("exitcode")["text"].strip(), lc=lc))
    return found, rows


def _settled(p):
    """A position of a batch with its light curve on disk, or ended without one."""
    return bool(p.get("file") or (p.get("done") and (not p.get("lc") or p.get("no_file"))))


def _row_done(r):
    return bool(r["lc"]) or r["ended"].lower() not in _EMPTY or r["exitcode"].lower() not in _EMPTY


def zfps_echo(text, jdstart, jdend, ra_json, dec_json):
    """True when the service's POST reply ('Got: jdstart=... jdend=... nra=N ndec=M', N and M the lengths of the ra and
    dec texts sent) echoes this request.  Checked on real replies."""
    g = re.search(r"jdstart=([0-9.]+).*?jdend=([0-9.]+).*?nra=(\d+).*?ndec=(\d+)", text, re.S)
    return bool(g) and abs(float(g.group(1)) - jdstart) < 1e-6 and abs(float(g.group(2)) - jdend) < 1e-6 \
        and int(g.group(3)) == len(ra_json) and int(g.group(4)) == len(dec_json)


def match_rows(rows, ra, dec, jdstart, jdend, arcsec=1.0, jd_tol=0.05):
    """Status-page rows of one request: for each (ra, dec) the index of the row with the same jd window (jd_tol) within
    arcsec, nearest first, then the latest request id; -1 if none.  Rows with no jd pass the window test."""
    R = np.array([[x["ra"], x["dec"], np.nan if x["startjd"] is None else x["startjd"], np.nan if x["endjd"] is None else x["endjd"]] for x in rows]).reshape(-1, 4)
    cand = np.flatnonzero(~(np.abs(R[:, 2] - jdstart) >= jd_tol) & ~(np.abs(R[:, 3] - jdend) >= jd_tol))
    out = []
    for a, d in zip(ra, dec):
        sep = sky.separation(a, d, R[cand, 0], R[cand, 1])
        ok = np.flatnonzero(sep <= arcsec)
        out.append(int(cand[max(ok, key=lambda i: (-sep[i], _num(rows[cand[i]]["reqid"]) or -1.0))]) if len(ok) else -1)
    return out


def _near(ra, dec, ra2, dec2, arcsec):
    """For each (ra, dec): index of the nearest (ra2, dec2) within arcsec, else -1."""
    if not len(ra2) or not len(ra):
        return np.full(len(ra), -1)
    d, j = cKDTree(sky.unit_vectors(ra2, dec2)).query(sky.unit_vectors(ra, dec))
    return np.where(d <= sky.chord(arcsec), j, -1)


class ZtfForced:
    """ZTF forced photometry from the IPAC batch service (ZFPS; Masci+23 user guide), resumable.

        z = ZtfForced("work/zfps", secrets_file="~/.my_secrets")
        z.plan(targets)     # tag, ra, dec, jdstart, jdend (or mjd_min, mjd_max); batches of <= 140, one window each
        z.run()             # poll the status page hourly, download every light curve offered, send the next batch
        z.status()          # submitted / on disk / no file / outstanding; no network
        z.clear_hold()      # after a refusal: read log.txt, fix the cause, then this plans the refused batches again

    Rules learned the hard way, enforced here:
      * one jdstart / jdend per POST, at most per_post (140) positions per POST; jdstart >= JD 2458194.5 (the service
        refuses earlier ones) and jdend not in the future;
      * the status page lists only jobs the service has taken in, never queued ones; so a POST without an answer, with a
        5xx, or cut off by a crash becomes 'ambiguous' and is never re-sent by the code: it turns 'accepted' when its
        positions appear on the page, and only retry(key, confirm=True) after a human check sends it again;
      * a 200 whose echo (jd window, nra, ndec) does not match the request ('check') holds everything and is as unclear;
      * a 4xx answer is a refusal: everything holds, and clear_hold() plans the batch again; a connection that was never
        made is tried again at most twice, 30 min apart, then it holds too; discard(key) gives a batch up, and 30 days after
        it was sent what never came;
      * a status page without the job table (maintenance, an error with HTTP 200) is a failed query, not an empty account;
      * an account holds at most 15,000 positions (ours submitted + other rows on the page), and the same position is not
        sent again within 90 days (1 arcsec, against this ledger and the page);
      * at most one status query per 30 min (the table refreshes hourly); every position sent is followed until its light
        curve is on disk or the service ended it without one ('no file'); jobs drop off the page after 30 days, so status()
        warns about batches older than 25 days.  Above about 150 positions at a time the service warns of waits of weeks.
    Credentials: ZTF_FPS_EMAIL and ZTF_FPS_USERPASS (the service account), and the HTTP pair printed in section 3.1 of the
    user guide as ZTF_FPS_AUTH_USER / ZTF_FPS_AUTH_PASS or a netrc entry for ztfweb.ipac.caltech.edu; environment or the
    secrets file.  Files: work/ledger/bNNNN.json (one per batch), work/raw/batchfp_req*_lc.txt (read with
    lightcurves.read_ztf_forced), work/status_latest.html (redacted), work/state.json, work/log.txt.
    Parser and matching were checked on two saved real pages.
    """

    def __init__(self, work, secrets_file=None, dry_run=False, per_post=140, account_max=15000, max_inflight=None, min_poll_s=1800.0,
                 fresh_s=7200.0, retry_gap_s=1800.0, max_attempts=3, host=ZFPS_HOST, sleep=time.sleep):
        self.led, self.dry_run, self.secrets_file, self.sleep = Ledger(work, create=not dry_run), dry_run, secrets_file, sleep
        self.raw = self.led.root / "raw"
        if not dry_run:
            self.raw.mkdir(exist_ok=True)
        self.page = self.led.root / "status_latest.html"
        self.per_post, self.account_max, self.max_inflight = per_post, account_max, max_inflight
        self.min_poll_s, self.fresh_s, self.retry_gap_s, self.max_attempts = min_poll_s, fresh_s, retry_gap_s, max_attempts
        self.host = host.rstrip("/")
        self.submit_url, self.status_url = self.host + "/cgi-bin/batchfp.py/submit", self.host + "/cgi-bin/getBatchForcedPhotometryRequests.cgi"
        self._c = self._acct = None
        self._dry = {}                   # batches planned in a dry run (kept in memory only)

    def _client(self):
        if self._c is None:
            h = urllib.parse.urlsplit(self.host).netloc
            if self.dry_run:
                self._acct, u, p = ("<ZTF_FPS_EMAIL>", "<ZTF_FPS_USERPASS>"), "<user>", "<pass>"
            else:
                f = self.secrets_file
                self._acct = (secret("ZTF_FPS_EMAIL", file=f, what="ZFPS account e-mail"), secret("ZTF_FPS_USERPASS", file=f, what="ZFPS account password"))
                u = secret("ZTF_FPS_AUTH_USER", f"{h}.login", file=f, what="ZFPS HTTP user (user guide section 3.1)")
                p = secret("ZTF_FPS_AUTH_PASS", f"{h}.password", file=f, what="ZFPS HTTP password (user guide section 3.1)")
            tok = base64.b64encode(f"{u}:{p}".encode()).decode()
            _register(tok)
            self._c = Client(self.host, auth={"Authorization": "Basic " + tok}, gaps={"GET": 2.0, "POST": 10.0}, timeout=300,
                             dry_run=self.dry_run, sleep=self.sleep, retries=2)
        return self._c

    # -------------------------------------------------------------- plan
    def _page_rows(self, require_valid=False):
        text = self.page.read_text(errors="replace") if self.page.is_file() else ""
        table, rows = _zfps_table(text)
        if require_valid and not table and "Zero records returned" not in text:
            return None
        return rows

    def plan(self, targets, jd_floor=JD_FLOOR, same_arcsec=1.0, days=90.0):
        """Add targets to the plan as new batches (no network).  Refused, with the reason: tags already in the ledger,
        windows below the floor or in the future, two targets within same_arcsec, a position already planned, sent from
        this ledger in the last `days` days, waiting to be sent, or present on the saved status page.  Returns
        dict(new_batches, positions, refused DataFrame)."""
        T = _targets(targets, ("jdstart", "jdend"))
        with self.led.lock():
            return self._plan(T, jd_floor, same_arcsec, days)

    def _plan(self, T, jd_floor, same_arcsec, days):
        every = self._load()
        led = {k: b for k, b in every.items() if b["state"] != "discarded"}
        why = pd.Series("", index=T.index)
        known = {g for b in led.values() for g in b["tags"]}
        why[T.tag.isin(known)] = "tag already in the ledger"
        now_jd = time.time() / 86400.0 + 2440587.5
        why[(T.jdstart < jd_floor) & (why == "")] = f"jdstart before {jd_floor}"
        why[(T.jdend > now_jd + 1e-6) & (why == "")] = "jdend in the future"
        old = [(r, d) for b in led.values() if b["state"] in _UNSENT + _UNCLEAR or (b.get("submitted_utc") and _age(b["submitted_utc"]) < days * 86400)
               for r, d in zip(b["ra"], b["dec"])]
        old += [(r["ra"], r["dec"]) for r in self._page_rows()]
        if old:
            hit = _near(T.ra.to_numpy(), T.dec.to_numpy(), *np.array(old).T, same_arcsec) >= 0
            why[hit & (why == "")] = f"already planned, sent within {days:g} days, or on the status page"
        u = sky.unit_vectors(T.ra, T.dec)
        for i, j in sorted(cKDTree(u).query_pairs(sky.chord(same_arcsec))):
            if not why[i] and not why[j]:               # a refused request does not reserve its position
                why[j] = f"within {same_arcsec:g} arcsec of {T.tag[i]} in this list"
        ok = T[why == ""]
        n0 = max([int(k[1:]) for k in every] + [0])
        new = []
        for (js, je), g in ok.groupby(["jdstart", "jdend"], sort=False):
            for i in range(0, len(g), self.per_post):
                x = g.iloc[i:i + self.per_post]
                key = f"b{n0 + len(new) + 1:04d}"
                rec = dict(key=key, n=len(x), tags=list(x.tag), ra=[round(v, 7) for v in x.ra], dec=[round(v, 7) for v in x.dec], jdstart=float(js), jdend=float(je),
                           state="planned", planned_utc=_utc(), attempts=[], pos={})
                if self.dry_run:
                    self._dry[key] = rec
                else:
                    self.led.put(key, rec)
                new.append(key)
        if not self.dry_run:
            self.led.log(f"plan: {len(new)} new batches, {len(ok)} positions, {int((why != '').sum())} refused")
        return dict(new_batches=new, positions=len(ok), refused=T.assign(reason=why)[why != ""][["tag", "reason"]].reset_index(drop=True))

    def _records(self):
        """Do not count a missing file as delivered. Its existing download URL can be tried again without another POST."""
        led = self.led.load()
        for b in led.values():
            for p in b["pos"].values():
                if p.get("file") and not (self.led.root / p["file"]).is_file():
                    del p["file"]
            if b["state"] == "complete" and (len(b["pos"]) < b["n"] or not all(_settled(p) for p in b["pos"].values())):
                b["state"] = "accepted"
                b.pop("complete_utc", None)
        return led

    def _load(self):
        """The ledger (plus a dry run's batches) under the lock.  A batch still 'posting' belongs to a process that died
        during its POST, and one with a 5xx may have created its jobs (earlier versions sent it again): both are unclear."""
        led = {**self._records(), **self._dry}
        for k, b in led.items():
            tries = b["attempts"][b.get("tried_before", 0):]
            if b["state"] == "posting" or (b["state"] in ("retry_wait", "failed") and any((a.get("http") or 0) >= 500 for a in tries)):
                b.update(state="ambiguous", submitted_utc=b["attempts"][-1]["utc"], note=f"was {b['state']}: no clear answer to the POST")
                self.led.put(k, b)
            elif b["state"] in _POSTED and b["attempts"]:  # an earlier version left the time out when it found a cut-off POST on the page
                b.setdefault("submitted_utc", b["attempts"][-1]["utc"])
        return led

    # -------------------------------------------------------------- submit
    def _post(self, b, led, st):
        c = self._client()
        data = {"ra": json.dumps(b["ra"]), "dec": json.dumps(b["dec"]), "jdstart": json.dumps(b["jdstart"]), "jdend": json.dumps(b["jdend"]),
                "email": self._acct[0], "userpass": self._acct[1]}
        if self.dry_run:
            c.request("POST", self.submit_url, data=data)
            return "dry_run"
        b["attempts"].append(dict(utc=_utc(), http=None, outcome="posting"))
        b["state"] = "posting"
        self.led.put(b["key"], b)                     # recorded before the POST
        r = c.request("POST", self.submit_url, data=data)
        txt = redact(r.body.decode("utf-8", "replace"))
        echo = zfps_echo(txt, b["jdstart"], b["jdend"], data["ra"], data["dec"])
        if r.status == 200:
            out = "accepted" if echo and not re.search(r"error|invalid|denied|exceed|unauthori[sz]ed|fail", txt, re.I) else "check"
        elif r.status is not None and 400 <= r.status < 500:
            out = "refused"
        elif r.kind == "connect_error":
            out = "retry_wait"                         # the connection was never made: nothing was sent
        else:
            out = "ambiguous"                          # no answer, or a 5xx: the jobs may exist, and queued jobs are not on the page
        b["attempts"][-1].update(http=r.status, outcome=out, answer=txt[:300])
        b["state"] = out
        if out in ("accepted", "ambiguous", "check"):
            b["submitted_utc"] = b["attempts"][-1]["utc"]
        if out == "retry_wait" and len(b["attempts"]) - b.get("tried_before", 0) >= self.max_attempts:
            b["state"] = out = "failed"
        if out in ("check", "refused", "failed"):
            st["hold"] = f"batch {b['key']}: {out} (HTTP {r.status}); read work/log.txt, fix, then clear_hold()" + \
                (f"; if the service did not take it in, retry({b['key']!r}, confirm=True)" if out == "check" else "")
        self.led.put(b["key"], b)
        self.led.save_state(st)
        self.led.log(f"post {b['key']}: n={b['n']} http={r.status} outcome={out}" + ("" if out == "accepted" else f" answer: {' '.join(txt.split())[:300]!r}"))
        return out

    def submit(self, max_posts=1):
        """Send the next planned batches (plan order; batches waiting for a retry first), at most max_posts.  Needs a
        status page fetched within fresh_s, so a batch already taken in by the service is recognised, not sent again."""
        with self.led.lock():
            return self._submit(max_posts)

    def _submit(self, max_posts):
        st, led = self.led.state(), self._load()
        if st.get("hold"):
            return {"held": st["hold"]}
        lp = st.get("last_poll") or {}
        if not self.dry_run and not (lp.get("ok") and _age(lp["utc"]) < self.fresh_s):
            return {"waiting": "no status page fetched in the last %.0f min: poll() first" % (self.fresh_s / 60)}
        rows = self._page_rows(require_valid=not self.dry_run)
        if rows is None:
            return {"waiting": "no usable saved status page: poll() first"}
        retry = [k for k in sorted(led) if led[k]["state"] == "retry_wait"]
        todo = retry[:1] if retry else [k for k in sorted(led) if led[k]["state"] == "planned"]
        c = Counter()
        for k in todo[:max_posts]:
            b = led[k]
            if retry and _age(b["attempts"][-1]["utc"]) < self.retry_gap_s:
                c["retry_not_yet"] += 1
                break
            # Like plan(), check the position even if the time window differs. Unclear POSTs are settled only by poll().
            if rows and (_near(b["ra"], b["dec"], [r["ra"] for r in rows], [r["dec"] for r in rows], 1.0) >= 0).any():
                if not self.dry_run:
                    st["hold"] = f"positions of planned batch {k} are already on the account's status page; check, discard({k!r}) if they are the same request, then clear_hold()"
                    self.led.save_state(st)
                c["already_on_page"] += 1
                break
            ours = sum(x["n"] for x in led.values() if x["state"] in _POSTED + ("retry_wait",) and x is not b)
            if ours + st.get("foreign_rows", 0) + b["n"] > self.account_max:
                c["account_full"] += 1
                break
            live = sum(x["n"] for x in led.values() if x["state"] in ("posting", "accepted", "ambiguous", "check"))
            if self.max_inflight and live + st.get("foreign_pending", 0) + b["n"] > self.max_inflight:
                c["inflight_cap"] += 1
                break
            out = self._post(b, led, st)
            c[out] += 1
            if out not in ("accepted", "dry_run"):
                break
            if len(todo) > 1 and not self.dry_run:
                self.sleep(10.0)
        return dict(c)

    def _replan(self, b, why):
        b.update(state="planned", tried_before=len(b["attempts"]), note=f"planned again {_utc()}: {why}")
        b.pop("submitted_utc", None)
        self.led.put(b["key"], b)

    def retry(self, key, confirm=False):
        """A human checked that an unclear batch ('ambiguous', 'check') did not reach the service: plan it again.  ValueError
        for a batch the service has taken in."""
        if not confirm:
            raise ValueError("retry sends positions that may already be queued at IPAC; check the account first, then confirm=True")
        with self.led.lock():
            b = self._load()[key]
            if b["state"] not in _UNCLEAR + _UNSENT:
                raise ValueError(f"{key} is {b['state']}: the service has it" + ("; 30 days after it was sent, discard(key, confirm=True) frees what never came" if b["state"] == "accepted" else ""))
            self._replan(b, f"by hand, was {b['state']}")

    def discard(self, key, confirm=False):
        """Give a batch up: it is not sent, and its tags and positions may be planned again (with another window, say).
        For batches that never reached the service; an unclear one needs confirm=True after a look at the account.  So does
        an accepted one that is not complete 30 days after it was sent, when its jobs have left the status page: positions
        with a file, or ended without one, stay in the batch, and only the others are given up."""
        with self.led.lock():
            b = self._load()[key]
            gone = b["state"] == "accepted" and _age(b["submitted_utc"]) > 30 * 86400
            if b["state"] not in _UNSENT and not (confirm and (gone or b["state"] in _UNCLEAR)):
                raise ValueError(f"{key} is {b['state']}" + ("; if the service did not take it in, confirm=True" if b["state"] in _UNCLEAR else "; if its jobs are gone from the account, confirm=True" if gone else ": the service has it"))
            stay = [i for i, g in enumerate(b["tags"]) if gone and _settled(b["pos"].get(g, {}))]
            b["note"], n = f"given up {_utc()}, was {b['state']}", b["n"] - len(stay)
            if stay:
                b.update({k: [b[k][i] for i in stay] for k in ("tags", "ra", "dec")}, n=len(stay), state="complete", given_up=[g for i, g in enumerate(b["tags"]) if i not in stay])
                b["pos"] = {g: b["pos"][g] for g in b["tags"]}
            else:
                b["state"] = "discarded"
            self.led.put(key, b)
            self.led.log(f"discard {key}: {n} positions, {b['note']}")

    def clear_hold(self):
        """After reading log.txt and fixing the cause: lift the hold, and plan again the batches that never reached the
        service (refused with a 4xx, or no connection).  Unclear ones wait for retry(key, confirm=True).  Returns the
        keys planned again."""
        with self.led.lock():
            led = self._load()
            again = [k for k in led if led[k]["state"] in ("refused", "failed")]
            for k in again:
                self._replan(led[k], f"hold cleared, was {led[k]['state']}")
            st = self.led.state()
            st.pop("hold", None)
            self.led.save_state(st)
            self.led.log(f"hold cleared; planned again: {', '.join(again) or 'nothing'}")
            return again

    # -------------------------------------------------------------- poll and download
    def poll(self, download=True, force=False):
        """One status query (refused within min_poll_s of the last), rows matched to our batches by window and position
        (1 arcsec), then the light curves offered and not yet on disk are downloaded.  Returns counts."""
        with self.led.lock():
            return self._poll(download, force)

    def _poll(self, download, force):
        st = self.led.state()
        lp = st.get("last_poll") or {}
        if lp.get("utc") and _age(lp["utc"]) < self.min_poll_s and not force:
            return {"skipped": f"last query {_age(lp['utc']) / 60:.0f} min ago (the table refreshes hourly)"}
        c = self._client()
        r = c.request("GET", self.status_url, params={"email": self._acct[0], "userpass": self._acct[1], "option": "All recent jobs", "action": "Query Database"},
                      max_bytes=200_000_000)
        if self.dry_run:
            return {"dry_run": 1}
        txt = r.body.decode("utf-8", "replace")
        zero = r.status in (200, 400) and "Zero records returned" in txt       # an account with no job in 30 days: a valid empty table
        table, rows = _zfps_table(txt) if r.status == 200 and r.kind == "ok" else (False, [])
        st["last_poll"] = dict(utc=_utc(), http=r.status, ok=table or zero)
        if r.status in (401, 403):
            st["hold"] = f"status query refused (HTTP {r.status})"
        if not st["last_poll"]["ok"]:                      # a maintenance or login page may come with HTTP 200
            why = "no job table on the page" if r.status == 200 else f"HTTP {r.status}" if r.status else r.kind
            st["last_poll"]["why"] = why + ": " + " ".join(re.sub(r"<[^>]*>", " ", redact(txt)).split())[:200]
            self.led.save_state(st)
            self.led.log(f"poll failed, nothing changed: {st['last_poll']['why']}")
            return {"poll_failed": why}
        _write_bytes(self.page, redact(txt).encode())
        cnt, mine = Counter(rows=len(rows)), set()
        by_id = {x["reqid"]: i for i, x in enumerate(rows)}
        led = self._load()
        for k in sorted(led):
            b = led[k]
            if b["state"] not in _POSTED:                  # never sent: a row that matches is another request's, and submit() asks about it
                continue
            for tag, i in zip(b["tags"], match_rows(rows, b["ra"], b["dec"], b["jdstart"], b["jdend"])):
                # A later job at this position cannot replace a known request or its associated light curve.
                if reqid := b["pos"].get(tag, {}).get("reqid"):
                    i = by_id.get(reqid, -1)
                if i < 0 or i in mine:
                    continue
                mine.add(i)
                x, p = rows[i], b["pos"].setdefault(tag, {})
                p.update(reqid=x["reqid"], ended=x["ended"], exitcode=x["exitcode"], lc=x["lc"], done=_row_done(x))
            if b["state"] in _UNCLEAR and b["pos"]:
                b["state"] = "accepted"
                b["note"] = "seen on the status page after an unclear answer"
                cnt["unclear_then_seen"] += 1
            if download:
                self._download(b, cnt)
            if b["state"] == "accepted" and len(b["pos"]) == b["n"] and all(_settled(p) for p in b["pos"].values()):
                b.update(state="complete", complete_utc=_utc())
                cnt["batches_completed"] += 1
            self.led.put(k, b)
        st["foreign_rows"] = len(rows) - len(mine)
        st["foreign_pending"] = sum(not _row_done(x) for i, x in enumerate(rows) if i not in mine)
        if cnt.pop("refused", 0):
            st["hold"] = "a light-curve download was refused (401 / 403 / 429)"
        self.led.save_state(st)
        self.led.log("poll: " + _fmt(cnt) + f" foreign_rows={st['foreign_rows']}")
        return dict(cnt)

    def _download(self, b, cnt):
        for tag, p in b["pos"].items():
            if p.get("file") or not p.get("lc") or p.get("no_file"):
                continue
            name = p["lc"].rsplit("/", 1)[-1]
            if not _LC_NAME.fullmatch(name):
                p["no_file"] = "unexpected file name"
                continue
            dest = self.raw / name
            if dest.exists() and dest.read_bytes()[:1] == b"#":
                p["file"] = f"raw/{name}"
                continue
            if cnt["refused"]:
                continue
            r = self._client().request("GET", self.host + p["lc"], max_bytes=20_000_000)
            if r.status == 200 and r.kind == "ok" and r.body[:1] == b"#":
                _write_bytes(dest, r.body)
                p.update(file=f"raw/{name}", bytes=len(r.body))
                cnt["downloaded"] += 1
            elif r.status in (401, 403, 429):
                cnt["refused"] += 1
            else:
                p["dl_fail"] = p.get("dl_fail", 0) + 1
                cnt["download_failed"] += 1
                if r.status == 404 and p["dl_fail"] >= 5:
                    p["no_file"] = "404 five times"

    # -------------------------------------------------------------- status and loop
    def status(self):
        """Counts from the ledger and raw/ (no network): positions planned / submitted / on disk / no file / outstanding / unclear /
        overdue_30_days (taken in, but not delivered) / not_sent (refused, or no connection), and warnings.  finished: every
        position was sent, and is on disk or ended without a file."""
        led, st = self._records(), self.led.state()
        s = Counter()
        warn = []
        for k, b in sorted(led.items()):
            s["batches_" + b["state"]] += 1
            if b["state"] == "planned":
                s["planned"] += b["n"]
                continue
            if b["state"] == "discarded":
                continue
            if b["state"] not in _POSTED:
                s["not_sent_" + b["state"]] += b["n"]
                s["not_sent"] += b["n"]
                continue
            s["submitted"] += b["n"]
            disk = sum(bool(p.get("file")) for p in b["pos"].values())
            nofile = sum(_settled(p) for p in b["pos"].values()) - disk
            s["on_disk"] += disk
            s["no_file"] += nofile
            s["outstanding"] += b["n"] - disk - nofile
            s["unclear"] += b["n"] if b["state"] in _UNCLEAR else 0
            sent = b.get("submitted_utc") or (b["attempts"][-1]["utc"] if b["attempts"] else None)
            age = _age(sent) / 86400 if sent else 0
            s["unclear_7_days"] += b["n"] if b["state"] in _UNCLEAR and not b["pos"] and age > 7 else 0
            s["overdue_30_days"] += b["n"] - disk - nofile if b["state"] == "accepted" and age > 30 else 0
            if b["state"] == "check":
                warn.append(f"{k}: the service answered without repeating the request: {str(b['attempts'][-1].get('answer', ''))[:120]!r}; if it did not take it in, retry({k!r}, confirm=True)")
            if b["state"] != "complete" and age > 25:
                warn.append(f"{k}: sent {age:.0f} days ago and not complete; jobs leave the status page after 30 days" + (f"; discard({k!r}, confirm=True) then frees what never came" if b["state"] == "accepted" else ""))
            elif b["state"] != "complete" and not b["pos"] and age > 7:
                warn.append(f"{k}: sent {age:.0f} days ago and not yet on the status page")
        lp = st.get("last_poll") or {}
        if lp and not lp.get("ok"):
            warn.append(f"the last status query failed: {lp.get('why') or lp.get('http')}")
        out = {k: s[k] for k in ("planned", "submitted", "on_disk", "no_file", "outstanding", "unclear", "unclear_7_days", "overdue_30_days", "not_sent")}
        out.update({k: v for k, v in s.items() if k not in out}, hold=st.get("hold"), last_poll=lp.get("utc"), warnings=warn)
        out["finished"] = not s["planned"] and not s["outstanding"] and not s["not_sent"]
        return out

    def run(self, max_posts=1, cycle_s=3600.0, max_hours=None):
        """poll + submit every cycle_s until every planned position is sent and every one sent is on disk or ended without
        a file.  Returns 'finished', 'held: ...', 'unclear: ...', 'overdue: ...' (only positions sent more than 30 days ago
        are missing) or 'max_hours' (run again to continue)."""
        if self.dry_run:
            return dict(poll=self.poll(force=True), submit=self.submit(max_posts))
        t_end = time.time() + 3600.0 * max_hours if max_hours else None
        while True:
            self.poll()
            sub = self.submit(max_posts)
            s = self.status()
            self.led.log("run: " + _fmt({k: v for k, v in s.items() if isinstance(v, int)}) + (f" submit {sub}" if sub else ""))
            if s["hold"]:
                return "held: " + s["hold"]
            if s["finished"]:
                return "finished"
            if not s["planned"] and not s["outstanding"] and not s.get("batches_retry_wait"):
                return f"held: {s['not_sent']} positions were never sent (refused, or no connection); clear_hold() plans them again, discard(key) gives them up"
            if s["outstanding"] and s["outstanding"] == s["unclear"] and s["unclear_7_days"]:
                return "unclear: only unanswered POSTs are left and none appeared in 7 days; check the account, then retry(key, confirm=True)"
            if s["overdue_30_days"] and s["outstanding"] == s["unclear"] + s["overdue_30_days"] and not s["planned"] and not s.get("batches_retry_wait"):
                return f"overdue: {s['overdue_30_days']} positions were sent more than 30 days ago and never came; check the account, then discard(key, confirm=True) frees them, see status()['warnings']"
            if t_end and time.time() > t_end:
                return "max_hours"
            self.sleep(cycle_s)


# ------------------------------------------------------------------ TNS
TNS_URL = "https://www.wis-tns.org"
TNS_VARS = ("TNS_API_KEY", "TNS_TNS_ID", "TNS_MARKER_TYPE", "TNS_MARKER_NAME")
_tns_next = [0.0]


def _tns_ready():
    return all(os.environ.get(k, "").strip() for k in TNS_VARS)


def _tns_marker():
    t = os.environ["TNS_TNS_ID"].strip()
    return "tns_marker" + json.dumps({"tns_id": int(t) if t.isdigit() else t, "type": os.environ["TNS_MARKER_TYPE"].strip(), "name": os.environ["TNS_MARKER_NAME"].strip()})


def _dossier():
    from . import dossier                # its tns_post / tns_file are the package's TNS request functions (cache shared)
    return dossier


def _iau(name):
    """'SN 2011fe', 'AT2023ixf', '2011fe' -> '2011fe' (TNS designations have no prefix)."""
    return re.sub(r"^(SN|AT|TDE|KN|FRB)[\s_-]*(?=\d{4})", "", str(name).strip(), flags=re.I)


def _tns_show(path, data):
    marker = 'tns_marker{"tns_id": <TNS_TNS_ID>, "type": <TNS_MARKER_TYPE>, "name": <TNS_MARKER_NAME>}'
    line = f"DRY-RUN POST {TNS_URL}/{path}\n  headers {{\"User-Agent\": {marker!r}}}\n  body    api_key=<TNS_API_KEY>" + (f"&data={json.dumps(data, sort_keys=True)}" if data is not None else "")
    print(line)
    return line


TNS_KEEP_S = 86400.0           # a cached 'nothing' or a record without a type is asked again after a day: both change


def _tns_ask(endpoint, data, refresh):
    """(answer, UTC time TNS gave it) from dossier.tns_post and its cache.  When TNS cannot be asked again, an old record
    without a type is returned with a warning that holds its date; an old 'nothing' is not returned: SourceDown."""
    D = _dossier()
    p = query.cache_dir() / "www.wis-tns.org" / (hashlib.sha1((endpoint + json.dumps(data, sort_keys=True)).encode()).hexdigest() + ".json")
    old = None
    if p.exists() and not refresh and time.time() - p.stat().st_mtime > TNS_KEEP_S:
        d = json.loads(p.read_bytes())["data"]
        if not d or (isinstance(d, dict) and not (d.get("object_type") or {}).get("name")):
            old, refresh = d, True
    try:
        d = D.tns_post(endpoint, data, refresh)
    except SourceDown as e:
        if not old:
            raise
        warnings.warn(f"TNS cannot be asked now ({e}); this record without a type is of {_utc(p.stat().st_mtime)}")
        d = old
    return d, _utc(p.stat().st_mtime) if p.exists() else _utc()


def tns_object(name, spectra=True, refresh=False, dry_run=False):
    """TNS record of one object (get/object) -> dict, or None if TNS does not know the name.  Bot marker and key only
    from the environment (TNS_API_KEY, TNS_TNS_ID, TNS_MARKER_TYPE, TNS_MARKER_NAME); cached by the public request.  A
    cached record without a type is asked again after a day; one with a type stays (refresh=True for a new type or spectra)."""
    data = {"objname": _iau(name), "spectra": "1" if spectra else "0", "photometry": "0"}
    if dry_run:
        _tns_show("api/get/object", data)
        return None
    return _tns_ask("get/object", data, refresh)[0]


def tns_search(name=None, ra=None, dec=None, radius=5.0, internal=None, refresh=False, dry_run=False):
    """TNS get/search by designation, survey name (internal=..., the whole name: dossier.tns_internal) or cone (ra, dec in deg, radius in arcsec) ->
    DataFrame(objname, prefix, objid).  An empty table means TNS answered 'nothing' at .attrs['asked_utc'], at most a day
    ago; an answer with objects is cached for good (refresh=True asks again).  A failure raises SourceDown."""
    if ra is not None:
        data = {"ra": f"{float(ra):.6f}", "dec": f"{float(dec):+.6f}", "radius": f"{float(radius):g}", "units": "arcsec"}
    elif internal:
        data = _dossier().tns_internal(internal)
    elif name:
        data = {"objname": _iau(name)}
    else:
        raise ValueError("give name, internal or ra and dec")
    if dry_run:
        _tns_show("api/get/search", data)
        return None
    d, asked = _tns_ask("get/search", data, refresh)
    t = pd.DataFrame(d or [], columns=["objname", "prefix", "objid"]) if not d else pd.DataFrame(d)
    t.attrs["asked_utc"] = asked
    return t


def _file_name(value):
    """A file name or URL from an archive, or None for its null markers."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    return None if text.lower() in _EMPTY else text


def _public_flag(value):
    """Only an explicit yes counts. In particular, '0', 'False' and float NaN are all truthy in Python."""
    return str(value).strip().lower() in {"1", "1.0", "true"}


def _spectrum_public(record, now=None):
    """TNS public flag and last proprietary day, interpreted identically on a card and in the spectra table."""
    if not _public_flag(record.get("public", 1)):
        return False
    end = _file_name(record.get("end_prop_period"))
    if end is None:
        return True
    try:
        release = calendar.timegm(time.strptime(end[:10], "%Y-%m-%d")) + 86400
    except ValueError:
        return False
    return release <= (time.time() if now is None else now)


def tns_spectra(name, refresh=False):
    """Public spectra TNS lists for one object -> DataFrame(obsdate, mjd, instrument, telescope, group, observer, public,
    asciifile, fitsfile, remarks).  public is False while a proprietary period runs: up to the end of its last day in UTC.
    TNS gives no wavelength range."""
    o = tns_object(name, True, refresh)
    if o is None:
        raise KeyError(f"TNS does not know {name}")
    rows, now = [], time.time()
    for s in o.get("spectra") or []:
        jd = _num(s.get("jd"))
        rows.append(dict(obsdate=s.get("obsdate"), mjd=jd - 2400000.5 if jd is not None and np.isfinite(jd) else np.nan,
                         instrument=(s.get("instrument") or {}).get("name"), telescope=(s.get("telescope") or {}).get("name"),
                         group=(s.get("source_group") or {}).get("name") or s.get("source_group_name"), observer=s.get("observer"),
                         public=_spectrum_public(s, now), asciifile=_file_name(s.get("asciifile")),
                         fitsfile=_file_name(s.get("fitsfile")), remarks=s.get("remarks")))
    return pd.DataFrame(rows, columns=["obsdate", "mjd", "instrument", "telescope", "group", "observer", "public", "asciifile", "fitsfile", "remarks"])


def tns_spectrum(url, refresh=False):
    """One public TNS spectrum file (url from tns_spectra) -> snspec.read_spectrum table; the file is cached."""
    from . import snspec
    _, path = _dossier().tns_file(url, refresh)
    return snspec.read_spectrum(path)


def tns_table(day=None, refresh=False, dry_run=False, timeout=600):
    """The TNS public-objects table: the full table (regenerated daily; cached per UTC day) or, with day='YYYYMMDD',
    that day's changes.  -> DataFrame (all columns as text; first file line, the time stamp, in .attrs['stamp']).
    One POST with the key in the body and the bot marker; rate-limit headers respected.  About 20 MB zipped."""
    if day is not None and not re.fullmatch(r"[0-9]{8}", str(day)):
        raise ValueError("TNS day must have the form YYYYMMDD")
    name = "tns_public_objects" + (f"_{day}" if day else "") + ".csv.zip"
    url = f"{TNS_URL}/system/files/tns_public_objects/{name}"
    if dry_run:
        _tns_show(url[len(TNS_URL) + 1:], None)
        return None
    path = query.cache_dir() / "www.wis-tns.org" / "bulk" / (name if day else name.replace(".csv.zip", f"_{time.strftime('%Y%m%d', time.gmtime())}.csv.zip"))
    b = None
    if refresh or not path.exists():
        if not _tns_ready():
            raise NoSecret("TNS: set " + ", ".join(TNS_VARS) + " in the environment")
        for v in TNS_VARS:
            _register(os.environ[v].strip())
        w = _tns_next[0] - time.time()
        if w > 0:
            time.sleep(w)
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"api_key": os.environ["TNS_API_KEY"].strip()}).encode(),
                                     headers={"User-Agent": _tns_marker()}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=query._tls()) as r:
                h = {k.lower(): v for k, v in r.headers.items()}
                b = query.read_body(r, 500_000_001)
        except urllib.error.HTTPError as e:
            e.close()
            h = {k.lower(): v for k, v in (e.headers or {}).items()}
            _tns_next[0] = time.time() + (float(h.get("x-rate-limit-reset", 60) or 60) if e.code == 429 else 1.0)
            raise (Refused if e.code in (401, 403, 429) else SourceDown)(f"TNS bulk file: HTTP {e.code}") from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            raise SourceDown(f"TNS bulk file: {type(e).__name__}") from None
        rem = h.get("x-rate-limit-remaining")
        _tns_next[0] = time.time() + (float(h.get("x-rate-limit-reset", 60) or 60) + 1 if rem is not None and rem.isdigit() and int(rem) <= 1 else 1.0)
        if len(b) > 500_000_000:
            raise SourceDown("TNS bulk file exceeds the download limit")
    # Check the archive and the table before a refresh can overwrite a good cached file.
    try:
        with zipfile.ZipFile(io.BytesIO(b) if b is not None else path) as z:
            files = [m for m in z.infolist() if m.filename.lower().endswith(".csv")]
            if len(files) != 1 or files[0].file_size > 500_000_000:
                raise ValueError("expected one CSV under 500 MB")
            with z.open(files[0]) as stream:
                stamp = stream.readline(4096).decode("utf-8-sig")
                t = pd.read_csv(stream, dtype=str, keep_default_na=False)
            if not {"name", "type", "discoverydate"}.issubset(t.columns):
                raise ValueError("missing TNS columns")
    except (zipfile.BadZipFile, EOFError, zlib.error, ValueError, RuntimeError, OSError) as e:
        raise SourceDown(f"TNS bulk file: unreadable table ({type(e).__name__}), try refresh=True") from None
    if b is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_bytes(path, b)
    t.attrs.update(stamp=stamp.strip().strip('"'), file=str(path))
    return t


def tns_select(table, date_from=None, date_to=None, types=None, families=None, column="discoverydate"):
    """Rows of a tns_table() between two dates (ISO text, inclusive, on `column`: discoverydate, creationdate or
    lastmodified) and with a TNS type in `types` (exact names, e.g. 'SN Ia-91bg-like') or a family in `families`
    (labels.family names, e.g. {'91bg', 'Iax'}).  Done on the table, so no request per query."""
    t = table
    m = pd.Series(True, index=t.index)
    if date_from or date_to:
        d = pd.to_datetime(t[column], format="ISO8601", utc=True, errors="coerce")
    if date_from:
        m &= d >= pd.to_datetime(date_from, utc=True)
    if date_to:
        end = pd.to_datetime(date_to, utc=True)
        m &= d < end + pd.Timedelta(days=1) if len(str(date_to)) <= 10 else d <= end
    if types:
        m &= t["type"].isin([types] if isinstance(types, str) else types)
    if families:
        from .labels import family
        fam = {s: family(s) for s in t["type"].unique()}
        m &= t["type"].map(fam).isin([families] if isinstance(families, str) else families)
    return t[m]


# ------------------------------------------------------------------ WISeREP
WISEREP_URL = "https://www.wiserep.org"
query.MIN_GAP.setdefault("www.wiserep.org", 1.0)


def _wis_records(path, params, refresh=False):
    records = None

    def ok(b):
        nonlocal records
        try:
            if b[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(b)) as z:
                    js = [m for m in z.infolist() if m.filename.lower().endswith(".json")]
                    if len(js) != 1 or js[0].file_size > 50_000_000:
                        return "WISeREP: expected one JSON metadata table under 50 MB"
                    b = z.read(js[0])
            d = json.loads(b.decode("utf-8-sig"))
        except (zipfile.BadZipFile, EOFError, zlib.error, ValueError, RuntimeError, OSError) as e:
            return f"WISeREP: unreadable metadata ({type(e).__name__})"
        if isinstance(d, dict):
            d = next((d[k] for k in ("spectra", "data", "results", "objects") if isinstance(d.get(k), list)), None)
        if not isinstance(d, list) or any(not isinstance(r, dict) or not str(r.get("id")).isdigit() for r in d):
            return "WISeREP: expected a list of records with IDs"
        if path.endswith("spectra") and any("public" not in r for r in d):
            return "WISeREP: missing public flags"
        records = d
        return ""

    b = query.fetch(WISEREP_URL + path, params, ok, timeout=90, refresh=refresh, suffix="zip" if path.endswith("spectra") else "json")
    if records is None and (why := ok(b)):              # also support offline providers that return bytes directly
        raise SourceDown(why)
    return records


def _wis_pages(path, base, limit, max_pages, refresh, dry_run, public="yes"):
    out, seen = [], set()
    for page in range(max_pages):
        q = base + [("public", public), ("page", str(page)), ("num_page", str(limit)), ("format", "json")]
        if dry_run:
            print(f"DRY-RUN GET {WISEREP_URL}{path}?{urllib.parse.urlencode(q)}")
            return None
        recs = _wis_records(path, q, refresh)
        fresh = [r for r in recs if str(r["id"]) not in seen]
        if len(fresh) != len(recs):
            warnings.warn(f"WISeREP {path}: repeated IDs on page {page}. The list may be incomplete")
        out.extend(fresh)
        seen.update(str(r["id"]) for r in fresh)
        if len(recs) < limit or not fresh:
            return out
    warnings.warn(f"WISeREP {path}: stopped after {max_pages} pages; the list may be cut")
    return out


def _wis_name(name):
    return _iau(name).replace(" ", "")


def _wis_exact(t, name):
    """Protect an IAU-name search from e.g. 2011fea among the results for 2011fe. Survey aliases are resolved by WISeREP."""
    key = _wis_name(name).casefold()
    if len(t) and re.fullmatch(r"\d{4}[a-z]+", key):
        t = t[t["name"].map(lambda n: _wis_name(n).casefold() == key)]
    return t.reset_index(drop=True)


def wiserep_objects(name=None, ra=None, dec=None, radius=10.0, limit=100, max_pages=10, refresh=False, dry_run=False):
    """Public WISeREP objects by exact name (IAU designation or a survey name) or in a cone (radius in arcsec) ->
    DataFrame(objid, name, internal_names, ra, dec, type, redshift, hostname, spectra_count, ...)."""
    if ra is not None:
        base = [("ra", f"{float(ra):.6f}"), ("decl", f"{float(dec):+.6f}"), ("radius", f"{float(radius):g}"), ("coords_unit", "arcsec")]
    elif name:
        base = [("name", _wis_name(name)), ("name_like", "1")]
    else:
        raise ValueError("give name or ra and dec")
    recs = _wis_pages("/search", base, limit, max_pages, refresh, dry_run)
    if recs is None:
        return None
    if not recs:
        return pd.DataFrame(columns=["objid", "name", "internal_names", "ra", "dec", "type", "redshift", "hostname", "spectra_count"])
    t = pd.DataFrame(recs).rename(columns={"id": "objid", "ra": "ra_text", "dec": "dec_text", "ra_deg": "ra", "dec_deg": "dec"})
    names = t.reindex(columns=["iauname_prefix", "iauname"]).astype("string").fillna("")
    t["name"] = (names.iauname_prefix + " " + names.iauname).str.strip()
    return _wis_exact(t, name) if ra is None else t


_SPEC_COLS = dict(id="spec_id", objid="objid", iauname_w_prefix="name", internal_names="internal_names", obj_type_name="type", redshift="redshift",
                  obsdate="obsdate", jd="jd", inst="instrument", tel_nick="telescope", lambdamin="wave_min", lambdamax="wave_max",
                  public="public", end_prop_period="end_prop_period", source_group_name="group", spectype_name="spectype",
                  wl_medium_name="medium", wl_unit_name="wave_unit", units_name="flux_units", asciifile="asciifile", fitsfile="fitsfile", contrib="contrib", publish="bibcode")


def wiserep_spectra(name=None, ra=None, dec=None, radius=10.0, public_only=True, limit=100, max_pages=10, refresh=False, dry_run=False):
    """WISeREP spectra of one object (exact name) or of the objects in a cone -> DataFrame(spec_id, name, mjd, obsdate,
    instrument, telescope, wave_min, wave_max (in wave_unit, usually Angstrom), medium (Air / Vacuum), public,
    end_prop_period, group, asciifile, fitsfile, bibcode, ...).  public_only=False lists what WISeREP shows without a key (public=all), flag included;
    no key is ever sent, and wiserep_download fetches public spectra only."""
    if ra is not None:
        objs = wiserep_objects(ra=ra, dec=dec, radius=radius, refresh=refresh, dry_run=dry_run)
        if objs is None:
            return None
        base = [("obj_ids", ",".join(str(i) for i in objs.objid))] if len(objs) else []
    elif name:
        base = [("name", _wis_name(name)), ("name_like", "1")]
    else:
        raise ValueError("give name or ra and dec")
    recs = _wis_pages("/search/spectra", base, limit, max_pages, refresh, dry_run, "yes" if public_only else "all") if base else []
    if recs is None:
        return None
    t = pd.DataFrame(recs).reindex(columns=list(_SPEC_COLS)).rename(columns=_SPEC_COLS)
    for c in ("spec_id", "objid", "redshift", "jd", "wave_min", "wave_max"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["public"] = t["public"].map(_public_flag).astype(bool)
    if public_only:
        t = t[t.public].copy()
    if ra is None:
        t = _wis_exact(t, name)
    t.insert(3, "mjd", t.pop("jd") - 2400000.5)
    for c in ("asciifile", "fitsfile"):
        t[c] = t[c].map(_file_name)
    return t.sort_values(["name", "mjd"]).reset_index(drop=True)


_WAVE_UNIT = (("angstrom", 1.0), ("å", 1.0), ("nano", 10.0), ("nm", 10.0), ("micro", 1e4), ("um", 1e4), ("μm", 1e4))


def _wis_label(t, r):
    """Put WISeREP's own labels on a table from snspec.read_spectrum: medium where the file does not say it, wavelengths in
    Angstrom, flux unit.  Where the file's header disagrees, the header is kept and the label noted."""
    a = t.attrs
    text = lambda k: _file_name(r.get(k)) or ""
    med = next((m for m in ("air", "vacuum") if text("medium").lower().startswith(m[:3])), None)
    if med and a.get("medium") not in ("air", "vacuum"):
        a.update(medium=med, medium_evidence="WISeREP label")
    elif med and a["medium"] != med:
        a["notes"].append(f"WISeREP labels the wavelengths {med}, the file says {a['medium']}: the file is followed")
    unit = text("wave_unit")
    k = next((v for p, v in _WAVE_UNIT if unit.casefold().startswith(p)), None)
    said, top = pd.to_numeric(r.get("wave_max"), errors="coerce"), t.wave_obs.max()
    if unit and a.get("wave_unit_evidence") == "FITS":
        if k != 1:
            a["notes"].append(f"the FITS wavelength axis was read in Angstrom. WISeREP's {unit} label is not applied again")
    elif unit and k is None:
        a.update(wave_unit=unit)
        a["notes"].append(f"wavelengths left as in the file: WISeREP's unit {unit!r} is not known here")
    elif unit and k != 1:                                  # not when the reader has converted already (a FITS header with its unit)
        if not (np.isfinite(said) and said > 0 and top > 0 and abs(np.log(top / (k * said))) < abs(np.log(top / said))):
            t["wave_obs"] *= k
            a["notes"].append(f"wavelengths x {k:g}: WISeREP gives them in {unit}")
    flux = text("flux_units")
    if flux and flux != "Other" and a.get("flux_unit") in (None, "", "unknown"):
        a["flux_unit"] = flux
    if "jy" in flux.lower() or "hz" in flux.lower():
        a["notes"].append(f"flux is F_nu ({flux}), not F_lambda: multiply by c / wavelength^2 before slopes, colours or wide lines")
    return t


def _wis_batches(group):
    """WISeREP identifies files inside one zip by name. Never ask for two different spectra under the same name."""
    batch = {}
    for name, i, spec_id in group:
        if len(batch) == 50 or name in batch:
            yield batch
            batch = {}
        batch[name] = (i, spec_id)
    if batch:
        yield batch


def _wis_files(batch, kind, refresh):
    ids = ",".join(str(spec_id) for _, spec_id in batch.values())
    q = [("spec_ids", ids), ("public", "yes"), ("page", "0"), ("num_page", "50"), ("format", "json"), ("files_type", kind)]
    paths = {}

    def valid(b):
        if b.strip() == b"[]":
            return ""
        return "" if zipfile.is_zipfile(io.BytesIO(b)) else "WISeREP: not a zip reply"

    b = query.fetch(WISEREP_URL + "/search/spectra", q, valid, timeout=180, refresh=refresh, suffix="zip")
    if b.strip() == b"[]":
        return paths
    folder = query.cache_dir() / "www.wiserep.org" / "files"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for m in z.infolist():
                name = Path(m.filename).name
                if m.is_dir() or name not in batch:
                    continue
                if name in paths:
                    raise SourceDown("WISeREP: multiple files for one spectrum in the archive")
                safe = re.sub(r"[^A-Za-z0-9_.+-]", "_", name).lstrip(".")
                if not safe or m.file_size > 50_000_000:
                    raise SourceDown("WISeREP: missing name or spectrum larger than 50 MB")
                dest = folder / f"{batch[name][1]}_{safe}"
                if refresh or not dest.exists():
                    _write_bytes(dest, z.read(m))
                paths[name] = dest
    except (zipfile.BadZipFile, EOFError, zlib.error, ValueError, OSError) as e:
        raise SourceDown(f"WISeREP: unreadable spectrum archive ({type(e).__name__})") from None
    return paths


def wiserep_download(spectra, max_files=20, refresh=False):
    """Download PUBLIC spectra (rows of wiserep_spectra) and read them with snspec.read_spectrum.  WISeREP's labels go
    along: attrs['medium'] is its Air / Vacuum label where the file does not say (vacuum read as air makes a velocity 83
    km/s too low), wavelengths in nm or micron are converted to Angstrom, attrs['notes'] says so and warns of F_nu.
    -> list of (row dict, table or None, note).  Rows not public are refused, not fetched.  Files come in WISeREP's
    zip (asked with public=yes, ascii first, FITS where no ascii exists), cached under their spectrum IDs.
    One result per input row, in the same order."""
    from . import snspec
    rows = spectra.to_dict("records") if isinstance(spectra, pd.DataFrame) else list(spectra)
    if not isinstance(max_files, (int, np.integer)) or max_files < 0:
        raise ValueError("max_files must be a nonnegative integer")
    out, groups, n = [None] * len(rows), {"ascii": [], "fits": []}, 0
    for i, r in enumerate(rows):
        ascii_name = _file_name(r.get("asciifile"))
        name = ascii_name or _file_name(r.get("fitsfile"))
        sid = str(r.get("spec_id")).strip().removesuffix(".0")
        if not _public_flag(r.get("public")):
            out[i] = (r, None, "not public: not downloaded")
        elif not name:
            out[i] = (r, None, "no file listed")
        elif not sid.isdigit() or int(sid) <= 0:
            out[i] = (r, None, "invalid spectrum ID")
        else:
            n += 1
            if n > max_files:
                out[i] = (r, None, "over max_files: not fetched")
                continue
            groups["ascii" if ascii_name else "fits"].append((Path(name).name, i, int(sid)))
    if n > max_files:
        warnings.warn(f"{n} public spectra; only the first {max_files} are fetched (raise max_files)")
    for kind, group in groups.items():
        for batch in _wis_batches(group):
            paths = _wis_files(batch, kind, refresh)
            for name, (i, _) in batch.items():
                f, r = paths.get(name), rows[i]
                if f is None:
                    out[i] = (r, None, "not in WISeREP's public download")
                    continue
                try:
                    out[i] = (r, _wis_label(snspec.read_spectrum(f), r), str(f))
                except (ValueError, OSError, IndexError) as e:
                    out[i] = (r, None, f"{f.name}: {type(e).__name__}: {e}")
    return out

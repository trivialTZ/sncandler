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
import http.client
import io
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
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
    """A secrets file -> dict.  KEY=VALUE lines ('export ' and quotes stripped, '#' comments) and netrc entries
    'machine HOST login L password P', read as HOST.login and HOST.password.  Warns if others can read the file."""
    p = Path(path).expanduser()
    if p.stat().st_mode & 0o077:
        warnings.warn(f"{p} can be read by other users: chmod 600 it")
    text, d = p.read_text(), {}
    toks, host = text.split(), None
    for i, t in enumerate(toks[:-1]):
        if t == "machine":
            host = toks[i + 1]
        elif t in ("login", "password", "account") and host:
            d[f"{host}.{t}"] = toks[i + 1]
    for line in text.splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            d[re.sub(r"^export\s+", "", k.strip())] = v.strip().strip("'\"")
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
                    keep = e.code in (307, 308) and self.same_host(nxt)
                    return self.request(method if keep else "GET", nxt, data if keep else None, None, max_bytes, _hops + 1)
                if e.code == 429 and n429 < self.max_429:
                    n429 += 1
                    self.sleep(min(_retry_after(h), 900.0) + 1.0)
                    continue
                try:
                    eb = e.read(20000)
                except Exception:        # noqa: BLE001
                    eb = b""
                return Reply(e.code, eb, h, "http_error")
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:
                nnet += 1
                if method == "POST" or nnet > self.retries:       # a POST may have created a job: never send it twice
                    return Reply(None, type(e).__name__.encode(), {}, "connect_error" if _not_sent(e) else "no_response")
                self.sleep(min(30.0 * 2 ** (nnet - 1), 600.0))


# ------------------------------------------------------------------ ledger
class Ledger:
    """work/ledger/<key>.json, one per item, written atomically (mode 600); work/state.json; work/log.txt (redacted);
    lock() lets one process at a time change the folder."""

    def __init__(self, root, create=True):
        self.root = Path(root).expanduser()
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
        tmp = p.with_name("." + p.name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)

    def put(self, key, rec):
        if not _KEY.fullmatch(key):
            raise ValueError(f"ledger key {key!r}: letters, digits, _ . - only (64 at most)")
        self._write(self.dir / f"{key}.json", rec)

    def drop(self, key):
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
        with open(self.root / "log.txt", "a") as f:
            f.write(line + "\n")

    @contextmanager
    def lock(self):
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
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(data)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _targets(t, window):
    """Target table -> DataFrame(tag, ra, dec, *window), checked.  Tags are the user's ids; they name files and appear in
    the job comment sent to the server, so use plain ids (letters, digits, _ . -)."""
    d = (t if isinstance(t, pd.DataFrame) else pd.DataFrame(t)).copy()
    if "mjd_min" in d and window[0] == "jdstart" and "jdstart" not in d:
        d["jdstart"], d["jdend"] = d.mjd_min.astype(float) + 2400000.5, d.mjd_max.astype(float) + 2400000.5
    miss = [c for c in ("tag", "ra", "dec", *window) if c not in d]
    if miss:
        raise ValueError(f"targets need columns {miss}")
    d["tag"] = d.tag.astype(str)
    bad = [g for g in d.tag if not _KEY.fullmatch(g)]
    if bad or d.tag.duplicated().any():
        raise ValueError(f"tags must be unique and plain (letters, digits, _ . -): {bad[:3] or list(d.tag[d.tag.duplicated()][:3])}")
    for c in ("ra", "dec", *window):
        d[c] = d[c].astype(float)
    off = ~(d.ra.between(0, 360, inclusive="left") & d.dec.between(-90, 90) & (d[window[0]] < d[window[1]]))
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


class AtlasForced:
    """ATLAS forced photometry for many positions, resumable.  Read the replies with lightcurves.read_atlas_forced.

        a = AtlasForced("work/atlas", secrets_file="~/.my_secrets")       # token: env ATLAS_FP_TOKEN or the file
        a.run(targets)          # tag, ra, dec, mjd_min, mjd_max; submit, wait, collect, delete until every target ends
        a.status()              # counts from the ledger only; no network, no token

    Server facts (API guide, /api/schema/ and the atlasserver source, read 2026-11-01): POST /queue/ -> 201 with id and
    url; GET /queue/<id>/ (finishtimestamp, error_msg, result_url); DELETE /queue/<id>/ -> 204; GET /queuepositions.json
    lists this account's unfinished tasks; 60 writes and 600 reads a minute per user, 429 with Retry-After; more than 500
    queued tasks -> HTTP 400 'too many queued tasks'; result_url is short-lived, so a result is fetched as soon as its task
    finishes, and the task is then deleted from the server, as the guide asks.
    Safety: a 'submitting' record is written before each POST.  A POST without a clear answer is never re-sent: it is
    settled from the server's own task listing (each task carries the comment '<prefix> <tag>'), which also rebuilds a
    lost ledger.  A target the server rejects (400 / 422) is not retried; a refused token (401 / 403) stops everything.
    The token (env ATLAS_FP_TOKEN, or ATLAS_FP_TOKEN / a netrc entry for fallingstar-data.com in the secrets file) is
    checked for shape locally and sent only to the API host.  Files: work/ledger/<tag>.json, work/raw/<tag>.txt, work/log.txt.
    Checked offline against a local fake server: resume, throttle, queue caps, uncertain POST, lost ledger, refused
    token, foreign redirect, lock, dry run.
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
        """{tag: [(id, url)]} of this prefix's tasks on the server (all pages), or None on failure."""
        url, found, rx = self.base + "/queue/?format=json&pagesize=100", {}, re.compile(re.escape(self.prefix) + r" (\S+)$")
        for _ in range(500):
            d = self._get(url)[1]
            if not isinstance(d, dict):
                return None
            for t in d.get("results") or []:
                m = rx.match(str(t.get("comment") or ""))
                if m and t.get("id") is not None:
                    found.setdefault(m.group(1), []).append((int(t["id"]), t.get("url")))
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
        found = self._listing()
        if found is None:
            c["listing_failed"] += 1
            return c
        rows = {t["tag"]: t for t in T.to_dict("records")}
        for tag, tasks in sorted(found.items()):
            if tag not in rows:
                continue                                  # not in this target list: not ours to touch
            c["duplicate_tag_on_server"] += len(tasks) > 1      # reported, never deleted automatically
            tid, url = sorted(tasks)[0]
            rec = led.get(tag)
            if rec is not None and rec.get("id") is not None and all(rec["id"] != x[0] for x in tasks):
                c["ledger_id_differs_from_server"] += 1
                continue
            if rec is None or rec.get("state") == "submitting":
                led[tag] = rec = dict(tag=tag, payload=self.payload(rows[tag]), state="queued", id=tid, url=url, adopted_utc=_utc())
                self.led.put(tag, rec)
                c["adopted"] += 1
        for tag in unsure:
            if led.get(tag, {}).get("state") == "submitting":      # not on the server: the POST created nothing
                self.led.drop(tag)
                del led[tag]
                c["uncertain_cleared"] += 1
        return c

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
        x = self._client().request("DELETE", r["url"])
        r.update(delete_http=x.status, deleted=x.status in (200, 202, 204, 404))
        self.led.put(r["tag"], r)
        c["deleted" if r["deleted"] else "delete_retry"] += 1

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
                r.update(state="lost", lost_utc=_utc(), reason="task 404 before collection")
                self.led.put(r["tag"], r)
                c["lost"] += 1
                continue
            if not isinstance(d, dict):
                c["task_read_failed"] += 1
                continue
            if not d.get("finishtimestamp"):
                c["running" if d.get("starttimestamp") else "queued_not_listed"] += 1
                continue
            r.update({k: d[k] for k in ("timestamp", "starttimestamp", "finishtimestamp", "waittime", "runtime", "attempt_count") if k in d})
            err, ru = d.get("error_msg"), d.get("result_url")
            if err or not ru:
                r.update(state="failed", reason=f"server error_msg: {str(err)[:300]}" if err else "finished without result_url")
                c["failed"] += 1
                self._delete(r, c)
                continue
            x = self._client().request("GET", urllib.parse.urljoin(r["url"], ru), max_bytes=self.max_bytes)
            if x.status == 200 and x.kind == "ok" and looks_like_atlas(x.body):
                _write_bytes(self.raw / f"{r['tag']}.txt", x.body)
                r.update(state="collected", collected_utc=_utc(), result_bytes=len(x.body),
                         result_rows=sum(1 for ln in x.body.decode("utf-8", "replace").splitlines()[1:] if ln.strip()))
                c["collected"] += 1
                self._delete(r, c)
                continue
            r["download_attempts"] = int(r.get("download_attempts", 0)) + 1
            r["download_problem"] = "oversize" if x.kind == "too_big" else "not ATLAS text" if x.status == 200 else f"http {x.status} {x.kind}"
            if x.status in (404, 410) or r["download_attempts"] >= 5:
                r.update(state="failed", reason="result download: " + r["download_problem"])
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
        max_queued unfinished tasks.  Returns counts."""
        T = _targets(targets, ("mjd_min", "mjd_max"))
        if self.dry_run:
            led = self.led.load()
            self._reconcile(led, T)
            return dict(self._submit(led, T, max_submit))
        with self.led.lock():
            led = self.led.load()
            c = self._reconcile(led, T) + self._submit(led, T, max_submit)
            self.led.log("submit: " + _fmt(c))
            return dict(c)

    def collect(self):
        """Fetch every finished task's result into raw/<tag>.txt and delete the task from the server.  Idempotent."""
        if self.dry_run:
            undel = [r for r in self.led.load().values() if r.get("state") in ("collected", "failed") and r.get("id") and not r.get("deleted")]
            for r in undel:
                self._client().request("DELETE", r["url"])
            return {"would_retry_delete": len(undel)}
        with self.led.lock():
            c = self._collect(self.led.load())
            self.led.log("collect: " + _fmt(c))
            return dict(c)

    def cancel(self, force=False):
        """Delete this round's tasks that have not started (all unfinished ones if force); they become 'cancelled'."""
        c = Counter()
        with self.led.lock():
            for r in sorted((r for r in self.led.load().values() if r.get("state") == "queued"), key=lambda x: x["tag"]):
                st, d = self._get(r["url"])
                if st == 404:
                    r.update(state="lost", lost_utc=_utc(), reason="task 404 at cancel")
                    self.led.put(r["tag"], r)
                    c["lost"] += 1
                    continue
                if not isinstance(d, dict):
                    c["task_read_failed"] += 1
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

    def status(self, targets=None):
        """Counts from the ledger and raw/ only: no network, no token.  finished = nothing left to submit, wait for or delete."""
        led = self.led.load()
        tags = set(_targets(targets, ("mjd_min", "mjd_max")).tag) if targets is not None else set(led)
        st = Counter(r.get("state") for r in led.values())
        raw = {p.stem for p in self.raw.glob("*.txt")}
        s = dict(targets=len(tags), unsubmitted=len(tags - set(led)), submitting_uncertain=st["submitting"], queued_or_running=st["queued"],
                 collected=st["collected"], failed=st["failed"], lost=st["lost"], rejected=st["rejected"], cancelled=st["cancelled"],
                 not_deleted_on_server=sum(r.get("state") in ("collected", "failed") and bool(r.get("id")) and not r.get("deleted") for r in led.values()),
                 raw_files=len(raw), collected_without_raw=sum(r.get("state") == "collected" and g not in raw for g, r in led.items()))
        s["finished"] = s["unsubmitted"] == s["submitting_uncertain"] == s["queued_or_running"] == s["not_deleted_on_server"] == 0
        return s

    def results(self):
        """{tag: path of the raw reply} for every collected target."""
        return {r["tag"]: self.raw / f"{r['tag']}.txt" for r in self.led.load().values() if r.get("state") == "collected"}

    def run(self, targets, max_submit=100, cycle_s=300.0, max_hours=336.0):
        """submit + collect in a loop until every target is collected or ended (failed / lost / rejected).
        Returns 'finished' or 'max_hours' (run again to continue: nothing is sent twice)."""
        T = _targets(targets, ("mjd_min", "mjd_max"))
        if self.dry_run:
            return dict(submit=self.submit(T, max_submit), collect=self.collect())
        t_end = time.time() + 3600.0 * max_hours
        with self.led.lock():
            self.led.log(f"run start: {len(T)} targets, max_queued {self.max_queued}, cycle {cycle_s:g} s")
            self.led.log("reconcile: " + _fmt(self._reconcile(self.led.load(), T)))
            while True:
                led = self.led.load()
                cc = self._collect(led)
                rc = self._reconcile(led, T, only_uncertain=True)
                sc = self._submit(led, T, max_submit)
                s = self.status(T)
                self.led.log(f"collect: {_fmt(cc)} | submit: {_fmt(sc)}" + (f" | reconcile: {_fmt(rc)}" if rc else ""))
                if s["finished"]:
                    self.led.log("finished: " + _fmt(s))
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
    tp = _Table()
    tp.feed(text)
    rows = []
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
        for r in tab[h + 1:]:
            def cell(n):
                j = ci[n]
                return r[j] if j is not None and j < len(r) else {"text": "", "href": []}
            ra, de = _num(cell("ra")["text"]), _num(cell("dec")["text"])
            if ra is None or de is None:
                continue
            lc = None
            for src in [cell("lightcurve")["text"], *cell("lightcurve")["href"], *(c["text"] for c in r), *(h_ for c in r for h_ in c["href"])]:
                m = _LC_PATH.search(src or "")
                if m:
                    lc = m.group(0)
                    break
            rows.append(dict(ra=ra, dec=de, startjd=_num(cell("startjd")["text"]), endjd=_num(cell("endjd")["text"]), reqid=cell("reqid")["text"].strip(),
                             ended=cell("ended")["text"].strip(), exitcode=cell("exitcode")["text"].strip(), lc=lc))
    return rows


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
        out.append(int(cand[max(ok, key=lambda i: (-sep[i], str(rows[cand[i]]["reqid"])))]) if len(ok) else -1)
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

    Rules learned the hard way, enforced here:
      * one jdstart / jdend per POST, at most per_post (140) positions per POST; jdstart >= JD 2458194.5 (the service
        refuses earlier ones) and jdend not in the future;
      * the status page lists only jobs the service has taken in, never queued ones; so a POST without an answer becomes
        'ambiguous' and is never re-sent by the code: it turns 'accepted' when its positions appear on the page, and only
        retry(key, confirm=True) after a human check sends it again;
      * a 4xx answer is a refusal: everything holds; a 5xx is retried at most twice, 30 min apart, and only if a fresh page
        does not show the positions; a 200 whose echo (jd window, nra, ndec) does not match the request holds everything;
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
    def _page_rows(self):
        return parse_zfps_status(self.page.read_text(errors="replace")) if self.page.exists() else []

    def plan(self, targets, jd_floor=JD_FLOOR, same_arcsec=1.0, days=90.0):
        """Add targets to the plan as new batches (no network).  Refused, with the reason: tags already in the ledger,
        windows below the floor or in the future, two targets within same_arcsec, a position already planned, sent from
        this ledger in the last `days` days or present on the saved status page.  Returns dict(new_batches, positions, refused DataFrame)."""
        T = _targets(targets, ("jdstart", "jdend"))
        led = {**self.led.load(), **self._dry}
        why = pd.Series("", index=T.index)
        known = {g for b in led.values() for g in b["tags"]}
        why[T.tag.isin(known)] = "tag already in the ledger"
        now_jd = time.time() / 86400.0 + 2440587.5
        why[(T.jdstart < jd_floor) & (why == "")] = f"jdstart before {jd_floor}"
        why[(T.jdend > now_jd + 1e-6) & (why == "")] = "jdend in the future"
        u = sky.unit_vectors(T.ra, T.dec)
        for i, j in sorted(cKDTree(u).query_pairs(sky.chord(same_arcsec))):
            why[j] = why[j] or f"within {same_arcsec:g} arcsec of {T.tag[i]} in this list"
        old = [(r, d) for b in led.values() if b["state"] == "planned" or (b.get("submitted_utc") and _age(b["submitted_utc"]) < days * 86400)
               for r, d in zip(b["ra"], b["dec"])]
        old += [(r["ra"], r["dec"]) for r in self._page_rows()]
        if old:
            hit = _near(T.ra.to_numpy(), T.dec.to_numpy(), *np.array(old).T, same_arcsec) >= 0
            why[hit & (why == "")] = f"already planned, sent within {days:g} days, or on the status page"
        ok = T[why == ""]
        n0 = max([int(k[1:]) for k in led] + [0])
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
        elif r.kind == "no_response":
            out = "ambiguous"
        else:
            out = "retry_wait"                         # 5xx, or the connection was never made
        b["attempts"][-1].update(http=r.status, outcome=out, answer=txt[:300])
        b["state"] = out
        if out in ("accepted", "ambiguous", "check"):
            b["submitted_utc"] = b["attempts"][-1]["utc"]
        if out == "retry_wait" and len(b["attempts"]) >= self.max_attempts:
            b["state"] = out = "failed"
        if out in ("check", "refused", "failed"):
            st["hold"] = f"batch {b['key']}: {out} (HTTP {r.status}); read work/log.txt, fix, then clear_hold()"
        self.led.put(b["key"], b)
        self.led.save_state(st)
        self.led.log(f"post {b['key']}: n={b['n']} http={r.status} outcome={out}")
        return out

    def _locked(self):
        return contextmanager(lambda: (yield))() if self.dry_run else self.led.lock()

    def submit(self, max_posts=1):
        """Send the next planned batches (plan order; batches waiting for a retry first), at most max_posts.  Needs a
        status page fetched within fresh_s, so a batch already taken in by the service is recognised, not sent again."""
        with self._locked():
            return self._submit(max_posts)

    def _submit(self, max_posts):
        st, led = self.led.state(), {**self.led.load(), **self._dry}
        if st.get("hold"):
            return {"held": st["hold"]}
        lp = st.get("last_poll") or {}
        if not self.dry_run and not (lp.get("ok") and _age(lp["utc"]) < self.fresh_s):
            return {"waiting": "no status page fetched in the last %.0f min: poll() first" % (self.fresh_s / 60)}
        rows = self._page_rows()
        retry = [k for k in sorted(led) if led[k]["state"] == "retry_wait"]
        todo = retry[:1] if retry else [k for k in sorted(led) if led[k]["state"] == "planned"]
        c = Counter()
        for k in todo[:max_posts]:
            b = led[k]
            if retry and _age(b["attempts"][-1]["utc"]) < self.retry_gap_s:
                c["retry_not_yet"] += 1
                break
            seen = [r for r in rows if abs((r["startjd"] or b["jdstart"]) - b["jdstart"]) < 0.05 and abs((r["endjd"] or b["jdend"]) - b["jdend"]) < 0.05]
            if seen and (_near(b["ra"], b["dec"], [r["ra"] for r in seen], [r["dec"] for r in seen], 1.0) >= 0).any():
                if not self.dry_run and b["attempts"]:      # an earlier POST did reach the service after all
                    b.update(state="accepted", submitted_utc=b["attempts"][-1]["utc"], note="seen on the status page: not sent again")
                    self.led.put(k, b)
                elif not self.dry_run:                      # never sent from here, yet on the account: a human must look
                    st["hold"] = f"positions of planned batch {k} are already on the account's status page; check, then clear_hold()"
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

    def retry(self, key, confirm=False):
        """A human checked that an 'ambiguous' (or 'check') batch did not reach the service: plan it again."""
        if not confirm:
            raise ValueError("retry sends positions that may already be queued at IPAC; check the account first, then confirm=True")
        led = self.led.load()
        b = led[key]
        b.update(state="planned", note=f"re-planned by hand {_utc()} after {b['state']}")
        self.led.put(key, b)

    def clear_hold(self):
        st = self.led.state()
        st.pop("hold", None)
        self.led.save_state(st)

    # -------------------------------------------------------------- poll and download
    def poll(self, download=True, force=False):
        """One status query (refused within min_poll_s of the last), rows matched to our batches by window and position
        (1 arcsec), then the light curves offered and not yet on disk are downloaded.  Returns counts."""
        with self._locked():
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
        zero = r.status == 400 and "Zero records returned" in txt       # an account with no job in 30 days: a valid empty table
        st["last_poll"] = dict(utc=_utc(), http=r.status, ok=r.status == 200 or zero)
        if r.status in (401, 403):
            st["hold"] = f"status query refused (HTTP {r.status})"
        if not st["last_poll"]["ok"]:
            self.led.save_state(st)
            self.led.log(f"poll: HTTP {r.status} {r.kind}; nothing changed")
            return {"poll_failed": r.status or r.kind}
        _write_bytes(self.page, redact(txt).encode())
        rows = parse_zfps_status(txt) if r.status == 200 else []
        cnt, mine = Counter(rows=len(rows)), set()
        led = self.led.load()
        for k in sorted(led):
            b = led[k]
            if b["state"] not in _POSTED + ("retry_wait",):
                continue
            for tag, i in zip(b["tags"], match_rows(rows, b["ra"], b["dec"], b["jdstart"], b["jdend"])):
                if i < 0:
                    continue
                mine.add(i)
                x, p = rows[i], b["pos"].setdefault(tag, {})
                p.update(reqid=x["reqid"], ended=x["ended"], exitcode=x["exitcode"], lc=x["lc"], done=_row_done(x))
            if b["state"] in ("posting", "ambiguous", "retry_wait") and b["pos"]:
                b["state"] = "accepted"
                b["note"] = "seen on the status page after an unclear answer"
                cnt["unclear_then_seen"] += 1
            if download:
                self._download(b, cnt)
            if b["state"] == "accepted" and len(b["pos"]) == b["n"] and all(p["done"] for p in b["pos"].values()):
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
        """Counts from the ledger (no network): positions planned / submitted / on disk / no file / outstanding / unclear,
        and warnings."""
        led, st = self.led.load(), self.led.state()
        s = Counter()
        warn = []
        for k, b in sorted(led.items()):
            s["batches_" + b["state"]] += 1
            if b["state"] == "planned":
                s["planned"] += b["n"]
                continue
            if b["state"] not in _POSTED:
                s["not_sent_" + b["state"]] += b["n"]
                continue
            s["submitted"] += b["n"]
            disk = sum(bool(p.get("file")) for p in b["pos"].values())
            nofile = sum(not p.get("file") and p.get("done") and (not p.get("lc") or p.get("no_file")) for p in b["pos"].values())
            s["on_disk"] += disk
            s["no_file"] += nofile
            s["outstanding"] += b["n"] - disk - nofile
            s["unclear"] += b["n"] if b["state"] in ("ambiguous", "posting") else 0
            age = _age(b["submitted_utc"]) / 86400 if b.get("submitted_utc") else 0
            if b["state"] != "complete" and age > 25:
                warn.append(f"{k}: sent {age:.0f} days ago and not complete; jobs leave the status page after 30 days")
            elif b["state"] in ("accepted", "ambiguous") and not b["pos"] and age > 7:
                warn.append(f"{k}: sent {age:.0f} days ago and not yet on the status page")
        out = {k: s[k] for k in ("planned", "submitted", "on_disk", "no_file", "outstanding", "unclear")}
        out.update({k: v for k, v in s.items() if k not in out}, hold=st.get("hold"), last_poll=(st.get("last_poll") or {}).get("utc"), warnings=warn)
        out["finished"] = not s["planned"] and not s["outstanding"] and not s["batches_retry_wait"]
        return out

    def run(self, max_posts=1, cycle_s=3600.0, max_hours=None):
        """poll + submit every cycle_s until every planned position is sent and every one sent is on disk or ended without
        a file.  Returns 'finished', 'held: ...', 'unclear ...' or 'max_hours' (run again to continue)."""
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
            if s["outstanding"] and s["outstanding"] == s["unclear"] and any("not yet on the status page" in w for w in s["warnings"]):
                return "unclear: only unanswered POSTs are left and none appeared in 7 days; check the account, then retry(key, confirm=True)"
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


def tns_object(name, spectra=True, refresh=False, dry_run=False):
    """TNS record of one object (get/object) -> dict, or None if TNS does not know the name.  Bot marker and key only
    from the environment (TNS_API_KEY, TNS_TNS_ID, TNS_MARKER_TYPE, TNS_MARKER_NAME); cached by the public request."""
    data = {"objname": _iau(name), "spectra": "1" if spectra else "0", "photometry": "0"}
    if dry_run:
        _tns_show("api/get/object", data)
        return None
    return _dossier().tns_post("get/object", data, refresh)


def tns_search(name=None, ra=None, dec=None, radius=5.0, internal=None, refresh=False, dry_run=False):
    """TNS get/search by designation, survey name (internal=...) or cone (ra, dec in deg, radius in arcsec) ->
    DataFrame(objname, prefix, objid).  An empty table means TNS answered 'nothing'; a failure raises SourceDown."""
    if ra is not None:
        data = {"ra": f"{float(ra):.6f}", "dec": f"{float(dec):+.6f}", "radius": f"{float(radius):g}", "units": "arcsec"}
    elif internal:
        data = {"internal_name": str(internal).strip()}
    elif name:
        data = {"objname": _iau(name)}
    else:
        raise ValueError("give name, internal or ra and dec")
    if dry_run:
        _tns_show("api/get/search", data)
        return None
    d = _dossier().tns_post("get/search", data, refresh)
    return pd.DataFrame(d or [], columns=["objname", "prefix", "objid"]) if not d else pd.DataFrame(d)


def tns_spectra(name, refresh=False):
    """Public spectra TNS lists for one object -> DataFrame(obsdate, mjd, instrument, telescope, group, observer, public,
    asciifile, fitsfile, remarks).  public is False while a proprietary period runs.  TNS gives no wavelength range."""
    o = tns_object(name, True, refresh)
    if o is None:
        raise KeyError(f"TNS does not know {name}")
    rows, now = [], time.time()
    for s in o.get("spectra") or []:
        end = s.get("end_prop_period")
        open_ = not end or str(end) in ("None", "") or time.mktime(time.strptime(str(end)[:10], "%Y-%m-%d")) < now
        rows.append(dict(obsdate=s.get("obsdate"), mjd=(float(s["jd"]) - 2400000.5) if s.get("jd") else np.nan,
                         instrument=(s.get("instrument") or {}).get("name"), telescope=(s.get("telescope") or {}).get("name"),
                         group=(s.get("source_group") or {}).get("name") or s.get("source_group_name"), observer=s.get("observer"),
                         public=str(s.get("public", "1")) == "1" and open_, asciifile=s.get("asciifile") if s.get("asciifile") not in (None, "None") else None,
                         fitsfile=s.get("fitsfile") if s.get("fitsfile") not in (None, "None", "") else None, remarks=s.get("remarks")))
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
    name = "tns_public_objects" + (f"_{day}" if day else "") + ".csv.zip"
    url = f"{TNS_URL}/system/files/tns_public_objects/{name}"
    path = query.cache_dir() / "www.wis-tns.org" / "bulk" / (name if day else name.replace(".csv.zip", f"_{time.strftime('%Y%m%d', time.gmtime())}.csv.zip"))
    if dry_run:
        _tns_show(url[len(TNS_URL) + 1:], None)
        return None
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
            h = {k.lower(): v for k, v in (e.headers or {}).items()}
            _tns_next[0] = time.time() + (float(h.get("x-rate-limit-reset", 60) or 60) if e.code == 429 else 1.0)
            raise (Refused if e.code in (401, 403, 429) else SourceDown)(f"TNS bulk file: HTTP {e.code}") from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            raise SourceDown(f"TNS bulk file: {type(e).__name__}") from None
        rem = h.get("x-rate-limit-remaining")
        _tns_next[0] = time.time() + (float(h.get("x-rate-limit-reset", 60) or 60) + 1 if rem is not None and rem.isdigit() and int(rem) <= 1 else 1.0)
        if b[:4] != b"PK\x03\x04":
            raise SourceDown("TNS bulk file: the reply is not a zip file")
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_bytes(path, b)
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0]).decode("utf-8", "replace")
    stamp, rest = raw.split("\n", 1)
    t = pd.read_csv(io.StringIO(rest), dtype=str, keep_default_na=False)
    t.attrs.update(stamp=stamp.strip().strip('"'), file=str(path))
    return t


def tns_select(table, date_from=None, date_to=None, types=None, families=None, column="discoverydate"):
    """Rows of a tns_table() between two dates (ISO text, inclusive, on `column`: discoverydate, creationdate or
    lastmodified) and with a TNS type in `types` (exact names, e.g. 'SN Ia-91bg-like') or a family in `families`
    (labels.family names, e.g. {'91bg', 'Iax'}).  Done on the table, so no request per query."""
    t = table
    d = pd.to_datetime(t[column], errors="coerce")
    m = pd.Series(True, index=t.index)
    if date_from:
        m &= d >= pd.Timestamp(date_from)
    if date_to:
        m &= d <= pd.Timestamp(date_to) + (pd.Timedelta(days=1) - pd.Timedelta(seconds=1) if len(str(date_to)) <= 10 else pd.Timedelta(0))
    if types:
        m &= t["type"].isin(list(types))
    if families:
        from .labels import family
        fam = {s: family(s) for s in t["type"].unique()}
        m &= t["type"].map(fam).isin(list(families))
    return t[m]


# ------------------------------------------------------------------ WISeREP
WISEREP_URL = "https://www.wiserep.org"
query.MIN_GAP.setdefault("www.wiserep.org", 1.0)


def _wis_records(path, params, refresh=False):
    def ok(b):
        head = b[:300].lstrip()
        return "" if b[:2] == b"PK" or head[:1] in (b"[", b"{") else "not a JSON reply: " + " ".join(head.decode("utf-8", "replace").split())[:120]
    b = query.fetch(WISEREP_URL + path, params, ok, timeout=90, refresh=refresh, suffix="zip" if path.endswith("spectra") else "json")
    if b[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            js = [n for n in z.namelist() if n.lower().endswith(".json")]
            b = z.read(js[0]) if js else b"[]"
    d = json.loads(b.decode("utf-8-sig"))
    if isinstance(d, dict):
        d = next((d[k] for k in ("spectra", "data", "results", "objects") if isinstance(d.get(k), list)), None)
    if not isinstance(d, list):
        raise SourceDown("WISeREP: JSON in an unexpected shape")
    return [r for r in d if isinstance(r, dict)]


def _wis_pages(path, base, limit, max_pages, refresh, dry_run, public="yes"):
    out = []
    for page in range(max_pages):
        q = base + [("public", public), ("page", str(page)), ("num_page", str(limit)), ("format", "json")]
        if dry_run:
            print(f"DRY-RUN GET {WISEREP_URL}{path}?{urllib.parse.urlencode(q)}")
            return None
        recs = _wis_records(path, q, refresh)
        out += recs
        if len(recs) < limit:
            return out
    warnings.warn(f"WISeREP {path}: stopped after {max_pages} pages; the list may be cut")
    return out


def _wis_name(name):
    return _iau(name).replace(" ", "")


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
    t = pd.DataFrame(recs)
    if len(t):
        t = t.rename(columns={"id": "objid", "ra": "ra_text", "dec": "dec_text", "ra_deg": "ra", "dec_deg": "dec"})
        t.insert(1, "name", (t.get("iauname_prefix", "").fillna("") + " " + t["iauname"].fillna("")).str.strip())
    return t


_SPEC_COLS = dict(id="spec_id", objid="objid", iauname_w_prefix="name", internal_names="internal_names", obj_type_name="type", redshift="redshift",
                  obsdate="obsdate", jd="jd", inst="instrument", tel_nick="telescope", lambdamin="wave_min", lambdamax="wave_max",
                  public="public", end_prop_period="end_prop_period", source_group_name="group", spectype_name="spectype",
                  wl_medium_name="medium", units_name="flux_units", asciifile="asciifile", fitsfile="fitsfile", contrib="contrib", publish="bibcode")


def wiserep_spectra(name=None, ra=None, dec=None, radius=10.0, public_only=True, limit=100, max_pages=10, refresh=False, dry_run=False):
    """WISeREP spectra of one object (exact name) or of the objects in a cone -> DataFrame(spec_id, name, mjd, obsdate,
    instrument, telescope, wave_min, wave_max (as stored, usually A), public, end_prop_period, group, asciifile,
    fitsfile, bibcode, ...).  public_only=False lists what WISeREP shows without a key (public=all), flag included;
    no key is ever sent, and wiserep_download fetches public spectra only."""
    if ra is not None:
        objs = wiserep_objects(ra=ra, dec=dec, radius=radius, refresh=refresh, dry_run=dry_run)
        if objs is None:
            return None
        if not len(objs):
            return pd.DataFrame(columns=list(_SPEC_COLS.values()) + ["mjd"])
        base = [("obj_ids", ",".join(str(i) for i in objs.objid))]
    elif name:
        base = [("name", _wis_name(name)), ("name_like", "1")]
    else:
        raise ValueError("give name or ra and dec")
    recs = _wis_pages("/search/spectra", base, limit, max_pages, refresh, dry_run, "yes" if public_only else "all")
    if recs is None:
        return None
    t = pd.DataFrame(recs).reindex(columns=list(_SPEC_COLS)).rename(columns=_SPEC_COLS)
    for c in ("spec_id", "objid", "redshift", "jd", "wave_min", "wave_max"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["public"] = t["public"].astype(str) == "1"
    t.insert(3, "mjd", t.pop("jd") - 2400000.5)
    for c in ("asciifile", "fitsfile"):
        t[c] = t[c].where(~t[c].astype(str).isin(["", "None", "nan"]), None)
    return t.sort_values(["name", "mjd"]).reset_index(drop=True)


def wiserep_download(spectra, max_files=20, refresh=False):
    """Download PUBLIC spectra (rows of wiserep_spectra) and read them with snspec.read_spectrum.
    -> list of (row dict, table or None, note).  Rows not public are refused, not fetched.  Files come in WISeREP's
    zip (asked with public=yes, ascii first, FITS where no ascii exists), cached, and unpacked under plain names."""
    from . import snspec
    rows = spectra.to_dict("records") if isinstance(spectra, pd.DataFrame) else list(spectra)
    out, todo = [], []
    for r in rows:
        if not r.get("public"):
            out.append((r, None, "not public: not downloaded"))
        elif not (r.get("asciifile") or r.get("fitsfile")):
            out.append((r, None, "no file listed"))
        else:
            todo.append(r)
    if len(todo) > max_files:
        warnings.warn(f"{len(todo)} public spectra; only the first {max_files} are fetched (raise max_files)")
        out += [(r, None, "over max_files: not fetched") for r in todo[max_files:]]
        todo = todo[:max_files]
    folder = query.cache_dir() / "www.wiserep.org" / "files"
    folder.mkdir(parents=True, exist_ok=True)
    for kind in ("ascii", "fits"):
        group = [r for r in todo if (r.get("asciifile") if kind == "ascii" else (r.get("fitsfile") and not r.get("asciifile")))]
        for i in range(0, len(group), 50):
            part = group[i:i + 50]
            q = [("spec_ids", ",".join(str(int(r["spec_id"])) for r in part)), ("public", "yes"), ("page", "0"), ("num_page", "50"),
                 ("format", "json"), ("files_type", kind)]
            b = query.fetch(WISEREP_URL + "/search/spectra", q, lambda x: "" if x[:2] == b"PK" or x[:1] == b"[" else "not a zip reply",
                            timeout=180, refresh=refresh, suffix="zip")
            names = {}
            if b[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(b)) as z:
                    for m in z.infolist():
                        base = re.sub(r"[^A-Za-z0-9_.+-]", "_", Path(m.filename).name).lstrip(".")
                        if m.is_dir() or not base or base.lower().endswith(".json") or m.file_size > 50_000_000:
                            continue
                        dest = folder / base
                        if not dest.exists():
                            _write_bytes(dest, z.read(m))
                        names[Path(m.filename).name] = dest
            for r in part:
                f = names.get(str(r.get("asciifile" if kind == "ascii" else "fitsfile")))
                if f is None:
                    out.append((r, None, "not in WISeREP's public download"))
                    continue
                try:
                    out.append((r, snspec.read_spectrum(f), str(f)))
                except (ValueError, OSError, IndexError) as e:
                    out.append((r, None, f"{f.name}: {type(e).__name__}: {e}"))
    return out

"""Offline tests of services against a local fake server (127.0.0.1 only).  Every target, token, account, reply and
spectrum here is SYNTHETIC; nothing reaches ATLAS, IPAC, TNS or WISeREP.  Run: python -m pytest -q tests/test_services.py"""
import contextlib, io, json, os, re, sys, tempfile, threading, time, unittest, urllib.parse, zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import query, services as S

TOKEN = "SYNTHETICatlasToken0123456789abcdef"            # fake credentials: must never show up anywhere
EMAIL, UPASS, HUSER, HPASS = "synthetic.user@example.org", "SYNTHuserpass77", "synthhttpuser", "SYNTHhttppass99"
TNSKEY, TNSID, TNSTYPE, TNSNAME = "SYNTHETICtnsKey5555", "123456", "bot", "SYNTHbotname"
SECRETS = (TOKEN, EMAIL, UPASS, HPASS, TNSKEY, TNSNAME, urllib.parse.quote(EMAIL, safe=""))
FP_TEXT = ("###MJD m dm uJy duJy F err chi/N RA Dec x y maj min phi apfit mag5sig PA_DEG Sky Obs\n"
           "58400.10 18.50 0.05 140 7 o 0 1.1 10.0 10.0 500 500 2.1 2.0 0 -0.4 19.5 0.1 20.1 SYNTHETIC\n"
           "58402.10 18.40 0.05 150 7 c 0 1.0 10.0 10.0 500 500 2.1 2.0 0 -0.4 19.5 0.1 20.1 SYNTHETIC\n")
LC_TEXT = "# SYNTHETIC ZTF forced photometry\n# Requested input R.A. = 10.0 degrees\nsindex, field, ccdid, qid, filter, jd, forcediffimflux\n0 1 1 1 ZTF_g 2459000.5 10.0\n"


class TServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class Fake:
    """State of the fake services."""
    def __init__(self):
        self.lock = threading.Lock(); self.requests = []; self.auth = []
        self.tasks, self.next_id, self.tick, self.cap, self.throttle, self.modes = {}, 1000, 0, 500, 0, {}       # ATLAS
        self.jobs, self.reqid, self.zmode, self.ingest_after = [], 5000000, "ok", 1                              # IPAC
        self.tns_hits = 0


def handler(F, foreign=False):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, code, obj=None, raw=None, headers=None, ctype="application/json"):
            body = raw if raw is not None else json.dumps(obj).encode() if obj is not None else b""
            self.send_response(code)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def form(self):
            n = int(self.headers.get("Content-Length") or 0)
            return {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(n).decode()).items()}

        def do_GET(self):
            self.route()

        def do_POST(self):
            self.route()

        def do_DELETE(self):
            self.route()

        def route(self):
            u = urllib.parse.urlsplit(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            with F.lock:
                F.requests.append((foreign, self.command, u.path, self.headers.get("Authorization"), self.headers.get("User-Agent")))
            if foreign:
                return self.send(200, raw=FP_TEXT.encode(), ctype="text/plain")
            if u.path.startswith("/forcedphot"):
                return self.atlas(u, q)
            if u.path.startswith(("/cgi-bin", "/ztf/ops")):
                return self.ipac(u, q)
            if u.path.startswith(("/api", "/system")):
                return self.tns(u)
            if u.path.startswith("/search"):
                return self.wiserep(u, q)
            self.send(404, {"detail": "no route"})

        # ---------------------------------------------------------- ATLAS
        def atlas(self, u, q):
            if u.path.startswith("/forcedphot/static/results/"):
                tid = int(re.search(r"(\d+)\.txt", u.path).group(1)); mode = F.tasks[tid]["mode"]
                if mode == "expired":
                    return self.send(404, {"detail": "gone"})
                if mode == "html":
                    return self.send(200, raw=b"<html>busy</html>", ctype="text/html")
                if mode == "redirect_foreign":
                    return self.send(302, headers={"Location": f"http://127.0.0.1:{F.foreign_port}/r/{tid}.txt"})
                return self.send(200, raw=FP_TEXT.encode(), ctype="text/plain")
            if self.headers.get("Authorization") != "Token " + TOKEN:
                return self.send(401, {"detail": "Invalid token."})
            with F.lock:
                if self.command == "POST" and u.path == "/forcedphot/queue/":
                    form = self.form()
                    if F.throttle > 0:
                        F.throttle -= 1
                        return self.send(429, {"detail": "Request was throttled."}, headers={"Retry-After": "1"})
                    if sum(not t["finished"] and not t["deleted"] for t in F.tasks.values()) + 1 > F.cap:
                        return self.send(400, {"non_field_errors": ["ERROR: You have too many queued tasks (n queued + 1 requested > cap)."]})
                    tag = form["comment"].split()[-1]; mode = F.modes.get(tag, "ok")
                    if mode == "bad_request":
                        return self.send(400, {"dec": ["Ensure this value is less than or equal to 90."]})
                    if mode == "post500_not_created":
                        F.modes[tag] = "ok"
                        return self.send(500, raw=b"Server Error", ctype="text/plain")
                    tid = F.next_id; F.next_id += 1
                    F.tasks[tid] = dict(id=tid, form=form, tag=tag, mode=mode, created=F.tick, finished=False, deleted=False)
                    if mode == "post500_created":
                        F.tasks[tid]["mode"] = F.modes[tag] = "ok"
                        return self.send(500, raw=b"Server Error", ctype="text/plain")
                    return self.send(201, self.task(tid))
                if self.command == "GET" and u.path == "/forcedphot/queuepositions.json":
                    F.tick += 1
                    for t in F.tasks.values():
                        if t["mode"] not in ("slow", "running") and not t["finished"] and F.tick >= t["created"] + 1:
                            t["finished"] = True
                    unf = [t for t in sorted(F.tasks.values(), key=lambda x: x["id"]) if not t["finished"] and not t["deleted"]]
                    return self.send(200, {"queuepositions": {str(t["id"]): i for i, t in enumerate(unf)}})
                if self.command == "GET" and u.path == "/forcedphot/queue/":
                    live = [t for t in sorted(F.tasks.values(), key=lambda x: x["id"]) if not t["deleted"]]
                    cur = int(q.get("cursor", 0)); page = live[cur:cur + 3]
                    nxt = f"http://127.0.0.1:{F.port}/forcedphot/queue/?format=json&cursor={cur + 3}" if cur + 3 < len(live) else None
                    return self.send(200, {"next": nxt, "results": [self.task(t["id"]) for t in page]})
                m = re.fullmatch(r"/forcedphot/queue/(\d+)/", u.path)
                if m and int(m.group(1)) in F.tasks and not F.tasks[int(m.group(1))]["deleted"]:
                    tid = int(m.group(1))
                    if self.command == "DELETE":
                        F.tasks[tid]["deleted"] = True
                        return self.send(204)
                    return self.send(200, self.task(tid))
                return self.send(404, {"detail": "Not found."})

        def task(self, tid):
            t = F.tasks[tid]; fin = t["finished"]
            d = dict(id=tid, url=f"http://127.0.0.1:{F.port}/forcedphot/queue/{tid}/", comment=t["form"]["comment"], starttimestamp="2026-01-01T00:00:00Z" if fin or t["mode"] == "running" else None,
                     finishtimestamp="2026-01-01T00:01:00Z" if fin else None, error_msg="SYNTHETIC failure" if fin and t["mode"] == "server_error" else None)
            if fin and t["mode"] != "server_error":
                d["result_url"] = f"/forcedphot/static/results/job{tid}.txt"
            return d

        # ---------------------------------------------------------- IPAC
        def ipac(self, u, q):
            import base64
            F.auth.append(self.headers.get("Authorization"))
            if self.headers.get("Authorization") != "Basic " + base64.b64encode(f"{HUSER}:{HPASS}".encode()).decode():
                return self.send(401, raw=b"Unauthorized", ctype="text/plain")
            if u.path == "/cgi-bin/batchfp.py/submit":
                f = self.form()
                if (f.get("email"), f.get("userpass")) != (EMAIL, UPASS):
                    return self.send(200, raw=b"Error: invalid email or userpass", ctype="text/plain")
                if F.zmode == "refuse":
                    return self.send(456, raw=b"start date not allowed", ctype="text/plain")
                if F.zmode == "err500":
                    F.zmode = "ok"
                    return self.send(500, raw=b"Server Error", ctype="text/plain")
                ra, dec = json.loads(f["ra"]), json.loads(f["dec"])
                if F.zmode == "err500_created":                # the jobs exist, but the answer is an error
                    F.zmode = "ok"
                    with F.lock:
                        for r, d in zip(ra, dec):
                            F.reqid += 1
                            F.jobs.append(dict(reqid=F.reqid, ra=r, dec=d, js=float(f["jdstart"]), je=float(f["jdend"]), age=0, nofile=False))
                    return self.send(500, raw=b"Server Error", ctype="text/plain")
                with F.lock:
                    for r, d in zip(ra, dec):
                        F.reqid += 1
                        F.jobs.append(dict(reqid=F.reqid, ra=r, dec=d, js=float(f["jdstart"]), je=float(f["jdend"]), age=0, nofile=abs(d - 1.5) < 1e-6))
                if F.zmode == "drop":                 # the jobs exist, but no answer comes back
                    F.zmode = "ok"
                    self.close_connection = True
                    self.wfile.flush()
                    self.connection.shutdown(2)
                    return
                return self.send(200, raw=(f"Got: jdstart={f['jdstart']} jdend={f['jdend']} email={f['email']} userpass={f['userpass']} "
                                           f"nra={len(f['ra'])} ndec={len(f['dec'])}").encode(), ctype="text/plain")
            if u.path == "/cgi-bin/getBatchForcedPhotometryRequests.cgi":
                if (q.get("email"), q.get("userpass")) != (EMAIL, UPASS):
                    return self.send(200, raw=b"Error: bad user", ctype="text/html")
                with F.lock:
                    for j in F.jobs:
                        j["age"] += 1
                    seen = [j for j in F.jobs if j["age"] > F.ingest_after]       # queued jobs are not listed
                if not seen:
                    return self.send(400, raw=b"*** Zero records returned (sql = SYNTHETIC); quitting...", ctype="text/html")
                rows = "".join(self.zrow(j, j["age"] > F.ingest_after + 1) for j in seen)
                page = (f"<html><body><h1>Status</h1>{len(seen)} records returned for email = [{EMAIL}]:<table border><tr><th> reqId </th><th>ra </th><th>dec </th>"
                        "<th> startJD </th><th> endJD </th><th> created </th><th> started </th><th> ended </th><th> machine </th><th> exitcode </th><th> lightcurve </th></tr>"
                        + rows + "</table></body></html>")
                return self.send(200, raw=page.encode(), ctype="text/html")
            if u.path.endswith("_lc.txt"):
                return self.send(200, raw=LC_TEXT.encode(), ctype="text/plain")
            return self.send(404, raw=b"no", ctype="text/plain")

        @staticmethod
        def zrow(j, ended):
            lc = f"/ztf/ops/forcedphot/lc/batchfp/x/batchfp_req{j['reqid']:010d}_lc.txt" if ended and not j["nofile"] else ""
            code = ("63" if j["nofile"] else "0") if ended else ""
            return (f"<tr><td> {j['reqid']} </td><td>{j['ra']:.7f} </td><td>{j['dec']:.7f} </td><td> {j['js']:.6f} </td><td> {j['je']:.6f} </td>"
                    f"<td> 2026-01-01 </td><td> 2026-01-01 </td><td> {'2026-01-02' if ended else ''} </td><td> 1 </td><td> {code} </td><td> {lc} </td></tr>")

        # ---------------------------------------------------------- TNS
        def tns(self, u):
            ua, f = self.headers.get("User-Agent", ""), self.form()
            marker = json.loads(ua[len("tns_marker"):]) if ua.startswith("tns_marker") else {}
            if marker != {"tns_id": int(TNSID), "type": TNSTYPE, "name": TNSNAME} or f.get("api_key") != TNSKEY:
                return self.send(403, {"id_code": 403, "id_message": "Forbidden"})
            F.tns_hits += 1
            rl = {"x-rate-limit-limit": "90", "x-rate-limit-remaining": "80", "x-rate-limit-reset": "30"}
            if u.path.startswith("/system/files/tns_public_objects/"):
                csv = '"2026-12-17 00:00:00"\n"objid","name_prefix","name","ra","declination","type","discoverydate","internal_names"\n' \
                      '"1","SN","2011fe","210.774","54.274","SN Ia","2011-08-24 00:00:00","PTF11kly"\n' \
                      '"2","SN","2019xyz","10.0","1.0","SN Ia-91bg-like","2019-05-01 10:00:00","ZTF19aaaaaaa"\n' \
                      '"3","AT","2026abc","11.0","2.0","","2026-12-10 10:00:00",""\n'
                b = io.BytesIO()
                with zipfile.ZipFile(b, "w") as z:
                    z.writestr("tns_public_objects.csv", csv)
                return self.send(200, raw=b.getvalue(), headers=rl, ctype="application/zip")
            data = json.loads(f.get("data", "{}"))
            if u.path == "/api/get/object":
                if data.get("objname") != "2011fe":
                    return self.send(400, {"id_code": 400, "id_message": "Bad request"})
                spec = [dict(obsdate="2011-08-25 00:00:00", jd="2455798.5", public="1", end_prop_period="None", instrument={"id": 1, "name": "SYNTH-spec"},
                             telescope={"id": 1, "name": "SYNTH"}, source_group={"id": 0, "name": "None"}, asciifile=f"http://127.0.0.1:{F.port}/system/files/x.txt", fitsfile="None")]
                return self.send(200, {"id_code": 200, "id_message": "OK", "data": {"objname": "2011fe", "name_prefix": "SN", "object_type": {"name": "SN Ia"}, "spectra": spec}}, headers=rl)
            if u.path == "/api/get/search":
                hit = [{"objname": "2011fe", "prefix": "SN", "objid": 5733}] if data.get("objname") == "2011fe" or data.get("ra", "").startswith("210.77") else []
                return self.send(200, {"id_code": 200, "id_message": "OK", "data": hit}, headers=rl)
            return self.send(404, {"id_code": 404})

        # ---------------------------------------------------------- WISeREP
        def wiserep(self, u, q):
            obj = dict(iauname="2011fe", iauname_prefix="SN", internal_names="PTF11kly", id=1631, ra="14:03:05.810", dec="+54:16:25.40", ra_deg=210.774208,
                       dec_deg=54.273722, type="SN Ia", redshift=0.000804, spectra_count=2)
            if u.path == "/search":
                hit = q.get("name") == "2011fe" or q.get("ra", "").startswith("210.77")
                return self.send(200, [obj] if hit else [], ctype="text/csv")
            if u.path == "/search/spectra":
                specs = [dict(id="5209", objid="1631", iauname_w_prefix="SN 2011fe", obsdate="2011-08-24 00:00:00", jd="2455797.5", inst="SYNTHSPEC", tel_nick="SYN",
                              lambdamin="3900", lambdamax="9400", public="1", asciifile="SN2011fe_SYNTHETIC.ascii", fitsfile="", obj_type_name="SN Ia", redshift="0.000804"),
                         dict(id="5210", objid="1631", iauname_w_prefix="SN 2011fe", obsdate="2011-09-24 00:00:00", jd="2455828.5", inst="SYNTHSPEC", tel_nick="SYN",
                              lambdamin="3900", lambdamax="9400", public="0", asciifile="SN2011fe_PRIVATE.ascii", fitsfile="", obj_type_name="SN Ia", redshift="0.000804")]
                if "spec_ids" in q:
                    specs = [s for s in specs if s["id"] in q["spec_ids"].split(",")]
                if q.get("public") == "yes":
                    specs = [s for s in specs if s["public"] == "1"]
                b = io.BytesIO()
                with zipfile.ZipFile(b, "w") as z:
                    z.writestr("wiserep_spectra.json", json.dumps(specs))
                    if "files_type" in q:
                        for s in specs:
                            w = np.linspace(3900, 9400, 400)
                            z.writestr(s["asciifile"], "\n".join(f"{x:.2f} {1e-15 * (1 + 0.1 * np.sin(x / 300)):.6e}" for x in w))
                        z.writestr("../evil.sh", "echo SYNTHETIC")
                return self.send(200, raw=b.getvalue(), ctype="application/zip")
            return self.send(404, raw=b"[]")
    return H


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.F = F = Fake()
        cls.srv = TServer(("127.0.0.1", 0), handler(F)); F.port = cls.srv.server_address[1]
        cls.fsrv = TServer(("127.0.0.1", 0), handler(F, foreign=True)); F.foreign_port = cls.fsrv.server_address[1]
        for s in (cls.srv, cls.fsrv):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{F.port}"
        query.MIN_GAP[f"127.0.0.1:{F.port}"] = 0.0

    @classmethod
    def tearDownClass(cls):
        for s in (cls.srv, cls.fsrv):
            s.shutdown(); s.server_close()

    def setUp(self):
        F = self.F
        with F.lock:
            F.requests.clear(); F.auth.clear(); F.tasks.clear(); F.modes.clear(); F.jobs.clear()
            F.tick, F.cap, F.throttle, F.zmode = 0, 500, 0, "ok"
        self.tmp = tempfile.TemporaryDirectory(); self.work = Path(self.tmp.name)
        self.sleeps = []
        self.out = io.StringIO()

    def tearDown(self):
        self.tmp.cleanup()

    def no_secret_anywhere(self, *extra):
        texts = [self.out.getvalue(), *extra]
        for p in self.work.rglob("*"):
            if p.is_file():
                texts.append(p.read_bytes().decode("utf-8", "replace"))
        for t in texts:
            for s in SECRETS:
                self.assertNotIn(s, t)


class Atlas(Base):
    N = 6

    def targets(self, n=None):
        n = n or self.N    # SYNTHETIC positions and windows
        return pd.DataFrame(dict(tag=[f"t{i:04d}" for i in range(n)], ra=10.0 + np.arange(n), dec=np.linspace(-20, 20, n), mjd_min=58300.0, mjd_max=58500.0))

    def client(self, **kw):
        kw.setdefault("submit_gap", 0); kw.setdefault("read_gap", 0)
        return S.AtlasForced(self.work, base=self.url + "/forcedphot", sleep=self.sleeps.append, **kw)

    def ledger(self):
        return S.Ledger(self.work).load()

    def server_tags(self):
        return sorted(t["tag"] for t in self.F.tasks.values() if not t["deleted"])

    def test_full_cycle_resume_and_cleanup(self):
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            a = self.client()
            self.assertEqual(a.submit(self.targets(), max_submit=4)["submitted"], 4)
            self.assertEqual(a.submit(self.targets())["submitted"], 2)           # a second call sends only the rest
            self.assertEqual(a.submit(self.targets()).get("submitted", 0), 0)
            self.assertEqual(len(self.F.tasks), self.N)
            self.assertEqual(self.client().run(self.targets(), cycle_s=0, max_hours=1), "finished")
        s = self.client().status(self.targets())
        self.assertEqual((s["collected"], s["finished"], s["raw_files"]), (self.N, True, self.N))
        self.assertEqual(self.server_tags(), [])                                  # every task deleted on the server
        t = __import__("sncandler.lightcurves", fromlist=["x"]).read_atlas_forced(str(self.client().results()["t0000"]), good_only=False)
        self.assertEqual(len(t), 2)
        self.no_secret_anywhere()

    def test_throttle_and_queue_caps(self):
        self.F.throttle, self.F.cap = 2, 3
        self.F.modes.update({f"t{i:04d}": "slow" for i in range(self.N)})        # tasks that never finish
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            c = self.client(max_queued=100).submit(self.targets())
        self.assertEqual((c["submitted"], c["server_queue_cap"]), (3, 1))
        self.assertGreaterEqual(sum(s >= 2 for s in self.sleeps), 2)              # waited Retry-After + 1
        self.assertFalse(any(r["state"] == "rejected" for r in self.ledger().values()))
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            self.assertEqual(self.client(max_queued=2).submit(self.targets()).get("submitted", 0), 0)    # client cap: 3 open >= 2

    def test_rejected_not_retried_and_uncertain_post_settled(self):
        self.F.modes.update(t0001="bad_request", t0002="post500_created", t0004="post500_not_created")
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            for _ in range(4):
                self.client().submit(self.targets())
        led = self.ledger()
        self.assertEqual(led["t0001"]["state"], "rejected")
        self.assertTrue(all(r["state"] == "queued" for g, r in led.items() if g != "t0001"))
        tags = [t["tag"] for t in self.F.tasks.values()]
        self.assertEqual(sorted(tags), sorted(set(tags)))                          # nothing queued twice
        self.assertEqual(len(tags), self.N - 1)

    def test_lost_ledger_rebuilt_without_duplicates(self):
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            self.client().submit(self.targets(), max_submit=4)
            for p in (self.work / "ledger").glob("*.json"):
                p.unlink()
            c = self.client().submit(self.targets())
        self.assertEqual((c["adopted"], c["submitted"]), (4, 2))
        self.assertEqual(len(self.F.tasks), self.N)

    def test_token_rules(self):
        with mock.patch.dict(os.environ, {"ATLAS_FP_TOKEN": ""}), contextlib.redirect_stdout(self.out):
            self.assertRaises(S.NoSecret, self.client().submit, self.targets())
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN="not a token!"), contextlib.redirect_stdout(self.out):
            with self.assertRaises(S.NoSecret) as e:
                self.client().submit(self.targets())
            self.assertNotIn("not a token", str(e.exception))
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN="SYNTHETICwrongToken00000000"), contextlib.redirect_stdout(self.out):
            self.assertRaises(S.Refused, self.client().submit, self.targets())
        self.assertEqual(self.F.tasks, {})
        self.assertEqual(self.ledger(), {})
        f = self.work / "secrets"
        f.write_text(f"machine 127.0.0.1:{self.F.port} login me password {TOKEN}\n"); f.chmod(0o600)
        with mock.patch.dict(os.environ, {"ATLAS_FP_TOKEN": ""}), contextlib.redirect_stdout(self.out):
            self.assertEqual(self.client(secrets_file=f).submit(self.targets(2))["submitted"], 2)       # netrc entry
        f.unlink()
        self.no_secret_anywhere()

    def test_dry_run_sends_nothing(self):
        with mock.patch.dict(os.environ, {"ATLAS_FP_TOKEN": ""}), contextlib.redirect_stdout(self.out):
            c = S.AtlasForced(self.work / "new", base=self.url + "/forcedphot", dry_run=True).submit(self.targets(), max_submit=3)
        self.assertEqual(c["would_submit"], 3)
        self.assertEqual(self.F.requests, [])
        self.assertFalse((self.work / "new").exists())
        self.assertEqual(self.out.getvalue().count("DRY-RUN POST"), 3)
        self.assertIn("comment=sncandler+t0000", self.out.getvalue())
        self.assertIn("<redacted>", self.out.getvalue())

    def test_failures_redirect_and_lock(self):
        self.F.modes.update(t0001="server_error", t0002="expired", t0003="html", t0004="redirect_foreign")
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            a = self.client()
            a.submit(self.targets())
            for _ in range(7):
                a.collect()
            led = self.ledger()
            self.assertEqual({g: r["state"] for g, r in led.items()},
                             dict(t0000="collected", t0001="failed", t0002="failed", t0003="failed", t0004="collected", t0005="collected"))
            self.assertTrue(all(r["deleted"] for r in led.values()))
            foreign = [r for r in self.F.requests if r[0]]
            self.assertTrue(foreign and all(r[3] is None for r in foreign))         # no token to another host after a redirect
            with a.led.lock():
                self.assertRaises(S.Busy, self.client().collect)
        self.no_secret_anywhere()


class Ztf(Base):
    def targets(self, n=5, dec0=0.0):
        now_jd = time.time() / 86400 + 2440587.5   # SYNTHETIC positions; dec 1.5 gets no light curve (exit code 63)
        return pd.DataFrame(dict(tag=[f"z{i:03d}" for i in range(n)], ra=20.0 + np.arange(n) * 0.01, dec=dec0 + 0.5 * np.arange(n), jdstart=2459000.5, jdend=now_jd - 10))

    def client(self, **kw):
        kw.setdefault("per_post", 2); kw.setdefault("min_poll_s", 0); kw.setdefault("retry_gap_s", 0)
        return S.ZtfForced(self.work, host=self.url, sleep=self.sleeps.append, **kw)

    def env(self):
        return mock.patch.dict(os.environ, ZTF_FPS_EMAIL=EMAIL, ZTF_FPS_USERPASS=UPASS, ZTF_FPS_AUTH_USER=HUSER, ZTF_FPS_AUTH_PASS=HPASS)

    def test_plan_rules(self):
        t = self.targets()
        t = pd.concat([t, pd.DataFrame(dict(tag=["early", "twin", "late"], ra=[50.0, 20.0001, 60.0], dec=[5.0, 0.0, 5.0], jdstart=[2458000.5, 2459000.5, 2459000.5],
                                            jdend=[2459000.5, 2459500.5, time.time() / 86400 + 2440587.5 + 30]))])
        z = self.client()
        p = z.plan(t)
        self.assertEqual(p["positions"], 5)
        self.assertEqual(p["new_batches"], ["b0001", "b0002", "b0003"])         # 2 + 2 + 1 at per_post 2
        self.assertEqual(sorted(p["refused"].tag), ["early", "late", "twin"])
        self.assertEqual(len(z.plan(self.targets())["new_batches"]), 0)       # tags already planned
        again = self.targets().assign(tag=lambda d: "new_" + d.tag)
        self.assertEqual(set(z.plan(again)["refused"].reason.str[:15]), {"already planned"})     # same positions, new tags
        led = z.led.load()
        self.assertTrue(all(len({(b["jdstart"], b["jdend"])}) == 1 and b["n"] <= 2 for b in led.values()))

    def test_run_downloads_everything(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets())
            self.assertIn("waiting", z.submit())                                # no fresh status page yet: nothing sent
            self.assertEqual(z.run(max_posts=3, cycle_s=0, max_hours=1), "finished")
            s = z.status()
        self.assertEqual((s["submitted"], s["on_disk"], s["no_file"], s["outstanding"]), (5, 4, 1, 0))
        self.assertEqual(sum(1 for r in self.F.requests if r[1] == "POST"), 3)
        self.assertEqual(len(list((self.work / "raw").glob("batchfp_req*_lc.txt"))), 4)
        ra, dec, lc = __import__("sncandler.lightcurves", fromlist=["x"]).read_ztf_forced(str(next((self.work / "raw").glob("*.txt"))))
        self.assertEqual(len(lc), 1)
        self.no_secret_anywhere()

    def test_unanswered_post_is_never_resent(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(2))
            z.poll()
            self.F.zmode = "drop"
            self.assertEqual(z.submit(), {"ambiguous": 1})
            for _ in range(3):
                z.poll(); z.submit()
            self.assertEqual(len(self.F.jobs), 2)                               # sent once only
            self.assertEqual(z.led.load()["b0001"]["state"], "complete")         # seen on the page, then followed to the end
            self.assertEqual(z.status()["on_disk"], 2)
        self.assertRaises(ValueError, z.retry, "b0001")

    def test_refusal_holds_and_5xx_retries_once(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(4))
            z.poll()
            self.F.zmode = "err500"
            self.assertEqual(z.submit(), {"retry_wait": 1})
            z.poll()
            self.assertEqual(z.submit(), {"accepted": 1})                       # retried: the page did not show it
            self.F.zmode = "refuse"
            z.poll()
            self.assertEqual(z.submit(), {"refused": 1})
            self.assertIn("held", z.submit())
            self.assertTrue(z.status()["hold"])
        self.assertEqual(len(self.F.jobs), 2)

    def test_seen_on_page_settles_or_holds(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(4))
            z.poll()
            self.F.zmode = "err500_created"
            self.assertEqual(z.submit(), {"retry_wait": 1})
            z.poll(); z.poll()
            self.assertEqual(z.led.load()["b0001"]["state"], "accepted")       # the page shows it: never re-sent
            with self.F.lock:                                                    # SYNTHETIC: b0002's positions appear from elsewhere
                for r, d in zip(*[z.led.load()["b0002"][c] for c in ("ra", "dec")]):
                    self.F.reqid += 1
                    self.F.jobs.append(dict(reqid=self.F.reqid, ra=r, dec=d, js=2459000.5, je=z.led.load()["b0002"]["jdend"], age=5, nofile=False))
            z.poll()
            self.assertEqual(z.submit(), {"already_on_page": 1})
            self.assertIn("already on the account", z.status()["hold"])
        self.assertEqual(sum(1 for r in self.F.requests if r[1] == "POST"), 1)

    def test_account_limit_and_dry_run(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(account_max=3)
            z.plan(self.targets(4))
            z.poll()
            self.assertEqual(z.submit(max_posts=2), {"accepted": 1, "account_full": 1})
        with mock.patch.dict(os.environ, {"ZTF_FPS_EMAIL": "", "ZTF_FPS_USERPASS": ""}), contextlib.redirect_stdout(self.out):
            n = len(self.F.requests)
            d = S.ZtfForced(self.work / "dry", host=self.url, dry_run=True)
            d.plan(self.targets(3, dec0=30.0))
            self.assertEqual(d.submit(max_posts=5), {"dry_run": 1})
            self.assertEqual(len(self.F.requests), n)
            self.assertFalse((self.work / "dry").exists())
        self.assertIn("DRY-RUN POST", self.out.getvalue())
        self.assertIn("ra=%5B20.0", self.out.getvalue())
        self.no_secret_anywhere()

    def test_status_page_parser(self):
        html = ("<table border><tr><th> reqId </th><th>ra </th><th>dec </th><th> startJD </th><th> endJD </th><th> ended </th><th> exitcode </th><th> lightcurve </th></tr>"
                "<tr><td> 7 </td><td>1.5 </td><td>-2.25 </td><td> 2459000.5 </td><td> 2459100.5 </td><td> 2026-01-01 </td><td> 0 </td>"
                "<td> /ztf/ops/forcedphot/lc/batchfp/a/b/batchfp_req0000000007_lc.txt </td></tr>"
                "<tr><td> 8 </td><td>2.5 </td><td>3.25 </td><td> 2459000.5 </td><td> 2459100.5 </td><td> </td><td> </td><td> </td></tr></table>")   # SYNTHETIC
        r = S.parse_zfps_status(html)
        self.assertEqual([(x["reqid"], x["ra"], x["dec"], bool(x["lc"])) for x in r], [("7", 1.5, -2.25, True), ("8", 2.5, 3.25, False)])
        self.assertEqual([S._row_done(x) for x in r], [True, False])


class Tns(Base):
    def env(self):
        return mock.patch.dict(os.environ, TNS_API_KEY=TNSKEY, TNS_TNS_ID=TNSID, TNS_MARKER_TYPE=TNSTYPE, TNS_MARKER_NAME=TNSNAME, SNCANDLER_CACHE=str(self.work / "cache"))

    def test_object_search_spectra_table(self):
        from sncandler import dossier
        with self.env(), mock.patch.object(dossier, "TNS", self.url), mock.patch.object(dossier, "_tns_wait", lambda: None), \
                mock.patch.object(S, "TNS_URL", self.url), contextlib.redirect_stdout(self.out):
            o = S.tns_object("SN 2011fe")
            self.assertEqual(o["object_type"]["name"], "SN Ia")
            self.assertIsNone(S.tns_object("2099zzz"))                             # TNS does not know it: None, not an error
            self.assertEqual(list(S.tns_search(ra=210.774208, dec=54.273722).objname), ["2011fe"])
            self.assertEqual(len(S.tns_search(name="2099zzz")), 0)
            sp = S.tns_spectra("2011fe")
            self.assertEqual((len(sp), bool(sp.public[0]), round(sp.mjd[0], 1)), (1, True, 55798.0))
            t = S.tns_table()
            self.assertEqual((len(t), t.attrs["stamp"]), (3, "2026-12-17 00:00:00"))
            self.assertEqual(list(S.tns_select(t, families={"91bg"}).name), ["2019xyz"])
            self.assertEqual(list(S.tns_select(t, date_from="2026-12-01").name), ["2026abc"])
            hits = self.F.tns_hits
            S.tns_object("2011fe"); S.tns_table()                                 # both cached: no new request
            self.assertEqual(self.F.tns_hits, hits)
            S.tns_object("2011fe", dry_run=True)
        self.assertIn("api_key=<", self.out.getvalue())
        cache = "".join(p.read_bytes().decode("utf-8", "replace") for p in (self.work / "cache").rglob("*") if p.is_file() and p.suffix != ".zip")
        self.no_secret_anywhere(cache)

    def test_refused_marker_raises(self):
        from sncandler import dossier
        with self.env(), mock.patch.dict(os.environ, TNS_MARKER_NAME="SYNTHwrong"), mock.patch.object(dossier, "TNS", self.url), \
                mock.patch.object(dossier, "_tns_wait", lambda: None), mock.patch.object(S, "TNS_URL", self.url):
            with self.assertRaises(query.SourceDown) as e:
                S.tns_object("2011fe")
            self.assertNotIn(TNSKEY, str(e.exception))
            self.assertRaises(S.Refused, S.tns_table)
        with mock.patch.dict(os.environ, {k: "" for k in S.TNS_VARS}):
            self.assertRaises(query.SourceDown, S.tns_object, "2011fe", refresh=True)


class Wiserep(Base):
    def test_search_list_download(self):
        with mock.patch.dict(os.environ, SNCANDLER_CACHE=str(self.work / "cache")), mock.patch.object(S, "WISEREP_URL", self.url), contextlib.redirect_stdout(self.out):
            o = S.wiserep_objects("SN 2011fe")
            self.assertEqual((len(o), o.name[0], round(o.ra[0], 3)), (1, "SN 2011fe", 210.774))
            self.assertEqual(len(S.wiserep_objects("2099zzz")), 0)
            self.assertEqual(list(S.wiserep_spectra(ra=210.774208, dec=54.273722).public), [True])
            sp = S.wiserep_spectra(ra=210.774208, dec=54.273722, public_only=False)
            self.assertEqual(list(sp.public), [True, False])
            self.assertEqual(list(sp.instrument), ["SYNTHSPEC"] * 2)
            got = S.wiserep_download(sp)
            self.assertEqual([g[0]["spec_id"] for g in got if g[1] is not None], [5209])
            self.assertTrue(any("not public" in g[2] for g in got))
            self.assertGreater(len(got[-1][1] if got[-1][1] is not None else got[0][1]), 300)
            files = [p.name for p in (self.work / "cache").rglob("*") if p.is_file()]
            self.assertFalse(any("evil" in f and ".." in f for f in files))
            self.assertFalse((self.work / "evil.sh").exists())
            self.assertIsNone(S.wiserep_spectra("SN 2011fe", dry_run=True))
        self.assertIn("DRY-RUN GET", self.out.getvalue())


class Layer(unittest.TestCase):
    def test_secrets_file_and_redaction(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s"
            f.write_text("# SYNTHETIC\nexport MY_SYNTH_KEY='abcd1234SYNTH'\nmachine example.org login someone password pw9876SYNTH\n"); f.chmod(0o600)
            with mock.patch.dict(os.environ, {"MY_SYNTH_KEY": ""}):
                self.assertEqual(S.secret("MY_SYNTH_KEY", file=f), "abcd1234SYNTH")
                self.assertEqual(S.secret("NOPE", "example.org.password", file=f), "pw9876SYNTH")
                self.assertRaises(S.NoSecret, S.secret, "NOPE", file=f)
        self.assertEqual(S.redact("x=abcd1234SYNTH&userpass=hello&q=1"), "x=<redacted>&userpass=<redacted>&q=1")

    def test_post_never_retried_on_network_error(self):
        sleeps = []
        c = S.Client("http://127.0.0.1:9", sleep=sleeps.append, retries=2)      # port 9: nothing listens
        r = c.request("POST", "http://127.0.0.1:9/x", data={"a": 1})
        self.assertEqual((r.kind, c.count["POST"]), ("connect_error", 1))
        r = c.request("GET", "http://127.0.0.1:9/x")
        self.assertEqual(c.count["GET"], 3)

    def test_post_cut_off_half_way_is_not_retried(self):
        class Cut(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):                                        # promises 100 bytes, sends 5
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200); self.send_header("Content-Length", "100"); self.end_headers(); self.wfile.write(b"hello")
        srv = TServer(("127.0.0.1", 0), Cut)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            u = f"http://127.0.0.1:{srv.server_port}"
            c = S.Client(u, sleep=lambda s: None, retries=2)
            r = c.request("POST", u + "/x", data={"a": 1})
            self.assertEqual((r.kind, c.count["POST"]), ("no_response", 1))
        finally:
            srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()

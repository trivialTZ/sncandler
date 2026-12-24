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
        self.bare, self.listing_down = False, 0          # ATLAS: a task list without positions; how many listings answer 500
        self.maintenance = False                         # IPAC: HTTP 200 with a page that holds no job table
        self.wis = {}                                    # WISeREP: fields that replace those of the public spectrum; its file text under "text"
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
                return self.atlas_text(int(Path(u.path).stem))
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
        def atlas_text(self, tid):
            form = F.tasks[tid]["form"]
            text = FP_TEXT.replace("10.0 10.0", "{ra} {dec}".format(**form))
            start = float(form["mjd_min"])
            text = text.replace("58400.10", f"{start+100.1:.2f}").replace("58402.10", f"{start+102.1:.2f}")
            return self.send(200, raw=text.encode(), ctype="text/plain")

        def atlas(self, u, q):
            if u.path.startswith("/forcedphot/static/results/"):
                tid = int(re.search(r"(\d+)\.txt", u.path).group(1)); mode = F.tasks[tid]["mode"]
                if mode == "expired":
                    return self.send(404, {"detail": "gone"})
                if mode == "html":
                    return self.send(200, raw=b"<html>busy</html>", ctype="text/html")
                if mode == "redirect_foreign":
                    return self.send(302, headers={"Location": f"http://127.0.0.1:{F.foreign_port}/r/{tid}.txt"})
                if mode == "wrong_result":
                    return self.send(200, raw=FP_TEXT.encode(), ctype="text/plain")
                return self.atlas_text(tid)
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
                    if F.listing_down > 0:
                        F.listing_down -= 1
                        return self.send(500, raw=b"Server Error", ctype="text/plain")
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
            if not F.bare:                            # as the server's task serializer has them (source read 2026-12-23)
                d.update({k: float(t["form"][k]) for k in ("ra", "dec", "mjd_min", "mjd_max")}, use_reduced=t["form"]["use_reduced"] == "true", mpc_name=None, request_type="FP")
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
                if F.maintenance:
                    return self.send(200, raw=b"<html><body><h1>Database temporarily unavailable</h1></body></html>", ctype="text/html")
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
                              lambdamin="3900", lambdamax="9400", public="1", asciifile="SN2011fe_SYNTHETIC.ascii", fitsfile="", obj_type_name="SN Ia", redshift="0.000804",
                              wl_medium_name="Air", wl_unit_name="Angstrom", units_name="Other") | {k: v for k, v in F.wis.items() if k != "text"},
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
                            z.writestr(s["asciifile"], F.wis.get("text") or "\n".join(f"{x:.2f} {1e-15 * (1 + 0.1 * np.sin(x / 300)):.6e}" for x in w))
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
            F.bare, F.listing_down, F.maintenance, F.wis = False, 0, False, {}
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


class Stopped(BaseException):
    """The process ends here."""


@contextlib.contextmanager
def stop_at(k):
    """End the process before (odd k) or after (even k) the k-th request or ledger write, counted together."""
    n = [0]
    def wrap(f):
        def g(*a, **kw):
            n[0] += 1
            if n[0] == k: raise Stopped
            r = f(*a, **kw); n[0] += 1
            if n[0] == k: raise Stopped
            return r
        return g
    with mock.patch.object(S.Client, "request", wrap(S.Client.request)), mock.patch.object(S.Ledger, "_write", wrap(S.Ledger._write)), \
            mock.patch.object(S.Ledger, "drop", wrap(S.Ledger.drop)), mock.patch.object(S, "_write_bytes", wrap(S._write_bytes)):
        yield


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

    def test_uncertain_post_needs_its_original_prefix(self):
        t = self.targets(1)
        self.F.modes["t0000"] = "post500_created"
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            self.assertEqual(self.client().submit(t)["submit_uncertain"], 1)
            self.assertRaisesRegex(ValueError, "prefix", self.client(prefix="another").submit, t)
            self.assertEqual(self.client().submit(t)["adopted"], 1)
            self.assertEqual(len(self.F.tasks), 1)

    def test_incomplete_task_listing_does_not_clear_an_uncertain_post(self):
        t = self.targets(1)
        self.F.modes["t0000"] = "post500_created"
        a = self.client()
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            self.assertEqual(a.submit(t)["submit_uncertain"], 1)
            with mock.patch.object(a, "_get", return_value=(200, {"results": [dict(comment="sncandler t0000")]})):
                self.assertIn("listing_failed", a.submit(t))
            self.assertEqual(a.submit(t)["adopted"], 1)
            self.assertEqual(len(self.F.tasks), 1)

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

    # ---------------------------------------------------- no request lost, none sent twice, none taken over for another position
    def run_quiet(self, a, t, **kw):
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            return a.run(t, cycle_s=0, **{"max_hours": 0.005, **kw})

    def other(self, name):
        return S.AtlasForced(self.work / name, base=self.url + "/forcedphot", sleep=self.sleeps.append, submit_gap=0, read_gap=0)

    def test_same_tag_for_another_position_is_not_taken_over(self):
        t = self.targets(2); moved = t.assign(ra=200.0, mjd_min=59000.0, mjd_max=60000.0); one, two = self.other("one"), self.other("two")
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            one.submit(t); c = two.submit(moved)
        self.assertEqual((c.get("adopted", 0), c["same_tag_other_request"], c["submitted"]), (0, 2, 2))
        self.assertEqual((self.run_quiet(two, moved), self.run_quiet(one, t)), ("finished", "finished"))
        read = __import__("sncandler.lightcurves", fromlist=["x"]).read_atlas_forced
        for a, ra in ((two, 200.0), (one, 10.0)):
            self.assertIn(f" {ra:.7f} ", a.results()["t0000"].read_text()); self.assertEqual(len(read(str(a.results()["t0000"]), good_only=False)), 2)
        self.assertEqual((one.status()["lost"], len(self.F.tasks)), (0, 4))

    def test_task_list_without_positions_stops_the_adoption(self):
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            self.other("one").submit(self.targets(1)); self.F.bare = True
            self.assertRaisesRegex(query.SourceDown, "position", self.other("two").submit, self.targets(1))
        self.assertEqual(len(self.F.tasks), 1)

    def test_a_wrong_task_in_the_ledger_is_neither_stored_nor_deleted(self):
        t = self.targets(1); one, two = self.other("one"), self.other("two")
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            one.submit(t); r = one.led.load()["t0000"]; r["payload"] = dict(r["payload"], ra="200.0000000"); two.led.put("t0000", r)    # as an earlier version adopted it
            two.collect(); two.collect()
        self.assertEqual((two.led.load()["t0000"]["state"], two.results(), len(list(two.raw.glob("*")))), ("failed", {}, 0)); self.assertEqual(self.server_tags(), ["t0000"])

    def test_another_projects_task_taken_over_by_an_earlier_version_is_not_deleted(self):
        for how in ("cancel", "collect"):                                       # queued: cancel() finds it; its light curve stored but the task not yet deleted: collect() tries again
            self.tearDown(); self.setUp(); self.F.modes["t0000"] = "slow" if how == "cancel" else "ok"
            t = self.targets(1); one, two = self.other("one"), self.other("two")
            with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
                one.submit(t); r = one.led.load()["t0000"]; r.update(payload=dict(r["payload"], ra="200.0000000"), adopted_utc=S._utc())
                if how == "collect": r["state"] = "collected"; (two.raw / "t0000.txt").write_text(FP_TEXT)
                two.led.put("t0000", r); getattr(two, how)()
            self.assertEqual((two.led.load()["t0000"]["state"], self.server_tags()), ("failed", ["t0000"]), how)

    def test_changed_window_or_position_is_refused(self):
        a, t = self.client(), self.targets(2); self.assertEqual(self.run_quiet(a, t), "finished"); n = len(self.F.tasks)
        for new in (t.assign(mjd_max=60000.0), t.assign(dec=t.dec + [0.0, 0.001])):
            s = a.status(new); self.assertFalse(s["finished"]); self.assertGreater(s["request_differs"], 0)
            self.assertRaisesRegex(ValueError, "another position or window", self.run_quiet, a, new)
            with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out): self.assertRaises(ValueError, a.submit, new)
        self.assertEqual((self.run_quiet(a, t.assign(ra=t.ra + 1e-9)), len(self.F.tasks)), ("finished", n))

    def test_a_stop_after_the_delete_keeps_the_result(self):
        a, t = self.client(), self.targets(1); real = S.Client.request
        def stop(c, method, url, **kw):                                       # the server deletes the task, then the process dies
            r = real(c, method, url, **kw)
            if method == "DELETE": raise KeyboardInterrupt
            return r
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            a.submit(t)
            with mock.patch.object(S.Client, "request", stop): self.assertRaises(KeyboardInterrupt, a.collect)
            r = a.led.load()["t0000"]; self.assertEqual(r["state"], "collected")
            a.led.put("t0000", {k: v for k, v in dict(r, state="queued").items() if k != "deleted"})        # the ledger an earlier version left behind
        self.assertEqual(self.run_quiet(a, t), "finished"); self.assertEqual((a.status()["collected"], a.status()["lost"], list(a.results())), (1, 0, ["t0000"]))

    def test_wrong_result_neither_collected_nor_deleted(self):
        self.F.modes["t0000"] = "wrong_result"
        a = self.client()
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            a.submit(self.targets(1))
            self.assertRaisesRegex(query.SourceDown, "position or window", a.collect)
            self.assertEqual(self.server_tags(), ["t0000"])
            self.assertEqual(a.results(), {})
            self.F.tasks[a.led.load()["t0000"]["id"]]["mode"] = "ok"
            self.assertEqual(a.collect()["collected"], 1)

    def test_recovery_cannot_reattach_a_stale_file_of_another_position(self):
        a = self.client()
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            a.submit(self.targets(1))
            self.F.tasks[a.led.load()["t0000"]["id"]]["deleted"] = True
            (a.raw / "t0000.txt").write_text(FP_TEXT)
            a.collect()
            self.assertEqual(a.status()["lost"], 1)
            self.assertEqual(a.results(), {})

    def test_unverified_old_adoption_cannot_delete_a_foreign_task(self):
        one, two = self.other("one"), self.other("two")
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            one.submit(self.targets(1))
            r = one.led.load()["t0000"]
            r.update(payload=dict(r["payload"], ra="200.0000000"), adopted_utc=S._utc(), state="failed")
            two.led.put("t0000", r)
            two.collect()
            self.assertEqual(self.server_tags(), ["t0000"])
            self.assertNotIn("id", two.led.load()["t0000"])

    def test_no_submission_before_the_task_list_has_answered(self):
        self.F.modes.update({f"t{i:04d}": "slow" for i in range(3)}); t = self.targets(3); a = self.client()
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out):
            a.submit(t)
            for p in (self.work / "ledger").glob("*.json"): p.unlink()
            self.F.listing_down = 1; c = a.submit(t)
        self.assertEqual((c, len(self.F.tasks)), ({"listing_failed": 1}, 3))
        for x in self.F.tasks.values(): x["mode"] = "ok"
        self.F.listing_down = 2; self.assertEqual((self.run_quiet(a, t, max_hours=1), len(self.F.tasks), a.status()["collected"]), ("finished", 3, 3))

    def test_ended_without_a_result_is_said_and_can_be_retried(self):
        self.F.modes["t0001"] = "server_error"; a, t = self.client(), self.targets(2)
        with self.assertWarnsRegex(UserWarning, "1 .*without a light curve"): self.assertEqual(self.run_quiet(a, t), "finished")
        self.assertRaises(ValueError, a.retry, "t0000"); self.assertRaises(ValueError, a.retry, "nope")      # collected; unknown
        self.F.modes.clear(); a.retry("t0001"); self.assertFalse(a.status(t)["finished"]); self.assertEqual(self.run_quiet(a, t), "finished"); self.assertEqual(sorted(a.results()), ["t0000", "t0001"])

    def test_a_file_of_another_request_from_an_earlier_version(self):
        t = self.targets(2); self.assertEqual(self.run_quiet(self.client(), t), "finished"); a = self.client()
        r = a.led.load()["t0000"]; a.led.put("t0000", dict(r, adopted_utc=S._utc(), payload=dict(r["payload"], ra="200.0000000")))            # an earlier version adopted by the tag alone
        with self.assertWarnsRegex(UserWarning, "t0000"): self.assertEqual(list(a.results()), ["t0001"])
        self.assertEqual((a.status()["failed"], a.status()["collected"]), (1, 1)); new = t.assign(ra=[200.0, t.ra[1]])
        with self.assertWarnsRegex(UserWarning, "without a light curve"): self.assertEqual(self.run_quiet(a, new), "finished")
        a.retry("t0000"); self.assertEqual(self.run_quiet(a, new), "finished"); self.assertIn(" 200.0000000 ", a.results()["t0000"].read_text())
        r = a.led.load()["t0001"]                                              # SYNTHETIC: the right task taken over, and one whose epochs (58400.1, 58402.1) lie outside the window
        for q, other in ((r["payload"], False), (dict(r["payload"], mjd_min="59000.00000", mjd_max="60000.00000"), True)):
            self.assertEqual(a._other_file(dict(r, adopted_utc=S._utc(), payload=q)), other)

    def test_a_file_that_is_gone_can_be_asked_for_again(self):
        a, t = self.client(), self.targets(1); self.run_quiet(a, t); (a.raw / "t0000.txt").unlink()
        with self.assertWarnsRegex(UserWarning, "t0000"):
            self.assertEqual(a.results(), {})
        a.retry("t0000"); self.assertEqual(self.run_quiet(a, t), "finished"); self.assertTrue(a.results()["t0000"].exists())

    def test_invalid_target_never_sent(self):
        for row in (dict(tag=None), dict(tag=np.nan), dict(mjd_max=np.inf)):
            with self.subTest(row=row):
                self.assertRaises(ValueError, self.client(dry_run=True).submit, self.targets(1).assign(**row))

    def test_a_stop_at_every_request_and_write(self):
        t, k, dead = self.targets(1), 0, True
        while dead:
            k += 1; self.tearDown(); self.setUp()
            with stop_at(k): dead = not self.finishes(t)
            self.assertEqual(self.run_quiet(self.client(), t), "finished", k)
            self.assertEqual((len(self.F.tasks), self.server_tags(), list(self.client().results())), (1, [], ["t0000"]), k)        # one task, collected, deleted
        self.assertGreater(k, 15)

    def finishes(self, t):
        try: return self.run_quiet(self.client(), t) == "finished"
        except Stopped: return False

    def test_cancel_dry_run_writes_nothing(self):
        with mock.patch.dict(os.environ, ATLAS_FP_TOKEN=TOKEN), contextlib.redirect_stdout(self.out): self.client().submit(self.targets(2))
        before = {p: p.read_bytes() for p in self.work.rglob("*") if p.is_file()}; n = len(self.F.requests)
        with contextlib.redirect_stdout(self.out): self.assertEqual(self.client(dry_run=True).cancel(), {"would_cancel": 2})
        with contextlib.redirect_stdout(self.out): self.assertRaises(ValueError, self.client(dry_run=True).retry, "t0000")
        self.assertEqual(self.out.getvalue().count("DRY-RUN DELETE"), 2); self.assertEqual(({p: p.read_bytes() for p in self.work.rglob("*") if p.is_file()}, len(self.F.requests)), (before, n))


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

    def test_rejected_window_does_not_block_a_valid_target_at_the_same_place(self):
        t = self.targets(1)
        with contextlib.redirect_stdout(self.out):
            p = self.client().plan(pd.concat([t.assign(tag="early", jdstart=2458000.5), t]))
        self.assertEqual(list(p["refused"].tag), ["early"])
        self.assertEqual(p["positions"], 1)

    def test_new_foreign_job_blocks_the_position_even_for_another_window(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(1))
            self.F.jobs.append(dict(reqid=123456, ra=20.0, dec=0.0, js=2459002.5, je=2459101.0, age=2, nofile=False))
            z.poll()
            self.assertEqual(z.submit(), {"already_on_page": 1})
            self.assertEqual(len(self.F.jobs), 1)
            self.assertTrue(z.status()["hold"])

    def test_only_a_real_and_present_status_page_can_clear_submission(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(1))
            html = b"<table><tr><th>ra</th><th>dec</th></tr></table>"
            with mock.patch.object(S.Client, "request", return_value=S.Reply(200, html, {}, "ok")):
                self.assertIn("poll_failed", z.poll())
            z.poll()
            z.page.write_bytes(html)
            self.assertIn("waiting", z.submit())
            z.page.unlink()
            self.assertIn("waiting", z.submit())
            self.assertFalse(self.F.jobs)

    def test_missing_raw_file_is_downloaded_again_without_a_second_post(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(1))
            z.run(cycle_s=0, max_hours=0.01)
            path = next(z.raw.glob("*.txt"))
            path.unlink()
            self.assertFalse(z.status()["finished"])
            self.assertEqual(z.status()["on_disk"], 0)
            self.assertEqual(z.run(cycle_s=0, max_hours=0.01), "finished")
            self.assertTrue(path.is_file())
            self.assertEqual(len(self.F.jobs), 1)

    def test_matched_request_cannot_change_to_a_newer_job(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(1))
            z.poll(); z.submit()
            for _ in range(3):
                z.poll(download=False)
            b = z.led.load()["b0001"]
            self.assertEqual(b["state"], "accepted")
            self.F.jobs.append(dict(self.F.jobs[0], reqid=self.F.reqid + 1))
            z.poll()
            p = z.led.load()["b0001"]["pos"]["z000"]
            self.assertEqual(p["reqid"], str(self.F.reqid))
            self.assertIn(str(self.F.reqid), p["file"])
            self.assertTrue(z.status()["finished"])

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

    def test_refused_batches_hold_and_go_out_after_clear_hold(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(4))
            z.poll()
            self.F.zmode = "refuse"
            self.assertEqual(z.submit(), {"refused": 1})
            self.assertIn("held", z.submit())
            self.assertTrue(z.status()["hold"])
            self.assertIn("start date not allowed", (self.work / "log.txt").read_text())
            self.assertFalse(z.status()["finished"])
            self.assertEqual(z.plan(self.targets(4).assign(tag=list("abcd")))["positions"], 0)     # they still wait to be sent
            self.F.zmode = "ok"
            self.assertEqual(z.clear_hold(), ["b0001"])
            self.assertEqual(z.run(max_posts=3, cycle_s=0, max_hours=1), "finished")
        self.assertEqual((len(self.F.jobs), z.status()["submitted"]), (4, 4))

    def answers(self, reply):
        """Every POST gets this Reply and does not reach the fake service."""
        real = S.Client.request
        return mock.patch.object(S.Client, "request", lambda c, method, url, **kw: reply if method == "POST" else real(c, method, url, **kw))

    def test_no_connection_is_retried_then_held_never_dropped(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(); z.plan(self.targets(2)); z.poll()
            with self.answers(S.Reply(None, b"URLError", {}, "connect_error")):
                self.assertEqual([z.submit() for _ in range(3)], [{"retry_wait": 1}, {"retry_wait": 1}, {"failed": 1}])
            self.assertIn("held", z.submit()); z.clear_hold()
            self.assertEqual(z.run(cycle_s=0, max_hours=1), "finished")
        self.assertEqual((len(self.F.jobs), z.status()["on_disk"]), (2, 2))

    def test_a_foreign_job_does_not_stand_for_a_batch_that_was_never_sent(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            for how, reply in (("refused", S.Reply(456, b"no", {}, "http_error")), ("retry_wait", S.Reply(None, b"URLError", {}, "connect_error"))):
                z = S.ZtfForced(self.work / how, host=self.url, sleep=self.sleeps.append, per_post=2, min_poll_s=0, retry_gap_s=0); z.plan(self.targets(2)); z.poll()
                with self.answers(reply): z.submit()
                z.clear_hold(); b = z.led.load()["b0001"]; self.F.reqid += 1                          # SYNTHETIC: one of the two positions is asked for from elsewhere
                self.F.jobs[:] = [dict(reqid=self.F.reqid, ra=b["ra"][0], dec=b["dec"][0], js=b["jdstart"], je=b["jdend"], age=5, nofile=False)]
                z.poll(); self.assertEqual(z.submit(), {"already_on_page": 1}, how); self.assertIn("already on the account", z.status()["hold"]); self.assertEqual(z.status()["submitted"], 0)

    def test_5xx_is_unclear_and_never_sent_again_by_itself(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(); z.plan(self.targets(2)); z.poll()
            self.F.zmode, self.F.ingest_after = "err500_created", 4                               # the jobs exist, but stay queued: the page does not list them yet
            try:
                self.assertEqual(z.submit(), {"ambiguous": 1})
                self.assertEqual(z.plan(self.targets(2).assign(tag=["again0", "again1"]))["positions"], 0)
                for _ in range(8): z.poll(); z.submit()
            finally: self.F.ingest_after = 1
            self.assertEqual((len(self.F.jobs), z.status()["on_disk"], z.status()["finished"]), (2, 2, True))

    def test_a_page_without_the_job_table_is_a_failed_poll(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(); z.plan(self.targets(2)); self.F.maintenance = True
            self.assertIn("poll_failed", z.poll()); self.assertIn("waiting", z.submit()); self.assertFalse(z.page.exists())
            self.assertTrue(any("status query failed" in w for w in z.status()["warnings"]))
        self.assertEqual(self.F.jobs, [])

    def test_killed_during_the_post_becomes_unclear_and_is_warned_about(self):
        def killed(c, method, url, **kw): raise KeyboardInterrupt
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(); z.plan(self.targets(2)); z.poll()
            with mock.patch.object(S.Client, "request", killed): self.assertRaises(KeyboardInterrupt, z.submit)
            for days in (8, 113):
                b = z.led.load()["b0001"]; b["attempts"][-1]["utc"] = S._utc(time.time() - days * 86400); b.pop("submitted_utc", None); z.led.put("b0001", dict(b, state="posting"))
                self.assertTrue(z.status()["warnings"]); self.assertIn("unclear", z.run(cycle_s=0, max_hours=0.002)); self.assertEqual(z.led.load()["b0001"]["state"], "ambiguous")
            z.retry("b0001", confirm=True); self.assertEqual(z.run(cycle_s=0, max_hours=1), "finished")
            self.assertRaises(ValueError, z.retry, "b0001", confirm=True)                         # taken in and complete: never sent again
        self.assertEqual(len(self.F.jobs), 2)

    def test_an_answer_without_the_echo_is_unclear(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(); z.plan(self.targets(2)); z.poll()
            with self.answers(S.Reply(200, b"Your account is suspended", {}, "ok")): self.assertEqual(z.submit(), {"check": 1})
            z.clear_hold(); s = z.status()
            self.assertEqual((s["unclear"], s["finished"]), (2, False)); self.assertIn("suspended", " ".join(s["warnings"])); self.assertIn("suspended", (self.work / "log.txt").read_text())
            self.assertRaises(ValueError, z.discard, "b0001"); z.discard("b0001", confirm=True)
            self.assertEqual((z.status()["finished"], z.plan(self.targets(2))["positions"]), (True, 2))     # given up: tags and positions are free again

    def test_ledger_of_an_earlier_version(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(); z.plan(self.targets(4)); z.poll(); led = z.led.load(); old = dict(utc=S._utc(), outcome="x")
            z.led.put("b0001", dict(led["b0001"], state="refused", attempts=[dict(old, http=456)])); z.led.put("b0002", dict(led["b0002"], state="failed", attempts=[dict(old, http=500)] * 3))
            self.assertFalse(z.status()["finished"]); z.poll(); self.assertEqual({k: b["state"] for k, b in z.led.load().items()}, dict(b0001="refused", b0002="ambiguous"))
            z.discard("b0002", confirm=True); self.assertIn("clear_hold", z.run(cycle_s=0, max_hours=0.002))   # nothing left to do, but two positions were never sent

    def test_a_stop_at_every_request_and_write(self):
        k, dead = 0, True
        with self.env(), contextlib.redirect_stdout(self.out):
            while dead:
                k += 1; self.tearDown(); self.setUp(); self.client().plan(self.targets(1))
                try:
                    with stop_at(k): dead = self.client().run(cycle_s=0, max_hours=1) != "finished"
                except Stopped: pass
                z = self.client()
                for _ in range(5):
                    if not z.status()["finished"]: z.poll(); z.submit()
                sent = [r for r in self.F.requests if r[1] == "POST"]
                self.assertLessEqual(len(sent), 1, k); self.assertEqual(z.status()["finished"], len(self.F.jobs) == 1, k)        # never sent twice, and never 'finished' without having been sent
        self.assertGreater(k, 15)

    def test_a_batch_that_never_came_has_a_way_out(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(per_post=3); z.plan(self.targets(3)); z.run(cycle_s=0, max_hours=1); b = z.led.load()["b0001"]; del b["complete_utc"]
            b["pos"].pop("z002"); self.F.jobs.clear()                            # SYNTHETIC: one of three never came
            for days, end in ((20, "max_hours"), (31, "overdue")):
                b.update(state="accepted", submitted_utc=S._utc(time.time() - days * 86400)); z.led.put("b0001", b); self.assertIn(end, z.run(cycle_s=0, max_hours=0.0001))
                self.assertRaises(ValueError, z.retry, "b0001", confirm=True); self.assertRaises(ValueError, z.discard, "b0001")
                if days < 30: self.assertRaises(ValueError, z.discard, "b0001", confirm=True)
            z.discard("b0001", confirm=True); s = z.status(); self.assertEqual((s["on_disk"], s["finished"], z.led.load()["b0001"]["given_up"]), (2, True, ["z002"]))
            p = z.plan(self.targets(3)); self.assertEqual((p["positions"], sorted(p["refused"].tag)), (1, ["z000", "z001"]))                  # only the missing one goes out again
            self.assertEqual((z.run(cycle_s=0, max_hours=1), z.status()["on_disk"], len(self.F.jobs)), ("finished", 3, 1))

    def test_sent_within_90_days_is_known_without_the_time_of_sending(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client(); z.plan(self.targets(2)); z.run(cycle_s=0, max_hours=1); b = z.led.load()["b0001"]; b.pop("submitted_utc"); z.led.put("b0001", b); z.page.unlink()      # as an earlier version left it
            self.assertEqual(z.plan(self.targets(2).assign(tag=["n0", "n1"]))["positions"], 0)

    def test_every_change_of_the_ledger_takes_the_lock(self):
        z = self.client(); z.plan(self.targets(2))
        with z.led.lock():
            for f in (lambda: self.client().plan(self.targets(2, 40.0)), self.client().clear_hold, lambda: self.client().retry("b0001", confirm=True), lambda: self.client().discard("b0001")):
                self.assertRaises(S.Busy, f)

    def test_the_latest_request_is_the_larger_number(self):
        rows = [dict(ra=1.0, dec=1.0, startjd=1.0, endjd=2.0, reqid=r) for r in ("9999999", "10000000")]          # SYNTHETIC
        self.assertEqual(S.match_rows(rows, [1.0], [1.0], 1.0, 2.0), [1])

    def test_seen_on_page_settles_or_holds(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            z = self.client()
            z.plan(self.targets(4))
            z.poll()
            self.F.zmode = "err500_created"
            self.assertEqual(z.submit(), {"ambiguous": 1})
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

    def test_nothing_and_no_type_yet_are_asked_again_after_a_day(self):
        from sncandler import dossier
        hits, new = [], dict(objname="2026zzz", prefix="SN", objid=1)
        class H(BaseHTTPRequestHandler):                                       # SYNTHETIC TNS: the object appears, then gets its type
            obj, hit = {"objname": "2026zzz", "object_type": {"name": None}}, []
            def log_message(self, *a): pass
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"])); hits.append(self.path)
                b = json.dumps({"id_code": 200, "data": H.hit if self.path.endswith("search") else H.obj}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        srv = TServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
        def older():
            for p in (self.work / "cache").rglob("*.json"): os.utime(p, (time.time() - 90000,) * 2)
        try:
            with self.env(), mock.patch.object(dossier, "TNS", f"http://127.0.0.1:{srv.server_port}"), mock.patch.object(dossier, "_tns_wait", lambda: None):
                t = S.tns_search(ra=10.0, dec=1.0); self.assertEqual((len(t), t.attrs["asked_utc"][:4]), (0, S._utc()[:4])); S.tns_object("2026zzz")
                H.hit, H.obj = [new], {"objname": "2026zzz", "object_type": {"name": "SN Ia"}}
                self.assertEqual((len(S.tns_search(ra=10.0, dec=1.0)), len(hits)), (0, 2))                      # the same day: from the cache
                older(); self.assertEqual((len(S.tns_search(ra=10.0, dec=1.0)), S.tns_object("2026zzz")["object_type"]["name"], len(hits)), (1, "SN Ia", 4))
                older(); S.tns_search(ra=10.0, dec=1.0); S.tns_object("2026zzz"); self.assertEqual(len(hits), 4)    # an answer with content stays
                H.hit, H.obj = [], {"objname": "2026yyy", "object_type": None}; S.tns_search(ra=20.0, dec=1.0); S.tns_object("2026yyy"); older()
                with mock.patch.object(dossier, "TNS", "http://127.0.0.1:9"):                                  # nobody listens: an old 'nothing' is no answer, an old record is one with a date
                    self.assertRaises(query.SourceDown, S.tns_search, ra=20.0, dec=1.0)
                    with self.assertWarnsRegex(UserWarning, "TNS"): self.assertEqual(S.tns_object("2026yyy")["objname"], "2026yyy")
        finally: srv.shutdown(); srv.server_close()

    def test_proprietary_until_the_end_of_that_day_in_utc(self):
        rec = {"spectra": [dict(public="1", end_prop_period="2026-12-24", jd="2461000.5")]}      # SYNTHETIC
        was = os.environ.get("TZ")
        try:
            for tz in ("America/Los_Angeles", "UTC", "Asia/Tokyo"):
                os.environ["TZ"] = tz; time.tzset()
                for now, public in ((1798070400 + 86399, False), (1798070400 + 86400, True)):          # 2026-12-24 00:00 UTC plus a day
                    with mock.patch.object(S, "tns_object", lambda *a, **k: rec), mock.patch("time.time", lambda now=now: now): self.assertEqual(bool(S.tns_spectra("x").public[0]), public, tz)
        finally:
            os.environ.pop("TZ") if was is None else os.environ.update(TZ=was); time.tzset()

    def test_spectrum_flags_missing_files_and_dates(self):
        rec = {"spectra": [
            dict(public="0", jd="None", asciifile=" None ", fitsfile="a.fits"),
            dict(public=True, jd="2461000.5", end_prop_period="None", asciifile="", fitsfile="b.fits"),
            dict(public="1", end_prop_period="bad date"),
        ]}
        with mock.patch.object(S, "tns_object", return_value=rec):
            t = S.tns_spectra("SYNTHETIC")
        self.assertEqual(t.public.tolist(), [False, True, False])
        self.assertTrue(t.asciifile.isna().all())
        self.assertEqual(t.fitsfile.iloc[1], "b.fits")
        self.assertTrue(np.isnan(t.mjd.iloc[0]))
        self.assertEqual(t.mjd.iloc[1], 61000)

    def test_full_utc_day_uses_mixed_iso_precision(self):
        t = pd.DataFrame(dict(discoverydate=["2026-01-01 12:00:00", "2026-01-01T23:59:59.900Z",
                                             "2026-01-02", "2026-01-02T00:10:00+01:00", ""],
                              type=["SN Ia-91bg-like"] * 5))
        args = dict(date_from="2026-01-01", date_to="2026-01-01")
        self.assertEqual(list(S.tns_select(t, **args).index), [0, 1, 3])
        self.assertEqual(list(S.tns_select(t, types="SN Ia-91bg-like", families="91bg", **args).index), [0, 1, 3])
        self.assertEqual(list(S.tns_select(t, date_to="2026-01-01T12:00:00Z").index), [0])

    def test_bad_table_reply_never_replaces_a_good_table(self):
        with self.env(), mock.patch.object(S, "TNS_URL", self.url), mock.patch.object(S, "_tns_next", [0.0]):
            saved = Path(S.tns_table().attrs["file"])
            good = saved.read_bytes()
            with mock.patch("time.sleep"), mock.patch.object(query, "read_body", return_value=b"PK\x03\x04cut off"):
                self.assertRaises(query.SourceDown, S.tns_table, refresh=True)
            self.assertEqual(saved.read_bytes(), good)
            self.assertEqual(len(S.tns_table()), 3)

    def test_table_dry_run_writes_nothing(self):
        with self.env(), contextlib.redirect_stdout(self.out):
            S.tns_table("20261201", dry_run=True)
        self.assertFalse((self.work / "cache").exists())


class Wiserep(Base):
    def one(self, refresh=False):
        with mock.patch.dict(os.environ, SNCANDLER_CACHE=str(self.work / "cache")), mock.patch.object(S, "WISEREP_URL", self.url):
            return S.wiserep_download(S.wiserep_spectra("SN 2011fe", refresh=refresh), refresh=refresh)[0]

    def test_medium_and_unit_are_handed_over(self):
        self.F.wis = dict(wl_medium_name="Vacuum"); r, t, _ = self.one()
        self.assertEqual((r["medium"], r["wave_unit"], t.attrs["medium"], t.attrs["medium_evidence"]), ("Vacuum", "Angstrom", "vacuum", "WISeREP label")); self.assertAlmostEqual(t.wave_obs.iloc[0], 3900.0)
        um = "\n".join(f"{x:.4f} 1.0" for x in np.linspace(0.6, 13.8, 300))                          # SYNTHETIC mid-infrared spectrum in micron and mJy
        self.F.wis = dict(wl_medium_name="Vacuum", wl_unit_name="Micrometre", units_name="mJy", lambdamin="0.6", lambdamax="13.8", text=um)
        r, t, _ = self.one(True); np.testing.assert_allclose([t.wave_obs.min(), t.wave_obs.max()], [6000.0, 138000.0]); self.assertEqual((t.attrs["wave_unit"], t.attrs["flux_unit"]), ("Angstrom", "mJy")); self.assertIn("F_nu", " ".join(t.attrs["notes"]))
        self.F.wis = dict(wl_unit_name="Nanometre", lambdamin="390", lambdamax="940", text="# wavelengths in vacuum\n" + "\n".join(f"{x:.3f} 1.0" for x in np.linspace(390, 940, 300)))
        r, t, _ = self.one(True); np.testing.assert_allclose(t.wave_obs.max(), 9400.0); self.assertEqual(t.attrs["medium"], "vacuum"); self.assertIn("WISeREP", " ".join(t.attrs["notes"]))      # the file's own word wins, the label is noted

    def test_refresh_replaces_the_unpacked_file(self):
        first = self.one()[1]; self.F.wis = dict(text="\n".join(f"{x} 2.0" for x in range(4000, 4300)))
        self.assertEqual(len(self.one()[1]), len(first)); self.assertEqual(float(self.one(True)[1].flux.iloc[0]), 2.0)

    def test_reused_filename_cannot_mix_two_spectra(self):
        first, _, path1 = self.one()
        self.F.wis = dict(id="6101", text="\n".join(f"{x} 2.0" for x in range(4000, 4300)))
        second = dict(first, spec_id=6101)
        with mock.patch.dict(os.environ, SNCANDLER_CACHE=str(self.work / "cache")), mock.patch.object(S, "WISEREP_URL", self.url):
            _, t, path2 = S.wiserep_download([second])[0]
            self.assertEqual(float(t.flux.iloc[0]), 2.0)
            self.assertNotEqual(path1, path2)
            self.assertFalse(any(p.name == "evil.sh" for p in (self.work / "cache").rglob("*")))
            # Same file name even within one input list: do not assign one member of a zip to two IDs.
            both = S.wiserep_download([second, first])
            self.assertEqual(float(both[0][1].flux.iloc[0]), 2.0)
            self.assertLess(float(both[1][1].flux.iloc[0]), 1e-12)

    def test_only_explicitly_public_spectra_are_requested(self):
        private = [dict(public=v, spec_id=123, asciifile="x.dat") for v in ("0", "False", 0, False, np.nan, None, pd.NA)]
        with mock.patch.dict(os.environ, SNCANDLER_CACHE=str(self.work / "cache")), mock.patch.object(query, "fetch") as fetch:
            got = S.wiserep_download(private)
        fetch.assert_not_called()
        self.assertTrue(all(t is None and "not public" in note for _, t, note in got))

    def test_fits_unit_is_not_applied_twice_when_range_missing(self):
        from astropy.io import fits
        from sncandler import snspec
        path = self.work / "SYNTHETIC.fits"
        h = fits.PrimaryHDU(np.ones(200))
        h.header.update(CRVAL1=500.0, CDELT1=1.0, CUNIT1="nm")
        h.writeto(path)
        tab = S._wis_label(snspec.read_spectrum(path), dict(wave_unit="Nanometre", wave_max=np.nan))
        np.testing.assert_allclose(tab.wave_obs.iloc[[0, -1]], [5000.0, 6990.0])
        self.assertEqual(tab.attrs["wave_unit"], "Angstrom")

    def test_archive_error_is_not_an_empty_search(self):
        missing = io.BytesIO()
        with zipfile.ZipFile(missing, "w") as z:
            z.writestr("error.txt", "SYNTHETIC maintenance")
        with mock.patch.dict(os.environ, SNCANDLER_CACHE=str(self.work / "cache")), mock.patch.object(S, "WISEREP_URL", self.url), \
                mock.patch.object(query.time, "sleep"):
            for response in (missing.getvalue(), b"PK\x03\x04cut", b"[bad json", b'[{"error":"maintenance"}]'):
                with self.subTest(response=response[:8]), mock.patch.object(query, "_read", return_value=response):
                    query._down.pop(urllib.parse.urlsplit(self.url).netloc, None)
                    self.assertRaises(query.SourceDown, S.wiserep_spectra, name="SN 2011fe", refresh=True)
            self.assertFalse(list((self.work / "cache").rglob("*.zip")))

    def test_exact_name_and_missing_prefix(self):
        with mock.patch.object(S, "_wis_records", return_value=[dict(id=51, iauname="2011fe", ra_deg=1.5, dec_deg=0.3)]):
            self.assertEqual(list(S.wiserep_objects("SN 2011fe").name), ["2011fe"])
        rows = [dict(id=str(i), iauname_w_prefix=n, public="1", jd="2456100.5") for i, n in enumerate(("SN 2011fe", "SN 2011fea"), 1)]
        with mock.patch.object(S, "_wis_records", return_value=rows):
            self.assertEqual(list(S.wiserep_spectra("SN 2011fe").spec_id), [1])

    def test_repeated_archive_page_does_not_multiply_observations(self):
        rows = [dict(id=str(i), iauname_w_prefix="SN 2011fe", public="1", jd="2456100.5") for i in (1, 2)]
        with mock.patch.object(S, "_wis_records", return_value=rows), self.assertWarnsRegex(UserWarning, "WISeREP"):
            self.assertEqual(list(S.wiserep_spectra("SN 2011fe", limit=2).spec_id), [1, 2])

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

    def test_comments_in_a_secrets_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s"; f.chmod(0o600) if f.exists() else f.touch(0o600)
            f.write_text("machine h.org login me password NEWsynthetic   # was password OLDsynthetic\n# machine h.org login me password OLDsynthetic\nmachine i.org\n  login me\n  password #SYNTHhash\nA_KEY=abcdef77   # SYNTHETIC\nB_KEY='with # inside' # note\nC_KEY=no#comment\n")
            r = S.read_secrets(f)
        self.assertEqual([r[k] for k in ("h.org.password", "i.org.password", "A_KEY", "B_KEY", "C_KEY")], ["NEWsynthetic", "#SYNTHhash", "abcdef77", "with # inside", "no#comment"])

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

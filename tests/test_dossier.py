"""Offline tests of dossier (sncandler sn).  Every archive reply here is HAND-MADE (shaped like the real ones recorded on
2026-12-17), or SYNTHETIC; nothing is fetched.  Run: python -m pytest -q tests/test_dossier.py"""
import json, os, sys, tempfile, unittest, urllib.parse
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import dossier as D, query as Q

# HAND-MADE replies, abridged from the forms the services gave on 2026-12-17
SESAME_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Sesame><Target option="SNVA"><name>SN 2011fe</name>
<Resolver name="Sca=Simbad (CfA, via client/server)"><otype>SN*</otype><jpos>14:03:05.71 +54:16:25.2</jpos>
<errRAmas>270</errRAmas><errDEmas>230</errDEmas><z><v>0.001208</v><e>0.000005</e><q>D</q><r>2012MNRAS.426.2359M</r></z>
<spType>SNIa-norm</spType><oname>SN 2011fe</oname><alias>SN 2011fe</alias><alias>PTF 11kly</alias></Resolver>
<Resolver name="N=NED"><otype>SN</otype><jpos>14:03:05.83 +54:16:25.2</jpos><alias>SN 2011fe</alias><oname>SN 2011fe</oname></Resolver>
<Resolver name="Vl=VizieR (local)"><INFO>Zero (0) answers</INFO></Resolver></Target></Sesame>
<!--- ====Done==== -->"""
SESAME_NONE = b"""<?xml version="1.0"?><Sesame><Target><name>SN 2099zzz</name><Resolver name="Sca=Simbad"><INFO>Zero (0) answers</INFO></Resolver>
<Resolver name="N=NED"><INFO>Zero (0) answers</INFO></Resolver></Target></Sesame>"""
TNS_OBJ = {"objname": "2011fe", "name_prefix": "SN", "object_type": {"name": "SN Ia"}, "redshift": None, "radeg": 210.77421, "decdeg": 54.27372,
           "radeg_err": None, "hostname": "NGC5457, M101", "host_redshift": None, "internal_names": "ZTF99aaaaaaa", "discoverydate": "2011-08-24 00:00:00.000",
           "spectra": []}
EMPTY = {"legacysurvey": b"No catalog sources", "panstarrs": b"", "asu-tsv": b"#\n# VizieR Astronomical Server\n#\n", "SqlSearch": b"#Table1\nra,dec,z,z_err,class\n",
         "datalab": b"ra,dec,z,z_err,spectype\n", "ned.ipac": b"prefname,prefphytype,ra,dec,z,zunc,zflag,z_bibcode\n",
         "DUST": b"<refPixelValueSFD>0.0090</refPixelValueSFD><refPixelValueSandF>0.0077</refPixelValueSandF>",
         "alerce.online/ztf/v1/objects/?": None, "lightcurve": b'{"detections": [], "non_detections": []}', "probabilities": b"[]", "nph-sesame": SESAME_XML, "wiserep": b"[]"}
SERVICE = {"nph-sesame": ("name", "SIMBAD+NED (Sesame)"), "alerce": ("name", "ALeRCE"), "DUST": ("dust", "Milky Way E(B-V)"),
           "legacysurvey": ("host", "Legacy Surveys"), "panstarrs": ("host", "Pan-STARRS1"), "asu-tsv": ("host", "GLADE+"),
           "SqlSearch": ("host", "SDSS spectra"), "datalab": ("host", "DESI DR1 spectra"), "ned.ipac": ("host", "NED"), "wiserep": ("spectra", "WISeREP")}


def fake_fetch(fail=(), sesame=SESAME_XML):
    """query.fetch stand-in: answers each service with a HAND-MADE empty-but-valid reply, or raises SourceDown for `fail`."""
    def f(url, params=None, check=None, *a, **k):
        full = url + ("?" + urllib.parse.urlencode(params) if params else "")
        for key in fail:
            if key in full:
                raise Q.SourceDown(f"SIMULATED failure of {key}")
        if "nph-sesame" in full:
            return sesame
        if "alerce.online/ztf/v1/objects/" in full and "lightcurve" not in full and "probabilities" not in full:
            return json.dumps({"items": [{"oid": "ZTF99aaaaaaa", "meanra": 210.77420, "meandec": 54.27370, "sigmara": 1e-4, "sigmadec": 1e-4, "ndet": 25}]}).encode()
        for key, body in EMPTY.items():
            if key in full and body is not None:
                return body
        raise AssertionError("unexpected URL in an offline test: " + full[:120])
    return f


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"SNCANDLER_CACHE": self.tmp.name, "SNCANDLER_SFD": "", "TNS_API_KEY": "", "TNS_TNS_ID": "", "TNS_MARKER_TYPE": "",
                                                "TNS_MARKER_NAME": "", "SNCANDLER_TEMPLATES": ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()


class Names(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(D.parse_name("sn2014j")["iau"], "2014J")
        self.assertEqual(D.parse_name("2011fe")["name"], "SN 2011fe")
        self.assertEqual(D.parse_name("AT2019abc")["name"], "AT 2019abc")
        self.assertEqual(D.parse_name("2021aefx")["name"], "SN 2021aefx")
        self.assertEqual(D.parse_name("ztf18ABCDEFG")["name"], "ZTF18abcdefg")
        self.assertEqual(D.parse_name("ASASSN-14lp")["kind"], "asassn")
        self.assertEqual(D.parse_name("SN 11fe")["kind"], "ambiguous")
        self.assertEqual(D.parse_name("M101")["kind"], "other")

    def test_numbers_keep_the_error_precision(self):
        self.assertEqual(D.round_err(0.123456, 0.0123), (0.123, 0.012))
        self.assertEqual(D.fmt(10.4987, 0.113, "dex"), "10.50 ± 0.11 dex")
        self.assertIn("no error given", D.fmt(0.529944))
        self.assertEqual(D.fmt(58878.0853, None, "MJD", none_text=""), "58878.09 MJD")


class Choices(unittest.TestCase):
    def test_position_offsets_and_conflict(self):
        a, off, bad = D.choose_position([dict(src="TNS", ra=10.0, dec=0.0), dict(src="SIMBAD", ra=10.0 + 5 / 3600, dec=0.0)])
        self.assertEqual(a["src"], "TNS")
        self.assertAlmostEqual(off[0][1], 5.0, 3)
        self.assertIn("SIMBAD", bad)
        a, _, _ = D.choose_position([dict(src="TNS", ra=10.0, dec=0.0)], user=dict(ra=11.0, dec=1.0))
        self.assertEqual(a["src"], "user")

    def test_redshift_rules(self):
        sn = [dict(value=0.0012, err=5e-6, kind="?", source="SIMBAD"), dict(value=0.0010, err=None, kind="template", source="TNS redshift")]
        firm = dict(klass="firm", zspec=0.0008, zspec_err=1e-5, state="consistent", src="NED")
        z, dis = D.choose_redshift(sn, firm)
        self.assertEqual(z["value"], 0.0008)
        self.assertIn("host", z["source"])
        self.assertEqual(D.choose_redshift(sn, dict(firm, klass="fair"))[0]["source"], "SIMBAD")
        self.assertEqual(D.choose_redshift(sn, dict(firm, src="SDSS:sn_pedigree"))[0]["source"], "SIMBAD")
        z, dis = D.choose_redshift(sn, dict(firm, zspec=0.05, state="inconsistent"))
        self.assertEqual(z["source"], "SIMBAD")
        self.assertTrue(any("host spectrum" in x for x in dis))
        z, dis = D.choose_redshift([dict(value=0.03, err=None, kind="", source="A"), dict(value=0.05, err=None, kind="", source="B")])
        self.assertEqual(len(dis), 1)
        self.assertEqual(D.choose_redshift(sn, firm, user=dict(value=0.1))[0]["source"], "user")
        self.assertEqual(D.choose_redshift([], dict(firm, state="no_transient_z"))[0]["value"], 0.0008)
        self.assertEqual(D.choose_redshift(sn, dict(firm, src="GLADE"))[0]["source"], "SIMBAD")          # a compilation does not replace it
        self.assertEqual(D.choose_redshift(sn, dict(firm, src="voter_catalogue"))[0]["source"], "SIMBAD")
        self.assertIn("GLADE+", D.choose_redshift([], dict(firm, src="GLADE", state="no_transient_z"))[0]["kind"])


class Photometry(unittest.TestCase):
    def test_alert_fluxes(self):
        # HAND-MADE ALeRCE detections: one negative difference, one dubious, one low real-bogus, one unknown band
        det = [dict(mjd=59000.0 + i, fid=1 + i % 2, magpsf=18.0 + 0.1 * i, sigmapsf=0.05, isdiffpos=1, drb=0.99, candid=str(i), dubious=False) for i in range(6)]
        det += [dict(mjd=59010.0, fid=2, magpsf=19.0, sigmapsf=0.1, isdiffpos=-1, drb=0.9, candid="n", dubious=False),
                dict(mjd=59011.0, fid=2, magpsf=19.0, sigmapsf=0.1, isdiffpos=1, drb=0.9, candid="d", dubious=True),
                dict(mjd=59012.0, fid=1, magpsf=19.0, sigmapsf=0.1, isdiffpos=1, drb=0.05, candid="b", dubious=False),
                dict(mjd=59012.5, fid=1, magpsf=18.0, sigmapsf=0.1, isdiffpos=1, drb=0.0, rb=0.45, candid="old", dubious=False),
                dict(mjd=59013.0, fid=9, magpsf=19.0, sigmapsf=0.1, isdiffpos=1, drb=0.9, candid="u", dubious=False)]
        t, rep = D.alert_fluxes({"detections": det})
        twice = det + [dict(det[2], candid="again")]                     # ZTF issued a second alert for the exposure of row 2
        t2, rep2 = D.alert_fluxes({"detections": twice})
        self.assertEqual((len(t2), rep2["dropped_repeats"]), (len(t), 1))
        self.assertEqual((rep["kept"], rep["dropped_dubious"], rep["dropped_realbogus"], rep["dropped_band"]), (8, 1, 1, 1))     # drb 0 = before drb: rb used
        neg = t[t.candid == "n"].iloc[0]
        self.assertAlmostEqual(neg.flux, -10 ** (-0.4 * (19.0 - 25)), 6)
        self.assertAlmostEqual(neg.flux_err / abs(neg.flux), 0.1 * np.log(10) / 2.5, 9)

    def test_coverage_rule(self):
        mj = np.r_[-8, -4, 0, 4, 8, 15, 25, -6, 2, 10.0] + 59000
        t = pd.DataFrame(dict(mjd=mj, band=["ztfg"] * 7 + ["ztfr"] * 3, flux=100.0, flux_err=5.0, zp=25.0))
        ok, why, c = D.coverage(t, 59000.0, 0.05)
        self.assertTrue(ok, why)
        ok, why, _ = D.coverage(t[t.mjd >= 59000], 59000.0, 0.05)
        self.assertFalse(ok)
        self.assertIn("fewer than 2 before maximum", why)
        self.assertFalse(D.coverage(t, None, 0.05)[0])

    def test_read_plain_and_dr2_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "lc.csv"
            p.write_text("mjd,band,flux,flux_err,zp\n59000,ztfg,10,1,25\n")
            t, src = D.read_lc(p)
            self.assertEqual(len(t), 1)
            q = Path(d) / "x_lc.csv"
            q.write_text("# name: ZTFtest\nmjd filter flux flux_err ZP flag\n59000 ztfg 10 1 30 0\n59001 ztfr 12 1 30 64\n")     # SYNTHETIC
            t, src = D.read_lc(q)
            self.assertIn("DR2", src)
            with self.assertRaises(ValueError):
                (Path(d) / "bad.csv").write_text("a,b\n1,2\n")
                D.read_lc(Path(d) / "bad.csv")


class Services(Env):
    def test_sesame_parsing(self):
        with mock.patch.object(Q, "fetch", fake_fetch()):
            s = D.sesame("SN 2011fe")
        self.assertAlmostEqual(s["SIMBAD"]["ra"], 210.773792, 5)
        self.assertEqual(s["SIMBAD"]["z_ref"], "2012MNRAS.426.2359M")
        self.assertAlmostEqual(s["SIMBAD"]["err_arcsec"], 0.27)
        self.assertIsNone(s["VizieR"])
        self.assertIn("PTF 11kly", s["SIMBAD"]["aliases"])

    def test_a_supernova_of_another_type_is_named_as_such(self):
        for xml, said in ((SESAME_XML, False), (SESAME_XML.replace(b"SNIa-norm", b"SNII"), True)):
            d = self.run_build(sesame=xml, tns="none", name="SN 2011fe")
            self.assertEqual(any("only have a meaning for Type Ia" in n for n in d.notes), said)

    def test_a_zero_from_one_mirror_is_asked_of_the_next(self):
        zero = b'<?xml version="1.0"?><Sesame><Target><name>x</name><Resolver name="S=Simbad"><INFO>Zero (0) answers</INFO></Resolver></Target></Sesame>'
        full = fake_fetch()

        def fetch(url, *a, **k):
            return zero if url.startswith(D.SESAME[0]) else full(url, *a, **k)
        with mock.patch.object(Q, "fetch", fetch):
            self.assertAlmostEqual(D.sesame("SN 2011fe")["SIMBAD"]["ra"], 210.773792, 5)
        with mock.patch.object(Q, "fetch", lambda *a, **k: zero):
            self.assertIsNone(D.sesame("SN 2011fe")["SIMBAD"])

    def test_dots_in_a_name_stay_in_the_file_name(self):
        d = D.Dossier({"text": "x"})
        d.put("name", "galaxy J208.36123+40.283049")
        with tempfile.TemporaryDirectory() as t:
            names = [p.name for p in d.save(t, picture_too=False)]
        self.assertEqual(names, ["galaxy_J208.36123_40.283049.json", "galaxy_J208.36123_40.283049.csv"])

    def test_tns_key_never_stored(self):
        secret = "TEST-KEY-not-real-123"
        env = {"TNS_API_KEY": secret, "TNS_TNS_ID": "1", "TNS_MARKER_TYPE": "bot", "TNS_MARKER_NAME": "testbot"}
        sent = {}

        class Reply:
            headers = {"x-rate-limit-remaining": "10", "x-rate-limit-reset": "60"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, *a):
                return json.dumps({"id_code": 200, "id_message": "OK", "data": TNS_OBJ}).encode()

        def urlopen(req, timeout=None, context=None):
            sent["body"], sent["ua"] = req.data, req.headers.get("User-agent")
            return Reply()
        with mock.patch.dict(os.environ, env), mock.patch("urllib.request.urlopen", urlopen):
            o = D.tns_post("get/object", {"objname": "2011fe"})
        self.assertEqual(o["objname"], "2011fe")
        self.assertIn(secret.encode(), sent["body"])
        self.assertTrue(sent["ua"].startswith("tns_marker"))
        stored = b"".join(p.read_bytes() for p in Path(self.tmp.name).rglob("*") if p.is_file())
        self.assertNotIn(secret.encode(), stored)
        self.assertIn(b"2011fe", stored)

        def refuse(req, timeout=None, context=None):
            import urllib.error
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)
        with mock.patch.dict(os.environ, env), mock.patch("urllib.request.urlopen", refuse):
            with self.assertRaises(Q.SourceDown) as e:
                D.tns_post("get/object", {"objname": "2012xx"})
            self.assertNotIn(secret, str(e.exception))
            self.assertIn("refused", str(e.exception))

        def unknown(req, timeout=None, context=None):
            import urllib.error
            raise urllib.error.HTTPError(req.full_url, 400, "Bad request", {}, None)
        with mock.patch.dict(os.environ, env), mock.patch("urllib.request.urlopen", unknown):
            self.assertIsNone(D.tns_post("get/object", {"objname": "2099zzz"}))

    def test_an_empty_or_untyped_tns_answer_is_asked_again_after_a_day(self):
        import hashlib
        data = {"objname": "2099abc"}
        path = Path(self.tmp.name) / "www.wis-tns.org" / (hashlib.sha1(("get/object" + json.dumps(data, sort_keys=True)).encode()).hexdigest() + ".json")
        path.parent.mkdir(parents=True)
        old = {"objname": "2099abc", "object_type": {"name": None}}
        asked = []

        def post(endpoint, data, refresh=False, **k):
            asked.append(refresh)
            if self.down and refresh:
                raise Q.SourceDown("SIMULATED outage")
            return TNS_OBJ if refresh else json.loads(path.read_bytes())["data"]
        for kept, age, down, want, note in ((old, 0, False, old, 0), (old, 2, False, TNS_OBJ, 0), (TNS_OBJ, 900, False, TNS_OBJ, 0), (old, 2, True, old, 1), ([], 2, True, None, 0)):
            path.write_text(json.dumps({"data": kept}))
            os.utime(path, (path.stat().st_mtime - 86400 * age,) * 2)
            self.down, d = down, D.Dossier("SYNTHETIC")
            with mock.patch.object(D, "tns_post", post):
                if want is None:                                             # an old 'nothing' is no answer when TNS is down
                    self.assertRaises(Q.SourceDown, D._tns, d, "get/object", data, False)
                else:
                    self.assertEqual(D._tns(d, "get/object", data, False), want)
            self.assertEqual(asked[-1], age == 2)
            self.assertEqual(len(d.notes), note)

    def run_build(self, fail=(), tns="answer", sesame=SESAME_XML, **kw):
        def tp(endpoint, data, refresh=False):
            if tns == "fail":
                raise Q.SourceDown("SIMULATED TNS failure")
            return TNS_OBJ if tns == "answer" else None
        with mock.patch.object(Q, "fetch", fake_fetch(fail, sesame)), mock.patch.object(D, "tns_post", tp), mock.patch.object(D, "tns_ready", lambda: True):
            return D.build(**kw)

    def test_each_failed_service_is_reported_as_failed(self):
        for key, (step, service) in SERVICE.items():
            d = self.run_build(fail=(key,), name="SN 2011fe")
            got = {(a["step"], a["service"]): a["status"] for a in d.asked}
            self.assertEqual(got.get((step, service)), D.FAILED, f"{key}: {got}")
            self.assertNotEqual(d.status(step), D.NONE, key)
        d = self.run_build(tns="fail", name="SN 2011fe")
        self.assertEqual({(a["step"], a["service"]): a["status"] for a in d.asked}[("name", "TNS")], D.FAILED)
        self.assertIn("服务故障", d.card("zh"))
        self.assertIn("SERVICE FAILED", d.card("en"))

    def test_nothing_there_is_not_a_failure(self):
        d = self.run_build(name="SN 2011fe")
        self.assertFalse([a for a in d.asked if a["status"] == D.FAILED], d.asked)
        self.assertEqual(d.get("host_class"), "no_host")
        self.assertAlmostEqual(d.get("ra"), 210.7742, 3)          # ALeRCE position first
        self.assertEqual(d.get("z"), 0.001208)                    # SIMBAD's, no host to replace it
        self.assertEqual(d.status("hostspec"), D.NOT_ASKED)

    def test_everything_down(self):
        d = self.run_build(fail=tuple(SERVICE), tns="fail", name="SN 2011fe")
        self.assertEqual(d.status("name"), D.FAILED)
        self.assertTrue(all(d.status(s) == D.NOT_ASKED for s in ("dust", "host", "lightcurve")), d.asked)
        self.assertIn("no position", " ".join(d.notes))
        d = self.run_build(fail=tuple(SERVICE), tns="fail", name=None, ra=210.774, dec=54.274)
        self.assertEqual([d.status(s) for s in ("dust", "host", "lightcurve")], [D.FAILED] * 3)
        json.dumps(d.as_dict(), allow_nan=False)

    def test_galaxy_name_stops_after_the_name(self):
        gal = SESAME_XML.replace(b"<otype>SN*</otype>", b"<otype>GiP</otype>").replace(b"<spType>SNIa-norm</spType>", b"")
        d = self.run_build(tns="none", sesame=gal, name="M101")
        self.assertEqual([d.status(s) for s in ("dust", "host", "lightcurve")], [D.NOT_ASKED] * 3)
        self.assertIn("not a transient", " ".join(d.notes))
        d = self.run_build(tns="none", sesame=gal, name="M101", ra=210.80, dec=54.35)        # a position given: asked
        self.assertNotEqual(d.status("dust"), D.NOT_ASKED)

    def test_unknown_name(self):
        d = self.run_build(tns="none", sesame=SESAME_NONE, fail=("alerce",), name="SN 2099zzz")
        st = {(a["step"], a["service"]): a["status"] for a in d.asked}
        self.assertEqual((st[("name", "TNS")], st[("name", "SIMBAD")], st[("name", "NED")]), (D.NONE, D.NONE, D.NONE))
        self.assertEqual(d.status("host"), D.NOT_ASKED)


class Spectra(Env):
    def test_wiserep_fills_what_tns_lacks(self):
        """HAND-MADE listings: the same night in both archives is measured once; a spectrum not public is never downloaded."""
        from sncandler import services
        d = D.Dossier("X")
        d.put("iau_name", "SN 2099a"); d.put("ra", 10.0); d.put("dec", 5.0)
        d.extra["tns"] = {"spectra": [{"jd": 2400000.5 + 60000, "public": 1, "asciifile": "a.txt", "instrument": {"name": "A"}}]}
        w = pd.DataFrame([dict(spec_id=1, mjd=60000.01, instrument="A", group="g", public=True), dict(spec_id=2, mjd=60003.0, instrument="B", group="g", public=True),
                          dict(spec_id=3, mjd=60001.0, instrument="C", group="g", public=False)])
        got = []

        def download(t, refresh=False):
            got.extend(int(i) for i in t.spec_id)
            return [(r, None, "SIMULATED: no file") for r in t.to_dict("records")]
        with mock.patch.object(services, "wiserep_spectra", lambda **k: w), mock.patch.object(services, "wiserep_download", download), \
                mock.patch.object(D, "tns_file", side_effect=Q.SourceDown("SIMULATED failure")):
            D._spectra(d, 0.01, 60000.0, True, False)
        self.assertEqual(got, [2])
        self.assertEqual([r["spec_id"] for r in d.get("spectra_wiserep")], [1, 2])
        st = {(a["service"], a["status"]) for a in d.asked}
        self.assertIn(("WISeREP", D.FOUND), st)
        self.assertIn(("TNS spectrum file", D.FAILED), st)


    def choose(self, mjds, velocities, discovery=None, t_peak=None, unstable=()):
        """Which spectrum gives the velocity: listings and velocities are SYNTHETIC."""
        from sncandler import services, snspec
        d = D.Dossier("X")
        d.put("iau_name", "SN 2099b"); d.put("ra", 10.0); d.put("dec", 5.0)
        if discovery:
            d.put("discovery_mjd", discovery)
        w = pd.DataFrame([dict(spec_id=i, mjd=m, instrument=f"I{i}", group="g", public=True) for i, m in enumerate(mjds)])
        got, self.phases = [], {}

        def download(t, refresh=False):
            got.extend(int(i) for i in t.spec_id)
            out = []
            for r in t.to_dict("records"):
                x = pd.DataFrame(dict(wave_obs=np.arange(4000.0, 4010), flux=float(r["spec_id"]), err=1.0))
                x.attrs["medium"] = "air"
                out.append((r, x, "SYNTHETIC"))
            return out

        def measure(wave, flux, err, z, line, medium, phase):
            v, e = velocities[int(flux[0])]
            self.phases[int(flux[0])] = phase
            return dict(v=v, v_err=e, v_err_rec=e, pew=100.0, reason="", flags="mc_unstable" if int(flux[0]) in unstable else "")
        with mock.patch.object(services, "wiserep_spectra", lambda **k: w), mock.patch.object(services, "wiserep_download", download), mock.patch.object(snspec, "measure_line", measure):
            D._spectra(d, 0.0, t_peak, True, False)
        return d, got

    def test_without_a_maximum_the_spectra_near_the_expected_one_are_read(self):
        days = np.r_[0.0, 1, 2, 3, 4, 5, 6, 8, 11, 12, 14, 15, 30, 60]
        v = {i: (10000.0 + i, 900.0 if x == 14 else 300.0 + x) for i, x in enumerate(days)}
        d, got = self.choose(55797 + days, v, discovery=55797.0)
        self.assertEqual(sorted(days[got]), [6, 8, 11, 12, 14, 15])                # not the six of the discovery days
        self.assertEqual(d.get("si6355_v"), 10010.0)                                # day 11 or 12, not the noisy one nearest to day 13
        self.assertIn("phase unknown (no maximum)", d.values["si6355_v"]["note"])
        self.assertIn("d after discovery", d.values["si6355_v"]["note"])
        self.assertTrue(all(r["phase"] is None for r in d.get("spectra_measured")))
        self.assertEqual(set(self.phases.values()), {None})
        d, got = self.choose(55797 + days, v, t_peak=55797.0)                       # a known maximum: the nearest one, as before
        self.assertEqual((got[0], d.get("si6355_v")), (0, 10000.0))
        self.assertEqual([self.phases[i] for i in range(6)], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])        # measure_line refuses phases without a silicon line

    def test_a_stable_velocity_goes_before_an_unstable_one(self):
        v = {0: (6100.0, 300.0), 1: (10300.0, 400.0)}
        d, _ = self.choose([60000.0, 60002.0], v, t_peak=60000.0, unstable=(0,))
        self.assertEqual(d.get("si6355_v"), 10300.0)
        self.assertNotIn("unstable", d.values["si6355_v"]["note"])
        self.assertEqual(d.extra["sn_spectra"][0][0]["spec_id"], 1)                 # the picture shows the one that was measured
        d, _ = self.choose([60000.0, 60002.0], v, t_peak=60000.0, unstable=(0, 1))
        self.assertEqual(d.get("si6355_v"), 6100.0)
        self.assertIn("unstable", d.values["si6355_v"]["note"])


def jpeg(blank=False):
    """SYNTHETIC sky image: noise, or one flat colour as an archive sends where it has no data."""
    import io
    from PIL import Image
    x = np.full((64, 64, 3), 255) if blank else np.random.default_rng(1).integers(0, 200, (64, 64, 3))
    b = io.BytesIO()
    Image.fromarray(x.astype("uint8")).save(b, "JPEG", quality=95)
    return b.getvalue()


class Picture(Env):
    """The picture, drawn from SYNTHETIC numbers, spectra and images."""

    def setUp(self):
        super().setUp()
        try:
            import matplotlib, PIL  # noqa: F401
        except ImportError as e:
            self.skipTest(str(e))

    def dossier(self, *have, far=True):
        rng, d = np.random.default_rng(2), D.Dossier("SN 2099zz")
        for k, v in dict(name="SN 2099zz", ra=210.77421, dec=54.27372, z=0.01, type="SN Ia (TNS)", host_class="firm", host_name="NGC9999", host_p_host=0.97,
                         host_ra=210.8023 if far else 210.7745, host_dec=54.3489 if far else 54.2740).items():
            d.put(k, v, unit="deg" if k.endswith(("ra", "dec")) else "", source="SYNTHETIC")
        d.put("host_logm", 10.5, 0.1); d.put("ebv_sf11", 0.02, 0.003)
        w = np.arange(3700.0, 9200, 2)
        if "lc" in have:
            t = np.arange(-10.0, 40, 4)
            d.extra["lc"] = pd.DataFrame([dict(mjd=59000 + x, band=b, flux=100 * np.exp(-(x / 15) ** 2) + 5, flux_err=3.0, zp=25.0) for x in t for b in ("ztfg", "ztfr")])
        if "sn" in have:
            f = (1 + rng.normal(0, 0.02, len(w))) * (1 - 0.6 * np.exp(-((w / 1.01 - 6120) / 60) ** 2))
            f[1500] = 1e6                                                            # one bad pixel
            d.extra["sn_spectra"] = [(dict(instrument="TEST", mjd=59000.0, phase=0.0, archive="TNS", v_si=11100.0, v_si_err=300.0), pd.DataFrame(dict(wave_obs=w, flux=f)))]
        if "host" in have:
            f = 5 + rng.normal(0, 0.1, len(w)) + 20 * np.exp(-((w / 1.01 - 6564.6) / 4) ** 2)
            f[-30:] = 0.0                                                            # LAMOST-like: no light at the red end, but a weight
            d.extra["hostspec_plot"] = (pd.DataFrame(dict(wave_vac=w, flux=f, ivar=1.0)), 0.01, "SDSS test")
        return d

    def draw(self, d, image=True, **kw):
        """(figure, all its text) of picture(d); image: a JPEG, None (not covered) or 'down'."""
        from sncandler import _style
        kept = {}

        def fetch(url, params=None, check=None, **k):
            if image == "down":
                raise Q.SourceDown("SIMULATED failure")
            return jpeg(blank=not image)
        with mock.patch.object(Q, "fetch", fetch), mock.patch.object(_style, "save", lambda fig, path, **k: kept.update(fig=fig)):
            D.picture(d, Path(self.tmp.name) / "x.png", **kw)
        fig = kept["fig"]
        return fig, " | ".join(t.get_text() for t in [*fig.texts, *(t for a in fig.axes for t in a.texts)])

    def test_a_far_host_is_inside_the_image(self):
        from sncandler import sky
        for far in (True, False):
            d = self.dossier(far=far)
            ra, dec, size = D._field(d)
            for p in (("ra", "dec"), ("host_ra", "host_dec")):
                self.assertLess(max(np.abs(sky.offsets(d.get(p[0]), d.get(p[1]), ra, dec))), 0.45 * size)
        self.assertGreater(D._field(self.dossier())[2], 277)                          # M101's distance from SN 2011fe
        ra, dec, size = D._field(self.dossier(), 60.0)                                # a width that cannot hold both keeps the supernova
        self.assertEqual(size, 60.0)
        self.assertLess(max(np.abs(sky.offsets(210.77421, 54.27372, ra, dec))), 30)
        for given, shown in (("SN Ia (TNS); SNIa (object type SN*) (SIMBAD)", ("SN Ia", "from TNS")), ("SNIa (object type SN*) (SIMBAD)", ("SN Ia", "from SIMBAD"))):
            d = self.dossier()
            d.put("type", given)
            self.assertEqual(D._numbers(d)[0][1:], shown)                             # never cut in the middle of a word
        fig, text = self.draw(self.dossier())
        self.assertIn("NGC 9999", " ".join(t.get_text() for t in fig.axes[0].texts))

    def test_no_empty_box(self):
        import itertools
        for n in range(4):
            for have in itertools.combinations(("lc", "sn", "host"), n):
                for image in (True, False):
                    fig, text = self.draw(self.dossier(*have), image)
                    self.assertEqual(len(fig.axes), n + image, have)
                    self.assertTrue(all(a.has_data() for a in fig.axes), have)
                    W, H = fig.get_size_inches()
                    for a, b in itertools.combinations([a.get_position() for a in fig.axes], 2):
                        self.assertFalse(a.overlaps(b), have)
                    self.assertTrue(all(0 <= a.get_position().x0 and a.get_position().x1 <= 1 and a.get_position().y0 >= 0 for a in fig.axes), have)

    def test_a_failed_archive_is_named_and_told_from_nothing_there(self):
        d = self.dossier("sn")
        d.ask("lightcurve", "user file", D.NOT_ASKED, "no --lc file")
        d.ask("lightcurve", "ALeRCE", D.FAILED, "SIMULATED 502")
        d.ask("hostspec", "SDSS", D.NONE, "nothing")
        d.ask("host", "NED", D.FAILED, "SIMULATED")
        _, text = self.draw(d, "down")
        self.assertIn("Light curve missing: ALeRCE failed", text)
        self.assertIn("No host spectrum: the archives answered", text)
        self.assertIn("Archives that failed: NED", text)
        self.assertIn("Image missing: SDSS, Legacy Surveys, Pan-STARRS1, DSS2 failed", text)
        _, text = self.draw(d, False)
        self.assertIn("No image: no archive covers", text)
        d = self.dossier()
        d.ask("lightcurve", "light curve", D.NOT_ASKED, "step switched off")
        self.assertNotIn("ight curve", self.draw(d)[1])

    def test_bad_pixels_and_zero_points(self):
        fig, text = self.draw(self.dossier("sn", "host"), False)
        self.assertIn("Si II 6355", text)
        self.assertIn("11,100 ± 300 km/s", text)
        self.assertIn("Hα", text)
        sn, host = (a.lines[0].get_ydata() for a in fig.axes)
        self.assertLess(np.max(sn), 1.5)
        self.assertGreater(np.median(sn), 0.5)                                       # the bad pixel does not set the scale
        self.assertGreater(np.min(host), 0.5)                                        # zeros at the red end are not drawn
        a = self.dossier("lc")
        b = self.dossier("lc")
        b.extra["lc"] = b.extra["lc"].assign(flux=b.extra["lc"].flux * 10, flux_err=30.0, zp=27.5)            # the same light in another zero point
        ya, yb = (self.draw(x, False)[0].axes[0].get_ylim() for x in (a, b))
        np.testing.assert_allclose(ya, yb)

    def test_both_themes_write_a_file(self):
        from PIL import Image
        for theme, corner in (("light", (255, 255, 255)), ("dark", (13, 17, 23))):
            for suffix in (".png", ".webp"):
                out = Path(self.tmp.name) / f"{theme}{suffix}"
                with mock.patch.object(Q, "fetch", lambda *a, **k: jpeg()):
                    D.picture(self.dossier("lc", "sn", "host"), out, theme=theme)
                im = Image.open(out).convert("RGB")
                self.assertEqual(im.width, 1676)
                self.assertLess(max(abs(p - q) for p, q in zip(im.getpixel((2, 2)), corner)), 4)

    def test_the_two_other_pictures(self):
        """look.montage and bigphot.plot on SYNTHETIC images: files are written and matplotlib's settings are left alone."""
        import matplotlib
        from sncandler import bigphot, look
        before = dict(matplotlib.rcParams)
        rows = [dict(id=f"S{i}", ra=10.0, dec=5.0, candidates={"rule": (10.001, 5.0), "nearest": (10.0, 5.002)}) for i in range(3)]
        pages = look.montage(rows, Path(self.tmp.name) / "m", ncol=3, fetch=lambda *a: None if a[0] != 10.0 else jpeg())
        self.assertTrue(pages[0].is_file())
        self.assertEqual(len(pd.read_csv(Path(self.tmp.name) / "m_key.csv")), 3)
        y, x = np.mgrid[-50:51, -50:51]
        R = np.hypot(x, y)
        img = 5 * np.exp(-R / 10) + np.random.default_rng(3).normal(0, 0.1, R.shape)
        res = dict(galaxy=dict(name="SYNTHETIC", a25=15.0), aperture_arcsec=25.0, images={"r": (img, R > 45, R, 1.0)}, bands={"r": dict(flux_nmgy=100.0, sky_level=0.0)})
        bigphot.plot(res, Path(self.tmp.name) / "b.png")
        self.assertTrue((Path(self.tmp.name) / "b.png").is_file())
        self.assertEqual({k: v for k, v in matplotlib.rcParams.items() if before[k] != v}, {})

    def test_a_drawing_error_keeps_the_numbers(self):
        with mock.patch.object(D, "picture", side_effect=ValueError("SIMULATED")):
            d = self.dossier()
            paths = d.save(self.tmp.name)
        self.assertEqual([p.suffix for p in paths], [".json", ".csv"])
        self.assertIn("picture not drawn", " ".join(d.notes))


class FitSalt(unittest.TestCase):
    def test_errors_of_every_parameter(self):
        """SYNTHETIC light curve from the model itself: t0 recovered within its error, cov_fit agrees with cov."""
        try:
            import sncosmo
            m = sncosmo.Model("salt2", effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
        except Exception as e:                    # not installed, or the model file is not on this machine and no network
            self.skipTest(f"sncosmo: {e}")
        from sncandler import lightcurves as L
        m.set(z=0.05, mwebv=0.03, t0=59000.0, x0=1e-3, x1=0.5, c=0.05)
        t = pd.DataFrame([dict(mjd=59000 + p, band=b, zp=25.0) for p in range(-12, 40, 3) for b in ("ztfg", "ztfr")])
        f = np.array([float(m.bandflux(b, x, 25.0, "ab")) for b, x in zip(t.band, t.mjd)])
        rng = np.random.default_rng(3)
        t["flux_err"] = 0.02 * f.max()
        t["flux"] = f + rng.normal(0, 1, len(t)) * t.flux_err
        r = L.fit_salt(t, 0.05, 0.03, model="salt2", phase=(-15, 45))
        self.assertTrue(r["converged"])
        self.assertLess(abs(r["t0"] - 59000.0), 4 * r["t0_err"])
        self.assertTrue(0 < r["t0_err"] < 1)
        np.testing.assert_allclose(r["cov_fit"][2:, 2:], r["cov"][1:, 1:])


def curve(first=-14, last=42, bands=("ztfg", "ztfr"), noise=0.02, seed=0):
    """SYNTHETIC two-band light curve (a skewed Gaussian of 1000 at MJD 59000), zp 25."""
    rng, out = np.random.default_rng(seed), []
    for b in bands:
        t = np.arange(first, last, 3.0)
        f = 1000 * np.exp(-0.5 * (t / np.where(t < 0, 8, 16)) ** 2)
        out.append(pd.DataFrame(dict(mjd=59000 + t, band=b, flux=f + rng.normal(0, 1000 * noise, len(t)), flux_err=1000 * noise, zp=25.0)))
    return pd.concat(out, ignore_index=True)


FITTED = dict(converged=True, quality="ok", reason="", t0=59000.0, t0_err=0.1, x0=1e-3, x1=0.3, c=0.05, mB=17.8, cov=np.diag([0.03, 0.1, 0.03]) ** 2, chi2=20.0, ndof=18, n=22,
              bands_dropped=[], at_bound=False, bound_params=[])


class LightCurve(Env):
    """dossier._lightcurve on SYNTHETIC files, with fit_salt replaced: which keys are written, and what is said when it goes wrong."""

    def step(self, t, fit=None, **kw):
        from sncandler import lightcurves as L
        d = D.Dossier("SYNTHETIC")
        path = Path(self.tmp.name) / "lc.csv"
        if isinstance(t, pd.DataFrame):
            t.to_csv(path, index=False)
        else:
            path = t
        if "discovery" in kw:
            d.put("discovery_mjd", kw["discovery"], None, "MJD", "SYNTHETIC")
        with mock.patch.object(L, "fit_salt", mock.Mock(side_effect=fit) if isinstance(fit, Exception) else mock.Mock(return_value=fit or FITTED)):
            d.t0 = D._lightcurve(d, "", 10.0, 5.0, 0.03, 0.05, str(path), None, ("salt3", None), False)
        return d, D.flat(json.loads(json.dumps(d.as_dict())))

    def test_a_value_that_is_not_usable_is_not_under_its_own_key(self):
        d, r = self.step(curve())
        self.assertEqual((r["salt_quality"], r["salt_x1"], r["salt_x1_err"]), ("ok", 0.3, 0.1))
        C = np.array(FITTED["cov"])
        C[1], C[:, 1] = np.nan, np.nan
        for q, kw in (("at_bound:x1", dict(at_bound=True, bound_params=["x1"], x1=5.0, cov=C)), ("t0_ambiguous;no_point_near_maximum", {})):
            d, r = self.step(curve(), FITTED | dict(quality=q) | kw)
            self.assertEqual(r["salt_quality"], q)
            self.assertFalse({f"salt_{k}{e}" for k in ("t0", "x0", "x1", "c", "mB", "cov_mB_x1_c") for e in ("", "_err")} & set(r), q)
            self.assertIn("salt_x1_rejected", r)
            self.assertIn("NOT usable", d.values["salt_mB_rejected"]["note"])
            self.assertTrue(any("NOT usable" in n for n in d.notes))
            self.assertIn("NOT usable", d.card("en"))
        self.assertNotIn("salt_x1_rejected_err", self.step(curve(), FITTED | dict(quality="at_bound:x1", at_bound=True, x1=5.0, cov=C))[1])
        d, r = self.step(curve(), FITTED | dict(quality="poor_fit"))                 # doubtful: kept, and said in the column
        self.assertEqual((r["salt_quality"], r["salt_x1"]), ("poor_fit", 0.3))
        r = self.step(curve(), dict(converged=False, quality="no_fit", reason="one band (ztfg)"))[1]
        self.assertEqual(r["salt_quality"], "no_fit")

    def test_a_maximum_that_nobody_saw(self):
        t = curve()
        d, r = self.step(t[(t.mjd - 59000).abs() > 4.5])
        self.assertIn("no_snr5_within_3d_of_tmax", r["peak_quality_ztfg"])
        self.assertIn("dm15_ztfg_rejected", r)
        self.assertFalse([k for k in r if k.startswith(("dm15_", "t_max_", "peak_mag_")) and "_rejected" not in k])
        r = self.step(curve())[1]
        self.assertEqual(r["peak_quality_ztfg"], "ok")
        self.assertAlmostEqual(r["t_max_ztfg"], 59000, delta=3)

    def test_a_fit_that_could_not_run_is_a_failure_and_is_tried_again(self):
        import urllib.error
        for e in (urllib.error.URLError("SIMULATED: no network"), ImportError("No module named 'sncosmo'"), ValueError("bands sncosmo does not know: g")):
            d, r = self.step(curve(), e)
            got = next(a for a in d.asked if a["service"] == "SALT fit")
            self.assertEqual(got["status"], D.FAILED, e)
            self.assertIn(type(e).__name__, got["note"])
            old = json.loads(json.dumps(d.as_dict()))
            old["input"]["list_key"] = "k"
            self.assertIsNone(D._resume_record(old, "k"))
        d, _ = self.step(curve(), dict(converged=False, quality="no_fit", reason="one band (ztfg)"))        # the data do not allow it: no failure
        self.assertEqual(next(a for a in d.asked if a["service"] == "SALT fit")["status"], D.NONE)

    def test_zero_level(self):
        rng = np.random.default_rng(1)
        empty = pd.DataFrame(dict(mjd=58300 + 3.0 * np.arange(200), band="ztfg", flux=rng.normal(0, 20, 200), flux_err=20.0, zp=25.0))
        forced = pd.concat([empty, curve()], ignore_index=True)
        self.assertGreater((forced.flux < 0).mean(), 0.3)
        self.assertEqual(self.step(forced)[0].notes, [])                                # half of the empty epochs are negative: that is noise
        self.assertIn("not zero", self.step(forced.assign(flux=forced.flux - 40))[0].notes[0])
        alerts = curve().assign(flux=lambda t: t.flux - 700)
        alerts = alerts[alerts.flux.abs() > 5 * alerts.flux_err]
        d, r = self.step(alerts)
        self.assertIn("reference image probably contains", d.notes[0])
        self.assertEqual((r["salt_quality"], r["salt_x1_rejected"]), ("zero_level", 0.3))          # the table says it, and has no usable number
        self.assertFalse([k for k in r if k.startswith(("salt_x1", "salt_c", "salt_mB", "dm15_", "peak_mag_")) and "_rejected" not in k and "chi2" not in k and "cov" not in k])
        r = self.step(forced.assign(flux=forced.flux - 40))[1]
        self.assertEqual((r["salt_quality"], r["salt_x1"], r["peak_quality_ztfg"]), ("zero_level", 0.3, "zero_level"))         # a small offset: doubtful
        self.assertIn("dm15_ztfg", r)
        self.assertNotIn("salt_x1", self.step(forced.assign(flux=forced.flux + 300))[1])                      # a host never subtracted, .3 of the peak
        d, r = self.step(pd.concat([empty.assign(band="ztfi", flux=empty.flux - 40), curve()], ignore_index=True))
        self.assertEqual((d.notes, r["salt_quality"]), ([], "ok"))                       # a band that never saw the supernova is not in the fit
        shallow = empty.assign(flux=empty.flux * 6, flux_err=120.0)                      # errors a tenth of the peak
        d, r = self.step(pd.concat([shallow[shallow.flux > 0], curve()], ignore_index=True).assign(flux_err=lambda t: 0.5 * t.flux_err))
        self.assertIn("left out of this table", d.notes[0])                              # not an offset: the values stay, marked doubtful
        self.assertEqual((r["salt_quality"], r["salt_x1"]), ("zero_level", 0.3))

    def test_a_zero_point_per_epoch(self):
        t, want = curve(), self.step(curve())[1]
        zp = 25 + np.random.default_rng(2).normal(0, 0.1, len(t))
        r = self.step(t.assign(flux=t.flux * 10 ** (0.4 * (zp - 25)), flux_err=t.flux_err * 10 ** (0.4 * (zp - 25)), zp=zp))[1]
        self.assertAlmostEqual(r["t_max_ztfg"], want["t_max_ztfg"], 3)
        self.assertAlmostEqual(r["peak_mag_ztfg"], want["peak_mag_ztfg"], 3)

    def test_bad_rows_and_empty_files(self):
        d, r = self.step(pd.concat([curve(), pd.DataFrame([dict(mjd=59000.0, band="ztfg", flux=np.nan, flux_err=1.0, zp=25.0)])]))
        self.assertIn("rows dropped: not finite 1", d.values["lc_points"]["note"])
        d, r = self.step(curve().assign(flux_err=0.0))
        self.assertEqual(d.status("lightcurve"), D.FOUND)
        self.assertIn("every row was dropped", next(a["note"] for a in d.asked if a["service"] == "usable points"))
        self.assertNotIn("lc_points", r)

    def test_snana_text_gzipped_or_with_a_long_header(self):
        import gzip
        t = curve()
        body = "".join(f"OBS: {r.mjd} {r.band} {r.flux} {r.flux_err}\n" for r in t.itertuples())
        for name, head in (("long.dat", "COMMENT: SYNTHETIC\n" + "".join(f"KEY{i}: {i}\n" for i in range(900))), ("short.dat.gz", "SNID: x\n")):
            text = head + "VARLIST: MJD BAND FLUXCAL FLUXCALERR\n" + body
            p = Path(self.tmp.name) / name
            p.write_bytes(gzip.compress(text.encode()) if name.endswith("gz") else text.encode())
            got, src = D.read_lc(p)
            self.assertEqual((len(got), src), (len(t), "SNANA text file"), name)


class Hosts(Env):
    def test_no_host_is_not_found_whatever_else_lies_near(self):
        from types import SimpleNamespace
        r = SimpleNamespace(host=None, klass="no_host", p_none=0.9, review_flags=[], nearby_spectra=[])
        for bad, want in (({}, D.NONE), ({"sdss": "SIMULATED outage"}, D.FAILED)):
            d = D.Dossier("SYNTHETIC")
            with mock.patch.object(Q, "find_host", return_value=(r, bad, {"ls": pd.DataFrame(dict(ra=[1.0, 2.0]))})):
                D._host(d, 10.0, 5.0, 0.03, None, 0.3, False)
            self.assertEqual(d.status("host"), want)

    def test_chance_alignment_of_a_bright_host(self):
        """Bloom+02 by hand for r = 12: Hogg counts 5e-7 per square arcsec; the local count alone gave .5 at 60 arcsec."""
        self.assertAlmostEqual(D.bloom_chance(60.0, 20.0, 12.0), np.pi * (60 ** 2 + 4 * 20 ** 2) * 10 ** (0.334 * (12 - 22.963) + 4.32) / 3600 ** 2 / (0.334 * np.log(10)), 4)
        self.assertLess(D.bloom_chance(60.0, 20.0, 12.0), 0.02)
        self.assertGreater(D.bloom_chance(5.0, 1.0, 24.0), 0.3)


class Output(Env):
    def test_json_card_row_and_resume(self):
        d = D.Dossier("SN test")
        d.put("ra", 10.123456789, None, "deg", "TEST")
        d.put("host_logm", 10.4987, 0.113, "log10 Msun", "TEST")
        d.put("bad", float("nan"))
        d.ask("host", "NED", D.FAILED, "SIMULATED timeout")
        d.ask("host", "Legacy Surveys", D.FOUND, "")
        dd = json.loads(json.dumps(d.as_dict(), allow_nan=False))
        self.assertEqual(dd["values"]["host_logm"], {"value": 10.5, "err": 0.11, "unit": "log10 Msun", "source": "TEST", "note": ""})
        self.assertNotIn("bad", dd["values"])
        self.assertEqual(dd["steps"]["host"], D.FOUND)
        r = D.flat(dd)
        self.assertEqual((r["host_logm"], r["host_logm_err"], r["failed_services"]), (10.5, 0.11, "NED"))
        self.assertIn("10.123457", D.card(dd, "zh"))
        self.assertIn("NED", D.card(dd, "en"))
        self.assertEqual(D.card(dd), D.card(dd, "en"))
        with tempfile.TemporaryDirectory() as tmp:
            lst = Path(tmp) / "names.csv"
            lst.write_text("name,ra,dec\nSN 2011fe,210.774,54.274\nSN 2014J,,\n")
            rows = D.table_rows(lst)
            self.assertEqual(rows[0], {"name": "SN 2011fe", "ra": 210.774, "dec": 54.274})
            self.assertEqual(rows[1], {"name": "SN 2014J"})
            lst2 = Path(tmp) / "sexagesimal.csv"
            lst2.write_text("name,ra,dec,z\nmine,14:03:05.7,-00:16:25,0.02\nother,nan,,\n")
            rows = D.table_rows(lst2)
            self.assertAlmostEqual(rows[0]["ra"], 210.77375)
            self.assertAlmostEqual(rows[0]["dec"], -(16 / 60 + 25 / 3600))
            self.assertEqual(rows[1], {"name": "other"})
            for cells, column in (("210.7,54.2,about 0.02", "z"), ("210.7,54.2,-9", "z"), ("14:99:05,54.2,0.02", "ra"), ("210.7,99,0.02", "dec")):
                lst2.write_text(f"name,ra,dec,z\nmine,{cells}\n")
                with self.assertRaisesRegex(ValueError, f"mine: {column} = "):
                    D.table_rows(lst2)
            one = Path(tmp) / "one.csv"
            one.write_text("name\nSN 2019ein\n2020adv\n")
            self.assertEqual(D.table_rows(one), [{"name": "SN 2019ein"}, {"name": "2020adv"}])
            calls = []

            def fake(name, ra=None, dec=None, z=None, **kw):
                calls.append(name)
                x = D.Dossier(name)
                x.put("name", name)
                return x
            with mock.patch.object(D, "build", fake):
                self.assertEqual(D.run_list(lst, Path(tmp) / "out"), (2, 2))
                self.assertEqual(D.run_list(lst, Path(tmp) / "out"), (0, 2))       # resumed: nothing asked again
                self.assertEqual(len(calls), 2)
                with mock.patch.object(D, "_code", lambda: "SIMULATED: a rule was changed"):          # the version number is the same
                    self.assertEqual(D.run_list(lst, Path(tmp) / "out"), (2, 2))
                    self.assertEqual(D.run_list(lst, Path(tmp) / "out"), (0, 2))
            self.assertEqual(len(pd.read_csv(Path(tmp) / "out" / "summary.csv")), 2)


class Cli(Env):
    def test_table_row_salt_and_notice(self):
        import contextlib, io
        from sncandler import cli
        got = {}

        def fake(name, ra=None, dec=None, z=None, z_err=None, **kw):
            got.update(name=name, ra=ra, dec=dec, z=z, kw=kw)
            x = D.Dossier(name)
            x.put("name", "SN 2011fe")
            return x
        with tempfile.TemporaryDirectory() as tmp:
            tab = Path(tmp) / "mine.csv"
            tab.write_text("name,ra,dec,z\nSN 2011fe,210.774,54.274,0.0008\n")
            err, out = io.StringIO(), io.StringIO()
            with mock.patch.object(D, "build", fake), contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                cli.main(["sn", "2011fe", "--table", str(tab), "--salt", "salt2-2.4", "--lang", "en"])
        self.assertEqual((got["ra"], got["dec"], got["z"]), (210.774, 54.274, 0.0008))
        self.assertEqual(got["kw"]["salt"], ("salt2", "2.4"))
        self.assertIn("public archives", err.getvalue())
        self.assertIn("SN 2011fe", out.getvalue())

    def test_what_is_typed_goes_before_the_table(self):
        import contextlib, io
        from sncandler import cli
        got = []

        def fake(name, ra=None, dec=None, z=None, z_err=None, **kw):
            got.append((ra, dec, z, z_err))
            x = D.Dossier(name)
            x.put("name", name)
            return x
        tab = Path(self.tmp.name) / "mine.csv"
        tab.write_text("name,ra,dec,z,z_err\nSN 2011fe,210.774,54.274,0.0008,0.0001\n")
        with mock.patch.object(D, "build", fake), contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            cli.main(["sn", "2011fe", "--table", str(tab), "--z", "0.05", "--ra", "10", "--dec", "5"])
            cli.main(["sn", "2011fe", "--table", str(tab), "--z", "0.05"])
            cli.main(["sn", "2011fe", "--table", str(tab)])
            tab.write_text("name,ra,dec\nSN 2011fe,here,there\n")
            with self.assertRaisesRegex(SystemExit, "ra = 'here'"):
                cli.main(["sn", "2011fe", "--table", str(tab)])
        self.assertEqual(got, [(10.0, 5.0, 0.05, None), (210.774, 54.274, 0.05, None), (210.774, 54.274, 0.0008, 0.0001)])
        self.assertEqual([cli._salt(x) for x in ("salt3", "salt2-2.4", "salt3-nir", "salt2-extended-h17", "salt3-nir-1.0")],
                         [("salt3", None), ("salt2", "2.4"), ("salt3-nir", None), ("salt2-extended-h17", None), ("salt3-nir", "1.0")])

    def test_archive_failures_are_messages(self):
        from sncandler import cli, closeout
        root = Path(self.tmp.name) / "p"
        (root / "exp").mkdir(parents=True)
        (root / "exp" / "a.txt").write_text("SYNTHETIC")
        try:
            closeout.pack(root, "exp", root / "archive" / "x")
        except ImportError as e:
            self.skipTest(str(e))
        end = ["--root", str(root)]
        for error in (OSError("exp: 1 packed files are damaged"), FileNotFoundError("exp: the bundle is not on this disk"), KeyError("b.txt not in exp")):
            for what, name in ((["restore", "exp"], "restore"), (["show", "exp", "b.txt"], "read")):
                with mock.patch.object(closeout, name, mock.Mock(side_effect=error)), self.assertRaises(SystemExit) as got:
                    cli.main(["archive", *what, *end])
                self.assertEqual(str(got.exception), error.args[0])
        with self.assertRaisesRegex(SystemExit, "name the file"):
            cli.main(["archive", "show", "exp", *end])
        for bad, said, unsaid in ((["(damaged or missing in the bundle: a.txt)"], "damaged or missing in the bundle: a.txt", "changed"), (["(draft).txt", "b"], "2 files changed or added", "damaged"),
                                  (["b", "(read-only folder: .)"], "1 files changed or added.*read-only folder", "damaged"), (["(no bundle)"], "no bundle", "changed")):
            with mock.patch.object(closeout, "clear", mock.Mock(return_value=bad)), self.assertRaises(SystemExit) as got:
                cli.main(["archive", "clear", "exp", *end])
            self.assertRegex(str(got.exception), "nothing deleted: .*" + said)
            self.assertNotIn(unsaid, str(got.exception))

    def test_traps_fit_the_terminal(self):
        import contextlib, io
        from sncandler import cli
        for columns, most in (("60", 60), ("200", 110)):
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"COLUMNS": columns}), contextlib.redirect_stdout(out):
                cli.main(["traps", "SNANA"])
            self.assertTrue(most - 15 < max(map(len, out.getvalue().splitlines())) <= most, columns)

    def test_theme_reaches_the_picture(self):
        import contextlib, io
        from sncandler import cli
        seen = []

        def fake(name, *a, **kw):
            x = D.Dossier(name)
            x.put("name", name)
            return x

        def pic(d, path, size_arcsec=None, theme="light"):
            seen.append(theme)
            Path(path).write_text("SYNTHETIC")
        lst = Path(self.tmp.name) / "names.csv"
        lst.write_text("name\nSN 2011fe\n")
        out = ["--out", str(Path(self.tmp.name) / "o")]
        quiet = contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())
        with mock.patch.object(D, "build", fake), mock.patch.object(D, "picture", pic), quiet[0], quiet[1]:
            cli.main(["sn", "2011fe", *out])
            cli.main(["sn", "2011fe", "--theme", "dark", *out])
            cli.main(["host", "2011fe", "--theme", "dark", *out])
            self.assertEqual(seen, ["light", "dark", "dark"])
            for theme in ("dark", "dark", "light"):                                  # resumed when unchanged, drawn again in the other theme
                cli.main(["sn", "--list", str(lst), "--png", "--theme", theme, *out])
        self.assertEqual(seen[3:], ["dark", "light"])


if __name__ == "__main__":
    unittest.main()

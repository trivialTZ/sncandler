"""Offline tests of dossier (sncandler sn).  Every archive reply here is HAND-MADE (shaped like the real ones recorded on
2026-12-17), or SYNTHETIC; nothing is fetched.  Run: python -m pytest -q tests/test_dossier.py"""
import importlib.util, json, os, sys, tempfile, unittest, urllib.parse
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import dossier as D, query as Q


def test_coverage_requires_two_physical_filters_and_a_rest_frame():
    frame = pd.DataFrame(dict(mjd=59000. + np.arange(-4., 4.), band=["ztfg", "ZTFG"]*4, flux=20., flux_err=1.))
    good, _, counts = D.coverage(frame, 59000., .05)
    assert not good and counts["bands"] == 1
    frame["band"] = ["R", "r"] * 4       # unknown, possibly different passbands
    assert D.coverage(frame, 59000., .05)[0]
    for z in (None, np.nan, -99):
        assert not D.coverage(frame, 59000., z)[0]


def test_alerce_position_error_has_two_units():
    # Values of real objects, 2026-12-24.  Left: scatter of single detections in degrees.  Right: error of the mean in arcsec.
    old = dict(sigmara=2.967528351351231e-05, sigmadec=2.9557126026224828e-05, ndet=31, meandec=8.3, step_id_corr="corr_bulk_0.0.1")
    new = dict(sigmara=0.030032282455699662, sigmadec=0.029810475491383596, ndet=6, meandec=6.97, step_id_corr="27.5.7a32.dev1")
    assert abs(D.alerce_position_error(old) - 0.027) < 0.001
    assert abs(D.alerce_position_error(new) - 0.156) < 0.001          # 0.042 stated and 0.15 of astrometry; read as degrees it was 62 arcsec
    assert abs(D.alerce_position_error({**new, "step_id_corr": None}) - 0.156) < 0.001
    many = dict(sigmara=4.3e-4, sigmadec=4.2e-4, ndet=20000, meandec=0., step_id_corr="27.6.0")
    assert abs(D.alerce_position_error(many) - 0.15) < 1e-3           # the mean of 20,000 detections is no better than the astrometry
    polar = dict(sigmara=1.357e-4, sigmadec=2.602e-5, ndet=63, meandec=80.3, step_id_corr="corr_bulk_0.0.1")
    assert abs(D.alerce_position_error(polar) - 0.0157) < 0.0005      # RA scatter counts times cos(Dec)
    assert D.alerce_position_error(dict(sigmara=0, sigmadec=None, meandec=0, ndet=1)) is None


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
        self.addCleanup(self.tmp.cleanup)
        self.env = mock.patch.dict(os.environ, {"SNCANDLER_CACHE": self.tmp.name, "SNCANDLER_SFD": "", "TNS_API_KEY": "", "TNS_TNS_ID": "", "TNS_MARKER_TYPE": "",
                                                "TNS_MARKER_NAME": "", "SNCANDLER_TEMPLATES": ""})
        self.env.start()
        self.addCleanup(self.env.stop)  # also when a subclass skips during setUp


class AlercePosition(Env):
    def test_the_card_gets_arcsec_from_a_reply_in_arcsec(self):
        item = dict(oid="ZTF99aaaaaaa", meanra=210.7742, meandec=54.2737, sigmara=0.05, sigmadec=0.03, ndet=6, step_id_corr="27.6.0")      # HAND-MADE
        with mock.patch.object(Q, "fetch", return_value=json.dumps({"items": [item]}).encode()), mock.patch.object(D, "sesame", side_effect=Q.SourceDown("SIMULATED")):
            d = D.build("ZTF99aaaaaaa", parts=("name",))
        self.assertAlmostEqual(d.get("pos_err_arcsec"), 0.156, delta=0.001)              # 0.042 stated, 0.15 of astrometry added


RUBIN_ID = "170000000000000001"          # HAND-MADE; ids of this size do not survive a float


def rubin_row(visit, band, mjd, flux, err=100.0, **kw):
    """One row as ALeRCE's Rubin light curve gives it (HAND-MADE; the field names are those of 2026-12-24)."""
    return dict(oid=int(RUBIN_ID), visit=2026110100000 + visit, detector=7, band=band, mjd=mjd, psfFlux=flux, psfFluxErr=err,
                band_map={"6": "u", "1": "g", "2": "r", "3": "i", "4": "z", "5": "y"}, **kw)


def rubin_reply():
    det = lambda *a, **k: rubin_row(*a, **{"reliability": 0.9, "psfFlux_flag": 0, "isDipole": False, **k})
    return dict(non_detections=[], detections=[det(1, 1, 61343.1, 900.0), det(2, 2, 61345.1, 2000.0), det(3, 2, 61346.1, 2100.0, pixelFlags_saturatedCenter=True),
                                               det(4, 3, 61347.1, 2500.0, reliability=0.1)],
                forced_photometry=[rubin_row(2, 2, 61345.1, 2050.0), rubin_row(3, 2, 61346.1, 2150.0), rubin_row(4, 3, 61347.1, 2550.0),
                                   rubin_row(5, 3, 61353.1721, 2780.0), rubin_row(6, 3, 61353.1725, -2532.0), rubin_row(7, 4, 61360.1, -120.0), rubin_row(8, 5, 61361.1, 50.0, err=0.0)])


class Rubin(Env):
    def test_names(self):
        for text in (f"LSST-AP-DO-{RUBIN_ID}", f"LSST-P-DO-{RUBIN_ID}", f"Rubin {RUBIN_ID}", RUBIN_ID, f"lsst {RUBIN_ID}"):
            p = D.parse_name(text)
            self.assertEqual((p["kind"], p["name"], D.lsst_id(text)), ("lsst", f"LSST-AP-DO-{RUBIN_ID}", RUBIN_ID), text)
        for text in (f"LSST-DP1-DO-{RUBIN_ID}", "2460395820115015002", "20210101", "SN 2011fe", "ZTF18abcdefg", "PSN J03333599-3607377"):       # a data preview, a ZTF alert id ...
            self.assertEqual(D.lsst_id(text), "", text)
        self.assertEqual(D.parse_name("1.7e+17")["kind"], "ambiguous")

    def test_fluxes(self):
        t, rep = D.rubin_fluxes(rubin_reply())
        self.assertEqual(list(zip(t.band, t.flux, t.kind)), [("lsstg", 900.0, "detection"), ("lsstr", 2050.0, "forced"), ("lssti", 2780.0, "forced"), ("lsstz", -120.0, "forced")])
        self.assertEqual((set(t.zp), rep["dropped_flag"], rep["dropped_reliability"], rep["dropped_failed"], rep["dropped_invalid"], rep["kept"]), ({31.4}, 1, 1, 1, 1, 4))
        r = rubin_reply()
        r["detections"].append(rubin_row(9, 2, 61362.1, -900.0, reliability=0.9))           # the template holds the supernova: negative fluxes are real then
        self.assertEqual(D.rubin_fluxes(r)[1]["dropped_failed"], 0)
        self.assertEqual(len(D.rubin_fluxes({})[0]), 0)

    def test_a_flux_of_exactly_zero_is_no_measurement(self):
        """Rubin sends psfFlux 0 with a normal error where a band has no difference image yet (29 of 5,988 real forced fluxes)."""
        r = dict(detections=[], forced_photometry=[rubin_row(1, 4, 61340.1, 0.0, 511.0, scienceFlux=60727.0), rubin_row(2, 4, 61341.1, 40.0, 500.0)])
        t, rep = D.rubin_fluxes(r)
        self.assertEqual((list(t.flux), rep["dropped_no_difference"], rep["kept"]), ([40.0], 1, 1))

    def test_a_failed_visit_is_told_by_the_others_of_its_night(self):
        def kept(night, seen=()):
            r = dict(detections=[rubin_row(i, 3, 61340.1 + i * 5e-4, f, reliability=0.9) for i, f in enumerate(night) if i in seen],
                     forced_photometry=[rubin_row(i, 3, 61340.1 + i * 5e-4, f) for i, f in enumerate(night)])
            t, rep = D.rubin_fluxes(r)
            self.assertEqual(rep["dropped_failed"] + rep["kept"], len(night))
            return list(t.flux)
        self.assertEqual(kept([5000.0, 5100.0, 80.0, 4900.0]), [5000.0, 5100.0, 4900.0])
        self.assertEqual(kept([6400.0, -70.0], seen=[0]), [6400.0])
        r = dict(detections=[rubin_row(1, 3, 61340.97, 6400.0)], forced_photometry=[rubin_row(1, 3, 61340.97, 6400.0), rubin_row(2, 3, 61341.42, -70.0), rubin_row(3, 3, 61341.97, -80.0)])
        self.assertEqual(list(D.rubin_fluxes(r)[0].flux), [6400.0, -80.0])                 # dusk and dawn are one night, the next dusk is not
        self.assertEqual(kept([6400.0, 70.0]), [6400.0, 70.0])                         # nobody can say which of the two failed
        self.assertEqual(kept([5000.0, 5100.0, 80.0], seen=[2]), [5000.0, 5100.0, 80.0])          # a visit with a detection stays
        self.assertEqual(kept([50000.0, 51500.0, 48500.0]), [50000.0, 51500.0, 48500.0])          # 15 sigma, but only 3 %: errors that are too small

    # HAND-MADE, in the form of 2026-12-24: an older and a newer version, and a classifier with another question
    CLASSES = [dict(classifier_name="stamp_classifier_rubin_beta", classifier_version=201, class_name="AGN", probability=0.97, ranking=1),
               dict(classifier_name="stamp_classifier_rubin_beta_2", classifier_version=202, class_name="SN", probability=0.67, ranking=1),
               dict(classifier_name="stamp_classifier_rubin_beta_2", classifier_version=202, class_name="AGN", probability=0.33, ranking=2),
               dict(classifier_name="stamp_sn_offnuclear_rubin_beta", classifier_version=901, class_name="SNoffnuclear", probability=1.0, ranking=1)]

    def lightcurve(self, dec=-5.0, year=2026, disc=61343.1, ids=(), objects=(dict(oid=int(RUBIN_ID), firstmjd=61343.1),)):
        from sncandler import lightcurves as L
        d = D.Dossier("SYNTHETIC")
        d.put("name", f"SN {year}A")
        d.put("discovery_mjd", disc, None, "MJD", "SYNTHETIC")
        d.extra["rubin"] = list(ids)
        with mock.patch.object(D, "alerce_objects", return_value=[]), mock.patch.object(D, "rubin_objects", return_value=list(objects)) as cone, \
                mock.patch.object(D, "rubin_lightcurve", return_value=rubin_reply()) as lc, mock.patch.object(L, "fit_salt", return_value=FITTED), \
                mock.patch.object(Q, "fetch", return_value=json.dumps(self.CLASSES).encode()):
            D._lightcurve(d, "", 36.9, dec, 0.03, 0.05, None, None, ("salt3", None), False)
        return d, cone, lc

    def test_the_step_finds_a_rubin_light_curve(self):
        d, cone, lc = self.lightcurve(ids=[RUBIN_ID])
        self.assertEqual((d.status("lightcurve"), d.get("lc_points"), d.get("rubin_ids")), (D.FOUND, 4, [f"LSST-AP-DO-{RUBIN_ID}"]))
        cone.assert_not_called()
        self.assertEqual(d.get("alerce_rubin_class"), "SN")
        self.assertIn("probability 0.67", d.values["alerce_rubin_class"]["note"])
        d, cone, lc = self.lightcurve()
        self.assertEqual((d.status("lightcurve"), d.get("lc_points"), lc.call_args.args[0]), (D.FOUND, 4, RUBIN_ID))
        d, cone, lc = self.lightcurve(objects=(dict(oid=int(RUBIN_ID), firstmjd=61000.0),))          # another event at this position, a year before
        lc.assert_not_called()
        self.assertEqual(d.status("lightcurve"), D.NONE)
        for kw in (dict(dec=60.0), dict(year=2019, disc=58600.0)):
            cone = self.lightcurve(**kw)[1]
            cone.assert_not_called()

    def test_a_table_of_rubin_sources_is_a_light_curve_file(self):
        path = Path(self.tmp.name) / "rubin.csv"                       # SYNTHETIC
        path.write_text("diaObjectId,visit,band,expMidptMJD,psfFlux,psfFluxErr,psfDiffFlux,psfDiffFluxErr\n"
                        f"{RUBIN_ID},1,g,61000.1,5000,100,900,110\n{RUBIN_ID},2,y,61001.1,6000,100,-20,110\n")
        t, src = D.read_lc(path)
        self.assertEqual((list(t.band), list(t.flux), list(t.flux_err), set(t.zp)), (["lsstg", "lssty"], [900, -20], [110, 110], {31.4}))         # not the flux with the host in it
        self.assertIn("Rubin", src)
        path.write_text("r:diaObjectId,r:midpointMjdTai,r:band,r:psfFlux,r:psfFluxErr\n" + f"{RUBIN_ID},61000.1,i,900,100\n")
        self.assertEqual(list(D.read_lc(path)[0].band), ["lssti"])
        for text, why in ((f"objectId,mjd,band,psfFlux,psfFluxErr\n{RUBIN_ID},61000.1,i,900,100\n", "psfDiffFlux"), (f"diaObjectId,band,psfDiffFlux,psfDiffFluxErr\n{RUBIN_ID},i,900,100\n", "time"),
                          (f"diaObjectId,midpointMjdTai,band,psfFlux,psfFluxErr\n{RUBIN_ID},61000.1,i,900,100\n{RUBIN_ID[:-1]}2,61000.1,i,900,100\n", "2 objects"), ("a,b\n1,2\n", "unknown light-curve format")):
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, why):
                D.read_lc(path)

    def test_tns_is_asked_for_the_bare_number_and_the_cds_is_not_asked(self):
        asked = []

        def tns(d, endpoint, data, refresh):
            asked.append(data)
            return []
        with mock.patch.object(D, "tns_ready", return_value=True), mock.patch.object(D, "_tns", tns), mock.patch.object(D, "sesame") as cds, \
                mock.patch.object(D, "rubin_objects", return_value=[dict(oid=int(RUBIN_ID), meanra=36.9, meandec=-5.1, sigmara=0.02, sigmadec=0.02, n_det=10)]):
            d = D.build(f"LSST-P-DO-{RUBIN_ID}", parts=("name",))
        self.assertEqual(asked, [{"internal_name": RUBIN_ID}])           # the bare number finds both forms
        cds.assert_not_called()
        self.assertEqual((d.get("ra"), d.get("dec"), d.get("name")), (36.9, -5.1, f"LSST-AP-DO-{RUBIN_ID}"))
        self.assertAlmostEqual(d.get("pos_err_arcsec"), 0.153, delta=0.001)


class SurveyNames(Env):
    def run_name(self, name, hits, cds=None):
        asked = []

        def tns(d, endpoint, data, refresh):
            asked.append(data)
            return hits if endpoint == "get/search" else dict(TNS_OBJ, objname=data["objname"], internal_names=name)
        with mock.patch.object(D, "tns_ready", return_value=True), mock.patch.object(D, "_tns", tns), \
                mock.patch.object(D, "sesame", side_effect=lambda n: {"SIMBAD": None, "NED": None, "_failed": []}) as cds:
            return D.build(name, parts=("name",)), asked, [c.args[0] for c in cds.call_args_list]

    def test_tns_is_asked_for_the_whole_name(self):
        """TNS alone finds the text anywhere in a name: PS15cy gave the supernova PS15cyi."""
        d, asked, _ = self.run_name("PS15cy", [])
        self.assertEqual(asked, [{"internal_name": "PS15cy", "internal_name_exact_match": "1"}])
        self.assertNotIn("iau_name", d.values)

    def test_a_transient_of_another_kind_in_simbad_keeps_its_position(self):
        for otype, known in (("ev", True), ("SN*", True), ("gB", True), ("G", False), ("evil", False)):
            r = dict(ra=242.37, dec=53.67, err_arcsec=0.1, otype=otype, sptype="", oname="PS1-99jh", aliases=[], z=None, z_err=None, z_qual="", z_ref="")
            with mock.patch.object(D, "sesame", return_value={"SIMBAD": r, "NED": None, "_failed": []}):
                d = D.build("PS1-99jh", parts=("name",))
            self.assertEqual(d.get("ra", None) is not None, known, otype)

    def test_a_survey_name_of_any_form_is_searched_on_tns(self):
        d, asked, cds = self.run_name("GOTO99un", [dict(objname="2099abc", prefix="SN")])
        self.assertEqual(asked[0], {"internal_name": "GOTO99un", "internal_name_exact_match": "1"})
        self.assertEqual((d.get("iau_name"), cds), ("SN 2099abc", ["GOTO99un", "SN 2099abc"]))
        self.assertEqual(self.run_name("SN 11fe", [])[1], [])                 # ambiguous: nobody is asked


class GrowingReply(Env):
    def test_an_old_reply_of_a_live_object_is_asked_again(self):
        import time, warnings
        now, calls = time.time() / 86400 + 40587, []

        def ask(url, params=None, check=None, *a, refresh=False, suffix="txt", **k):
            calls.append(refresh)
            if refresh and self.down:
                raise Q.SourceDown("SIMULATED")
            return self.body if not refresh else json.dumps({"detections": [{"mjd": now}], "new": 1}).encode()
        path = Path(self.tmp.name) / "api.alerce.online" / (__import__("hashlib").sha1(f"{D.ALERCE}/objects/X/lightcurve".encode()).hexdigest() + ".json")
        path.parent.mkdir()
        for last, age, down, fresh in ((now - 12, 10, False, True), (now - 12, 0.1, False, False), (now - 900, 10, False, False), (now - 12, 10, True, False)):
            self.body, self.down = json.dumps({"detections": [{"mjd": last}]}).encode(), down
            path.write_bytes(self.body)
            os.utime(path, (time.time() - age * 86400,) * 2)
            with mock.patch.object(Q, "fetch", ask), warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                self.assertEqual("new" in D.alerce_lightcurve("X"), fresh, (last, age, down))
            self.assertEqual(len(said), int(down))

    def test_an_empty_cone_is_asked_again_only_for_a_live_supernova(self):
        import hashlib, time
        p = {"ra": "10.000000", "dec": "5.000000", "radius": "2", "page_size": 20}
        path = Path(self.tmp.name) / "api.alerce.online" / (hashlib.sha1(f"{D.ALERCE}/objects/?{urllib.parse.urlencode(p)}".encode()).hexdigest() + ".json")
        path.parent.mkdir()
        path.write_bytes(b'{"items": []}')
        os.utime(path, (time.time() - 10 * 86400,) * 2)
        with mock.patch.object(Q, "fetch", return_value=b'{"items": []}') as ask:
            for live in (False, True):
                D.alerce_objects(ra=10.0, dec=5.0, live=live)
                self.assertEqual(ask.call_args.kwargs["refresh"], live)


class Names(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(D.parse_name("sn2014j")["iau"], "2014J")
        self.assertEqual(D.parse_name("2011fe")["name"], "SN 2011fe")
        self.assertEqual(D.parse_name("AT2019abc")["name"], "AT 2019abc")
        self.assertEqual(D.parse_name("2021aefx")["name"], "SN 2021aefx")
        self.assertEqual(D.parse_name("ztf18ABCDEFG")["name"], "ZTF18abcdefg")
        self.assertEqual(D.parse_name("ASASSN-14lp")["kind"], "asassn")
        for typed, name in (("PS1-10jh", "PS1-10jh"), ("ps1 10jh", "PS1-10jh"), ("PS15cyi", "PS15cyi"), ("iptf13bvn", "iPTF13bvn"), ("PTF11kly", "PTF11kly")):
            self.assertEqual(D.parse_name(typed)["name"], name)          # archives know these names in this form only
        self.assertEqual(D.parse_name("SN 11fe")["kind"], "ambiguous")
        self.assertEqual(D.parse_name("M101")["kind"], "other")

    def test_numbers_keep_the_error_precision(self):
        self.assertEqual(D.round_err(0.123456, 0.0123), (0.123, 0.012))
        self.assertEqual(D.fmt(10.4987, 0.113, "dex"), "10.50 ± 0.11 dex")
        self.assertIn("no error given", D.fmt(0.529944))
        self.assertEqual(D.fmt(58878.0853, None, "MJD", none_text=""), "58878.09 MJD")


class Choices(unittest.TestCase):
    def test_missing_user_redshifts_do_not_override_a_measurement(self):
        sn = dict(value=.12, source="SYNTHETIC", err=.001)
        host = dict(klass="firm", zspec=.05, state="no_transient_z", src="SDSS")
        for value in (-99., -.005, np.nan):
            user = dict(value=value, err=.01)
            self.assertEqual(D.choose_redshift([sn], user=user), (sn, []))
            self.assertEqual(D.choose_redshift([], host, user)[0]["value"], .05)
            self.assertEqual(D.choose_redshift([], user=user), (None, []))
        for value in (-.0003, 0.):
            self.assertEqual(D.choose_redshift([sn], user=dict(value=value))[0]["value"], value)

    def test_a_host_without_a_redshift_comparison_cannot_replace_a_valid_sn_measurement(self):
        sn = dict(value=.12, source="SYNTHETIC", err=.001)
        host = dict(klass="firm", zspec=.05, state="no_transient_z", src="SDSS")
        self.assertEqual(D.choose_redshift([sn], host)[0], sn)

    def test_an_incomplete_position_does_not_displace_valid_one(self):
        pos = [dict(src="bad", ra=10., dec=None), dict(src="good", ra=10., dec=0.)]
        self.assertEqual(D.choose_position(pos)[0]["src"], "good")

    def test_heliocentric_inputs_and_uncertainty_are_preserved(self):
        sn = dict(value=.045, err=None, source="SIMBAD", kind="SN")
        user = dict(value=.0187654321, err=.00315)
        choice, dis = D.choose_redshift([sn], user=user)
        self.assertEqual(choice["value"], user["value"])
        self.assertIn("user", " ".join(dis))
        self.assertEqual(D.choose_redshift([sn], host=dict(klass="firm", src="GLADE", zspec=None))[0], sn)
        # SYNTHETIC: missing archive values must not drive time dilation or hide a disagreement.
        sn2 = dict(sn, value=-.0001, err=-99)
        choice, _ = D.choose_redshift([dict(sn, value=-99), sn2])
        self.assertEqual((choice["value"], choice["err"]), (-.0001, None))
        self.assertEqual(sn2["err"], -99)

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
    def test_alert_signs_and_ids_survive_missing_values(self):
        # SYNTHETIC: pandas would cast isdiffpos to float, treating 1.0 as negative, and round large candidate IDs.
        ids = [10**18 + 1, 10**18 + 2, None, None, None, None, None]
        values = [(1, "False"), (1, "0"), (0, False), (None, False), ("???", False), ("t", True), ("f", False)]
        det = [dict(mjd=59000.0 + i, fid=1, magpsf=18.0, sigmapsf=0.05, isdiffpos=sign, drb=0.99, candid=ids[i], dubious=dub)
               for i, (sign, dub) in enumerate(values)]
        t, rep = D.alert_fluxes({"detections": det})
        self.assertEqual(t.mjd.tolist(), [59000, 59001, 59002, 59006])
        self.assertEqual(t.candid.tolist()[:2], [str(x) for x in ids[:2]])
        self.assertEqual(np.sign(t.flux).tolist(), [1, 1, -1, -1])
        self.assertEqual((rep["dropped_sign"], rep["dropped_dubious"]), (2, 1))
        t, rep = D.alert_fluxes({"detections": [dict(r, dubious=False) for r in det[:4]]})
        self.assertEqual(np.sign(t.flux).tolist(), [1, 1, -1])
        det = [dict(r, candid="") for r in det[:3]]
        t, rep = D.alert_fluxes({"detections": det + [dict(det[0], magpsf=None)]})
        self.assertEqual((len(t), rep["dropped_invalid"]), (3, 1))
        self.assertEqual(sum(v for k, v in rep.items() if k != "detections"), rep["detections"])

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
        t["usable"] = t.band != "ztfr"
        self.assertFalse(D.coverage(t, 59000., .05)[0])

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
    def test_refresh_reaches_the_host_measurements(self):
        from sncandler import hostcard
        seen = []

        def observe(*args):
            seen.append(getattr(Q._LOCAL, "refresh", False))

        with mock.patch.object(hostcard, "body", observe), mock.patch.object(hostcard, "spectra", observe), \
                mock.patch.object(D, "_host", return_value=hostcard.given_host(150., 0., "SYNTHETIC")):
            for at_host in (True, False):
                D.build("SYNTHETIC", 150., 0., z=.05, at_host=at_host, parts=("host", "hostspec"), refresh=True)
                self.assertFalse(getattr(Q._LOCAL, "refresh", False))
        self.assertEqual(seen, [True] * 4)

    def test_a_ztf_id_is_matched_exactly(self):
        items = [dict(oid=f"ZTF99aaaaaa{x}", meanra=10.+i, meandec=5.) for i, x in enumerate("ab")]
        with mock.patch.object(D, "alerce_objects", return_value=items), mock.patch.object(Q, "fetch", fake_fetch(sesame=SESAME_NONE)):
            d = D.build("ZTF99aaaaaab", parts=("name",))
            self.assertEqual(d.get("ra"), 11.)

    def test_parts_and_refresh_apply_to_the_name_and_dust_steps(self):
        called = []

        def fetch(url, *a, **kw):
            called.append((url, kw.get("refresh") or getattr(Q._LOCAL, "refresh", False)))
            return fake_fetch()(url, *a, **kw)
        with mock.patch.object(Q, "fetch", fetch):
            d = D.build("SN 2011fe", refresh=True, parts=("name",))
        self.assertTrue(called and all("sesame" in url and refreshed for url, refreshed in called), called)
        self.assertEqual(d.status("dust"), D.NOT_ASKED)
        self.assertNotIn("ebv_sf11", d.values)

    def test_z_and_dust_are_not_rounded_before_a_fit(self):
        from sncandler import frames, hostcard
        z, ze, ebv = .00123456789, .000651, .01456789
        zc = frames.zcmb(z, 168., -7.)
        for dust in (False, True):
            with mock.patch.object(Q, "irsa_ebv", return_value={"sfd": ebv / .86, "sf11": ebv}) as getdust, \
                    mock.patch.object(hostcard, "body") as body:
                d = D.build("SYNTHETIC", 168., -7., z=z, z_err=ze, at_host=True, parts=("host", "dust") if dust else ("host",))
                self.assertEqual(getdust.call_count, int(dust))
                self.assertEqual(body.call_args.args[4:6], (z, zc))
                self.assertEqual((d.get("z"), d.err("z")), (z, ze))
                self.assertAlmostEqual(d.err("z_cmb"), ze * (1 + zc) / (1 + z), places=14)
                if dust:
                    self.assertEqual(d.get("ebv_sf11"), ebv)
        with mock.patch.object(Q, "irsa_ebv", return_value={"sfd": ebv / .86, "sf11": ebv}), mock.patch.object(D, "_lightcurve") as light:
            d = D.build("SYNTHETIC", 168., -7., z=z, z_err=ze, parts=("dust", "lightcurve"))
            self.assertEqual(light.call_args.args[4:6], (z, ebv))

    def test_bad_given_position_or_redshift_rejected_before_queries(self):
        with mock.patch.object(Q, "fetch", fake_fetch()):
            for kw in [dict(ra=12.), dict(dec=5.), dict(ra=17., dec=97.), dict(ra=-5., dec=9.), dict(z=-9.), dict(z=-.005), dict(z=.1, z_err=-.1)]:
                with self.assertRaises(ValueError, msg=kw):
                    D.build("SYNTHETIC", **kw)

    def test_invalid_discovery_date_keeps_the_other_resolvers(self):
        obj = dict(TNS_OBJ, discoverydate="None", internal_names="")
        with mock.patch.object(Q, "fetch", fake_fetch()), mock.patch.object(D, "tns_post", return_value=obj), mock.patch.object(D, "tns_ready", return_value=True):
            d = D.build("SN 2011fe", parts=("name",))
        self.assertTrue(np.isfinite(d.get("ra")))
        self.assertEqual(d.values["z"]["source"], "SIMBAD")
        self.assertNotIn("discovery_mjd", d.values)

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

        for payload in (dict(id_code=403, id_message=f"SIMULATED refusal {secret}"), [], dict(id_code=200, data={"error": "SIMULATED"})):
            with mock.patch.dict(os.environ, env), mock.patch("urllib.request.urlopen", urlopen), mock.patch.object(D, "_tns_wait"), \
                    mock.patch.object(Reply, "read", return_value=json.dumps(payload).encode()):
                with self.assertRaises(Q.SourceDown) as e:
                    D.tns_post("get/object", {"objname": "2099xyz"}, refresh=True)
                self.assertNotIn(secret, str(e.exception))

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
    def test_public_flags_and_last_proprietary_utc_day(self):
        """SYNTHETIC TNS rows include text nulls and false flags, as well as a FITS-only spectrum."""
        import calendar
        from sncandler import services
        d = D.Dossier("SYNTHETIC")
        rows = [dict(public="0", asciifile="private.txt"),
                dict(public=1, end_prop_period="2026-10-10", asciifile="later.txt"),
                dict(public=1, end_prop_period="None", asciifile="None", fitsfile="public.fits"),
                dict(public=1, end_prop_period="bad", asciifile="unknown.txt")]
        d.extra["tns"] = {"spectra": rows}
        now = calendar.timegm((2026, 10, 10, 23, 59, 59))
        with mock.patch.object(D.time, "time", return_value=now), mock.patch.object(services, "wiserep_spectra", return_value=pd.DataFrame({"public": []})), \
                mock.patch.object(D, "tns_file", side_effect=Q.SourceDown("SIMULATED")) as download:
            D._spectra(d, 0.02, None, True, False)
        self.assertEqual([r["public"] for r in d.get("spectra_tns")], [False, False, True, False])
        download.assert_called_once_with("public.fits", False)

    def test_tns_files_named_alike_are_not_the_same_spectrum(self):
        import io
        urls = [f"{D.TNS}/synthetic/{i}/spectrum.fits" for i in range(2)]
        with mock.patch.object(D, "tns_ready", return_value=True), mock.patch.object(D, "_tns_agent", return_value="SYNTHETIC"), \
                mock.patch.object(D, "_tns_wait"), mock.patch.object(Q, "shared_until"), \
                mock.patch("urllib.request.urlopen", side_effect=[io.BytesIO(b"SYNTHETIC A"), io.BytesIO(b"SYNTHETIC B")]) as read:
            a, b = [D.tns_file(url) for url in urls]
            self.assertEqual((a[0], b[0]), (b"SYNTHETIC A", b"SYNTHETIC B"))
            self.assertEqual(a[1].suffix, ".fits")
            self.assertEqual(D.tns_file(urls[0]), a)
            self.assertEqual(read.call_count, 2)

    def test_error_responses_are_not_saved_as_tns_spectra(self):
        import io
        with mock.patch.object(D, "tns_ready", return_value=True), mock.patch.object(D, "_tns_agent", return_value="SYNTHETIC"), \
                mock.patch.object(D, "_tns_wait"), mock.patch.object(Q, "shared_until"), \
                mock.patch("urllib.request.urlopen", side_effect=[io.BytesIO(b""), io.BytesIO(b'{"error":"SYNTHETIC"}')]):
            for _ in range(2):
                with self.assertRaises(Q.SourceDown):
                    D.tns_file(f"{D.TNS}/synthetic/example.dat")
        self.assertFalse(list(Path(self.tmp.name).rglob("*.dat")))

    def test_wiserep_does_not_mix_nearby_events(self):
        from sncandler import services
        w = pd.DataFrame([dict(spec_id=i, objid=i, name=f"SN 2099{c}", mjd=60000.0 + i, instrument="SYNTHETIC", group="g", public=True)
                          for i, c in enumerate(["A", "B"])])
        d = D.Dossier("SYNTHETIC")
        d.put("ra", 10.0); d.put("dec", 5.0)
        with mock.patch.object(services, "wiserep_spectra", return_value=w), mock.patch.object(services, "wiserep_download") as files:
            D._spectra(d, 0.01, 60000.0, True, False)
        files.assert_not_called()
        self.assertNotIn("spectra_wiserep", d.values)
        self.assertIn("SN 2099A", " ".join(d.notes))
        self.assertIn("SN 2099B", " ".join(d.notes))

    def test_an_iau_name_works_without_tns(self):
        from sncandler import services
        w = pd.DataFrame([dict(spec_id=i, objid=i, name=f"SN 2099{c}", mjd=60000.0 + i, instrument="SYNTHETIC", group="g", public=True)
                          for i, c in enumerate(["A", "B"])])
        d = D.Dossier("SYNTHETIC")
        d.put("name", "SN 2099B"); d.put("ra", 10.0); d.put("dec", 5.0)
        with mock.patch.object(services, "wiserep_spectra", return_value=w) as search:
            rows, table = D._wiserep_rows(d, 0.01, 60000.0, False)
        search.assert_called_once_with(name="SN 2099B", refresh=False)
        self.assertEqual([r["spec_id"] for r in rows], [1])
        self.assertEqual(table.spec_id.tolist(), [1])

    def test_failure_of_tns_is_not_erased_by_another_name_resolver(self):
        d = D.Dossier("SYNTHETIC")
        d.ask("name", "TNS", D.FAILED, "SIMULATED")
        d.ask("name", "SIMBAD", D.FOUND)
        D._tns_rows(d, 0.03, None)
        self.assertEqual(d.status("spectra"), D.FAILED)

    def test_wiserep_fills_what_tns_lacks(self):
        """HAND-MADE listings: same time and instrument are measured once, independent spectra survive on the same night."""
        from sncandler import services
        d = D.Dossier("X")
        d.put("iau_name", "SN 2099a"); d.put("ra", 10.0); d.put("dec", 5.0)
        d.extra["tns"] = {"spectra": [{"jd": 2400000.5 + 60000, "public": 1, "asciifile": "a.txt", "instrument": {"name": "A"}}]}
        w = pd.DataFrame([dict(spec_id=1, mjd=60000.01, instrument="A", group="g", public=True), dict(spec_id=2, mjd=60003.0, instrument="B", group="g", public=True),
                          dict(spec_id=3, mjd=60001.0, instrument="C", group="g", public=False), dict(spec_id=4, mjd=60000.01, instrument="D", group="g", public=True)])
        got = []

        def download(t, refresh=False):
            got.extend(int(i) for i in t.spec_id)
            return [(r, None, "SIMULATED: no file") for r in t.to_dict("records")]
        with mock.patch.object(services, "wiserep_spectra", lambda **k: w), mock.patch.object(services, "wiserep_download", download), \
                mock.patch.object(D, "tns_file", side_effect=Q.SourceDown("SIMULATED failure")):
            D._spectra(d, 0.01, 60000.0, True, False)
        self.assertEqual(got, [2, 4])
        self.assertEqual([r["spec_id"] for r in d.get("spectra_wiserep")], [1, 2, 4])
        st = {(a["service"], a["status"]) for a in d.asked}
        self.assertIn(("WISeREP", D.FOUND), st)
        self.assertIn(("TNS spectrum file", D.FAILED), st)

    def test_redshift_uncertainty_and_unrounded_phase_reach_the_velocity(self):
        from sncandler import services, snspec
        z, ze = .05, .003
        item = dict(spec_id=1, mjd=60000 + 5.04 * (1 + z), instrument="SYNTHETIC", group="g", public=True)
        spec = pd.DataFrame(dict(wave_obs=[5500., 6500.], flux=1., err=.01))
        spec.attrs["medium"] = "vacuum"
        m = dict(v=12000., v_err=900., v_err_rec=950., pew=75., reason="", flags="res_default")
        with mock.patch.object(services, "wiserep_spectra", return_value=pd.DataFrame([item])), \
                mock.patch.object(services, "wiserep_download", return_value=[(item, spec, "SYNTHETIC")]), \
                mock.patch.object(snspec, "measure_line", return_value=m) as measure, mock.patch.object(D, "_lightcurve", return_value=60000.):
            d = D.build("SYNTHETIC", 10., 8., z=z, z_err=ze, spectra=True, parts=("lightcurve", "spectra"))
        self.assertEqual(measure.call_args.kwargs["z_err"], ze)
        self.assertAlmostEqual(measure.call_args.kwargs["phase"], 5.04)
        self.assertNotIn("si6355_v_at_max", d.values)  # 5.04 d is outside the 5 d calibration
        self.assertIn("res_default", d.get("spectra_measured")[0]["si_flags"])
        self.assertEqual(d.get("spectra_measured")[0]["medium"], "vacuum")

    def test_no_phase_correction_with_an_unknown_velocity_error(self):
        d, _ = self.choose([60000.], {0: (10900., np.nan)}, t_peak=60000., unstable=(0,))
        self.assertNotIn("si6355_v_at_max", d.values)
        self.assertEqual(len(d.get("spectra_measured")), 1)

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

        def measure(wave, flux, err, z, line, medium, phase, z_err=0.0):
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

    def test_vacuum_wavelengths_match_the_air_velocity_marker(self):
        from sncandler import snspec
        d = self.dossier("sn")
        s = d.extra["sn_spectra"][0][1]
        s.attrs["medium"] = "vacuum"
        first = D._clean_spectrum(s.wave_obs, s.flux)[0][0]
        fig, _ = self.draw(d, False)
        self.assertAlmostEqual(fig.axes[0].lines[0].get_xdata()[0], snspec.rest_wave(first, .01, "vacuum"))

    def test_axes_use_calibrated_fluxes_for_both_scale_and_peak_date(self):
        from sncandler import lightcurves as L
        d = self.dossier("lc")
        t = d.extra["lc"].assign(zpsys="SYNTHETIC")
        t.loc[0, "flux"] *= 10                     # raw maximum at row 0, physical maximum near MJD 59000
        d.extra["lc"] = t
        scale = pd.Series(np.where(t.index == 0, 0.01, 2.0), index=t.index)
        with mock.patch.object(L, "ab_flux_scale", return_value=scale):
            fig, _ = self.draw(d, False)
        x, y = fig.axes[0].lines[0].get_data()
        self.assertEqual(float(x[0]), t.mjd.iloc[0] - t.mjd.iloc[np.argmax(t.flux * scale)])
        np.testing.assert_allclose(np.asarray(y, float), (t.flux * scale)[t.band == "ztfg"] * 0.36308)

    def test_missing_calibration_only_omits_the_light_curve(self):
        from sncandler import lightcurves as L
        with mock.patch.object(L, "ab_flux_scale", side_effect=ValueError("SYNTHETIC unknown passband")):
            fig, text = self.draw(self.dossier("lc", "sn"), False)
        self.assertEqual(len(fig.axes), 1)
        self.assertIn("SYNTHETIC unknown passband", text)
        self.assertIn("Si II 6355", text)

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
        self.assertEqual(json.loads(paths[0].read_text())["notes"], d.notes)


class FitSalt(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("sncosmo") and importlib.util.find_spec("iminuit"), "requires sncandler[salt]")
    def test_errors_of_every_parameter(self):
        """SYNTHETIC light curve from the model itself: t0 recovered within its error, cov_fit agrees with cov."""
        import sncosmo
        m = sncosmo.Model("salt2", effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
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

    def test_bad_user_file_never_falls_back_to_alerts(self):
        path = Path(self.tmp.name) / "SYNTHETIC.csv"
        path.write_text("not,a,light,curve\n")
        with mock.patch.object(D, "alerce_objects", return_value=[]) as cone, mock.patch.object(D, "alerce_lightcurve", return_value={}) as alerts, \
                mock.patch.object(D, "alerce_class", return_value=[]):
            for oid in ("", "ZTF99aaaaaaa"):
                d = D.Dossier("SYNTHETIC")
                D._lightcurve(d, oid, 10., 5., 0.03, 0.05, path, None, ("salt3", None), False)
                self.assertEqual(d.status("lightcurve"), D.FAILED)
                self.assertIn("unknown light-curve format", d.card())
            cone.assert_not_called()
            alerts.assert_not_called()

    def test_a_cone_cannot_assign_a_light_curve_from_another_event(self):
        items = [dict(oid=f"ZTF99aaaaaa{x}", meanra=10.0 + i / 3600, meandec=5.) for i, x in enumerate("ab")]
        with mock.patch.object(D, "alerce_objects", return_value=items) as cone, mock.patch.object(D, "alerce_lightcurve", return_value={}) as alerts, \
                mock.patch.object(D, "rubin_objects", return_value=[]), \
                mock.patch.object(D, "alerce_class", return_value=[]):
            for name in ("SN 2009A", "SN 2099A"):  # SYNTHETIC: before alerts, then two distinct IDs next to one another
                d = D.Dossier("SYNTHETIC")
                d.put("name", name)
                D._lightcurve(d, "", 10., 5., 0.03, 0.05, None, None, ("salt3", None), False)
                self.assertNotIn("ztf_name", d.values)
            self.assertEqual(cone.call_count, 1)
            alerts.assert_not_called()
            self.assertTrue(all(r["oid"] in d.card() for r in items))

    def test_a_cone_match_alone_does_not_mean_photometry_was_found(self):
        obj = dict(oid="ZTF99aaaaaaa", meanra=10., meandec=5.)
        for reply, want in ((Q.SourceDown("timeout after 404 ms"), D.FAILED), (Q.SourceDown("HTTP Error 404: Not Found"), D.NONE), ({}, D.NONE)):
            with mock.patch.object(D, "alerce_objects", return_value=[obj]), mock.patch.object(D, "alerce_lightcurve", side_effect=[reply]), \
                    mock.patch.object(D, "rubin_objects", return_value=[]), \
                    mock.patch.object(D, "alerce_class", return_value=[]):
                d = D.Dossier("SYNTHETIC")
                D._lightcurve(d, "", 10., 5., 0.03, 0.05, None, None, ("salt3", None), False)
                self.assertEqual(d.status("lightcurve"), want)

    def test_a_peak_known_to_no_better_than_half_a_magnitude_is_not_a_peak(self):
        from sncandler import lcparams as LP
        p = LP.peak(np.arange(6.), np.arange(6.) + 1, np.ones(6), 0.03, zp=25.0)
        p.update(reason="nonpositive_draws_at_15", bracketed=True, t_max_mjd=59000.0, t_max_err=10.0, peak_mag=15.3, peak_mag_err=1.9, dm15=np.nan, dm15_err=np.nan)
        with mock.patch.object(LP, "peak", return_value=p):
            d, r = self.step(curve())
        self.assertFalse({"peak_mag_ztfg", "t_max_ztfg"} & set(r))
        self.assertEqual(r["peak_mag_ztfg_rejected"], 15.3)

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

    def test_system_labels_for_native_and_mixed_peaks(self):
        t = curve().assign(zpsys="Vega")
        t.loc[0, "zpsys"] = "ab"
        d, row = self.step(t)
        self.assertNotIn("peak_mag_ztfg", row)         # the GP cannot pool native zero points of two systems
        self.assertIn("mixed", row["peak_quality_ztfg"])
        self.assertIn("vega", d.values["peak_mag_ztfr"]["note"].lower())
        self.assertEqual(set(d.extra["lc"].zpsys.str.lower()), {"vega", "ab"})
        self.assertEqual(row["salt_quality"], "ok")  # SALT itself handles per-row systems
        t.loc[0, "zpsys"] = None
        d, row = self.step(t)
        self.assertEqual(d.status("lightcurve"), D.FAILED)
        self.assertIn("missing zpsys", d.card())
        self.assertNotIn("salt_quality", row)

    def test_native_systems_do_not_share_a_baseline(self):
        empty = pd.DataFrame(dict(mjd=58300 + 3.0 * np.arange(30), band="ztfg", flux=-3., flux_err=1., zp=25., zpsys="SYNTHETIC"))
        other = curve().assign(zpsys="ab")
        self.assertEqual(D.zero_level(pd.concat([empty, other], ignore_index=True)), ("", True))

    def test_baseline_rows_do_not_count_and_shared_errors_follow_the_zero_point(self):
        from sncandler import lcparams
        t = curve().assign(is_baseline=False, baseline_err=15., group=lambda x: x.band)
        t.loc[0, "is_baseline"] = True
        t.loc[1, "zp"] = 27.5
        t.loc[1, ["flux", "flux_err", "baseline_err"]] *= 10.
        with mock.patch.object(lcparams, "peak", wraps=lcparams.peak) as peak:
            d, r = self.step(t)
        self.assertEqual(r["lc_points"], len(t) - 1)
        self.assertIn("baseline 1", d.values["lc_points"]["note"])
        g = d.extra["lc"].query("band == 'ztfg'")
        np.testing.assert_allclose(g.flux_err.iloc[:2], [250., 25.])
        C = peak.call_args_list[0].kwargs["flux_cov"]
        np.testing.assert_allclose(C, 20.**2 * np.eye(len(g)) + 15.**2)
        sample = t[(t.mjd - 59000).between(-9, 9)].copy()
        sample["is_baseline"] = sample.mjd < 59000
        self.assertFalse(D.coverage(sample, 59000., 0.03)[0])

    def test_mismatched_ipac_position_rejected(self):
        from sncandler import lightcurves as L
        path = Path(self.tmp.name) / "SYNTHETIC.csv"
        path.write_text("sindex,filter,forcediffimflux\n")
        report = dict(groups=[], rows=20, kept=20, lost_codes={})
        with mock.patch.object(L, "read_ztf_forced", return_value=(12., 5., None)), \
                mock.patch.object(L, "clean_ztf_forced", return_value=(curve(), report)):
            d, row = self.step(path, discovery=58990.)
        self.assertEqual(d.status("lightcurve"), D.FAILED)
        self.assertIn("position", d.card())
        self.assertNotIn("salt_quality", row)

    def test_salt_metadata_and_covariance_are_reproducible(self):
        C = np.array([[1., 0.94, -0.719], [0.94, 1.2, -0.6], [-0.719, -0.6, 1.]]) * 1e-7
        fit = FITTED | dict(cov=C, t0_other=[59020.], chi2_prob=1.5e-6, model="salt3", model_version="SYNTHETIC-1", sncosmo_version="SYNTHETIC-2",
                            first_phase=-15.05, last_phase=29., n_eligible=85, n_outside_phase=2, n_missing_phase=0)
        d, r = self.step(curve(), fit)
        np.testing.assert_array_equal(np.asarray(json.loads(r["salt_cov_mB_x1_c"])), C)
        self.assertIn("SYNTHETIC-1", r["salt_model"])
        self.assertIn("SYNTHETIC-2", r["salt_model"])
        self.assertEqual(r["salt_chi2_prob"], 1.5e-6)
        self.assertEqual((r["salt_first_phase"], r["salt_last_phase"], r["salt_n_eligible"], r["salt_n"]), (-15.05, 29., 85, fit["n"]))
        self.assertEqual((r["salt_n_outside_phase"], r["salt_n_missing_phase"]), (2, 0))
        self.assertIn("2 points outside", d.card())
        self.assertEqual(d.get("salt_t0_other"), [59020.])

    def test_numeric_band_names_are_labels(self):
        _, row = self.step(curve(bands=["001", "002"]))
        self.assertIn("peak_mag_001", row)
        self.assertIn("peak_mag_002", row)
        mapping = {"001": "ztfg", "002": "ztfr"}
        d = D.build("SYNTHETIC", 10., 5., lc=Path(self.tmp.name) / "lc.csv", band_map=mapping, parts=("lightcurve",))
        self.assertIn("peak_mag_ztfg", d.values)
        self.assertEqual(d.as_dict()["input"]["band_map"], mapping)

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
    def test_the_adopted_redshift_and_uncertainty_come_from_the_same_galaxy_spectrum(self):
        from sncandler import hosts as H
        # SYNTHETIC: a transient spectrum is nearer than the independent galaxy spectrum.
        t = pd.DataFrame(dict(ra=[150., 150.0001], dec=0., z=[.0508, .05], z_err=[.003, .0001],
                              sep=[0., .36], pedigree=["sn_targeted_site_fibre", "independent"]))
        for first, want in (("sn_targeted_site_fibre", .0001), ("independent", None)):
            t.loc[0, "pedigree"] = first
            tables = {"desi": t}
            result = Q.decide_tables(150., 0., .05, tables, extra_votes=[H.Vote("SURVEY", 150., 0.)])
            with mock.patch.object(Q, "find_host", return_value=(result, {}, tables)):
                hd = D._host(D.Dossier("SYNTHETIC"), 150., 0., .05, .001, .1, False)
            self.assertEqual(hd["zspec_err"], want)     # a median has no single quoted uncertainty

    def test_a_transient_spectrum_at_the_host_centre_is_not_an_independent_redshift(self):
        from sncandler import hostcard
        t = pd.DataFrame(dict(sep=[0., .4], z=[.08, .05], z_err=[.002, -.1], pedigree=["sn_targeted_site_fibre", "independent"]))
        with mock.patch.object(Q, "desi_redshifts", return_value=t), mock.patch.object(Q, "sdss_redshifts", return_value=pd.DataFrame()), \
                mock.patch.object(Q, "vizier_redshifts", return_value=pd.DataFrame()), mock.patch.object(hostcard, "body"):
            d = D.build("SYNTHETIC", 150., 0., at_host=True, parts=("host",))
        self.assertEqual(d.get("z"), .05)
        self.assertIsNone(d.err("z", None))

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
    def test_a_row_redshift_does_not_borrow_the_overridden_redshifts_error(self):
        src = Path(self.tmp.name) / "names.csv"
        src.write_text("name,z,z_err\nA,.01,\nB,.02,.0001\nC,,\n")
        with mock.patch.object(D, "build", side_effect=lambda name, **kw: D.Dossier(name)) as build:
            D.run_list(src, self.tmp.name, z=.03, z_err=.005)
        self.assertEqual([(c.kwargs["z"], c.kwargs.get("z_err")) for c in build.call_args_list],
                         [(.01, None), (.02, .0001), (.03, .005)])

    def test_bad_lists_and_missing_galaxy_positions_fail_before_any_lookup(self):
        src = Path(self.tmp.name) / "names.csv"
        malformed = ("", "   # no objects\n", "id,ra,dec\nA,12,3", "name;ra;dec\nA;12;3", "NAME,Name\nA,B",
                     "name,z,Z\nA,.1,.2", "name,ra\nA,", "name,z\n  ,.1", "name,z\nA,1,.1", "name,z\nA",
                     "name,ra,dec\nA,12,3\nB", "A\nB,12,3", "A\nname\tz\nB\t.1", "name\nA\nB\t12\t3",
                     "id;ra;dec\nA;12;3", "NAME RA DEC\nA 12 3", "name,ra\tdec\nA,12\t3")
        with mock.patch.object(D, "build", side_effect=lambda name, **kw: D.Dossier(name)) as build:
            for body in malformed:
                with self.subTest(body=body), self.assertRaises(ValueError):
                    src.write_text(body)
                    D.run_list(src, self.tmp.name)
            src.write_text("name,ra,dec\nA,12,3\nB,,\n")
            with self.assertRaisesRegex(ValueError, "B.*at.host"):
                D.run_list(src, self.tmp.name, at_host=True)
            build.assert_not_called()

    def test_quoted_headers_and_ids_stay_intact(self):
        src = Path(self.tmp.name) / "names.csv"
        src.write_text('\ufeff # SYNTHETIC\n"Name",z,comments\n"Object, A",.04,ok\n001,,abc\nNA,,abc\n')
        self.assertEqual(D.table_rows(src), [dict(name="Object, A", z=.04), dict(name="001"), dict(name="NA")])
        src.write_text("name\tra\tdec\nObject A\t12:30:00\t-02:45:00\n")
        self.assertEqual(D.table_rows(src), [dict(name="Object A", ra=187.5, dec=-2.75)])
        src.write_text("name,ra,dec\n")
        self.assertEqual(D.table_rows(src), [])       # a valid empty selection can clear a previous summary

    def test_csv_cells_hold_whole_machine_readable_lists(self):
        d = D.Dossier("SYNTHETIC")
        rows = [dict(id=i, name="SYNTHETIC") for i in range(40)]
        d.put("spectra_wiserep", rows)
        self.assertEqual(json.loads(d.row()["spectra_wiserep"]), rows)

    def test_one_light_curve_cannot_be_assigned_to_a_list_of_objects(self):
        src = Path(self.tmp.name) / "names.csv"
        src.write_text("name,ra,dec\nSYNTHETIC,12,1\nSYNTHETIC,13,1\n")
        with mock.patch.object(D, "build", return_value=D.Dossier("SYNTHETIC")) as build:
            with self.assertRaisesRegex(ValueError, "light curve"):
                D.run_list(src, self.tmp.name, lc="one.csv")
            build.assert_not_called()

    def test_degree_marked_ra_is_not_in_hours(self):
        self.assertAlmostEqual(D._cell("12°30'00\"", "ra", "SYNTHETIC"), 12.5)
        self.assertAlmostEqual(D._cell("12:30:00", "ra", "SYNTHETIC"), 187.5)
        with self.assertRaises(ValueError):
            D._cell("12h30m00s", "dec", "SYNTHETIC")

    def test_host_inputs_preserve_threshold_sides_and_errors_in_json_and_csv(self):
        d = D.Dossier("SYNTHETIC")
        for x in (10.004, 9.996):
            d.put("host_logm", x, .11301, "log10 Msun", "TEST")
            d.put("host_p_host", .94999961, source="TEST")
            self.assertEqual(d.get("host_logm"), x)
            self.assertEqual(d.err("host_logm"), .11301)
            dd = json.loads(json.dumps(d.as_dict(), allow_nan=False))
            self.assertEqual(D.flat(dd)["host_logm"] > 10., x > 10.)
            self.assertEqual(D.flat(dd)["host_logm"] >= 10., x >= 10.)
            self.assertLess(D.flat(dd)["host_p_host"], .95)
            self.assertEqual(D.fmt(x, .11301), "10.00 ± 0.11")

    def test_json_card_row_and_resume(self):
        d = D.Dossier("SN test")
        d.put("ra", 10.123456789, None, "deg", "TEST")
        d.put("host_logm", 10.4987, 0.113, "log10 Msun", "TEST")
        d.put("bad", float("nan"))
        d.ask("host", "NED", D.FAILED, "SIMULATED timeout")
        d.ask("host", "Legacy Surveys", D.FOUND, "")
        dd = json.loads(json.dumps(d.as_dict(), allow_nan=False))
        self.assertEqual(dd["values"]["host_logm"], {"value": 10.4987, "err": 0.113, "unit": "log10 Msun", "source": "TEST", "note": ""})
        self.assertNotIn("bad", dd["values"])
        self.assertEqual(dd["steps"]["host"], D.FOUND)
        r = D.flat(dd)
        self.assertEqual((r["host_logm"], r["host_logm_err"], r["failed_services"]), (10.4987, 0.113, "NED"))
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

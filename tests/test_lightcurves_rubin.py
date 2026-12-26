"""Offline tests of the Rubin and Roman side of lightcurves: reader, passbands, many visits per night, faint curves, light in the reference
image, response to the redshift.  Every light curve and table here is SYNTHETIC; column names are the official ones.
Run: python -m pytest -q tests/test_lightcurves_rubin.py"""
import importlib.util, json, sys, tempfile, unittest, warnings
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import lightcurves as L

SALT = importlib.util.find_spec("sncosmo") and importlib.util.find_spec("iminuit")
T0, Z = 61000.3, 0.05
OID = 170000000000000001          # ids of this size do not survive a float


def source(visit, band, mjd, flux, **kw):
    """One DiaSource with the fields of an alert that the reader looks at."""
    return dict(diaSourceId=OID + 7 + visit, diaObjectId=OID, visit=2026110100000 + visit, band=band, midpointMjdTai=mjd, psfFlux=flux, psfFluxErr=100.0,
                scienceFlux=flux + 5000, scienceFluxErr=101.0, reliability=0.9, isDipole=False, psfFlux_flag=False, pixelFlags_saturatedCenter=False,
                templateMjdMin=60800.0, templateMjdMean=60810.0, templateMjdMax=60820.0) | kw


def forced(visit, band, mjd, flux, **kw):
    return dict(diaForcedSourceId=OID + 9000 + visit, diaObjectId=OID, visit=2026110100000 + visit, band=band, midpointMjdTai=mjd, psfFlux=flux, psfFluxErr=100.0,
                scienceFlux=flux + 5000, scienceFluxErr=101.0, timeWithdrawnMjdTai=None) | kw


class ReadLsst(unittest.TestCase):
    det = [source(1, "g", 61001.1, 900.0), source(2, "r", 61002.1, 2000.0), source(3, "i", 61003.1, 3000.0, pixelFlags_saturatedCenter=True), source(4, "i", 61004.1, 3100.0, reliability=0.1)]
    fp = [forced(2, "r", 61002.1, 2050.0), forced(3, "i", 61003.1, 3050.0), forced(4, "i", 61004.1, 3080.0), forced(5, "z", 61005.1, 0.0), forced(6, "z", 61006.1, -120.0), forced(7, "y", 61007.1, 50.0, psfFluxErr=0.0)]

    def check(self, got):
        t, rep = got
        self.assertEqual(list(zip(t.band, t.flux, t.kind)), [("lsstg", 900.0, "detection"), ("lsstr", 2050.0, "forced"), ("lsstz", -120.0, "forced")])
        self.assertEqual((set(t.zp), rep["time_scale"], rep["flux_column"]), ({31.4}, "tai", "psfFlux"))
        self.assertEqual([rep["dropped_" + k] for k in ("flag", "reliability", "no_difference", "invalid", "failed", "no_time")], [1, 1, 1, 1, 0, 0])
        self.assertEqual((rep["kept"], rep["merged"]), (3, 1))
        return t

    def test_the_forms_of_one_light_curve(self):
        packet = dict(diaSourceId=1, diaSource=self.det[-1], prvDiaSources=self.det[:-1], prvDiaForcedSources=self.fp, diaObject=dict(diaObjectId=OID))
        t = self.check(L.read_lsst(packet))
        self.assertEqual(list(t.visit), ["2026110100001", "2026110100002", "2026110100006"])
        self.assertEqual(t.template_mjd_max.fillna(-1).tolist(), [60820.0, 60820.0, -1.0])
        self.check(L.read_lsst([dict(packet, diaSource=self.det[0], prvDiaSources=None), packet]))                 # the history is repeated in every packet
        fink = lambda rows: [{"f:fink_science_version": "9", **{"r:" + k: v for k, v in r.items()}} for r in rows]          # noqa: E731
        self.check(L.read_lsst(dict(detections=fink(self.det), forced_photometry=fink(self.fp))))
        no_visit = [{k: v for k, v in r.items() if k != "r:visit"} for r in fink(self.det)]                         # Fink's detections do not name the visit
        self.check(L.read_lsst(dict(detections=no_visit, forced_photometry=fink(self.fp))))
        names = {"1": "g", "2": "r", "3": "i", "4": "z", "5": "y", "6": "u"}
        alerce = lambda rows: [{**{k: v for k, v in r.items() if k != "midpointMjdTai"}, "mjd": r["midpointMjdTai"], "oid": OID, "band_map": names,             # noqa: E731
                                "band": int(next(k for k, v in names.items() if v == r["band"]))} for r in rows]
        self.check(L.read_lsst(dict(detections=alerce(self.det), forced_photometry=alerce(self.fp), non_detections=[])))

    def test_a_reference_image_of_another_camera_is_counted(self):
        t, rep = L.read_lsst([source(1, "g", 61001.1, 900.0, mixedInstruments=True), source(2, "g", 61002.1, 950.0, mixedInstruments=False)])
        self.assertEqual((len(t), rep["mixed_instruments"]), (2, 1))

    def test_one_table_and_files(self):
        t, rep = L.read_lsst(pd.DataFrame(self.fp))
        self.assertEqual((list(t.flux), rep["dropped_no_difference"], rep["dropped_invalid"]), ([2050.0, 3050.0, 3080.0, -120.0], 1, 1))
        self.assertEqual(len(L.read_lsst(self.det)[0]), 2)
        with tempfile.TemporaryDirectory() as d:
            for name, write in (("a.csv", lambda p: pd.DataFrame(self.fp).to_csv(p, index=False)), ("a.csv.gz", lambda p: pd.DataFrame(self.fp).to_csv(p, index=False)),
                                ("a.json", lambda p: Path(p).write_text(json.dumps(dict(forced_photometry=self.fp)))),
                                *([("a.parquet", lambda p: pd.DataFrame(self.fp).to_parquet(p))] if importlib.util.find_spec("pyarrow") else [])):
                path = Path(d) / name
                write(path)
                got = L.read_lsst(path)[0]
                self.assertEqual((list(got.flux), got.visit[0]), (list(t.flux), "2026110100002"), name)
            with self.assertRaisesRegex(ValueError, "fastavro"):
                L.read_lsst(Path(d) / "a.avro")

    def release(self, **kw):
        """ForcedSourceOnDiaObject of DP1 and DP2: psfFlux is the flux on the image itself, and there is no time."""
        n = 4
        return pd.DataFrame(dict(diaObjectId=[-OID] * n, visit=[2025060100000 + i for i in range(n)], detector=1, band=list("griz"), psfDiffFlux=[100.0, 200.0, 300.0, 400.0], psfDiffFluxErr=10.0,
                                 psfFlux=5000.0, psfFluxErr=12.0, psfDiffFlux_flag=[False, True, False, False], invalidPsfFlag=False, pixelFlags_bad=[False, False, True, False]) | kw)

    def test_release_tables_give_the_difference_flux_and_take_the_time_from_the_visits(self):
        visits = pd.DataFrame(dict(visit=[2025060100000, 2025060100001, 2025060100002], expMidptMJD=[60850.1, 60850.2, 60850.3], band=list("gri")))
        t, rep = L.read_lsst(self.release(), visits)
        self.assertEqual((list(t.flux), list(t.mjd)), ([100.0], [60850.1]))
        self.assertEqual((rep["flux_column"], rep["dropped_flag"], rep["dropped_no_time"], rep["kept"]), ("psfDiffFlux", 2, 1, 1))
        with self.assertRaisesRegex(ValueError, "Visit table"):
            L.read_lsst(self.release())
        joined = self.release().merge(visits.drop(columns="band"), on="visit")
        self.assertEqual(L.read_lsst(joined)[1]["kept"], 1)
        low = self.release(psfDiffFlux=[-900.0, -800.0, -700.0, 5.0], psfDiffFlux_flag=False, pixelFlags_bad=False)          # the reference image holds the supernova
        self.assertEqual(L.read_lsst(low, visits)[1]["dropped_failed"], 0)

    def test_a_flux_with_the_host_in_it_is_refused(self):
        with self.assertRaisesRegex(ValueError, "psfDiffFlux"):
            L.read_lsst(self.release().drop(columns=["psfDiffFlux", "psfDiffFluxErr"]).assign(expMidptMJD=60850.0))
        with self.assertRaisesRegex(ValueError, "host galaxy"):
            L.read_lsst(pd.DataFrame(self.fp).drop(columns=["psfFlux", "psfFluxErr"]))
        with self.assertRaisesRegex(ValueError, "not a Rubin light curve"):
            L.read_lsst(dict(a=1))

    def test_ids_stay_exact(self):
        two = pd.concat([pd.DataFrame(self.fp), pd.DataFrame(self.fp).assign(diaObjectId=OID + 1, psfFlux=1.0)], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "2 objects"):
            L.read_lsst(two)
        self.assertEqual(L.read_lsst(two, obj=OID)[0].flux.max(), 3080.0)                      # its neighbour differs in the last digit only
        self.assertEqual(L.read_lsst(two, obj=str(OID + 1))[0].flux.max(), 1.0)
        self.assertEqual(L.read_lsst(two, obj=[OID, OID + 1])[1]["merged"], 5)
        with self.assertRaisesRegex(ValueError, "not in the table"):
            L.read_lsst(two, obj=OID + 2)
        with self.assertRaisesRegex(ValueError, "float"):
            L.read_lsst(two.assign(diaObjectId=two.diaObjectId.astype(float)))
        self.assertEqual(len(L.read_lsst({})[0]), 0)

    def test_dp2_offsets_are_applied_once(self):
        t = pd.DataFrame(dict(mjd=1.0, band=["lsstu", "lssti"], flux=100.0, flux_err=1.0, zp=31.4))
        self.assertTrue(np.allclose(L.dp2_ab(t).zp, [31.4 - 0.071, 31.4 + 0.011]))            # m_AB = m_obs - offset
        for bad in (L.dp2_ab(t), t.assign(band="ztfg"), t.assign(zpsys="vega")):
            with self.assertRaises(ValueError):
                L.dp2_ab(bad)


class Nights(unittest.TestCase):
    def test_nights_are_counted_from_their_first_visit(self):
        self.assertEqual(L.night_labels([5.3, 5.0, 6.1, 6.0, 9.0]).tolist(), [0, 0, 1, 1, 2])
        every = np.arange(0, 30, 1 / 48)                               # half-hour cadence without a gap is not one night
        self.assertEqual(len(np.unique(L.night_labels(every))), 58)
        t = pd.DataFrame(dict(mjd=every, band="ztfr", flux=100.0 + every, flux_err=1.0, zp=25.0))
        n = L.nightly(t)
        self.assertEqual(len(n), 58)
        self.assertLess(np.abs(n.flux - 100 - n.mjd).max(), 1e-9)


@unittest.skipUnless(SALT, "requires sncandler[salt]")
class Salt(unittest.TestCase):
    """The truth is SALT2 itself in ZTF bands: no download beyond what the other tests need."""

    def curve(self, visits=1, step=4.0, seed=0, noise=0.02, quoted=1.0, scale=1.0, bands=("ztfg", "ztfr"), **par):
        m = L._salt_model("salt2", None, Z, 0.0, "f99", 3.1)
        m.set(**dict(t0=T0, x0=1e-3 * scale, x1=0.3, c=0.05) | par)
        rng, out = np.random.default_rng(seed), []
        for b in bands:
            t = (T0 + np.arange(-14, 42, step) + rng.uniform(0, step))[:, None] + np.arange(visits) * 40 / 86400
            f = m.bandflux(b, t.ravel(), 25.0, "ab")
            e = np.full(f.size, noise * 1e-3 / 1e-3 * m.bandflux(b, T0, 25.0, "ab") / scale)
            out.append(pd.DataFrame(dict(mjd=t.ravel(), band=b, flux=f + rng.normal(0, e), flux_err=quoted * e, zp=25.0)))
        return pd.concat(out, ignore_index=True)

    @staticmethod
    def fit(t, z=Z, **kw):
        return L.fit_salt(t, z, 0.0, model="salt2", **kw)

    def test_visits_of_a_night_share_the_model_error(self):
        one = self.curve()
        a, b = self.fit(one), self.fit(one, night=0)
        self.assertEqual((a["x1"], a["chi2"], a["cov"].tolist()), (b["x1"], b["chi2"], b["cov"].tolist()))          # nothing changes for one visit per night
        self.assertTrue(np.isnan(a["visit_scatter"]))
        many = self.curve(visits=15)
        shared, alone, mean = self.fit(many), self.fit(many, night=0), self.fit(L.nightly(many))
        e = lambda r: np.sqrt(np.diag(r["cov"]))                       # noqa: E731
        self.assertTrue(np.all(np.abs(e(shared) / e(mean) - 1) < 0.1), e(shared) / e(mean))
        self.assertGreater(e(shared)[1], 1.25 * e(alone)[1])                 # SALT2-T23 has small errors here; with salt3 the ratio is 2
        self.assertEqual((shared["n"], shared["n_nights"], shared["quality"]), (len(many), len(one), "ok"))
        self.assertAlmostEqual(shared["visit_scatter"], 1.0, delta=0.12)
        self.assertGreater(self.fit(self.curve(visits=15, quoted=0.5))["visit_scatter"], 1.7)

    def test_the_covariance_block(self):
        m = L._salt_model("salt2", None, Z, 0.0, "f99", 3.1)
        m.set(t0=T0, x0=1e-3, x1=0.3, c=0.05)
        t, b = T0 + np.array([0, 0.01, 0.02, 3, 3.01]), np.array(["ztfg", "ztfr", "ztfg", "ztfg", "ztfr"])
        R = m._bandflux_rcov(b, t)
        m.night = 0
        old = m._bandflux_rcov(b, t)
        self.assertTrue(np.array_equal(np.diag(R), np.diag(old)))
        self.assertAlmostEqual(R[0, 2] / R[0, 0], 1.0, 3)              # same filter and night: fully shared
        self.assertEqual((R[0, 1], R[0, 3], R[1, 4]), (0.0, old[0, 3], old[1, 4]))
        self.assertGreater(np.linalg.eigvalsh(R).min(), -1e-12)

    def test_one_long_night_is_no_light_curve(self):
        t = pd.concat([self.curve(visits=30, step=100.0, seed=s) for s in (1,)], ignore_index=True)          # SYNTHETIC: 30 visits per band in one night
        r = self.fit(t)
        self.assertFalse(r["converged"])
        self.assertIn("nights", r["reason"])
        few = self.fit(self.curve(visits=4, step=18.0))
        self.assertIn("few_points", few["quality"] if few["converged"] else "few_points")
        with self.assertRaises(ValueError):
            self.fit(t, night=2)

    def test_detectors_of_one_filter_are_one_band(self):
        import sncosmo
        for f, s, dw in (("f901", 1, 0), ("f901", 2, 30), ("f902", 1, 0)):                       # made-up filters inside SALT2
            w = np.arange(4000.0, 5000.0, 10) + dw + (1500 if f == "f902" else 0)
            sncosmo.register(sncosmo.Bandpass(w, np.exp(-0.5 * ((w - w.mean()) / 200) ** 2), name=f"roman::{f}::sca{s:02d}"), name=f"roman::{f}::sca{s:02d}", force=True)
        two = self.curve(bands=("roman::f901::sca01", "roman::f901::sca02"))
        self.assertIn("one band", self.fit(two)["reason"])
        self.assertTrue(self.fit(self.curve(bands=("roman::f901::sca01", "roman::f901::sca02", "roman::f902::sca01")))["converged"])
        m = L._salt_model("salt2", None, Z, 0.0, "f99", 3.1)
        m.set(t0=T0, x0=1e-3)
        R = m._bandflux_rcov(np.array(["roman::f901::sca01", "roman::f901::sca02", "roman::f902::sca01"]), T0 + np.array([0, 4.0, 8.0]))
        self.assertGreater(R[0, 1], 0)                                  # the constant part, one per filter
        self.assertEqual(R[0, 2], 0)

    def test_a_faint_curve_starts_only_on_request(self):
        t = self.curve(scale=1.0, noise=0.4, step=2.0, seed=4)
        t = t[t.flux < 5 * t.flux_err].reset_index(drop=True)
        self.assertIn("5 sigma", self.fit(t)["reason"])
        r = self.fit(t, faint=True)
        self.assertTrue(r["converged"], r["reason"])
        self.assertGreater(r["start_snr"], 5)
        self.assertLess(abs(r["t0"] - T0), 4 * r["t0_err"])
        self.assertTrue(self.fit(t, faint=True, t0=T0 + 1)["converged"])
        rng = np.random.default_rng(1)
        empty = self.fit(t.assign(flux=rng.normal(0, t.flux_err)), faint=True)
        self.assertFalse(empty["converged"])
        self.assertIn("no supernova", empty["reason"])
        bright = self.curve()
        self.assertEqual(self.fit(bright)["x1"], self.fit(bright, faint=True)["x1"])          # nothing changes where a point has 5 sigma
        self.assertIn("below -5 sigma", self.fit(bright.assign(flux=-bright.flux.abs()))["reason"])

    def test_old_lsst_passbands_are_named(self):
        import sncosmo
        fake = lambda w: mock.Mock(wave_eff=w)                         # noqa: E731
        with mock.patch.object(sncosmo, "get_bandpass", side_effect=lambda b: fake({"lsstg": 4826.85, "lsstr": 6221.48, "lssti": 7700.0}[b])):
            v = L.passband_versions(["lsstg", "lsstr", "lssti", "ztfg", "f158"])
        self.assertEqual((v["lsstg"], v["lsstr"]), ("LSST v1.1 (2016)", "LSST v1.9"))
        self.assertIn("unknown", v["lssti"])
        self.assertEqual(set(v), {"lsstg", "lsstr", "lssti", "f158"})
        L._warn_once.cache_clear()
        with mock.patch.object(L, "passband_versions", return_value={"ztfg": "LSST v1.1 (2016)"}), self.assertWarnsRegex(UserWarning, "2016"):
            self.fit(self.curve())
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self.assertEqual(self.fit(self.curve())["passbands"], {})

    def test_official_curves_are_registered_under_their_own_names(self):
        import sncosmo
        from sncandler import query
        w = np.arange(300.0, 1100.1, 0.1)
        lsst = ("# Version 1.9\n# Wavelength(nm)  Throughput(0-1)\n" + "\n".join(f"{a:.1f} {0.5 * (450 <= a <= 550):.3f}" for a in w)).encode()
        cols = "Wave, F062, F087, F106, F129, F158, F184, F146, F213, Prism, Grism_1stOrder, Grism_0thOrder"
        x = np.arange(0.4, 2.6, 0.001)
        roman = ("# %ECSV 1.0\n# Effective area for Roman (m^2)\n# schema: astropy-2.0\n" + cols + "\n" +
                 "\n".join(f"{a:10.3f}," + ",".join(f"{2.0 * (0.9 < a < 1.2):10.4f}" for _ in range(11)) for a in x)).encode()

        def fetch(url, params, check, **kw):
            body = lsst if "throughputs" in url else roman
            self.assertEqual((check(body), check(b"<html>not found") != ""), ("", True))
            return body
        with mock.patch.object(query, "fetch", side_effect=fetch) as asked:
            a, b = L.lsst_bands(), L.roman_bands([3])
        self.assertEqual((a["lsstg"], b["f106", 3], len(b), asked.call_count), ("lsst1.9.2::g", "roman::f106::sca03", 8, 7))
        g, y = sncosmo.get_bandpass(a["lsstg"]), sncosmo.get_bandpass(b["f106", 3])
        self.assertTrue(4490 < g.minwave() < 4510 and 5490 < g.maxwave() < 5510 and 10400 < y.wave_eff < 10600)
        self.assertEqual(L.passband_versions([a["lsstg"], b["f106", 3]]), {a["lsstg"]: "LSST v1.9.2", b["f106", 3]: "Roman, effective area v8 (2024-03-01) of the detector"})

    def test_light_in_the_reference_image(self):
        clean = self.curve(noise=0.01)
        m = L._salt_model("salt2", None, Z, 0.0, "f99", 3.1)
        m.set(t0=T0, x0=1e-3, x1=0.3, c=0.05)
        for lo, hi, light in ((-17.0, -12.0, True), (-300.0, -200.0, False)):
            t = clean.assign(template_mjd_min=T0 + lo, template_mjd_max=T0 + hi)
            t.loc[t.index[::3], ["template_mjd_min", "template_mjd_max"]] = np.nan                   # forced fluxes carry no dates
            for b in ("ztfg", "ztfr"):
                t.loc[t.band == b, "flux"] -= m.bandflux(b, np.linspace(T0 + lo, T0 + hi, 50), 25.0, "ab").mean()
            r, truth = self.fit(t), self.fit(clean)
            q = L.template_light(t, r)
            self.assertEqual(("template_light" in r["quality"], q["share"] > 0.01), (light, light))
            self.assertEqual(r["template_share"] > 0.01, light)
            for k, tol in (("mB", 0.03), ("x1", 0.2), ("c", 0.02)):
                self.assertAlmostEqual(q["corrected"][k], truth[k], delta=tol, msg=f"{k} {lo}")
            if light:
                self.assertLess(q["bias"]["x1"], -0.3)                  # what was wrong before
            else:
                self.assertLess(abs(q["bias"]["x1"]), 0.03)
        self.assertIn("no dates", L.template_light(clean, truth)["reason"])
        self.assertTrue(np.isnan(truth["template_share"]))
        self.assertIn("converged fit", L.template_light(t, dict(converged=False))["reason"])

    def test_response_to_the_redshift(self):
        t = self.curve(noise=0.01, seed=2)
        r = L.salt_z_response(t, Z, 0.0, dz=0.01, model="salt2")
        self.assertTrue(r["ok"], r["reason"])
        self.assertTrue(np.all(np.abs(r["dy_dz"] - r["dy_dz_refit"]) < [0.15, 1.5, 0.15]), (r["dy_dz"], r["dy_dz_refit"]))
        self.assertLess(r["dy_dz"][2], -0.5)                             # a redshift too high makes the supernova too blue
        self.assertLess(abs(r["z_lc"] - Z), 3 * r["z_lc_err"])
        full = L.fit_salt_photoz(t, Z + 0.02, 0.02, 0.0, model="salt2")
        fast = L.salt_z_response(t, Z + 0.02, 0.0, z_err=0.02, model="salt2")["photoz"]
        for i, k in enumerate(("z", "mB", "x1", "c")):
            self.assertLess(abs(fast[k] - full[k]), 0.3 * np.sqrt(full["cov_z"][i, i]), k)
        self.assertLess(np.abs(np.sqrt(np.diag(fast["cov_z"]) / np.diag(full["cov_z"])) - 1).max(), 0.25)
        with self.assertRaises(ValueError):
            L.salt_z_response(t, Z, 0.0, z_err=0.0)
        self.assertFalse(L.salt_z_response(t.iloc[:3], Z, 0.0, model="salt2")["ok"])

    def test_every_redshift(self):
        t, zp, e = self.curve(noise=0.01, seed=2), Z + 0.02, 0.02
        s = L.salt_redshift_scan(t, zp, e, 0.0, model="salt2")
        self.assertTrue(s["ok"], s["reason"])
        self.assertTrue(len(s["z"]) == len(s["lnl"]) == len(s["y"]) == len(s["cov"]) > 8 and np.all(np.diff(s["z"]) > 0) and s["lnl"].max() == 0)
        i = int(np.argmin(np.abs(s["z"] - zp)))                          # at z_phot it is fit_salt, on the points that stay in the model
        same = L.fit_salt(t, s["z"][i], 0.0, model="salt2")
        self.assertTrue(np.all(np.abs(s["y"][i] - [same["mB"], same["x1"], same["c"]]) < 0.3 * np.sqrt(np.diag(same["cov"]))))
        self.assertLess(np.abs(np.sqrt(np.diag(s["cov"][i]) / np.diag(same["cov"])) - 1).max(), 0.15)
        full = L.fit_salt_photoz(t, zp, e, 0.0, model="salt2")           # a well observed curve has one narrow peak: there both ways agree
        self.assertLess(abs(s["z_best"] - full["z"]), 0.3 * full["z_err"])
        self.assertLess(abs((s["z_high"] - s["z_low"]) / 2 / full["z_err"] - 1), 0.25)
        self.assertLess(abs(s["z_best"] - Z), 4 * full["z_err"])
        wide = L.salt_redshift_scan(t, zp, 1.0, 0.0, model="salt2")                 # the photometric redshift of a faint host: no band is left at z = 4
        self.assertTrue(wide["ok"], wide["reason"])
        self.assertGreater(len(wide["bands"]), 1)
        self.assertLess(wide["z"].max(), 2)
        self.assertIn("points", L.salt_redshift_scan(t.iloc[:3], zp, e, 0.0, model="salt2")["reason"])
        for bad in ((zp, 0.0), (np.nan, e), (-0.1, e)):
            with self.assertRaises(ValueError):
                L.salt_redshift_scan(t, *bad, 0.0, model="salt2")


def test_simulated_files_without_fluxes_say_so(tmp_path):
    from astropy.table import Table
    head = tmp_path / "S_HEAD.FITS"
    Table(dict(SNID=["1"], PTROBS_MIN=[1], PTROBS_MAX=[2])).write(head)
    Table(dict(MJD=[1.0, 2.0], BAND=["g", "r"], SIM_MAGOBS=[20.0, 21.0])).write(tmp_path / "S_PHOT.FITS")
    try:
        L.SnanaFits(head).lightcurve(0)
    except ValueError as e:
        assert "true magnitudes" in str(e)
    else:
        raise AssertionError("no error")


if __name__ == "__main__":
    unittest.main()

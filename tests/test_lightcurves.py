"""Offline tests of lightcurves: SALT fits, forced-photometry cleaning, readers.  Every light curve and file here is SYNTHETIC.
Run: python -m pytest -q tests/test_lightcurves.py"""
import gzip, importlib.util, json, pickle, sys, tempfile, unittest, unittest.mock
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import lightcurves as L

T0, Z, EBV = 59000.3, 0.05, 0.03


@unittest.skipUnless(importlib.util.find_spec("sncosmo") and importlib.util.find_spec("iminuit"), "requires sncandler[salt]")
class FitSalt(unittest.TestCase):
    """The truth is the SALT2 model itself, so whatever goes wrong here is the fit's own doing."""

    @classmethod
    def setUpClass(cls):
        import sncosmo
        cls.m = sncosmo.Model("salt2", effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])

    def curve(self, bands=("ztfg", "ztfr"), first=-14, last=42, step=4, seed=0, noise=0.02, quoted=1.0, **par):
        self.m.set(**dict(z=Z, mwebv=EBV, t0=T0, x0=1e-3, x1=0.3, c=0.05) | par)
        rng, out = np.random.default_rng(seed), []
        for b in bands:
            t = T0 + np.arange(first, last, step) + rng.uniform(0, step)
            f = self.m.bandflux(b, t, 25.0, "ab")
            e = np.hypot(noise * f.max(), 0.01 * f)
            out.append(pd.DataFrame(dict(mjd=t, band=b, flux=f + rng.normal(0, e), flux_err=quoted * e, zp=25.0)))
        return pd.concat(out, ignore_index=True)

    def fit(self, t, **kw):
        return L.fit_salt(t, Z, EBV, model="salt2", **kw)

    @staticmethod
    def salt3_surface(folder, jump=20, low=1e-16):
        """SYNTHETIC SALT3 surface: a smooth pulse, and a table of variances (all positive) that falls from (6 %)^2 to `low`, almost nothing, at day `jump`."""
        import sncosmo
        p, w = np.arange(-20.0, 51.0), np.arange(2000.0, 9250.0, 50.0)
        P, W = np.meshgrid(p, w, indexing="ij")
        m0 = 1e-3 * np.exp(-0.5 * (P / (8 + 0.004 * (W - 3000) * (P > 0) + 4 * (P > 0))) ** 2) * np.exp(-0.5 * ((W - 4300) / 1500) ** 2) + 1e-7
        m1 = 0.004 * np.abs(P) * m0
        v = np.where(P < jump, (0.06 * 1e-3) ** 2, low)
        for name, a in (("template_0", m0), ("template_1", m1), ("lc_variance_0", v), ("lc_variance_1", v * 1e-4), ("lc_covariance_01", v * 0)):
            np.savetxt(Path(folder) / f"salt3_{name}.dat", np.column_stack([P.ravel(), W.ravel(), a.ravel()]), fmt="%.8g")
        np.savetxt(Path(folder) / "salt3_color_dispersion.dat", np.column_stack([w, np.full(w.size, 0.02)]))
        (Path(folder) / "salt3_color_correction.dat").write_text("4\n-0.5\n0.8\n-0.3\n0.05\nSalt2ExtinctionLaw.version 1\n"
                                                                 "Salt2ExtinctionLaw.min_lambda 2800\nSalt2ExtinctionLaw.max_lambda 7000\n")
        return sncosmo.SALT3Source(modeldir=str(folder), name="synthetic-salt3", version="1")

    def test_salt3_repair_does_not_depend_on_what_sncosmo_writes(self):
        """Once sncosmo puts its floor on the relative variance (its issue 434), the repair must return the same numbers. Up to 0.11.0 it scaled
        sncosmo's own value: such a point would then get an error of 1 per cent, with the public salt3-nir surface instead of 7 to 14."""
        import sncosmo
        with tempfile.TemporaryDirectory() as folder:
            source = self.salt3_surface(folder, low=1e-10)
        band, day = sncosmo.get_bandpass("ztfg"), np.arange(-15.0, 45.0, 0.1)
        bad = source._model["LCRV00"](day, band.wave_eff)[:, 0] < 0
        today = L._salt_source(source)._bandflux_rvar_single(band, day)
        self.assertGreater((bad & (today > 3e-4)).sum(), 3)                    # above the floor of (1 %)^2

        def upstream(self, band, phase, theirs=sncosmo.SALT3Source._bandflux_rvar_single):
            return np.where(bad, 1e-4, theirs(self, band, phase))
        with unittest.mock.patch.object(sncosmo.SALT3Source, "_bandflux_rvar_single", upstream):
            np.testing.assert_array_equal(L._salt_source(source)._bandflux_rvar_single(band, day), today)

    def test_a_folder_with_a_salt3_surface(self):
        """A surface outside sncosmo, plain or .gz as SNANA ships it: the fit, and the functions that build the model again from the result."""
        import sncosmo
        with tempfile.TemporaryDirectory() as folder:
            source = self.salt3_surface(folder)
            m = sncosmo.Model(source, effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
            m.set(z=Z, mwebv=EBV, t0=T0, x0=1e-3, x1=0.5, c=0.05)
            rng, out = np.random.default_rng(2), []
            for b in ("ztfg", "ztfr"):
                t = T0 + np.arange(-14, 42, 2.0)
                f = m.bandflux(b, t, 25.0, "ab")
                out.append(pd.DataFrame(dict(mjd=t, band=b, flux=f + rng.normal(0, 0.01 * f.max(), t.size), flux_err=0.01 * f.max(), zp=25.0)))
            d = pd.concat(out, ignore_index=True)
            r = L.fit_salt(d, Z, EBV, model=folder)
            given = L.fit_salt(d, Z, EBV, model=source)
            self.assertTrue(r["converged"], r["reason"])
            np.testing.assert_allclose([r[k] for k in ("mB", "x1", "c")], [given[k] for k in ("mB", "x1", "c")], atol=1e-6)
            self.assertEqual(r["model"], str(Path(folder).resolve()))
            z = L.salt_z_response(d, Z, EBV, model=folder)
            self.assertTrue(z["ok"], z["reason"])
            self.assertTrue(np.isfinite(z["dy_dz"]).all())
            for f in list(Path(folder).glob("*.dat")):
                Path(f"{f}.gz").write_bytes(gzip.compress(f.read_bytes()))
                f.unlink()
            self.assertEqual(L.fit_salt(d, Z, EBV, model=Path(folder))["x1"], r["x1"])
            Path(folder, "salt3_template_1.dat.gz").unlink()
            with self.assertRaisesRegex(ValueError, "salt3_template_1.dat not found"):
                L.fit_salt(d, Z, EBV, model=folder)
        with self.assertRaisesRegex(ValueError, "no complete SALT3 surface"):
            L.fit_salt(d, Z, EBV, model="./no_such_folder")

    def test_salt3_variance_that_interpolates_below_zero(self):
        """Beside a jump the interpolated variance is negative. sncosmo gave such a point an error of 1e12 times its flux; the fit then had chi2 = 0,
        chi2_prob = 1 and quality 'ok' at any parameters (public salt3-nir surface: most SNe with a band bluer than 3200 A at rest)."""
        import sncosmo
        with tempfile.TemporaryDirectory() as folder:
            source = self.salt3_surface(folder)
        fixed, band = L._salt_source(source), sncosmo.get_bandpass("ztfg")
        self.assertIs(type(source), sncosmo.SALT3Source)                       # the caller's source is not touched
        day = np.arange(-15.0, 45.0, 0.1)
        before, after = (x._bandflux_rvar_single(band, day) for x in (source, fixed))
        bad = source._model["LCRV00"](day, band.wave_eff)[:, 0] < 0            # x1 = 0
        self.assertGreater(bad.sum(), 3)
        np.testing.assert_array_equal(after[~bad], before[~bad])
        near = np.interp(day[bad], day[~bad], before[~bad])
        self.assertTrue(np.all((after[bad] >= 1e-4) & (after[bad] < 4 * near + 1e-4)), (after[bad], near))
        m = sncosmo.Model(source, effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
        m.set(z=Z, mwebv=EBV, t0=T0, x0=1e-3, x1=0.5, c=0.05)
        rng, out = np.random.default_rng(1), []
        for b in ("ztfg", "ztfr"):
            t = np.sort(np.r_[T0 + np.arange(-14, 42, 4) + 0.3, T0 + (1 + Z) * day[bad][:3]])
            f = m.bandflux(b, t, 25.0, "ab")
            e = 0.02 * f.max()
            out.append(pd.DataFrame(dict(mjd=t, band=b, flux=f + rng.normal(0, e, t.size), flux_err=e, zp=25.0)))
        r = L.fit_salt(pd.concat(out, ignore_index=True), Z, EBV, model=source)
        self.assertTrue(r["converged"], r["reason"])
        self.assertGreater(r["chi2"], 0.3 * r["ndof"])
        self.assertLess(np.sqrt(r["cov"][0, 0]), 0.1)
        self.assertLess(abs(r["x1"] - 0.5), 4 * np.sqrt(r["cov"][1, 1]))
        self.assertLess(np.sqrt(r["cov"][1, 1]), 2.0)

    def test_photometric_redshift_enters_the_covariance(self):
        """SYNTHETIC curves fitted at a redshift that is off by one error of 0.03 (1 + z): fixed, the colour is wrong by many of its errors."""
        import sncosmo
        m = sncosmo.Model("salt2", effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
        z, rng = 0.3, np.random.default_rng(4)
        m.set(z=z, mwebv=EBV, t0=T0, x0=1e-4, x1=0.3, c=0.05)
        out = []
        for b in ("desg", "desr", "desi", "desz"):
            t = T0 + np.arange(-18, 55, 5.0) + rng.uniform(0, 5)
            f = m.bandflux(b, t, 31.4, "ab")
            e = 0.01 * f.max()
            out.append(pd.DataFrame(dict(mjd=t, band=b, flux=f + rng.normal(0, e, t.size), flux_err=e, zp=31.4)))
        t, sz = pd.concat(out, ignore_index=True), 0.03 * (1 + z)
        for sign in (-1, 1):
            zp = z + sign * sz
            fixed = L.fit_salt(t, zp, EBV, model="salt2")
            free = L.fit_salt_photoz(t, zp, sz, EBV, model="salt2")
            self.assertGreater(abs(fixed["c"] - 0.05), 2.5 * np.sqrt(fixed["cov"][2, 2]))
            self.assertEqual(free["quality"], "ok", free["reason"])
            self.assertLess(free["z_err"], 0.6 * sz)
            for k, true in (("z", z), ("x1", 0.3), ("c", 0.05), ("mB", 10.635 - 2.5 * np.log10(1e-4) - 0.27)):
                e = np.sqrt(free["cov_z"][free["cov_z_order"].index(k)][free["cov_z_order"].index(k)])
                self.assertLess(abs(free[k] - true), 3.5 * e, k)
            np.testing.assert_allclose(free["cov"], free["cov_z"][1:, 1:])
            self.assertLess(free["cov_z"][0, 3], 0)                            # a higher redshift is fitted with a bluer colour
            self.assertTrue(np.all(np.linalg.eigvalsh(free["cov_z"] / np.outer(*[np.sqrt(np.diag(free["cov_z"]))] * 2)) > 0))
        tight = L.fit_salt_photoz(t, z, 1e-5, EBV, model="salt2")              # a spectroscopic redshift gives the ordinary fit
        plain = L.fit_salt(t, z, EBV, model="salt2")
        np.testing.assert_allclose(np.sqrt(np.diag(tight["cov"])), np.sqrt(np.diag(plain["cov"])), rtol=0.03)
        self.assertLess(abs(tight["c"] - plain["c"]), 0.1 * np.sqrt(plain["cov"][2, 2]))
        for bad in ((None, 0.1), (0.3, 0.0), (np.nan, 0.1), (-0.1, 0.1)):
            with self.assertRaisesRegex(ValueError, "z_phot"):
                L.fit_salt_photoz(t, *bad, EBV, model="salt2")

    def test_one_band_measures_no_colour(self):
        for b in ("ztfg", "ztfr"):
            r = self.fit(self.curve((b,)))
            self.assertFalse(r["converged"], b)
            self.assertIn("one band", r["reason"])
            self.assertNotIn("mB", r)

    def test_aliases_of_one_passband_do_not_measure_colour(self):
        t = self.curve(("ztfg",))
        t.loc[::2, "band"] = "ZTFG"
        r = self.fit(t)
        self.assertFalse(r["converged"])
        self.assertIn("one band", r["reason"])
        self.assertNotIn("mB", r)

    def test_dust_law_and_fit_settings_are_explicit(self):
        t = self.curve()
        for choices, reason in ((dict(mw_law="anything"), "mw_law"), (dict(mw_rv=-1.), "mw_rv"),
                                (dict(phase=(30., -10.)), "phase"), (dict(min_points=0), "min_points")):
            with self.assertRaisesRegex(ValueError, reason):
                self.fit(t, **choices)
        for law in ("f99", "ccm89"):
            r = L.fit_salt(t, Z, 0., model="salt2", mw_law=law, mw_rv=3.3)
            self.assertEqual((r["mw_law"], r["mw_rv"], r["ebv_sf11"]), (law, 3.3, 0.))
            self.assertTrue(r["converged"])
            if law == "f99":
                expected = r["mB"]
            else:
                self.assertAlmostEqual(r["mB"], expected, places=6)  # no extinction in either case

    def test_rest_wavelength_range_drops_and_names_bands(self):
        t = self.curve(("ztfg", "ztfr", "ztfi"))
        self.assertEqual(self.fit(t)["bands"], ["ztfg", "ztfi", "ztfr"])
        r = self.fit(t, rest_wave=(2800.0, 7000.0))                             # i sits at 7500 A at rest
        self.assertEqual((r["bands"], r["bands_dropped"], r["rest_wave"]), (["ztfg", "ztfr"], ["ztfi"], (2800.0, 7000.0)))
        for bad in ((7000.0, 2800.0), (0.0, 7000.0), (2800.0,)):
            with self.assertRaisesRegex(ValueError, "rest_wave"):
                self.fit(t, rest_wave=bad)

    def test_missing_model_inputs_are_not_an_empty_sky(self):
        for z, ebv, reason in ((np.nan, EBV, "z_hel"), (-1., EBV, "z_hel"), (Z, np.nan, "ebv_sf11")):
            with self.assertRaisesRegex(ValueError, reason):
                L.fit_salt(self.curve(), z, ebv, model="salt2")

    def test_observer_frame_extinction_applied_once(self):
        import sncosmo
        t = self.curve()
        for law, dust in (("ccm89", sncosmo.CCM89Dust()), ("f99", sncosmo.F99Dust(r_v=2.5))):
            m = sncosmo.Model("salt2", effects=[dust], effect_names=["mw"], effect_frames=["obs"])
            m.set(z=Z, mwebv=0.2, t0=T0, x0=1.e-3, x1=0.3, c=0.05)
            if law == "ccm89":
                m.set(mwr_v=2.5)
            t["flux"] = m.bandflux(t.band.to_numpy(str), t.mjd.to_numpy(), 25., "ab")
            r = L.fit_salt(t, Z, 0.2, model="salt2", mw_law=law, mw_rv=2.5)
            self.assertTrue(r["converged"])
            np.testing.assert_allclose([r["c"], r["x1"], r["x0"] * 1.e3], [.05, .3, 1.], atol=1.e-3)

    def test_bad_fit_covariance_does_not_become_a_measurement(self):
        from unittest.mock import patch
        from sncandler import _saltcore
        fit = _saltcore.fit

        def broken_fit(*args, **kwargs):
            result = fit(*args, **kwargs)
            result.cov[1, 1] = -1.e-12
            return result

        with patch.object(_saltcore, "fit", broken_fit):
            r = self.fit(self.curve(), t0=T0)
        self.assertFalse(r["converged"])
        self.assertIn("covariance", r["reason"])
        self.assertNotIn("mB", r)

    def test_partial_band_map_renames_without_losing_points(self):
        t = self.curve()
        mapped = t.replace({"band": {"ztfg": "g"}})
        r = self.fit(mapped, band_map={"g": "ztfg"})
        self.assertEqual(r["n"], len(t))
        self.assertEqual(r["cov_order"], ("mB", "x1", "c"))
        self.assertEqual(r["cov_fit_order"], ("t0", "x0", "x1", "c"))
        self.assertAlmostEqual(r["c"], self.fit(t)["c"], places=6)
        dropped = self.fit(mapped, band_map={"g": None})
        self.assertEqual(dropped["rows_dropped"], {"excluded by band_map": (mapped.band == "g").sum()})

    def test_same_light_in_mixed_magnitude_systems(self):
        """SYNTHETIC 0.2 mag offset, including different systems within one band. No external standard to download."""
        import sncosmo
        name = "sncandler-synthetic-offset"
        sncosmo.register(sncosmo.CompositeMagSystem(bands={"ztfg": ("ab", 0.2)}, name=name), force=True)
        t = self.curve()
        want = self.fit(t)
        k = (t.index % 3 != 0) & (t.band == "ztfg")
        other = t.assign(zpsys=np.where(k, name, "AB"))
        other.loc[k, ["flux", "flux_err"]] *= 10 ** (-0.4 * 0.2)
        got = self.fit(other)
        for key in ("mB", "x1", "c", "t0"):
            self.assertAlmostEqual(got[key], want[key], delta=1e-4)
        np.testing.assert_allclose(got["cov"], want["cov"], rtol=5e-3, atol=1e-7)
        np.testing.assert_allclose(other.flux * L.ab_flux_scale(other), t.flux)
        with self.assertRaisesRegex(ValueError, "magsys"):
            self.fit(other, magsys="ab")

    def test_equivalent_ab_and_vega_epochs_have_the_same_salt_fit(self):
        """SYNTHETIC observations through real passbands. Use the cached Vega spectrum when available."""
        import sncosmo
        original = self.curve()
        mixed = original.assign(zpsys="ab")
        ab, vega = sncosmo.get_magsystem("ab"), sncosmo.get_magsystem("vega")
        band = sncosmo.get_bandpass("ztfr")
        scale = ab.zpbandflux(band) / vega.zpbandflux(band)
        rows = mixed.band.eq("ztfr")
        mixed.loc[rows, "zpsys"] = "vega"
        mixed.loc[rows, ["flux", "flux_err"]] *= scale
        reference = self.fit(original)
        fitted = self.fit(mixed)
        self.assertTrue(reference["converged"] and fitted["converged"])
        for key in ("mB", "x1", "c", "t0"):
            self.assertAlmostEqual(fitted[key], reference[key], delta=1.e-4)
        np.testing.assert_allclose(fitted["cov"], reference["cov"], rtol=5.e-3, atol=1.e-7)
        sigma = np.sqrt(np.diag(reference["cov_fit"]))
        error = np.abs(fitted["cov_fit"] - reference["cov_fit"]) / np.outer(sigma, sigma)
        self.assertLess(np.max(error), 5.e-3)

    def test_salt_uses_shared_baseline_once_per_group(self):
        """Check what the fit is given, including its ordering after phase cuts and removal of the baseline epochs."""
        from unittest.mock import patch
        from sncandler import _saltcore
        t = self.curve().sample(frac=1, random_state=4).reset_index(drop=True)
        t = t.assign(group=t.band, baseline_err=30., flux_err_independent=t.flux_err,
                     flux_err=np.hypot(t.flux_err, 30.), is_baseline=False)
        t.loc[0, "is_baseline"] = True
        t.loc[1, "mjd"] = T0 - 100
        with patch.object(_saltcore, "fit", wraps=_saltcore.fit) as fit:
            r = self.fit(t, t0=T0)
        self.assertTrue(r["converged"], r["reason"])
        self.assertEqual(r["rows_dropped"], {"baseline": 1})
        k = t.iloc[2:]
        _, _, y, noise, *_ = fit.call_args_list[0].args
        np.testing.assert_allclose(y, k.flux)
        want = np.diag(k.flux_err_independent ** 2) + 30. ** 2 * np.equal.outer(k.band.to_numpy(), k.band.to_numpy())
        np.testing.assert_allclose(noise, want)

    def test_a_parameter_at_its_limit_is_named_and_has_no_error(self):
        r = self.fit(self.curve(c=2.6))
        self.assertTrue(r["at_bound"])
        self.assertEqual(r["bound_params"], ["c"])
        self.assertIn("at_bound:c", r["quality"])
        self.assertLess(abs(r["t0"] - T0), 3)                               # and no other start is taken for a better answer
        self.assertTrue(np.isnan(r["cov"][2, 2]) and np.isnan(r["cov"][0, 2]) and np.isnan(r["cov_fit"][3, 3]))
        self.assertTrue(np.isfinite(r["cov"][:2, :2]).all())
        r = self.fit(self.curve())
        self.assertEqual((r["quality"], r["at_bound"], r["bound_params"]), ("ok", False, []))
        self.assertTrue(np.isfinite(r["cov"]).all())

    def test_a_late_start_is_not_taken_for_the_maximum(self):
        """First point 30 d after maximum: the first points used to be fitted as the maximum, 35 d late and 2.6 mag too faint."""
        truth = 10.365 - 2.5 * np.log10(1e-3)
        for seed in (0, 1):
            r = self.fit(self.curve(first=30, last=72, step=3, seed=seed))
            self.assertTrue(r["converged"])
            self.assertLess(abs(r["t0"] - T0), 6)
            self.assertLess(abs(r["mB"] - truth), 0.5)
            self.assertIn("no_point_near_maximum", r["quality"])

    def test_a_supernova_first_seen_near_maximum_keeps_its_date(self):
        """Errors that are somewhat too small, as in real data, used to send the search to a date with fewer points (8 of 35 here), or
        to call a good date ambiguous."""
        for quoted, seed, quality in ((1.0, 0, "ok"), (0.8, 3, "ok"), (0.6, 3, "ok"), (0.3, 0, "poor_fit")):
            t = self.curve(first=-4, last=70, step=3, seed=seed, quoted=quoted)
            r = self.fit(t)
            self.assertEqual((r["quality"], r["n"]), (quality, ((t.mjd - r["t0"]) / (1 + Z)).between(-15, 45).sum()), (quoted, seed))
            self.assertLess(abs(r["t0"] - T0), 1)

    def test_noise_in_a_faint_curve_does_not_make_its_date_ambiguous(self):
        """Peak S/N about 7, x1 2.2: these seeds give x1 above 3, and no single point on the rise is a 5 sigma detection.  The points
        before maximum, taken together, show the rise."""
        for seed in (7, 13, 14):
            r = self.fit(self.curve(noise=0.15, step=5, x1=2.2, seed=seed))
            self.assertGreater(r["x1"], 3)
            self.assertEqual(r["quality"], "ok", seed)
            self.assertLess(abs(r["t0"] - T0), 3)

    def test_an_impossible_date_does_not_question_a_good_one(self):
        """A dusty supernova (c .4) first seen 3 d before maximum.  42 d earlier fits too, but with x1 or c at the end of its range, or
        because it leaves out four of five points."""
        for seed in range(4):
            t = self.curve(first=-4, last=60, step=3, seed=seed, c=0.42)
            r = self.fit(t)
            self.assertEqual(r["quality"], "ok", (seed, r["t0_other"]))
            self.assertLess(abs(r["t0"] - T0), 1.5)

    def test_faint_flux_of_one_night_before_the_supernova_changes_nothing(self):
        t = self.curve()
        early = pd.DataFrame(dict(mjd=T0 - 47 + 0.01 * np.arange(8), band="ztfg", flux=0.012 * t.flux.max(), flux_err=0.0015 * t.flux.max(), zp=25.0))
        r = self.fit(pd.concat([t, early], ignore_index=True))
        self.assertEqual((r["quality"], r["x1"]), ("ok", self.fit(t)["x1"]))
        r = self.fit(pd.concat([t, early.assign(mjd=T0 - 47 + 3.0 * np.arange(8), flux=0.4 * t.flux.max())], ignore_index=True))
        self.assertIn("t0_ambiguous", r["quality"])                          # weeks of light at 40 % of the peak: no SN Ia at this date

    def test_light_after_the_supernova_does_not_move_its_date(self):
        t = self.curve(last=90)
        junk = pd.DataFrame(dict(mjd=T0 + 95.0 + np.arange(3), band="ztfg", flux=1.3 * t.flux.max(), flux_err=0.05 * t.flux.max(), zp=25.0))
        for nights, quality in ((1, "ok"), (3, "t0_ambiguous")):              # one night is a spike; three may be the real maximum: right date, but said
            r = self.fit(pd.concat([t, junk[:nights]], ignore_index=True))
            self.assertLess(abs(r["t0"] - T0), 1, nights)
            self.assertLess(r["first_phase"], -10)
            self.assertEqual(r["quality"], quality)

    def test_late_red_curves_are_never_ok(self):
        for first in (22, 26, 30):
            for seed in range(3):
                r = self.fit(self.curve(first=first, last=first + 18, step=3, seed=seed))
                self.assertNotEqual(r["quality"], "ok", (first, seed))

    def test_a_maximum_seen_on_one_night_in_two_bands_is_no_spike(self):
        """A survey that comes back after 25 days: the only night near maximum used to be passed over as a spike, and the date came out
        weeks late or ambiguous."""
        for seed in (1, 7, 11):
            t = self.curve(first=0, last=55, step=2, noise=0.05, seed=seed)
            t = t[(t.mjd < T0 + 2) | (t.mjd > T0 + 25)].reset_index(drop=True)
            t.loc[t.mjd < T0 + 2, "mjd"] = T0 + 1.0
            r = self.fit(t)
            self.assertEqual(r["quality"], "ok", seed)
            self.assertLess(abs(r["t0"] - T0), 2, seed)

    def test_a_spike_years_away_is_not_the_supernova(self):
        t = pd.concat(ignore_index=True, objs=[self.curve(), pd.DataFrame([dict(mjd=T0 + 800, band="ztfg", flux=5e3, flux_err=300.0, zp=25.0)])])
        self.assertGreater(5e3, t.flux[t.mjd < T0 + 100].max())
        r = self.fit(t)
        self.assertTrue(r["converged"], r["reason"])
        self.assertLess(abs(r["t0"] - T0), 1)

    def test_bad_images_in_ten_years_of_forced_photometry(self):
        """Two bad images in two bands within a fortnight, years from the supernova and brighter than it: the fit started there and never came back."""
        t = self.curve(("ztfg", "ztfr"), step=3)
        rng, m = np.random.default_rng(2), t.flux.max()
        days = np.sort(np.r_[T0 - rng.uniform(150, 1500, 80), T0 + rng.uniform(150, 1500, 80)])
        quiet = pd.DataFrame(dict(mjd=days, band=np.where(rng.random(160) < 0.5, "ztfg", "ztfr"), flux=rng.normal(0, 0.02 * m, 160), flux_err=0.02 * m, zp=25.0))
        bad = pd.DataFrame(dict(mjd=[T0 - 800.0, T0 - 791.0], band=["ztfg", "ztfr"], flux=[1.6 * m, 1.3 * m], flux_err=0.02 * m, zp=25.0))
        r = self.fit(pd.concat([bad, t, quiet], ignore_index=True))
        self.assertEqual(r["quality"], "ok", r["reason"])
        self.assertLess(abs(r["t0"] - T0), 1.0)

    def test_a_flux_spoilt_by_one_pixel_is_dropped(self):
        t = self.curve().assign(quality="")
        t.loc[[0, 1, 2, 3], "quality"] = ["bad pixel", "bad pixel;chi2", "chi2", "masked"]          # ztfimg's reasons; chi2 alone is a warning
        kept, lost = L.good_rows(t)
        self.assertEqual((len(t) - len(kept), lost), (3, {"flagged unusable": 3}))

    def test_bad_rows_are_dropped_and_counted(self):
        t = self.curve()
        want = self.fit(t)
        t = pd.concat([x for _, x in t.groupby("band")])                    # as users join bands
        t.index = list(range(len(t) // 2)) * 2                              # the index repeats
        bad = pd.DataFrame([dict(mjd=T0 + 1, band="ztfg", flux=np.nan, flux_err=5.0, zp=25.0), dict(mjd=T0 + 1, band="ztfr", flux=900.0, flux_err=np.nan, zp=25.0),
                            dict(mjd=T0 + 2, band="ztfr", flux=99.0, flux_err=0.0, zp=25.0), dict(mjd=T0 + 2, band="ztfg", flux=99.0, flux_err=-1.0, zp=25.0)])
        r = self.fit(pd.concat([t, bad]))
        self.assertEqual((r["n_bad_rows"], r["rows_dropped"]), (4, {"not finite": 2, "error not positive": 2}))
        self.assertEqual((r["n"], r["x1"], r["c"]), (want["n"], want["x1"], want["c"]))
        self.assertEqual((r["n_eligible"], r["rows_used"]), (len(t), list(range(len(t)))))
        self.assertEqual(self.fit(t)["x1"], want["x1"])
        t = pd.concat([t.assign(usable=True), bad.assign(flux=5.0, flux_err=1.0, usable=False)])
        self.assertEqual(self.fit(t)["rows_dropped"], {"flagged unusable": 4})

    def test_final_epoch_positions_survive_row_cuts_and_repeated_labels(self):
        t = self.curve(bands=("ztfg", "ztfr", "ztfi")).sample(frac=1, random_state=7)
        t.index = np.zeros(len(t), int)
        t["usable"] = np.arange(len(t)) % 7 != 0
        r = self.fit(t, phase=(-10., 30.), band_map={"ztfi": None})
        eligible = (t.usable & t.band.ne("ztfi")).to_numpy()
        used = np.isin(np.arange(len(t)), r["rows_used"])
        p = (t.mjd - r["t0"]) / (1 + Z)
        inside = p.between(*r["phase"]).to_numpy()
        self.assertEqual((used.sum(), eligible.sum()), (r["n"], r["n_eligible"]))
        self.assertEqual(r["n"], r["ndof"] + 4)
        self.assertFalse((used & ~eligible).any())
        self.assertEqual((p.iloc[r["rows_used"]].min(), p.iloc[r["rows_used"]].max()), (r["first_phase"], r["last_phase"]))
        self.assertEqual(((used & ~inside).sum(), (eligible & inside & ~used).sum()), (r["n_outside_phase"], r["n_missing_phase"]))
        self.assertNotIn("_sncandler_row", t)

    def test_an_unknown_band_is_an_error_that_names_it(self):
        with self.assertRaisesRegex(ValueError, "does not know: g, r;.*band_map"):
            self.fit(self.curve().replace({"band": {"ztfg": "g", "ztfr": "r"}}))


def raw_forced(rng, n_base, ghost=0.0, dzp=0.0, scatter=0.0, code="0"):
    """SYNTHETIC IPAC table whose quoted errors are exactly right, and the true fluxes (zp 27.5).  ghost: light in the reference,
    constant in physical flux; dzp: zero point of the supernova's epochs against the baseline's."""
    mjd = np.r_[np.sort(rng.uniform(58300, 58950, n_base)), 58990 + 3.0 * np.arange(20)]
    sn = mjd > 58980
    F = np.where(sn, 1e4 * np.exp(-0.5 * ((mjd - 59005) / 14) ** 2), 0.0)
    zp = 26.0 + scatter * rng.normal(size=len(mjd)) + dzp * sn
    dn = (F - ghost) * 10 ** (0.4 * (zp - 27.5)) + rng.normal(0, 30.0, len(mjd))
    return pd.DataFrame(dict(field=600, ccdid=1, qid=2, filter="ZTF_r", infobitssci=0, sciinpseeing=2.0, scisigpix=6.0, exptime=30.0, zpdiff=zp, jd=mjd + 2400000.5,
                             forcediffimflux=dn, forcediffimfluxunc=30.0, forcediffimchisq=1.0, procstatus=code)), F


class Forced(unittest.TestCase):
    def test_ipac_header_variants_and_malformed_rows(self):
        from sncandler import dossier
        for label in ("index", "sindex"):
            header = f"# SYNTHETIC\n{label}, filter, forcediffimflux, procstatus\n"
            text = header + "0 ZTF_g -3 0\n1 ZTF_r 7 61, 62\n"
            _, _, raw = L.read_ztf_forced(text)
            self.assertEqual(raw[label].tolist(), [0, 1])
            self.assertEqual(raw.forcediffimflux.tolist(), [-3, 7])
            self.assertEqual(raw.procstatus.tolist(), ["0", "61, 62"])
            with self.assertRaisesRegex(ValueError, "line 5"):
                L.read_ztf_forced(text + "2 ZTF_g 10\n")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "SYNTHETIC.txt"
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, "discovery date"):
                    dossier.read_lc(path)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            L.read_ztf_forced("sindex, filter, filter\n0 ZTF_g ZTF_r\n")

    def test_invalid_ipac_status_or_time_cannot_enter_the_baseline(self):
        raw, _ = raw_forced(np.random.default_rng(5), 30)
        raw.loc[:2, "procstatus"] = [None, "62, unknown", "null"]
        raw.loc[3, "procstatus"] = "61, 62"
        raw.loc[4, "exptime"] = -99.
        raw.loc[5, "jd"] = -99.
        raw.loc[6, "exptime"] = np.nan
        raw["infobitssci"] = raw.infobitssci.astype("Int64")
        raw.loc[7, "infobitssci"] = pd.NA
        t, rep = L.clean_ztf_forced(raw, 58985.)
        self.assertEqual((len(t), rep["lost_invalid"], rep["lost_quality"], rep["lost_procstatus"]), (43, 5, 1, 1))
        self.assertEqual((rep["lost_invalid_status"], rep["assumed_exptime"], rep["groups"][0]["n_base"]), (3, 1, 23))
        self.assertEqual(rep["lost_codes"], {61: 1})
        with self.assertRaisesRegex(ValueError, "base_days"):
            L.clean_ztf_forced(raw, 58985., base_days=-10)

    def test_ipac_impossible_zero_point_is_counted(self):
        raw, _ = raw_forced(np.random.default_rng(1), 30)
        raw.loc[:1, "zpdiff"] = [-99999., 99999.]
        t, rep = L.clean_ztf_forced(raw, 58985.)
        self.assertEqual((rep["lost_invalid"], len(t)), (2, 48))
        self.assertTrue(np.isfinite(t.flux_err).all())

    def test_ipac_unknown_warnings_and_negative_image_diagnostics(self):
        raw, _ = raw_forced(np.random.default_rng(7), 30)
        raw.loc[:3, "procstatus"] = ["999", "0, 999", "57, 62", "59,60"]
        for i, key in enumerate(("infobitssci", "scisigpix", "sciinpseeing"), 4):
            raw.loc[i, key] = -99
        t, rep = L.clean_ztf_forced(raw, 58985.)
        self.assertEqual((len(t), rep["lost_invalid_status"], rep["lost_quality"]), (45, 2, 3))
        self.assertEqual(rep["unknown_codes"], {999: 2})
        self.assertEqual(rep["kept_warnings"], {57: 1, 59: 1, 60: 1, 62: 1})
        json.dumps(rep, allow_nan=False)

    def test_ipac_shared_error_is_included_once(self):
        raw, _ = raw_forced(np.random.default_rng(0), 30)
        t, rep = L.clean_ztf_forced(raw, 58985.)
        with self.assertRaisesRegex(ValueError, "baseline"):
            L.flux_covariance(t)
        x = L.without_baseline(t)
        self.assertEqual(len(x), 20)
        C = L.flux_covariance(x)
        np.testing.assert_allclose(np.diag(C), x.flux_err ** 2)
        self.assertAlmostEqual(C[1, 2], rep["groups"][0]["base_err"] ** 2)

    def test_nightly_preserves_ztfimg_shared_uncertainty(self):
        """Two visits per night. The independent variance halves, the common variance does not."""
        t = pd.DataFrame(dict(mjd=[1., 1.1, 2., 2.1, 2.2, 1.3], band="ztfg", flux=-2., flux_err=4., zp=25.,
                              field=[10, 10, 10, 10, 20, 10], ccdid=1, qid=2, filtercode="zg", baseline_err=3.,
                              is_baseline=["False", "0", "False", "0", "false", "True"]))
        n = L.nightly(t)
        self.assertEqual(n.n.tolist(), [2, 2, 1])
        self.assertEqual(n.attrs["rows_dropped"], {"baseline": 1})
        np.testing.assert_allclose(n.flux_err ** 2, [17., 17., 25.])
        np.testing.assert_allclose(L.flux_covariance(n), [[17., 9., 0.], [9., 17., 0.], [0., 0., 25.]])
        with self.assertRaisesRegex(ValueError, "group"):
            L.nightly(t.drop(columns="field"))

    def test_errors_from_few_baseline_epochs(self):
        """With 10 epochs the errors were 2.5-4 times too small: the scatter factor fell to .2, and the baseline's own error was left out."""
        for n, most in ((10, 1.25), (30, 1.2), (150, 1.15)):
            q = []
            for s in range(60):
                raw, F = raw_forced(np.random.default_rng([n, s]), n)
                t, rep = L.clean_ztf_forced(raw, 58985.0)
                k = ~t.is_baseline.to_numpy()
                q.append(((t.flux - F) / t.flux_err)[k])
            self.assertTrue(0.85 < np.sqrt(np.mean(np.square(q))) < most, (n, np.sqrt(np.mean(np.square(q)))))
        g = rep["groups"][0]
        self.assertFalse(g["few_baseline"])
        self.assertAlmostEqual(g["base_err"], g["k_scatter"] * 30 * 10 ** (0.4 * 1.5) / np.sqrt(150), delta=0.1 * g["base_err"])

    def test_light_in_the_reference_with_a_drifting_zero_point(self):
        """The baseline was taken in detector units: 5 % of the peak too high here."""
        b = []
        for s in range(10):
            raw, F = raw_forced(np.random.default_rng(s), 200, ghost=2500.0, dzp=-0.2, scatter=0.05)
            t, rep = L.clean_ztf_forced(raw, 58985.0)
            b.append((t.flux - F)[~t.is_baseline.to_numpy()].mean() / F.max())
        self.assertLess(abs(np.mean(b)), 0.005)
        self.assertLess(rep["groups"][0]["k_scatter"], 1.2)

    def test_a_reset_start_date_is_not_a_bad_epoch(self):
        for code, kept, lost in (("62", 220, {}), ("0", 220, {}), ("61,62", 0, {61: 220}), (61., 0, {61: 220})):
            t, rep = L.clean_ztf_forced(raw_forced(np.random.default_rng(0), 200, code=code)[0], 58985.0)
            self.assertEqual(len(t), kept, code)
            self.assertEqual(rep["lost_codes"], lost)

    def test_nonfinite_forced_rows_cannot_poison_the_baseline(self):
        raw, _ = raw_forced(np.random.default_rng(0), 30)
        raw.loc[0, "forcediffimflux"] = np.inf
        raw.loc[1, "forcediffimfluxunc"] = np.inf
        raw.loc[2, "ccdid"] = np.nan
        raw.loc[3, "forcediffimflux"] = 1e8   # clipped from the baseline estimate
        t, rep = L.clean_ztf_forced(raw, 58985.)
        self.assertEqual((len(t), rep["lost_invalid"], rep["groups"][0]["n_base"]), (47, 3, 27))
        self.assertLess(rep["groups"][0]["n_base_used"], 27)
        self.assertTrue(np.isfinite(t[["flux", "flux_err"]]).all().all())
        json.dumps(rep, allow_nan=False)

    def test_empty_forced_curve_keeps_baseline_columns(self):
        raw, _ = raw_forced(np.random.default_rng(2), 5)
        t, rep = L.clean_ztf_forced(raw, 58985.)
        self.assertEqual(rep["kept"], 0)
        self.assertEqual(len(t[~t.is_baseline].flux_err_independent), 0)
        self.assertIn("baseline_err", t)
        with self.assertRaisesRegex(ValueError, "min_base"):
            L.clean_ztf_forced(raw, 58985., min_base=0)


class Tables(unittest.TestCase):
    def test_dr2_published_scatter_is_opt_in_and_keeps_the_input_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "synthetic.csv")
            p.write_text("mjd filter flux flux_err ZP flag\n"
                         "58000 ztfg -100 3 30 0\n58001 ztfr 100 3 30 32\n58002 ztfi 100 3 30 1024\n"
                         "58003 ztfg 100 3 30 2\n58004 ztfi 100 0 30 0\n")
            _, raw = L.read_ztf_dr2(p)
            _, total = L.read_ztf_dr2(p, error_floor="rigault25")
            np.testing.assert_array_equal(raw.flux, [-100., 100., 100., 100.])
            np.testing.assert_array_equal(raw.flux_err, [3., 3., 3., 0.])
            np.testing.assert_array_equal(total.flux_err_released, raw.flux_err)
            np.testing.assert_allclose(total.flux_err[:3], np.hypot(3., [2.5, 3.5, 6.]))
            self.assertEqual(len(L.good_rows(total)[0]), 3)  # a floor cannot rescue a missing statistical error
            self.assertEqual(total.attrs["error_floor"], "rigault25")
            self.assertEqual(total.attrs["rows_read"], 5)
            with self.assertRaisesRegex(ValueError, "error_floor"):
                L.read_ztf_dr2(p, error_floor="auto")
            p.write_text("mjd filter flux flux_err ZP flag\n58000 other 100 3 30 0\n")
            with self.assertRaisesRegex(ValueError, "other"):
                L.read_ztf_dr2(p, error_floor="rigault25")

    def test_dr2_flag_cannot_be_rounded_into_a_good_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "synthetic.csv")
            for flag in (".9", "-32", "nan"):
                p.write_text(f"mjd filter flux flux_err ZP flag\n58000 ztfg -5 2 29 {flag}\n")
                with self.assertRaisesRegex(ValueError, "flag"):
                    L.read_ztf_dr2(p)

    def test_atlas_keeps_negative_flux_but_counts_invalid_rows(self):
        text = ("###MJD F uJy duJy maj min mag5sig Sky err\n59000 c -3 1 2 2 20 20 0\n"
                "59002 c nan 1 2 2 20 20 0\n59003 c 3 inf 2 2 20 20 0\n")
        t = L.read_atlas_forced(text)
        self.assertEqual(t.flux.tolist(), [-3.])
        self.assertEqual((t.attrs["rows_read"], t.attrs["rows_kept"]), (3, 1))
        self.assertEqual(len(L.read_atlas_forced(text, good_only=False)), 3)

    def test_nightly_does_not_merge_magnitude_systems(self):
        t = pd.DataFrame(dict(mjd=[1.0, 1.1, 1.2], band="g", flux=[-2., 1., -4.], flux_err=1., zp=25., magsys=["AB", "vega", " ab "]))
        n = L.nightly(t)
        self.assertEqual(len(n), 2)
        self.assertEqual(dict(zip(n.zpsys, n.flux)), {"ab": -3., "vega": 1.})
        with self.assertRaisesRegex(ValueError, "magsys"):
            L.nightly(t.assign(zpsys="vega"))
        with self.assertRaisesRegex(ValueError, "magsys"):
            L.nightly(t.assign(magsys=["ab", None, "ab"]))

    def test_night_boundaries_precede_calibration_and_detector_groups(self):
        # SYNTHETIC: the last two visits are close, but on opposite sides of the first visit + 0.5 d.
        t = pd.DataFrame(dict(mjd=[59000.0, 59000.4, 59000.6], band="ztfr", flux=[0., 1., 11.], flux_err=1., zp=25., zpsys="ab"))
        for v in (t.assign(zp=[27., 25., 25.]), t.assign(group=["a", "b", "b"], baseline_err=0.2),
                  t.assign(band=["roman::f158::sca02", "roman::f158::sca01", "roman::f158::sca01"])):
            v = v.iloc[[2, 0, 1]]
            np.testing.assert_array_equal(L.nightly(v).flux, [0., 1., 11.])
            x = L._by_night(v, 0.5)
            model = unittest.mock.Mock()
            model.bandflux.return_value = np.zeros(len(v))
            chi, dof = L._within_nights(v, model, 0.5)
            self.assertEqual((len(x), chi, dof), (3, 0., 0))

    def test_salt_night_means_keep_distinct_model_errors_and_chi2(self):
        # SYNTHETIC: replacing the first two visits by their mean would put both nights within 0.5 d.
        t = pd.DataFrame(dict(mjd=[59000.6, 59000.4, 59000.0, 59000.66], band="ztfr", flux=[4., 2., -3., 8.],
                              flux_err=[2., 1., 1., 1.], zp=25., zpsys="ab"))
        x = L._by_night(t, 0.5)
        self.assertEqual(L._band_nights(x, 0.5), 2)
        model = unittest.mock.Mock()
        model.bandflux.return_value = np.zeros(len(t))
        chi, dof = L._within_nights(t, model, 0.5)
        self.assertEqual(len(x) + dof, len(t))
        self.assertAlmostEqual(chi + ((x.flux / x.flux_err) ** 2).sum(), ((t.flux / t.flux_err) ** 2).sum())

    def test_good_rows_counts_missing_band_and_nullable_values(self):
        t = pd.DataFrame(dict(mjd=1., flux=pd.array([-3., 2., 1., None], dtype="Float64"), flux_err=1., zp=25., band=["g", "", None, "r"]))
        kept, lost = L.good_rows(t)
        self.assertEqual(kept.flux.tolist(), [-3.])
        self.assertEqual(lost, {"missing band": 2, "not finite": 1})

    def test_nightly(self):
        t = pd.DataFrame(dict(mjd=[1.0, 1.1, 1.2], band="g", flux=[100.0, np.nan, 100.0], flux_err=5.0, zp=25.0))
        n = L.nightly(t)
        self.assertEqual((n.flux[0], n.n[0]), (100.0, 2))
        self.assertAlmostEqual(n.flux_err[0], 5 / np.sqrt(2))
        self.assertEqual(n.attrs["rows_dropped"], {"not finite": 1})
        pair = L.nightly(pd.DataFrame(dict(mjd=[1.0, 1.1], band="g", flux=[100.0, 150.0], flux_err=5.0, zp=25.0)))
        self.assertAlmostEqual(pair.flux_err[0], 25.0)                    # two visits that disagree: the scatter, not 3.5
        self.assertEqual(len(L.nightly(t.assign(flux=np.nan))), 0)

    def test_good_rows_reads_the_flags_of_ztfimg(self):
        t = pd.DataFrame(dict(mjd=1.0, band="ztfg", flux=-3.0, flux_err=1.0, zp=25.0, quality=["", "chi2", "masked;chi2", "no baseline", "no image"]))
        self.assertEqual(L.good_rows(t)[0].quality.tolist(), ["", "chi2"])
        self.assertEqual(L.good_rows(t.assign(usable=[True, False, True, True, True]))[1], {"flagged unusable": 1})

    def test_snana_fits_zero_point(self):
        try:
            from astropy.io import fits
        except ImportError as e:
            self.skipTest(str(e))
        n = np.arange(4)
        phot = fits.BinTableHDU.from_columns([fits.Column("MJD", "D", array=59000.0 + n), fits.Column("BAND", "2A", array=["g", "r", "g", "r"]), fits.Column("FLUXCAL", "D", array=1.0 * n),
                                              fits.Column("FLUXCALERR", "D", array=1 + 0.0 * n), fits.Column("PHOTFLAG", "J", array=n)])
        base = [fits.Column("SNID", "4A", array=["a", "b"]), fits.Column("PTROBS_MIN", "J", array=[1, 3]), fits.Column("PTROBS_MAX", "J", array=[2, 4])]
        with tempfile.TemporaryDirectory() as tmp:
            for tag, extra, key, want in (("COLUMN", [fits.Column("ZP_FLUXCAL", "D", array=[31.4, 23.9])], None, 23.9), ("KEY", [], 31.4, 31.4), ("NONE", [], None, 27.5)):
                h = fits.PrimaryHDU()
                if key:
                    h.header["HIERARCH ZP_FLUXCAL"] = key
                head = Path(tmp, f"{tag}_HEAD.FITS")
                fits.HDUList([h, fits.BinTableHDU.from_columns(base + extra)]).writeto(head)
                fits.HDUList([fits.PrimaryHDU(), phot]).writeto(Path(tmp, f"{tag}_PHOT.FITS"))
                s = L.SnanaFits(head)
                self.assertEqual(s.lightcurve(1).zp.unique().tolist(), [want], tag)
                self.assertEqual(s.lightcurve(1).flag.tolist(), [2, 3])
                self.assertEqual(s.lightcurve(1, zp=25.0).zp.iloc[0], 25.0)                # yours wins
                s.phot["MAGSYS"] = np.array(["AB", "AB", "Vega", "AB"])
                self.assertEqual(L.magnitude_systems(s.lightcurve(1)).tolist(), ["vega", "ab"])
                s.head["ZPSYS"] = np.array(["AB", "AB"])
                with self.assertRaisesRegex(ValueError, "disagree"):
                    s.lightcurve(1)
                s.head["SNID"] = np.array([101, 102])
                self.assertEqual(s.index("102"), 1)
                s.head["SNID"][0] = 102
                with self.assertRaisesRegex(ValueError, "SNID"):
                    s.index(102)
                s.head["PTROBS_MAX"][1] = 7
                with self.assertRaisesRegex(ValueError, "PTROBS"):
                    s.lightcurve(1)

    def test_snana_fits_converts_a_column_when_it_is_used(self):
        """Padded text, unsigned integers and logicals (which FITS stores shifted or as letters), and a supernova without photometry."""
        try:
            from astropy.io import fits
        except ImportError as e:
            self.skipTest(str(e))
        n = 6
        data = np.zeros(n, [("MJD", "f8"), ("BAND", "S4"), ("FLUXCAL", "f4"), ("FLUXCALERR", "f4"), ("PHOTFLAG", "u4"), ("GOOD", "?"), ("XPIX", "f4")])
        data["MJD"], data["BAND"], data["FLUXCAL"], data["FLUXCALERR"] = 59000 + np.arange(n), [b"g ", b"r", b"i  ", b"z", b"g", b"-"], np.arange(n) - 2.5, 1
        data["PHOTFLAG"], data["GOOD"] = [0, 1, 4096, 2 ** 31, 5, 0], [True, False, True, True, False, True]
        head = np.array([(b"11 ", 1, 3), (b"12", -9, -9), (b"13", 4, 6)], [("SNID", "S6"), ("PTROBS_MIN", "i4"), ("PTROBS_MAX", "i4")])
        with tempfile.TemporaryDirectory() as tmp:
            for tag, x in (("HEAD", head), ("PHOT", data)):
                fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(x)]).writeto(Path(tmp, f"A_{tag}.FITS"))
            s = L.SnanaFits(Path(tmp, "A_HEAD.FITS"))
            self.assertEqual((set(s.phot), s.head["SNID"].tolist(), s.index(13)), (set(data.dtype.names), ["11", "12", "13"], 2))
            a, none, b = (s.lightcurve(i) for i in range(3))
            self.assertEqual((a.band.tolist(), a.flux.tolist(), a.flag.tolist()), (["g", "r", "i"], [-2.5, -1.5, -0.5], [0, 1, 4096]))
            self.assertEqual((b.band.tolist(), b.flag.tolist(), len(none)), (["z", "g"], [2 ** 31, 5], 0))
            self.assertEqual(s.phot._made, {})                                      # no column of the whole file was converted
            self.assertEqual((s.phot["GOOD"].tolist(), s.phot["BAND"].tolist()), (data["GOOD"].tolist(), ["g", "r", "i", "z", "g", "-"]))
            pd.testing.assert_frame_equal(s.lightcurve(0), a)
            s = L.SnanaFits(Path(tmp, "A_HEAD.FITS"))                              # the columns behave as the dict they were
            t = pd.DataFrame(s.phot)
            self.assertEqual((t.shape, list(t), t.BAND.tolist()), ((n, 7), list(data.dtype.names), ["g", "r", "i", "z", "g", "-"]))
            self.assertEqual((len(s.phot.copy()), len(s.phot | {"new": 1}), len({"new": 1} | s.phot), dict(s.phot)["BAND"][0]), (7, 8, 8, "g"))
            pd.testing.assert_frame_equal(pickle.loads(pickle.dumps(s)).lightcurve(0), a)

    def test_snana_header_and_cutflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "a.DAT")
            rows = "VARLIST: MJD BAND FLUXCAL FLUXCALERR # comment\nOBS: 59000 g -3 2\nOBS: 59001 r # short\nEND:\n"
            p.write_text("ZP_FLUXCAL: 31.4\n" + rows)
            hdr, t = L.read_snana(p)
            self.assertEqual((t.flux.tolist(), hdr["_rows_too_short"]), ([-3.], 1))
            for invalid in ("", "oops", "nan"):
                p.write_text("ZP_FLUXCAL: " + invalid + "\n" + rows)
                with self.assertRaisesRegex(ValueError, "ZP_FLUXCAL"):
                    L.read_snana(p)

    def test_snana_explicit_magnitude_system(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "synthetic.dat")
            text = "VARLIST: MJD FLT FLUXCAL FLUXCALERR ZPSYS\nOBS: 59000 g -3 1 VEGA\nOBS: 59000 r 40 2 AB\nEND:\n"
            p.write_text(text)
            self.assertEqual(L.magnitude_systems(L.read_snana(p)[1]).tolist(), ["vega", "ab"])
            p.write_text("MAGSYS: AB\n" + text)
            with self.assertRaisesRegex(ValueError, "disagree"):
                L.read_snana(p)
            p.write_text("ZPSYS: VEGA\nVARLIST: MJD FLT FLUXCAL FLUXCALERR\nOBS: 59000 g -3 1\nEND:\n")
            self.assertEqual(L.magnitude_systems(L.read_snana(p)[1]).tolist(), ["vega"])

    def test_salt_covariance_does_not_square_a_sentinel(self):
        t = pd.DataFrame(dict(x0=[0.001, 0.001, 0., -0.001], mBERR=[.03, -9, .03, .03], x1ERR=.15,
                              cERR=.02, COV_x1_c=1.e-5, COV_x1_x0=1.e-6, COV_c_x0=-1.e-7))
        with self.assertWarnsRegex(UserWarning, "3.*rows"):
            cov = L.salt_covariance(t)
        self.assertTrue(np.isnan(cov[1:]).all())
        self.assertAlmostEqual(cov[0, 0, 0], 0.03 ** 2)
        self.assertAlmostEqual(cov[0, 0, 1], -2.5e-3 / np.log(10))
        self.assertAlmostEqual(cov[0, 0, 2], 2.5e-4 / np.log(10))

    def test_fitres_exact_ids_at_float_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "a.fitres")
            p.write_text("VARNAMES: CID HOST_OBJID HOST_ID\nSN: A 9007199254740992 00024\n"
                         "SN: B 9007199254740993 00025\nSN: C NULL gal\nSN: D 1\n")
            t = L.read_fitres(p)
        self.assertEqual(t.HOST_OBJID[:2].tolist(), [2 ** 53, 2 ** 53 + 1])
        self.assertEqual(t.HOST_ID.tolist(), ["00024", "00025", "gal"])
        self.assertEqual((t.attrs["rows_read"], t.attrs["rows_too_short"]), (4, 1))

    def test_fitres_covariance_checks_the_full_matrix_and_keeps_row_order(self):
        # A correlation beyond 1, three individually plausible but impossible correlations,
        # and a zero variance coupled to a nonzero covariance.
        gain = -2.5 / np.log(10) / .001
        t = pd.DataFrame(dict(x0=.001, mBERR=.03, x1ERR=.15, cERR=[.02, .02, .02, 0., .02],
                              COV_x1_c=np.array([.1, .1, -.9, .05, .2]) * .15 * .02,
                              COV_x1_x0=np.array([.1, 1.1, .9, .1, .2]) * .03 * .15 / gain,
                              COV_c_x0=np.array([.1, .1, .9, 0., .2]) * .03 * .02 / gain))
        with self.assertWarnsRegex(UserWarning, "3.*rows"):
            c = L.salt_covariance(t)
        self.assertTrue(np.isnan(c[1:4]).all())
        np.testing.assert_allclose(c[[0, 4], 0, 2], [.1 * .03 * .02, .2 * .03 * .02])

    def test_fitres_unsigned_ids_preserve_missing_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "a.fitres")
            p.write_text("VARNAMES: CID HOST_OBJID\nSN: a 18446744073709551615\nSN: b 18446744073709551614\nSN: c NULL\n")
            t = L.read_fitres(p)
        self.assertEqual(t.HOST_OBJID[:2].astype(str).tolist(), ["18446744073709551615", "18446744073709551614"])
        self.assertTrue(pd.isna(t.HOST_OBJID[2]))

    def test_fitres_keeps_large_ids_apart(self):
        rows = ["1237648720693755918 nan 11", "1237648720693755919 nan 12", "NULL 0.5 NULL"]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "a.fitres")
            p.write_text("VARNAMES: CID HOST_OBJID PROB TILE\n" + "".join(f"SN: 0{i} {r}\n" for i, r in enumerate(rows)))
            t = L.read_fitres(p)
            p.write_text("VARNAMES: CID HOST_OBJID\n" + "".join(f"SN: 0{i} {r.split()[0]}\n" for i, r in enumerate(rows[:2])))
            whole = L.read_fitres(p)
        self.assertEqual(t.HOST_OBJID[:2].tolist(), [1237648720693755918, 1237648720693755919])
        self.assertTrue(pd.isna(t.HOST_OBJID[2]))
        self.assertEqual((t.PROB.dtype.kind, t.PROB[2], t.TILE[1], t.CID[0]), ("f", 0.5, 12.0, "00"))
        self.assertEqual(whole.HOST_OBJID.dtype, np.int64)


if __name__ == "__main__":
    unittest.main()

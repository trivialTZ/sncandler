"""Offline tests of lightcurves: SALT fits, forced-photometry cleaning, readers.  Every light curve and file here is SYNTHETIC.
Run: python -m pytest -q tests/test_lightcurves.py"""
import sys, tempfile, unittest, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import lightcurves as L

T0, Z, EBV = 59000.3, 0.05, 0.03


class FitSalt(unittest.TestCase):
    """The truth is the SALT2 model itself, so whatever goes wrong here is the fit's own doing."""

    @classmethod
    def setUpClass(cls):
        try:
            import sncosmo
            cls.m = sncosmo.Model("salt2", effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"], effect_frames=["obs"])
        except Exception as e:                    # not installed, or the model file is not on this machine and no network
            raise unittest.SkipTest(f"sncosmo: {e}")
        warnings.simplefilter("ignore")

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

    def test_one_band_measures_no_colour(self):
        for b in ("ztfg", "ztfr"):
            r = self.fit(self.curve((b,)))
            self.assertFalse(r["converged"], b)
            self.assertIn("one band", r["reason"])
            self.assertNotIn("mB", r)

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
        self.assertEqual(self.fit(t)["x1"], want["x1"])
        t = pd.concat([t.assign(usable=True), bad.assign(flux=5.0, flux_err=1.0, usable=False)])
        self.assertEqual(self.fit(t)["rows_dropped"], {"flagged unusable": 4})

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
        for code, kept, lost in (("62", 220, {}), ("0", 220, {}), ("61,62", 0, {61: 220})):
            t, rep = L.clean_ztf_forced(raw_forced(np.random.default_rng(0), 200, code=code)[0], 58985.0)
            self.assertEqual(len(t), kept, code)
            self.assertEqual(rep["lost_codes"], lost)


class Tables(unittest.TestCase):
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

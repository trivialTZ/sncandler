"""Offline tests of starpop on SYNTHETIC templates, spectra and cubes with known answers.  Run: python -m unittest tests/test_starpop.py

The template grid here is a toy (power-law continua with metal and Balmer lines whose depths follow [Z/H] and age), so the
tests check the machinery (weights, light / mass weighting, errors, verdicts, registration), not the astrophysics."""
import importlib.util, os, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sncandler import starpop as SP, hostspec as H

HAVE_PPXF = importlib.util.find_spec("ppxf") is not None
AGES, METS = np.array([0.5, 1.0, 3.0, 10.0]), np.array([-0.6, -0.2, 0.0, 0.2])


def toy_library(path):
    """SYNTHETIC SSP grid in pPXF's npz layout (4 ages x 4 [M/H], 3400-9600 A, FWHM 2.51 A)."""
    lam = np.arange(3400.0, 9600.0, 0.9)
    rng = np.random.default_rng(1)
    metal_l, age_l = rng.uniform(3600, 9400, 300), rng.uniform(3600, 9400, 150)
    balmer = np.array([3889.0, 3970.1, 4101.7, 4340.5, 4861.3, 6562.8])
    s = 2.51 / H.FWHM
    prof_m = sum(np.exp(-0.5 * ((lam - l0) / s) ** 2) for l0 in metal_l)
    prof_a = sum(np.exp(-0.5 * ((lam - l0) / s) ** 2) for l0 in age_l)
    prof_b = sum(np.exp(-0.5 * ((lam - l0) / (3 * s)) ** 2) for l0 in balmer)
    T = np.zeros((lam.size, AGES.size, METS.size))
    for i, a in enumerate(AGES):                              # three line families: metal-, age- and Balmer-sensitive
        for j, m in enumerate(METS):
            c = (lam / 5500.0) ** (-2.5 + 0.9 * np.log10(a) + 0.4 * m)
            prof = 0.10 * 10 ** m * prof_m + 0.10 * (0.3 + np.log10(a / 0.3)) * prof_a + 0.35 / a ** 0.5 * prof_b
            T[:, i, j] = c * np.clip(1 - prof, 0.05, 1) / a ** 0.8            # older = fainter per unit mass formed
    np.savez(path, templates=T, masses=np.outer(1 - 0.08 * np.log10(AGES * 10), np.ones(METS.size)), lam=lam, ages=AGES, metals=METS,
             fwhm=np.full(lam.size, 2.51))
    return T, lam


def spectrum(T, lam, comps, z=0.03, sigma=100.0, snr=60.0, seed=0, fwhm_obs=2.7):
    """SYNTHETIC observed-air spectrum: light fractions at 5500 A, broadened, redshifted, tilted, noisy (S/N per A)."""
    f = sum(fr * T[:, i, j] / np.interp(5500.0, lam, T[:, i, j]) for i, j, fr in comps)
    ln = np.log(lam)
    lg = np.arange(ln[0], ln[-1], 20.0 / 299792.458)
    fl = np.interp(lg, ln, f)
    k = np.arange(-40, 41)
    ker = np.exp(-0.5 * (k / (sigma / 20.0)) ** 2)
    fb = np.convolve(fl, ker / ker.sum(), mode="same")
    wo = np.arange(4600.0, 9300.0, 1.25)
    fo = np.interp(np.log(wo / (1 + z)), lg, fb) * (1 + 0.15 * (wo - 7000) / 2300)
    sd = np.full(wo.size, np.interp(5600 * (1 + z), wo, fo) / (snr * np.sqrt(1.25)))
    return SP.as_table(wo, fo + np.random.default_rng(seed).normal(0, sd), sd ** 2, "air", fwhm=fwhm_obs, source="SYNTHETIC")


@unittest.skipUnless(HAVE_PPXF, "ppxf not installed")
class Population(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.npz = Path(cls.tmp.name) / "toy_ssp.npz"
        cls.T0, cls.lam = toy_library(cls.npz)
        cls.T = SP.Templates(cls.npz)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fit(self, comps, **kw):
        sp = {k: kw.pop(k) for k in ("snr", "seed") if k in kw}
        a = dict(n_draws=12, v_scan=(-300.0, 300.0, 100.0), seed=3)
        a.update(kw)
        return SP.population(spectrum(self.T0, self.lam, comps, **sp), 0.03, self.T, **a)

    def test_single_population_recovered(self):
        p = self.fit([(2, 2, 1.0)])                           # 3 Gyr, [Z/H] 0
        self.assertEqual(p["status"], "ok", p["reasons"])
        self.assertLess(abs(p["zh_lw"] - 0.0), 3 * p["err_zh_lw"] + 0.02)      # within the quoted noise error (about 0.05 here)
        self.assertLess(abs(p["lage_lw"] - np.log10(3e9)), 0.08)
        self.assertLess(abs(p["v_star"]), 15.0)
        self.assertLess(abs(p["sigma_star"] - np.sqrt(100.0 ** 2 + 0.0)), 25.0)   # 2.7 A obs = 2.62 A rest vs 2.51: matched
        self.assertEqual(p["lsf_matched"], 1.0)
        self.assertTrue(0 < p["err_zh_lw"] < 0.1 and np.isfinite(p["corr_lw"]))
        self.assertEqual(p["weights"].shape, (4, 4))
        self.assertAlmostEqual(float(p["weights"].sum()), 1.0, 6)
        self.assertEqual(p["draws"].shape, (p["n_draws_ok"], 4))

    def test_mass_weighting_follows_old_light(self):
        p = self.fit([(3, 3, 0.5), (0, 1, 0.5)], n_draws=0)   # half the light from 0.5 Gyr: most of the mass is old
        self.assertGreater(p["lage_mw"], p["lage_lw"] + 0.2)
        self.assertGreater(p["zh_mw"], p["zh_lw"])

    def test_floor_named_and_added_separately(self):
        p = self.fit([(2, 2, 1.0)], floor="muse_1kpc_m1")
        self.assertAlmostEqual(p["floor_zh_lw"], 0.11)
        self.assertAlmostEqual(p["err_zh_lw_total"], np.hypot(p["err_zh_lw"], 0.11))
        self.assertEqual(p["floor_name"], "muse_1kpc_m1")
        q = self.fit([(2, 2, 1.0)], floor=dict(zh_lw=0.05, note="my repeats"))
        self.assertEqual(q["floor_name"], "my repeats")
        self.assertAlmostEqual(q["floor_zh_mw"], 0.0)

    def test_low_snr_fails_with_reason(self):
        p = self.fit([(2, 2, 1.0)], snr=4.0, n_draws=4)
        self.assertEqual(p["status"], "fail")
        self.assertTrue(any("S/N" in r for r in p["reasons"]))

    def test_mismatch_flagged(self):
        p = self.fit([(2, 2, 1.0)], n_draws=0)
        p.update(mismatch=0.05)
        v = SP._verdict(dict(p), self.T, [[-600.0, 600.0], [5.0, 1000.0]], 10.0, 0.08, 0)
        self.assertEqual(v["status"], "flagged")
        self.assertTrue(any("mismatch" in r for r in v["reasons"]))
        p.update(mismatch=0.2)
        self.assertEqual(SP._verdict(dict(p), self.T, [[-600.0, 600.0], [5.0, 1000.0]], 10.0, 0.08, 0)["status"], "fail")

    def test_regularisation_does_not_hide_mismatch(self):
        t = spectrum(self.T0, self.lam, [(2, 2, 1.)])
        t["flux"] *= 1 + 0.16 * np.sin(t.wave_vac / 6)
        for r in (0., 100.):
            p = SP.population(t, 0.03, self.T, n_draws=0, v_scan=None, regul=r)
            self.assertEqual(p["status"], "fail")
            self.assertGreater(p["mismatch"], 0.08)
            self.assertAlmostEqual(p["eta"], np.sqrt(p["chi2nu"]))

    def test_omitted_chips_never_enter_the_stellar_fit(self):
        t = spectrum(self.T0, self.lam, [(2, 2, 1.)])
        q = t[(t.wave_vac < 5500) | (t.wave_vac > 6200)]
        fit = SP._prepare(q, 0.03, SP.REST_RANGE, lambda x, y: np.ones_like(x, dtype=bool))
        gap = (fit["lam"] * 1.03 > 5510) & (fit["lam"] * 1.03 < 6190)
        self.assertFalse(fit["use"][gap].any())
        self.assertGreater(fit["use"].sum(), 500)

    def test_no_population_weight_is_not_a_measurement(self):
        p = self.fit([(2, 2, 1.)], n_draws=0)
        p.update(SP._summary(np.zeros(self.T.met.size), self.T, np.ones(self.T.met.size)))
        self.assertEqual(SP._verdict(p, self.T, [[-600., 600.], [5., 1000.]], 10., 0.08, 0)["status"], "fail")

    def test_grid_top_flagged(self):
        p = self.fit([(3, 3, 1.0)], n_draws=0)                  # [Z/H] +0.2 = the toy grid's top
        self.assertTrue(p["status"] in ("flagged", "ok"))
        if p["zh_lw"] >= 0.19:
            self.assertTrue(any("grid top" in r for r in p["reasons"]))

    def test_range_too_short(self):
        t = spectrum(self.T0, self.lam, [(2, 2, 1.0)])
        p = SP.population(t[t.wave_vac < 5300], 0.03, self.T, n_draws=0)
        self.assertEqual(p["status"], "fail")

    def test_template_cache_keeps_different_grids_separate(self):
        edge = self.T.lam[100]
        a, b = (self.T.rebinned(80., lo, 6000.)[1] for lo in (edge - .1, edge + .1))
        self.assertGreater(b[0], a[0])

    def test_vacuum_templates_read_as_air(self):
        a = np.load(self.npz)
        with tempfile.TemporaryDirectory() as d:
            v = Path(d) / "vac.npz"
            np.savez(v, **{k: (H.air_to_vac(a[k]) if k == "lam" else a[k]) for k in a.files})
            T = SP.Templates(v)
        self.assertEqual(T.frame_in, "vacuum")
        self.assertLess(np.abs(T.lam - self.T.lam).max(), 1e-3)

    def test_indices_present(self):
        p = self.fit([(2, 2, 1.0)], n_draws=0)
        r = p["indices"]
        self.assertTrue(all(np.isfinite(r[k]) for k in ("Mgb", "Fe5270", "Fe5335")))
        # The toy's randomly placed lines depress both sidebands more than the features.
        self.assertLess(r["Mgb"], 0.)
        self.assertLess(0.72 * r["Fe5270"] + 0.28 * r["Fe5335"], 0.)
        self.assertTrue(np.isnan(r["MgFe_p"]))


class Helpers(unittest.TestCase):
    def test_template_path_message(self):
        old = os.environ.pop("SNCANDLER_TEMPLATES", None)
        try:
            with self.assertRaises(FileNotFoundError) as e:
                SP.template_path()
            self.assertIn("github.com/micappe/ppxf_data", str(e.exception))
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / SP.TEMPLATE_FILES["fsps"]).write_bytes(b"x")
                os.environ["SNCANDLER_TEMPLATES"] = d
                self.assertEqual(SP.template_path(name="fsps").name, SP.TEMPLATE_FILES["fsps"])
        finally:
            os.environ.pop("SNCANDLER_TEMPLATES", None)
            if old is not None:
                os.environ["SNCANDLER_TEMPLATES"] = old

    def test_as_table_frames(self):
        w = np.linspace(5000, 6000, 500)
        t = SP.as_table(w, np.ones(500), np.full(500, 0.01), "air", fwhm=2.5)
        lam, f, var, good = H.rest_frame(t, 0.0)
        self.assertLess(np.abs(lam - w).max(), 1e-3)               # air -> vacuum -> air
        self.assertLess(np.abs(f - 1).max(), 1e-3)
        self.assertTrue(good.all())

    def test_mgfe_combination(self):
        lam = np.arange(5100.0, 5400.0, 0.5)
        f = 1 - 0.3 * np.exp(-0.5 * ((lam - 5176.0) / 3) ** 2) - 0.2 * np.exp(-0.5 * ((lam - 5266.0) / 3) ** 2) - 0.2 * np.exp(-0.5 * ((lam - 5332.0) / 3) ** 2)
        r = SP.mgfe(lam, f, np.full(lam.size, 1e-4))
        self.assertAlmostEqual(r["value"], np.sqrt(r["Mgb"] * (0.72 * r["Fe5270"] + 0.28 * r["Fe5335"])), 10)
        self.assertTrue(0 < r["err"] < 0.1)
        # Two emission features cannot make a positive absorption index.
        self.assertTrue(np.isnan(SP.mgfe(lam, 2 - f, np.full(lam.size, 1e-4))["value"]))

    def test_mgfe_shared_pixels(self):
        # SYNTHETIC: errors dominated by the overlapping Fe5270 and Fe5335 side bands.
        w = np.arange(5100., 5400.)
        f = 1. - sum(0.25 * np.exp(-0.5 * ((w - l) / 3.) ** 2) for l in (5176., 5266., 5332.))
        var = np.full(w.size, 1.e-16)
        i = int(np.flatnonzero(w == 5311.)[0])
        var[i] = 0.01
        h = np.eye(1, len(w), i)[0] * 1.e-5
        derivative = (SP.mgfe(w, f + h, var)["value"] - SP.mgfe(w, f - h, var)["value"]) / 2.e-5
        self.assertAlmostEqual(SP.mgfe(w, f, var)["err"], abs(derivative) * np.sqrt(var[i]), 8)

    def test_mask(self):
        lr = np.array([4861.33, 4900.0, 5892.0, 6000.0])
        ok = SP.continuum_mask(lr, lr * 1.0)
        self.assertEqual(ok.tolist(), [False, True, False, True])


def toy_cube(shift_as=(0.8, -0.6), ps=0.2, n=60):
    """SYNTHETIC cube whose WCS is off by shift_as (cube x, y in arcsec), plus a correct reference image."""
    from astropy.wcs import WCS
    ra0, dec0 = 150.0, 2.0

    def wcs(scale, crpix):
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [ra0, dec0], crpix
        w.wcs.cdelt = [-scale / 3600, scale / 3600]
        return w
    yy, xx = np.mgrid[:n, :n].astype(float)
    gal = lambda x, y: np.exp(-0.5 * (((x - 30) / 6) ** 2 + ((y - 30) / 3.5) ** 2)) + 0.6 * np.exp(-0.5 * (((x - 40) ** 2 + (y - 22) ** 2) / 4))  # noqa: E731
    img = gal(xx, yy)
    wave = np.linspace(5500.0, 7000.0, 120)
    data = img[None] * np.linspace(1.0, 0.8, wave.size)[:, None, None]
    cw = wcs(ps, [31 + shift_as[0] / ps, 31 + shift_as[1] / ps])      # true sky of pixel 30 sits at WCS pixel 30 + shift
    rs = 0.262
    ry, rx = np.mgrid[:50, :50].astype(float)
    rw = wcs(rs, [25.5, 25.5])
    X, Y = cw.all_world2pix(*rw.all_pix2world(rx, ry, 0), 0)          # reference pixel -> where the CORRECT cube WCS puts it
    true_cube_w = wcs(ps, [31, 31])
    X, Y = true_cube_w.all_world2pix(*rw.all_pix2world(rx, ry, 0), 0)
    ref = gal(X, Y)
    cube = dict(wave_vac=wave, data=data, var=np.full(data.shape, 1e-4), unit=1.0, fwhm=np.full(wave.size, 2.6), wcs=cw.celestial,
                instrument="MUSE", frame_in="air")
    return cube, (ref, rw), true_cube_w


class Cube(unittest.TestCase):
    def test_register_and_site(self):
        cube, ref, truth = toy_cube()
        r = SP.register_cube(cube, ref, max_shift=3.0, coarse=0.4, fine=0.1)
        self.assertEqual(r["status"], "ok")
        self.assertLess(abs(r["dx_as"] - 0.8), 0.15)
        self.assertLess(abs(r["dy_as"] + 0.6), 0.15)
        ra, dec = truth.all_pix2world(40.0, 22.0, 0)                    # a 'site' on the knot, true sky position
        s = SP.site_spectrum(cube, float(ra), float(dec), 0.6, registration=r, centre=tuple(float(v) for v in truth.all_pix2world(30.0, 30.0, 0)))
        self.assertEqual(s["position_used"], "registered")
        self.assertLess(abs(s["site"].attrs["x_pix"] - 40.0), 0.8)
        self.assertLess(abs(s["site"].attrs["y_pix"] - 22.0), 0.8)
        self.assertIsNotNone(s["centre"])
        self.assertGreater(s["centre"]["flux"].iloc[0], 0)
        u = SP.site_spectrum(cube, float(ra), float(dec), 0.6)          # no registration: archive WCS, off by 1"
        self.assertEqual(u["position_used"], "archive WCS")
        self.assertGreater(np.hypot(u["site"].attrs["x_pix"] - 40.0, u["site"].attrs["y_pix"] - 22.0), 3.0)
        v = SP.site_spectrum(cube, float(ra), float(dec), 0.6, registration=r, cov_factor=lambda n: 2.0)
        self.assertAlmostEqual(float(v["site"]["ivar"].iloc[5] / s["site"]["ivar"].iloc[5]), 0.25, 6)


if __name__ == "__main__":
    unittest.main()

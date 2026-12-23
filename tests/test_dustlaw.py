"""Offline tests of dustlaw on SYNTHETIC inputs and published coefficients.  Run: python -m unittest tests.test_dustlaw"""
import importlib.util, sys, unittest, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sncandler import dustlaw as D, measure as M

HAS = {m: importlib.util.find_spec(m) is not None for m in ("extinction", "sncosmo", "dust_extinction")}
W = np.geomspace(1100, 30000, 300)


def bb(lam, T=7000.0):
    return 1 / lam ** 5 / (np.exp(1.4388e8 / (lam * T)) - 1)


class Laws(unittest.TestCase):
    @unittest.skipUnless(HAS["extinction"], "extinction package not installed")
    def test_against_extinction_package(self):
        import extinction
        for rv in (2.0, 3.1, 4.5):
            np.testing.assert_allclose(D.ccm89(W, rv), extinction.ccm89(W, 1.0, rv), atol=1e-10)
            np.testing.assert_allclose(D.od94(W, rv), extinction.odonnell94(W, 1.0, rv), atol=1e-10)
            np.testing.assert_allclose(D.f99(W, rv), extinction.fitzpatrick99(W, 1.0, rv), atol=1e-10)

    def test_normalisation_and_range(self):
        for law, v in (("ccm89", 1.0), ("od94", 1.0), ("f99", 0.979)):                     # F99's R_V is set by its anchors
            self.assertAlmostEqual(float(D.LAWS[law](5495.0, 3.1)[0]), v, delta=0.012)
        self.assertTrue(np.isnan(D.ccm89([500.0])[0]) and np.isnan(D.f99([1e6])[0]))
        self.assertTrue(np.all(np.diff(D.f99(np.linspace(3000, 9000, 50), 3.1)) < 0))      # redder = less extinction

    def test_band_ratios_match_schlafly_finkbeiner(self):
        """SF11 Table 6 (F99, R_V 3.1, 7000 K source): ratios between bands agree to 1 %.  Absolute values differ by ~2.5 %
        because SF11's E(B-V) is the broadband one; ours is the law's nominal value."""
        lam = np.linspace(2500, 12000, 4000)
        a = {b: float(D.band_extinction(lam, bb(lam), M.load_filter(M.DATA / "filters_speclite_0.20" / f"{b}.ecsv"), 0.01, 3.1, "f99")) / 0.01
             for b in ("sdss2010-g", "sdss2010-r", "sdss2010-i")}
        self.assertAlmostEqual(a["sdss2010-g"] / a["sdss2010-r"], 3.303 / 2.285, delta=0.01 * 3.303 / 2.285)
        self.assertAlmostEqual(a["sdss2010-r"] / a["sdss2010-i"], 2.285 / 1.698, delta=0.01 * 2.285 / 1.698)
        self.assertAlmostEqual(a["sdss2010-g"] * 0.86, 3.303, delta=0.12)

    def test_narrow_band_equals_law(self):
        lam = np.linspace(3000, 10000, 7001)
        band = (np.array([6000.0, 6001, 6009, 6010]), np.array([0, 1, 1, 0.0]))
        self.assertAlmostEqual(float(D.band_extinction(lam, bb(lam), band, 0.2, 2.5, "od94")), 0.2 * 2.5 * float(D.od94(6005.0, 2.5)[0]), places=3)

    def test_host_dust_is_rest_frame(self):
        lam = np.linspace(2000, 12000, 5001)
        band = (np.array([6400.0, 6410, 6890, 6900]), np.array([0, 1, 1, 0.0]))
        rest = float(D.band_extinction(lam, bb(lam), band, 0.1, 3.1, "f99", z=0.1, frame="rest"))
        obs = float(D.band_extinction(lam, bb(lam), band, 0.1, 3.1, "f99", z=0.1, frame="obs"))
        self.assertGreater(rest, obs)                                                   # rest frame is bluer, more extinction
        self.assertAlmostEqual(rest, 0.31 * float(D.f99(6650 / 1.1, 3.1)[0]), delta=0.01)

    @unittest.skipUnless(HAS["dust_extinction"], "dust_extinction not installed")
    def test_g23_runs(self):
        self.assertAlmostEqual(float(D.g23([5500.0])[0]), 1.0, delta=0.02)


class Costs(unittest.TestCase):
    def test_named_scales_round_trip(self):
        for s in D.COST_SCALES:
            rv = np.array([2.0, 2.5, 3.0])
            np.testing.assert_allclose(D.rv_from_cost(D.cost_from_rv(rv, s), s), rv, atol=1e-6)

    def test_scale_values(self):
        self.assertAlmostEqual(float(D.cost_from_rv(3.1, "snana_f99_lowz")), 3.685, delta=0.002)
        self.assertAlmostEqual(float(D.rv_from_cost(3.94, "snana_f99_des")), 2.51, delta=0.01)
        self.assertAlmostEqual(float(D.cost_from_rv(3.1, "salt3_ccm89_ztf_z05")), 4.03, delta=0.01)
        self.assertAlmostEqual(float(D.cost_from_rv(3.1, "salt3_f99_csp_z02")), 3.81, delta=0.01)

    def test_one_cost_three_labels(self):
        """The trap itself: cost 3.94 is R_V ~3.0 (CCM), ~3.4 (F99 low z) and ~2.5 (F99 DES)."""
        r = [float(D.rv_from_cost(3.94, s)) for s in ("salt3_ccm89_ztf_z05", "snana_f99_lowz", "snana_f99_des")]
        self.assertTrue(2.9 < r[0] < 3.1 and 3.3 < r[1] < 3.5 and 2.45 < r[2] < 2.6, r)

    def test_no_default_scale(self):
        with self.assertRaises(TypeError):
            D.cost_from_rv(3.1)
        with self.assertRaises(KeyError):
            D.cost_from_rv(3.1, "cardelli")

    @unittest.skipUnless(HAS["sncosmo"], "sncosmo not installed")
    def test_refit_reproduces_supplement(self):
        warnings.simplefilter("ignore")
        try:
            r = D.cost_by_refit(3.1, "ccm89", ("ztfg", "ztfr", "ztfi"), 0.05)
        except Exception as e:                        # model files not cached and no network
            self.skipTest(f"sncosmo model unavailable: {e}")
        self.assertAlmostEqual(r["cost"], 4.0326, delta=0.01)


class CoreTail(unittest.TestCase):
    def test_density_normalised(self):
        c = np.linspace(-0.3, 0.3, 6001)
        for err in (0.0, 0.04):
            self.assertAlmostEqual(np.trapezoid(np.exp(D.core_tail_logpdf(c, -0.08, 0.05, 0.06, err, (-0.3, 0.3))), c), 1.0, places=3)

    def test_injection_recovery(self):
        """SYNTHETIC: 30 samples of 1,500 with per-SN colour errors and a |c| < .3 window; bias and coverage of the error."""
        tr = dict(mu=-0.08, sigma=0.05, tau=0.07)
        v, s = [], []
        for k in range(30):
            d = D.simulate_core_tail(1500, tr["mu"], tr["sigma"], tr["tau"], err=np.linspace(0.02, 0.05, 31), window=(-0.3, 0.3), seed=100 + k)
            f = D.fit_core_tail(d["c"], d["err"], (-0.3, 0.3))
            v.append([f["mu"], f["sigma"], f["tau"]]), s.append(f["se"])
        v, s = np.array(v), np.array(s)
        t = np.array(list(tr.values()))
        self.assertTrue(np.all(np.abs(v.mean(0) - t) < 3 * v.std(0) / np.sqrt(30) + 0.002), (v.mean(0), t))
        cover = np.mean(np.abs(v - t) <= s, axis=0)
        self.assertTrue(np.all((cover > 0.45) & (cover < 0.9)), cover)       # Hessian se of sigma is ~20 % small (80 reps: .59)

    def test_ignoring_errors_inflates_width(self):
        d = D.simulate_core_tail(3000, -0.08, 0.04, 0.06, err=0.05, window=(-0.3, 0.3), seed=1)
        self.assertGreater(D.fit_core_tail(d["c"], 0.0)["sigma"], D.fit_core_tail(d["c"], 0.05)["sigma"] + 0.015)

    def test_joint_recovers_dust_cost(self):
        n = 3000
        d = D.simulate_core_tail(n, -0.08, 0.05, 0.07, err=0.03, window=(-0.3, 0.3), beta=2.0, R=3.5, sigma_y=0.09, err_y=0.04, seed=3)
        m = len(d["c"])
        f = D.fit_joint_core_tail(d["c"], d["y"], np.full(m, 0.03), np.full(m, 0.04), 0.0, (-0.3, 0.3))
        self.assertAlmostEqual(f["R"], 3.5, delta=3 * f["se"]["R"] + 0.05)
        self.assertAlmostEqual(f["tau"], 0.07, delta=3 * f["se"]["tau"] + 0.005)
        self.assertTrue(np.isfinite(f["se"]["beta"]))


class OneLaw(unittest.TestCase):
    def setUp(self):
        lam = np.linspace(2500, 20000, 8000)
        self.bands = [(np.array([w - 300, w - 290, w + 290, w + 300]), np.array([0, 1, 1, 0.0])) for w in (4400, 5500, 6400, 7900, 12500, 16500)]
        self.k = lambda rv: np.array([float(D.band_extinction(lam, bb(lam, 10000), b, 0.01, rv, "f99")) / 0.01 for b in self.bands])
        self.cov = np.diag(np.full(6, 0.02 ** 2)) + 0.01 ** 2

    def test_recovers_rv(self):
        d = 0.03 + 0.3 * self.k(2.2) + np.random.default_rng(0).multivariate_normal(np.zeros(6), self.cov)
        r = D.one_law(d, self.cov, self.k, np.arange(1.2, 4.51, 0.1))
        self.assertTrue(r["rv_lo"] - 0.3 <= 2.2 <= r["rv_hi"] + 0.3, r)
        self.assertGreater(r["p"], 0.01)

    def test_rejects_a_non_law(self):
        d = 0.3 * self.k(3.1) * np.array([1, 1, 1, 1, 0.2, 0.2])          # optical dust, near-infrared missing (SYNTHETIC)
        self.assertLess(D.one_law(d, self.cov, self.k, np.arange(1.2, 4.51, 0.1))["p"], 0.01)


if __name__ == "__main__":
    unittest.main()

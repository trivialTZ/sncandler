"""Offline tests of dustlaw on SYNTHETIC inputs and published coefficients. Run with python -m pytest tests/test_dustlaw.py"""
import importlib.util, sys, unittest, unittest.mock, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sncandler import dustlaw as D, measure as M

HAS = {m: importlib.util.find_spec(m) is not None for m in ("extinction", "sncosmo", "iminuit", "dust_extinction")}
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

    def test_calzetti_range_and_own_rv(self):
        self.assertTrue(np.isnan(D.calzetti00([1000.0, 33500.0])).all())                       # published range 1200-22000 A
        self.assertTrue(np.isfinite(D.calzetti00([1200.0, 22000.0])).all())
        self.assertTrue(np.isnan(D.a_lambda(33500.0, 0.3, 4.05, "calzetti00")).all())            # was -0.02 mag: dust that brightens
        k = 2.659 * (-2.156 + 1.509 / 0.55 - 0.198 / 0.55 ** 2 + 0.011 / 0.55 ** 3) + 4.05       # eq. 4 by hand
        self.assertAlmostEqual(float(D.a_lambda(5500.0, 0.3, law="calzetti00")), 0.3 * k, 12)      # R_V 4.05 without being told
        self.assertAlmostEqual(float(D.a_lambda(5500.0, 0.3)[0]), 0.93 * float(D.f99(5500.0, 3.1)[0]), 12)

    def test_spectrum_must_cover_the_band(self):
        """SYNTHETIC 7000 K source cut inside the band: a number from part of the band is not the band's extinction."""
        lam, band = np.linspace(3000, 10000, 3501), (np.array([6500.0, 6510, 8490, 8500]), np.array([0, 1, 1, 0.0]))
        full = float(D.band_extinction(lam, bb(lam), band, 0.3))
        cut = lam <= 7000
        with self.assertRaisesRegex(ValueError, "75 %"):
            D.band_extinction(lam[cut], bb(lam[cut]), band, 0.3)
        with self.assertRaises(ValueError):
            D.band_extinction(lam[lam < 6000], bb(lam[lam < 6000]), band, 0.3, allow_partial=True)       # nothing in common
        self.assertGreater(float(D.band_extinction(lam[cut], bb(lam[cut]), band, 0.3, allow_partial=True)), full + 0.05)
        near = lam <= 8480                                                                        # 1 % missing at the red end is let through
        self.assertAlmostEqual(float(D.band_extinction(lam[near], bb(lam[near]), band, 0.3)), full, delta=0.002)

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

    @unittest.skipUnless(HAS["sncosmo"] and HAS["iminuit"], "requires sncandler[salt]")
    def test_refit_reproduces_supplement(self):
        r = D.cost_by_refit(3.1, "ccm89", ("ztfg", "ztfr", "ztfi"), 0.05)
        self.assertAlmostEqual(r["cost"], 4.0326, delta=0.01)

    @unittest.skipUnless(HAS["sncosmo"] and HAS["iminuit"], "requires sncandler[salt]")
    def test_refit_at_higher_redshift_needs_the_model_errors(self):
        # Independent scale: SNANA simulations of DES at z >= 0.5 with F99 dust. Without the model's errors the refit gives 6.3.
        want = float(D.cost_from_rv(3.1, "snana_f99_des_z_ge_0p5"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = D.cost_by_refit(3.1, "f99", ("desg", "desr", "desi", "desz"), 0.6, modelcov=True)
        self.assertAlmostEqual(r["cost"], want, delta=0.3)
        with self.assertWarnsRegex(UserWarning, "modelcov"):
            r = D.cost_by_refit(3.1, "f99", ("desg", "desr", "desi", "desz"), 0.6)
        self.assertGreater(r["cost"], want + 1)

    @unittest.skipUnless(HAS["sncosmo"] and HAS["iminuit"], "requires sncandler[salt]")
    def test_a_refit_that_did_not_converge_gives_no_cost(self):
        import sncosmo
        real = sncosmo.fit_lc

        def fake(*a, **k):
            r, m = real(*a, **k)
            r.message = "Covariance may not be accurate. Covariance not positive definite."
            return r, m
        with unittest.mock.patch("sncosmo.fit_lc", fake), self.assertRaisesRegex(ValueError, "did not converge"):
            D.cost_by_refit(3.1)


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

    def test_rows_outside_the_window(self):
        """SYNTHETIC, truth tau 0.07: the same sample handed over cut or uncut gives the same fit, and the density is zero outside."""
        d = D.simulate_core_tail(3000, -0.08, 0.05, 0.07, err=0.02, seed=1)
        c, e = d["c"], d["err"]
        i = np.abs(c) <= 0.3
        a, b = D.fit_core_tail(c, e), D.fit_core_tail(c[i], e[i])
        self.assertGreater((~i).sum(), 5)
        self.assertEqual((a["n_outside"], a["n"], b["n_outside"]), (int((~i).sum()), int(i.sum()), 0))
        self.assertAlmostEqual(a["tau"], b["tau"], 6)
        self.assertEqual(float(D.core_tail_logpdf(0.31, -0.08, 0.05, 0.07, 0.02, (-0.3, 0.3))), -np.inf)
        self.assertEqual(float(D.joint_core_tail_loglike(0.31, 0.0, 0.02, 0.05, 0.0, -0.08, 0.0, 0.05, 0.1, 2.0, 3.0, 0.07, (-0.3, 0.3))), -np.inf)

    def test_missing_values_are_dropped_and_counted(self):
        d = D.simulate_core_tail(600, -0.08, 0.05, 0.07, err=0.03, window=(-0.3, 0.3), beta=2.0, R=3.5, sigma_y=0.09, err_y=0.04, seed=5)      # SYNTHETIC
        c, e, y = d["c"].copy(), d["err"].copy(), d["y"].copy()
        c[3], e[10] = np.nan, np.nan
        k = np.isfinite(c) & np.isfinite(e)
        a, b = D.fit_core_tail(c, e), D.fit_core_tail(c[k], e[k])
        self.assertEqual((a["n"], a["n_dropped"]), (int(k.sum()), 2))
        self.assertEqual((a["mu"], a["tau"], a["converged"]), (b["mu"], b["tau"], True))
        y[20] = np.nan
        with unittest.mock.patch.object(D.optimize, "minimize", side_effect=lambda f, x, **kw: D.optimize.OptimizeResult(x=np.asarray(x), fun=f(x), success=True)):
            j = D.fit_joint_core_tail(c, y, e, 0.04, 0.0)                                          # rows only: the optimiser is not needed
        self.assertEqual((j["n"], j["n_dropped"]), (int(k.sum()) - 1, 3))
        self.assertTrue(np.isfinite(j["nll"]))
        for f in (D.fit_core_tail(np.full(50, np.nan)), D.fit_core_tail([0.0, 0.1]), D.fit_joint_core_tail(np.full(50, np.nan), y[:50], 0.03, 0.04, 0.0)):
            self.assertFalse(f["converged"])                                                    # never the starting values
            self.assertTrue(np.isnan(f["tau"]) and f["reason"], f)

    def test_joint_needs_the_error_covariance(self):
        """SYNTHETIC (mB, x1, c) with correlated errors: the full covariance recovers the intrinsic slope 2; calling the errors
        independent gives about 2.75.  Leaving the covariance out is refused."""
        r, n, al = np.random.default_rng(4), 4000, 0.15
        s, rho = np.array([0.05, 0.3, 0.035]), np.array([[1, 0.3, 0.7], [0.3, 1, 0.1], [0.7, 0.1, 1]])
        C = np.broadcast_to(rho * np.outer(s, s), (n, 3, 3))
        u, E, x, e = r.normal(0, 0.045, n), r.exponential(0.08, n), r.normal(0, 1, n), r.multivariate_normal(np.zeros(3), C[0], n)
        zerr = r.uniform(0.02, 0.08, n)
        y = 2.0 * u + 4.0 * E + r.normal(0, 0.1, n) - al * x + e[:, 0] + al * (x + e[:, 1]) + r.normal(0, 1, n) * zerr
        c = -0.08 + u + E + e[:, 2]
        sc, sy, cc = D.tripp_errors(C, al, zerr)
        g = np.array([1.0, al, 0.0])                                                             # y = mB + alpha x1: gradient by hand
        np.testing.assert_allclose(sc, 0.035), np.testing.assert_allclose(cc, g @ C[0] @ [0, 0, 1])
        np.testing.assert_allclose(sy ** 2, g @ C[0] @ g + zerr ** 2)
        with self.assertRaisesRegex(ValueError, "cov_cy"):
            D.fit_joint_core_tail(c, y, sc, sy)
        with self.assertRaisesRegex(ValueError, "alpha"):
            D.fit_joint_core_tail(c, y, cov=C)
        with self.assertRaises(ValueError):
            D.fit_joint_core_tail(c, y, sc, sy, cc, cov=C, alpha=al)                              # two answers to one question
        f = D.fit_joint_core_tail(c, y, cov=C, alpha=al, sigma_mu=zerr)
        self.assertAlmostEqual(f["beta"], 2.0, delta=0.35)
        self.assertAlmostEqual(f["R"], 4.0, delta=0.25)
        self.assertAlmostEqual(f["sigma_y"], 0.1, delta=0.015)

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

    def test_error_of_ebv_includes_rv(self):
        """SYNTHETIC noise draws: the quoted E(B-V) error covers the truth about 68 % of the time and matches the scatter (the
        error at fixed R_V covered 32 %); R_V intervals too."""
        rng = np.random.default_rng(1)
        w = np.array([4400.0, 5500, 6400, 7900, 12500, 16500])
        grid = np.arange(1, 6.001, 0.05)
        K = {round(rv, 6): rv * D.f99(w, rv) for rv in np.r_[grid, 3.1]}
        k = lambda rv: K[round(float(rv), 6)]                                                       # noqa: E731
        for grey in (True, False):
            R = [D.one_law(0.03 * grey + 0.3 * k(3.1) + rng.multivariate_normal(np.zeros(6), self.cov), self.cov, k, grid, grey) for _ in range(300)]
            e, s = np.array([r["ebv"] for r in R]), np.array([r["ebv_err"] for r in R])
            self.assertTrue(0.60 < np.mean(np.abs(e - 0.3) <= s) < 0.78, np.mean(np.abs(e - 0.3) <= s))
            self.assertAlmostEqual(np.median(s) / e.std(), 1.0, delta=0.15)
            self.assertTrue(0.58 < np.mean([r["rv_lo"] <= 3.1 <= r["rv_hi"] for r in R]) < 0.78)
            self.assertLess(np.median([r["ebv_err_fixed_rv"] for r in R]), 0.5 * np.median(s))

    def test_rv_interval_is_not_the_grid(self):
        w = np.array([4400.0, 5500, 6400, 7900, 12500, 16500])
        k = lambda rv: rv * D.f99(w, rv)                                                             # noqa: E731
        r = D.one_law(1.2 * k(3.12), np.diag(np.full(6, 0.004 ** 2)), k)                             # interval narrower than the 0.05 step
        g = np.linspace(3.0, 3.25, 2501)                                                             # chi2 on a fine grid, grey and E profiled by lstsq
        chi = np.array([np.linalg.lstsq(np.c_[np.ones(6), k(v)], 1.2 * k(3.12), rcond=None)[1].sum() for v in g]) / 0.004 ** 2
        self.assertAlmostEqual(r["rv"], 3.12, delta=0.003)
        np.testing.assert_allclose([r["rv_lo"], r["rv_hi"]], [g[chi <= 1].min(), g[chi <= 1].max()], atol=0.003)
        self.assertFalse(r["rv_lo_open"] or r["rv_hi_open"] or r["at_grid_edge"])
        r = D.one_law(0.15 * k(4.6), np.diag(np.full(6, 0.03 ** 2)), k)                                # weak dust: no upper limit inside the grid
        self.assertAlmostEqual(r["rv"], 4.6, delta=0.01)
        self.assertTrue(r["rv_hi_open"] and np.isnan(r["rv_hi"]) and np.isfinite(r["rv_lo"]) and not r["at_grid_edge"], r)
        r = D.one_law(1.2 * k(6.5), np.diag(np.full(6, 0.004 ** 2)), k)                               # beyond the grid: the edge is not a measurement
        self.assertTrue(r["at_grid_edge"] and np.isnan(r["rv"]) and r["rv_hi_open"], r)
        r = D.one_law(0.3 * k(3.1), self.cov, k, [3.1])                                               # one R_V: assumed, not fitted
        self.assertEqual((r["rv"], r["dof"], r["at_grid_edge"]), (3.1, 4, False))
        self.assertAlmostEqual(r["ebv_err"], r["ebv_err_fixed_rv"], 12)
        with self.assertRaises(ValueError):
            D.one_law(np.r_[np.nan, np.zeros(5)], self.cov, k)

    def test_rejects_a_non_law(self):
        d = 0.3 * self.k(3.1) * np.array([1, 1, 1, 1, 0.2, 0.2])          # optical dust, near-infrared missing (SYNTHETIC)
        self.assertLess(D.one_law(d, self.cov, self.k, np.arange(1.2, 4.51, 0.1))["p"], 0.01)


if __name__ == "__main__":
    unittest.main()

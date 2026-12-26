"""Offline tests of _saltcore: band fluxes, derivatives and model errors of a SALT surface against sncosmo, and the least squares.  Every light curve
and surface made here is SYNTHETIC.  Run: python -m pytest -q tests/test_saltcore.py"""
import importlib.util, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sncandler import _saltcore as C, lightcurves as L
import test_lightcurves

T0 = 59000.3
if importlib.util.find_spec("sncosmo"):
    import sncosmo
    OTHER = sncosmo.CompositeMagSystem(bands={"ztfg": ("ab", 0.1), "ztfr": ("ab", -0.2)}, name="two offsets")


@unittest.skipUnless(importlib.util.find_spec("sncosmo"), "requires sncandler[salt]")
class AgainstSncosmo(unittest.TestCase):
    """Same surface, passbands, dust and zero points in both: only the integration differs."""

    def points(self, m, bands, n=80, seed=3):
        rng, z = np.random.default_rng(seed), m.get("z")
        t = T0 + np.sort(np.r_[-20, -19.5, 48.7, 49.4, 50, rng.uniform(-24, 54, n - 5)]) * (1 + z)       # the outer cells of the table and beyond it, too
        return rng.choice(np.array(bands), n), t, rng.uniform(20, 30, n), np.array(["ab", OTHER], object)[(rng.random(n) < 0.5).astype(int)]

    def test_flux(self):
        for model, z, bands in (("salt2", 0.05, ("ztfg", "ztfr")), ("salt2", 0.4, ("ztfr",)), ("salt3", 0.05, ("ztfg", "ztfr")), ("salt3", 0.7, ("ztfr",))):
            for law, rv in (("f99", 3.1), ("ccm89", 2.6)):
                m = L._salt_model(model, None, z, 0.2, law, rv)
                b, t, zp, system = self.points(m, bands)
                for x0, x1, c in ((1e-3, 0.0, 0.0), (2e-5, -3.0, 1.2), (1e-4, 2.5, -0.3)):
                    m.set(t0=T0, x0=x0, x1=x1, c=c)
                    theirs = sncosmo.Model.bandflux(m, b, t, zp, system)
                    np.testing.assert_allclose(m.bandflux(b, t, zp, system), theirs, atol=1e-12 * np.abs(theirs).max(), rtol=1e-12)
                self.assertEqual(np.ndim(m.bandflux(bands[0], T0)), 0)
                self.assertAlmostEqual(m.bandflux(bands[0], T0) / sncosmo.Model.bandflux(m, bands[0], T0), 1, 12)

    def test_no_points(self):
        m = L._salt_model("salt3", None, 0.05, 0.1, "f99", 3.1)
        m.set(t0=T0, x0=1e-3)
        self.assertEqual(m.bandflux("ztfg", []).shape, (0,))
        self.assertEqual(m.bandflux(np.array([], str), np.array([]), np.array([]), "ab").shape, (0,))
        self.assertEqual([v.shape for v in m.bandfluxcov(np.array([], str), np.array([]))], [(0,), (0, 0)])

    def test_unusual_passbands(self):
        """An AggregateBandpass, a band narrower than the grid, one with a hole and zero edges, and a user band without a name."""
        x = np.arange(4000.0, 7000.0, 10)
        bands = [sncosmo.get_bandpass("megacampsf::g", 13.0), sncosmo.Bandpass([5000, 5000.01], [1, 1], name="line"), sncosmo.Bandpass([4000, 4500, 5000], [0, 1, 0]),
                 sncosmo.Bandpass(x, np.where((x > 4500) & (x < 6500) & (np.abs(x - 5500) > 200), 1.0, 0.0), name="hole")]
        m = L._salt_model("salt2", None, 0.001, -0.3, "ccm89", 1.7)
        m.set(t0=T0, x0=1e-3, x1=-1.7, c=0.4)
        t = T0 + np.array([30.0, -5, 0, 0, 12, -20, 50, 51])
        for b in bands:
            theirs = sncosmo.Model.bandflux(m, b, t)
            np.testing.assert_allclose(m.bandflux(b, t), theirs, atol=1e-12 * theirs.max(), rtol=1e-12)

    def test_a_band_at_the_edge_of_the_surface(self):
        """In the outermost cells of the table the interpolation is linear in both directions; the edge of the model itself is an error."""
        m = L._salt_model("salt3", None, 0.3, 0.1, "f99", 3.1)
        m.set(t0=T0, x0=1e-3, x1=1.5, c=0.2)
        edge = 2000.0 * 1.3
        low, out = sncosmo.Bandpass([edge + 2, edge + 200, edge + 400], [0.5, 1, 0], name="low"), sncosmo.Bandpass([edge - 30, edge + 200, edge + 400], [0.5, 1, 0], name="out")
        t = T0 + np.linspace(-26, 65, 200)
        b = np.array([low] * 200, object)
        theirs = sncosmo.Model.bandflux(m, b, t)
        np.testing.assert_allclose(m.bandflux(b, t), theirs, atol=1e-12 * theirs.max(), rtol=1e-10)
        with self.assertRaisesRegex(ValueError, "outside spectral range"):
            m.bandflux(out, t)

    def test_derivatives(self):
        m = L._salt_model("salt3", None, 0.12, 0.05, "f99", 3.1)
        light = m.light(*self.points(m, ("ztfg", "ztfr")))
        p, steps = np.array([T0 + 0.21, 1e-3, 1.1, 0.3]), (1e-4, 1e-7, 1e-4, 1e-5)
        f, J = light.slopes(p)
        np.testing.assert_array_equal(f, light.flux(p))
        for k, h in enumerate(steps):
            e = h * np.eye(4)[k]
            np.testing.assert_allclose(J[:, k], (light.flux(p + e) - light.flux(p - e)) / (2 * h), atol=1e-5 * np.abs(J[:, k]).max())

    def test_model_errors(self):
        """The diagonal is that of sncosmo with the repaired variance; a night shares it, and a filter the part that does not follow the phase."""
        with tempfile.TemporaryDirectory() as folder:
            surface = test_lightcurves.FitSalt.salt3_surface(folder)                         # with negative interpolated variances
            for model, day in (("salt2", np.arange(-14, 45, 0.37)), ("salt3", np.arange(-14, 45, 0.37)), (surface, np.arange(-14, 45, 0.37))):
                m, z = L._salt_model(model, None, 0.08, 0.0, "f99", 3.1, 0.0), 0.08
                m.set(t0=T0, x0=1e-3, x1=0.7, c=0.1)
                for name in ("ztfg", "ztfr"):
                    b = sncosmo.get_bandpass(name).shifted(1 / (1 + z))
                    R = m._bandflux_rcov(np.array([name] * len(day)), T0 + day * (1 + z))
                    k = float(m.source._colordisp(b.wave_eff)) ** 2
                    np.testing.assert_allclose(R[0, 1:], k, rtol=1e-4)
                    np.testing.assert_allclose(np.diag(R), k + m.source._bandflux_rvar_single(b, day), rtol=2e-3)
        m.night = 0.5
        t = T0 + np.array([0.0, 0.01, 0.02, 3.0, 3.01])
        R = m._bandflux_rcov(np.array(["ztfg", "ztfg", "ztfr", "ztfg", "ztfr"]), t)
        self.assertAlmostEqual(R[0, 1] / np.sqrt(R[0, 0] * R[1, 1]), 1, 6)
        self.assertEqual(R[0, 2], 0)
        self.assertLess(R[0, 3], 0.9 * R[0, 0])
        self.assertGreater(np.linalg.eigvalsh(R).min(), -1e-12)


class LeastSquares(unittest.TestCase):
    def setUp(self):
        x = np.linspace(0, 4, 30)
        self.slopes = lambda p: (p[0] * np.exp(-p[1] * x) + p[2], np.stack([np.exp(-p[1] * x), -p[0] * x * np.exp(-p[1] * x), np.ones(30)], 1))
        self.y = self.slopes((3.0, 1.3, 0.5))[0] + np.random.default_rng(0).normal(0, 0.05, 30)

    def test_minimum_errors_and_limits(self):
        from scipy.optimize import least_squares
        inf = np.full(3, np.inf)
        W = np.eye(30) / 0.05 ** 2
        for high in (inf, np.array([np.inf, 1.0, np.inf])):
            p, c2, A, ok = C.least_squares(self.slopes, self.y, W, np.array([1.0, 0.1, 0.0]), -inf, high, inf, tol=1e-6)
            r = least_squares(lambda p: (self.slopes(p)[0] - self.y) / 0.05, [1.0, 0.1, 0.0], bounds=(-np.inf, high), xtol=1e-12, ftol=1e-14, gtol=1e-12)
            self.assertTrue(ok)
            np.testing.assert_allclose(p, r.x, atol=1e-4)
            self.assertAlmostEqual(c2, 2 * r.cost, 4)
        fit = C.fit(self.slopes, lambda p: np.zeros((30, 30)), self.y, np.eye(30) * 0.05 ** 2, [1.0, 0.1, 0.0], -inf, high, inf)
        self.assertEqual(fit.p[1], 1.0)
        self.assertTrue((fit.cov[1] == 0).all() and fit.cov[0, 0] > 0)              # held on its limit, the others for it fixed

    def test_a_covariance_that_makes_the_solution_jump_to_and_fro(self):
        """A straight mean whose weights depend on the mean: taken in full steps the solution alternates for ever."""
        y = np.array([0.0, 1.0])
        slopes = lambda p: (np.repeat(p, 2), np.ones((2, 1)))                                          # noqa: E731
        covariance = lambda p: np.diag(1e-2 * np.exp(6 * np.array([-1.0, 1.0]) * (p[0] - 0.5)))          # noqa: E731
        fit = C.fit(slopes, covariance, y, np.eye(2) * 1e-6, np.array([0.3]), [-9.0], [9.0], [9.0], bare=False)
        self.assertTrue(fit.ok)
        self.assertAlmostEqual(fit.p[0], 0.5, 2)


class ScanStep(unittest.TestCase):
    def test_one_redshift_whose_errors_change_with_the_solution(self):
        """As the straight mean above, inside the four parameters of a SALT fit: up to 0.11 this redshift was lost, and with several of them the whole scan."""
        A = np.vstack([np.eye(4), [0, 0, 1, 0], [0, 0, 1, 0]])

        class Points:
            def slopes(self, p):
                return A @ p, A

            def covariance(self, p, flux=None):
                return np.diag([1e-4, 1e-4, 1e4, 1e-4, *(1e-2 * np.exp(6 * np.array([-1.0, 1.0]) * (p[2] - 0.5)))])
        found = L._solve_at(Points(), np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]), np.eye(6) * 1e-6, [0.0, 1.0, 0.3, 0.0])
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found[0][2], 0.5, 1)


@unittest.skipUnless(importlib.util.find_spec("sncosmo"), "requires sncandler[salt]")
class Selection(unittest.TestCase):
    def test_empty_nights_do_not_choose_the_date(self):
        """A short curve after a long quiet season: a date years or weeks early covers more points, but the detections are what a date has to explain."""
        m = L._salt_model("salt2", None, 0.11, 0.05, "f99", 3.1)
        m.set(t0=T0, x0=5e-4, x1=0.5, c=0.0)
        rng, out = np.random.default_rng(8), []
        for b in ("ztfg", "ztfr"):
            t = T0 + np.r_[np.arange(-70, -10, 1.0), np.arange(-9, 6, 3.0)] + rng.uniform(0, 0.2)
            f = m.bandflux(b, t, 25.0, "ab")
            e = np.full(t.size, 0.03 * f.max())
            out.append(pd.DataFrame(dict(mjd=t, band=b, flux=f + rng.normal(0, e), flux_err=e, zp=25.0)))
        d = pd.concat(out, ignore_index=True)
        r = L.fit_salt(d, 0.11, 0.05, model="salt2")
        self.assertTrue(r["converged"], r["reason"])
        self.assertLess(abs(r["t0"] - T0), 5)
        self.assertNotIn("at_bound", r["quality"])


@unittest.skipUnless(importlib.util.find_spec("sncosmo"), "requires sncandler[salt]")
class Solutions(unittest.TestCase):
    """Which of several minima a fit ends in."""

    def test_a_curve_of_the_rise_alone_keeps_to_the_nearest_solution(self):
        """Six nights in two bands before maximum.  A first step of 5 d carried these to the end of the reach of t0, and from there to x1 = 3 to 5."""
        m = L._salt_model("salt2", None, 0.05, 0.02, "f99", 3.1)
        m.set(t0=T0, x0=1e-3, x1=0.0, c=0.0)
        for seed in (132, 343, 398):
            rng, out = np.random.default_rng(seed), []
            top = max(m.bandflux(b, T0, 25.0, "ab") for b in ("ztfg", "ztfr"))
            for b in ("ztfg", "ztfr"):
                t = T0 + np.sort(rng.uniform(-15, -1, 6)) * 1.05
                e = np.full(6, 0.05 * top)
                out.append(pd.DataFrame(dict(mjd=t, band=b, flux=m.bandflux(b, t, 25.0, "ab") + rng.normal(0, e), flux_err=e, zp=25.0)))
            r = L.fit_salt(pd.concat(out, ignore_index=True), 0.05, 0.02, model="salt2")
            self.assertEqual((r["quality"], r["n"]), ("ok", 12), seed)
            self.assertLess(abs(r["x1"]), 3, seed)

    def test_two_redshifts_are_compared_by_likelihood(self):
        """Five bands at z = .4 with z_phot = .45 +- .05, colours off by 5 % per band.  A second solution at z = .51 to .54 has the smaller chi2, because
        the model's errors are larger there, and the smaller likelihood."""
        names, z = ("synu", "syng", "synr", "syni", "synz"), 0.4
        for b, lo, hi in zip(names, (3300, 4000, 5500, 6900, 8200), (4000, 5500, 7000, 8200, 9300)):
            sncosmo.register(sncosmo.Bandpass(np.linspace(lo, hi, 9), [0, 0.7, 1, 1, 1, 1, 1, 0.7, 0], name=b), b, force=True)
        m = L._salt_model("salt3", None, z, 0.0, "f99", 3.1)
        m.set(t0=T0, x0=1e-5, x1=0.0, c=0.0)
        for seed in (108, 151):
            rng, out = np.random.default_rng(seed), []
            for b in names:
                t = T0 + np.arange(-14, 40, 5.0) * (1 + z) + rng.uniform(0, 3)
                f = m.bandflux(b, t, 25.0, "ab")
                e = np.full(t.size, 0.05 * f.max())
                f = f * (1 + rng.normal(0, 0.05))
                out.append(pd.DataFrame(dict(mjd=t, band=b, flux=f + rng.normal(0, e), flux_err=e, zp=25.0)))
            r = L.fit_salt_photoz(pd.concat(out, ignore_index=True), 0.45, 0.05, 0.0)
            self.assertTrue(r["converged"], r["reason"])
            self.assertLess(abs(r["z"] - z), 0.04, seed)


if __name__ == "__main__":
    unittest.main()

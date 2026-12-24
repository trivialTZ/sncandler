"""Offline tests of lcparams on SYNTHETIC light curves with known answers.  Run: python -m unittest tests.test_lcparams

Generator: an analytic rise x decline shape (no package needed) and, when sncosmo is installed, SALT3 itself.
Truth is always the noiseless generator's own maximum and decline, in the same observer band at rest-frame phases.
"""
import importlib.util, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sncandler import lcparams as P

HAS_SNCOSMO = importlib.util.find_spec("sncosmo") is not None


def shape(t, t0=0.0, rise=4.0, fall=22.0, bump=0.0, t_bump=28.0, w_bump=6.0):
    """SYNTHETIC flux: logistic rise times exponential fall, optional Gaussian second bump (rest days)."""
    x = np.asarray(t, float) - t0
    return np.exp(-x / fall) / (1 + np.exp(-x / rise)) + bump * np.exp(-0.5 * ((x - t_bump) / w_bump) ** 2)


def truth(f, lo=-10.0, hi=20.0, d=15.0):
    g = np.arange(lo, hi, 1e-4)
    v = f(g)
    i = np.argmax(v)
    return g[i], -2.5 * np.log10(f(np.array([g[i] + d]))[0] / v[i])


def sample(f, cadence, noise, z=0.0, seed=0, span=(-18.0, 60.0), t_off=58000.0):
    r = np.random.default_rng(seed)
    p = np.arange(span[0], span[1], cadence) + r.uniform(0, cadence)
    e = np.full(len(p), noise * f(np.linspace(-10, 20, 3001)).max())
    return t_off + p * (1 + z), f(p) + r.normal(0, e), e


class Peak(unittest.TestCase):
    def test_missing_observations_cannot_set_the_reference_epoch(self):
        t, y, e = sample(shape, 2., 0.01, seed=8)
        base = P.peak(t, y, e, n_draws=40)
        x = np.r_[t, np.nan, 58030., 58032., 58040.]
        f = np.ma.array(np.r_[y, 10., np.inf, 100., 10000.])
        f[-1] = np.ma.masked
        er = np.r_[e, 0.01, 0.01, np.inf, 0.01]
        self.assertEqual(P.anchor(x, f, er), P.anchor(t, y, e))
        r = P.peak(x, f, er, n_draws=40)
        self.assertEqual(r["n_fit"], base["n_fit"])
        self.assertAlmostEqual(r["dm15"], base["dm15"], places=8)
        for z in (-1., np.nan):
            with self.assertRaisesRegex(ValueError, "z_hel"):
                P.peak(t, y, e, z_hel=z)

    def test_shared_flux_error_in_gp_and_peak(self):
        """A common SYNTHETIC baseline shift survives dense sampling. Verify GP against the conditional normal directly."""
        t, y, e = sample(shape, 2., 0.005, seed=11)
        C = np.diag(e ** 2) + 0.015 ** 2
        p = t - 58000.
        gp = P.fit_gp(p, y, e, flux_cov=C)
        K = P._m32(p, p, gp["amp"] * gp["scale"], gp["ell"])
        np.testing.assert_allclose(P.gp_mean(gp, p), K @ np.linalg.solve(K + C, y), atol=1e-9)
        r = P.peak(t, y, e, zp=25., seed=7, flux_cov=C)
        self.assertTrue(r["ok"], r["reason"])
        self.assertGreater(r["peak_mag_err"], 3 * P.peak(t, y, e, zp=25., seed=7)["peak_mag_err"])
        with self.assertRaisesRegex(ValueError, "flux_cov"):
            P.peak(t, y, e, flux_cov=C[1:, 1:])
        C[0, 1] = C[1, 0] = 10.
        with self.assertRaisesRegex(ValueError, "flux_cov"):
            P.fit_gp(t, y, e, flux_cov=C)

    def test_noiseless_dense(self):
        f = lambda t: shape(t, rise=4, fall=20)  # noqa: E731
        tm, dm = truth(f)
        m, y, e = sample(f, 1.0, 1e-4)
        o = P.peak(m, y, e)
        self.assertTrue(o["ok"], o["reason"])
        self.assertAlmostEqual(o["t_max_mjd"] - 58000, tm, delta=0.05)
        self.assertAlmostEqual(o["dm15"], dm, delta=0.01)

    def test_time_dilation(self):
        f = lambda t: shape(t, rise=4, fall=20)  # noqa: E731
        tm, dm = truth(f)
        z = 0.08
        m, y, e = sample(f, 1.0, 1e-4, z=z)
        o = P.peak(m, y, e, z_hel=z)
        self.assertAlmostEqual(o["t_max_mjd"] - 58000, tm * (1 + z), delta=0.06)
        self.assertAlmostEqual(o["dm15"], dm, delta=0.01)
        self.assertGreater(abs(P.peak(m, y, e, z_hel=0.0)["dm15"] - dm), 0.05)          # forgetting (1 + z) is visible

    def test_injections_bias_and_error_coverage(self):
        """SYNTHETIC, 3 widths x 40 draws, 2-d cadence, 3 % noise: median bias small, quoted errors cover the truth."""
        bt, bd, pt, pd_ = [], [], [], []
        for fall in (14.0, 20.0, 30.0):
            f = lambda t, fall=fall: shape(t, rise=4, fall=fall)  # noqa: E731
            tm, dm = truth(f)
            for k in range(40):
                m, y, e = sample(f, 2.0, 0.03, seed=k)
                o = P.peak(m, y, e, n_draws=300, seed=k)
                if o["ok"]:
                    bt.append(o["t_max_mjd"] - 58000 - tm), bd.append(o["dm15"] - dm)
                    pt.append(bt[-1] / o["t_max_err"]), pd_.append(bd[-1] / o["dm15_err"])
        self.assertGreater(len(bd), 100)
        self.assertLess(abs(np.median(bd)), 0.03)
        self.assertLess(abs(np.median(bt)), 0.4)                    # Matern smoothing pulls t_max early by ~.1-.4 d at 2-3 d cadence
        for p in (pt, pd_):
            c = np.mean(np.abs(p) <= 1)
            self.assertTrue(0.6 <= c <= 0.97, c)                    # conservative, never too small

    def test_named_failures(self):
        f = lambda t: shape(t)  # noqa: E731
        m, y, e = sample(f, 2.0, 0.02)
        self.assertEqual(P.peak(m[:2], y[:2], e[:2], t_ref=58000.0)["reason"], "lt3_points_in_window")
        k = ~((m - 58000 > 12) & (m - 58000 < 28))
        self.assertIn("no_point_in_p10_p20", P.peak(m[k], y[k], e[k])["reason"])
        o = P.peak(m, y, e * 30, t_ref=58000.0)
        self.assertIn("no_snr5_within_3d_of_tmax", o["reason"])
        self.assertFalse(o["ok"])
        k = m - 58000 > 7                                            # found after peak: passes the rules but is not bracketed
        self.assertFalse(P.peak(m[k], y[k], e[k], t_ref=58008.0)["bracketed"])

    def test_a_curve_that_swings_through_a_gap_is_no_peak(self):
        """SYNTHETIC: six points on three nights, whose visits differ by more than their errors.  The mean curve stands 1.7 mag above them."""
        t, y = 59000 + np.array([0, 0.02, 3.0, 3.02, 16.0, 16.02]), np.array([1000, 1500.0, 5200, 6000, 21000, 24000])
        r = P.peak(t, y, np.full(6, 60.0), 0.05, zp=31.4)
        self.assertLess(r["peak_mag"], 31.4 - 2.5 * np.log10(y.max()) - 1)
        self.assertIn("peak_not_constrained", r["reason"])
        self.assertFalse(r["ok"])

    def test_negative_fluxes_kept(self):
        f = lambda t: shape(t)  # noqa: E731
        m, y, e = sample(f, 2.0, 0.08, seed=3)
        self.assertTrue((y < 0).any())
        o = P.peak(m, y, e)
        self.assertGreater(o["n_fit"], int(np.sum((m - 58000 >= -18) & (m - 58000 <= 50))) - 1)

    def test_unconstrained_decline_is_not_ok(self):
        r = P.peak(*sample(shape, 2., .02, seed=1), deltas=(15., 80.), n_draws=100, seed=1)
        self.assertTrue(np.isfinite(r["dm15_err"]))
        self.assertFalse(r["ok"])
        self.assertIn("nonpositive_draws_at_80", r["reason"])

    def test_rise_and_magnitude(self):
        f = lambda t: shape(t, rise=4, fall=20)  # noqa: E731
        tm, _ = truth(f)
        m, y, e = sample(f, 1.0, 1e-4)
        o = P.peak(m, y * 1e4, e * 1e4, deltas=(-10.0, 15.0), zp=25.0)
        self.assertAlmostEqual(o["dm-10"], -2.5 * np.log10(f(np.array([tm - 10]))[0] / f(np.array([tm]))[0]), delta=0.02)
        self.assertAlmostEqual(o["peak_mag"], 25 - 2.5 * np.log10(1e4 * f(np.array([tm]))[0]), delta=0.005)

    @unittest.skipUnless(HAS_SNCOSMO, "sncosmo not installed")
    def test_salt3_ztf_like(self):
        """SYNTHETIC SALT3 (x1 -2, 0, 2) in ZTF g at z .05, 3-d cadence, 3 % noise."""
        import sncosmo
        z, r, d = 0.05, np.random.default_rng(1), []
        for x1 in (-2.0, 0.0, 2.0):
            mo = sncosmo.Model("salt3")
            mo.set(z=z, t0=60000.0, x0=1e-3, x1=x1, c=0.0)
            tt = np.arange(59975, 60070, 0.01)
            fl = mo.bandflux("ztfg", tt, zp=25, zpsys="ab")
            i = np.argmax(fl)
            dm = -2.5 * np.log10(np.interp(tt[i] + 15 * (1 + z), tt, fl) / fl[i])
            for k in range(15):
                mj = np.sort(59980 + r.uniform(0, 3) + np.arange(0, 80, 3.0))
                e = np.full(len(mj), 0.03 * fl.max())
                o = P.peak(mj, mo.bandflux("ztfg", mj, zp=25, zpsys="ab") + r.normal(0, e), e, z_hel=z, n_draws=300, seed=k)
                if o["ok"]:
                    d.append((o["dm15"] - dm, o["dm15_err"]))
        d = np.array(d)
        self.assertLess(abs(np.median(d[:, 0])), 0.08)      # length scale at its 20-d bound: dm15 .03-.06 low at 3-d cadence
        self.assertGreater(np.mean(np.abs(d[:, 0]) <= d[:, 1]), 0.6)


class Colour(unittest.TestCase):
    def test_colour_curve(self):
        fb = lambda t: shape(t, rise=4, fall=16)  # noqa: E731
        fr = lambda t: 0.8 * shape(t, t0=1.5, rise=4, fall=26)  # noqa: E731
        tm, _ = truth(fb)
        mb, yb, eb = sample(fb, 1.0, 0.005, seed=1)
        mr, yr, er = sample(fr, 1.0, 0.005, seed=2)
        o = P.colour((mb, yb, eb, 25.0), (mr, yr, er, 25.2), phases=(0.0, 15.0))
        t = o["peak"]["t_max_mjd"] - 58000                           # colour at the MEASURED blue maximum (t_max itself: see Peak)
        want = [-0.2 - 2.5 * np.log10(fb(np.array([t + p]))[0] / fr(np.array([t + p]))[0]) for p in (0.0, 15.0)]
        np.testing.assert_allclose(o["colour"], want, atol=0.02)
        self.assertLess(abs(t - tm), 0.5)
        self.assertTrue(np.all(o["colour_err"] < 0.03) and o["ok"], o)


    def curves(self, seed, shift=2.0):
        """SYNTHETIC blue and red skewed Gaussians, 2-d cadence, 1.5 % noise."""
        r = np.random.default_rng(seed)
        out = []
        for c in (0.0, shift):
            t = 59000 + np.arange(-16, 45, 2.0) + r.uniform(0, 2, 31)
            p = t - 59000 - c
            f = 1000 * np.exp(-0.5 * (p / np.where(p < 0, 9.0, 16.0)) ** 2)
            e = np.hypot(15.0, 0.01 * f)
            out.append((t, f + r.normal(0, e), e, 25.0))
        return out

    def test_one_phase_and_bad_rows(self):
        blue, red = self.curves(1)
        want = P.colour(blue, red)
        got = P.colour(blue, red, phases=(0.0,))
        self.assertAlmostEqual(got["colour"][0], want["colour"][0], 9)
        self.assertEqual(got["cov"].shape, (1, 1))
        self.assertTrue(0.005 < got["colour_err"][0] < 0.1)
        for f, e in ((np.nan, 5.0), (5.0, np.nan), (5.0, 0.0)):              # one bad row more changes nothing
            worse = [tuple(np.append(v, x) for v, x in zip(b[:3], (59001.0, f, e))) + (25.0,) for b in (blue, red)]
            np.testing.assert_allclose(P.colour(*worse)["colour"], want["colour"], atol=1e-6)
        self.assertIn("lt3_points", P.colour(tuple(v[:2] for v in blue[:3]) + (25.0,), red)["reason"])

    def test_undefined_phase_does_not_destroy_earlier_covariance(self):
        blue, red = self.curves(1)
        red[1][red[0] > 59030.] = -1000.
        got = P.colour(blue, red, phases=(0., 15., 38.), n_draws=100, seed=7)
        self.assertFalse(got["ok"])
        self.assertIn("nonpositive_draws", got["reason"])
        self.assertTrue(np.isnan(got["colour"][-1]))
        self.assertTrue(np.isnan(got["cov"][-1]).all())
        self.assertTrue(np.isfinite(got["cov"][:2, :2]).all())
        np.testing.assert_allclose(np.diag(got["cov"])[:2], got["colour_err"][:2] ** 2)
        pk = P.peak(*blue[:3], n_draws=100, seed=7)
        self.assertAlmostEqual(got["peak"]["dm15_err"], pk["dm15_err"])

    def test_short_draw_set_does_not_report_ok_with_missing_errors(self):
        got = P.colour(*self.curves(1), phases=(0.,), n_draws=20)
        self.assertTrue(np.isfinite(got["colour_err"]).all() or not got["ok"])

    def test_fractional_phase_at_edge_of_peak_draw_search(self):
        """A draw peaks at the last search tick. Rounding the sum and the parts can differ by one tick."""
        from unittest.mock import patch
        blue, red = self.curves(1)

        def rising(gp, times, n, rng):
            return np.broadcast_to(1. + np.arange(len(times))[:, None], (len(times), n))

        with patch.object(P, "gp_draws", side_effect=rising):
            p = P.peak(*blue[:3], deltas=(15.275,), n_draws=30)
            self.assertEqual(p["dm15.275_err"], 0.)
            o = P.colour(blue, red, phases=(15.275,), n_draws=30)
            self.assertEqual(o["colour_err"][0], 0.)

    def test_errors_before_the_maximum(self):
        """At -7 and -9 d the error came from the other end of the grid: 5 to 10 times the real scatter."""
        ph = (-9.0, -7.0, 0.0)
        o = [P.colour(*self.curves(s), phases=ph, n_draws=200) for s in range(25)]
        ratio = np.median([x["colour_err"] for x in o], axis=0) / np.std([x["colour"] for x in o], axis=0)
        self.assertTrue(np.all((ratio > 0.6) & (ratio < 2.5)), ratio)


class SecondMax(unittest.TestCase):
    def test_peak_on_boundary_and_full_strength_window(self):
        """Changing only the reference date must not change the requested integration interval."""
        p = np.arange(-14., 60., 1.5)
        t = np.r_[p, p + 0.5]
        lam = np.repeat([6400., 4800.], len(p))
        y = np.r_[shape(p, rise=4, fall=18, bump=.18, t_bump=27), shape(p + 0.5, rise=4, fall=14)]
        e = np.maximum(.004, .03 * np.abs(y))
        y += np.random.default_rng(0).normal(0, e)

        def at(shift):
            return P.second_maximum(t + shift, lam, y, e, 6400., 6400., n_draws=10, f2_window=(44., 48.))

        a, b = at(0.), at(2.)
        self.assertGreater(a["F2"], 0.04)
        self.assertAlmostEqual(a["F2"], b["F2"], delta=.002)
        self.assertAlmostEqual(a["t2"], b["t2"], delta=.05)
        bad = at(12.)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["reason"], "peak_at_window_edge")

    def test_inflection_and_strength(self):
        """SYNTHETIC two bands with a second bump: t2 = first + to - zero of d2F/dt2 13-35 d after the peak."""
        f = lambda t: shape(t, rise=4, fall=18, bump=0.18, t_bump=27)  # noqa: E731
        g = lambda t: shape(t, rise=4, fall=14)  # noqa: E731
        tm, _ = truth(f)
        tt = np.arange(-15, 50, 1e-3)
        d2 = np.gradient(np.gradient(f(tt), tt), tt)
        w = (tt >= tm + 13) & (tt <= tm + 35)
        i = np.flatnonzero((d2[w][:-1] > 0) & (d2[w][1:] <= 0))[0]
        t2 = tt[w][i] - tm
        w = (tt >= tm + 15) & (tt <= tm + 40)
        F2 = np.trapezoid(f(tt[w]) / f(np.array([tm]))[0], tt[w]) / 25
        p = np.arange(-14.0, 49.0, 1.5)
        t = np.r_[p, p + 0.5]
        lam = np.r_[np.full(len(p), 6400.0), np.full(len(p), 4800.0)]
        y = np.r_[f(p), g(p + 0.5)]
        e = np.maximum(0.004, 0.03 * np.abs(y))
        o = P.second_maximum(t, lam, y + np.random.default_rng(0).normal(0, e), e, 6400.0, 6400.0, n_draws=100)
        self.assertTrue(o["ok"], o["reason"])
        self.assertAlmostEqual(o["t2"], t2, delta=2.0)               # smoothing pulls t2 early (-1.4 d here); the error does not cover it
        self.assertLess(o["t2"], t2)
        self.assertAlmostEqual(o["F2"], F2, delta=0.02)
        p = np.arange(-14.0, 49.0, 0.7)                              # dense, 0.5 % noise: the bias goes away
        t, lam, y = np.r_[p, p + 0.3], np.r_[np.full(len(p), 6400.0), np.full(len(p), 4800.0)], np.r_[f(p), g(p + 0.3)]
        e = np.maximum(0.004, 0.005 * np.abs(y))
        self.assertAlmostEqual(P.second_maximum(t, lam, y + np.random.default_rng(0).normal(0, e), e, 6400.0, 6400.0, n_draws=50)["t2"], t2, delta=0.3)

    def test_coverage_rules(self):
        t = np.array([-5, -3, 2, 4, 12, 18, 25, 33.0])
        b = np.array(["r"] * 8)
        self.assertIn("lt2_bands_detected", P.second_max_coverage(t, b, np.ones(8), np.full(8, 0.1), "r"))
        b[:3] = "g"
        self.assertEqual(P.second_max_coverage(np.r_[t, -2, -1], np.concatenate([b, ["r", "r"]]), np.ones(10), np.full(10, 0.1), "r"), "")
        bad = P.second_max_coverage(np.r_[t, -2, -1], np.concatenate([b, ["r", "r"]]), np.ones(10), np.zeros(10), "r")
        self.assertIn("lt7_detections", bad)


class Tail(unittest.TestCase):
    def test_slope_recovered(self):
        r = np.random.default_rng(4)
        out = []
        for k in range(60):
            p = np.sort(r.uniform(38, 92, 14))
            f = 2.0 * 10 ** (-0.4 * 0.028 * (p - 60))
            e = np.full(len(p), 0.15)
            o = P.tail_slope(p, f + r.normal(0, e), e)
            if o["ok"]:
                out.append((o["s"] - 0.028) / o["s_err"])
        self.assertGreater(len(out), 55)
        self.assertLess(abs(np.median(out)), 0.3)
        self.assertTrue(0.55 < np.mean(np.abs(out) <= 1) < 0.85)

    def test_tail_rules(self):
        self.assertEqual(P.tail_slope(np.arange(40, 60.0, 5), np.ones(4), np.ones(4))["reason"], "n_lt6")
        self.assertEqual(P.tail_slope(np.arange(40, 66.0, 3), np.ones(9), np.ones(9))["reason"], "n70_lt2")
        self.assertEqual(P.tail_slope(np.arange(40, 90., 5), np.ones(10), np.r_[np.ones(7), [np.inf] * 3])["reason"], "n70_lt2")


class Energy(unittest.TestCase):
    def test_t_gamma_round_trip_and_difference(self):
        for t0 in (5.0, 25.0, 35.0, 45.0, 150.0):
            r = P.deposition(77.0, t0) / sum(P._eps(17.0))
            self.assertAlmostEqual(float(P.t_gamma(r)), t0, delta=1e-3)
        r = [P.deposition(77.0, t) / sum(P._eps(17.0)) for t in (32.0, 36.0)]
        self.assertAlmostEqual(float(np.diff(P.t_gamma(r))[0]), 4.0, delta=1e-3)
        self.assertTrue(np.isnan(P.t_gamma(-1.0)))

    def test_arnett_and_bolometric(self):
        q = 6.45e43 * np.exp(-17 / 8.8) + 1.45e43 * np.exp(-17 / 111.3)
        self.assertAlmostEqual(float(P.arnett_ni(0.6 * q)), 0.6, places=10)
        lam = np.linspace(3000, 20000, 400)
        flam = 1 / lam ** 5 / (np.exp(1.4388e8 / (lam * 9000)) - 1)
        full = np.trapezoid(flam, lam)
        nodes = np.array([3500, 4400, 5500, 6400, 7900, 10350, 12500, 16300.0])
        self.assertAlmostEqual(float(P.pseudo_bolometric(nodes, np.interp(nodes, lam, flam), ir_tail=False)) / np.trapezoid(flam[(lam >= 3500) & (lam <= 16300)], lam[(lam >= 3500) & (lam <= 16300)]), 1.0, delta=0.03)
        self.assertLess(float(P.pseudo_bolometric(nodes, np.interp(nodes, lam, flam))), 1.1 * full)

    def test_bolometric_band_order_and_alignment(self):
        for lam, flux in (([3000, 4000, 5000], [1, 1]), ([5000, 4000, 3000], [1, 1, 1]), ([4000, 4000], [1, 1])):
            with self.assertRaisesRegex(ValueError, "lam"):
                P.pseudo_bolometric(lam, flux)
        np.testing.assert_allclose(P.pseudo_bolometric([3000, 4000], [[-1., 2.], [0., 3.]], ir_tail=False), [-500., 2500.])


if __name__ == "__main__":
    unittest.main()

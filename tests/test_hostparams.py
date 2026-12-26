"""Offline tests of hostparams on SYNTHETIC inputs of known answer.  Run: python -m unittest discover -s tests"""
import sys, unittest
from unittest import mock
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from sncandler import hostparams as H, sky

A = 1 / 3600.0


class Classes(unittest.TestCase):
    def test_one_posterior_per_host_with_masks_and_column_redshifts(self):
        uv = np.ma.array([True, True], mask=[0, 1])
        d = np.ma.array([[-12., -10.], [-11., -10.]], mask=[[0, 1], [1, 1]])
        p, flag = H.p_passive(d, [[.03], [.05]], uv_detected=uv[:, None])
        np.testing.assert_allclose(p, [1., np.nan])
        self.assertEqual(flag.tolist(), ["ok", "prior_limited"])
        self.assertEqual(H.nuv_r_class([6., 6.], uv, 5.8).tolist(), ["passive_like", "nodata"])
        self.assertEqual(H.nuv_r_class(6., ["False", "?", ""], 5.8).tolist(), ["passive_like_limit", "nodata", "nodata"])
        self.assertEqual(H.host_class(uv).tolist(), ["passive", ""])
        with self.assertRaises(ValueError):
            H.p_passive(d, [.01, .02, .03])

    def test_rates_and_sizes_keep_masks(self):
        x = np.ma.array([1., 1.], mask=[0, 1])
        for val in (H.sfr_fuv(x, .1), H.sfr_halpha(12., .1, x), H.sfr_w3(5., .1, x),
                    H.size_kpc(x, .1), H.sigma1(10., x, 1., 1.), H.light_fraction(1., x),
                    H.p_passive_colour(x, .2), H.density(10., x)["X"]):
            self.assertTrue(np.isfinite(val[0]) and np.isnan(val[1]))
        self.assertTrue(np.isnan(H.age_universe_gyr([-1., -9.])).all())
        self.assertTrue(np.isnan(H.inclination([-9., 1.2])[0]).all())
        self.assertFalse(H.is_disc("SER", -9., .75, 2.))
        self.assertTrue(np.isnan(H.sersic_density(10., 1., -9., 1.)))

    def test_missing_information_is_not_a_class(self):
        p, flag = H.p_passive([[-12., -13.], [-12., np.inf], [-12., -np.inf]], [np.nan, .1, -9.], uv_detected=[True, np.nan, True])
        np.testing.assert_allclose(p, [np.nan, 1., np.nan])
        self.assertEqual(flag[1], "prior_limited")
        self.assertEqual(H.host_class([np.nan, -9, 1.2]).tolist(), ["", "", ""])
        cls = H.nuv_r_class([6., 3., 6.], [True, np.nan, True], covered=[False, True, True])
        self.assertEqual(cls.tolist(), ["nodata", "nodata", "passive_like"])

    def test_age_and_threshold(self):
        from astropy.cosmology import FlatLambdaCDM
        z = np.array([0.0, 0.05, 0.3, 1.0])
        np.testing.assert_allclose(H.age_universe_gyr(z), FlatLambdaCDM(70, 0.3).age(z).value, rtol=2e-3)
        self.assertAlmostEqual(float(H.passive_threshold(0.0)), np.log10(0.2 / 13.467e9), 3)

    def test_p_passive_recovers_known_probability(self):          # SYNTHETIC posterior draws of known share below the line
        rng, z = np.random.default_rng(1), np.full(400, 0.05)
        mu = H.passive_threshold(z) + rng.uniform(-0.6, 0.6, 400)
        p, flag = H.p_passive(rng.normal(mu[:, None], 0.3, (400, 4000)), z, uv_detected=rng.random(400) < 0.5)
        truth = norm.cdf((H.passive_threshold(z) - mu) / 0.3)
        self.assertLess(np.abs(p - truth).max(), 4 * np.sqrt(0.25 / 4000))
        self.assertEqual(set(flag), {"ok", "prior_limited"})
        p0, _ = H.p_passive(rng.normal(-9.0, 0.2, (5, 500)), 0.05)              # null: clearly star-forming
        self.assertTrue((p0 == 0).all())

    def test_draws_without_star_formation_are_passive(self):
        """SYNTHETIC draws with SFR = 0 (log sSFR = -inf) lie below any threshold; they are not missing values."""
        p, _ = H.p_passive(np.array([np.r_[np.full(600, -np.inf), np.full(400, -10.0)], np.full(1000, -np.inf), np.full(1000, np.nan)]), 0.05)
        np.testing.assert_allclose(p, [0.6, 1.0, np.nan])
        self.assertAlmostEqual(float(H.p_passive([-np.inf, np.nan, np.nan, -9.0], 0.05)[0]), 0.5)

    def test_class_cuts(self):
        self.assertEqual(list(H.host_class([0.0, 1 / 3, 0.5, 2 / 3, 1.0, np.nan])), ["star-forming", "unclear", "unclear", "passive", "passive", ""])

    def test_colour_rule(self):
        p = H.p_passive_colour(np.linspace(0.8, 1.8, 11), 0.25)
        self.assertTrue((np.diff(p) > 0).all())
        F = np.array([1, 1.5, 0.25, 0.0625, 0.375, 0.0])
        self.assertAlmostEqual(float(H.p_passive_colour(1.5, 0.25)), 1 / (1 + np.exp(-F @ H.COLOUR_RULE)), 12)

    def test_colour_rule_stops_at_its_redshifts(self):
        """SYNTHETIC colours of a passive galaxy.  Below z 0.1 and beyond 0.45 the rule called it star-forming (P 0.03 and 0.002)."""
        p = H.p_passive_colour([1.65, 1.89, 1.86, 1.83, 2.38, 0.95], [0.3, 0.4, 0.5, 0.6, 1.0, 0.05])
        self.assertTrue((p[:2] > 0.9).all())
        self.assertTrue(np.isnan(p[2:]).all())
        self.assertEqual(H.host_class(p[2:]).tolist(), ["", "", "", ""])
        self.assertTrue(np.isfinite(H.p_passive_colour(1.0, [0.1, 0.45])).all())

    def test_nuv_classes(self):
        c = H.nuv_r_class([3.0, 4.5, 6.0, np.nan, np.nan], [True, True, True, False, False], [np.nan, np.nan, np.nan, 5.5, 4.0])
        self.assertEqual(list(c), ["sf_like", "between", "passive_like", "passive_like_limit", "undecided_limit"])


class Rates(unittest.TestCase):
    """Each calibration returns log SFR = 0 at the luminosity its paper ties to 1 Msun/yr."""
    z = 0.05

    def flux_for(self, nu_l_nu, um):
        return nu_l_nu / H.nu_l_nu(1.0, self.z, um)

    def test_uv(self):
        self.assertAlmostEqual(float(H.sfr_nuv(self.flux_for(10 ** 43.17, 0.2271), self.z)), 0.0, 10)
        self.assertAlmostEqual(float(H.sfr_fuv(self.flux_for(1 / 4.42e-44, 0.1528), self.z)), 0.0, 10)
        self.assertAlmostEqual(float(H.sfr_fuv(self.flux_for(1 / 4.42e-44, 0.1528), self.z, 0.3)), -0.3, 10)

    def test_w3(self):
        f = self.flux_for(10 ** (7.76 / 0.889) * H.LSUN_W * 1e7, 12.08)
        self.assertAlmostEqual(float(H.sfr_w3(f, self.z)), 0.0, 10)
        self.assertAlmostEqual(float(H.sfr_w3(f + H.OLD_W3_PER_W1 * 50.0, self.z, flux_w1=50.0)), 0.0, 10)
        self.assertTrue(np.isnan(H.sfr_w3(10.0, self.z, flux_w1=100.0)))      # all W3 from old stars: no rate, not a zero

    def test_halpha(self):
        L1 = 10 ** 41.27
        f = L1 / (4 * np.pi * (sky.COSMO.luminosity_mpc(self.z) * 3.0857e24) ** 2) / 1e-17
        self.assertAlmostEqual(float(H.sfr_halpha(f, self.z)), 0.0, 10)
        self.assertAlmostEqual(float(H.sfr_halpha(f, self.z, balmer=2.86)), 0.0, 10)
        self.assertGreater(float(H.sfr_halpha(f, self.z, balmer=5.0)), 0.5)


class Structure(unittest.TestCase):
    def test_mass_control_ignores_masked_weight_and_requires_rank(self):
        w = np.ma.array([1., 1., 10., 1.], mask=[0, 0, 1, 0])
        r, c = H.mass_trend_residual([-1., 0., 20., 2.], [9., 10., 11., 12.], weights=w, degree=1)
        np.testing.assert_allclose(c, [1., 0.], atol=1e-12)
        np.testing.assert_allclose(r, [0., 0., 19., 0.], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "distinct"):
            H.mass_trend_residual([-1., 0., 2.], [9., 9., 9.], degree=1)

    def test_inclination_and_tilt(self):
        i, sec = H.inclination([1.0, 0.6, 0.2, 0.05])
        self.assertAlmostEqual(i[0], 0.0)
        self.assertAlmostEqual(i[1], np.degrees(np.arccos(np.sqrt((0.36 - 0.04) / 0.96))), 8)
        self.assertTrue(np.allclose(sec[2:], 5.0))                               # thinner than the disc itself: capped
        np.testing.assert_allclose(H.inclination([0.25, 0.2, 0.1])[0], [np.degrees(np.arccos(np.sqrt((0.0625 - 0.04) / 0.96))), 90.0, 90.0])
        np.testing.assert_allclose(H.tilt([0.8, 0.3]), [0.0, 1.0])
        self.assertEqual(list(H.is_disc(["EXP", "SER", "SER", "DEV", "EXP", "EXP"], [1, 2, 3, 4, 1, 1], [0.5, 0.5, 0.5, 0.5, 0.1, 0.5], [2, 2, 2, 2, 2, 0.4])),
                         [True, True, False, False, False, False])

    def test_surface_density_integrates_to_mass(self):
        for n in (1.0, 2.5, 4.0):
            tot = quad(lambda r: 2 * np.pi * r * 10 ** H.sersic_density(10.0, 3.0, n, r), 0, 300, limit=400, points=[0.1, 1, 3, 10])[0]
            self.assertAlmostEqual(np.log10(tot), 10.0, 2)

    def test_surface_density_of_an_inclined_disc(self):
        """SYNTHETIC stars of an exponential disc seen at b/a 0.3: counts inside the half-light ellipse and in a cell on the major axis."""
        rng, q, n = np.random.default_rng(1), 0.3, 400000
        r, t = rng.gamma(2, 3.0 / 1.678347, n), rng.uniform(0, 2 * np.pi, n)                      # R_e = 3 kpc
        x, y = r * np.cos(t), q * r * np.sin(t)
        mean = np.log10(np.mean(np.hypot(x, y / q) < 3.0) / (np.pi * 9 * q))
        cell = np.log10(np.mean((np.abs(np.abs(x) - 3.0) < 0.2) & (np.abs(y) < 0.1)) / (2 * 0.4 * 0.2))
        self.assertAlmostEqual(float(H.density(10.0, 3.0, q)["logS"]), 10 + mean, delta=0.01)
        self.assertAlmostEqual(float(H.sersic_density(10.0, 3.0, 1.0, 3.0, q=q)), 10 + cell, delta=0.03)
        self.assertAlmostEqual(float(H.density(10.0, 3.0)["logS"]), 10 - np.log10(2 * np.pi * 9), 12)       # no q: round, or a circularised R_e

    def test_sigma1(self):
        # exponential, round, R_e = 2 kpc: L(<1 kpc)/L from direct integration of the profile
        b = 1.678347
        f = quad(lambda r: r * np.exp(-b * r / 2), 0, 1)[0] / quad(lambda r: r * np.exp(-b * r / 2), 0, np.inf)[0]
        self.assertAlmostEqual(float(H.sigma1(10.5, 2.0, 1.0, 1.0)), 10.5 + np.log10(f / np.pi), 4)
        d = H.density(10.5, 2.0, 0.25)
        self.assertAlmostEqual(d["Xc"] - d["X"], -np.log10(0.5), 12)

    def test_missing_size_is_not_a_density_or_light_fraction(self):
        r = [0., -9.]
        with np.errstate(all="raise"):
            for x in (H.sigma1(10., r, 1., 1.), H.density(10., r)["logS"], H.sersic_density(10., r, 1., 1.)):
                self.assertTrue(np.isnan(x).all())
            self.assertTrue(np.isnan(H.light_fraction(-9., 1.)))
            self.assertEqual(H.light_fraction(0., 1.), 0.)

    def test_mass_trend_residual(self):
        rng = np.random.default_rng(3)
        m = rng.uniform(8.5, 11.5, 3000)
        r, c = H.mass_trend_residual(0.3 * (m - 10) - 0.1 * (m - 10) ** 2 + rng.normal(0, 0.05, 3000), m)
        np.testing.assert_allclose(c, [-0.1, 0.3, 0.0], atol=0.01)
        r0, c0 = H.mass_trend_residual(rng.normal(0, 1, 3000), m)              # null: no trend
        self.assertLess(np.abs(c0).max(), 0.1)
        self.assertAlmostEqual(float(np.mean(r0)), 0.0, 10)


class Position(unittest.TestCase):
    def test_no_ellipse_orientation_from_a_single_component_or_masked_type(self):
        e1 = np.ma.array([.3, .3, .3], mask=[0, 1, 0])
        t = np.ma.array(["EXP", "EXP", "EXP"], mask=[0, 0, 1])
        a, q, pa, meas = sky.tractor_ellipse(t, [2., 2., 2.], e1, .15)
        self.assertEqual(meas.tolist(), [True, False, False])
        np.testing.assert_allclose(q[1:], 1.)
        p = H.sn_position(120., A, 120., 0., t, 2., e1, .15, 1., .05)
        self.assertEqual(p.measured.tolist(), [True, False, False])
        self.assertTrue(np.isnan(p.angle_major[1:]).all() and np.isnan(p.d_dlr[2]))

    def test_zero_component_still_has_shape_noise(self):
        """SYNTHETIC major axis due north: the measured e2 is zero, but its uncertainty is finite."""
        pos = H.sn_position(150., 2 * A, 150., 0., ["EXP", "REX"], 2., [.25, 0.], 0., 1., .05, sigma_e=.03, n_mc=1000)
        # Linearised PA variation = 0.5 sigma_e/e, folded about 0 deg.
        self.assertAlmostEqual(pos.angle_major_err[0], np.degrees(.5 * .03 / .25) * np.sqrt(1 - 2/np.pi), delta=.3)
        self.assertGreater(pos.r_sn_kpc_err[0], 0.)
        self.assertAlmostEqual(pos.r_sn_kpc_err[1], 0.)
        self.assertTrue(np.isnan(pos.angle_major_err[1]))
        centre = H.sn_position(150., 0., 150., 0., "EXP", 2., .25, 0., 1., .05)
        self.assertTrue(np.isnan(centre.angle_major[0]) and np.isnan(centre.angle_plane[0]))

    def test_position_broadcasts_over_stellar_masses(self):
        pos = H.sn_position(150., A, 150., 0., "REX", 2., 0., 0., 1., .05, logm=[9., 11.],
                            n_mc=100, sigma_logre=.08)
        np.testing.assert_allclose(pos.v_sn[1], 10 * pos.v_sn[0])
        self.assertTrue((pos.v_sn_err > 0).all())

    def test_light_fraction(self):
        np.testing.assert_allclose(H.light_fraction(1.0, [0.5, 1, 2.5, 4, 6]), 0.5, atol=1e-10)
        self.assertTrue((np.diff(H.light_fraction(np.linspace(0, 5, 50), 2.0)) > 0).all())

    def test_geometry_along_the_axes(self):
        # PA 45 deg (e1 = 0, e2 > 0), a = 4", q from e = 0.2
        e2 = 0.2
        q = (1 - e2) / (1 + e2)
        pa = np.radians(45)
        d = 8.0                                                                # 2 a along the major axis
        maj = (np.sin(pa) * d, np.cos(pa) * d)
        mnr = (-np.cos(pa) * 4 * q, np.sin(pa) * 4 * q)                         # 1 b along the minor axis
        ra = 150 + np.array([maj[0], mnr[0]]) * A / np.cos(np.radians(2.0))
        dec = 2.0 + np.array([maj[1], mnr[1]]) * A
        P = H.sn_position(ra, dec, 150.0, 2.0, "EXP", 4.0, 0.0, e2, 1.0, 0.03, logm=10.5)
        np.testing.assert_allclose(P.d_dlr, [2.0, 1.0], atol=1e-3)
        np.testing.assert_allclose(P.angle_major, [0.0, 90.0], atol=0.05)
        np.testing.assert_allclose(P.r_sn_kpc, P.d_dlr * 4.0 * sky.COSMO.kpc_per_arcsec(0.03), rtol=1e-12)
        self.assertGreater(P.dv[1], 0)                                         # inside the d_DLR = 2 site, the speed is higher
        np.testing.assert_allclose(P.light_inside, H.light_fraction(P.d_dlr, 1.0))
        bad = H.sn_position(150.001, 2.0, 150.0, 2.0, ["PSF", "DUP"], 0.0, 0.0, 0.0, 1.0, 0.03)
        self.assertTrue(bad.d_dlr.isna().all() and bad.re_kpc.isna().all())

    def test_hosts_smaller_than_the_floor_of_the_host_vote(self):
        """SYNTHETIC: no 0.5" floor enters here.  The in-plane radius does not depend on the catalogued size, is
        never below the projected separation, and far outside a small galaxy v_sn is the point-mass value."""
        k, dec = sky.COSMO.kpc_per_arcsec(0.1), 2.0 + 2.0 * A
        r = np.array([0.1, 0.2, 0.3, 0.45, 0.5, 1.0])
        P = H.sn_position(150.0, dec, 150.0, 2.0, "REX", r, 0.0, 0.0, 0.0, 0.1, logm=9.5)
        np.testing.assert_allclose(P.r_sn_kpc, 2.0 * k, rtol=1e-6)
        np.testing.assert_allclose(P.d_dlr, 2.0 / r, rtol=1e-6)
        np.testing.assert_allclose(P.v_sn[:3], np.sqrt(2 * 4.30091e-6 * 10 ** 9.5 / (2.0 * k)), rtol=0.01)
        self.assertGreater(P.light_inside[1], 0.999)
        T = H.sn_position(150.0 + 2.0 * A / np.cos(np.radians(2.0)), 2.0, 150.0, 2.0, "EXP", [0.2, 2.0], 0.3, 0.0, 0.0, 0.1)      # minor axis, b/a 0.7/1.3
        np.testing.assert_allclose(T.r_sn_kpc, 2.0 * 1.3 / 0.7 * k, rtol=1e-6)

    def test_errors_of_small_hosts(self):
        """SYNTHETIC: r_SN carries the position error and no size error; v_sn far outside a small host hardly depends on its size."""
        k, dec = sky.COSMO.kpc_per_arcsec(0.1), 2.0 + 2.0 * A
        P = H.sn_position(150.0, dec, 150.0, 2.0, "REX", 0.2, 0.0, 0.0, 0.0, 0.1, logm=9.5, sigma_pos_arcsec=0.1, n_mc=2000).iloc[0]
        self.assertAlmostEqual(P.r_sn_kpc_err, 0.1 * k, delta=0.01 * k)
        self.assertAlmostEqual(P.v_sn_err, 0.5 * P.v_sn * 0.05, delta=0.3)                       # v ~ r^-1/2, sigma(r)/r = 0.05
        S = H.sn_position(150.0, dec, 150.0, 2.0, "REX", 0.2, 0.0, 0.0, 0.0, 0.1, logm=9.5, sigma_logre=0.075, n_mc=500).iloc[0]
        self.assertLess(S.r_sn_kpc_err, 1e-9)
        self.assertLess(S.v_sn_err, 0.5)

    def test_no_distance_no_kpc(self):
        """Redshift 0, a negative one or a -9 placeholder gives no length and no speed."""
        P = H.sn_position(150.0, 2.0 + 2.0 * A, 150.0, 2.0, "EXP", 2.0, 0.1, 0.0, 1.0, [-9.0, 0.0, -0.001, np.nan, 0.01], logm=10.0)
        for c in ("sep_kpc", "re_kpc", "r_sn_kpc", "v_sn", "v_re", "dv"):
            self.assertEqual(np.isfinite(P[c]).tolist(), [False] * 4 + [True], c)
        self.assertTrue(np.isfinite(P.d_dlr).all())                                             # needs no distance
        self.assertTrue(np.isnan(H.size_kpc(2.0, 0.0)))

    def test_physical_offset_below_association_floor(self):
        """SYNTHETIC round hosts at the same separation, spanning the 0.5 arcsec threshold."""
        sizes = np.array([0.25, 0.50, 1.0])
        pos = H.sn_position(150., A, 150., 0., "REX", sizes, 0., 0., 1., 0.05, logm=10.,
                            n_mc=64, sigma_logre=0.12, seed=42)
        np.testing.assert_allclose(pos.d_dlr, [4., 2., 1.], rtol=1e-8)
        np.testing.assert_allclose(pos.r_sn_kpc, pos.sep_kpc, rtol=1e-12)
        np.testing.assert_allclose(pos.r_sn_kpc_err, 0., atol=1e-12)
        self.assertTrue(pos.angle_major_err.isna().all())
        np.testing.assert_allclose(pos.v_sn, H.escape_speed(10., pos.re_kpc, 1., [4., 2., 1.]), rtol=1e-8)
        np.testing.assert_allclose(pos.light_inside, H.light_fraction([4., 2., 1.], 1.), rtol=1e-8)
        np.testing.assert_allclose(sky.tractor_ellipse("REX", sizes, 0., 0.)[0], [0.50, 0.50, 1.0])

    def test_errors_cover_the_truth(self):
        """SYNTHETIC: true hosts, observed with 0.075 dex size noise and 0.3" position noise; the quoted d_DLR error should
        cover the truth about 68 % of the time, with small bias in log."""
        rng = np.random.default_rng(4)
        N = 600
        r, e1, e2 = 10 ** rng.uniform(0.0, 1.0, N), rng.uniform(-0.3, 0.3, N), rng.uniform(-0.3, 0.3, N)
        dx, dy = rng.normal(0, 4, N), rng.normal(0, 4, N)
        ra, dec = 150 + dx * A / np.cos(np.radians(2.0)), 2.0 + dy * A
        T = H.sn_position(ra, dec, 150.0, 2.0, "EXP", r, e1, e2, 1.0, 0.05)
        ro = r * 10 ** rng.normal(0, 0.075, N)
        ra_o, dec_o = ra + rng.normal(0, 0.3, N) * A / np.cos(np.radians(2.0)), dec + rng.normal(0, 0.3, N) * A
        O = H.sn_position(ra_o, dec_o, 150.0, 2.0, "EXP", ro, e1, e2, 1.0, 0.05, logm=10.3, sigma_pos_arcsec=0.3, sigma_logre=0.075, n_mc=300)
        cover = np.mean(np.abs(O.d_dlr - T.d_dlr) < O.d_dlr_err)
        self.assertTrue(0.60 < cover < 0.76, cover)
        self.assertLess(abs(np.median(np.log10(O.d_dlr / T.d_dlr))), 0.01)
        cover_v = np.mean(np.abs(O.light_inside - T.light_inside) < O.light_inside_err)
        self.assertTrue(0.58 < cover_v < 0.78, cover_v)
        # low S/N on position: 2" noise on 1" galaxies.  The error grows and still covers overall, but near the centre
        # d_DLR (a positive length) is biased HIGH and under-covered: the documented limit of the SD error.
        ra_b, dec_b = ra + rng.normal(0, 2.0, N) * A / np.cos(np.radians(2.0)), dec + rng.normal(0, 2.0, N) * A
        B = H.sn_position(ra_b, dec_b, 150.0, 2.0, "EXP", np.ones(N), e1, e2, 1.0, 0.05, sigma_pos_arcsec=2.0, n_mc=300)
        Tb = H.sn_position(ra, dec, 150.0, 2.0, "EXP", np.ones(N), e1, e2, 1.0, 0.05)
        self.assertGreater(np.median(B.d_dlr_err), 1.0)
        self.assertTrue(0.58 < np.mean(np.abs(B.d_dlr - Tb.d_dlr) < B.d_dlr_err) < 0.76)
        inner = Tb.d_dlr < 2
        self.assertGreater(np.median((B.d_dlr - Tb.d_dlr)[inner]), 0.5)

    def test_large_samples_are_drawn_in_blocks(self):
        """SYNTHETIC: the memory of the error draws must not grow with the sample (10^6 supernovae would need 26 GB)."""
        import tracemalloc
        n = 3000
        rng = np.random.default_rng(1)
        a = dict(sn_ra=150.0, sn_dec=rng.uniform(0.5, 4, n) * A, host_ra=150.0, host_dec=0.0, type_=np.where(np.arange(n) % 2, "REX", "SER"),
                 shape_r=1.5, e1=0.2, e2=0.1, sersic=2.0, z=0.1, logm=rng.normal(10, 0.5, n), sigma_pos_arcsec=0.1, sigma_logre=0.075, n_mc=100)
        whole = H.sn_position(**a)
        peaks = []
        for m in (1000, 3000):
            with mock.patch.object(H, "MC_BLOCK", 500):
                tracemalloc.start()
                parts = H.sn_position(**{k: v[:m] if np.ndim(v) else v for k, v in a.items()})
                peaks.append(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()
        self.assertLess(peaks[1], 1.5 * peaks[0])
        err = [c for c in whole if c.endswith("_err")]
        self.assertEqual(list(parts), list(whole))
        self.assertTrue((parts[err].notna() == whole[err].notna()).all(axis=None))
        for c in err:
            self.assertAlmostEqual(np.nanmedian(parts[c] / whole[c]), 1.0, delta=0.02, msg=c)

    def test_one_error_per_supernova_in_a_large_sample(self):
        # SYNTHETIC.  Errors given as columns met blocks of another length and stopped the call above MC_BLOCK supernovae.
        n = 60
        dec, sp, sr = 2.0 + np.linspace(1, 3, n) / 3600, np.linspace(0.02, 0.4, n), np.full(n, 0.05)
        sp[7] = np.nan
        call = lambda: H.sn_position(150.0, dec, 150.0, 2.0, "SER", 1.5, 0.1, 0.1, 2.0, 0.5, sigma_pos_arcsec=sp, sigma_logre=sr, n_mc=400)  # noqa: E731
        whole = call()
        with mock.patch.object(H, "MC_BLOCK", 25):
            parts = call()
        self.assertTrue(np.isnan(parts.d_dlr_err[7]) and parts.d_dlr_err.drop(7).notna().all())
        self.assertAlmostEqual(np.nanmedian(parts.d_dlr_err / whole.d_dlr_err), 1.0, delta=0.05)
        self.assertGreater(parts.r_sn_kpc_err.iloc[-1], 5 * parts.r_sn_kpc_err.iloc[0])


if __name__ == "__main__":
    unittest.main()

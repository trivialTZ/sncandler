"""Offline tests of hostparams on SYNTHETIC inputs of known answer.  Run: python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from sncandler import hostparams as H, sky

A = 1 / 3600.0


class Classes(unittest.TestCase):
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

    def test_class_cuts(self):
        self.assertEqual(list(H.host_class([0.0, 1 / 3, 0.5, 2 / 3, 1.0, np.nan])), ["star-forming", "unclear", "unclear", "passive", "passive", ""])

    def test_colour_rule(self):
        p = H.p_passive_colour(np.linspace(0.8, 1.8, 11), 0.25)
        self.assertTrue((np.diff(p) > 0).all())
        F = np.array([1, 1.5, 0.25, 0.0625, 0.375, 0.0])
        self.assertAlmostEqual(float(H.p_passive_colour(1.5, 0.25)), 1 / (1 + np.exp(-F @ H.COLOUR_RULE)), 12)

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
    def test_inclination_and_tilt(self):
        i, sec = H.inclination([1.0, 0.6, 0.2, 0.05])
        self.assertAlmostEqual(i[0], 0.0)
        self.assertAlmostEqual(i[1], np.degrees(np.arccos(np.sqrt((0.36 - 0.04) / 0.96))), 8)
        self.assertTrue(np.allclose(sec[2:], 5.0))                               # thinner than the disc itself: capped
        np.testing.assert_allclose(H.tilt([0.8, 0.3]), [0.0, 1.0])
        self.assertEqual(list(H.is_disc(["EXP", "SER", "SER", "DEV", "EXP", "EXP"], [1, 2, 3, 4, 1, 1], [0.5, 0.5, 0.5, 0.5, 0.1, 0.5], [2, 2, 2, 2, 2, 0.4])),
                         [True, True, False, False, False, False])

    def test_surface_density_integrates_to_mass(self):
        for n in (1.0, 2.5, 4.0):
            tot = quad(lambda r: 2 * np.pi * r * 10 ** H.sersic_density(10.0, 3.0, n, r), 0, 300, limit=400, points=[0.1, 1, 3, 10])[0]
            self.assertAlmostEqual(np.log10(tot), 10.0, 2)

    def test_sigma1(self):
        # exponential, round, R_e = 2 kpc: L(<1 kpc)/L from direct integration of the profile
        b = 1.678347
        f = quad(lambda r: r * np.exp(-b * r / 2), 0, 1)[0] / quad(lambda r: r * np.exp(-b * r / 2), 0, np.inf)[0]
        self.assertAlmostEqual(float(H.sigma1(10.5, 2.0, 1.0, 1.0)), 10.5 + np.log10(f / np.pi), 4)
        d = H.density(10.5, 2.0, 0.25)
        self.assertAlmostEqual(d["Xc"] - d["X"], -np.log10(0.5), 12)

    def test_mass_trend_residual(self):
        rng = np.random.default_rng(3)
        m = rng.uniform(8.5, 11.5, 3000)
        r, c = H.mass_trend_residual(0.3 * (m - 10) - 0.1 * (m - 10) ** 2 + rng.normal(0, 0.05, 3000), m)
        np.testing.assert_allclose(c, [-0.1, 0.3, 0.0], atol=0.01)
        r0, c0 = H.mass_trend_residual(rng.normal(0, 1, 3000), m)              # null: no trend
        self.assertLess(np.abs(c0).max(), 0.1)
        self.assertAlmostEqual(float(np.mean(r0)), 0.0, 10)


class Position(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

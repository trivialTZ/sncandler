"""Offline tests of bigphot on SYNTHETIC images and tables (no network).  python -B -m unittest tests.test_bigphot"""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from sncandler import bigphot as BP, frames, hostsed as HS, query, sky


def disc(n=401, ps=1.0, h=15.0, q=0.5, pa_deg=30.0, total=1e4, sky_level=0.3, grad=2e-4, noise=0.05, seed=1):
    """SYNTHETIC exponential disc: image (nanomaggies per pixel), elliptical-radius and angle maps (arcsec), truth."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2
    dx, dy = -(xx - c) * ps, (yy - c) * ps                     # east to the left, north up
    R = sky.ellipse_radius(dx, dy, 1.0, q, np.radians(pa_deg))
    I0 = total / (2 * np.pi * q * h ** 2) * ps ** 2
    img = I0 * np.exp(-R / h) + sky_level + grad * (xx - c) + rng.normal(0, noise, (n, n))
    return img, R, np.arctan2(dy, dx), dx, dy, dict(total=total, r50=1.67835 * h)


class SyntheticDisc(unittest.TestCase):
    def measure(self, img, R, TH, mask, a25=60.0, ps=1.0):
        cov = np.ones_like(img, bool)
        sk = BP.sky_level(img, cov & ~mask, R, BP.SKY_IN * a25, 0.98 * 200, TH)
        m = BP.measure_band(img, cov, mask, R, sk, ps, a25, BP.SKY_IN * a25)
        return BP.flux_at(m, BP.MAX_APERTURE * a25), m

    def test_total_and_half_light_radius(self):
        img, R, TH, dx, dy, truth = disc()
        fa, m = self.measure(img, R, TH, np.zeros_like(img, bool))
        self.assertLess(abs(fa["flux"] - truth["total"]), 3 * fa["err"] + 0.005 * truth["total"])
        self.assertTrue(0.0005 < fa["err"] / fa["flux"] < 0.05)
        r50, e50 = BP.half_light(m, fa["flux"], fa["err"])
        self.assertLess(abs(r50 - truth["r50"]), 3 * e50 + 0.5)

    def test_masked_star_is_filled_from_the_ring(self):
        img, R, TH, dx, dy, truth = disc(seed=2)
        star = (np.hypot(dx - 25, dy - 12) < 6)
        img = img + np.where(star, 50.0, 0.0)                    # a bright star on the disc, masked
        fa, m = self.measure(img, R, TH, star)
        self.assertLess(abs(fa["flux"] - truth["total"]), 3 * fa["err"] + 0.01 * truth["total"])
        self.assertGreater(fa["fill_frac"], 0.0)
        self.assertGreater(fa["mask_frac"], 0.0)

    def test_unmasked_star_is_counted_masked_is_not(self):
        img, R, TH, dx, dy, truth = disc(seed=3)
        star = (np.hypot(dx - 25, dy - 12) < 6)
        img = img + np.where(star, 50.0, 0.0)
        f_unmasked = self.measure(img, R, TH, np.zeros_like(img, bool))[0]["flux"]
        f_masked = self.measure(img, R, TH, star)[0]["flux"]
        self.assertGreater(f_unmasked - f_masked, 0.8 * 50 * star.sum())

    def test_sky_error_grows_with_structure(self):
        img, R, TH, dx, dy, truth = disc(seed=4)
        lumpy = img + 0.03 * np.exp(-0.5 * ((dx - 165) ** 2 + (dy - 20) ** 2) / 25.0 ** 2)          # SYNTHETIC sky blob in the annulus
        e0 = self.measure(img, R, TH, np.zeros_like(img, bool))[0]["err_sky"]
        e1 = self.measure(lumpy, R, TH, np.zeros_like(img, bool))[0]["err_sky"]
        self.assertGreater(e1, e0)
        flat = self.measure(img - 2e-4 * (np.arange(img.shape[1]) - 200)[None, :], R, TH, np.zeros_like(img, bool))[0]["err_sky"]
        self.assertLess(e0, 3 * flat)                         # a plane does not inflate the sky error (it cancels in the aperture)

    def test_mirror_fill_keeps_a_bar(self):
        img, R, TH, dx, dy, truth = disc(seed=6, noise=0.02)
        bar = 3.0 * np.exp(-0.5 * (dy / 3.0) ** 2) * (np.abs(dx) < 40)              # SYNTHETIC point-symmetric bar along x
        img = img + bar
        tot = truth["total"] + bar.sum()
        mask = (np.hypot(dx - 25, dy) < 8)                                           # a star mask on one end of the bar
        cov = np.ones_like(img, bool)
        sk = BP.sky_level(img, cov & ~mask, R, BP.SKY_IN * 60, 196, TH)
        ring = BP.flux_at(BP.measure_band(img, cov, mask, R, sk, 1.0, 60.0, 138.0), 120.0)
        mirr = BP.flux_at(BP.measure_band(img, cov, mask, R, sk, 1.0, 60.0, 138.0, centre=(200.0, 200.0)), 120.0)
        self.assertLess(abs(mirr["flux"] - tot), 0.3 * abs(ring["flux"] - tot))       # the ring median loses the masked end of the bar
        self.assertLess(mirr["fill_ring_frac"], 0.01)

    def test_faint_sources_cancel(self):
        img, R, TH, dx, dy, truth = disc(seed=8, noise=0.02)
        rng = np.random.default_rng(9)
        xs, ys = rng.uniform(0, 401, 3000).astype(int), rng.uniform(0, 401, 3000).astype(int)
        np.add.at(img, (ys, xs), 1.0)                       # SYNTHETIC faint background sources, 1 nmgy each, 50 sigma per pixel
        fa = self.measure(img, R, TH, np.zeros_like(img, bool))[0]
        self.assertLess(abs(fa["flux"] - truth["total"]), 3 * fa["err"] + 0.005 * truth["total"])   # clipped sky would give + ~0.7 %

    def test_photon_counting_sky(self):
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[0:301, 0:301]
        dx, dy = -(xx - 150.0), yy - 150.0
        R = np.hypot(dx, dy)
        rate = 0.15 + 40 * np.exp(-R / 8.0)                                          # SYNTHETIC counts per pixel: sky 0.15
        img = rng.poisson(rate).astype(float)
        sk = BP.sky_level(img, np.ones_like(img, bool), R, 60, 148, np.arctan2(dy, dx))
        self.assertTrue(sk["sparse"])
        self.assertLess(abs(sk["level"] - 0.15), 0.02)                                # a median would give 0

    def test_extent_and_tail(self):
        img, R, TH, dx, dy, truth = disc(seed=5)
        fa, m = self.measure(img, R, TH, np.zeros_like(img, bool))
        self.assertGreater(BP.extent(m), 60.0)
        t = BP.tail_fraction(m, 60.0)                         # beyond 4 h an exponential holds (1 + 4) e^-4 / (1 - that) = 10 %
        self.assertTrue(np.isnan(t) or 0.03 < t < 0.25)


class Catalogues(unittest.TestCase):
    def cands(self):
        """SYNTHETIC pair like NGC 5194 / 5195 and a background galaxy."""
        return pd.DataFrame({"name": ["BIG", "COMP", "BG"], "pgc": [1, 2, 3], "ra": [202.4696, 202.4983, 202.40], "dec": [47.1952, 47.2661, 47.10],
                             "a25": [336.0, 174.0, 20.0], "q": [0.85, 0.79, 0.5], "pa_deg": [163.0, 79.0, 10.0], "source": "SYNTHETIC"})

    def test_picks_the_galaxy_holding_the_position(self):
        c = self.cands()
        g = BP.galaxy(202.4696, 47.1952, cands=c)
        self.assertEqual(g["name"], "BIG")
        self.assertIsNone(g["parent"])
        g2 = BP.galaxy(202.4983, 47.2661, cands=c)
        self.assertEqual(g2["name"], "COMP")
        self.assertEqual(g2["parent"]["name"], "BIG")              # the companion sits inside the big galaxy's ellipse
        self.assertIsNone(BP.galaxy(203.5, 48.5, cands=c))
        knot = pd.concat([c, pd.DataFrame({"name": ["KNOT"], "pgc": [4], "ra": [202.4500], "dec": [47.1700], "a25": [15.0], "q": [1.0], "pa_deg": [0.0], "source": "SYNTHETIC"})],
                         ignore_index=True)
        self.assertEqual(BP.galaxy(202.4500, 47.1700, cands=knot)["name"], "BIG")    # an HII region catalogued on the disc is not the galaxy

    def test_refuses_huge_and_flags_small(self):
        g = dict(name="M31-like", pgc=2557, ra=10.68, dec=41.27, a25=5700.0, q=0.3, pa_deg=35.0, source="SYNTHETIC", parent=None, others=pd.DataFrame())
        r = BP.measure(10.68, 41.27, g=g)
        self.assertEqual(r["flags"][0]["code"], "too_large_for_images")
        self.assertEqual(r["flags"][0]["level"], "bad")
        self.assertTrue(BP.is_large(dict(a25=45.0)))
        self.assertFalse(BP.is_large(dict(a25=12.0)))
        self.assertFalse(BP.is_large(None))

    def test_star_radius(self):
        r = BP.star_radius(np.array([8.0, 12.0, 16.0, 19.0]), "r")
        self.assertTrue(np.all(np.diff(r) < 0))
        self.assertTrue(np.all(BP.star_radius(np.array([10.0]), "W1") > BP.star_radius(np.array([10.0]), "r")))


class Distances(unittest.TestCase):
    def test_cf4_offline(self):
        c = BP.cf4(210.8023, 54.3488, pgc=50063)              # M101: Cepheid modulus in Cosmicflows-4
        self.assertEqual(c["kind"], "ladder")
        self.assertAlmostEqual(c["mu"], 29.178, places=3)
        d = BP.distance(210.8023, 54.3488, 0.0008, pgc=50063, sources=("cf4",))
        self.assertAlmostEqual(d["mpc"], 10 ** ((29.178 - 25) / 5), places=3)
        self.assertIsNone(BP.cf4(0.0, -89.9, radius=5.0))

    def test_hubble_fallback(self):
        d = BP.distance(0.0, -89.9, 0.02, sources=())
        self.assertEqual(d["kind"], "hubble")
        self.assertAlmostEqual(d["mpc"], float(sky.COSMO.luminosity_mpc(0.02, 0.02)), places=6)
        self.assertGreater(d["mu_err"], 0)
        self.assertIsNone(BP.distance(0.0, -89.9, None, sources=()))
        self.assertAlmostEqual(BP.distance(0.0, -89.9, 0.02, sources=(), z_hel=0.019)["mpc"], float(sky.COSMO.luminosity_mpc(0.02, 0.019)), places=6)

    def test_z_cmb_for_distance_round_trip(self):
        for zh, D in ((0.0008, 6.85), (0.005, 22.6), (0.03, 140.0)):
            zc = BP.z_cmb_for_distance(D, zh)
            self.assertAlmostEqual(float(sky.COSMO.luminosity_mpc(zc, zh)), D, delta=1e-3 * D)


class PhotometryContract(unittest.TestCase):
    def fake_measure(self, *a, **k):
        """SYNTHETIC measure() result: a 10^10 Msun-like disc at ~20 Mpc in AB nanomaggies (unWISE in Vega)."""
        g = dict(name="SYN", pgc=np.nan, ra=150.0, dec=2.0, a25=120.0, q=0.6, pa_deg=40.0, source="SYNTHETIC", parent=None, others=pd.DataFrame(), down=[], r50_r=np.nan)
        mags = {"FUV": 14.6, "NUV": 14.2, "g": 12.0, "r": 11.6, "i": 11.4, "z": 11.25, "W1": 11.9 - 2.699, "W2": 12.5 - 3.339, "W3": 11.0 - 5.174, "W4": 10.8 - 6.620}
        bands = {}
        for b, m in mags.items():
            f = 10 ** (-0.4 * (m - 22.5))
            bands[b] = dict(status="ok", flux_nmgy=f, err_nmgy=0.01 * f, layer="ls-dr10" if b in "griz" else "SYNTHETIC", ab_offset=BP.BANDS[b][2], flags=[], r50=40.0, r50_err=1.0)
        return dict(galaxy=g, aperture_arcsec=240.0, aperture_a25=2.0, bands=bands, flags=[], layers={}, ls_names=BP.SOUTH, seconds=0.0)

    def test_assemble_feeds_hostsed_fit(self):
        orig = BP.measure
        BP.measure = self.fake_measure
        try:
            p = BP.assemble(150.0, 2.0, 0.005, ebv_sfd=0.02, dist=None, fallback=False)
        finally:
            BP.measure = orig
        self.assertIsInstance(p, HS.Photometry)
        t = p.table.set_index("band")
        self.assertAlmostEqual(-2.5 * np.log10(t.loc["wise_w1", "flux"] / 3631e6), 11.9 - 0.184 * 0.02, places=3)     # Vega -> AB once, MW once
        self.assertTrue(t.loc["decam_r", "fit"] and not t.loc["wise_w3", "fit"])
        self.assertFalse(p.checks["bad"])
        q = HS.Photometry.from_json(p.to_json())
        dist = dict(mpc=20.0, err_mpc=1.0, mu=5 * np.log10(20.0) + 25, mu_err=0.1, source="SYNTHETIC", kind="ladder", note="")
        o = BP.fit(q, 0.005, dist, n_sfh=300)
        self.assertTrue(9.0 < o["logm_p50"] < 11.5)
        base = HS.fit(q, 0.005, BP.z_cmb_for_distance(20.0, 0.005), n_sfh=300)
        self.assertGreater(o["logm_p84"] - o["logm_p16"], base["logm_p84"] - base["logm_p16"])     # distance error widens the mass
        self.assertAlmostEqual(o["logm_p50"], base["logm_p50"], places=6)
        self.assertAlmostEqual(o["dist_dex_in_mass"], 0.04)

    def assembled(self, z, dist="auto", ra=150.0, dec=2.0):
        """SYNTHETIC galaxy at (ra, dec) through assemble(), with no catalogue distance."""
        def fm(*a, **k):
            r = self.fake_measure()
            r["galaxy"].update(ra=ra, dec=dec)
            return r
        with mock.patch.object(BP, "measure", fm), mock.patch.object(BP, "cf4", return_value=None), \
                mock.patch.object(BP, "z0mgs", return_value=pd.DataFrame()), mock.patch.object(BP, "s4g", return_value=pd.DataFrame()):
            return BP.assemble(ra, dec, z, ebv_sfd=0.02, dist=dist, fallback=False)

    def test_flow_distance_is_taken_in_the_cmb_frame(self):
        """SYNTHETIC galaxies toward and away from the CMB apex: D = (1 + z_hel) D_M(z_cmb), 12 % from the heliocentric one at z 0.01."""
        for ra, dec, sign in ((168.0, -7.0, 1), (348.0, 7.0, -1)):
            for z in (0.01, 0.03):
                d = self.assembled(z, ra=ra, dec=dec).host["distance"]
                self.assertEqual(d["kind"], "hubble")
                self.assertAlmostEqual(d["mpc"], float(sky.COSMO.luminosity_mpc(frames.zcmb(z, ra, dec), z)), places=6)
                self.assertGreater(sign * (d["mpc"] / float(sky.COSMO.luminosity_mpc(z, z)) - 1), 0.12 if z == 0.01 else 0.035)

    def test_no_distance_is_said(self):
        """SYNTHETIC: 300 km/s away from the CMB apex is a negative redshift in the CMB frame: no distance, no mass, and the reason."""
        p = self.assembled(0.001, ra=348.0, dec=7.0)
        self.assertNotIn("distance", p.host)
        self.assertIn("no_distance", [f["code"] for f in p.checks["flags"]])
        o = BP.fit(p, 0.001, p.host.get("distance"), n_sfh=300)
        self.assertNotIn("logm_p50", o)
        self.assertIn("no_redshift", [f["code"] for f in o["flags"]])

    def test_fit_without_a_distance_uses_the_flow_and_its_error(self):
        p = self.assembled(0.01, dist=None, ra=168.0, dec=-7.0)
        o = BP.fit(p, 0.01, None, n_sfh=300, systematics=False)
        self.assertAlmostEqual(o["dist_mpc"], float(sky.COSMO.luminosity_mpc(frames.zcmb(0.01, 168.0, -7.0), 0.01)), places=6)
        self.assertGreater(o["dist_dex_in_mass"], 0.05)

    def test_distance_error_is_in_every_interval_and_draw(self):
        """SYNTHETIC: a Tully-Fisher distance (0.4 mag = 0.16 dex) must widen the interval with systematics too, and the draws."""
        p = self.assembled(0.005, dist=None)
        s = 0.16
        for mu_err, grade in ((0.4, "ok"), (0.8, "weak")):
            dist = dict(mpc=20.0, err_mpc=4.0, mu=31.5, mu_err=mu_err, source="SYNTHETIC", kind="tf_fp", note="")
            o, D = BP.fit(p, 0.005, dist, n_sfh=300, systematics="table", return_draws=True)
            self.assertEqual((o["grade"]["logm"], o["grade_logm"]), (grade, grade))
            if mu_err != 0.4:
                continue
            base, D0 = HS.fit(p, 0.005, BP.z_cmb_for_distance(20.0, 0.005), n_sfh=300, systematics="table", return_draws=True)
            for k in ("logm", "log_sfr"):
                for q, n in (("p16", 1), ("p84", 1), ("p2.5", 2), ("p97.5", 2)):
                    w = lambda r, key: abs(r[key] - r[f"{k}_p50"])
                    self.assertAlmostEqual(w(o, f"{k}_{q}_tot"), np.hypot(w(base, f"{k}_{q}_tot"), n * s), places=9)
                    self.assertGreaterEqual(w(o, f"{k}_{q}_tot"), w(o, f"{k}_{q}"))
                    self.assertEqual(o[f"{k}_{q}_tot_nodist"], base[f"{k}_{q}_tot"])
            self.assertGreater(o["log_ldust_p84"] - o["log_ldust_p16"], base["log_ldust_p84"] - base["log_ldust_p16"])
            self.assertAlmostEqual(np.std(D.logm), np.hypot(np.std(D0.logm), s), delta=0.02)
            np.testing.assert_allclose(D.log_ssfr, D0.log_ssfr)

    def test_failed_bands_are_rows_with_status(self):
        def fm(*a, **k):
            r = self.fake_measure()
            r["bands"]["FUV"] = dict(status="not_covered", why="SYNTHETIC: no data")
            r["bands"]["z"]["status"] = "rejected"
            r["bands"]["z"]["flags"] = [BP.flag("impossible_colour", "SYNTHETIC", "bad")]
            return r
        orig = BP.measure
        BP.measure = fm
        try:
            p = BP.assemble(150.0, 2.0, 0.005, ebv_sfd=0.02, dist=None, fallback=False)
        finally:
            BP.measure = orig
        t = p.table.set_index("band")
        self.assertEqual(t.loc["galex_fuv", "status"], "not_covered")
        self.assertEqual(t.loc["decam_z", "status"], "rejected")
        self.assertFalse(t.loc["decam_z", "fit"])
        self.assertTrue(any(f["code"] == "impossible_colour" for f in p.checks["flags"]))


class BackgroundFilter(unittest.TestCase):
    """The unWISE W3 / W4 coadds lose the light of galaxies larger than half a box of their background filter."""

    def viewer(self, ra, dec, layer, bands, ps, npix, timeout=0):
        """SYNTHETIC viewer: an exponential disc in noise on the grid that cutout() returns."""
        from astropy.wcs import WCS
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.cdelt, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [ra, dec], [-ps / 3600, ps / 3600], [(npix + 1) / 2] * 2
        yy, xx = np.mgrid[0:npix, 0:npix] - (npix - 1) / 2
        im = 100 * np.exp(-np.hypot(xx, yy) * ps / (self.a25 / 4)) + np.random.default_rng(1).normal(0, 0.1, (npix, npix))
        return dict(image=np.array([im] * len(bands)), bands=list(bands), wcs=w, pixscale=ps, layer=layer)

    def assemble(self, a25, z0):
        self.a25 = a25
        g = dict(name="SYN", pgc=np.nan, ra=150.0, dec=2.0, a25=a25, q=1.0, pa_deg=0.0, source="SYNTHETIC", parent=None, others=pd.DataFrame(), down=[], r50_r=np.nan)
        with mock.patch.object(BP, "cutout", self.viewer), mock.patch.object(BP, "gaia_stars", return_value=pd.DataFrame(columns=["ra", "dec", "g", "plx_snr", "pm_snr"])), \
                mock.patch.object(BP, "z0mgs", side_effect=z0), mock.patch.object(BP, "_twomass", return_value=(None, None)):
            p = BP.assemble(150.0, 2.0, 0.005, g=g, ebv_sfd=0.0, dist=None, bands=("W1", "W3", "W4"), max_pixels=200)
        return p.table.set_index("band"), [f["code"] for f in p.checks["flags"]]

    def test_large_galaxies_do_not_use_filtered_coadds(self):
        none = lambda *a, **k: pd.DataFrame()
        for a25, w3, w4 in ((41.0, "ok", "ok"), (150.0, "rejected", "ok"), (300.0, "rejected", "rejected")):
            t, codes = self.assemble(a25, none)
            self.assertEqual((t.status["wise_w1"], t.status["wise_w3"], t.status["wise_w4"]), ("ok", w3, w4), a25)
            self.assertEqual("wise_background_filter" in codes, a25 > 100)
            self.assertEqual("psf_aperture" in codes, a25 < 100)                    # W3 stars have 5-13 % of their light beyond 60"

    def test_published_totals_replace_them_and_an_outage_is_said(self):
        z0 = pd.DataFrame([dict(pgc_name="SYN", flux_wise3=0.5, std_flux_wise3=0.01, flux_wise4=0.9, std_flux_wise4=0.02)])
        t, codes = self.assemble(150.0, lambda *a, **k: z0)
        self.assertEqual((t.source["wise_w3"], t.flux["wise_w3"]), ("z0MGS_DR1", 5e5))
        self.assertTrue(t.source["wise_w4"].startswith("IMG_"))

        def down(*a, **k):
            raise query.SourceDown("SYNTHETIC outage")
        t, codes = self.assemble(150.0, down)
        self.assertEqual(t.status["wise_w3"], "rejected")
        self.assertIn("z0mgs_down", codes)


if __name__ == "__main__":
    unittest.main()

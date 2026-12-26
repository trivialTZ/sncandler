"""Offline tests of ztfimg on SYNTHETIC images of known answer (no network: IRSA is replaced by in-memory fakes).
Sources are drawn with a pixel-integrated Gaussian, a different generator from the fit's spline-shifted PSF stamp.
Run: python -m pytest -q tests/test_ztfimg.py"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy.special import erf
from sncandler import query as Q, ztfimg as Z

RA0, DEC0, PS = 150.0, 30.0, 1.012


def header(n=41, magzp=26.0, gain=6.2, ra=RA0, dec=DEC0, extra=None):
    """SYNTHETIC header: TAN WCS, north up, east left, 1.012"/pix, centre pixel (0-based) at (ra, dec)."""
    from astropy.io import fits
    h = fits.Header()
    h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=ra, CRVAL2=dec, CRPIX1=(n - 1) / 2 + 1, CRPIX2=(n - 1) / 2 + 1,
             CD1_1=-PS / 3600, CD1_2=0.0, CD2_1=0.0, CD2_2=PS / 3600, MAGZP=magzp, GAIN=gain)
    h.update(extra or {})
    return h


def gpix(shape, x, y, s):
    """SYNTHETIC pixel-integrated circular Gaussian of unit flux (exact erf integral over each pixel)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    fx = 0.5 * (erf((xx + 0.5 - x) / (np.sqrt(2) * s)) - erf((xx - 0.5 - x) / (np.sqrt(2) * s)))
    fy = 0.5 * (erf((yy + 0.5 - y) / (np.sqrt(2) * s)) - erf((yy - 0.5 - y) / (np.sqrt(2) * s)))
    return fx * fy


def stamp(s=1.1, h=12):
    p = gpix((2 * h + 1, 2 * h + 1), h, h, s)
    return p / p.sum()


def pix_of(dx_arcsec, dy_arcsec, n=41):
    """pixel of an offset east / north (arcsec) from the centre under header()."""
    c = (n - 1) / 2
    return c - dx_arcsec / PS, c + dy_arcsec / PS


class Photometry(unittest.TestCase):
    def test_placed(self):
        P = stamp()
        m = Z.placed(P, 20.3, 19.6, (41, 41))
        yy, xx = np.mgrid[0:41, 0:41]
        self.assertAlmostEqual(m.sum(), 1.0, 12)
        self.assertAlmostEqual((m * xx).sum(), 20.3, 2)
        self.assertAlmostEqual((m * yy).sum(), 19.6, 2)
        self.assertIsNone(Z.placed(P, 5.0, 20.0, (41, 41)))

    def test_bad_wcs_coordinates_are_off_image_and_bad_psfs_fail_clearly(self):
        self.assertIsNone(Z.placed(stamp(), np.nan, 20, (41, 41)))
        for img in (np.zeros((15, 15)), np.ones((12, 12)), np.full((15, 15), np.nan)):
            with self.assertRaisesRegex(ValueError, "PSF"):
                Z.placed(img, 20, 20, (41, 41))

    def test_a_masked_array_is_the_same_as_missing_pixels(self):
        d = 2000.0 * gpix((41, 41), 20.2, 19.9, 1.1) + np.random.default_rng(4).normal(0, 5, (41, 41))
        bad = np.zeros(d.shape, bool)
        bad[22:24, 20:22] = True
        a, b = (Z.fit_psf(x, stamp(), (20.2, 19.9), gain=6.2) for x in (np.ma.array(np.where(bad, 1e5, d), mask=bad), np.where(bad, np.nan, d)))
        self.assertEqual((a["amp"][0], a["masked"]), (b["amp"][0], b["masked"]))
        self.assertLess(abs(a["amp"][0] - 2000.0), 5 * np.sqrt(a["cov"][0, 0]))

    def test_flux_unbiased_and_errors_right(self):
        """SYNTHETIC: 400 sources of 2000 DN, sky noise 5 DN, Poisson with gain 6.2, random sub-pixel positions."""
        rng, P, sig, g, F = np.random.default_rng(1), stamp(), 5.0, 6.2, 2000.0
        r, pu = [], []
        for _ in range(400):
            x, y = 20 + rng.uniform(-0.5, 0.5), 20 + rng.uniform(-0.5, 0.5)
            src = F * gpix((41, 41), x, y, 1.1)
            d = src + rng.normal(0, 1, src.shape) * np.sqrt(sig ** 2 + src / g)
            f = Z.fit_psf(d, P, (x, y), sigma=sig, gain=g)
            r.append(f["amp"][0] / F)
            pu.append((f["amp"][0] - F) / np.sqrt(f["cov_stat"][0, 0]))         # the stamp is exact here: no PSF-model error
        r, pu = np.array(r), np.array(pu)
        self.assertLess(abs(r.mean() - 1), 3 * r.std() / np.sqrt(len(r)) + 0.002)
        self.assertTrue(0.9 < pu.std() < 1.1, pu.std())
        f0 = Z.fit_psf(d, P, (x, y), sigma=sig, gain=g, poisson=False)       # the original form omits the source's noise
        self.assertLess(f0["cov"][0, 0], f["cov"][0, 0])

    def test_shift_of_an_undersampled_stamp(self):
        """SYNTHETIC noise-free stars, stamp FWHM 1.95 pixels, random sub-pixel phases: the flux must not depend on the phase."""
        rng, s, r = np.random.default_rng(11), 0.77, {3: [], 5: []}
        for _ in range(30):
            x, y = 20 + rng.uniform(-0.5, 0.5, 2)
            d = gpix((41, 41), x, y, s)
            for o in r:
                r[o].append(Z.fit_psf(d, stamp(s), (x, y), sigma=1.0, order=o)["amp"][0])
        self.assertLess(np.abs(np.mean(r[5]) - 1), 0.001)
        self.assertGreater(np.mean(r[3]) - 1, 0.005)                          # the cubic shift of version 0.8.0
        self.assertEqual(Z.fit_psf(d, stamp(s), (x, y), sigma=1.0)["amp"][0], r[5][-1])     # quintic is the default

    def test_error_holds_a_wrong_psf_model(self):
        """SYNTHETIC: bright source (statistical error 0.2 %) whose width differs from the stamp's by 1.4 % (1 sigma)
        from epoch to epoch.  The error covers the scatter, and the epochs stay usable."""
        rng, P, h, F = np.random.default_rng(12), stamp(1.0), header(), 60000.0
        ms = []
        for _ in range(60):
            src = F * gpix((41, 41), 20.0, 20.0, 1.0 + rng.normal(0, 0.014))
            ms.append(Z.psf_flux(src + rng.normal(0, 1, src.shape) * np.sqrt(36 + src / 6.2), h, P, RA0, DEC0))
        f = np.array([m["flux_dn"] for m in ms])
        self.assertTrue(0.6 < np.std(f) / np.median([m["err_dn"] for m in ms]) < 1.4)
        k = ms[0]["flux"] / ms[0]["flux_dn"]
        self.assertGreater(np.std(f), 5 * np.median([m["flux_err_stat"] for m in ms]) / k)       # pixel and source noise alone
        self.assertTrue(all(m["usable"] for m in ms))
        faint = Z.psf_flux(100 * gpix((41, 41), 20.0, 20.0, 1.0) + rng.normal(0, 6, (41, 41)), h, P, RA0, DEC0)
        self.assertLess(faint["flux_err"] / faint["flux_err_stat"], 1.03)

    def test_second_source_is_not_usable(self):
        """SYNTHETIC: an unmodelled source 3 pixels away: no error of the PSF model explains that misfit."""
        rng, P, h = np.random.default_rng(13), stamp(1.0), header()
        d = 400 * gpix((41, 41), 20.0, 20.0, 1.0) + 900 * gpix((41, 41), 23.0, 20.5, 1.0) + rng.normal(0, 6, (41, 41))
        m = Z.psf_flux(d, h, P, RA0, DEC0)
        self.assertEqual((m["quality"], m["usable"]), ("chi2", False))

    def test_a_cosmic_ray_on_the_source_is_not_usable(self):
        """SYNTHETIC: one pixel under the source holds as much extra light as the source's peak: 12 to 40 % too much flux, which the
        test of chi2 against a PSF model wrong by 10 % lets pass.  Without it every epoch is usable, at any S/N."""
        rng, P, h, k = np.random.default_rng(19), stamp(1.0), header(), 10 ** (0.4 * 4.0)
        for F in (1000.0, 3000.0, 60000.0):                                    # S/N about 40, 100 and 600
            for dx, dy in ((0, 0), (1, 0), (0, -1)):
                d = F * gpix((41, 41), 20.0, 20.0, 1.0)
                d = d + rng.normal(0, 1, d.shape) * np.sqrt(36 + d / 6.2)
                self.assertTrue(Z.psf_flux(d, h, P, RA0, DEC0)["usable"])
                d[20 + dy, 20 + dx] += F * P.max()
                m = Z.psf_flux(d, h, P, RA0, DEC0)
                self.assertGreater(m["flux"] / k / F, 1.12)
                self.assertTrue("bad pixel" in m["quality"] and not m["usable"], (F, dx, dy, m["flux"] / k / F, m["chi2dof"]))

    def test_aperture_ratio(self):
        """SYNTHETIC: 1 for the right stamp, below 1 where the stamp is broader than the source, also with a neighbour fitted."""
        rng, h = np.random.default_rng(14), header()
        dec2 = DEC0 + 5 * PS / 3600
        d = 40000 * gpix((41, 41), 20.0, 20.0, 1.0) + 20000 * gpix((41, 41), 20.0, 25.0, 1.0) + rng.normal(0, 6, (41, 41)) + 2.0
        a = Z.psf_flux(d, h, stamp(1.0), RA0, DEC0, others=[(RA0, dec2)])
        self.assertLess(abs(a["ap_ratio"] - 1), 4 * a["ap_ratio_err"])
        self.assertLess(a["ap_ratio_err"], 0.01)
        b = Z.psf_flux(d, h, stamp(1.04), RA0, DEC0, others=[(RA0, dec2)])
        self.assertLess(b["ap_ratio"], 0.97)
        self.assertTrue(np.isnan(Z.psf_flux(rng.normal(0, 6, (41, 41)), h, stamp(), RA0, DEC0)["ap_ratio"]))

    def test_no_pixels_and_duplicate_positions(self):
        """No answer instead of a crash (numpy: Singular matrix), and the other epochs of a light curve go on."""
        rng, P, h = np.random.default_rng(15), stamp(), header()
        d = 1000 * gpix((41, 41), 20.0, 20.0, 1.1) + rng.normal(0, 5, (41, 41))
        yy, xx = np.mgrid[:41, :41]
        m = Z.psf_flux(np.where(np.hypot(xx - 20, yy - 20) < 19, np.nan, d), h, P, RA0, DEC0)
        self.assertTrue(np.isnan(m["flux"]) and np.isnan(m["flux_err"]) and m["quality"] == "masked" and not m["usable"])
        alone, dup = Z.psf_flux(d, h, P, RA0, DEC0), Z.psf_flux(d, h, P, RA0, DEC0, others=[(RA0, DEC0), (RA0, DEC0 + 0.1 / 3600)])
        self.assertAlmostEqual(alone["flux"], dup["flux"], 6)
        h2 = h.copy()
        h2["MAGZP"] = -999.0
        self.assertEqual(Z.psf_flux(d, h2, P, RA0, DEC0)["quality"], "no MAGZP")

    def test_joint_fit_with_neighbour(self):
        rng, P = np.random.default_rng(2), stamp(1.3)
        d = 3000 * gpix((41, 41), 20.2, 20.1, 1.3) + 9000 * gpix((41, 41), 23.4, 20.6, 1.3) + rng.normal(0, 3, (41, 41))
        j = Z.fit_psf(d, P, (20.2, 20.1), [(23.4, 20.6)], sigma=3.0)
        s = Z.fit_psf(d, P, (20.2, 20.1), sigma=3.0)
        self.assertLess(abs(j["amp"][0] - 3000), 4 * np.sqrt(j["cov"][0, 0]))
        self.assertLess(abs(j["amp"][1] - 9000), 4 * np.sqrt(j["cov"][1, 1]))
        self.assertGreater(s["amp"][0] / 3000, 1.2)                         # a single fit takes the neighbour's light

    def test_joint_fit_without_enough_independent_pixels(self):
        data = np.full((41, 41), np.nan)
        data[20, 20] = 100.0
        result = Z.fit_psf(data, stamp(), (20, 20), others_xy=[(21, 20)], sigma=1.0)
        self.assertFalse(np.isfinite(result["amp"]).any())

    def test_psf_flux_zero_point_quality(self):
        rng, P = np.random.default_rng(3), stamp()
        h = header(magzp=26.0)
        x, y = pix_of(0.0, 0.0)
        d = 1000 * gpix((41, 41), x, y, 1.1) + rng.normal(0, 4, (41, 41))
        m = Z.psf_flux(d, h, P, RA0, DEC0)
        self.assertEqual(m["quality"], "")
        self.assertAlmostEqual(m["flux"] / m["flux_dn"], 10 ** (0.4 * 4.0), 9)       # zp 30 against MAGZP 26
        self.assertAlmostEqual(m["x"], x, 6)
        d2 = d.copy()
        d2[18:23, 18:23] = np.nan
        self.assertIn("masked", Z.psf_flux(d2, h, P, RA0, DEC0)["quality"])
        self.assertEqual(Z.psf_flux(d, h, P, RA0 + 18 / 3600 / np.cos(np.radians(DEC0)), DEC0)["quality"], "off image")
        h2 = h.copy()
        del h2["MAGZP"]
        self.assertEqual(Z.psf_flux(d, h2, P, RA0, DEC0)["quality"], "no MAGZP")

    def test_mask_edges(self):
        rng = np.random.default_rng(4)
        d = rng.normal(0, 5, (41, 41))
        d[:, :4] = -1e4                                                     # image-edge fill
        d += -3000 * gpix(d.shape, 20.0, 20.0, 1.2)                        # over-subtracted core: carries pixel noise
        d[5:12, 28:34] = -2681.0 + rng.uniform(-0.5, 0.5, (7, 6))          # interior fill plateau (IPAC mask, fz dither)
        m = Z.mask_edges(d)
        self.assertTrue(np.isnan(m[:, :6]).all())
        self.assertFalse(np.isnan(m[17:24, 17:24]).any())
        self.assertTrue(np.isnan(m[5:12, 28:34]).all() and np.isnan(m[3, 30]))
        o = Z.mask_edges(d, fill=False)                                      # the original rule: border only
        self.assertFalse(np.isnan(o[5:12, 28:34]).any())

    def test_mask_edges_when_most_of_the_cutout_is_fill(self):
        """SYNTHETIC: fill on 30, 50 and 70 % of the columns.  A MAD of all pixels calls the distance to the fill noise and masks nothing."""
        rng = np.random.default_rng(16)
        for k in (19, 31, 43):
            d = rng.normal(0, 5, (62, 62))
            d[:, :k] = -1e4 + rng.uniform(-0.5, 0.5, (62, k))
            m = Z.mask_edges(d)
            self.assertTrue(np.isnan(m[:, :k]).all() and np.isfinite(m[:, k + 2:]).all(), k)
        m = Z.psf_flux(d + 1000 * gpix(d.shape, 30.5, 30.5, 1.1), header(62), stamp(), RA0, DEC0)
        self.assertTrue("masked" in m["quality"] and not m["usable"])

    def test_no_growing_masks_only_the_fill(self):
        d = np.random.default_rng(20).normal(0, 5, (41, 41))
        d[:, :3] = -1e4
        np.testing.assert_array_equal(np.isnan(Z.mask_edges(d, grow=0)), d == -1e4)

    def test_bad_noise_estimate_is_not_a_detection(self):
        """SYNTHETIC: a zero-filled cutout has no sky noise from which to assign a weight."""
        d = np.zeros((41, 41))
        d[8:33, 8:33] = 1000 * stamp()
        m = Z.psf_flux(d, header(), stamp(), RA0, DEC0)
        self.assertFalse(m["usable"])
        self.assertIn("noise", m["quality"])

    def test_centroid_finds_offset(self):
        """SYNTHETIC: the source sits 0.5" east and 0.3" south of the given position on 6 images."""
        rng, P, h = np.random.default_rng(5), stamp(1.2), header()
        x, y = pix_of(0.5, -0.3)
        ims = [dict(data=4000 * gpix((41, 41), x, y, 1.2) + rng.normal(0, 4, (41, 41)), header=h, psf=P) for _ in range(6)]
        c = Z.centroid(ims, RA0, DEC0)
        self.assertTrue(c["ok"])
        self.assertLess(abs(c["d_east"] - 0.5), 0.05)
        self.assertLess(abs(c["d_north"] + 0.3), 0.05)
        self.assertLess(c["ratio"], 1.0)


class Injection(unittest.TestCase):
    def test_null_injection_keeps_a_pull_without_dividing_by_zero(self):
        rng = np.random.default_rng(18)
        ims = [dict(data=rng.normal(0, 5, (41, 41)), header=header(), psf=stamp())]
        sites = pd.DataFrame(dict(ra=[RA0], dec=[DEC0]))
        with np.errstate(divide="raise", invalid="raise"):
            r = Z.recover(ims, sites, [0.0, 2e5], rng=rng)
            b = Z.bias_table(r)
        self.assertTrue(np.isfinite(r.pull.iloc[0]))
        self.assertTrue(np.isnan(r.ratio.iloc[0]) and np.isnan(r.ratio_raw.iloc[0]))
        self.assertTrue(np.isnan(b.flux0_over_inj.iloc[0]))
        self.assertTrue(np.isfinite(b.ratio_mean.iloc[1]))

    def test_recover_blank_and_bias_table(self):
        rng, P = np.random.default_rng(6), stamp()
        ims = [dict(data=rng.normal(0, 5, (41, 41)), header=header(magzp=26.0 + 0.1 * k), psf=P, epoch=dict(mjd=59000.0 + k, band="ztfr"))
               for k in range(60)]
        sites = pd.DataFrame(dict(ra=[RA0, RA0 + 3 / 3600 / np.cos(np.radians(DEC0))], dec=[DEC0, DEC0 + 2 / 3600], kind=["a", "b"]))
        r = Z.recover(ims, sites, [20000.0, 80000.0], rng=np.random.default_rng(7))
        self.assertEqual(len(r), 60 * 2 * 2)
        self.assertTrue(r.SYNTHETIC.all())
        self.assertLess(abs(r.ratio.mean() - 1), 4 * r.ratio.std() / np.sqrt(len(r)))
        b = Z.bias_table(r, by="flux_inj")
        self.assertEqual(list(b.n), [120, 120])
        self.assertTrue(b.SYNTHETIC.all())
        self.assertTrue((b.pull_rsd.between(0.8, 1.25)).all(), list(b.pull_rsd))

    def test_recover_at_the_supernova_and_nowhere(self):
        P, rng = stamp(), np.random.default_rng(17)
        ims = [dict(data=2000 * gpix((41, 41), 20.0, 20.0, 1.1) + rng.normal(0, 5, (41, 41)), header=header(), psf=P)]
        s = pd.DataFrame(dict(ra=[RA0], dec=[DEC0]))
        r = Z.recover(ims, s, [2e5], rng=rng, others=[(RA0, DEC0)])            # the site is the supernova that others names
        self.assertLess(abs(r.ratio.iloc[0] - 1), 0.05)
        self.assertEqual(len(Z.bias_table(Z.recover(ims, s.assign(dec=DEC0 + 0.01), [2e5], rng=rng))), 0)

    def test_inject_noise(self):
        P, rng = stamp(), np.random.default_rng(8)
        d = np.zeros((41, 41))
        a = np.array([Z.inject(d, P, 20.0, 20.0, 5000.0, 6.2, rng)[20, 20] for _ in range(2000)])
        m = Z.placed(P, 20.0, 20.0, d.shape)[20, 20]
        self.assertAlmostEqual(a.mean() / (5000 * m), 1.0, 2)
        self.assertAlmostEqual(a.var() / (5000 * m / 6.2), 1.0, 1)
        self.assertTrue(np.array_equal(Z.inject(d, P, 20.0, 20.0, 5000.0), 5000 * Z.placed(P, 20.0, 20.0, d.shape)))

    def test_host_light_and_blank_sites(self):
        from astropy.io import fits
        n = 81
        h = fits.Header()
        h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=RA0, CRVAL2=DEC0, CRPIX1=41, CRPIX2=41, CD1_1=-1 / 3600, CD1_2=0.0,
                 CD2_1=0.0, CD2_2=1 / 3600, MAGZP=26.0, GLOBMED=177.0)
        rng = np.random.default_rng(9)
        ref = 177.0 + rng.normal(0, 1.0, (n, n))
        ref[30:51, 30:51] += 50.0                                           # SYNTHETIC plateau of 50 DN per arcsec^2 at the centre
        ref += 20000 * gpix((n, n), 60.0, 60.0, 1.0)                        # a star the sites must avoid
        hl = Z.host_light(ref, h, RA0, DEC0)
        self.assertAlmostEqual(hl["sb"], 26.0 - 2.5 * np.log10(50.0), 1)
        self.assertEqual(hl["sky"], 177.0)
        b = Z.blank_sites(ref, h, n=4, avoid=[(RA0, DEC0)])
        self.assertEqual(len(b), 4)
        from astropy.wcs import WCS
        x, y = WCS(h).all_world2pix(b.ra, b.dec, 0)
        self.assertTrue(np.all(np.hypot(x - 60, y - 60) > 3))
        self.assertTrue(np.all((np.abs(x - 40) > 10) | (np.abs(y - 40) > 10)))

    def test_blanks_need_coverage_and_a_flat_sky_is_not_missing(self):
        ref = np.full((81, 81), 42.0)
        ref[30:51, 30:51] += 10.0
        m = Z.host_light(ref, header(81), RA0, DEC0, sky="border")
        self.assertEqual(m["sky"], 42.0)
        self.assertAlmostEqual(m["sb"], 26.0 - 2.5 * np.log10(10.0 / PS ** 2))
        ref[:] = np.nan
        self.assertTrue(Z.blank_sites(ref, header(81)).empty)
        ref[0:25] = np.random.default_rng(12).normal(0, 1, (25, 81))
        b = Z.blank_sites(ref, header(81))
        self.assertGreater(len(b), 0)
        self.assertTrue(all(Z.pixel(header(81), r, d)[1] < 23 for r, d in zip(b.ra, b.dec)))

    def test_blank_sites_avoid_across_ra_zero(self):
        h = header(81, ra=0.0001)
        b = Z.blank_sites(np.zeros((81, 81)), h, avoid=[(359.9999, DEC0)])
        self.assertTrue(all(np.hypot(x - 40, y - 40) > 5 for x, y in (Z.pixel(h, r, d) for r, d in zip(b.ra, b.dec))))


class Requests(unittest.TestCase):
    def setUp(self):
        import os, tempfile
        self.fetch, self.sleep, self.tmp = Q.fetch, Z._sleep, tempfile.TemporaryDirectory()
        self.env = os.environ.get("SNCANDLER_CACHE")
        os.environ["SNCANDLER_CACHE"] = self.tmp.name
        Z._sleep = lambda s: None

    def tearDown(self):
        import os
        Q.fetch, Z._sleep = self.fetch, self.sleep
        if self.env is None:
            os.environ.pop("SNCANDLER_CACHE", None)
        else:
            os.environ["SNCANDLER_CACHE"] = self.env
        self.tmp.cleanup()

    def test_no_image_is_not_a_dead_service(self):
        calls = []

        def f404(url, *a, **k):
            calls.append(url)
            raise Q.SourceDown("irsa.ipac.caltech.edu: HTTPError: HTTP Error 404: Not Found")
        Q.fetch = f404
        with self.assertRaises(Z.NoImage):
            Z._get("https://irsa.ipac.caltech.edu/x")
        self.assertEqual(len(calls), 1)
        self.assertTrue(Z._cached("https://irsa.ipac.caltech.edu/x"))
        with self.assertRaises(Z.NoImage):                                   # remembered: not asked again
            Z._get("https://irsa.ipac.caltech.edu/x")
        self.assertEqual(len(calls), 1)
        with self.assertRaises(Z.NoImage):
            Z._get("https://irsa.ipac.caltech.edu/x", refresh=True)
        self.assertEqual(len(calls), 2)

        def f503(url, *a, **k):
            calls.append(url)
            raise Q.SourceDown("irsa.ipac.caltech.edu: HTTPError: HTTP Error 503: Service Unavailable")
        Q.fetch, calls[:] = f503, []
        with self.assertRaises(Q.SourceDown):
            Z._get("https://irsa.ipac.caltech.edu/y", retries=2)
        self.assertEqual(len(calls), 3)
        Q.fetch = lambda *a, **k: (_ for _ in ()).throw(Q.SourceDown("x: error page instead of a table: usagefault: bad_request"))
        with self.assertRaises(ValueError):
            Z._get("https://irsa.ipac.caltech.edu/z")

    def test_on_image(self):
        e = dict(ra1=10.1, dec1=1.1, ra2=9.9, dec2=1.1, ra3=9.9, dec3=0.9, ra4=10.1, dec4=0.9)
        self.assertTrue(Z._on_image(e, 10.0, 1.0))
        self.assertFalse(Z._on_image(e, 10.3, 1.0))
        self.assertTrue(Z._on_image(dict(), 10.3, 1.0))
        with self.assertRaises(Z.NoImage):
            Z.cutout(dict(e, filefracday=20190101123456, field=1, filtercode="zg", ccdid=1, qid=1), 10.3, 1.0)

    def test_newly_available_file_beats_an_old_absence(self):
        url = "https://irsa.ipac.caltech.edu/synthetic"
        d, key = Z._key(url)
        d.mkdir(parents=True)
        (d / "NOIMAGE.txt").write_text(f"{key} 403 2026-01-01T00:00:00Z\n")
        (d / f"{key}.fits").write_bytes(b"SIMPLE  SYNTHETIC")       # successful refresh after the release
        self.assertEqual(Z._get(url), b"SIMPLE  SYNTHETIC")

    def test_epochs_parse_and_quality(self):
        csv = ("in_row_id,in_ra,in_dec," + Z.EPOCH_COLUMNS + "\n"
               "1,1,1,500,3,2,10,zg,20190101123456,2458484.623456,2.1,20.4,0,2023-01-01 00:00:00+00,1,30,1.1,1,1,1,1,1,1,1,1\n"
               "1,1,1,500,3,2,10,zr,20190102123456,2458485.623456,4.6,20.4,0,2023-01-01 00:00:00+00,1,30,1.1,1,1,1,1,1,1,1,1\n"
               "1,1,1,500,3,2,10,zr,20190103123456,2458486.623456,2.0,19.0,8,2023-01-01 00:00:00+00,1,30,1.1,1,1,1,1,1,1,1,1\n"
               "1,1,1,500,3,2,10,zg,20190104123456,2458487.623456,2.0,20.9,0,2099-01-01 00:00:00+00,1,30,1.1,1,1,1,1,1,1,1,1\n")
        seen = {}

        def fake(url, params=None, check=None, **k):
            seen.update(params)
            self.assertEqual(check(csv.encode()), "")
            return csv.encode()
        Q.fetch = fake
        t = Z.epochs(1.0, 1.0, start=58480, end=58490, bands="gr")
        self.assertEqual(list(t.quality), ["", "seeing", "infobits;maglimit", "not public"])
        self.assertEqual(list(t.band), ["ztfg", "ztfr", "ztfr", "ztfg"])
        self.assertAlmostEqual(t.mjd.iloc[0], 58484.123456, 6)
        self.assertIn("obsjd>=2458480.5", seen["WHERE"])
        self.assertIn("'zg','zr'", seen["WHERE"])

        Q.fetch = lambda *a, **kw: csv.replace("2.1,20.4", ",").encode()
        self.assertEqual(Z.epochs(1.0, 1.0).quality.iloc[0], "maglimit;seeing")
        Q.fetch = lambda *a, **kw: csv.replace("2458484.623456", "").replace(",zg,20190101", ",zx,20190101").encode()
        self.assertEqual(Z.epochs(1.0, 1.0).quality.iloc[-1], "obsjd;filtercode")

    def test_empty_metadata_table_preserves_the_mask_columns(self):
        Q.fetch = lambda *a, **kw: (Z.EPOCH_COLUMNS + "\n").encode()
        t = Z.light_curve(RA0, DEC0, (58480, 58600), verbose=False)
        self.assertIn("flux", t[t.usable & ~t.is_baseline])
        self.assertEqual(len(t), 0)


class LightCurve(unittest.TestCase):
    """SYNTHETIC IRSA: one quadrant, g and r; the reference holds a ghost of the SN (a constant negative point source), the
    baseline epochs must remove it; one file is missing."""
    def setUp(self):
        self.saved = {k: getattr(Z, k) for k in ("epochs", "references", "cutout", "_cached")}
        rng = np.random.default_rng(10)
        mjd = np.concatenate([np.sort(rng.uniform(58300, 58400, 12)), np.sort(rng.uniform(58500, 58560, 30)), np.sort(rng.uniform(58700, 58800, 12))])
        E = pd.DataFrame(dict(field=600, ccdid=4, qid=1, rcid=12, filtercode=np.where(np.arange(len(mjd)) % 2, "zr", "zg"), mjd=mjd,
                              filefracday=(20180000000000 + np.arange(len(mjd))), seeing=2.0, maglimit=20.5, quality=""))
        E["band"], E["obsjd"] = E.filtercode.map(Z.BAND), E.mjd + 2400000.5
        self.E, self.P, self.rng = E, stamp(1.2), rng
        self.truth = lambda m: 30000 * np.exp(-0.5 * ((m - 58525) / 12) ** 2)        # zp 30 counts, both bands
        Z.epochs = lambda *a, **k: self.E.copy()
        Z.references = lambda *a, **k: pd.DataFrame(dict(field=[600, 600], ccdid=4, qid=1, filtercode=["zg", "zr"], nframes=15,
                                                          maglimit=22.0, start_mjd=58450.0, end_mjd=58520.0))
        Z._cached = lambda *a, **k: False

        def cut(e, ra, dec, size_pix=41, kind="diff", **k):
            if int(e["filefracday"]) == 20180000000020:
                raise Z.NoImage("IRSA 404: synthetic")
            h = header(magzp=26.0)
            x, y = pix_of(0, 0)
            f30 = self.truth(e["mjd"]) - 800.0                                  # ghost of 800 counts in the reference
            d = f30 * 10 ** (-0.4 * 4.0) * gpix((41, 41), x, y, 1.2) + self.rng.normal(0, 6, (41, 41))
            return d, h, self.P
        Z.cutout = cut

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(Z, k, v)

    def test_light_curve(self):
        with self.assertRaises(RuntimeError):
            Z.light_curve(RA0, DEC0, (58480, 58600), max_files=10, verbose=False)
        ims = []
        t = Z.light_curve(RA0, DEC0, (58480, 58600), max_files=1000, verbose=False, images=ims)
        self.assertEqual(list(t.columns[:5]), ["mjd", "band", "flux", "flux_err", "zp"])
        self.assertEqual((t.quality == "no image").sum(), 1)
        g = t[(t.quality == "") & ~t.is_baseline]
        pull = (g.flux - self.truth(g.mjd)) / g.flux_err
        self.assertLess(abs(pull.mean()), 0.6)
        self.assertTrue(0.6 < pull.std() < 1.6, pull.std())
        rep = t.attrs["report"]
        self.assertEqual(len(rep["groups"]), 2)
        for grp in rep["groups"]:
            self.assertLess(abs(grp["baseline"] + 800), 4 * grp["baseline_err"] + 1)
            self.assertTrue(grp["ref_holds_sn"])
        self.assertEqual(len(ims), len(t) - 1)
        self.assertFalse(t.usable[t.quality == "no image"].any())
        self.assertTrue(t.usable[t.quality == ""].all())
        self.assertIsNone(rep["seeing_check"]["ztfg"]["depends"])              # one seeing only
        n = Z.light_curve(RA0, DEC0, (58480, 58600), n_baseline=2, max_files=1000, verbose=False)
        self.assertTrue(n.quality.str.contains("no baseline").all() and not n.usable.any())
        t2 = Z.light_curve(RA0, DEC0, (58480, 58600), max_epochs=10, n_baseline=4, max_files=1000, verbose=False)
        self.assertEqual((~t2.is_baseline).sum(), 10)
        self.assertEqual(t2.is_baseline.sum(), 8)
        for fc, x in t2[t2.is_baseline].groupby("filtercode"):                # nearest: two before, two after the window
            e = self.E[self.E.filtercode == fc]
            want = sorted(e[e.mjd < 58480].mjd.nlargest(2)) + sorted(e[e.mjd > 58600].mjd.nsmallest(2))
            self.assertEqual(sorted(x.mjd), want)
        t3 = Z.light_curve(RA0, DEC0, (58480, 58600), n_baseline=4, pick="spread", max_files=1000, verbose=False)
        self.assertGreater(t3[t3.is_baseline].mjd.max() - t3[t3.is_baseline].mjd.min(), 400)

    def test_baseline_never_reuses_a_measured_epoch(self):
        """SYNTHETIC: the requested light curve extends into the pre-SN years."""
        t = Z.light_curve(RA0, DEC0, (58480, 58600), start=58300, max_files=1000, verbose=False)
        self.assertFalse(t.filefracday.duplicated().any())
        self.assertTrue((t.loc[t.is_baseline, "mjd"] > 58600).all())
        self.assertEqual(len(t), len(self.E))
        self.assertEqual((~t.is_baseline).sum(), 42)

    def test_epoch_budget_with_two_bands(self):
        for n in (0, 1, 3, 5):
            t = Z.light_curve(RA0, DEC0, (58480, 58600), max_epochs=n, n_baseline=4, verbose=False)
            self.assertEqual((~t.is_baseline).sum(), n)
            self.assertEqual(t.band.nunique(), min(n, 2))
        with self.assertRaisesRegex(ValueError, "integers"):
            Z.light_curve(RA0, DEC0, (58480, 58600), max_epochs=1.5, verbose=False)

    def test_unknown_reference_dates_do_not_certify_a_clean_reference(self):
        prev = Z.references
        Z.references = lambda *a, **k: prev(*a, **k).assign(start_mjd=np.nan)
        t = Z.light_curve(RA0, DEC0, (58480, 58600), max_epochs=2, n_baseline=4, verbose=False)
        self.assertTrue(all(g["ref_holds_sn"] is None for g in t.attrs["report"]["groups"]))

    def test_seeing_dependent_psf_error_is_reported(self):
        """SYNTHETIC bright source (S/N about 400): below 1.8" it is 4 % narrower than the stamp.  The table shows it and a warning says it;
        with a right stamp there is no warning."""
        import warnings
        self.E["seeing"] = np.where(np.arange(len(self.E)) % 4 < 2, 1.5, 2.3)

        def bright(narrow):
            def cut(e, ra, dec, size_pix=41, kind="diff", **k):
                s = 1.2 * (narrow if e["seeing"] < 1.8 else 1.0)
                src = 40 * self.truth(e["mjd"]) * 10 ** (-0.4 * 4.0) * gpix((41, 41), *pix_of(0, 0), s)
                return src + self.rng.normal(0, 1, src.shape) * np.sqrt(36 + src / 6.2), header(magzp=26.0), self.P
            return cut
        for narrow, n in ((0.96, 2), (1.0, 0)):
            Z.cutout = bright(narrow)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                t = Z.light_curve(RA0, DEC0, (58480, 58600), max_files=1000, verbose=False)
            self.assertEqual(sum("aperture-to-PSF" in str(x.message) for x in w), n)
            g = t[~t.is_baseline & t.ap_ratio.notna() & (t.flux > 5e4)]
            self.assertAlmostEqual(g.ap_ratio[g.seeing > 1.8].median(), 1.0, delta=0.01)
            self.assertAlmostEqual(g.ap_ratio[g.seeing < 1.8].median(), 0.963 if narrow < 1 else 1.0, delta=0.01)

    def test_baseline_error_carries_the_measured_scatter(self):
        """SYNTHETIC: the level under the source jumps by 3 x the quoted error from epoch to epoch: the error of the mean must show it."""
        clean = Z.light_curve(RA0, DEC0, (58480, 58600), max_files=1000, min_rescale=12, verbose=False)
        cut, rng = Z.cutout, np.random.default_rng(18)

        def jumpy(*a, **k):
            d, h, P = cut(*a, **k)
            return d + rng.normal(0, 3 * 28.0) * gpix(d.shape, 20.0, 20.0, 1.2), h, P      # 28 DN: error of one epoch
        Z.cutout = jumpy
        t = Z.light_curve(RA0, DEC0, (58480, 58600), max_files=1000, min_rescale=12, verbose=False)
        for b, g in t.groupby("band"):
            self.assertGreater(g.err_scale.iloc[0], 1.5)
            c = clean[clean.band == b]
            self.assertAlmostEqual(g.baseline_err.iloc[0] / (c.baseline_err.iloc[0] / max(c.err_scale.iloc[0], 1)) / g.err_scale.iloc[0], 1.0, delta=0.15)


class FineStamps(unittest.TestCase):
    """SYNTHETIC stars narrower than two pixels, integrated over the pixels analytically: the stamps are not interpolated to make them."""

    @staticmethod
    def cells(centre, n, step, s):
        edge = (np.arange(n + 1) - n / 2) * step - centre
        return np.diff(erf(edge / s / np.sqrt(2)) / 2)

    def star(self, x, y, n=41, s=0.5):
        return np.outer(self.cells(y, n, 1.0, s), self.cells(x, n, 1.0, s))

    def test_flux_of_undersampled_stars(self):
        rng, s, h = np.random.default_rng(5), 0.5, 8
        own = self.star(0, 0, 2 * h + 1)
        stamps = [(k, False, np.outer(*[self.cells(0, (2 * h + 1) * k, 1 / k, s)] * 2)) for k in (4, 5)]        # an even and an odd array
        g = (np.arange((2 * h + 1) * 5) - ((2 * h + 1) * 5 - 1) / 2) / 5
        line = (erf((g + 0.5) / s / np.sqrt(2)) - erf((g - 0.5) / s / np.sqrt(2))) / 2                          # light in a whole pixel at each fine offset
        stamps.append((5, True, np.outer(line, line)))
        old, new = [], {i: [] for i in range(3)}
        for x, y in rng.uniform(-0.5, 0.5, (12, 2)):
            image, at = 1000 * self.star(x, y), (20 + x, 20 + y)
            old.append(Z.fit_psf(image, own, at, sigma=1.0, poisson=False)["amp"][0] / 1000 - 1)
            for i, (k, has, p) in enumerate(stamps):
                f = Z.fit_psf(image, p, at, sigma=1.0, poisson=False, psf_oversample=k, psf_has_pixel=has)
                new[i].append(f["amp"][0] / 1000 - 1)
                np.testing.assert_allclose(Z.inject(np.zeros((41, 41)), p, *at, 1000.0, psf_oversample=k, psf_has_pixel=has), image, atol=2.0)
        self.assertLess(np.mean(old), -0.02)                      # what a stamp on the image's own pixels gives
        for i in new:
            self.assertLess(np.abs(new[i]).max(), 2e-3)

    def test_two_stars_and_refusals(self):
        p = np.outer(*[self.cells(0, 68, 0.25, 0.5)] * 2)
        image = 500 * self.star(0.3, 0.1) + 200 * self.star(3.4, -1.2)
        f = Z.fit_psf(image, p, (20.3, 20.1), [(23.4, 18.8)], sigma=1.0, poisson=False, psf_oversample=4, psf_has_pixel=False)
        np.testing.assert_allclose(f["amp"], [500, 200], rtol=3e-3)
        self.assertIsNone(Z.placed(p, 3.0, 20.0, (41, 41), psf_oversample=4))
        for bad in (0, 2.5):
            with self.assertRaises(ValueError):
                Z.placed(p, 20.0, 20.0, (41, 41), psf_oversample=bad)


class OneWcsPerImage(unittest.TestCase):
    def test_same_numbers_and_one_wcs(self):
        from unittest import mock
        from astropy.wcs import WCS
        H, P = header(), stamp()
        D = np.random.default_rng(3).normal(0, 5, (41, 41)) + 3000 * gpix((41, 41), 20.2, 19.9, 1.1)
        a, b = Z.psf_flux(D, H, P, RA0, DEC0), Z.psf_flux(D, H, P, RA0, DEC0, wcs=WCS(H))
        self.assertEqual({k: a[k] for k in ("flux", "flux_err", "x", "y")}, {k: b[k] for k in ("flux", "flux_err", "x", "y")})
        sites = pd.DataFrame(dict(ra=[RA0, RA0 + 1e-4], dec=[DEC0, DEC0]))
        with mock.patch("astropy.wcs.WCS", wraps=WCS) as made:
            r = Z.recover([dict(data=D, header=H, psf=P)], sites, [500.0, 1000.0], rng=np.random.default_rng(1), zp=26.0)
        self.assertEqual((len(r), made.call_count), (4, 1))


if __name__ == "__main__":
    unittest.main()

"""Offline tests of imphot on SYNTHETIC images of known answer (no network: the fetchers are fed in-memory FITS).
Run: python -m unittest discover -s tests"""
import io, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.special import gammaincinv
from sncandler import imphot as I, query as Q


def sersic(shape, x0, y0, flux, re, n, q=1.0, th=0.0, sub=5):
    """SYNTHETIC Sersic galaxy integrated over pixels, unit total on an infinite grid times flux."""
    off = (np.arange(sub) + 0.5) / sub - 0.5
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    b, img = gammaincinv(2 * n, 0.5), np.zeros(shape)
    for dy in off:
        for dx in off:
            u = (xx + dx - x0) * np.cos(th) + (yy + dy - y0) * np.sin(th)
            v = -(xx + dx - x0) * np.sin(th) + (yy + dy - y0) * np.cos(th)
            img += np.exp(-b * (np.hypot(u, v / q) / re) ** (1 / n))
    from scipy.special import gamma
    norm = 2 * np.pi * re ** 2 * q * n * np.exp(0) * gamma(2 * n) / b ** (2 * n) * sub ** 2
    return flux * img / norm


def moffat(n_half, fwhm, beta=2.5):
    y, x = np.mgrid[-n_half:n_half + 1, -n_half:n_half + 1]
    a = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    p = (1 + (x * x + y * y) / a ** 2) ** -beta
    return p / p.sum()


class Apertures(unittest.TestCase):
    def test_growth_includes_boundary_pixels_at_every_radius(self):
        img = np.ones((51, 51))
        for sub, q in ((1, 1.0), (5, 1.0), (5, 0.5)):
            radii = [1, 2, 3, 4, 5, 10]
            f = I.curve_of_growth(img, 25, 25, 1, q, 0, radii, sub=sub)
            np.testing.assert_allclose(f, [I.ellipse_weights(img.shape, 25, 25, a, q, sub=sub).sum() for a in radii])

    def test_bad_pixels_outside_aperture_do_not_poison_the_sum(self):
        img = np.ones((7, 7))
        iv = np.full_like(img, 4.0)
        w = I.ellipse_weights(img.shape, 3, 3, 1, sub=1)
        img[0, 0] = iv[0, 0] = np.nan
        iv[3, 3] = np.inf
        m = I.aperture_flux(img, iv, w)
        self.assertEqual(m["flux"], 5.0)
        self.assertAlmostEqual(m["err"], np.sqrt(5 / 4))
        self.assertEqual(m["frac_nodata"], 0.2)
        img[3, 2] = np.nan
        m = I.aperture_flux(img, iv, w)
        self.assertTrue(np.isnan(m["flux"]))
        self.assertEqual(m["frac_nodata"], 0.4)

    def test_growth_near_an_edge_or_on_a_blank_does_not_converge(self):
        img = sersic((121, 121), 5, 60, 1000, 4, 1)
        self.assertEqual(I.grow(img, 5, 60, 4, 1, 0)[1], 2)
        self.assertEqual(I.grow(np.zeros_like(img), 60, 60, 4, 1, 0)[1], 1)

    def test_fill_masked_whole_rings_require_an_actual_neighbour(self):
        img = np.full((15, 15), 7.0)
        bad = I.disc_mask(img.shape, [7], [7], 1.9)
        filled = I.fill_masked(np.where(bad, np.nan, img), bad, 7, 7)
        np.testing.assert_allclose(filled, img)
        self.assertTrue(np.isnan(I.fill_masked(img, np.ones_like(bad), 7, 7)).all())

    def test_area_and_growth_agree(self):
        w = I.ellipse_weights((101, 101), 50.2, 49.7, 20.0, 0.5, 0.4)
        self.assertAlmostEqual(w.sum() / (np.pi * 20 * 10), 1.0, 2)
        img = sersic((201, 201), 100.3, 99.6, 1000.0, 8.0, 1.0, 0.6, 0.5)
        cg = I.curve_of_growth(img, 100.3, 99.6, 8.0, 0.6, 0.5, [8.0, 30.0])
        for R, f in zip((8.0, 30.0), cg):
            self.assertAlmostEqual(f, np.sum(I.ellipse_weights(img.shape, 100.3, 99.6, R, 0.6, 0.5) * img), 6)
        self.assertAlmostEqual(cg[0] / 1000.0, 0.5, 2)                       # half the light inside R_e

    def test_sky_angle(self):
        from astropy.wcs import WCS
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [150.0, 2.0], [50, 50]
        w.wcs.cd = np.array([[-0.262 / 3600, 0], [0, 0.262 / 3600]])          # north up, east left
        self.assertAlmostEqual(I.sky_angle(0.0, w), np.pi / 2, 10)            # PA 0: along +y
        self.assertAlmostEqual(abs(I.sky_angle(np.pi / 2, w)), np.pi, 10)     # PA 90 (east): along -x

    def test_flux_bias_and_error_coverage(self):
        """White noise: unbiased flux and pulls of unit width; low S/N (about 3 sigma) and a null (no galaxy) included."""
        rng = np.random.default_rng(5)
        sh, sig = (121, 121), 0.05
        w = I.ellipse_weights(sh, 60.0, 60.0, 24.0, 0.7, 0.3)
        for flux in (0.0, 3 * sig * np.sqrt(w.sum()), 200.0):
            g = sersic(sh, 60.0, 60.0, flux, 6.0, 1.0, 0.7, 0.3)
            m = [I.aperture_flux(g + rng.normal(0, sig, sh), np.full(sh, sig ** -2), w) for _ in range(400)]
            f, e = np.array([x["flux"] for x in m]), np.array([x["err"] for x in m])
            truth = np.sum(w * g)
            self.assertLess(abs(f.mean() - truth), 4 * e[0] / 20)
            self.assertAlmostEqual(np.std((f - truth) / e), 1.0, delta=0.1)

    def test_correlated_noise_needs_the_factor(self):
        """Smoothed noise: the ivar error is too small; noise_factor restores unit-width pulls on blank apertures."""
        rng = np.random.default_rng(6)
        sh = (400, 400)
        raw = gaussian_filter(rng.normal(0, 1, sh), 1.0)
        var = np.full(sh, raw.var())
        e, n = I.noise_factor(raw, var, 4.0)
        self.assertGreater(n, 100)
        W = I.ellipse_weights((41, 41), 20, 20, 4.0)
        pulls = []
        for _ in range(300):
            x, y = rng.integers(25, 375, 2)
            m = I.aperture_flux(raw[y - 20:y + 21, x - 20:x + 21], 1 / var[:41, :41], W)
            pulls.append(m["flux"] / m["err"])
        self.assertGreater(np.std(pulls), 1.5)                                # ivar alone under-states the error
        self.assertAlmostEqual(np.std(pulls) / e, 1.0, delta=0.12)

    def test_noise_factor_keeps_nearly_all_correlated_noise(self):
        """SYNTHETIC noise blurred by one pixel: 9-16 % of the factor was lost with a filter of 6 r, 0-5 % is with 10 r."""
        r, e, truth = 3.5, [], []
        W = I.ellipse_weights((25, 25), 12, 12, r)
        for k in range(12):
            rng = np.random.default_rng(k)
            raw = gaussian_filter(rng.normal(0, 1, (201, 201)), 1.0, mode="wrap")
            raw /= raw.std()
            e.append(I.noise_factor(raw, np.ones_like(raw), r, seed=k)[0])
            truth += [np.sum(W * raw[y - 12:y + 13, x - 12:x + 13]) for x, y in rng.integers(12, 188, (200, 2))]
        self.assertAlmostEqual(np.mean(e) / (np.std(truth) / np.sqrt(np.sum(W ** 2))), 0.98, delta=0.06)
        # An image narrower than 20 r takes a narrower filter, down to 6 r; a smaller one gives no factor.
        self.assertTrue(np.isfinite(I.noise_factor(raw[:60, :60], np.ones((60, 60)), r)[0]))
        self.assertTrue(np.isnan(I.noise_factor(raw[:40, :40], np.ones((40, 40)), r)[0]))

    def test_grow(self):
        img = sersic((301, 301), 150.0, 150.0, 1000.0, 6.0, 1.0, 0.8, 0.0)
        A, flag = I.grow(img, 150.0, 150.0, 6.0, 0.8, 0.0, floor_a=24.0)
        self.assertEqual(flag, 0)
        self.assertGreaterEqual(A, 24.0)
        self.assertGreater(I.curve_of_growth(img, 150, 150, 6.0, 0.8, 0.0, [A])[0] / 1000.0, 0.985)
        self.assertEqual(I.grow(img[100:200, 100:200], 50.0, 50.0, 6.0, 0.8, 0.0, floor_a=60.0)[1], 2)   # galaxy larger than the cutout

    def test_grow_from_a_small_ellipse(self):
        """SYNTHETIC, noise-free: started inside the core it either reaches the light or says that it did not."""
        img = sersic((121, 121), 60.3, 59.8, 1000.0, 4.0, 1.0)
        for a in (0.5, 1.0, 2.0, 3.0):
            A, flag = I.grow(img, 60.3, 59.8, a, 1.0, 0.0)
            f = I.curve_of_growth(img, 60.3, 59.8, a, 1.0, 0.0, [A])[0] / 1000.0
            self.assertTrue(f > 0.97 if flag == 0 else a < 2 and flag == 1, (a, A, flag, f))

    def test_grow_without_a_radius(self):
        """A catalogue gives a point source the size 0 (or nothing): no crash, and not 'converged'."""
        for a in (0.0, np.float64(0), np.nan):
            self.assertEqual(I.grow(np.ones((41, 41)), 20.0, 20.0, a, 1.0, 0.0)[1], 1)

    def test_model_subtraction_removes_the_neighbour(self):
        rng = np.random.default_rng(7)
        sh = (161, 161)
        host, nbr = sersic(sh, 80, 80, 500.0, 5.0, 1.0), sersic(sh, 98, 82, 300.0, 3.0, 1.0)
        halo = sersic(sh, 80, 80, 40.0, 25.0, 1.0)                             # light the catalogue model missed
        img = host + nbr + halo + rng.normal(0, 0.02, sh)
        w = I.ellipse_weights(sh, 80, 80, 30.0)
        m = I.model_subtracted_flux(img, host + nbr, np.full(sh, 0.02 ** -2), w, 500.0)
        self.assertAlmostEqual(m["flux"], 500.0 + np.sum(w * halo), delta=3 * m["err"])
        self.assertGreater(I.aperture_flux(img, np.full(sh, 0.02 ** -2), w)["flux"] - m["flux"], 250.0)

    def test_fill_masked_keeps_the_profile(self):
        img = sersic((121, 121), 60, 60, 1000.0, 8.0, 1.0)
        bad = I.disc_mask(img.shape, [70.0], [62.0], 5.0)
        f = I.fill_masked(np.where(bad, 1e6, img), bad, 60, 60)
        w = I.ellipse_weights(img.shape, 60, 60, 40.0)
        self.assertAlmostEqual(np.sum(w * f) / np.sum(w * img), 1.0, 2)


    def test_fill_masked_follows_an_inclined_galaxy(self):
        """SYNTHETIC inclined disc with a star mask on its major or minor axis: the fill along ellipses keeps the total, round
        rings lose or add several per cent."""
        img = sersic((121, 121), 60, 60, 1000.0, 12.0, 1.0, 0.5, 0.7)
        w = I.ellipse_weights(img.shape, 60, 60, 45.0, 0.5, 0.7)
        for turn in (0.0, np.pi / 2):
            x, y = 60 + 12 * np.cos(0.7 + turn), 60 + 12 * np.sin(0.7 + turn)
            bad = I.disc_mask(img.shape, [x], [y], 7.0)
            hole = np.where(bad, np.nan, img)
            err = [np.sum(w * I.fill_masked(hole, bad, 60, 60, *shape)) / np.sum(w * img) - 1 for shape in ((), (0.5, 0.7))]
            self.assertGreater(abs(err[0]), 0.03)
            self.assertLess(abs(err[1]), 0.01)

    def test_a_masked_array_is_the_same_as_missing_pixels(self):
        """SYNTHETIC: a hot spot hidden by a numpy mask.  Its value must not enter, and its place must count as missing."""
        img = sersic((81, 81), 40, 40, 1000.0, 5.0, 1.0) + np.random.default_rng(2).normal(0, 1, (81, 81))
        bad = I.disc_mask(img.shape, [46.0], [41.0], 2.5)
        hidden, hole = np.ma.array(np.where(bad, 1e5, img), mask=bad), np.where(bad, np.nan, img)
        iv, w, none = np.ones_like(img), I.ellipse_weights(img.shape, 40, 40, 20.0), np.zeros_like(bad)
        for f in (lambda x: list(I.aperture_flux(x, iv, w).values()), lambda x: I.curve_of_growth(x, 40, 40, 20.0, 1.0, 0.0, [5.0, 20.0]),
                  lambda x: I.fill_masked(x, none, 40, 40), lambda x: I.local_background(x, 40, 40, 0.0),
                  lambda x: I.noise_factor(x, iv, 2.0), lambda x: I.empty_aperture_ratio(x, iv, ~none, 40, 40, 20, 38, 2.0)):
            np.testing.assert_array_equal(f(hidden), f(hole))
        self.assertGreater(I.aperture_flux(hidden, iv, w)["frac_nodata"], 0.01)
        self.assertTrue(np.isnan(I.aperture_flux(hidden, iv, w)["flux"]))

    def test_ellipse_partly_or_wholly_off_the_image(self):
        big = I.ellipse_weights((80, 90), 30.4, 41.7, 12.0, 0.4, 1.1)
        np.testing.assert_array_equal(I.ellipse_weights((40, 50), 5.4, 1.7, 12.0, 0.4, 1.1), big[40:80, 25:75])
        for x, y, a in ((-30.0, 5.0, 7.0), (5.0, 300.0, 7.0), (np.nan, 5.0, 7.0), (5.0, 5.0, np.nan)):
            self.assertEqual(I.ellipse_weights((20, 21), x, y, a).tolist(), np.zeros((20, 21)).tolist())
        self.assertTrue((I.ellipse_weights((20, 21), 5.0, 5.0, 1e4) == 1).all())


class PSF(unittest.TestCase):
    def test_colour_of_a_star_after_matching(self):
        """Moffat PSFs: the Gaussian kernel leaves a colour error at 1.5"; the Fourier kernel from the true PSFs removes it."""
        ps, h = 0.262, 40
        Pg, Pr = moffat(h, 1.3 / ps), moffat(h, 1.6 / ps)
        T = I.gaussian_psf(h, 2.0 / ps)
        w = I.ellipse_weights((2 * h + 1, 2 * h + 1), h, h, 1.5 / ps)
        frac = {}
        for name, kg, kr in (("gauss", I.gaussian_kernel(1.3, 2.0, ps)[0], I.gaussian_kernel(1.6, 2.0, ps)[0]),
                             ("fourier", I.fourier_kernel(Pg, T), I.fourier_kernel(Pr, T))):
            frac[name] = -2.5 * np.log10(np.sum(w * I.psf_match(Pg, kg)) / np.sum(w * I.psf_match(Pr, kr)))
        self.assertLess(abs(frac["fourier"]), 0.005)
        self.assertGreater(abs(frac["gauss"]), abs(frac["fourier"]))
        self.assertFalse(I.gaussian_kernel(2.1, 2.0, ps)[2])                   # already broader than the target

    def test_a_kernel_narrower_than_a_pixel_still_blurs(self):
        """SYNTHETIC Gaussian stars, seeing 5 % apart at 2.5-3.5 pixels FWHM.  The kernel is 0.34-0.48 pixels wide: sampled as it
        stands it left the flux inside half a FWHM 0.02-0.06 mag too bright."""
        from scipy.special import erf

        def star(s, x=30.3, y=29.6, n=61):
            i = np.arange(n)[:, None]
            f = [np.diff(erf((np.r_[i[:, 0] - 0.5, n - 0.5] - c) / (np.sqrt(2) * s))) / 2 for c in (y, x)]
            return np.outer(*f)
        for fwhm in (2.5, 3.0, 3.5):
            for ratio in (1.02, 1.05, 1.08):
                k, sk, ok = I.gaussian_kernel(fwhm, ratio * fwhm, 1.0)
                h = k.shape[0] // 2
                self.assertTrue(ok)
                self.assertAlmostEqual(np.sqrt((k.sum(0) * np.arange(-h, h + 1) ** 2).sum()), sk, 5)
                w = I.ellipse_weights((61, 61), 30.3, 29.6, fwhm / 2, sub=11)
                sharp, soft = star(fwhm / 2.354820045), star(ratio * fwhm / 2.354820045)
                self.assertLess(abs(2.5 * np.log10((w * I.psf_match(sharp, k)).sum() / (w * soft).sum())), 0.009)

    def test_matched_error_weights(self):
        """The error through W = A * K matches the scatter of the convolved-image sum."""
        rng = np.random.default_rng(8)
        k = I.gaussian_kernel(1.0, 2.0, 0.262)[0]
        w = I.ellipse_weights((81, 81), 40, 40, 6.0)
        s = [np.sum(w * I.psf_match(rng.normal(0, 1, (81, 81)), k)) for _ in range(2000)]
        self.assertAlmostEqual(np.std(s) / I.aperture_flux(np.zeros((81, 81)), np.ones((81, 81)), w, kernel=k)["err"], 1.0, delta=0.06)


class Masks(unittest.TestCase):
    def test_star_rules(self):
        np.testing.assert_allclose(I.star_radius_arcsec([18.0, 21.0, 10.0, np.nan]), [2.0, 2.0, 12.0, 2.0])
        cat = pd.DataFrame(dict(ra=[150.0, 150.0 + 5 / 3600, 150.0 + 0.5 / 3600], dec=[2.0, 2.0, 2.0], type=["PSF", "PSF", "PSF"], ref_cat=["G3", "G3", "G3"],
                                parallax=[0.1, 2.0, 0.0], parallax_ivar=[1.0, 100.0, 1.0], pmra=[0, 0, 0], pmra_ivar=[1, 1, 1], pmdec=[0, 0, 0], pmdec_ivar=[1, 1, 1],
                                gaia_phot_g_mean_mag=[17.0, 15.0, 18.0]))
        ra, dec, r = I.stars_to_mask(cat, 150.0, 2.0)
        self.assertEqual(len(ra), 1)                                           # two nuclei kept, one moving star masked
        self.assertAlmostEqual(ra[0], 150.0 + 5 / 3600)


class Supernova(unittest.TestCase):
    def test_sn_light_fraction(self):
        mjd = np.array([58000.0, 58010.0, 58500.0, 59500.0])
        f, n, k = I.sn_light_fraction(lambda t: np.full(len(t), 2.0), mjd, np.ones(4), 58005.0, 10.0)
        self.assertEqual((n, k), (4, 2))
        self.assertAlmostEqual(f, 2 * 2.0 / (10.0 * 4))
        self.assertEqual(I.sn_light_fraction(lambda t: t * 0 + 1, mjd, np.ones(4), 50000.0, 10.0)[0], 0.0)
        self.assertTrue(np.isnan(I.sn_light_fraction(lambda t: t, mjd, np.ones(4), np.nan, 10.0)[0]))
        np.testing.assert_array_equal(I.sn_in_images([55197, 55197], [56990, 56990], [56000, 58000]), [True, False])

    def test_background_and_empty_apertures(self):
        rng = np.random.default_rng(21)
        img = sersic((201, 201), 100, 100, 500.0, 6.0, 1.0) + 0.3 + rng.normal(0, 0.1, (201, 201))
        lev, rms, n = I.local_background(img, 100, 100, 50)
        self.assertAlmostEqual(lev, 0.3, delta=0.01); self.assertAlmostEqual(rms, 0.1, delta=0.01); self.assertGreater(n, 1000)
        ok = np.ones(img.shape, bool)
        r, k = I.empty_aperture_ratio(img - lev, np.full(img.shape, 100.0), ok, 100, 100, 50, 90, 4.0, n=60)
        self.assertEqual(k, 60); self.assertAlmostEqual(r, 1.0, delta=0.25)        # white noise: ratio 1
        cn = gaussian_filter(rng.normal(0, 1, (201, 201)), 1.0)
        r2, _ = I.empty_aperture_ratio(cn, np.full(img.shape, 1 / cn.var()), ok, 100, 100, 50, 90, 4.0, n=60)
        self.assertGreater(r2, 2.0)                                                  # correlated noise: ivar alone too small
        self.assertTrue(np.isnan(I.empty_aperture_ratio(cn, np.ones(img.shape), np.zeros(img.shape, bool), 100, 100, 50, 90, 4.0)[0]))

    def test_no_inverse_variance_means_no_blank_apertures_used(self):
        img = np.zeros((61, 61))
        ratio, n = I.empty_aperture_ratio(img, img, np.ones_like(img, bool), 30, 30, 10, 20, 3.0)
        self.assertEqual(n, 0)
        self.assertTrue(np.isnan(ratio))


class Fetchers(unittest.TestCase):
    """Parsing only: query.fetch is replaced by in-memory SYNTHETIC FITS, so nothing goes on the network."""

    def setUp(self):
        self.keep = Q.fetch

    def tearDown(self):
        Q.fetch = self.keep

    @staticmethod
    def cube(data, kind, bands="griz", ra=150.0, dec=2.0):
        from astropy.io import fits
        h = fits.Header()
        h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=ra, CRVAL2=dec, CRPIX1=data.shape[-1] / 2 + 0.5, CRPIX2=data.shape[-2] / 2 + 0.5,
                 CD1_1=-0.262 / 3600, CD1_2=0.0, CD2_1=0.0, CD2_2=0.262 / 3600, BANDS=bands, IMAGETYP=kind)
        return h

    def test_legacy_cutout_falls_back_to_the_north(self):
        from astropy.io import fits
        asked = []

        def fake(url, params=None, check=None, **kw):
            asked.append(params["layer"])
            nb = len(params["bands"])
            img = np.ones((nb, 64, 64), np.float32)
            iv = np.zeros_like(img) if params["layer"] == "ls-dr10" else np.full_like(img, 4.0)
            b = io.BytesIO()
            fits.HDUList([fits.PrimaryHDU(img, self.cube(img, "IMAGE", params["bands"])), fits.ImageHDU(iv, self.cube(iv, "INVVAR", params["bands"]))]).writeto(b)
            return b.getvalue()
        Q.fetch = fake
        c = I.legacy_cutout(150.0, 2.0, 64 * 0.262)
        self.assertEqual(asked, ["ls-dr10", "ls-dr9-north"])
        self.assertEqual(c["bands"], list("grz"))
        self.assertEqual(c["image"].shape, (3, 64, 64))
        self.assertEqual(c["no_data"], ["i"])
        np.testing.assert_allclose(c["xy"], (31.5, 31.5), atol=1e-6)

    def test_legacy_resampled_flux_model_and_variance_share_output_pixels(self):
        """SYNTHETIC uniform surface brightness returned in nmgy per native pixel."""
        from astropy.io import fits

        def fake(url, params=None, check=None, **kw):
            n = params["size"]
            model = params["layer"].endswith("-model")
            img = np.full((n, n), 2.0 if model else 3.0)
            hdr = self.cube(img, "MODEL" if model else "IMAGE", "r")
            hdr["CD1_1"], hdr["CD2_2"] = -float(params["pixscale"]) / 3600, float(params["pixscale"]) / 3600
            hdus = [fits.PrimaryHDU(img, hdr)]
            if not model:
                hdus.append(fits.ImageHDU(np.full_like(img, 4.0)))
            b = io.BytesIO()
            fits.HDUList(hdus).writeto(b)
            return b.getvalue()

        Q.fetch = fake
        for scale in (0.262, 0.524):
            c = I.legacy_cutout(150, 2, 8 * 0.262, "r", pixscale=scale, model=True)
            self.assertAlmostEqual(c["image"].sum(), 3.0 * 8 ** 2)
            self.assertAlmostEqual(c["model"].sum(), 2.0 * 8 ** 2)
            np.testing.assert_allclose(c["image"] * np.sqrt(c["ivar"]), 6.0)

    def test_legacy_missing_inverse_variance(self):
        from astropy.io import fits
        b = io.BytesIO()
        fits.PrimaryHDU(np.ones((8, 8))).writeto(b)
        Q.fetch = lambda *a, **k: b.getvalue()
        with self.assertRaisesRegex(Q.SourceDown, "inverse variance"):
            I.legacy_cutout(150, 2, 8 * 0.524, "r", pixscale=0.524)

    def test_coadd_psf_stamps_on_one_grid(self):
        """SYNTHETIC reply of the viewer in the north: g and r in the 0.454" pixels of BASS (31 x 31), z in 0.262" (63 x 63), all of
        1.4" FWHM.  All must come back 1.4" wide on 0.262" pixels, centred, unit sum, on one shape (fourier_kernel needs that)."""
        from astropy.io import fits
        from sncandler.morph import psf_fwhm
        b = io.BytesIO()
        fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(7.0 * moffat(h, 1.4 / px), fits.Header({"BAND": x}))
                                            for x, h, px in (("g", 15, 0.454), ("r", 15, 0.454), ("z", 31, 0.262))]).writeto(b)
        Q.fetch = lambda *a, **k: b.getvalue()
        P = I.legacy_psf(190.0, 60.0, bands="grz")
        for x in "grz":
            self.assertEqual(P[x].shape, (63, 63))
            self.assertAlmostEqual(P[x].sum(), 1.0, 9)
            self.assertEqual(np.unravel_index(P[x].argmax(), P[x].shape), (31, 31))
            self.assertAlmostEqual(psf_fwhm(P[x]) * 0.262, 1.4, delta=0.02)
        self.assertLess(np.abs(P["g"] - P["z"]).max() / P["z"].max(), 0.03)

    def test_ps1_units_and_masks(self):
        from astropy.io import fits
        img = np.full((40, 40), 100.0)
        mask = np.zeros((40, 40))
        mask[0, 0] = 4

        def fake(url, params=None, check=None, **kw):
            if url.endswith("ps1filenames.py"):
                return b"projcell subcell ra dec filter mjd type filename shortname badflag\n2381 33 150 2 r 0 stack a.fits a 0\n2381 33 150 2 r 0 stack.wt b.fits b 0\n2381 33 150 2 r 0 stack.mask c.fits c 0\n"
            h = self.cube(img, "x")
            h["EXPTIME"] = 200.0
            data = {"a.fits": img, "b.fits": np.full((40, 40), 25.0), "c.fits": mask}[params["red"]]
            b = io.BytesIO()
            fits.PrimaryHDU(data, h).writeto(b)
            return b.getvalue()
        Q.fetch = fake
        c = I.ps1_cutout(150.0, 2.0, 10.0, "r")
        self.assertAlmostEqual(c["image"][5, 5], 100.0 / 200.0 / 10.0)        # counts / EXPTIME / 10 = nanomaggies
        self.assertAlmostEqual(1 / c["ivar"][5, 5], 25.0 / (200.0 * 10.0) ** 2)
        self.assertEqual(c["ivar"][0, 0], 0.0)

    def test_ps1_never_pairs_a_stack_with_other_cells_masks(self):
        """SYNTHETIC overlapping PS1 cells, only the second has a full set."""
        from astropy.io import fits
        names = ("projcell subcell ra dec filter mjd type filename shortname badflag\n"
                 "1 1 150 2 r 0 stack a a 0\n"
                 "2 1 150 2 r 0 stack.wt c c 0\n"
                 "2 1 150 2 r 0 stack.mask d d 0\n")
        asked = []

        def fake(url, params=None, check=None, **kw):
            if url.endswith("ps1filenames.py"):
                return names.encode()
            key = params["red"]
            asked.append(key)
            data = np.full((8, 8), {"a": 2, "b": 100, "c": 4, "d": 0}[key])
            h = self.cube(data, "x")
            h["EXPTIME"] = 1.0
            out = io.BytesIO()
            fits.PrimaryHDU(data, h).writeto(out)
            return out.getvalue()

        Q.fetch = fake
        missing = I.ps1_cutout(150, 2, 2, "r")
        self.assertIsNone(missing["image"])
        self.assertTrue(missing["reason"])
        self.assertEqual(asked, [])
        names += "2 1 150 2 r 0 stack b b 0\n"
        c = I.ps1_cutout(150, 2, 2, "r")
        np.testing.assert_allclose(c["image"], 10.0)
        self.assertEqual(asked, ["b", "c", "d"])


if __name__ == "__main__":
    unittest.main()

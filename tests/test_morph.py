"""Offline tests of morph on SYNTHETIC images of known answer (no network: from_legacy is fed in-memory FITS).
Run: python -m pytest -q tests/test_morph.py"""
import io, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.special import gammainc, gammaincinv
from sncandler import morph as M, query as Q

PSF = M.moffat_psf(3.8, 3.5, half=20)            # SYNTHETIC: a Moffat sampled at pixel centres, used as the pixel PSF


def galaxy(re, n, q, th, flux=1000.0, shape=(61, 61), x0=30.3, y0=29.8):
    """SYNTHETIC image by the independent real-space renderer (not the fitter's Gaussian mixture)."""
    return M.render(shape, x0, y0, re, n, q, th, flux, PSF)


class Profile(unittest.TestCase):
    def test_mixture_half_light(self):
        for n in (0.7, 1.0, 2.5, 4.0):
            a, s = M.mog(n)
            frac = np.sum(a * (1 - np.exp(-0.5 / s ** 2)))         # light of a round mixture inside r = 1 (= R_e)
            self.assertAlmostEqual(frac, 0.5, 2)
            r = 0.5                                                  # and at r = R_e / 2 against the exact Sersic
            exact = gammainc(2 * n, gammaincinv(2 * n, 0.5) * r ** (1 / n))
            self.assertAlmostEqual(np.sum(a * (1 - np.exp(-0.5 * r * r / s ** 2))), exact, 2)

    def test_two_renderers_agree(self):
        img = galaxy(4.0, 1.5, 0.6, 0.7)
        b = M.Band(np.zeros(img.shape), np.ones(img.shape), PSF)
        m = 1000.0 * b.render(30.3, 29.8, 4.0, 1.5, 0.6, 0.7)
        self.assertLess(np.abs(m - img).max() / img.max(), 5e-3)

    def test_psf_width_tools(self):
        self.assertAlmostEqual(M.psf_fwhm(PSF), 3.8, delta=0.03)
        self.assertAlmostEqual(M.psf_fwhm(M.scale_psf(PSF, 1.05)) / M.psf_fwhm(PSF), 1.05, delta=0.01)

    def test_rice(self):
        self.assertEqual(float(M.rice_debias(0.05, 0.05)), 0.0)                 # below the median of pure noise
        self.assertAlmostEqual(float(M.rice_debias(0.6, 0.02)), 0.6, delta=0.002)
        from scipy.stats import rice
        e = float(M.rice_debias(0.15, 0.07))
        self.assertAlmostEqual(rice(e / 0.07, scale=0.07).median(), 0.15, delta=0.002)


class PixelScales(unittest.TestCase):
    def test_oversampled_psf_keeps_the_flux(self):
        """SYNTHETIC: a unit-flux galaxy sums to 1 over the image pixels, however fine the PSF grid is."""
        for k in (1, 3, 5):
            b = M.Band(np.zeros((61, 61)), np.ones((61, 61)), M.moffat_psf(3.8 * k, 3.5, half=20 * k), psf_oversample=k)
            self.assertAlmostEqual(b.render(30.3, 29.8, 2.0, 1.0, 0.8, 0.3).sum(), 1.0, delta=0.01)

    def test_optical_psf_at_the_native_sampling(self):
        """SYNTHETIC: a PSF without the detector pixel (psf_has_pixel=False) must be integrated over the pixel, also when it is not
        oversampled; reference: the independent real-space renderer."""
        P = M.moffat_psf(2.6, 3.5, half=20)
        # Independent integral at the brightest pixel (30, 30). Convolve an
        # exponential disc with the continuous unit-flux Moffat in polar
        # coordinates (110 Gauss-Legendre radii over [0,36], 160 azimuths).
        # Compare an 8x8 Gauss-Legendre pixel integral to a point sample.
        # At R_e=2 the exact penalty for missing this pixel is 2.578%.
        for re, integrated, point in [(2., .03273882, .03358268), (1., .05772080, .06009242)]:
            with self.subTest(re=re):
                args = (30.3, 29.8, re, 1.0, 1.0, 0.0)
                ref = M.render((61, 61), *args, 1.0, P, psf_has_pixel=False)
                self.assertAlmostEqual(ref.max() / integrated, 1., delta=.001)
                d = {h: np.abs(M.Band(ref, np.ones(ref.shape), P, psf_has_pixel=h).render(*args) - ref).max() / ref.max()
                     for h in (False, True)}
                self.assertLess(d[False], .001)
                self.assertAlmostEqual(d[True], point / integrated - 1., delta=.0002)


class Fit(unittest.TestCase):
    def test_unconverged_solution_does_not_publish_a_size(self):
        img = galaxy(4.0, 1.0, 0.6, 0.3)
        f = M.fit_sersic(img, np.full_like(img, 1e4), PSF, 30, 30, 0.262, re0=1.8, max_nfev=1)
        self.assertEqual(f["status"], "failed")
        self.assertFalse(f["resolved"])
        self.assertTrue(np.isnan(f["re_arcsec"]))
        self.assertTrue(any("max_nfev" in x for x in f["flags"]))

    def test_circularised_error_propagates_ellipticity_and_size_together(self):
        """Compare to finite differences of the actual log-radius transformation, including covariance."""
        img = galaxy(4.0, 1.0, 0.42, 0.3)
        iv = np.ones_like(img)
        fit = M.fit_sersic(img, iv, PSF, 30, 30, 0.262, n_fixed=1.0, psf_fwhm_err=0.0)
        b = M.Band(img, iv, PSF)
        s = M._measure([b], 30, 30, M.psf_fwhm(PSF), dict(n_fixed=1.0, e_prior="wall"), 400)

        def log_circ(p):
            _, _, re, _, q, _, _ = s["prob"].unpack(p)
            return np.log10(re * np.sqrt(q))

        p, step = s["p"], 1e-5
        g = np.array([(log_circ(p + h) - log_circ(p - h)) / (2 * step) for h in step * np.eye(len(p))])
        self.assertAlmostEqual(fit["re_circ_err_dex"], np.sqrt(g @ s["C"] @ g), places=8)
        self.assertAlmostEqual(fit["re_err_dex"], np.sqrt(s["C"][2, 2]) / np.log(10), places=8)

    def test_bad_inputs_cannot_silently_change_the_fit(self):
        img = galaxy(4.0, 1.0, 0.6, 0.3)
        iv = np.ones_like(img)
        args = dict(images=img, ivars=iv, psfs=PSF, x0=30, y0=30, pixscale=0.262)
        for kw in (dict(images=[img, img], bands=["r", "r"]), dict(ivars=iv[:1]), dict(masks=iv[:1] == 0),
                   dict(psfs=PSF[:-1]), dict(psfs=PSF * 0), dict(psf_oversample=1.5), dict(pixscale=-1), dict(noise="typo"),
                   dict(n_fixed=12), dict(n_range=(0.2, 5)), dict(upper_index=10.0), dict(sampling="typo")):
            with self.subTest(key=next(iter(kw))), self.assertRaises(ValueError):
                M.fit_sersic(**(args | kw))

    def test_noise_free_recovery(self):
        img = galaxy(5.0, 1.0, 0.5, 0.4)
        f = M.fit_sersic(img, np.full(img.shape, 1e4), PSF, 30, 30, 0.262, psf_fwhm_err=0.0)
        self.assertEqual(f["status"], "ok")
        self.assertAlmostEqual(np.log10(f["re_arcsec"] / (5.0 * 0.262)), 0.0, delta=0.005)
        self.assertAlmostEqual(f["q"], 0.5, delta=0.01)
        self.assertAlmostEqual(f["n"], 1.0, delta=0.05)
        self.assertAlmostEqual(f["re_circ_arcsec"], 5.0 * 0.262 * np.sqrt(0.5), delta=0.01)
        self.assertAlmostEqual(f["flux"]["b0"], 1000.0, delta=10.0)

    def test_galaxy_larger_than_the_image_gives_no_number(self):
        img = galaxy(20.0, 1.0, 1.0, 0.0, 1e5)                                    # R_e 20 pixels in a 61-pixel image
        f = M.fit_sersic(img, np.full(img.shape, 1.0), PSF, 30, 30, 0.262)
        self.assertEqual(f["status"], "failed")
        self.assertTrue(np.isnan(f["re_arcsec"]) and any("image too small" in x for x in f["flags"]))

    def test_empty_sky_is_no_source(self):
        img = np.random.default_rng(5).normal(0, 1.0, (61, 61))                   # SYNTHETIC noise only
        f = M.fit_sersic(img, np.ones(img.shape), PSF, 30, 30, 0.262)
        self.assertEqual(f["status"], "failed")
        self.assertTrue(any("no source" in x for x in f["flags"]))

    def test_two_bands_share_one_shape(self):
        a, b = galaxy(4.0, 1.0, 0.7, 1.0, 1000.0), galaxy(4.0, 1.0, 0.7, 1.0, 300.0)
        iv = np.full(a.shape, 1e4)
        f = M.fit_sersic({"r": a, "z": b}, {"r": iv, "z": iv}, PSF, 30, 30, 0.262, psf_fwhm_err=0.0)
        self.assertAlmostEqual(f["flux"]["z"] / f["flux"]["r"], 0.3, delta=0.003)
        self.assertAlmostEqual(np.log10(f["re_arcsec"] / (4.0 * 0.262)), 0.0, delta=0.005)

    def test_bands_are_paired_by_name(self):
        """SYNTHETIC two-band galaxy with different PSFs: dicts in another order, one mask or one ivar for both, wrong counts."""
        P2 = M.moffat_psf(5.0, 3.5, half=20)
        ims = {"g": galaxy(3.0, 1.0, 0.7, 1.0, 1000.0), "r": M.render((61, 61), 30.3, 29.8, 3.0, 1.0, 0.7, 1.0, 2000.0, P2)}
        iv, bad = np.full((61, 61), 1e4), np.zeros((61, 61), bool)
        bad[5:9, 5:9] = True
        f = M.fit_sersic(ims, {"r": iv, "g": iv}, {"r": P2, "g": PSF}, 30, 30, 0.262, masks=bad, psf_fwhm_err=0.0)
        self.assertAlmostEqual(np.log10(f["re_arcsec"] / (3.0 * 0.262)), 0.0, delta=0.005)
        self.assertAlmostEqual(f["flux"]["g"], 1000.0, delta=10)
        self.assertAlmostEqual(f["flux"]["r"], 2000.0, delta=20)
        g = M.fit_sersic(list(ims.values()), iv, {"r": P2, "g": PSF}, 30, 30, 0.262, bands=["g", "r"], psf_fwhm_err=0.0)     # one ivar for both
        self.assertEqual(set(g["flux"]), {"g", "r"})
        self.assertAlmostEqual(g["flux"]["r"], f["flux"]["r"], delta=1)
        for kw in (dict(psfs={"g": PSF}), dict(psfs=[PSF] * 3), dict(ivars=[iv] * 3), dict(images=list(ims.values()), psfs={"g": PSF, "r": P2})):
            with self.assertRaises(ValueError):
                M.fit_sersic(**(dict(images=ims, ivars=iv, psfs=PSF, x0=30, y0=30, pixscale=0.262) | kw))

    def test_flux_error_holds_the_free_shape(self):
        """SYNTHETIC, 16 draws of an n = 4 galaxy at S/N 100: the total flux scatters 6 times more than its error at fixed shape."""
        rng, img = np.random.default_rng(8), galaxy(3.0, 4.0, 0.7, 0.5, shape=(51, 51), x0=25.2, y0=24.9)
        sig = np.sqrt((img ** 2).sum()) / 100
        F = [M.fit_sersic(img + rng.normal(0, sig, img.shape), np.full(img.shape, sig ** -2), PSF, 25, 25, 0.262, psf_fwhm_err=0.0) for _ in range(16)]
        f, e, e0 = (np.array([x[k]["b0"] for x in F]) for k in ("flux", "flux_err", "flux_err_fixed_shape"))
        self.assertGreater(np.std((f - 1000) / e0), 3.0)
        self.assertTrue(0.6 < np.std((f - 1000) / e) < 1.5, np.std((f - 1000) / e))

    def test_point_source_is_an_upper_limit(self):
        rng = np.random.default_rng(1)
        img = galaxy(0.05, 1.0, 1.0, 0.0, 200.0) + rng.normal(0, 0.5, (61, 61))
        f = M.fit_sersic(img, np.full(img.shape, 4.0), PSF, 30, 30, 0.262)
        self.assertEqual(f["status"], "unresolved")
        self.assertTrue(np.isnan(f["re_arcsec"]))
        self.assertTrue(0.05 * 0.262 < f["re_upper_arcsec"] < 3.8 * 0.262)

    def test_a_bright_star_is_not_resolved(self):
        """SYNTHETIC stars at S/N 500: a PSF wider by the quoted error fits them worse than the nominal PSF, which is no extent.  A
        small galaxy of the same S/N stays resolved."""
        rng = np.random.default_rng(6)
        for re, status in ((0.01, "unresolved"), (1.5, "ok")):
            img = M.render((51, 51), 25.2, 24.9, re, 1.0, 1.0, 0.0, 1000.0, PSF)
            s = np.sqrt((img ** 2).sum()) / 500
            f = M.fit_sersic(img + rng.normal(0, s, img.shape), np.full(img.shape, s ** -2), PSF, 25, 25, 0.262, psf_fwhm_err=0.05)
            self.assertEqual(f["status"], status)
            self.assertTrue(np.isnan(f["re_arcsec"]) and f["re_upper_arcsec"] < 0.4 if re < 1 else abs(f["re_arcsec"] / 0.262 / re - 1) < 0.1)

    def test_marginal_extent_gives_a_limit_not_a_number(self):
        rng = np.random.default_rng(3)
        img = galaxy(1.0, 1.0, 1.0, 0.0, 300.0) + rng.normal(0, 1.0, (61, 61))     # R_e = 0.26 FWHM, extent seen at dchi2 ~16
        f = M.fit_sersic(img, np.ones(img.shape), PSF, 30, 30, 0.262)
        self.assertEqual(f["status"], "marginal")
        self.assertTrue(np.isnan(f["re_arcsec"]) and np.isfinite(f["re_marginal_arcsec"]))
        self.assertTrue(0.262 < f["re_upper_arcsec"] < 0.6)

    def test_star_width(self):
        star = M.scale_psf(PSF, 1.06)
        img = 500 * star / star.sum() + np.random.default_rng(4).normal(0, 0.3, star.shape)
        s, e = M.psf_scale_from_stars(img, np.full(img.shape, 1 / 0.09), PSF, [(20, 20)], return_err=True)
        self.assertAlmostEqual(float(s[0]), 1.06, delta=0.015)
        self.assertLess(float(e[0]), 0.02)

    def test_psf_error_enters_the_size_error(self):
        img = galaxy(1.5, 1.0, 1.0, 0.0)
        iv = np.full(img.shape, 1e2)
        f0 = M.fit_sersic(img, iv, PSF, 30, 30, 0.262, psf_fwhm_err=0.0)
        f2 = M.fit_sersic(img, iv, PSF, 30, 30, 0.262, psf_fwhm_err=0.02)
        self.assertLess(f2["psf_slope"], -0.5)                    # a wider PSF leaves a smaller galaxy
        self.assertGreater(f2["re_err_dex"], f0["re_err_dex"])

    def test_calibration_runs(self):
        rng = np.random.default_rng(2)
        img = galaxy(2.0, 1.0, 1.0, 0.0, 300.0) + rng.normal(0, 1.0, (61, 61))
        f = M.fit_sersic(img, np.ones(img.shape), PSF, 30, 30, 0.262, calibrate=True, n_sim=6)
        self.assertEqual(f["status"], "calibrated")
        self.assertTrue(np.isfinite(f["re_err_dex"]) and abs(f["cal_dex"]) < 0.1)

    def test_degrade(self):
        fine = M.render((201, 201), 100.0, 100.0, 12.0, 1.0, 0.7, 0.3, 1.0)          # SYNTHETIC sharp image, 0.05"/pixel
        d = M.degrade(fine, 1e-12, np.ones((1, 1)), 1.0, 0.05, 0.25, 100.0, 100.0, sigma_out=1e-4)
        self.assertAlmostEqual(d["image"].sum(), 1.0, delta=0.01)
        self.assertAlmostEqual(M.psf_fwhm(d["psf"]) * 0.25, 1.0, delta=0.03)
        f = M.fit_sersic(d["image"], d["ivar"], d["psf"], d["x0"], d["y0"], 0.25, psf_fwhm_err=0.0)
        self.assertAlmostEqual(np.log10(f["re_arcsec"] / 0.6), 0.0, delta=0.02)


def star_field(fwhm=4.2, beta=3.0, n=4, seed=6, noise=0.05):
    """SYNTHETIC: n stars of one Moffat PSF in a 201 x 201 image; (image, ivar, positions, PSF stamp)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:201, :201].astype(float)
    pos = [(40.3, 50.7), (150.1, 44.6), (60.8, 160.2), (155.5, 148.9)][:n]
    img = sum(f * M._moffat(xx, yy, x, y, fwhm, beta, 0.03, -0.02) for f, (x, y) in zip((3000.0, 900.0, 1500.0, 700.0), pos))
    return img + rng.normal(0, noise, img.shape), np.full(img.shape, 1 / noise ** 2), pos


class Stars(unittest.TestCase):
    def test_psf_masks_bad_wings_and_drops_stars_with_bad_cores(self):
        img, iv, pos = star_field()
        img[35, 40], iv[35, 40] = np.nan, 0.0      # wing of the first star
        iv[45, 150] = np.nan                        # core of the second
        p = M.star_psf(img, iv, pos)
        self.assertEqual(p["n_stars"], 3)
        self.assertAlmostEqual(p["fwhm_pix"], 4.2, delta=0.03)
        self.assertIsNone(M.star_psf(np.zeros_like(img), iv, pos))

    def test_segment_mask_keeps_grow_zero_local_and_ignores_nonfinite_pixels(self):
        image = np.zeros((41, 41))
        image[20, 10] = image[20, 30] = 100
        iv = np.ones_like(image)
        other, target = M.segment_mask([image], [iv], 10, 20, grow=0)
        self.assertTrue(target[20, 10] and other[20, 30] and not other[0, 0])
        image[0, 0] = np.nan
        np.testing.assert_array_equal(M.segment_mask([image], [iv], 10, 20, grow=0), (other, target))
        # With an undetected target, the neighbour must still be dilated.
        grown, dark = M.segment_mask([image], [iv], 20, 0, grow=2)
        self.assertFalse(dark.any())
        self.assertGreater(grown.sum(), other.sum() + target.sum())

    def test_an_undersampled_psf_is_flagged(self):
        """SYNTHETIC PSF of 1.2 pixels FWHM: a stamp on the image's own pixels cannot be shifted, a finer one can."""
        rng = np.random.default_rng(3)
        fine = M.moffat_psf(1.2 * 5, 3.0, half=62)
        native = fine.reshape(25, 5, 25, 5).sum(axis=(1, 3))
        img = M.Band(np.zeros((41, 41)), np.ones((41, 41)), fine, psf_oversample=5, psf_has_pixel=False).render(20.3, 19.8, 3.0, 1.0, 0.7, 0.4)
        noise = float(np.sqrt((img ** 2).sum()) / 200)
        img = img + rng.normal(0, noise, img.shape)
        iv = np.full(img.shape, noise ** -2)
        good = M.fit_sersic(img, iv, fine, 20, 20, 0.11, psf_oversample=5, psf_has_pixel=False, psf_fwhm_err=0.0)
        self.assertFalse(any("undersampled" in f for f in good["flags"]))
        self.assertLess(abs(np.log10(good["re_arcsec"] / 0.33)), 0.03)
        self.assertTrue(any("undersampled" in f for f in M.fit_sersic(img, iv, native, 20, 20, 0.11)["flags"]))

    def test_flux_error_holds_the_measured_correlated_noise(self):
        """SYNTHETIC: white noise blurred by 0.7 pixels, unit variance per pixel.  The ivar alone gives half the error of the flux."""
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(12)
        noise = gaussian_filter(rng.normal(0, 1, (81, 81)), 0.7)
        psf = M.moffat_psf(4.0, 3.0, half=16)
        img = 900.0 * M.Band(np.zeros((81, 81)), np.ones((81, 81)), psf).render(40.2, 39.7, 3.0, 1.0, 0.7, 0.4) + noise / noise.std()
        kw = dict(psf_fwhm_err=0.0, n_fixed=1.0)
        white = M.fit_sersic(img, np.ones_like(img), psf, 40, 40, 0.2, **kw)["flux_err"]["b0"]
        real = M.fit_sersic(img, np.ones_like(img), psf, 40, 40, 0.2, calibrate=True, noise="measured", n_sim=16, **kw)["flux_err"]["b0"]
        self.assertTrue(1.5 < real / white < 3.3, real / white)

    def test_a_band_without_data_has_no_flux(self):
        """SYNTHETIC: a zero flux without an error would read as a measured dropout."""
        psf = M.moffat_psf(4.0, 3.0, half=12)
        img = 1000.0 * M.Band(np.zeros((51, 51)), np.ones((51, 51)), psf).render(25.2, 24.7, 3.0, 1.0, 0.7, 0.4)
        img = img + np.random.default_rng(8).normal(0, 1, img.shape)
        kw = dict(psf_fwhm_err=0.0, n_fixed=1.0, calibrate=True, n_sim=4, noise="measured")
        f = M.fit_sersic(dict(r=img, y=np.full_like(img, np.nan)), np.ones_like(img), psf, 25, 25, 0.2, **kw)
        self.assertTrue(np.isnan(f["flux"]["y"]) and np.isnan(f["sky"]["y"]) and np.isnan(f["flux_err"]["y"]))
        self.assertTrue(np.isfinite([f["flux"]["r"], f["flux_err"]["r"], f["re_arcsec"], f["re_err_dex"]]).all())
        self.assertIn("no data in y", f["flags"])

    def test_a_masked_array_is_the_same_as_missing_pixels(self):
        psf = M.moffat_psf(4.0, 3.0, half=12)
        img = 1000.0 * M.Band(np.zeros((51, 51)), np.ones((51, 51)), psf).render(25.2, 24.7, 3.0, 1.0, 0.7, 0.4)
        img = img + np.random.default_rng(8).normal(0, 1, img.shape)
        bad = np.zeros(img.shape, bool)
        bad[24:27, 29:33] = True
        a, b = (M.fit_sersic(x, np.ones_like(img), psf, 25, 25, 0.2, psf_fwhm_err=0.0)
                for x in (np.ma.array(np.where(bad, 1e4, img), mask=bad), np.where(bad, np.nan, img)))
        self.assertEqual((a["status"], a["re_arcsec"], a["flux"]), (b["status"], b["re_arcsec"], b["flux"]))
        self.assertLess(abs(a["flux"]["b0"] - 1000.0), 5 * a["flux_err"]["b0"])

    def test_segment_mask_leaves_noise_peaks_in_the_sky(self):
        """SYNTHETIC blank fields, white and with correlated pixels (ivar right per pixel).  Masking the highest noise peaks took
        12-40 % of the field and left a sky that was too low by up to 0.1 of the pixel noise."""
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(5)
        yy, xx = np.mgrid[:201, :201]
        for width in (0.0, 0.7):
            noise = rng.normal(0, 1, (201, 201))
            if width:
                noise = gaussian_filter(noise, width)
                noise /= noise.std()
            noise -= noise.mean()
            other, _ = M.segment_mask([noise], [np.ones_like(noise)], 100, 100)
            self.assertLess(other.mean(), 0.01)
            self.assertLess(abs(noise[~other].mean()), 0.01)
            # A neighbour of S/N 25 is masked out to where it fades into the noise, not only at its peak.
            star = 4.0 * np.exp(-0.5 * ((xx - 150) ** 2 + (yy - 60) ** 2) / 1.8 ** 2)
            other, _ = M.segment_mask([noise + star], [np.ones_like(noise)], 100, 100)
            self.assertTrue(other[60, 150] and other[60, 154] and other[56, 150])
            self.assertLess(star[~other].max(), 0.25)

    def test_star_psf_recovers_the_psf(self):
        img, iv, pos = star_field()
        p = M.star_psf(img, iv, pos)
        self.assertEqual(p["n_stars"], 4)
        self.assertAlmostEqual(p["fwhm_pix"], 4.2, delta=0.03)
        self.assertAlmostEqual(p["beta"], 3.0, delta=0.1)
        self.assertAlmostEqual(p["shear"][0], 0.03, delta=0.005)
        self.assertAlmostEqual(p["psf"].sum(), 1.0, 9)
        self.assertLess(p["width_sd"], 0.01)

    def test_too_few_stars(self):
        img, iv, pos = star_field()
        self.assertIsNone(M.star_psf(img, iv, pos[:1]))
        self.assertIsNone(M.star_psf(img, iv, [(3.0, 3.0), (199.0, 100.0)]))      # at the edge

    def test_a_galaxy_among_the_stars_is_dropped(self):
        img, iv, pos = star_field(n=3)
        yy, xx = np.mgrid[:201, :201].astype(float)
        img = img + 2000.0 * M._moffat(xx, yy, 155.5, 148.9, 5.6, 3.0, 0.0, 0.0)          # SYNTHETIC: a third wider
        p = M.star_psf(img, iv, pos + [(155.5, 148.9)])
        self.assertEqual((p["n_stars"], p["n_dropped"]), (3, 1))
        self.assertAlmostEqual(p["fwhm_pix"], 4.2, delta=0.03)
        self.assertIsNone(M.star_psf(img, iv, [pos[0], (155.5, 148.9)]))                  # two that disagree decide nothing

    def test_star_selection(self):
        import pandas as pd
        from astropy.wcs import WCS
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [150.0, 2.0], [101, 101], [-0.262 / 3600, 0.262 / 3600]
        px = [(50, 50), (150, 50), (150, 58), (50, 150), (100, 150), (5, 100)]      # 2 and 3 are 2" apart; the last is at the edge
        sky = [w.pixel_to_world_values(*q) for q in px]
        cat = pd.DataFrame(dict(type=["PSF", "PSF", "PSF", "EXP", "PSF", "PSF"], ra=[float(a[0]) for a in sky], dec=[float(a[1]) for a in sky],
                                flux_r=[50.0, 50.0, 30.0, 50.0, 0.5, 50.0], flux_ivar_r=1e4))
        xy = M.psf_stars(cat, w, (201, 201), "r")
        self.assertEqual([(round(x), round(y)) for x, y in xy], [(50, 50)])
        self.assertEqual(M.psf_stars(cat.drop(columns="flux_r"), w, (201, 201), "r"), [])


class Legacy(unittest.TestCase):
    """from_legacy plumbing only: query.fetch returns in-memory SYNTHETIC FITS (cutout, PSF) and a catalogue."""

    def setUp(self):
        self.keep_fetch, self.keep_ls = Q.fetch, Q.legacy_surveys

    def tearDown(self):
        Q.fetch, Q.legacy_surveys = self.keep_fetch, self.keep_ls

    def test_from_legacy(self):
        import pandas as pd
        from astropy.io import fits
        rng = np.random.default_rng(3)
        img = np.stack([galaxy(3.0, 1.0, 0.6, 0.5, f, shape=(115, 115), x0=57.0, y0=57.0) for f in (100.0, 200.0, 300.0)])
        star = M.render((115, 115), 75.0, 63.0, 0.05, 1.0, 1.0, 0.0, 500.0, PSF)       # a bright neighbour 19 pixels away
        img = img + star + rng.normal(0, 0.05, img.shape)

        def hdr():
            h = fits.Header()
            h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=2.0, CRPIX1=58.0, CRPIX2=58.0,
                     CD1_1=-0.262 / 3600, CD1_2=0.0, CD2_1=0.0, CD2_2=0.262 / 3600, BANDS="grz")
            return h

        def fake(url, params=None, check=None, **kw):
            b = io.BytesIO()
            if "coadd-psf" in url:
                fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(PSF, fits.Header({"BAND": x})) for x in "grz"]).writeto(b)
            else:
                fits.HDUList([fits.PrimaryHDU(img.astype(np.float32), hdr()), fits.ImageHDU(np.full(img.shape, 400.0, np.float32), hdr())]).writeto(b)
            return b.getvalue()
        Q.fetch = fake
        ra_n, dec_n = 150.0 - 18.0 * 0.262 / 3600 / np.cos(np.radians(2.0)), 2.0 + 6.0 * 0.262 / 3600
        cat = pd.DataFrame(dict(type=["EXP", "PSF"], shape_r=[2.0, 0.0], sersic=[1.0, 0.0], shape_e1=[0.1, 0.0], shape_e2=[0.0, 0.0], sep=[0.1, 5.0],
                                ra=[150.0, ra_n], dec=[2.0, dec_n], ref_cat=["", ""], gaia_phot_g_mean_mag=[np.nan, np.nan]))
        Q.legacy_surveys = lambda *a, **k: cat
        f = M.from_legacy(150.0, 2.0, bands="grz", size_arcsec=30.0, catalogue=cat, psf_fwhm_err=0.0)
        self.assertEqual(f["bands_used"], "grz")
        self.assertTrue(f["psf_source"].startswith("viewer"))                     # no usable star in this catalogue
        self.assertAlmostEqual(np.log10(f["re_arcsec"] / (3.0 * 0.262)), 0.0, delta=0.02)
        self.assertAlmostEqual(f["flux"]["z"] / f["flux"]["g"], 3.0, delta=0.05)
        self.assertEqual(f["tractor_type"], "EXP")
        self.assertGreater(f["masked_frac"], 0.005)                               # the neighbour is masked
        self.assertEqual(f["re_sys_dex"], 0.05)                                   # R_e = 0.8 FWHM: the COSMOS floor
        self.assertTrue(0 <= f["pa_deg"] < 180)


    def test_only_bands_without_stars_take_the_viewer_psf(self):
        """SYNTHETIC griz cutout: i holds no data and z no two stars.  g and r keep the PSF of their stars, z alone takes the viewer's;
        without z in the fit the empty i band changes nothing."""
        from sncandler import imphot
        keep, asked = (imphot.legacy_cutout, imphot.legacy_psf, M.psf_from_stars), []
        img = np.stack([galaxy(3.0, 1.0, 0.6, 0.5, f, shape=(55, 55), x0=27.0, y0=27.0) for f in (100.0, 200.0, 0.0, 300.0)])
        iv = np.full(img.shape, 400.0)
        iv[2] = 0.0
        img = img + np.random.default_rng(9).normal(0, 0.05, img.shape)
        imphot.legacy_cutout = lambda *a, **k: dict(image=img, ivar=iv, bands=list("griz"), wcs=None, pixscale=0.262, layer="ls-dr10", xy=(27.0, 27.0))
        imphot.legacy_psf = lambda ra, dec, layer, bands, **k: asked.append(bands) or {b: PSF for b in bands}
        M.psf_from_stars = lambda ra, dec, bands, **k: ({b: PSF for b in bands if b in "gr"}, {b: dict(width_sd=0.03) for b in bands if b in "gr"})
        try:
            f = M.from_legacy(150.0, 2.0, size_arcsec=14.0, catalogue=[], mask_neighbours=False)
            self.assertEqual((f["psf_source"], f["bands_used"], asked, f["psf_fwhm_err"]), ("stars (viewer: z)", "grz", ["z"], 0.1))
            f = M.from_legacy(150.0, 2.0, size_arcsec=14.0, catalogue=[], mask_neighbours=False, fit_bands="gri")
            self.assertEqual((f["psf_source"], f["bands_used"], asked, f["psf_fwhm_err"]), ("stars", "gr", ["z"], 0.03))
            import pandas as pd
            for size_r, n in ((1.2, 0), (1.9, 1)):                               # a stamp of 1.0" against the Tractor's PSF size
                cat = pd.DataFrame(dict(type=["EXP"], ra=[150.0], dec=[2.0], shape_r=[0.8], shape_e1=[0.0], shape_e2=[0.0], sersic=[1.0], sep=[0.1], psfsize_r=[size_r]))
                f = M.from_legacy(150.0, 2.0, size_arcsec=14.0, catalogue=cat, mask_neighbours=False, psf="viewer")
                self.assertEqual(sum("wrong pixel scale" in x for x in f["flags"]), n)
        finally:
            imphot.legacy_cutout, imphot.legacy_psf, M.psf_from_stars = keep


class SharedParts(unittest.TestCase):
    def test_bands_and_steps_share_profile_and_phase(self):
        from unittest import mock
        P = M.moffat_psf(3.0, half=10)
        im = np.random.default_rng(2).normal(0, 1, (41, 41)) + 1
        bands = [M.Band(im, np.ones_like(im), P), M.Band(2 * im, np.ones_like(im), P), M.Band(im[:31, :31], np.ones((31, 31)), P)]
        prob = M._Problem(bands)
        p = prob.pack(20.0, 20.0, 4.0, 2.0, 0.7, 0.3)
        with mock.patch.object(M.Band, "profile_ft", autospec=True, side_effect=M.Band.profile_ft) as profile, \
                mock.patch.object(M.Band, "phase", autospec=True, side_effect=M.Band.phase) as phase:
            for _ in range(3):                                                # three Jacobians
                p = p + 0.01
                got = [prob.linear(p + d)[0] for d in [np.zeros(6), *np.eye(6) * 1e-3]]
        self.assertEqual((profile.call_count, phase.call_count), (3 * 5 * 2, 3 * 3 * 2))          # two grids, three bands
        for d, r in zip([np.zeros(6), *np.eye(6) * 1e-3], got):
            np.testing.assert_array_equal(r, M._Problem(bands).linear(p + d)[0])
        self.assertLessEqual(len(prob._kept), 16)


if __name__ == "__main__":
    unittest.main()

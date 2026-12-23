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
            pu.append((f["amp"][0] - F) / np.sqrt(f["cov"][0, 0]))
        r, pu = np.array(r), np.array(pu)
        self.assertLess(abs(r.mean() - 1), 3 * r.std() / np.sqrt(len(r)) + 0.002)
        self.assertTrue(0.9 < pu.std() < 1.1, pu.std())
        f0 = Z.fit_psf(d, P, (x, y), sigma=sig, gain=g, poisson=False)       # the original form omits the source's noise
        self.assertLess(f0["cov"][0, 0], f["cov"][0, 0])

    def test_joint_fit_with_neighbour(self):
        rng, P = np.random.default_rng(2), stamp(1.3)
        d = 3000 * gpix((41, 41), 20.2, 20.1, 1.3) + 9000 * gpix((41, 41), 23.4, 20.6, 1.3) + rng.normal(0, 3, (41, 41))
        j = Z.fit_psf(d, P, (20.2, 20.1), [(23.4, 20.6)], sigma=3.0)
        s = Z.fit_psf(d, P, (20.2, 20.1), sigma=3.0)
        self.assertLess(abs(j["amp"][0] - 3000), 4 * np.sqrt(j["cov"][0, 0]))
        self.assertLess(abs(j["amp"][1] - 9000), 4 * np.sqrt(j["cov"][1, 1]))
        self.assertGreater(s["amp"][0] / 3000, 1.2)                         # a single fit takes the neighbour's light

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
        t2 = Z.light_curve(RA0, DEC0, (58480, 58600), max_epochs=10, n_baseline=4, max_files=1000, verbose=False)
        self.assertEqual((~t2.is_baseline).sum(), 10)
        self.assertEqual(t2.is_baseline.sum(), 8)
        for fc, x in t2[t2.is_baseline].groupby("filtercode"):                # nearest: two before, two after the window
            e = self.E[self.E.filtercode == fc]
            want = sorted(e[e.mjd < 58480].mjd.nlargest(2)) + sorted(e[e.mjd > 58600].mjd.nsmallest(2))
            self.assertEqual(sorted(x.mjd), want)
        t3 = Z.light_curve(RA0, DEC0, (58480, 58600), n_baseline=4, pick="spread", max_files=1000, verbose=False)
        self.assertGreater(t3[t3.is_baseline].mjd.max() - t3[t3.is_baseline].mjd.min(), 400)


if __name__ == "__main__":
    unittest.main()

"""Offline tests of snspec on SYNTHETIC spectra with known answers.  Run: python -m unittest tests/test_snspec.py"""
import sys, tempfile, unittest, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sncandler import snspec as S

warnings.simplefilter("ignore")
C = 299792.458


def broad(v=11000.0, depth=0.4, sigma_kms=3000.0, snr=40.0, res=600.0, z=0.03, seed=0, lam0=6355.0, lo=5300.0, hi=7000.0,
          win=((5800, 6150), (6200, 6600)), bumps=0.15):
    """SYNTHETIC: unit continuum with two broad emission bumps (the pseudo-continuum peaks) and one Gaussian absorption at
    lam0 Doppler-shifted by v; convolved, sampled at res / 2.5, white noise 1 / snr.  Returns (lam_obs, flux, true pEW,
    true minimum velocity), the truths from the noiseless curve by the definition (straight line between the maxima inside
    the endpoint windows; pEW = int 1 - F / C; v at the minimum of F / C)."""
    rng = np.random.default_rng(seed)
    pix = res / 2.5
    lam = lo * np.exp(np.arange(int(np.log(hi / lo) / (pix / C))) * pix / C)
    fine = np.linspace(lo, hi, 40000)
    lc = S._lam(v, lam0)
    sc = np.hypot(sigma_kms, res / 2.3548) / sigma_kms
    model = lambda x: (1 + bumps * (np.exp(-0.5 * ((x - lc + 3.2 * sigma_kms / C * lc) / 60) ** 2) + np.exp(-0.5 * ((x - lam0 - 40) / 80) ** 2))
                       - depth / sc * np.exp(-0.5 * ((x - lc) / (sigma_kms * sc / C * lc)) ** 2))
    ft = model(fine)
    if fine[0] > win[0][0] or fine[-1] < win[1][1]:
        return lam * (1 + z), model(lam) + rng.normal(0, 1 / snr, lam.size), np.nan, np.nan
    ib = np.flatnonzero((fine >= win[0][0]) & (fine <= win[0][1]))
    ir = np.flatnonzero((fine >= win[1][0]) & (fine <= win[1][1]))
    ib, ir = ib[np.argmax(ft[ib])], ir[np.argmax(ft[ir])]
    cont = ft[ib] + (ft[ir] - ft[ib]) * (fine - fine[ib]) / (fine[ir] - fine[ib])
    seg = slice(ib, ir + 1)
    pew = np.trapezoid(1 - ft[seg] / cont[seg], fine[seg])
    vmin = S._v(fine[seg][np.argmin(ft[seg] / cont[seg])], lam0)
    return lam * (1 + z), model(lam) + rng.normal(0, 1 / snr, lam.size), pew, vmin


def narrow(ew=1.0, R=1500.0, snr=30.0, z=0.03, seed=0, pix=1.0):
    """SYNTHETIC: flat continuum with a Na I D doublet (D2 : D1 = 1.4 : 1 in EW) of total rest EW `ew`, resolution R."""
    rng = np.random.default_rng(seed)
    lam = np.arange(5700.0, 6100.0, pix / (1 + z))
    s = 5892.94 / R / 2.3548
    f = np.ones_like(lam)
    for l0, frac in ((5889.95, 1.4 / 2.4), (5895.92, 1 / 2.4)):
        f -= ew * frac / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((lam - l0) / s) ** 2)
    return lam * (1 + z), f + rng.normal(0, 1 / snr, lam.size)


class BroadLines(unittest.TestCase):
    def test_velocity_and_pew_recovery_and_coverage(self):
        v, e, p, pe = [], [], [], []
        for k in range(24):
            lam, f, pew_true, v_true = broad(seed=k)
            m = S.measure_line(lam, f, None, 0.03, "Si6355", res_kms=600.0, n_mc=60, seed=k, doublet=False)
            self.assertEqual(m["reason"], "")
            v.append(m["v"]); e.append(m["v_err"]); p.append(m["pew"]); pe.append(m["pew_err"])
        v, e, p, pe = map(np.array, (v, e, p, pe))
        self.assertLess(abs(np.median(v) - v_true), 60.0)                        # bias
        self.assertLess(abs(np.median(p) - pew_true), 3.0)
        self.assertTrue(0.45 <= np.mean(np.abs(v - v_true) < e) <= 0.95)        # 1-sigma coverage of the truth
        self.assertTrue(0.5 <= np.std(p) / np.median(pe) <= 2.0)                # quoted pEW error vs the realised scatter

    def test_other_line_windows(self):
        lam, f, pew_true, v_true = broad(v=10000.0, lam0=5971.85, depth=0.2, sigma_kms=2000.0, lo=5300.0, hi=6600.0, win=((5500, 5700), (5800, 6000)))
        m = S.measure_line(lam, f, None, 0.03, "Si5972", res_kms=600.0, n_mc=40)
        self.assertLess(abs(m["v"] - v_true), 250.0)
        self.assertLess(abs(m["pew"] - pew_true), 0.25 * pew_true)

    def test_flat_continuum_bias_is_a_known_limit(self):
        """On a featureless continuum the maxima ride on the noise: pEW reads high by ~ noise x span (documented limit)."""
        lam, f, pew_true, _ = broad(bumps=0.0, snr=40.0, seed=2)
        self.assertGreater(S.measure_line(lam, f, None, 0.03, "Si6355", res_kms=600.0, n_mc=20)["pew"] - pew_true, 0.0)

    def test_null_spectrum_has_no_velocity(self):
        lam, f, _, _ = broad(depth=0.0, bumps=0.0, seed=3)
        m = S.measure_line(lam, f, None, 0.03, "Si6355", res_kms=600.0, n_mc=40)
        self.assertTrue(np.isnan(m["v"]))
        self.assertIn(m["reason"], ("no_feature", "min_at_edge"))
        self.assertLess(abs(m["pew"]), 3 * m["pew_err"] + 2.0)
        self.assertGreater(m["pew_ul"], 0)

    def test_low_snr_is_flagged_or_wide(self):
        lam, f, _, _ = broad(snr=5.0, seed=5)
        m = S.measure_line(lam, f, None, 0.03, "Si6355", res_kms=600.0, n_mc=60)
        self.assertTrue(m["reason"] != "" or m["v_err"] > 150 or "mc_unstable" in m["flags"])

    def test_no_coverage_reason(self):
        lam, f, _, _ = broad(lo=6300.0, hi=7000.0)
        m = S.measure_line(lam, f, None, 0.03, "Si6355")
        self.assertEqual(m["reason"], "no_coverage")
        self.assertTrue(np.isnan(m["pew"]))

    def test_vacuum_medium_shifts_velocity(self):
        lam, f, _, _ = broad(seed=1)
        a = S.measure_line(S.air_to_vac(lam), f, None, 0.03, "Si6355", medium="vacuum", n_mc=20, doublet=False)
        b = S.measure_line(lam, f, None, 0.03, "Si6355", medium="air", n_mc=20, doublet=False)
        self.assertLess(abs(a["v"] - b["v"]), 5.0)

    def test_phase_correction(self):
        v0, e0, _ = S.phase_correct(11000.0, 100.0, 4.0, "Si6355", "v")
        self.assertAlmostEqual(v0, 11000.0 * np.exp(0.00559 * 4.0), 6)
        self.assertGreater(e0, 100.0)
        self.assertTrue(np.isnan(S.phase_correct(11000.0, 100.0, 9.0, "Si6355", "v")[0]))


class NarrowLines(unittest.TestCase):
    def test_injection_recovery_and_error(self):
        ew, er = [], []
        for k in range(30):
            lam, f = narrow(ew=1.0, seed=k)
            m = S.narrow_line(lam, f, None, 0.03, res_kms=C / 1500, n_mc=100, seed=k)
            ew.append(m["ew"]); er.append(m["ew_err"])
        ew, er = np.array(ew), np.array(er)
        self.assertLess(abs(np.median(ew) - 1.0), 0.1)
        self.assertTrue(0.6 <= np.std(ew) / np.median(er) <= 1.5)

    def test_null_false_positive_rate(self):
        det = [S.narrow_line(*narrow(ew=0.0, seed=k), None, 0.03, res_kms=C / 1500, n_mc=100, seed=k)["detected"] for k in range(40)]
        self.assertLessEqual(sum(det), 3)

    def test_low_resolution_and_milky_way_overlap(self):
        self.assertEqual(S.narrow_line(*narrow(), None, 0.03, res_kms=1000.0)["reason"], "low_res")
        self.assertEqual(S.narrow_line(*narrow(z=0.001), None, 0.001, res_kms=200.0)["reason"], "masked_in_window")

    def test_stack_one_vote_per_sn_and_matched_filter(self):
        rng = np.random.default_rng(0)
        R, IV, sid = [], [], []
        for k in range(60):
            for rep in range(1 + (k % 3 == 0) * 4):                         # some SNe observed five times
                lam, f = narrow(ew=0.5, snr=15.0, seed=1000 + 10 * k + rep)
                g, r, iv, _ = S.line_residual(lam, f, None, 0.03, "NaID")
                R.append(r); IV.append(iv); sid.append(k)
        Rs, IVs, ids = S.coadd(np.array(R), np.array(IV), sid)
        self.assertEqual(len(ids), 60)
        fw = 5892.94 / 1500
        stat = lambda m, v: (S.matched_filter_ew(g, m, v, "NaID", fw)["ew_mf"], S.matched_filter_ew(g, m, v, "NaID", fw)["se_mf"])
        val, se, d = S.bootstrap_stack(Rs, IVs, ids, stat, n_boot=150)
        self.assertLess(abs(val - 0.5), 3 * se)
        self.assertLess(se, 0.15)


class StacksAndDifferences(unittest.TestCase):
    def test_difference_recovers_planted_dust(self):
        rng = np.random.default_rng(1)
        w = np.linspace(3500, 8500, 400)
        base = 1 + 0.3 * np.sin(w / 300.0)                                   # SYNTHETIC spectral structure
        dust = 0.10 * 2.8 * S.dust_curve(w, "F99", 2.8)
        F, a = [], np.r_[np.ones(80, bool), np.zeros(80, bool)]
        for k in range(160):
            m = (dust if a[k] else 0) + rng.normal(0, 0.03) + rng.normal(0, 0.02, w.size)
            F.append(base * 10 ** (-0.4 * m))
        F = np.array(F)
        F /= F[:, (w > 4450) & (w < 7300)].mean(1)[:, None]
        g = S.group_difference(F, np.full(F.shape, 1 / 0.02 ** 2), a, np.arange(160), n_boot=150, floor=0.05)
        fit = S.fit_difference(w, g["diff"], g["se"], g["draws"], terms=("dust", "grey"))
        self.assertLess(abs(fit["dust"] - 0.10), 3 * fit["dust_se"])
        fit2 = S.fit_difference(w, g["diff"], g["se"], g["draws"], terms=("dust", "blue", "grey"))
        self.assertLess(abs(fit2["blue"]), 3 * fit2["blue_se"] + 0.01)

    def test_blue_only_shape_normalised(self):
        b = S.blue_only_shape(np.array([4405.0, 5495.0, 6500.0]))
        self.assertAlmostEqual(b[0] - b[1], 1.0, 6)
        self.assertEqual(b[2], 0.0)


class Basics(unittest.TestCase):
    def test_resample_conserves_flux_and_scales_errors(self):
        w = np.arange(4000.0, 5000.0, 1.0)
        f = np.random.default_rng(0).normal(1, 0.1, w.size)
        nw = np.arange(4000.5, 4999.0, 2.0)
        nf, ne = S.resample(w, f, np.full(w.size, 0.1), nw)
        self.assertAlmostEqual(np.nansum(nf * 2.0), np.sum(f), delta=1e-9)
        self.assertAlmostEqual(np.nanmedian(ne), 0.1 / np.sqrt(2), 6)
        self.assertTrue(np.isnan(S.resample(w, f, None, np.array([3990.0, 4500.0]))[0][0]))

    def test_synthetic_ab_magnitude_of_flat_fnu(self):
        w = np.linspace(3000, 10000, 5000)
        f = 3631e-23 * 2.99792458e18 / w ** 2                               # 3631 Jy in erg/s/cm2/A
        tophat = (np.linspace(5000, 6000, 101), np.ones(101))
        self.assertAlmostEqual(S.synth_mag(w, f, tophat)[0], 0.0, 3)
        self.assertEqual(S.synth_mag(w[w > 5500], f[w > 5500], tophat)[2], "band_not_covered")

    def test_air_vacuum_round_trip(self):
        lam = np.array([3500.0, 6563.0, 9000.0])
        self.assertTrue(np.allclose(S.vac_to_air(S.air_to_vac(lam)), lam, atol=1e-6))
        self.assertAlmostEqual(S.air_to_vac(6562.80)[()] - 6562.80, 1.81, 1)

    def test_readers(self):
        d = Path(tempfile.mkdtemp())
        (d / "a.ascii").write_text("# MJD: 58000.5\n# comment\n4000 1.0 0.3\n4001 2.0 0.3\n4002 nan 0.3\n")
        t = S.read_spectrum(d / "a.ascii")
        self.assertEqual(len(t), 2)
        self.assertTrue(t.err.isna().all())                                  # undocumented third column ignored
        self.assertEqual(t.attrs["mjd"], 58000.5)
        self.assertEqual(S.read_spectrum(d / "a.ascii", err_column="sigma").err.iloc[0], 0.3)
        (d / "csp.dat").write_text("#Object: SN2000x\n#Redshift: 0.02\n#JDate_of_max: 2451000.0\n#JDate_of_observation: 2451001\n5000 1\n5001 1\n")
        t = S.read_spectrum(d / "csp.dat")
        self.assertAlmostEqual(t.wave_obs.iloc[0], 5100.0)
        self.assertEqual(t.attrs["medium"], "air")
        from astropy.io import fits
        h = fits.PrimaryHDU(np.ones(50))
        h.header.update(CRVAL1=4000.0, CDELT1=2.0, CRPIX1=1.0, AIRORVAC="vac")
        h.header["HIERARCH ESO DET TLM1 NAME"] = "Vacuum"
        fits.HDUList([h, fits.ImageHDU(np.full(50, 0.1), name="ERR")]).writeto(d / "s.fits")
        t = S.read_spectrum(d / "s.fits")
        self.assertEqual((t.wave_obs.iloc[1], t.err.iloc[0], t.attrs["medium"]), (4002.0, 0.1, "vacuum"))
        h.header["AIRORVAC"] = "air"
        fits.HDUList([h]).writeto(d / "s2.fits")
        self.assertEqual(S.read_spectrum(d / "s2.fits").attrs["medium"], "air")   # a 'Vacuum' sensor name is not evidence


if __name__ == "__main__":
    unittest.main()

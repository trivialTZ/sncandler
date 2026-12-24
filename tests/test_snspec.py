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


def trough(dips, snr, seed=0, z=0.02, pix=5.0, width=30.0, sodium=0.0, res=600.0, bumps=0.12):
    """SYNTHETIC Si II region: two broad bumps, Gaussian dips [(depth, v km/s)] of sigma `width` A, host Na I D of EW `sodium`."""
    lam = np.arange(5500.0, 6800.0, pix)
    f = 1 + bumps * (np.exp(-0.5 * ((lam - 5820) / 30) ** 2) + np.exp(-0.5 * ((lam - 6420) / 50) ** 2))
    for d, v in dips:
        f = f - d * np.exp(-0.5 * ((lam - S._lam(v, 6355.0)) / width) ** 2)
    s = 5893 * res / 2.3548 / C
    for l0, frac in ((5889.95, 1.4 / 2.4), (5895.92, 1 / 2.4)):
        f = f - sodium * frac / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((lam - l0) / s) ** 2)
    return lam * (1 + z), f + np.random.default_rng(seed).normal(0, 1 / snr, lam.size)


class BroadLines(unittest.TestCase):
    def test_unstable_minimum_gives_no_velocity(self):
        """Two shallow dips of nearly equal depth: noise picks one of them, 8,700 km/s apart."""
        for seed in (1, 3):
            m = S.measure_line(*trough([(0.12, 6300.0), (0.125, 15000.0)], 30.0, seed), None, 0.02, res_kms=600.0, n_mc=40, seed=seed)
            self.assertTrue(np.isnan(m["v"]) and m["reason"] == "unstable_minimum" and np.isfinite(m["v_raw"]), m)
        m = S.measure_line(*trough([(0.12, 6300.0), (0.125, 15000.0)], 30.0, 1), None, 0.02, res_kms=600.0, n_mc=40, seed=1, doublet=False)
        self.assertEqual(m["reason"], "unstable_minimum")                       # the check does not depend on the option

    def test_missing_pixels_in_the_trough(self):
        w, f = trough([(0.4, 11000.0)], 80.0, width=55.0)
        r = w / 1.02 - S._lam(11000.0, 6355.0)
        full = S.measure_line(w, f, None, 0.02, res_kms=600.0, n_mc=20, doublet=False)
        self.assertEqual((full["reason"], full["flags"]), ("", ""))
        hole, side = (r > -100) & (r < 0), np.abs(r - 70) < 15
        for g, x in ((w[~hole], f[~hole]), (w, np.where(hole, np.nan, f)), (w, np.where(hole, 0.0, f))):         # cut out, nan, zero-filled
            m = S.measure_line(g, x, None, 0.02, res_kms=600.0, n_mc=20, doublet=False)
            self.assertTrue(np.isnan(m["v"]) and m["reason"] == "gap_at_minimum" and "gap_in_feature" in m["flags"], m)
        m = S.measure_line(w, np.where(side, 0.0, f), None, 0.02, res_kms=600.0, n_mc=20, doublet=False)
        self.assertIn("gap_in_feature", m["flags"])
        self.assertLess(abs(m["v"] - full["v"]), 200.0)                           # zeros read as flux moved it by 3,000 km/s

    def test_sodium_and_far_components_are_not_high_velocity_silicon(self):
        def hvf(dips, na, seed=0, **k):
            m = S.measure_line(*trough(dips, 80.0, seed, width=40.0, sodium=na, res=1200.0, bumps=0.0), None, 0.02, res_kms=1200.0, n_mc=10, **k)
            return m["hvf"], m["v_hvf"], m["dbic"]
        for seed in (0, 2):
            self.assertFalse(hvf([(0.3, 11000.0)], 3.0, seed)[0])                 # host Na I D sits at 22,600 km/s
        m = S.measure_line(*trough([(0.35, 10000.0), (0.12, 19500.0)], 80.0, width=40.0, res=1200.0, bumps=0.0), None, 0.02, res_kms=1200.0, n_mc=10)
        self.assertTrue(not m["hvf"] and np.isnan(m["v_hvf"]))                    # 9,500 km/s apart: most often another line, so it is not
        self.assertTrue("far_component" in m["flags"] and abs(m["v_far"] - 19500.0) < 600.0, m)          # called silicon, but it is reported
        two = [(0.35, 11000.0), (0.2, 16500.0)]
        for na, k in ((3.0, {}), (0.0, dict(phase=-8.0))):                         # a real one is found, also beside the sodium line
            found, v, _ = hvf(two, na, **k)
            self.assertTrue(found and abs(v - 16500.0) < 600.0, v)
        found, _, dbic = hvf(two, 0.0, phase=9.0)
        self.assertTrue(not found and np.isnan(dbic))                             # not tested after +5 d

    def test_late_phase_gives_no_velocity(self):
        w, f = trough([(0.4, 11000.0)], 80.0, width=55.0)
        kw = dict(res_kms=600.0, n_mc=10, doublet=False)
        a, b, c = (S.measure_line(w, f, None, 0.02, phase=p, **kw) for p in (None, 10.0, 35.0))
        self.assertEqual((a["v"], a["reason"]), (b["v"], b["reason"]))
        self.assertTrue(np.isnan(c["v"]) and c["reason"] == "phase_outside_range" and c["v_raw"] == a["v"])
        self.assertAlmostEqual(a["v_err_tot"], np.hypot(a["v_err"], 100.0), 9)
        self.assertEqual(S.phase_correct(11000.0, 100.0, np.nan, "Si6355")[2], "no_phase")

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


    def test_zero_filled_box_is_not_an_absorption_line(self):
        lam, f = narrow(ew=0.0)
        f = np.where(np.abs(lam / 1.03 - 5892.0) < 4.0, 0.0, f)
        self.assertEqual(S.narrow_line(lam, f, None, 0.03, res_kms=C / 1500, n_mc=20)["reason"], "missing_in_window")

    def test_coarse_red_arm_is_not_missing_data(self):
        """SYNTHETIC: blue arm in 1 A pixels, red arm in 4 A pixels.  The step at Na I D is normal for that arm."""
        w, f = narrow(z=0.05, R=900.0, snr=60.0, pix=4.0)
        w, f = np.r_[np.arange(3500.0, w[0], 1.0), w], np.r_[np.ones(np.arange(3500.0, w[0], 1.0).size), f]
        m = S.narrow_line(w, f, None, 0.05, res_kms=C / 900, n_mc=50)
        self.assertEqual(m["reason"], "")
        self.assertLess(abs(m["ew"] - 1.0), 4 * m["ew_err"])
        k = np.abs(w / 1.05 - 5893.0) > 8.0                                      # four of its pixels gone: that is missing data
        self.assertEqual(S.narrow_line(w[k], f[k], None, 0.05, res_kms=C / 900, n_mc=50)["reason"], "missing_in_window")

    def test_matched_filter_errors_hold_the_continuum(self):
        """SYNTHETIC single spectra: pulls of the filter and the boxcar about the true EW (1.6 and 1.9 without the continuum term)."""
        p = []
        for k in range(100):
            lam, f = narrow(ew=0.6, R=1200.0, snr=25.0, seed=k, pix=2.5)
            g, r, iv, _ = S.line_residual(lam, f, None, 0.03)
            m = S.matched_filter_ew(g, r, 1 / np.where(iv > 0, iv, np.nan), "NaID", 5893 / 1200)
            p.append(((m["ew_mf"] - 0.6) / m["se_mf"], (m["ew_box"] - 0.6) / m["se_box"]))
        self.assertTrue(np.all((np.std(p, 0) > 0.8) & (np.std(p, 0) < 1.4)), np.std(p, 0))
        self.assertLess(m["se_mf_noise"], m["se_mf"])


class StacksAndDifferences(unittest.TestCase):
    def test_paired_hosts_move_together(self):
        # SYNTHETIC siblings, one per group per host. The host term cancels in every bootstrap draw.
        n = 12
        h = np.tile(np.arange(n), 2)
        group = np.repeat([True, False], n)
        f = np.tile(1 + np.arange(n)[:, None] * .01, (2, 3))
        m = S.group_difference(f, np.full_like(f, 1.e8), group, h, n_boot=30, magnitudes=False)
        np.testing.assert_allclose(m["draws"], 0., atol=1e-14)
        np.testing.assert_allclose(m["se"], 1.10 * np.sqrt(2 / n) * 1.e-4)       # only measurement uncertainty remains

    def test_no_dust_blue_separation_without_red_wavelengths(self):
        w = np.arange(3800., 5400., 5.)
        y = 0.10 * 2.8 * S.dust_curve(w, "F99", 2.8)
        draws = np.array([y, y + .001, y - .001])
        with self.assertRaisesRegex(ValueError, "rank"):
            S.fit_difference(w, y, np.full_like(y, .01), draws)
        d = S.fit_difference(w, y, np.full_like(y, .01), draws, terms=("dust", "grey"))
        self.assertAlmostEqual(d["dust"], 0.10, 10)

    def test_cap_survives_extreme_signal_to_noise(self):
        # SYNTHETIC: one high-S/N object must not set the stack, even at a large dynamic range.
        for n, cap in ((30, 0.05), (12, 0.15)):
            r = np.ones((n, 4))
            r[0] += 0.01
            iv = np.ones_like(r)
            iv[0] *= 1e8
            m, _, w = S.stack(r, iv)
            self.assertAlmostEqual(w[0], cap, 12)
            np.testing.assert_allclose(m, 1 + 0.01 * cap)
            # Repeated copies in a bootstrap sample are votes, not an extra-high precision spectrum.
            iv[:] = 1
            counts = np.ones(n)
            counts[:3] = (3, 0, 0)
            self.assertAlmostEqual(S.stack(r, iv, weights=counts)[-1][0], 3 / n, 12)

    def test_one_host_has_no_bootstrap_error(self):
        R = 1 + np.random.default_rng(0).normal(0, 0.05, (3, 6))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            se = S.bootstrap_stack(R, np.full(R.shape, 400.0), ["h"] * 3, lambda m, v: np.nanmean(m), n_boot=20)[1]
            self.assertTrue(np.isnan(se) and any("host" in str(x.message) for x in w), se)
            se = S.bootstrap_stack(R, np.full(R.shape, 400.0), ["h"] * 3, lambda m, v: (np.nanmean(m), 0.02), n_boot=20)[1]
        self.assertAlmostEqual(se, 0.022, 9)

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
    def test_generic_header_does_not_imply_dereddened_rest_frame(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "synthetic.dat"
            for w, fmt in ((np.arange(4100., 4300.), "ascii"), (np.geomspace(3305.496759, 8585.722676, 288), "snfactory_twins")):
                np.savetxt(p, np.c_[w, np.ones_like(w), np.full_like(w, .1)], header="Wavelength Flux Uncertainty")
                t = S.read_spectrum(p)
                self.assertEqual(t.attrs["format"], fmt)
                self.assertEqual(t.attrs["frame"] == "observed", fmt == "ascii")
                np.testing.assert_allclose(t.err, .1)

    def test_band_errors_use_the_same_pixels_as_the_integral(self):
        # SYNTHETIC: overlap of partially sampled filters. Differentiate the actual magnitudes independently.
        w = np.array([4100., 4110., 4125., 4134., 4145., 4150.])
        f = np.array([1.1, 1.4, 1.0, 0.5, 0.7, 1.3])
        e = np.linspace(0.01, 0.04, len(w))
        a, b = ([4104., 4114., 4133.], [0, 1, 0]), ([4112., 4129., 4148.], [0, 1, 0])
        self.assertEqual(S.synth_color(w, f, a, a, e), (0., 0., ""))
        for fn, bands in ((S.synth_mag, (a,)), (S.synth_color, (a, b))):
            _, sigma, reason = fn(w, f, *bands, err=e)
            self.assertEqual(reason, "")
            h = 1e-4
            jac = [(fn(w, f + p, *bands)[0] - fn(w, f - p, *bands)[0]) / (2 * h) for p in np.diag(e * h)]
            self.assertAlmostEqual(sigma, np.linalg.norm(jac), 9)

    def test_fits_wavelength_unit_evidence(self):
        from astropy.io import fits
        from astropy.wcs import WCS
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "synthetic.fits"
            for u, factor in (("m", 1e-10), ("um", 1e-4), ("nm", 0.1)):
                h = fits.PrimaryHDU(np.ones(100))
                h.header.update(CTYPE1="WAVE-LOG", CRVAL1=4000.0 * factor, CDELT1=2.0 * factor, CRPIX1=1., CUNIT1=u)
                h.writeto(p, overwrite=True)
                t = S.read_spectrum(p)
                np.testing.assert_allclose(t.wave_obs, WCS(h.header).all_pix2world(np.arange(100), 0)[0] * 1e10, rtol=1e-9)
                self.assertEqual(t.attrs["wave_unit_evidence"], "FITS")
                self.assertEqual(t.attrs["medium"], "vacuum")
            for unit in ("nm", None):
                table = fits.BinTableHDU.from_columns([fits.Column(name="WAVE", format="D", unit=unit, array=np.arange(400., 410.)),
                                                       fits.Column(name="FLUX", format="D", array=np.ones(10))])
                table.writeto(p, overwrite=True)
                t = S.read_spectrum(p)
                self.assertEqual(t.attrs["wave_unit_evidence"], "FITS" if unit else None)
                self.assertEqual(t.wave_obs.iloc[0], 4000. if unit else 400.)

    def test_flux_per_hertz_becomes_flux_per_angstrom(self):
        """SYNTHETIC file in the layout of a JWST 1-D spectrum: micron, Jy, FLUX_ERROR.  Read as F_lambda its colours were wrong by 5 log10 of the
        ratio of the wavelengths (0.43 mag between F129 and F158), and the errors were dropped."""
        from astropy.io import fits
        w = np.linspace(6000.0, 53000.0, 900)
        flam = 1e-17 * (w / 20000.0) ** -2
        jy = flam * w ** 2 / 2.99792458e18 / 1e-23
        with tempfile.TemporaryDirectory() as d:
            for unit, scale, name in (("Jy", 1.0, "FLUX_ERROR"), ("nJy", 1e9, "ERR"), ("erg/s/cm2/Hz", 1e-23, "FLUX_ERR")):
                h = fits.BinTableHDU.from_columns([fits.Column("WAVELENGTH", "D", unit="um", array=w / 1e4), fits.Column("FLUX", "D", unit=unit, array=jy * scale),
                                                   fits.Column(name, "D", unit=unit, array=jy * scale * 0.05)], name="EXTRACT1D")
                p = fits.PrimaryHDU()
                p.header["TELESCOP"] = "JWST"
                fits.HDUList([p, h]).writeto(Path(d) / "x1d.fits", overwrite=True)
                t = S.read_spectrum(Path(d) / "x1d.fits")
                np.testing.assert_allclose(t.flux, flam, rtol=1e-9)
                np.testing.assert_allclose(t.err, 0.05 * flam, rtol=1e-9)
                self.assertEqual((t.attrs["flux_unit"], t.attrs["medium"]), ("erg/s/cm2/A", "vacuum"))
            h = fits.BinTableHDU.from_columns([fits.Column("WAVE", "D", unit="Angstrom", array=w), fits.Column("FLUX", "D", unit="1e-17 erg/s/cm2/Angstrom", array=flam * 1e17)])
            fits.HDUList([fits.PrimaryHDU(), h]).writeto(Path(d) / "flam.fits")
            t = S.read_spectrum(Path(d) / "flam.fits")
            np.testing.assert_allclose(t.flux, flam * 1e17, rtol=1e-12)
            self.assertEqual(t.attrs["medium"], "unknown")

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

    def test_synthetic_magnitude_without_errors_or_across_a_gap(self):
        w = np.arange(4000.0, 9000.0, 5.0)
        f, e = 1e-15 * (1 + 3 * np.exp(-0.5 * ((w - 6200) / 150) ** 2)), np.full(w.size, 1e-16)
        band = (np.linspace(5500, 7000, 151), np.ones(151))
        m, s, why = S.synth_mag(w, f, band, e)
        self.assertTrue(why == "" and 0 < s < 0.02)
        for x in (np.nan, 0.0):                                                  # one bad pixel of 300 is no reason to drop the error
            one = S.synth_mag(w, f, band, np.where(np.arange(w.size) == 450, x, e))
            self.assertTrue(one[0] == m and abs(one[1] / s - 1) < 0.01, one)
        for bad in (np.full(w.size, np.nan), np.where(np.arange(w.size) % 2, e, np.nan), np.zeros(w.size)):           # none, half, zeros
            self.assertEqual(S.synth_mag(w, f, band, bad)[0], m)
            self.assertTrue(np.isnan(S.synth_mag(w, f, band, bad)[1]))
            self.assertTrue(np.isnan(S.synth_color(w, f, band, (np.linspace(7500, 8500, 101), np.ones(101)), bad)[1]))
        g = (w > 5800) & (w < 6700)
        self.assertEqual(S.synth_mag(w[~g], f[~g], band)[2], "gap_in_band")
        for x in (np.nan, 0.0):                                                  # nan or zero-filled: missing, not dark
            self.assertEqual(S.synth_mag(w, np.where(g, x, f), band)[2], "gap_in_band")
        self.assertEqual(S.synth_mag(w, np.where(w > 6500, 0.0, f), band)[2], "band_not_covered")                        # a padded end
        self.assertTrue(np.isfinite(S.synth_mag(w[~g], f[~g], band, max_gap=1.0)[0]))
        mixed = np.r_[np.arange(4000.0, 6000.0, 1.0), np.arange(6000.0, 9000.0, 12.0)]                                   # a change of sampling is no gap
        self.assertAlmostEqual(S.synth_mag(mixed, np.interp(mixed, w, f), band)[0], m, 2)

    def test_named_error_columns(self):
        d, w = Path(tempfile.mkdtemp()), np.arange(5000.0, 5010.0)
        put = lambda name, head, *cols: (d / name).write_text(head + "\n" + "\n".join((", " if name.endswith("csv") else " ").join(f"{x:g}" for x in r) for r in zip(w, *cols)))   # noqa: E731
        one = np.ones(w.size)
        for name, head, cols in (("a.dat", "# lbda  flux  variance", (one, 0.04 * one)), ("b.csv", "WAVE,FLUX,ERR,BGFLUX", (one, 0.2 * one, 7 * one)),
                                 ("c.flm", "# wl(A)   flm    er(optional)", (one, 0.2 * one)), ("d.txt", "# wavelength flux ivar", (one, 25 * one)),
                                 ("e.ascii", "# note\n# wavelen flux sky_flux flux_unc", (one, 5 * one, 0.2 * one))):
            put(name, head, *cols)
            t = S.read_spectrum(d / name)
            self.assertTrue(np.allclose(t.err, 0.2), (name, t.err.iloc[0]))
            self.assertTrue(t.attrs["err_source"].startswith("header: column") and not t.attrs["notes"], t.attrs)
        self.assertTrue(np.allclose(S.read_spectrum(d / "e.ascii", err_column="sigma").err, 0.2))                       # not the sky in column 3
        put("f.dat", "# wave flux sky_flux", one, 5 * one)
        self.assertTrue(S.read_spectrum(d / "f.dat").err.isna().all())
        put("g.dat", "# wave flux fluxerr", one, 0 * one)                                                               # an error of 0 is no error
        self.assertTrue(S.read_spectrum(d / "g.dat").err.isna().all())
        with self.assertRaises(ValueError):
            S.read_spectrum(d / "f.dat", err_column="err")
        put("h.dat", "# filled", np.where(np.arange(w.size) < 4, 0.0, 1.0))
        self.assertIn("4 pixels in runs of 3 or more exact zeros", S.read_spectrum(d / "h.dat").attrs["notes"][0])

    def test_logarithmic_axes(self):
        from astropy.io import fits
        from astropy.wcs import WCS
        d = Path(tempfile.mkdtemp())
        for i, (h, truth) in enumerate(((dict(CTYPE1="WAVE-LOG", CRVAL1=4000.0, CDELT1=2.0, CUNIT1="Angstrom"), None),
                                        (dict(CTYPE1="LOG-LAM", CRVAL1=3.6, CDELT1=1e-4), 10 ** (3.6 + 1e-4 * np.arange(1000))),
                                        ({"DC-FLAG": 1, "CRVAL1": 3.6, "CDELT1": 1e-4}, 10 ** (3.6 + 1e-4 * np.arange(1000))))):
            x = fits.PrimaryHDU(np.ones(1000))
            x.header.update(h, CRPIX1=1.0)
            x.writeto(d / f"{i}.fits")
            truth = WCS(x.header).all_pix2world(np.arange(1000), 0)[0] * 1e10 if truth is None else truth                 # astropy: metres
            self.assertTrue(np.allclose(S.read_spectrum(d / f"{i}.fits").wave_obs, truth, rtol=1e-9), h)
        x = fits.PrimaryHDU(np.ones(1000))
        x.header.update({"DC-FLAG": 1, "CRVAL1": 4000.0, "CDELT1": 2.0})
        x.writeto(d / "bad.fits")
        with self.assertRaises(ValueError):
            S.read_spectrum(d / "bad.fits")

    def test_medium_travels_with_the_table(self):
        lam, f, _, _ = broad(seed=1)
        d = Path(tempfile.mkdtemp())
        for name, head in (("v.txt", "# vacuum = True"), ("u.txt", "# no word on it")):
            np.savetxt(d / name, np.c_[lam, f], header=head, comments="")
        kw = dict(res_kms=600.0, n_mc=10, doublet=False)
        t = S.read_spectrum(d / "v.txt", medium="unknown")                    # an archive that does not know: the header decides
        self.assertEqual(t.attrs["medium"], "vacuum")
        self.assertEqual(S.measure_line(t.wave_obs, t.flux, None, 0.03, **kw)["v"], S.measure_line(lam, f, None, 0.03, medium="vacuum", **kw)["v"])
        u = S.read_spectrum(d / "u.txt")
        m = S.measure_line(u.wave_obs, u.flux, None, 0.03, **kw)
        self.assertIn("medium_assumed_air", m["flags"])
        self.assertEqual(m["v"], S.measure_line(lam, f, None, 0.03, **kw)["v"])
        t = S.read_spectrum(d / "v.txt", medium="air")
        self.assertEqual((t.attrs["medium"], len(t.attrs["notes"])), ("air", 1))                                         # given wins, and the clash is noted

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
        self.assertEqual(t.attrs["mjd"], 2451001 - 2400000.5)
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

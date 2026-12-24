"""Offline tests of hostspec on SYNTHETIC spectra and cubes with known answers.  Run: python -m unittest tests/test_hostspec.py"""
import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import hostspec as H

LINES = dict(Halpha=50.0, NII6584=15.0, Hbeta=14.0, OIII5007=10.0, SII6716=8.0, SII6731=6.0)
NAMES = list(LINES)


def synth(z=0.05, lines=LINES, sig_int=60.0, sn=30.0, trough=2.0, seed=0, dn=None, hda=0.0):
    """SYNTHETIC SDSS-like spectrum (vacuum, log-lambda 1e-4 dex, FWHM 2.7 A observed).  Continuum: power law, or an F_nu step
    of ratio dn between 3950 and 4000 A (outside both Dn4000 bands); Gaussian Balmer troughs of EW `trough` (sigma 10 A);
    an Hdelta absorption of EW hda (sigma 2.5 A); emission lines with the doublet ratios of the module."""
    w = 10 ** np.arange(np.log10(3700), np.log10(9200), 1e-4)
    lam = H.vac_to_air(w / (1 + z))
    lo, hi = H._edges(lam)
    if dn is None:
        cont = 10 * (lam / 5500.0) ** -0.5
    else:
        fnu = 1 + (dn - 1) * 0.5 * (1 + np.tanh((lam - 3975.0) / 6.0))
        cont = fnu / lam ** 2 / np.interp(5500, lam, fnu / lam ** 2) * 10
    f = cont - hda * cont * H._gauss_pix(lo, hi, H.LAM["Hdelta"], 2.5)
    for n in ("Halpha", "Hbeta"):
        f = f - trough * cont * H._gauss_pix(lo, hi, H.LAM[n], 10.0)
    comps = [(n, F) for n, F in lines.items()] + [("NII6548", lines.get("NII6584", 0) / H.R_NII), ("OIII4959", lines.get("OIII5007", 0) / H.R_OIII)]
    for n, F in comps:
        f = f + F * H._gauss_pix(lo, hi, H.LAM[n], np.hypot(H.LAM[n] * sig_int / H.C_KMS, 2.7 / (1 + z) / H.FWHM))
    jac = np.gradient(w) / np.gradient(lam)
    sd = cont / sn / jac
    f = f / jac + np.random.default_rng(seed).normal(0, sd)
    return H._table(w, f, 1 / sd ** 2, np.full(w.size, 2.7), frame_in="vacuum", flux_unit=1e-17, source="SYNTHETIC")


def pulls(truth, n, **kw):
    P, D, U = [], [], []
    for s in range(n):
        L, _ = H.fit_lines(synth(lines=truth, seed=s, **kw), 0.05)
        P.append([(L.at[k, "flux"] - truth[k]) / L.at[k, "err"] for k in NAMES])
        D.append(L.loc[NAMES, "det"].to_numpy(bool))
        U.append([L.at[k, "upper"] >= truth[k] for k in NAMES])
    return np.array(P), np.array(D), np.array(U)


def flat(lines, z=0.02, cont=1.0, noise=0.1, sig=60.0, fwhm=2.6, seed=0, lo=4750.0, hi=9300.0, step=1.25, draw=True):
    """SYNTHETIC: flat continuum, Gaussian lines of observed flux F (doublet partners added) and intrinsic width sig (km/s), an
    instrument of constant FWHM in A (MUSE, CALIFA, slit spectra), white noise (draw=False: only quoted, not added)."""
    w = np.arange(lo, hi, step)
    f = np.full(w.size, cont)
    comps = list(lines.items()) + [("NII6548", lines.get("NII6584", 0) / H.R_NII), ("OIII4959", lines.get("OIII5007", 0) / H.R_OIII)]
    for n, F in comps:
        mu = float(H.air_to_vac(H.LAM[n])) * (1 + z)
        f = f + F * H._gauss_pix(w - step / 2, w + step / 2, mu, np.hypot(mu * sig / H.C_KMS, fwhm / H.FWHM))
    return H._table(w, f + draw * np.random.default_rng(seed).normal(0, noise, w.size), np.full(w.size, noise ** -2.0), np.full(w.size, fwhm),
                    frame_in="vacuum", flux_unit=1e-17, source="SYNTHETIC")


class Frames(unittest.TestCase):
    def test_air_vacuum(self):
        self.assertAlmostEqual(float(H.air_to_vac(6562.80)), 6564.61, 1)           # Halpha in vacuum
        x = np.linspace(3500, 9500, 50)
        self.assertLess(np.abs(H.air_to_vac(H.vac_to_air(x)) - x).max(), 1e-6)


class Lines(unittest.TestCase):
    def test_line_error_against_analytic_derivatives_near_zero_velocity(self):
        """SYNTHETIC lines with a shared velocity and a missing wing on Halpha."""
        centre = H.LAM["Halpha"]
        lam = centre + np.arange(-70., 71., 1.25)
        lo, hi = H._edges(lam)
        width, noise = 80., .1
        names = ["Halpha", "NII6584"]
        mu = np.array([H.LAM[n] for n in names])[:, None]
        sigma = mu * width / H.C_KMS
        flux = np.array([50., 15.])
        profiles = H._gauss_pix(lo, hi, mu, sigma)
        x = (lam - centre) / 100.
        data = 1. + .2 * x + flux @ profiles
        var = np.full_like(lam, noise ** 2)
        use = (lam <= centre) | (lam > centre + 12.)
        var[~use] = np.nan
        fit = H.fit_complex(lam, data, var, [[(n, 1.)] for n in names], (centre - 60., centre + 60.))
        self.assertTrue(fit["ok"])
        # Derivatives of the pixel-integrated Gaussian at the known solution.
        a, b = (lo - mu) / sigma, (hi - mu) / sigma
        scale = 1. / (np.sqrt(2. * np.pi) * sigma * (hi - lo))
        left, right = scale * np.exp(-.5 * a**2), scale * np.exp(-.5 * b**2)
        dmu = left - right
        dsigma = a * left - b * right
        dv = flux @ (mu * dmu + sigma * dsigma) / H.C_KMS
        dw = flux @ (mu * dsigma) / H.C_KMS
        valid = use & (np.abs(lam - centre) <= 60.)
        J = np.column_stack((np.ones_like(x), x, profiles.T, dv, dw))[valid] / noise
        expected = np.linalg.inv(J.T @ J)[2:4, 2:4]
        np.testing.assert_allclose(fit["cov"], expected, rtol=1.e-5)

    def test_missing_rows_and_zero_weight_pixels_agree_at_line_edge(self):
        """SYNTHETIC Halpha: a gap on one wing must not enlarge the pixel at the peak."""
        t = flat(LINES, draw=False)
        d = t.wave_vac - H.air_to_vac(H.LAM["Halpha"]) * 1.02
        gap = (d > 1) & (d < 14)
        t.loc[gap, "ivar"] = 0.
        masked, _ = H.fit_lines(t, .02, complexes=("red",), trough_ew=0.)
        omitted, _ = H.fit_lines(t[~gap], .02, complexes=("red",), trough_ew=0.)
        self.assertAlmostEqual(masked.at["Halpha", "flux"], LINES["Halpha"], delta=.1)
        for key in ("flux", "err", "ew"):
            np.testing.assert_allclose(omitted[key], masked[key], rtol=1e-4)

    def test_coverage_uses_pixel_width_before_masking(self):
        """SYNTHETIC: masking alternate pixels should halve the coverage, not double the pixel scale."""
        t = flat(LINES, draw=False)
        t.loc[::2, "ivar"] = 0.
        lines, _ = H.fit_lines(t, .02, complexes=("red",), trough_ew=0.)
        self.assertEqual(lines.at["Halpha", "flags"], "no_coverage")
        self.assertTrue(np.isnan(lines.at["Halpha", "flux"]))

    def test_recovery_bias_and_coverage(self):
        P, D, _ = pulls(LINES, 40)
        self.assertLess(abs(P.mean()), 0.15)
        self.assertTrue(0.8 < P.std() < 1.25, P.std())
        self.assertTrue(0.6 < np.mean(np.abs(P) < 1) < 0.78)
        self.assertTrue(D.all())

    def test_null_no_lines(self):
        P, D, U = pulls(dict.fromkeys(NAMES, 0.0), 40)
        self.assertLess(abs(P.mean()), 0.15)
        self.assertTrue(0.75 < P.std() < 1.3, P.std())
        self.assertLess(D.mean(), 0.03)                       # 3 sigma false detections
        self.assertTrue(U.mean() > 0.9)                       # 95 % limits hold the true zero

    def test_low_sn(self):
        weak = {k: v / 8 for k, v in LINES.items()}
        P, D, U = pulls(weak, 40)
        self.assertLess(abs(P.mean()), 0.2)
        self.assertTrue(0.75 < P.std() < 1.3, P.std())
        self.assertTrue(U.mean() > 0.9)

    def test_trough_cannot_make_a_detection(self):
        L, C = H.fit_lines(synth(lines=dict.fromkeys(NAMES, 0.0), trough=0.0, seed=3), 0.05, trough_ew=4.0)
        self.assertFalse(L.at["Hbeta", "det"])
        self.assertGreater(L.at["Hbeta", "flux"], 0)          # the assumed trough is filled by "emission", which det ignores
        self.assertTrue(np.isnan(H.balmer_ebv(L, C)["ebv"]))
        self.assertTrue(np.isnan(H.sfr_halpha(L, C, 0.05)["log_sfr"]))
        self.assertEqual(H.classify(L)["bpt"], "NOEM")

    def test_missing_sulphur_does_not_erase_the_balmer_decrement(self):
        t = flat(LINES, z=0.02, hi=6830., draw=False)
        L, C = H.fit_lines(t, 0.02, trough_ew=0.)
        self.assertTrue(np.isnan(L.at["SII6716", "flux"]))
        self.assertTrue(np.isnan(H.metallicity(L, C, "D16")["oh"]))
        ref, cov = H.fit_lines(t, 0.02, complexes=("red", "blue"), trough_ew=0.)
        ebv = H.balmer_ebv(L, C)
        self.assertAlmostEqual(ebv["ebv"], H.balmer_ebv(ref, cov)["ebv"])
        self.assertAlmostEqual(ebv["err"], H.balmer_ebv(ref, cov)["err"])
        self.assertAlmostEqual(H.sfr_halpha(L, C, 0.02)["log_sfr"], H.sfr_halpha(ref, cov, 0.02)["log_sfr"])
        self.assertAlmostEqual(H.metallicity(L, C)["oh"], H.metallicity(ref, cov)["oh"])

    def test_continuum_model(self):
        t = synth(trough=0.0, seed=5)
        t0 = synth(lines=dict.fromkeys(NAMES, 0.0), trough=0.0, sn=1e9, seed=5)
        L, _ = H.fit_lines(t, 0.05, continuum=t0["flux"].to_numpy())
        p = np.array([(L.at[k, "flux"] - LINES[k]) / L.at[k, "err"] for k in NAMES])
        self.assertLess(np.abs(p).max(), 3.5)


    def test_equivalent_width_error_holds_the_continuum(self):
        """SYNTHETIC: EW 140 A on a continuum of S/N 2 per pixel; the photon error of the line alone is 4 times too small."""
        p = []
        for s in range(30):
            L, _ = H.fit_lines(flat(dict(Halpha=286.0, NII6584=28.0), cont=2.0, noise=1.0, seed=s, lo=6500.0, hi=6900.0), 0.02, trough_ew=0.0, complexes=("red",))
            p.append((L.at["Halpha", "ew"] - 286.0 / 2.0 / 1.02) / L.at["Halpha", "ew_err"])
        self.assertTrue(0.7 < np.std(p) < 1.35, np.std(p))

    def test_weak_blue_lines_get_their_own_instrumental_width(self):
        """SYNTHETIC, constant FWHM in A: Halpha's width in km/s is 1.35 times too narrow at Hbeta and lost 10-13 % of the flux of a
        line too weak to fit its own."""
        for fwhm, sig in ((2.6, 40.0), (8.0, 80.0)):
            t = flat(dict(Halpha=500.0, NII6584=50.0, Hbeta=100.0), z=0.01, cont=5.0, noise=10.0 / (fwhm / 2.6) ** 0.5, sig=sig, fwhm=fwhm, draw=False)
            L, _ = H.fit_lines(t, 0.01, trough_ew=0.0)
            self.assertIn("fixed", L.at["Hbeta", "flags"])
            self.assertAlmostEqual(L.at["Hbeta", "flux"] / 100.0, 1.0, delta=0.02)
            L, _ = H.fit_lines(t.assign(fwhm=np.nan), 0.01, trough_ew=0.0)                   # no resolution known: the width in km/s is all there is
            self.assertLess(L.at["Hbeta", "flux"], 91.0)

    def test_arms_of_very_different_resolution(self):
        """SYNTHETIC: the width carried from Halpha to the blue arm stays inside the fit's bounds, also with one arm's FWHM unknown."""
        t = flat(dict(Halpha=3000.0, NII6584=900.0, Hbeta=1000.0), cont=5.0, noise=2.0)
        for blue, red, ok in ((45.0, 4.0, False), (2.0, 30.0, False), (np.nan, 2.6, True), (2.6, np.nan, True)):       # False: quoted wrong
            L, _ = H.fit_lines(t.assign(fwhm=np.where(t.wave_vac < 6000.0, blue, red)), 0.02, trough_ew=0.0)
            self.assertTrue(np.isfinite(L.at["Hbeta", "flux"]) and (ok or "sig_at_bound" in L.at["Hbeta", "flags"]))
            if ok:
                self.assertAlmostEqual(L.at["Hbeta", "flux"] / 1000.0, 1.0, delta=0.03)

    def test_masked_pixels_on_a_line(self):
        """SYNTHETIC, noise-free: pixels without data at a line's centre raise its error and move no flux (a neighbour
        taken to be as wide as the gap loses up to 15 % of a strong Halpha).  With none left within 3 A there is no answer."""
        true = dict(Halpha=300.0, NII6584=100.0, Hbeta=100.0)
        t = flat(true, cont=10.0, step=0.8, fwhm=1.7, draw=False)
        full, _ = H.fit_lines(t, 0.02, trough_ew=0.0)
        for n in true:
            d = np.abs(t["wave_vac"] / 1.02 - float(H.air_to_vac(H.LAM[n])))
            for half in (0.5, 1.0, 2.0):
                L, _ = H.fit_lines(t.assign(ivar=t["ivar"].where(d > half, 0.0)), 0.02, trough_ew=0.0)
                self.assertTrue(all(abs(L.at[k, "flux"] / true[k] - 1) < 0.01 for k in true), (n, half))
                self.assertGreater(L.at[n, "err"], full.at[n, "err"])
            L, _ = H.fit_lines(t.assign(ivar=t["ivar"].where(d > 3.2, 0.0)), 0.02, trough_ew=0.0)
            self.assertEqual(L.at[n, "flags"], "no_coverage")

    def test_nothing_covered_is_an_answer(self):
        t = flat({}, z=1.2, lo=3700.0, hi=7000.0)
        L, C = H.fit_lines(t, 1.2)
        self.assertTrue(L["flux"].isna().all() and not L["det"].any() and (L["flags"] == "no_coverage").all())
        c = H.classify(L)
        self.assertEqual((c["bpt"], c["whan"]), ("UNK", "UNK"))
        self.assertEqual(H.balmer_ebv(L, C)["reason"], "Halpha and Hbeta not covered")
        self.assertIn("not covered", H.sfr_halpha(L, C, 1.2)["reason"])
        self.assertIn("not covered", H.metallicity(L, C, "D16")["reason"])


class Derived(unittest.TestCase):
    def setUp(self):
        idx = NAMES
        self.L = pd.DataFrame(dict(flux=[2.86 * 10 ** (0.4 * 0.3 * 1.0738), 0.5, 1.0, 1.2, 0.4, 0.3], err=[0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
                                   ew=[20, 1, 1, 1, 1, 1]), index=idx)
        self.C = pd.DataFrame(np.diag(self.L["err"] ** 2), index=idx, columns=idx)

    def test_published_law_values(self):
        self.assertAlmostEqual(float(H.k_lambda(6562.8)), 2.53, delta=0.01)          # CCM89, R_V 3.1
        self.assertAlmostEqual(float(H.k_lambda(4861.33)), 3.61, delta=0.01)
        self.assertAlmostEqual(float(H.k_lambda(6562.8, "calzetti00")), 3.33, delta=0.01)   # Calzetti+00
        self.assertAlmostEqual(float(H.k_lambda(4861.33, "calzetti00")), 4.60, delta=0.01)

    def test_balmer(self):
        self.assertAlmostEqual(H.balmer_ebv(self.L, self.C)["ebv"], 0.3, 2)

    def test_calibration_worked_values(self):
        L = self.L.copy()
        L.loc["NII6584", "flux"] = L.at["Halpha", "flux"] * 10 ** -0.5
        self.assertAlmostEqual(H.metallicity(L, self.C, "PP04_N2")["oh"], 8.615, 6)
        self.assertAlmostEqual(H.metallicity(L, self.C, "M13_N2")["oh"], 8.743 - 0.231, 6)
        L.loc["OIII5007", "flux"] = L.at["Hbeta", "flux"] * 10 ** 0.5           # O3N2 = 0.5 - (-0.5) = 1
        self.assertAlmostEqual(H.metallicity(L, self.C, "PP04_O3N2")["oh"], 8.41, 6)
        self.assertAlmostEqual(H.metallicity(L, self.C, "M13_O3N2")["oh"], 8.319, 6)
        self.assertTrue(np.isnan(H.metallicity(L, self.C, "PP04_O3N2", star_forming=False)["oh"]))

    def test_d16_error_includes_shared_nii(self):
        rng = np.random.default_rng(1)
        F = self.L["flux"].to_numpy()
        draws = F + rng.normal(0, 1, (20000, F.size)) * self.L["err"].to_numpy()
        y = np.log10(draws[:, 1] / (draws[:, 4] + draws[:, 5])) + 0.264 * np.log10(draws[:, 1] / draws[:, 0])
        oh = 8.77 + y + 0.45 * (y + 0.3) ** 5
        self.assertAlmostEqual(H.metallicity(self.L, self.C, "D16")["err"] / oh.std(), 1.0, delta=0.05)

    def test_joint_covariance_sign(self):
        m, b = H.metallicity(self.L, self.C, "PP04_N2"), H.balmer_ebv(self.L, self.C)
        self.assertLess(m["grad"] @ self.C @ b["grad"], 0)      # shared Halpha: N2 metallicity and E(B-V) anti-correlate

    def test_covariance_order_and_sulphur_doublet(self):
        m = H.metallicity(self.L, self.C, "D16")
        self.assertAlmostEqual(m["err"], H.metallicity(self.L, self.C.iloc[:, ::-1], "D16")["err"])
        L = self.L.copy()
        L.loc[["SII6716", "SII6731"], ["flux", "err"]] = 0.25, 0.1
        C = pd.DataFrame(np.diag(L.err ** 2), index=L.index, columns=L.index)
        self.assertTrue(np.isfinite(H.metallicity(L, C, "D16")["oh"]))
        C.at["SII6716", "SII6731"] = C.at["SII6731", "SII6716"] = 0.009
        self.assertIn("SII below", H.metallicity(L, C, "D16")["reason"])

    def test_sfr(self):
        z = 0.03
        flux = 10 ** 41.27 / (4 * np.pi * (H.COSMO.luminosity_mpc(z) * H.MPC_CM) ** 2) / 1e-17
        L = self.L.copy()
        L["flux"] = L["flux"] * flux / L.at["Halpha", "flux"]
        L["err"] = L["flux"] / 50
        C = pd.DataFrame(np.diag(L["err"] ** 2), index=NAMES, columns=NAMES)
        self.assertAlmostEqual(H.sfr_halpha(L, C, z, dust=False)["log_sfr"], 0.0, 6)
        r = H.sfr_halpha(L, C, z)
        self.assertAlmostEqual(r["log_sfr"], 0.4 * 0.3 * float(H.k_lambda(6562.8)), 2)
        rng = np.random.default_rng(2)
        ha, hb = (L.at[k, "flux"] + L.at[k, "err"] * rng.normal(size=20000) for k in ("Halpha", "Hbeta"))
        mc = np.log10(ha) + 2.5 / 1.0738 * 0.4 * float(H.k_lambda(6562.8)) * np.log10(ha / hb / 2.86)
        self.assertAlmostEqual(r["err"] / mc.std(), 1.0, delta=0.05)

    def test_sfr_error_does_not_shrink_where_the_dust_is_clipped(self):
        """SYNTHETIC line fluxes just below and just above Case B: one dust term, one error; only the value is clipped."""
        r = {}
        for q in (0.97, 1.03):
            L = self.L.copy()
            L["flux"], L["err"] = [286.0 * q, 50.0, 100.0, 100.0, 30.0, 20.0], 10.0
            r[q] = H.sfr_halpha(L, pd.DataFrame(np.diag(L["err"] ** 2), index=NAMES, columns=NAMES), 0.03)
        self.assertAlmostEqual(r[0.97]["err"] / r[1.03]["err"], 1.0, delta=0.03)
        self.assertGreater(r[0.97]["err"], 0.09)                                       # 2.36 x 10 % x 0.434 from Hbeta alone
        self.assertIn("below Case B", r[0.97]["reason"])
        self.assertLess(r[0.97]["log_sfr_unclipped"], r[0.97]["log_sfr"])
        self.assertEqual(r[1.03]["log_sfr_unclipped"], r[1.03]["log_sfr"])
        self.assertAlmostEqual(r[1.03]["log_sfr"] - r[0.97]["log_sfr_unclipped"], 3.36 * np.log10(1.03 / 0.97), 2)

    def test_d16_is_not_extrapolated_by_its_fifth_power(self):
        L = self.L.copy()
        L["err"] = 1e-3
        for n2ha, n2s2, finite in ((0.3, 1.0, True), (0.10, 0.25, True), (0.01, 0.10, False), (0.005, 0.05, False)):       # y = -0.14, -0.87, -1.53, -1.91
            L.loc["NII6584", "flux"] = n2ha * L.at["Halpha", "flux"]
            L.loc[["SII6716", "SII6731"], "flux"] = 0.5 * L.at["NII6584", "flux"] / n2s2
            m = H.metallicity(L, pd.DataFrame(np.diag(L["err"] ** 2), index=NAMES, columns=NAMES), "D16")
            self.assertEqual(np.isfinite(m["oh"]), finite, m)
            self.assertEqual(m["reason"] == "", finite, m)
            self.assertTrue(np.isfinite(m["index"]))

    def test_halpha_not_observed_is_not_halpha_not_detected(self):
        L = self.L.assign(ew_err=0.1)
        L.loc["Halpha", "flux"] = 0.01
        self.assertEqual(H.classify(L)["bpt"], "NOEM")
        for k in ("Halpha", "NII6584"):
            L.loc[k, ["flux", "err", "ew"]] = np.nan
        c = H.classify(L)
        self.assertEqual((c["bpt"], c["whan"]), ("UNK", "UNK"))

    def test_whan_with_nitrogen_lost_in_the_noise(self):
        """A starburst whose [N II] scatters below zero is not retired; where [N II] could still be strong the class is unknown."""
        L = self.L.copy()
        L.loc["Halpha", "ew"] = 94.0
        for flux in (-0.01, 0.01):
            L.loc["NII6584", "flux"] = flux
            self.assertEqual(H.classify(L)["whan"], "SF")                              # upper limit 0.03 of Halpha
            L.loc["NII6584", "err"] = 1.5
            self.assertEqual(H.classify(L)["whan"], "UNK")
            L.loc["NII6584", "err"] = 0.02
        L.loc["Halpha", "ew"] = 2.0
        self.assertEqual(H.classify(L)["whan"], "RETIRED_OR_PASSIVE")
        self.assertEqual(list(H.whan_class([4.5, 2.0, np.nan], [np.nan] * 3)), ["UNK", "RETIRED_OR_PASSIVE", "UNK"])

    def test_classes(self):
        L = self.L.copy()
        self.assertEqual(H.classify(L)["bpt"], "SF")
        L.loc["NII6584", "flux"], L.loc["OIII5007", "flux"] = 2 * L.at["Halpha", "flux"], 8 * L.at["Hbeta", "flux"]
        self.assertEqual(H.classify(L)["bpt"], "SEY")
        L.loc["OIII5007", "flux"] = 1.0 * L.at["Hbeta", "flux"]
        self.assertEqual(H.classify(L)["bpt"], "LINER")
        L.loc["Halpha", "ew"] = 1.0
        self.assertEqual(H.classify(L)["whan"], "RETIRED_OR_PASSIVE")


class Classes(unittest.TestCase):
    def test_line_classes(self):
        self.assertEqual(list(H.bpt_class([-0.6, -0.2, 0.3, 0.3], [-0.3, 0.0, 1.0, 0.2], [True] * 4, [9] * 4)), ["SF", "COMP", "SEY", "LINER"])
        self.assertEqual(list(H.bpt_class([np.nan] * 3, [np.nan] * 3, [False] * 3, [5, 1, np.nan])), ["WEAK", "NOEM", "UNK"])
        self.assertEqual(list(H.whan_class([1, 10, 4, 10], [-0.5, -0.6, 0.0, 0.0])), ["RETIRED_OR_PASSIVE", "SF", "WAGN", "SAGN"])
        self.assertEqual(list(H.fibre_passive(["retired_or_passive", "retired_or_passive", "sf", ""], [1, 1, 10, np.nan], [1.8, 1.4, 1.2, np.nan])), [1, 0, -1, -9])


class Indices(unittest.TestCase):
    def test_gaps_and_native_resolution(self):
        lam = np.arange(3700., 4301.)
        f, var = np.ones_like(lam), np.full_like(lam, 0.01)
        for fn, missing in ((H.dn4000, (lam >= 4000) & (lam <= 4100)), (H.lick, np.abs(lam - 4102) < 5)):
            self.assertIn("gap", fn(lam[~missing], f[~missing], var[~missing])["reason"])
            self.assertIn("gap", fn(lam, np.where(missing, np.nan, f), var)["reason"])
            same = fn(lam, f, var, op=H.smoothing_operator(lam, 6., 6.))
            self.assertAlmostEqual(same["value"], fn(lam, f, var)["value"])
            self.assertAlmostEqual(same["err"], fn(lam, f, var)["err"])
            self.assertIn("gap", fn(lam, f, var, op=H.smoothing_operator(lam, 6., 5.))["reason"])

    def test_dn4000_exact_and_pulls(self):
        t = synth(lines=dict.fromkeys(NAMES, 0.0), dn=1.6, sn=1e9, trough=0.0)
        lam, f, v, g = H.rest_frame(t, 0.05)
        self.assertAlmostEqual(H.dn4000(lam, f, v, g)["value"], 1.6, 3)
        p = []
        for s in range(200):
            lam, f, v, g = H.rest_frame(synth(lines=dict.fromkeys(NAMES, 0.0), dn=1.6, sn=8, seed=s), 0.05)
            r = H.dn4000(lam, f, v, g)
            p.append((r["value"] - 1.6) / r["err"])
        self.assertTrue(0.85 < np.std(p) < 1.15 and abs(np.mean(p)) < 0.2, (np.mean(p), np.std(p)))

    def test_hdelta_ew_and_error(self):
        for ew in (0.0, 3.0, 6.0):
            lam, f, v, g = H.rest_frame(synth(lines=dict.fromkeys(NAMES, 0.0), sn=1e9, hda=ew, trough=0.0), 0.05)
            self.assertAlmostEqual(H.lick(lam, f, v, "HdA", g)["value"], ew, delta=0.05)
        vals = [H.lick(*H.rest_frame(synth(lines=dict.fromkeys(NAMES, 0.0), sn=10, hda=3.0, seed=s), 0.05)[:3], "HdA") for s in range(200)]
        self.assertAlmostEqual(np.mean([r["err"] for r in vals]) / np.std([r["value"] for r in vals]), 1.0, delta=0.12)

    def test_smoothing_keeps_value_and_exact_error(self):
        lam, f, v, g = H.rest_frame(synth(lines=dict.fromkeys(NAMES, 0.0), sn=10, hda=3.0, seed=1), 0.05)
        op = H.smoothing_operator(lam, 2.6, 6.0)
        a, b = H.lick(lam, f, v, "HdA", g), H.lick(lam, f, v, "HdA", g, op=op)
        self.assertLess(abs(a["value"] - b["value"]), 0.3)
        self.assertLess(b["err"], 1.2 * a["err"])

    def test_sigma_model_round_trip(self):
        A, B = H.SIGMA_RESPONSE["HdA"]
        w = (150 / 200) ** 2
        self.assertAlmostEqual(float(H.sigma_correct(2.0 - w * (A + B * 2.0), 150, "HdA")), 2.0, 10)

    def test_infill_sign(self):
        self.assertGreater(H.hdelta_infill(10.0, 0.2, 5.0), 0)
        self.assertAlmostEqual(H.hdelta_infill(10.0, 0.0, 5.0), 0.259 * 2.0, 10)


class Apertures(unittest.TestCase):
    def test_fibre(self):
        s = 1.5 / H.FWHM
        self.assertAlmostEqual(float(H.fibre_capture(0.0, 1.5, 1.5)), 1 - np.exp(-1.5 ** 2 / (2 * s ** 2)), 6)
        self.assertAlmostEqual(H.fibre_fraction(0.01, 1.0, 1.5, 1.5), float(H.fibre_capture(0.0, 1.5, 1.5)), 2)
        self.assertLess(H.fibre_fraction(10.0, 1.0, 1.5, 1.5), 0.05)
        self.assertAlmostEqual(float(H.fibre_fraction_mag(18.0, 16.0)), 10 ** -0.8, 10)
        self.assertAlmostEqual(float(H.sigma_aperture(200.0, 2.0, 2.0)), 200.0, 10)
        self.assertLess(float(H.sigma_aperture(200.0, 1.0, 4.0)), 200.0)

    def test_cube_aperture(self):
        from astropy.io import fits
        from astropy.wcs import WCS
        w = WCS(naxis=3)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN", "WAVE"], [150.0, 2.0, 6000.0], [32.5, 32.5, 1]
        w.wcs.cdelt, w.wcs.cunit = [-0.2 / 3600, 0.2 / 3600, 1.25], ["deg", "deg", "Angstrom"]
        data = np.ones((40, 64, 64)) * 3.0
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cube.fits"
            hdr = w.to_header()
            hdr["BUNIT"] = "10**(-20)*erg/s/cm**2/Angstrom"
            fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, hdr, name="DATA"), fits.ImageHDU(data * 0 + 0.25, hdr, name="STAT")]).writeto(p)
            cube = H.read_cube(p, "MUSE")
            t = H.extract_aperture(cube, 150.0, 2.0, 1.0)
            cube["hdul"].close()
        self.assertAlmostEqual(t.attrs["coverage"], 1.0, 2)
        self.assertAlmostEqual(t["flux"].iloc[0] / (3.0 * np.pi * 25), 1.0, 2)      # 1" radius = 5 spaxels
        self.assertAlmostEqual(cube["wave_vac"][0], float(H.air_to_vac(6000.0)), 6)
        self.assertEqual(t.attrs["cov_factor"], 1.0)


class Readers(unittest.TestCase):
    def test_slit_fits_wavelengths_match_the_sn_reader(self):
        from astropy.io import fits
        from sncandler import snspec
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "synthetic.fits"
            f = np.linspace(1., 2., 100)
            for ctype, ref, step, unit in (("WAVE", 510., -0.1, "nm"), ("WAVE-LOG", 5.e-7, 1.e-10, "m"), ("LOG-LAM", 3.7, 1.e-4, "")):
                a = fits.PrimaryHDU(f)
                a.header.update(CTYPE1=ctype, CRVAL1=ref, CDELT1=step, CRPIX1=1., CUNIT1=unit)
                fits.HDUList([a, fits.ImageHDU(f / 10, name="SIGMA")]).writeto(p, overwrite=True)
                t, s = H.read_slit(p, "vacuum", error="sigma", fwhm=f), snspec.read_spectrum(p)
                np.testing.assert_allclose(t.wave_vac, s.wave_obs)
                np.testing.assert_allclose(t.flux, s.flux)
                np.testing.assert_allclose(t.ivar, s.err ** -2)
                np.testing.assert_allclose(t.fwhm, s.flux)
                if unit == "nm":
                    np.testing.assert_allclose(H.read_slit(p, "vacuum", error="sigma", wave_unit=10).wave_vac, s.wave_obs)

    def test_negative_sigma_marks_bad_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "synthetic.dat"
            np.savetxt(p, [[4000., -1., 0.2], [4001., 1., -1.], [4002., 1., 0.]])
            t = H.read_slit(p, "vacuum", error="sigma")
            np.testing.assert_allclose(t.ivar, [25., 0., 0.])
            self.assertEqual(t.flux.iloc[0], -1.)

    def test_sdss_and_slit_and_sparcl(self):
        from astropy.io import fits
        n = 500
        loglam = np.log10(4000) + 1e-4 * np.arange(n)
        mask = np.zeros(n, np.int32)
        mask[10] = 1 << 23
        cols = [fits.Column(name=k, format=f, array=a) for k, f, a in (("loglam", "E", loglam), ("flux", "E", np.ones(n)), ("ivar", "E", np.full(n, 4.0)),
                                                                        ("and_mask", "J", mask), ("wdisp", "E", np.ones(n)))]
        spec = fits.BinTableHDU.from_columns([fits.Column(name="Z", format="E", array=[0.05]), fits.Column(name="RUN2D", format="4A", array=["26"])])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "spec.fits"
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols), spec]).writeto(p)
            t = H.read_sdss(p)
            a = Path(d) / "slit.txt"
            np.savetxt(a, np.c_[np.linspace(5000, 6000, 101), np.ones(101), np.full(101, 0.5)], header="lambda flux sigma")
            s = H.read_slit(a, "air", error="sigma", fwhm=5.0)
            j = Path(d) / "sp.json"
            j.write_text(json.dumps(dict(specid=1, wavelength=[4000, 4001], flux=[1, 2], ivar=[1, 1], mask=[0, 8])))
            q = H.read_desi(j, resolution=3000)
            j2 = Path(d) / "sp2.json"
            j2.write_text(json.dumps(dict(targetid=3, wavelength=[4000, 4001], flux=[1, 2], ivar=[1, 1], mask=[0, 0], wave_sigma=[0.7, 0.8])))
            q2 = H.read_desi(j2)
            with self.assertRaises(ValueError):
                H.read_slit(a, "unknown")
        self.assertEqual(t["ivar"].iloc[10], 0.0)
        self.assertAlmostEqual(t["fwhm"].iloc[0], H.FWHM * 4000 * np.log(10) * 1e-4, 4)
        self.assertEqual(t.attrs["fibre_radius"], 1.5)
        self.assertAlmostEqual(s["wave_vac"].iloc[0], float(H.air_to_vac(5000.0)), 6)
        self.assertAlmostEqual(s["ivar"].iloc[50], 4.0, 2)
        self.assertEqual(list(q["ivar"]), [1.0, 0.0])
        self.assertAlmostEqual(q2["fwhm"].iloc[1], 0.8 * H.FWHM, 6)              # SPARCL's per-pixel LSF sigma
        self.assertEqual(q2.attrs["lsf"], "wave_sigma")

    def test_desi_coadd(self):
        from astropy.io import fits
        hd = [fits.PrimaryHDU(), fits.BinTableHDU.from_columns([fits.Column(name="TARGETID", format="K", array=[7, 9])], name="FIBERMAP")]
        k = np.exp(-0.5 * (np.arange(5, -6, -1) / 1.0) ** 2)
        for cam, w0 in zip("BRZ", (3600.0, 5600.0, 7400.0)):
            w = w0 + 0.8 * np.arange(2600)
            R = np.repeat((k / k.sum())[None, :, None], 2, 0) * np.ones((2, 11, w.size))
            hd += [fits.ImageHDU(w, name=f"{cam}_WAVELENGTH"), fits.ImageHDU(np.ones((2, w.size)), name=f"{cam}_FLUX"),
                   fits.ImageHDU(np.ones((2, w.size)), name=f"{cam}_IVAR"), fits.ImageHDU(np.zeros((2, w.size), np.int32), name=f"{cam}_MASK"),
                   fits.ImageHDU(R, name=f"{cam}_RESOLUTION")]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "coadd.fits"
            fits.HDUList(hd).writeto(p)
            t = H.read_desi(p, 9)
        self.assertAlmostEqual(np.nanmedian(t["fwhm"]), H.FWHM * 0.8, 2)
        self.assertEqual(t["ivar"].max(), 2.0)                                    # overlap of two arms: ivar adds


def test_dn4000_ignores_nan_outside_the_bands():
    """read_desi leaves NaN flux where ivar = 0; an empty pixel outside the two bands must not change the index."""
    import numpy as np
    from sncandler import hostspec as hs
    lam = np.arange(3800.0, 4150.0, 1.0)
    flux, var = 1.0 + 0.001 * (lam - 3800.0), np.full(lam.size, 1e-4)
    bad = lam == 3820.0
    out = hs.dn4000(lam, np.where(bad, np.nan, flux), np.where(bad, np.nan, var))
    assert out["reason"] == "" and abs(out["value"] - hs.dn4000(lam, flux, var)["value"]) < 1e-12


def test_mw_dust_follows_the_law_into_the_infrared_and_ultraviolet():
    """The correction was held at its 9090 A value for every redder pixel: 2.6 % too much at 1.035 micron and 7.7 % at 1.5 micron for E(B-V) = 0.1."""
    from sncandler import dustlaw
    w = np.array([1500.0, 2500.0, 3650.0, 6500.0, 9000.0, 9800.0, 10350.0, 15000.0, 19000.0])
    t = H._table(w, np.ones(w.size), np.full(w.size, 4.0), w / 1000, frame_in="vacuum")
    out = H.deredden_mw(t, 0.1)
    want = 10 ** (0.4 * dustlaw.a_lambda(H.vac_to_air(w), 0.1, 3.1, "ccm89"))
    np.testing.assert_allclose(out["flux"], want, rtol=1e-12)
    np.testing.assert_allclose(out["ivar"], 4.0 / want ** 2, rtol=1e-12)
    assert np.isfinite(H.deredden_mw(H._table(np.array([4.0e4, 5.0e4]), np.ones(2), np.ones(2), np.ones(2)), 0.1)["flux"]).all()


def test_line_flux_at_prism_resolution():
    """SYNTHETIC lines through R 100, 150 and 2000: the instrument alone is wider than 600 km/s below R 212, the old limit of the
    line width (R 100: 0.3 of the flux and a ratio [N II]/Halpha 5 times too high, both with small errors)."""
    truth = dict(Halpha=100.0, NII6584=30.0, Hbeta=35.0, OIII5007=40.0)
    for R in (100, 150, 2000):
        t = flat(truth, z=1.0, noise=0.02, fwhm=13000.0 / R, lo=9000.0, hi=14000.0, step=min(10.0, 6500.0 / R), draw=False)
        t["fwhm"] = 13000.0 / R
        L, _ = H.fit_lines(t, 1.0, trough_ew=0.0)
        for n in ("Halpha", "Hbeta", "OIII5007"):
            assert abs(L.at[n, "flux"] / truth[n] - 1) < 0.05, (R, n, L.at[n, "flux"])
        assert abs(L.at["NII6584", "flux"] / 30.0 - 1) < 0.05, (R, L.at["NII6584", "flux"])


if __name__ == "__main__":
    unittest.main()

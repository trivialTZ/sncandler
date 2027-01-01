"""Offline tests of hostspectra (search parsers, fetch, the built-in stellar fit, measure, combine) on SYNTHETIC replies and
SYNTHETIC spectra.  The built-in fit's FSPS grid is not shipped (hostspec.ssp_mini builds it in the cache on first use): the
tests marked NEED run where it already exists and are skipped elsewhere; SyntheticBasis and NoBasis run everywhere, on a
SYNTHETIC grid of made-up templates.  Run: python -m unittest tests/test_hostspectra.py"""
import json, os, re, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import hostspec as H, hostspectra as HS


def _real_basis():
    try:
        return H.ssp_mini(download=False)
    except Exception:                                               # noqa: BLE001  not on this machine
        return None


REAL = _real_basis()
NEED = unittest.skipUnless(REAL, "the FSPS grid is not on this machine: hostspec.ssp_mini() builds it once (15 MB download)")


def synthetic_basis(path):
    """SYNTHETIC SSP grid (not a stellar population model): 13 ages x 4 [M/H] of power-law continua with a 4000 A step and Gaussian
    absorption lines whose depths change with age and metallicity, in the npz layout of ssp_mini()."""
    lam = np.arange(3300.0, 7600.0, 1.0)
    ages, mets = np.array(H.SSP_MINI_AGES), np.array(H.SSP_MINI_METALS)
    T = np.zeros((lam.size, ages.size, mets.size), np.float32)
    balmer, metal = (6562.8, 4861.3, 4340.5, 4101.7, 3970.1, 3889.1), (3933.7, 3968.5, 4304.0, 5175.0, 5270.0, 5335.0, 5892.0)
    for i, a in enumerate(ages):
        la = np.log10(a * 1e9)
        for j, m in enumerate(mets):
            c = (lam / 5500.0) ** (1.2 * (la - 8.7) + 0.5 * m) * np.where(lam < 4000, 1 - 0.12 * np.clip(la - 7.5, 0, 2.6), 1.0)
            db, dm = 0.45 * np.exp(-0.5 * ((la - 8.6) / 0.7) ** 2), 0.12 * np.clip(la - 7.5, 0, 2.6) * 10 ** (0.5 * m)
            for w in balmer:
                c = c * (1 - db * np.exp(-0.5 * ((lam - w) / 5.0) ** 2))
            for w in metal:
                c = c * (1 - dm * np.exp(-0.5 * ((lam - w) / 3.0) ** 2))
            T[:, i, j] = c * (a / 1.0) ** -0.8
    np.savez_compressed(path, lam=lam, templates=T, ages=ages, metals=mets, masses=np.full((ages.size, mets.size), 0.7), fwhm=np.full(lam.size, 2.51, np.float32),
                        source=np.array("SYNTHETIC grid for tests: not a stellar population model"))
    return path


def ssp_spectrum(z=0.05, sigma=120.0, v=40.0, weights=None, sn=40.0, seed=0, lines=None, hb_abs=True, flux_unit=1e-17, fwhm_obs=2.8):
    """SYNTHETIC SDSS-like spectrum from the package's FSPS set: light-weighted mix, Gaussian LOSVD, a tilt, emission lines."""
    lamT, T, lage, zh, mass, fwT, _ = H._basis()
    w = np.zeros(T.shape[1]) if weights is None else np.asarray(weights, float)
    if weights is None:
        w[np.argmin(np.abs(lage - 9.5) + np.abs(zh))] = 0.6
        w[np.argmin(np.abs(lage - 8.6) + np.abs(zh))] = 0.4
    norm = np.median(T[(lamT > 3700) & (lamT < 7000)], axis=0)
    dv = 10.0
    ln = np.arange(np.log(lamT[0]), np.log(lamT[-1]), dv / H.C_KMS)
    c = np.interp(ln, np.log(lamT), (T / norm) @ w)
    from scipy.ndimage import gaussian_filter1d
    inst = np.sqrt(max((fwhm_obs / (1 + z)) ** 2 - fwT ** 2, 0)) / H.FWHM / 5500 * H.C_KMS
    c = gaussian_filter1d(c, np.hypot(sigma, inst) / dv)
    wv = 10 ** np.arange(np.log10(3800), np.log10(9200), 1e-4)
    lam = H.vac_to_air(wv / (1 + z))
    f = np.interp(np.log(lam / (1 + v / H.C_KMS)), ln, c) * 10 * (1 + 0.2 * (lam - 5500) / 3000)
    lo, hi = H._edges(lam)
    truth = {}
    for n, F in (lines or {}).items():
        comps = [(n, F)] + ([("NII6548", F / H.R_NII)] if n == "NII6584" else []) + ([("OIII4959", F / H.R_OIII)] if n == "OIII5007" else [])
        for m, Fm in comps:
            mu = H.LAM[m] * (1 + v / H.C_KMS)
            f = f + Fm * H._gauss_pix(lo, hi, mu, mu * np.hypot(70.0, inst) / H.C_KMS)
        truth[n] = F
    jac = np.gradient(wv) / np.gradient(lam)
    sd = np.interp(5500, lam, f) / sn / jac * np.ones(lam.size)
    flux = f / jac + np.random.default_rng(seed).normal(0, sd)
    t = H._table(wv, flux, 1 / sd ** 2, np.full(wv.size, fwhm_obs), frame_in="vacuum", flux_unit=flux_unit, source="SYNTHETIC")
    t.attrs.update(survey="SYNTHETIC", id=f"s{seed}", kind="fibre", aperture_arcsec=1.5, flux_calibrated=flux_unit is not None)
    return t, truth


@NEED
class Basis(unittest.TestCase):
    def test_basis_is_air_and_small(self):
        self.assertLess(REAL.stat().st_size, 1.5e6)
        lam, T, lage, zh, mass, fw, name = H._basis()
        self.assertEqual(T.shape[1], 52)
        a = np.load(REAL)
        self.assertEqual(H.template_air_lam(a["lam"], a["templates"], a["ages"])[1], "air")
        self.assertEqual(H.template_air_lam(H.air_to_vac(a["lam"]), a["templates"], a["ages"])[1], "vacuum")

    def test_ssp_continuum_recovers_kinematics_and_continuum(self):
        t, _ = ssp_spectrum(sn=60.0, seed=1)
        cont, info = H.ssp_continuum(t, 0.05)
        self.assertTrue(info["ok"])
        self.assertLess(abs(info["v_star"] - 40.0), 15.0)
        self.assertLess(abs(info["sigma_star"] - 120.0), 20.0)
        lam, f, var, good = H.rest_frame(t, 0.05, cont)[:4]
        c = H.rest_frame(t, 0.05, cont)[4]
        m = np.isfinite(c) & (np.abs(lam - 4861.3) < 40)
        self.assertLess(np.median(np.abs(f[m] / c[m] - 1)), 0.04)          # the Hbeta trough is in the model
        self.assertLess(abs(info["lage_lw"] - np.log10(0.6 * 10 ** 9.5 + 0.4 * 10 ** 8.6)), 0.6)

    def test_too_short_range_fails_cleanly(self):
        t, _ = ssp_spectrum()
        cont, info = H.ssp_continuum(t[(t.wave_vac > 6600) & (t.wave_vac < 6900)], 0.05)
        self.assertFalse(info["ok"])
        self.assertTrue(np.isnan(cont).all())


class _Env:
    """Point the built-in fit at another grid file (or at nothing) for the length of a test."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = os.environ.get("SNCANDLER_SSP_MINI")
        os.environ["SNCANDLER_SSP_MINI"] = str(self.value)

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop("SNCANDLER_SSP_MINI", None)
        else:
            os.environ["SNCANDLER_SSP_MINI"] = self.old


class SyntheticBasis(unittest.TestCase):
    def test_agn_halpha_limit_is_not_an_sfr_measurement(self):
        with tempfile.TemporaryDirectory() as d, _Env(synthetic_basis(Path(d) / "synthetic_grid.npz")):
            t, _ = ssp_spectrum(sn=60., seed=3, lines=dict(Halpha=70., NII6584=100., Hbeta=14., OIII5007=100.))
            m = HS.measure(t, z=.05, z_cmb=.05, ebv_mw=0., method="nnls", populations=False, n_draws=0)
        self.assertEqual(m.at[0, "class"], "AGN")
        self.assertTrue(np.isnan(m.at[0, "log_sfr_ha_ap"]))
        self.assertTrue(np.isfinite(m.at[0, "log_sfr_ha_ap_upper"]))
        self.assertEqual(m.at[0, "log_sfr_ha_ap_limit_kind"], "agn_halpha")
        self.assertIn("agn_halpha", [f["code"] for f in m.at[0, "flags"]])
        best = HS.combine(m)
        self.assertNotIn("log_sfr_ha_ap", best.quantity.tolist())
        self.assertIn("ew_ha", best.quantity.tolist())

    def test_fit_and_lines_on_a_synthetic_grid(self):
        with tempfile.TemporaryDirectory() as d, _Env(synthetic_basis(Path(d) / "synthetic_grid.npz")):
            self.assertEqual(H._basis()[1].shape[1], 52)
            F = dict(Halpha=60.0, Hbeta=18.0, NII6584=20.0, OIII5007=8.0)
            t, truth = ssp_spectrum(sn=60.0, seed=3, lines=F)
            cont, info = H.ssp_continuum(t, 0.05)
            self.assertTrue(info["ok"])
            self.assertLess(abs(info["v_star"] - 40.0), 25.0)
            self.assertLess(abs(info["sigma_star"] - 120.0), 35.0)
            m = HS.measure([t], z=0.05, ebv_mw=0.0, method="nnls", n_draws=0).iloc[0]
            self.assertEqual(m["continuum_method"], "nnls")
            # loose: the made-up templates are nearly degenerate, so the trough under a line is known to 5-10 % of the line here;
            # the tests marked NEED hold the real grid to pulls below 0.6
            self.assertLess(abs(m["f_Halpha"] / truth["Halpha"] - 1), 0.15)
            self.assertLess(abs(m["f_Hbeta"] / truth["Hbeta"] - 1), 0.25)


class NoBasis(unittest.TestCase):
    def test_missing_grid_falls_back_and_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            with _Env(synthetic_basis(Path(d) / "synthetic_grid.npz")):
                t, _ = ssp_spectrum(sn=40.0, seed=4, lines=dict(Halpha=60.0, Hbeta=18.0))
            with _Env(Path(d) / "nothing_here.npz"):
                m = HS.measure([t], z=0.05, ebv_mw=0.0, method="auto", templates_file=str(Path(d) / "no_ppxf_file.npz"), populations=False).iloc[0]
        self.assertEqual(m["continuum_method"], "local")
        codes = {(f["code"], f["level"]) for f in m["flags"]}
        self.assertIn(("continuum_failed", "check"), codes)
        self.assertIn(("local_continuum", "bad"), codes)

    def test_class_needs_a_measured_halpha(self):
        c = dict(bpt="NOEM", whan="RETIRED_OR_PASSIVE")
        self.assertEqual(HS._class(c, 0.5, 1.9, None, 0.1), "passive")
        self.assertEqual(HS._class(c, 0.5, 1.9, None, 3.5), "unknown")         # S/N too low to rule out 3 A of emission
        self.assertEqual(HS._class(dict(bpt="SF", whan="SF"), 30.0, 1.2, None, 3.5), "star-forming")


@NEED
class Measure(unittest.TestCase):
    LINES = dict(Halpha=60.0, Hbeta=60.0 / 2.86 / 10 ** (0.4 * 0.2 * 1.0738), NII6584=20.0, OIII5007=8.0, SII6716=9.0, SII6731=7.0)

    def test_lines_after_builtin_starlight(self):
        P = []
        for s in range(6):
            t, truth = ssp_spectrum(lines=self.LINES, sn=40.0, seed=10 + s)
            m = HS.measure([t], z=0.05, ebv_mw=0.0, method="nnls", n_draws=0).iloc[0]
            P.append([(m[f"f_{k}"] - v) / m[f"f_{k}_err"] for k, v in truth.items()])
            self.assertEqual(m["continuum_method"], "nnls")
            self.assertEqual(m["class"], "star-forming")
        P = np.array(P)
        self.assertLess(abs(np.mean(P)), 0.6, P.mean(0))                    # no Hbeta deficit from the stellar trough
        self.assertLess(abs(m["ebv_balmer"] - 0.2), 4 * m["ebv_balmer_err"] + 0.05)
        self.assertTrue(np.isfinite(m["log_sfr_ha_ap"]) and np.isfinite(m["oh_pp04_n2"]))
        for k in ("dn4000", "hda", "hbeta_abs", "mgfe"):
            self.assertTrue(np.isfinite(m[k]) and np.isfinite(m[k + "_err"]), k)

    def test_local_continuum_flags_the_decrement(self):
        t, _ = ssp_spectrum(lines=self.LINES, sn=40.0, seed=3)
        m = HS.measure([t], z=0.05, ebv_mw=0.0, method="local", populations=False).iloc[0]
        self.assertEqual(m["ebv_balmer_flag"], "bad")

    def test_relative_flux_is_flagged(self):
        t, _ = ssp_spectrum(lines=self.LINES, flux_unit=None, seed=4)
        m = HS.measure([t], z=0.05, ebv_mw=0.0, method="nnls", n_draws=0).iloc[0]
        self.assertEqual(m["log_sfr_ha_ap_flag"], "bad")
        self.assertEqual(m["ebv_balmer_flag"], "bad")
        self.assertEqual(m["dn4000_flag"], "check")
        self.assertTrue(np.isfinite(m["log_n2ha"]))

    def test_no_redshift(self):
        t, _ = ssp_spectrum()
        t.attrs.pop("z", None)
        m = HS.measure([t], ebv_mw=0.0, method="nnls").iloc[0]
        self.assertTrue(any(f["code"] == "no_redshift" and f["level"] == "bad" for f in m["flags"]))

    def test_redshift_offset_flagged(self):
        t, _ = ssp_spectrum(v=0.0, sn=60.0, seed=5)
        m = HS.measure([t], z=0.05 + 400 / H.C_KMS * 1.05, ebv_mw=0.0, method="nnls", n_draws=0).iloc[0]
        self.assertTrue(any(f["code"] == "redshift_offset" for f in m["flags"]))

    def test_represents(self):
        self.assertEqual(HS._represents("fibre", 0.3, 8.0, 1.5), "centre")
        self.assertEqual(HS._represents("fibre", 6.0, 0.4, 1.5), "supernova site")
        self.assertEqual(HS._represents("fibre", 6.0, 6.0, 1.5), "off-centre")
        self.assertEqual(HS._represents("aperture", np.nan, np.nan, 15.0), "whole galaxy")


def line_spectrum(lines, z, lo, hi, cont=1.0, noise=0.1, seed=0, draw=True):
    """SYNTHETIC: flat continuum, Gaussian emission lines of observed flux (doublet partners added), white noise (draw=False: quoted only)."""
    w = np.arange(lo, hi, 1.0)
    f = np.full(w.size, cont)
    for n, F in list(lines.items()) + [("NII6548", lines.get("NII6584", 0) / H.R_NII), ("OIII4959", lines.get("OIII5007", 0) / H.R_OIII)]:
        mu = float(H.air_to_vac(H.LAM[n])) * (1 + z)
        f = f + F * H._gauss_pix(w - 0.5, w + 0.5, mu, np.hypot(mu * 70.0 / H.C_KMS, 2.5 / H.FWHM))
    t = H._table(w, f + draw * np.random.default_rng(seed).normal(0, noise, w.size), np.full(w.size, noise ** -2.0), np.full(w.size, 2.5),
                 frame_in="vacuum", flux_unit=1e-17, source="SYNTHETIC")
    t.attrs.update(survey="SYNTHETIC", id=f"s{seed}", kind="fibre", aperture_arcsec=0.75, flux_calibrated=True)
    return t


class LineGaps(unittest.TestCase):
    """What measure says when a line is not observed or not detected (method 'local': no template grid needed)."""
    kw = dict(ebv_mw=0.0, method="local", populations=False)

    def test_sfr_inherits_bad_balmer_flags_and_requires_calibrated_flux(self):
        t = line_spectrum(dict(Halpha=60., NII6584=12., Hbeta=15., OIII5007=15.), 0.02, 4700., 7450., draw=False)
        m = HS.measure(t, z=0.02, **self.kw)
        self.assertEqual(m.at[0, "ebv_balmer_flag"], "bad")
        self.assertEqual(m.at[0, "log_sfr_ha_ap_flag"], "bad")
        self.assertEqual(HS.combine(m, quantities=("log_sfr_ha_ap",)).at[0, "n"], 0)
        for u, flag in ((None, False), (1e-17, "False"), (np.nan, True)):
            t.attrs.update(flux_calibrated=flag, flux_unit=u)
            m = HS.measure(t, z=0.02, **self.kw).iloc[0]
            self.assertFalse(m["flux_calibrated"])
            self.assertTrue(np.isnan(m["log_sfr_ha_ap"]) and np.isnan(m["log_sfr_ha_ap_unclipped"]))
            self.assertTrue(np.isfinite(m["log_n2ha"]))

    def test_a_broad_line_is_named(self):
        """SYNTHETIC broad-line AGN: Halpha of sigma 2500 km/s under narrow lines.  The fluxes were off by a factor of 2 and more without a word."""
        t = line_spectrum(dict(Halpha=100.0, NII6584=30.0, Hbeta=30.0, OIII5007=30.0), 0.05, 4500.0, 7600.0, cont=10.0, noise=0.3)
        quiet = HS.measure([t], z=0.05, z_cmb=0.05, ebv_mw=0.0, method="local", populations=False).iloc[0]
        self.assertNotIn("line_profile", [f["code"] for f in quiet["flags"]])
        w = t["wave_vac"].to_numpy(float)
        mu = float(H.air_to_vac(H.LAM["Halpha"])) * 1.05
        t["flux"] += 2000.0 * H._gauss_pix(*H._edges(w), mu, mu * 2500.0 / H.C_KMS)
        m = HS.measure([t], z=0.05, z_cmb=0.05, ebv_mw=0.0, method="local", populations=False).iloc[0]
        self.assertEqual({f["what"] for f in m["flags"] if f["code"] == "line_profile"}, {"lines", "ew_ha", "log_n2ha", "ebv_balmer"})
        self.assertIn(m["f_Halpha_flag"], ("check", "bad"))

    def test_unusable_or_absent_redshift(self):
        t = line_spectrum({}, 0.03, 4700., 7300.)
        for z, ok in ((None, True), (np.nan, True), ("unknown", True), (0.03, False), (0.03, "False")):
            t.attrs.update(z_archive=z, z_ok=ok)
            m = HS.measure(t, **self.kw)
            self.assertTrue(any(f["code"] == "no_redshift" for f in m.at[0, "flags"]))
            self.assertEqual(HS.combine(m).quantity.size, 0)
        self.assertEqual(HS.measure(t, z=0.03, **self.kw).at[0, "z"], 0.03)

    def test_bad_method_is_not_a_request_for_a_local_fit(self):
        with self.assertRaisesRegex(ValueError, "method"):
            HS.measure([], z=0.03, method="ppfx")

    def test_halpha_outside_the_spectrum_is_not_passive(self):
        m = HS.measure(line_spectrum(dict(Hbeta=30.0, OIII5007=30.0), 0.4, 6000.0, 8800.0), z=0.4, **self.kw).iloc[0]
        self.assertGreater(m["f_Hbeta"] / m["f_Hbeta_err"], 20)
        self.assertEqual((m["class"], m["bpt"], m["whan"]), ("unknown", "UNK", "UNK"))
        self.assertTrue(np.isnan(m["log_sfr_ha_ap"]) and "log_sfr_ha_ap_lower" not in m and "log_sfr_ha_ap_upper" not in m)
        self.assertIn("no_halpha_coverage", [f["code"] for f in m["flags"]])

    def test_metal_poor_gas_is_star_forming_whatever_the_sign_of_the_nitrogen_noise(self):
        for n2, why in ((-0.4, "noise below zero"), (0.4, "noise above zero")):       # both within 1 sigma of zero
            t = line_spectrum(dict(Halpha=60.0, NII6584=n2, Hbeta=21.0, OIII5007=80.0), 0.01, 4750.0, 7000.0, cont=0.7, noise=0.25, draw=False)
            m = HS.measure(t, z=0.01, **self.kw).iloc[0]
            self.assertEqual((m["f_NII6584"] > 0, m["whan"], m["class"]), (n2 > 0, "SF", "star-forming"), why)

    def test_class_words(self):
        noem, weak = dict(bpt="NOEM", whan="UNK"), dict(bpt="WEAK", whan="UNK")
        self.assertEqual(HS._class(noem, 5.0, 1.9, None, 3.0), "unknown")           # not detected, but not measured below 3 A either
        self.assertEqual(HS._class(weak, 30.0, np.nan, None, 1.0), "unknown")       # [N II] could still be that of an AGN
        self.assertEqual(HS._class(dict(bpt="WEAK", whan="RETIRED_OR_PASSIVE"), 1.0, 1.8, None, 0.2), "passive")

    def test_strong_oiii_is_not_called_star_forming_without_nitrogen(self):
        """SYNTHETIC: [N II] lost, or [N II] weak and Hbeta lost.  [O III] / Hbeta 8 at [N II] / Halpha < 0.3 is above the border of star
        formation; 1 is below it, and so is 4 where [N II] is known to be very weak (metal-poor gas)."""
        for hb, n2, o3, noise, word in ((21.0, 0.0, 168.0, 4.0, "unknown"), (21.0, 0.0, 21.0, 4.0, "star-forming"), (21.0, 0.0, 84.0, 0.3, "star-forming"),
                                        (0.0, 18.0, 168.0, 1.5, "unknown"), (0.0, 18.0, 0.0, 1.5, "star-forming")):
            t = line_spectrum(dict(Halpha=60.0, NII6584=n2, Hbeta=hb, OIII5007=o3), 0.01, 4750.0, 7000.0, cont=1.0, noise=noise / 4, draw=False)
            m = HS.measure(t, z=0.01, **self.kw).iloc[0]
            self.assertEqual((m["whan"], m["class"]), ("SF", word), (hb, n2, o3, m["bpt"]))

    def test_dusty_galaxy_gets_a_lower_limit(self):
        """SYNTHETIC, E(B-V) 1.0: Halpha 5 sigma, Hbeta below the noise."""
        ha, z = 30.0, 0.03
        kH, kB = float(H.k_lambda(H.LAM["Halpha"])), float(H.k_lambda(H.LAM["Hbeta"]))
        t = line_spectrum(dict(Halpha=ha, NII6584=0.2 * ha, Hbeta=ha / 2.86 * 10 ** (-0.4 * (kB - kH))), z, 4750.0, 7100.0, noise=2.4, draw=False)
        m = HS.measure(t, z=z, **self.kw).iloc[0]
        truth = H.sfr_halpha(pd.DataFrame(dict(flux=[ha], err=[1.0]), index=["Halpha"]), pd.DataFrame([[1.0]], ["Halpha"], ["Halpha"]), z, dust=False)["log_sfr"] + 0.4 * kH
        self.assertTrue(m["f_Halpha"] / m["f_Halpha_err"] > 3 > m["f_Hbeta"] / m["f_Hbeta_err"])
        self.assertTrue(np.isnan(m["log_sfr_ha_ap"]) and "log_sfr_ha_ap_upper" not in m)
        self.assertTrue(truth - 1.6 < m["log_sfr_ha_ap_lower"] < truth - 1.0)       # below the truth by A(Halpha) and the noise
        self.assertEqual([f["level"] for f in m["flags"] if f["code"] == "hbeta_undetected"], ["check"])
        t = line_spectrum(dict(Halpha=3.0), z, 4750.0, 7100.0, noise=2.4, draw=False)                    # nothing seen: an upper limit
        m = HS.measure(t, z=z, **self.kw).iloc[0]
        self.assertTrue(np.isfinite(m["log_sfr_ha_ap_upper"]) and "log_sfr_ha_ap_lower" not in m)

    def test_no_distance_gives_no_star_formation_rate(self):
        """SYNTHETIC blueshifted galaxy: Halpha is bright, but z <= 0 gives no distance, so neither a rate nor a limit."""
        lines = dict(Halpha=300.0, NII6584=90.0, Hbeta=90.0, OIII5007=40.0)
        for z, z_cmb in ((-0.0008, None), (0.004, -0.0002)):
            m = HS.measure(line_spectrum(lines, z, 4750.0, 7000.0), z=z, z_cmb=z_cmb, **self.kw).iloc[0]
            self.assertEqual(m["class"], "star-forming")
            self.assertTrue(np.isnan(m["log_sfr_ha_ap"]) and np.isnan(m["log_sfr_ha_ap_unclipped"]) and "log_sfr_ha_ap_lower" not in m and "log_sfr_ha_ap_upper" not in m)
            f = [f for f in m["flags"] if f["what"] == "log_sfr_ha_ap"]
            self.assertEqual([x["level"] for x in f if x["code"] == "no_distance"], ["bad"])
            self.assertFalse([x for x in f if "Case B" in x["text"] or "LOWER" in x["text"]])

    def test_hbeta_not_observed_leaves_hdelta_alone(self):
        """A masked Hbeta region: no emission is known to correct HdeltaA for, so it stays the measured one."""
        t = line_spectrum(dict(Halpha=60.0, NII6584=20.0), 0.05, 4100.0, 7200.0)
        m = HS.measure(t.assign(ivar=np.where(np.abs(t.wave_vac / 1.05 - 4880.0) < 90, 0.0, t.ivar)), z=0.05, **self.kw).iloc[0]
        self.assertTrue(np.isnan(m["f_Hbeta"]) and np.isfinite(m["hda_raw"]) and np.isfinite(m["hda"]))
        self.assertEqual(m["hda_infill_status"], "unconstrained")
        self.assertTrue(np.isnan(m["dn4000_hda_raw_cov"]))
        self.assertIn("Hbeta not covered", " ".join(f["text"] for f in m["flags"]))

    def test_flat_continuum_reports_metal_limits_and_coverage(self):
        for hi, state in ((7200., "upper_limit"), (5300., "missing")):
            t = line_spectrum({}, .05, 3900., hi, draw=False)
            m = HS.measure(t, z=.05, **self.kw).iloc[0]
            self.assertEqual(m["mgfe_raw_status"], state)
            if state == "upper_limit":
                self.assertEqual(m["mgfe_raw_lower95"], 0.)
                self.assertGreater(m["mgfe_raw_upper95"], 0.)
                self.assertTrue(np.isfinite(m["mgfe_raw_product_debiased"]))
                self.assertEqual(m["mgfe_raw_flag"], "check")

    def test_raw_index_covariance_and_local_balmer_warning(self):
        t = line_spectrum(dict(Halpha=60., Hbeta=15.), .05, 3900., 7300., draw=False)
        row = HS.measure(t, z=.05, **self.kw).iloc[0]
        self.assertEqual(row["hda_infill_status"], "unreliable")
        self.assertGreater(abs(row["dn4000_hda_raw_cov"]), 0.)
        self.assertLess(abs(row["dn4000_hda_raw_cov"]), row["dn4000_raw_err"] * row["hda_raw_err"])
        self.assertEqual(row["hda_raw_flag"], "check")

    def test_line_ratios_have_errors_and_are_combined(self):
        lines = dict(Halpha=60.0, NII6584=20.0, Hbeta=19.0, OIII5007=10.0)
        m = HS.measure([line_spectrum(lines, 0.05, 4900.0, 7200.0, seed=s) for s in (1, 2)], z=0.05, **self.kw)
        c = HS.combine(m, quantities=("log_n2ha",)).iloc[0]
        self.assertEqual((c["n"], c["flag"] in ("", "note")), (2, True))
        self.assertLess(abs(c["value"] - np.log10(20 / 60)), 0.03)
        self.assertTrue(0.008 < c["err"] < 0.03 and np.isfinite(m["log_o3hb_err"]).all())
        m = HS.measure(line_spectrum(lines | dict(NII6584=0.1), 0.05, 4900.0, 7200.0, seed=2, draw=False), z=0.05, **self.kw).iloc[0]
        self.assertEqual(m["log_n2ha_flag"], "bad")                                                       # a ratio of noise is not combined


class Combine(unittest.TestCase):
    def test_unreported_aperture_stays_separate(self):
        m = pd.DataFrame(dict(survey="SYNTHETIC", id=["a", "b"], represents="centre",
                              aperture_arcsec=[None, "1.5"], ew_ha=[15., 30.], ew_ha_err=1.))
        best = HS.combine(m, quantities=("ew_ha",))
        self.assertEqual(best.apertures.tolist(), [[], [1.5]])
        self.assertEqual(best.value.tolist(), [15., 30.])

    def test_line_flux_uses_one_unit_and_aperture(self):
        """SYNTHETIC: a second instrument reports the same flux in 1e-20 instead of 1e-17 cgs."""
        t = line_spectrum(dict(Halpha=60., NII6584=12.), .02, 6400., 7100., draw=False)
        b = t.assign(flux=t.flux * 1000, ivar=t.ivar / 1e6)
        b.attrs.update(id="scaled", flux_unit=1e-20)
        r = t.copy()
        r.attrs.update(id="relative", flux_calibrated=False)
        c = t.copy()
        c.attrs.update(id="wide", aperture_arcsec=1.5)
        m = HS.measure([t, b, r, c], z=.02, z_cmb=.02, method="local", ebv_mw=0., populations=False)
        np.testing.assert_allclose(m.flux_unit, [1e-17, 1e-20, np.nan, 1e-17])
        self.assertAlmostEqual(m.at[1, "f_Halpha"] / m.at[0, "f_Halpha"], 1000., delta=.01)
        best = HS.combine(m, quantities=("f_Halpha",))
        self.assertEqual(best.n.tolist(), [2, 1])
        self.assertEqual(best.at[0, "contradictions"], [])
        self.assertIn("relative", str(best.at[0, "left_out"]))
        np.testing.assert_allclose(best.flux_unit, 1e-17)
        np.testing.assert_allclose(best.value, m.at[0, "f_Halpha"], rtol=1e-5)
        self.assertAlmostEqual(best.at[0, "err"], m.at[0, "f_Halpha_err"] / np.sqrt(2.), delta=1e-5)

    def test_same_observation_id_without_file_hash(self):
        t = line_spectrum(dict(Halpha=60., NII6584=12.), .02, 6400., 7100., draw=False)
        kw = dict(z=.02, z_cmb=.02, method="local", ebv_mw=0., populations=False)
        m = HS.measure([t, t.copy()], **kw)
        c = HS.combine(m, quantities=("ew_ha",)).iloc[0]
        self.assertEqual(c.n, 1)
        self.assertEqual(len(c.left_out), 1)
        self.assertAlmostEqual(c.err, m.at[0, "ew_ha_err"])
        # Positional keys assigned by separate calls are not observation IDs, even for identical SYNTHETIC data.
        del t.attrs["id"]
        independent = pd.concat([HS.measure(t, **kw), HS.measure(t.copy(), **kw)])
        self.assertEqual(HS.combine(independent, quantities=("ew_ha",)).at[0, "n"], 2)

    def test_duplicate_choice_is_per_quantity_region_and_aperture(self):
        m = pd.DataFrame(dict(survey="SYNTHETIC", id=["a", "b", "c", "d"], content="same",
                              represents=["centre", "centre", "centre", "supernova site"], aperture_arcsec=[1., 1., 2., 1.],
                              ew_ha=[10., 20., 30., 40.], ew_ha_err=1., ew_ha_flag=["bad", "", "", ""],
                              dn4000=[1.3, 1.4, 1.5, 1.6], dn4000_err=[.02, .04, .05, .03]))
        for rows in (m, m.iloc[::-1]):
            c = HS.combine(rows, quantities=("dn4000", "ew_ha"))
            self.assertEqual(sorted(c.loc[c.quantity == "ew_ha", "value"]), [20., 30., 40.])
            d = c[c.quantity == "dn4000"].set_index("represents")
            self.assertEqual(d.at["centre", "used"], ["SYNTHETIC:a"])
            self.assertEqual(d.at["supernova site", "used"], ["SYNTHETIC:d"])
            self.assertEqual(len(d.at["centre", "left_out"]), 2)
            self.assertEqual(d.at["supernova site", "left_out"], [])

    def test_datacentral_combined_and_its_epochs(self):
        """SYNTHETIC Data Central reply: a coadd and both of its inputs are public."""
        base = dict(obs_collection="OzDES DR2", target_name="SYNTHETIC", s_ra=150., s_dec=2., em_min=4.e-7,
                    em_max=8.e-7, em_res_power=1300., em_snr=20., redshift=.02)
        reply = pd.DataFrame([dict(base, dataproduct_subtype=kind, access_url=f"synthetic?IDX={i}")
                              for i, kind in enumerate(("epoch", "combined", "epoch"))])
        a, b = [line_spectrum(dict(Halpha=60., NII6584=12.), .02, 6400., 7100., seed=i) for i in (1, 2)]
        coadd = a.assign(flux=(a.flux + b.flux) / 2, ivar=a.ivar + b.ivar)
        link = pd.DataFrame(dict(semantics=["#this"], access_url=["https://example.org/synthetic.fits"]))
        with mock.patch.object(HS.query, "fetch", return_value=b""), mock.patch.object(HS, "_votable", side_effect=[reply, link, link, link]), \
                mock.patch.object(HS.query, "cache_dir", return_value=Path(".")), mock.patch.object(H, "read_slit", side_effect=[a, coadd, b]):
            rows = HS._datacentral(150., 2., 3.)
            tabs = [HS.fetch(r) for r in rows.itertuples()]
        m = HS.measure(tabs, z_cmb=.02, method="local", ebv_mw=0., populations=False)
        self.assertEqual(len(m), 3)
        for order in (m, m.iloc[::-1]):
            c = HS.combine(order, quantities=("ew_ha",)).iloc[0]
            self.assertEqual(c.used, ["OzDES:SYNTHETIC:combined:1"])
            self.assertEqual(len(c.left_out), 2)
            self.assertAlmostEqual(c.err, m.at[1, "ew_ha_err"])
        m.at[1, "ew_ha_flag"] = "bad"
        self.assertEqual(HS.combine(m, quantities=("ew_ha",)).at[0, "n"], 2)

    def test_no_spectrum_is_an_empty_table(self):
        c = HS.combine(HS.measure([], z=0.02))
        self.assertEqual(len(c), 0)
        self.assertIn("quantity", c)

    def test_weights_contradictions_and_kinds(self):
        m = pd.DataFrame(dict(survey=["SDSS", "DESI", "MaNGA", "X"], id=["a", "b", "c", "d"], represents=["centre", "centre", "supernova site", "centre"],
                              aperture_arcsec=[1.5, 0.75, 1.0, 1.0], dn4000=[1.50, 1.56, 1.2, 9.0], dn4000_err=[0.02, 0.02, 0.05, 0.01],
                              dn4000_flag=["", "", "", "bad"]))
        c = HS.combine(m, quantities=("dn4000",), floor={"dn4000": 0.0}).set_index("represents")
        self.assertAlmostEqual(c.at["centre", "value"], 1.53, 6)
        self.assertEqual(c.at["centre", "n"], 2)
        self.assertGreater(c.at["centre", "err"], 0.02 / np.sqrt(2))          # chi2nu 4.5 raises the error
        self.assertEqual(len(c.at["centre", "contradictions"]), 0)
        self.assertTrue(any("flagged bad" in x for x in c.at["centre", "left_out"]))
        self.assertAlmostEqual(c.at["supernova site", "value"], 1.2)
        m.loc[1, "dn4000"] = 1.70
        c = HS.combine(m, quantities=("dn4000",), floor={"dn4000": 0.0}).set_index("represents")
        self.assertEqual(len(c.at["centre", "contradictions"]), 1)
        self.assertEqual(c.at["centre", "flag"], "check")
        m["content"] = ["h1", "h1", "h3", "h4"]                                  # one file under two names counts once
        c = HS.combine(m, quantities=("dn4000",), floor={"dn4000": 0.0}).set_index("represents")
        self.assertEqual(c.at["centre", "n"], 1)
        self.assertTrue(any("same file as SDSS:a" in x for x in c.at["centre", "left_out"]))

    def test_sfr_combined_per_aperture(self):
        m = pd.DataFrame(dict(survey=["SDSS", "DESI"], id=["a", "b"], represents=["centre", "centre"], aperture_arcsec=[1.5, 0.75],
                              log_sfr_ha_ap=[0.5, 0.1], log_sfr_ha_ap_err=[0.05, 0.05]))
        c = HS.combine(m, quantities=("log_sfr_ha_ap",))
        self.assertEqual(len(c), 2)
        self.assertTrue(all(c.n == 1))


class Search(unittest.TestCase):
    def test_site_incomplete_only_at_halpha(self):
        """SYNTHETIC: losing spaxels only at Halpha must not turn star formation into an AGN classification."""
        from astropy.wcs import WCS
        wcs = WCS(naxis=2)
        wcs.wcs.ctype, wcs.wcs.crval, wcs.wcs.crpix = ["RA---TAN", "DEC--TAN"], [150., 2.], [6., 6.]
        wcs.wcs.cdelt = [-.5 / 3600, .5 / 3600]
        t = line_spectrum(dict(Halpha=50., NII6584=15., Hbeta=14., OIII5007=10.), .02, 4750., 7100., draw=False)
        data = t.flux.to_numpy()[:, None, None] * np.ones((1, 11, 11))
        cube = dict(wcs=wcs, data=data, var=np.full_like(data, .01), fwhm=t.fwhm.to_numpy(), unit=1e-17,
                    instrument="MUSE", id="SYNTHETIC", wave_vac=t.wave_vac.to_numpy(), frame_in="vacuum")
        opts = dict(z=.02, z_cmb=.02, radius_arcsec=1., register=False, method="local", ebv_mw=0., populations=False)
        full = HS.site(cube, 150., 2., **opts)["site"]
        self.assertEqual(full["class"], "star-forming")
        gap = np.abs(cube["wave_vac"] - H.air_to_vac(H.LAM["Halpha"]) * 1.02) < 7.5
        cube["var"][gap, :, 5:] = np.nan
        cube["var"][0] = np.nan                                   # completely masked channel
        cut = H.extract_aperture(cube, 150., 2., 1.)
        self.assertAlmostEqual(cut.completeness.median(), 1.)
        self.assertTrue((cut.flux[gap] > 0.).all())               # raw partial sums retained
        self.assertTrue((cut.ivar[gap] == 0.).all())
        m = HS.site(cube, 150., 2., **opts)
        self.assertIn("incomplete", [f["code"] for f in m["flags"]])
        self.assertEqual(m["site"]["class"], "unknown")
        self.assertTrue(np.isnan(m["site"]["log_n2ha"]))
        self.assertAlmostEqual(m["site"]["f_Hbeta"], full["f_Hbeta"], delta=1.)

    def test_failed_archive_is_not_empty_sky(self):
        with mock.patch.object(HS.query, "fetch", return_value=b"#Table1\nError\nno such column\n"):
            r = HS.search(150., 2., surveys=("SDSS",))
            self.assertIn("SDSS", r.attrs["down"])
        with mock.patch.object(HS.query, "fetch", return_value=b"#Table1\nplate,ra,dec\n"):
            self.assertEqual(HS.search(150., 2., surveys=("SDSS",)).attrs["down"], {})

    def test_sparcl_respects_cache_only(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_CACHE=d), \
                mock.patch.object(HS.query._LOCAL, "cache_only", True, create=True), mock.patch.object(HS.urllib.request, "urlopen") as get:
            get.return_value.__enter__.return_value.read.return_value = b"[]"
            with self.assertRaisesRegex(HS.SourceDown, "cache"):
                HS._post(HS.SPARCL + "/find/", {})
            get.assert_not_called()

    def test_desi_parser_and_fetch(self):
        find = [{"HEADER": {}}, dict(sparcl_id="u1", targetid=7, ra=150.0, dec=2.0, redshift=0.05, redshift_err=1e-5, redshift_warning=0, spectype="GALAXY",
                                       data_release="DESI-DR1", survey="main", program="bright", specprimary=True, healpix=1, wavemin=3600.0, wavemax=9824.0),
                dict(sparcl_id="u2", targetid=8, ra=150.0003, dec=2.0, redshift=0.0, redshift_err=1e-5, redshift_warning=0, spectype="STAR",
                     data_release="DESI-DR1", survey="main", program="bright", specprimary=True, healpix=1, wavemin=3600.0, wavemax=9824.0)]
        w = list(np.linspace(3600, 9824, 50))
        spec = [{"HEADER": {}}, dict(sparcl_id="u1", targetid=7, redshift=0.05, wavelength=w, flux=[1.0] * 50, ivar=[4.0] * 50, mask=[0] * 49 + [2], wave_sigma=[0.7] * 50)]
        with mock.patch.object(HS, "_post", side_effect=[json.dumps(find).encode(), json.dumps(spec).encode()]):
            r = HS._desi(150.0, 2.0, 3.0)
            self.assertEqual(list(r.id), ["u1"])
            t = HS.fetch(r.iloc[0])
        self.assertAlmostEqual(t["fwhm"].iloc[0], 0.7 * H.FWHM, 6)
        self.assertEqual(t["ivar"].iloc[-1], 0.0)
        self.assertEqual(t.attrs["survey"], "DESI")
        self.assertTrue(t.attrs["z_ok"])
        with mock.patch.object(HS, "_post", return_value=json.dumps([spec[0], dict(spec[1], sparcl_id="other")]).encode()):
            with self.assertRaisesRegex(HS.SourceDown, "u1"):
                HS.fetch(r.iloc[0])
        with mock.patch.object(HS, "_sparcl_find", return_value=pd.DataFrame(
                [dict(find[1], specprimary=p) for p in (True, False, "False", "0", None)])):
            self.assertEqual(HS._desi(150., 2., 3.).primary.tolist(), [True, False, False, False, False])

    def test_searches_across_ra_0h(self):
        """SYNTHETIC archives holding one object on either side of RA 0h: every box search finds both."""
        ra = np.array([359.9998, 0.0002, 180.0])
        asked = []

        def sql(cmd, first):
            asked.append(cmd)
            x = "ifura" if first == "plateifu" else "ra"
            cond = cmd.split("WHERE ")[1].replace(x + " ", "x ").replace("ifudec BETWEEN", "y BETWEEN").replace("dec BETWEEN", "y BETWEEN").replace(" AND class <> 'STAR'", "")
            cond = re.sub(r"(\w) BETWEEN (\S+) AND ([\d.]+)", r"(\1 >= \2) & (\1 <= \3)", cond).replace(" OR ", " | ").replace(" AND ", " & ")
            cond = re.sub(r"\(x >= (\S+) \| x <= ([\d.]+)\)", r"((x >= \1) | (x <= \2))", cond)
            n = int(np.sum(eval(cond, dict(x=ra, y=np.full(3, 2.0)))))                       # the text comes from hostspectra
            raise HS.SourceDown(str(n))                                                       # enough: how many rows the archive would send

        def post(url, body, check=None, **k):
            lo, hi = (float(v) for v in next(q for q in body["search"] if q[0] == "ra")[1:])
            return json.dumps([{"HEADER": {}}] + [dict(sparcl_id=f"u{i}", ra=float(r)) for i, r in enumerate(ra) if lo <= r <= hi]).encode()
        with mock.patch.object(HS, "_sql", sql), mock.patch.object(HS, "_post", post):
            for r0 in (0.0, 359.9999, 0.0001):
                for f in (HS._sdss, HS._manga):
                    with self.assertRaisesRegex(HS.SourceDown, "^2$"):
                        f(r0, 2.0, 3.0)
                self.assertEqual(sorted(HS._sparcl_find(r0, 2.0, 3.0).sparcl_id), ["u0", "u1"])
            self.assertEqual(list(HS._sparcl_find(180.0, 2.0, 3.0).sparcl_id), ["u2"])
            with self.assertRaises(HS.SourceDown):
                HS._sdss(150.0, 2.0, 3.6)
        self.assertIn("ra BETWEEN 149.998999 AND 150.001001 AND dec BETWEEN 1.999000 AND 2.001000 AND class", asked[-1])     # names of cached replies

    def test_site_needs_a_distance_or_a_radius(self):
        for z in (0.0, -0.001, np.nan):
            with self.assertRaisesRegex(ValueError, "radius_arcsec"):
                HS.site(dict(survey="MaNGA", kind="ifu", id="1-2", url="x", size_mb=35.0), 150.0, 2.0, z)      # refused before any download

    def test_site_and_centre_have_separate_coverage_and_use_distance_redshift(self):
        from sncandler import starpop
        # SYNTHETIC apertures supplied in place of an IFU cube. A nearby blueshift is not a distance.
        z, z_cmb = -0.0008, 0.002
        t = line_spectrum(dict(Halpha=60., NII6584=12., Hbeta=15., OIII5007=15.), z, 4300., 7100., draw=False)
        t["completeness"] = 1.
        c = t.copy()
        t.attrs["coverage"], c.attrs["coverage"] = .65, 1.
        extracted = dict(site=t, centre=c, ra_used=150., dec_used=2.)
        with mock.patch.object(starpop, "site_spectrum", return_value=extracted):
            m = HS.site(dict(instrument="MUSE", data=None), 150., 2., z, z_cmb=z_cmb, host=(150.01, 2.),
                        register=False, method="local", ebv_mw=0., populations=False)
        self.assertAlmostEqual(m["radius_arcsec"], 1 / HS.sky.COSMO.kpc_per_arcsec(z_cmb))
        self.assertEqual(m["site"]["z"], z)
        self.assertEqual(m["site"]["log_n2ha_flag"], "bad")
        self.assertNotEqual(m["centre"]["log_n2ha_flag"], "bad")
        self.assertNotIn("partial_coverage", [f["code"] for f in m["centre"]["flags"]])
        v = HS.combine(pd.DataFrame([m["site"], m["centre"]]), quantities=("log_n2ha",))
        self.assertEqual(dict(zip(v.represents, v.n)), {"centre": 1, "supernova site": 0})

    def test_datalink_without_file_is_a_service_failure(self):
        link = pd.DataFrame(dict(semantics=["#error"], access_url=[""]))
        with mock.patch.object(HS, "_votable", return_value=link), mock.patch.object(HS.query, "fetch", return_value=b""):
            with self.assertRaises(HS.SourceDown):
                HS.fetch(dict(kind="fibre", survey="GAMA", release="gama", url="synthetic"))

    def test_search_marks_down_and_cube_coverage(self):
        cube = pd.DataFrame([dict(survey="MaNGA", release="DR17", kind="ifu", id="1-2", ra=150.0, dec=2.0, aperture_arcsec=6.25, size_mb=35.0)])
        fib = pd.DataFrame([dict(survey="SDSS", release="DR17", kind="fibre", id="spec", ra=150.0002, dec=2.0, aperture_arcsec=1.5)])

        def down(*a, **k):
            raise HS.SourceDown("example.org: HTTP 503")
        srcs = dict(SDSS=lambda *a, **k: HS._rows(fib.copy()), MaNGA=lambda *a, **k: HS._rows(cube.copy()), DESI=down)
        with mock.patch.dict(HS.SOURCES, srcs, clear=True):
            r = HS.search(150.0, 2.0, sn=(150.0 + 4 / 3600, 2.0))
            self.assertIn("DESI", r.attrs["down"])
            self.assertEqual(set(r.survey), {"SDSS", "MaNGA"})
            self.assertTrue(bool(r.set_index("survey").at["MaNGA", "covers_sn"]))
            r = HS.search(150.0, 2.0, sn=(150.0 + 9 / 3600, 2.0))
            self.assertFalse(bool(r.set_index("survey").at["MaNGA", "covers_sn"]))
        with self.assertRaises(ValueError):
            HS.fetch(HS._rows(cube.copy()).iloc[0])                        # a cube needs max_mb

    def test_votable_parsers(self):
        STAR = ' arraysize="*"'
        vot = ('<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE type="results">'
               '<INFO name="QUERY_STATUS" value="OK"/><TABLE>' + "".join(f'<FIELD name="{n}" datatype="{d}"{STAR if d == "char" else ""}/>' for n, d in (
                   ("obsid", "long"), ("ra", "double"), ("dec", "double"), ("class", "char"), ("z", "double"), ("z_err", "double"), ("snrr", "double"))) +
               '<DATA><TABLEDATA><TR><TD>123</TD><TD>150.0</TD><TD>2.0</TD><TD>GALAXY</TD><TD>0.05</TD><TD>0.0001</TD><TD>12</TD></TR>'
               '<TR><TD>124</TD><TD>150.0001</TD><TD>2.0</TD><TD>STAR</TD><TD>0.0</TD><TD>0.0001</TD><TD>30</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>').encode()
        with mock.patch.object(HS.query, "fetch", return_value=vot):
            r = HS._lamost(150.0, 2.0, 3.0)
        self.assertEqual(list(r.id), ["123"])
        self.assertFalse(bool(r.flux_calibrated.iloc[0]))
        self.assertTrue(r.url.iloc[0].endswith("/spectrum/fits/123"))


class Readers(unittest.TestCase):
    def test_no_download_applies_to_spectral_templates(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_CACHE=d, SNCANDLER_TEMPLATES="",
                                                                SNCANDLER_NO_DOWNLOAD="1"), mock.patch.object(HS.query, "fetch") as get:
            get.return_value = b""
            with self.assertRaisesRegex(FileNotFoundError, "NO_DOWNLOAD"):
                HS.templates("emiles", download=True)
            get.assert_not_called()

    def test_read_lamost_bintable(self):
        from astropy.io import fits
        w = np.linspace(3700, 9000, 100)
        cols = [fits.Column(name=k, format="100E", array=a[None]) for k, a in (("FLUX", np.ones(100)), ("IVAR", np.full(100, 2.0)),
                                                                               ("WAVELENGTH", w), ("ANDMASK", np.r_[np.zeros(99), 1.0]))]
        h = fits.PrimaryHDU()
        h.header["OBSID"], h.header["Z"] = 5, 0.03
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "l.fits"
            fits.HDUList([h, fits.BinTableHDU.from_columns(cols)]).writeto(p)
            t = H.read_lamost(p)
        self.assertEqual(t["ivar"].iloc[-1], 0.0)
        self.assertIsNone(t.attrs["flux_unit"])
        self.assertAlmostEqual(t["fwhm"].iloc[0], 3700 / 1800.0, 6)

    def test_templates_message(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_CACHE=d, SNCANDLER_TEMPLATES=""):
            with self.assertRaises(FileNotFoundError) as e:
                HS.templates("emiles")
            self.assertIn("13.4 MB", str(e.exception))


class Total(unittest.TestCase):
    row = {"log_sfr_ha_ap": 0.0, "log_sfr_ha_ap_err": 0.05, "class": "star-forming", "ew_ha": 10.0, "oh_pp04_o3n2": 8.6, "oh_pp04_o3n2_err": 0.02,
           "oh_pp04_n2": 8.7, "oh_pp04_n2_err": 0.02}

    def test_fibre_to_total_scales_and_flags(self):
        cal = dict(a=0.1, b=1.0, c=-1.0, d=-0.5, a_x=0.2, b_x=0.5, s0=0.2, s1=0.0, s0_x=0.3, s1_x=0.0, f_min=0.05, oh_a=0.0, oh_b=-0.1, oh_s=0.05)
        o = HS.fibre_to_total(self.row, 0.1, colour_out=0.5, r_ap_over_re=0.5, cal=cal)
        self.assertAlmostEqual(o["log_sfr_total"], 0.1 + 1.0 - 0.5 - 0.5, 6)
        self.assertGreater(o["log_sfr_total_err"], 0.2)
        self.assertAlmostEqual(o["oh_re"], 8.55, 6)
        self.assertEqual(o["log_sfr_total_flag"], "")
        o = HS.fibre_to_total(self.row, 0.1, cal=cal)                                      # no colour: light fraction only
        self.assertAlmostEqual(o["log_sfr_total"], 0.2 + 0.5, 6)
        self.assertEqual(o["log_sfr_total_flag"], "check")
        self.assertEqual(HS.fibre_to_total(self.row, 0.02, colour_out=0.5, cal=cal)["log_sfr_total_flag"], "bad")
        self.assertEqual(HS.fibre_to_total(dict(self.row, **{"class": "AGN"}), 0.2, colour_out=0.5, cal=cal)["log_sfr_total_flag"], "bad")
        self.assertEqual(HS.fibre_to_total(dict(self.row, log_sfr_ha_ap=np.nan), 0.2, colour_out=0.5, cal=cal)["log_sfr_total_flag"], "bad")
        self.assertEqual(HS.fibre_to_total(self.row, 0.2, colour_out=0.5, cal=cal)["oh_re_flag"], "check")      # no R_e given

    def test_sdss_mirror_that_answered_last_goes_first(self):
        calls = []

        def fake(url, *a, **k):
            calls.append(url.split("/")[2])
            if "data.sdss.org" in url:
                raise HS.SourceDown("data.sdss.org: timed out")
            return b"SIMPLE"
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, SNCANDLER_CACHE=d), mock.patch.object(HS.query, "fetch", fake), \
                mock.patch.object(HS, "_SAS_ORDER", list(HS.SDSS_SAS)):
            HS._sas("/a.fits", 5); HS._sas("/b.fits", 5)
        self.assertEqual(calls, ["data.sdss.org", "dr17.sdss.org", "dr17.sdss.org"])


if __name__ == "__main__":
    unittest.main()

"""Offline tests of hostspectra (search parsers, fetch, the built-in stellar fit, measure, combine) on SYNTHETIC replies and
SYNTHETIC spectra.  The built-in fit's FSPS grid is not shipped (hostspec.ssp_mini builds it in the cache on first use): the
tests marked NEED run where it already exists and are skipped elsewhere; SyntheticBasis and NoBasis run everywhere, on a
SYNTHETIC grid of made-up templates.  Run: python -m unittest tests/test_hostspectra.py"""
import json, os, sys, tempfile, unittest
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


class Combine(unittest.TestCase):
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
        with mock.patch.object(HS, "_sparcl_find", return_value=pd.DataFrame(
                [dict(find[1], specprimary=p) for p in (True, False, "False", "0", None)])):
            self.assertEqual(HS._desi(150., 2., 3.).primary.tolist(), [True, False, False, False, False])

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

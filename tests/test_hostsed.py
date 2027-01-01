"""Offline tests of hostsed: unit conversions, the one-conversion-once ledger, catalogue readers on SYNTHETIC rows, and the
grid fit on SYNTHETIC galaxies of known answer.  No network.  Run: python -m unittest discover -s tests"""
import json, math, sys, unittest
from unittest import mock
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sncandler import hostsed as H


class Units(unittest.TestCase):
    def test_invalid_measurements_never_enter_the_likelihood(self):
        x = np.ma.array([2., 3.], mask=[0, 1])
        for val in (H.nmgy_to_ujy(x), H.abmag_to_ujy(x), H.sdss_asinh_to_ujy(x, .02, "r")[0]):
            self.assertTrue(np.isnan(val[1]))
        t, _ = H.combine([H.Measurement("decam_g", pd.NA, 1., "LS", "total"),
                          H.Measurement("decam_r", np.ma.masked, 1., "LS", "total"),
                          H.Measurement("galex_fuv", np.nan, np.nan, "UV", "limit", status="limit", limit=-1.)], .02)
        self.assertFalse(t.fit.any())
        with self.assertRaisesRegex(ValueError, "floor"):
            H.combine([H.Measurement("decam_g", -1., 1., "LS", "total")], .02, floors={"decam_g": -.1})

    def test_nanomaggies_keep_negative(self):
        f, e = H.nmgy_to_ujy([1.0, -2.0], [4.0, 0.0])
        np.testing.assert_allclose(f, [3.631, -7.262])
        self.assertAlmostEqual(e[0], 3.631 / 2)
        self.assertTrue(np.isnan(e[1]))

    def test_abmag(self):
        f, e = H.abmag_to_ujy(23.9, 0.1)
        self.assertAlmostEqual(float(f), 1.0)
        self.assertAlmostEqual(float(e), 0.1 * math.log(10) / 2.5)

    def test_sdss_asinh(self):
        f, _ = H.sdss_asinh_to_ujy(15.0, 0.01, "r")             # bright: asinh = Pogson
        self.assertAlmostEqual(float(f) / (3631e6 * 10 ** (-0.4 * 15)), 1.0, places=7)
        m0 = -math.log(H.SDSS_SOFTENING["u"]) * 2.5 / math.log(10)   # the asinh magnitude of zero flux
        f0, e0 = H.sdss_asinh_to_ujy(m0, 0.1, "u")
        self.assertAlmostEqual(float(f0), 0.0, places=6)
        self.assertGreater(float(e0), 0)
        fn, _ = H.sdss_asinh_to_ujy(m0 + 0.5, 0.1, "u")          # fainter than zero flux: negative, kept
        self.assertLess(float(fn), 0)

    def test_colour_transfer(self):
        F, E = H.colour_transfer_total(2.0, 4.0, 10.0, 0.2, 0.0, 0.0)
        self.assertAlmostEqual(F, 5.0)
        self.assertAlmostEqual(E, 10.0 / 4.0 * 0.2)
        self.assertAlmostEqual(H.colour_transfer_total(-1.0, 4.0, 10.0, 0.2, 0.1, 0.1)[0], -2.5)
        self.assertTrue(np.isnan(H.colour_transfer_total(1.0, 0.0, 10.0)[0]))


class Ledger(unittest.TestCase):
    def test_released_transmission_wins(self):
        T, L = H.combine([H.Measurement("decam_r", 100.0, 1.0, "LS", "tractor", mw_transmission=0.8)], ebv_sfd=0.5)
        self.assertAlmostEqual(T.flux[0], 125.0)
        self.assertEqual(L[0]["mw"]["kind"], "released_transmission")

    def test_coefficient_and_ab_offset_once(self):
        T, L = H.combine([H.Measurement("sdss_u", 10.0, 1.0, "SDSS", "model", None, -0.04)], ebv_sfd=0.1)
        self.assertAlmostEqual(T.flux[0], 10.0 * 10 ** (0.4 * 0.04) / 10 ** (-0.4 * 4.239 * 0.1), places=10)
        self.assertAlmostEqual(L[0]["ab_offset_mag"], -0.04)
        T, _ = H.combine([H.Measurement("galex_nuv", 10.0, 1.0, "GALEX", "auto")], ebv_sfd=0.1)
        self.assertAlmostEqual(T.flux[0], 10.0 * 10 ** (0.4 * 6.62 * 0.1), places=10)
        T, _ = H.combine([H.Measurement("2mass_ks", 10.0, 1.0, "XSC", "ext", None, 1.84)], ebv_sfd=0.0)
        self.assertAlmostEqual(T.flux[0], 10.0 * 10 ** (-0.4 * 1.84), places=10)

    def test_floor_negative_limit_duplicate(self):
        T, _ = H.combine([H.Measurement("wise_w2", -5.0, 3.0, "LS", "tractor", 1.0)], 0.0)
        self.assertEqual(T.flux[0], -5.0)
        self.assertAlmostEqual(T.err_total[0], math.hypot(3.0, 0.05 * 5.0))
        T, _ = H.combine([H.Measurement("galex_fuv", np.nan, np.nan, "GALEX", "limit", status="limit", limit=2.0)], ebv_sfd=0.1)
        self.assertEqual(T.status[0], "limit")
        self.assertAlmostEqual(T.err_total[0], 2.0 * 10 ** (0.4 * 6.793 * 0.1))
        with self.assertRaises(ValueError):
            H.combine([H.Measurement("galex_nuv", 1, 1, "a", "x", 1.0), H.Measurement("galex_nuv", 2, 1, "b", "x", 1.0)], 0.0)
        T, _ = H.combine([H.Measurement("decam_g", np.nan, 1, "LS", "x", 1.0), *H.missing(["sdss_u"], "source_down", "SDSS")], 0.0)
        self.assertEqual(list(T.status), ["dropped_nonfinite", "source_down"])
        self.assertFalse(T.fit.any())

    def test_w3_w4_recorded_not_fitted(self):
        T, _ = H.combine([H.Measurement("wise_w3", 10, 1, "LS", "x", 1.0), H.Measurement("wise_w1", 10, 1, "LS", "x", 1.0)], 0.0)
        self.assertEqual(list(T.fit), [False, True])

    def test_json_round_trip(self):
        T, L = H.combine([H.Measurement("decam_r", 100.0, 1.0, "LS", "tractor", 0.9)], 0.02)
        p = H.Photometry(T, L, {"warnings": []}, {"ra": 1.0})
        q = H.Photometry.from_json(p.to_json())
        self.assertAlmostEqual(q.table.flux[0], p.table.flux[0])
        self.assertEqual(q.ledger[0]["mw"]["kind"], "released_transmission")


class Readers(unittest.TestCase):
    def test_tractor_south_north(self):
        row = {"release": 10000, "flux_g": 1.0, "flux_ivar_g": 1.0, "mw_transmission_g": 0.9, "nobs_g": 2, "flux_i": 0.0, "flux_ivar_i": 0.0,
               "flux_w1": 3.0, "flux_ivar_w1": 4.0, "mw_transmission_w1": 0.99, "nobs_w1": 10}
        m = H.tractor_measurements(row, bands=("g", "i", "w1"))
        self.assertEqual([(x.band, x.status) for x in m], [("decam_g", "ok"), ("decam_i", "no_data"), ("wise_w1", "ok")])
        self.assertAlmostEqual(m[2].err, 3.631 / 2)
        n = H.tractor_measurements(dict(row, release=9011), bands=("g", "i", "w1"))
        self.assertEqual([x.band for x in n], ["bass_g", "wise_w1"])          # no i band in the north
        self.assertEqual(H.tractor_measurements(dict(row, release=9010), bands=("g",))[0].band, "decam_g")      # DR9 south is DECam
        self.assertEqual(H.tractor_measurements(dict(row, release=8001), bands=("g",))[0].band, "bass_g")

    def test_sga_colour_scaled_to_cog(self):
        ell = {"FLUX_AP04_R": 100.0, "FLUX_ERR_AP04_R": 0.1, "COG_MTOT_R": 22.5 - 2.5 * np.log10(125.0), "COG_MTOT_ERR_R": 0.15,
               "MW_TRANSMISSION_R": 0.9, "FLUX_AP04_G": 50.0, "FLUX_ERR_AP04_G": 0.2, "MW_TRANSMISSION_G": 0.85}
        m, info = H.sga_measurements(ell, False)
        f = {x.band: x.flux for x in m}
        self.assertAlmostEqual(info["norm_scale"], 1.25)
        self.assertAlmostEqual(f["decam_g"] / f["decam_r"], 0.5)
        self.assertAlmostEqual(info["norm_mag_err"], 0.15)
        self.assertEqual(H.sga_measurements(dict(ell, COG_MTOT_ERR_R=0.45), False)[1]["norm_mode"], "aperture_fallback")

    def test_sdss_u_rule_and_transfer(self):
        self.assertEqual(H.sdss_u_rule("SGA2025", 5.0, 0.3), (False, "sga_aperture_photometry"))
        self.assertEqual(H.sdss_u_rule("LS", 25.0, 0.3), (False, "large_host"))
        self.assertEqual(H.sdss_u_rule("LS", 5.0, 2.5), (False, "sdss_sep"))
        self.assertEqual(H.sdss_u_rule("LS", 5.0, np.nan), (False, "no_sdss_match"))
        self.assertEqual(H.sdss_u_rule("LS", 5.0, 0.3), (True, "ok"))
        anchor = H.Measurement("decam_r", 80 * 3.631, 3.631, "LS", "tractor", 0.92)
        row = {"modelFlux_u": 2.0, "modelFluxIvar_u": 25.0, "modelFlux_r": 20.0, "modelFluxIvar_r": 400.0}
        u = H.sdss_measurements(row, anchor)[0]
        T, _ = H.combine([u], 0.03)
        self.assertAlmostEqual(T.flux[0], 80 * 3.631 * 0.1 * 10 ** (0.4 * 0.04) / 10 ** (-0.4 * 4.239 * 0.03), places=6)

    def test_galex_deepest_visit_limit_and_cover(self):
        tab = pd.DataFrame(dict(ra=[10.0, 10.0, 10.01], dec=[0.0, 0.0, 0.0], survey=["AIS", "MIS", "AIS"], fov_radius=[0.3, 0.3, 0.3],
                                nuv_flux=[10.0, 12.0, 5.0], nuv_fluxerr=[2.0, 1.0, 1.0], nuv_exptime=[150.0, 1500.0, 150.0], nuv_artifact=[0, 0, 0],
                                fuv_flux=[-999.0, -999.0, 3.0], fuv_fluxerr=[-999.0, -999.0, 1.0], fuv_exptime=[0.0, 0.0, 150.0], fuv_artifact=[0, 0, 0]))
        m = {x.band: x for x in H.galex_measurements(tab, 10.0, 0.0)}
        self.assertEqual((m["galex_nuv"].flux, m["galex_nuv"].flags["survey"]), (12.0, "MIS"))
        self.assertEqual(m["galex_fuv"].status, "limit")                  # observed (a neighbour is detected), no source here
        self.assertGreater(m["galex_fuv"].limit, 0)
        bad = tab.assign(nuv_artifact=[0, 4, 0])                            # an artifact-flagged visit is not used
        self.assertEqual({x.band: x for x in H.galex_measurements(bad, 10.0, 0.0)}["galex_nuv"].flux, 10.0)
        self.assertEqual({x.status for x in H.galex_measurements(None, 10.0, 0.0)}, {"not_covered"})

    def galex(self, rows, **kw):
        """SYNTHETIC GALEX rows (sep arcsec, nuv flux, nuv artifact, fuv flux, fuv exposure[, deg from the tile centre]) of one visit around (10, 0)."""
        sep, nuv, art, fuv, tfuv, fov = (np.array(x, float) for x in zip(*((*r, 0.3)[:6] for r in rows)))
        n = len(rows)
        tab = pd.DataFrame(dict(ra=10.0 + sep / 3600, dec=0.0, survey="AIS", fov_radius=fov, nuv_flux=nuv, nuv_fluxerr=1.0, nuv_exptime=100.0, nuv_artifact=art,
                                fuv_flux=fuv, fuv_fluxerr=np.where(fuv > -900, 1.0, -999.0), fuv_exptime=tfuv, fuv_artifact=0.0), index=range(n))
        return {x.band: x for x in H.galex_measurements(tab, 10.0, 0.0, **kw)}

    def test_galex_exposed_without_any_detection_is_a_limit(self):
        """SYNTHETIC: every source of the field is seen in the NUV only (FUV flux -999), but the FUV was exposed for 96 s."""
        m = self.galex([(0.3, 50.0, 0, -999.0, 96.0), (60.0, 20.0, 0, -999.0, 96.0)])["galex_fuv"]
        self.assertEqual(m.status, "limit")
        self.assertEqual(m.flags["exptime"], 96.0)
        self.assertAlmostEqual(m.limit, H.galex_limit("galex_fuv", 96.0))
        self.assertEqual(self.galex([(0.3, 50.0, 0, -999.0, 0.0)])["galex_fuv"].status, "not_covered")       # FUV detector off

    def test_galex_flagged_source_is_not_a_limit(self):
        """SYNTHETIC: a 70 microJy source at the position with a bad artifact flag was seen: no flux, but no 2 microJy limit either."""
        m = self.galex([(0.3, 70.0, 256, -999.0, 0.0), (60.0, 20.0, 0, -999.0, 0.0)])["galex_nuv"]
        self.assertEqual(m.status, "rejected")
        self.assertIn("256", m.flags["why"])
        T, _ = H.combine([m], 0.0)
        self.assertFalse(T.fit[0])

    def test_galex_source_outside_the_cuts_is_not_a_limit(self):
        """SYNTHETIC: a 100 microJy source on the galaxy at the edge of its tile, or one 4.4" away (less than the PSF), was seen."""
        far = (60.0, 20.0, 0, -999.0, 0.0)
        for row in ((0.3, 100.0, 0, -999.0, 0.0, 0.57), (4.4, 100.0, 0, -999.0, 0.0)):
            for rows in ([row, far], [far, row]):
                m = self.galex(rows)["galex_nuv"]
                self.assertEqual(m.status, "rejected")
                self.assertIn("100 microJy", m.flags["why"])
        self.assertEqual(self.galex([(0.3, 100.0, 0, -999.0, 0.0, 0.57)])["galex_nuv"].status, "rejected")       # no other row: not 'not_covered'
        # a source fainter than 3 sigma does not contradict the limit, and one 12" away is another object
        for row in ((4.4, 1.0, 0, -999.0, 0.0), (12.0, 100.0, 0, -999.0, 0.0)):
            self.assertEqual(self.galex([row, far])["galex_nuv"].status, "limit")

    def test_galex_nearest_detection_of_the_visit(self):
        """SYNTHETIC: nucleus and knot of a galaxy with r_half 12" in one visit: the nucleus is taken in either table order."""
        rows = [(5.0, 5.0, 0, -999.0, 0.0), (0.3, 100.0, 0, -999.0, 0.0)]
        for r in (rows, rows[::-1]):
            m = self.galex(r, size_arcsec=12.0)["galex_nuv"]
            self.assertEqual(m.flux, 100.0)
            self.assertAlmostEqual(m.flags["pieces_flux_frac"], 0.05)
        self.assertEqual(self.galex(rows[:1], size_arcsec=12.0)["galex_nuv"].flags["pieces_flux_frac"], 0.0)       # it is not its own piece

    def test_twomass_and_ps1(self):
        t = H.twomass_measurements({"J.ext": 12.0, "e_J.ext": 0.02, "H.ext": np.nan, "e_H.ext": np.nan, "K.ext": 11.0, "e_K.ext": 0.05})
        self.assertEqual([(x.band, x.status) for x in t], [("2mass_j", "ok"), ("2mass_h", "no_data"), ("2mass_ks", "ok")])
        self.assertAlmostEqual(t[0].ab_offset, 0.894)
        p = H.ps1_measurements({"gKronMag": 17.0, "gKronMagErr": 0.01}, "gr")
        self.assertEqual([(x.band, x.status) for x in p], [("ps1_g", "ok"), ("ps1_r", "no_data")])


class Assembly(unittest.TestCase):
    """SYNTHETIC survey replies with a missing r flux, a failed dust service and a large-host routing error."""

    def tractor(self):
        return pd.DataFrame([dict(ra=30., dec=10., type="EXP", shape_r=1., shape_e1=.1, shape_e2=0., sersic=1.,
                                  flux_g=10., flux_ivar_g=25., mw_transmission_g=.8, flux_r=0., flux_ivar_r=0.,
                                  release=9010, ls_id=9907736875173635, sep=.15)])

    def test_explicit_ls_id_prevents_position_only_folding(self):
        t = self.tractor()
        t.loc[0, ["flux_r", "flux_ivar_r"]] = [5., 25.]
        other = t.assign(ls_id=t.ls_id + 1, flux_r=100., dec=10.0002, sep=.72)
        rows = pd.concat([t, other], ignore_index=True)
        with mock.patch.object(H, "_ls_rows", return_value=rows):
            by_position = H.assemble(30., 10., .2, sources="ls", ebv_sfd=.02)
            pinned = H.assemble(30., 10., .2, sources="ls", ls_id=str(t.ls_id[0]), ebv_sfd=.02)
            second = H.assemble(30., 10., .2, sources="ls", ls_id=other.ls_id[0], ebv_sfd=.02)
        self.assertEqual(by_position.host["ls_id"], other.ls_id[0])
        self.assertEqual(pinned.host["ls_id"], t.ls_id[0])
        self.assertEqual(second.host["ls_id"], other.ls_id[0])
        self.assertNotIn("folded_from_sep_arcsec", pinned.checks)
        self.assertAlmostEqual(pinned.table.set_index("band").loc["decam_r", "flux"], 5. * 3.631 / (10**(-.4*H.mw_coefficient("decam_r")*.02)))

    def test_explicit_ls_id_requires_one_exact_nearby_source(self):
        t = self.tractor()
        for rows in (pd.DataFrame(), t.assign(ls_id=t.ls_id+1), pd.concat([t, t],ignore_index=True), t.assign(type="DUP"),
                     t.assign(sep=5., dec=10.0014), t.drop(columns="ls_id"), t.assign(ls_id=t.ls_id.astype(float))):
            with self.subTest(cols=list(rows)), mock.patch.object(H, "_ls_rows", return_value=rows), \
                    mock.patch.object(H, "galex_catalog", side_effect=AssertionError("must not measure a different galaxy")):
                p = H.assemble(30., 10., .1, sources=("ls", "galex"), ls_id=t.ls_id[0])
            self.assertTrue(p.checks["bad"])
            self.assertFalse(p.table.fit.any())
            self.assertEqual(p.checks["flags"][0]["code"], "ls_identity")
            self.assertFalse(p.host)
        for value in (float(t.ls_id[0]), 2.1, True, "1.4", "nan", -1):
            with self.assertRaisesRegex(ValueError, "ls_id"), mock.patch.object(H, "_ls_rows", side_effect=AssertionError):
                H.assemble(30., 10., .1, sources="ls", ls_id=value)

    def test_explicit_ls_id_archive_down(self):
        with mock.patch.object(H, "_ls_rows", side_effect=H.query.SourceDown("SYNTHETIC")):
            p = H.assemble(30., 10., .2, sources="ls", ls_id=4)
        self.assertTrue(p.checks["bad"])
        self.assertTrue(p.table.status.eq("source_down").all())

    def test_explicit_ls_id_cannot_switch_to_offset_atlas_galaxy(self):
        from sncandler import bigphot
        t = self.tractor()
        g = dict(ra=30., dec=10.005, a25=60.)
        with mock.patch.object(H, "_ls_rows", return_value=t), mock.patch.object(bigphot, "galaxy", return_value=g), \
                mock.patch.object(bigphot, "assemble", side_effect=AssertionError("different galaxy")):
            p = H.assemble(30., 10., .015, sources="ls", ls_id=t.ls_id[0])
        self.assertEqual(p.host["ls_id"], t.ls_id[0])
        self.assertTrue(p.checks["warnings"])

    def test_forced_images_do_not_silently_switch_to_catalogue_photometry(self):
        from sncandler import bigphot
        with mock.patch.object(bigphot, "galaxy", return_value=None), mock.patch.object(H, "_ls_rows", return_value=self.tractor()):
            ph = H.assemble(30., 10., .01, large="always", ebv_sfd=.02, sources=("ls",))
        self.assertEqual(ph.checks["method"], "bigphot")
        self.assertTrue(ph.checks["bad"])
        self.assertFalse(ph.table.fit.any())

    def test_partial_optical_and_explicit_fit_switches(self):
        p = pd.DataFrame([dict(ra=30., dec=10., gKronMag=17., gKronMagErr=.02, rKronMag=16.5, rKronMagErr=.02)])
        x = pd.DataFrame([{"J.ext": 12., "e_J.ext": .03, "_r": .1}])
        with mock.patch.object(H, "_ls_rows", return_value=self.tractor()), mock.patch.object(H, "ps1_kron", return_value=p), \
                mock.patch.object(H.query, "vizier", return_value=x):
            ph = H.assemble(30., 10., .2, sources=("ls", "ps1", "2mass"), ebv_sfd=.02,
                            use_2mass=True, fit={"ps1_r": True, "2mass_j": False})
        use = ph.table.set_index("band").fit
        self.assertEqual(ph.host["ls_id"], 9907736875173635)
        self.assertTrue(use.decam_g and use.ps1_r)
        self.assertFalse(use.ps1_g or use["2mass_j"])

    def test_dust_service_failure_preserves_transmissions_and_marks_unusable_bands(self):
        p = pd.DataFrame([dict(ra=30., dec=10., gKronMag=17., gKronMagErr=.02)])
        down = H.query.SourceDown("SYNTHETIC service outage")
        with mock.patch.object(H, "_ls_rows", return_value=self.tractor()), mock.patch.object(H, "ps1_kron", return_value=p), \
                mock.patch.object(H.query, "irsa_ebv", side_effect=down), mock.patch.object(H, "galex_catalog", side_effect=down):
            ph = H.assemble(30., 10., .2, sources=("ls", "galex", "ps1"))
        t = ph.table.set_index("band")
        self.assertAlmostEqual(t.loc["decam_g", "flux"], 10 * 3.631 / .8)
        self.assertEqual(t.loc["galex_nuv", "status"], "source_down")
        self.assertEqual(t.loc["ps1_g", "status"], "rejected")
        self.assertTrue(ph.checks["warnings"])

    def test_no_measurements_do_not_require_a_foreground_query(self):
        with mock.patch.object(H, "_ls_rows", side_effect=H.query.SourceDown("SYNTHETIC")), \
                mock.patch.object(H.query, "irsa_ebv", side_effect=AssertionError("no data needing extinction")):
            ph = H.assemble(30., -50., .2, sources=("ls", "ps1"))
        t = ph.table.set_index("band")
        self.assertEqual(t.loc["decam_g", "status"], "source_down")
        self.assertEqual(t.loc["ps1_g", "status"], "not_covered")
        self.assertFalse(t.fit.any())

    def test_shared_legacy_surveys_reader_uses_only_primary_objects(self):
        from astropy.table import Table
        import io
        tab = Table(dict(ra=[30., 30.0001], dec=[10., 10.], brick_primary=["False", "True"],
                         release=[9010, 9010], brickid=[10, 10], objid=[1, 2], flux_w4=[20., -3.]))
        buf = io.BytesIO()
        tab.write(buf, format="fits")
        with mock.patch.object(H.query, "fetch", return_value=buf.getvalue()) as read:
            full = H._ls_rows(30., 10., 30.)
            self.assertEqual(read.call_count, 1)
        self.assertEqual(full.flux_w4.tolist(), [-3.])
        self.assertEqual(full.ls_id.tolist(), [(9010 << 40) | (10 << 16) | 2])


def synthetic_table(bands, z, M, logz, av, logm, rng=None, snr_floor=True):
    """SYNTHETIC photometry from the package forward model (BC03 Kroupa grid), errors = 3 % or the band floor."""
    f, lm = H.model_photometry(bands, z, z, M, logz, av)
    f = f[0] * 10 ** (logm - lm[0])
    e = np.array([H.BANDS[b].floor for b in bands]) * np.abs(f) if snr_floor else 0.03 * np.abs(f)
    if rng is not None:
        f = f + e * rng.standard_normal(len(f))
    return pd.DataFrame(dict(band=bands, flux=f, err_total=e, status="ok", limit=np.nan, fit=True))


BANDS9 = ["galex_fuv", "galex_nuv", "sdss_u", "decam_g", "decam_r", "decam_i", "decam_z", "wise_w1", "wise_w2"]


class GridFit(unittest.TestCase):
    def test_absolute_normalisation(self):
        g = H.grid()
        m = np.zeros(len(g.age)); m[np.argmin(abs(g.age - 1e10))] = 1e10
        f, lm = H.model_photometry(["sdss_r"], 0.001, 0.001, m, 0.0, 0.0)
        from sncandler import sky
        M_r = -2.5 * np.log10(f[0, 0]) + 23.9 - 5 * np.log10(sky.COSMO.luminosity_mpc(0.001) * 1e5)
        self.assertAlmostEqual(M_r, -18.37, delta=0.03)             # 10 Gyr, solar, Kroupa: M/L_r 2.84 in living stars
        self.assertAlmostEqual(float(lm[0]), np.log10(0.4595e10), delta=0.01)

    def test_calzetti(self):
        k = H.calzetti_bagpipes(np.array([1150.0, 1200.0, 5500.0, 30000.0, 32000.0]))
        self.assertAlmostEqual(k[2], 1.0, delta=0.02)
        self.assertAlmostEqual(k[0] / k[1], (1150 / 1200) ** -0.77, places=6)
        self.assertEqual(k[4], 0.0)

    def test_delayed_helpers(self):
        g = H.grid()
        M = H.delayed_bins([3.0], [1.0], g.edges)
        self.assertAlmostEqual(M.sum(), 1.0)
        x = np.linspace(0, 3, 30001); s = x * np.exp(-x)
        self.assertAlmostEqual(float(H.delayed_mass_age(3.0, 1.0)), 3 - np.trapezoid(s * x, x) / np.trapezoid(s, x), places=4)
        self.assertAlmostEqual(float(H.delayed_sfr_frac(3.0, 1.0)), np.trapezoid(s[x > 2.9], x[x > 2.9]) / np.trapezoid(s, x), places=3)

    def test_recovery_continuity_galaxy(self):
        """SYNTHETIC: a history drawn from the fit's own prior family, noiseless, 9 bands."""
        M, frac, agemw, _ = H.continuity_draws(12.8, 50, seed=5)
        T = synthetic_table(BANDS9, 0.05, M[7], -0.2, 0.4, 10.3)
        r = H.fit(T, 0.05, 0.05)
        self.assertLess(abs(r["logm_p50"] - 10.3), 0.1)
        self.assertLess(abs(r["av_p50"] - 0.4), 0.25)
        true_ssfr = np.log10(frac[7] / 1e8 / (M[7] @ H.grid().at_logz(-0.2)[1]))      # SFR / living mass
        self.assertLess(abs(r["log_ssfr_p50"] - true_ssfr), 0.4)
        self.assertLess(r["chi2_min"], 3.0)
        self.assertGreater(r["ess"], 5)
        d = H.fit(T, 0.05, 0.05, family="delayed")
        self.assertLess(abs(d["logm_p50"] - 10.3), 0.3)

    def test_limit_censors_and_passive(self):
        """SYNTHETIC: an old population; the UV is a non-detection.  Censoring keeps the SFR low; p_passive high."""
        g = H.grid()
        M = H.delayed_bins([10.0], [0.3], g.edges)[0]
        T = synthetic_table(BANDS9[2:], 0.04, M, 0.1, 0.1, 10.8)
        uv = pd.DataFrame(dict(band=["galex_fuv", "galex_nuv"], flux=np.nan, err_total=[3.0, 2.0], status="limit", limit=[3.0, 2.0], fit=True))
        r = H.fit(pd.concat([T, uv], ignore_index=True), 0.04, 0.04)
        self.assertEqual(r["n_limits"], 2)
        self.assertGreater(r["p_passive"], 0.8)
        self.assertLess(r["log_ssfr_p84"], -10.8)

    def test_too_few_bands(self):
        T = synthetic_table(["decam_g", "decam_r"], 0.05, H.delayed_bins([5.0], [2.0], H.grid().edges)[0], 0.0, 0.2, 10.0)
        r = H.fit(T, 0.05, 0.05)
        self.assertEqual(r["n_bands"], 2)
        self.assertNotIn("logm_p50", r)

    def test_a_bad_row_is_left_out(self):
        """SYNTHETIC: one row without a usable flux, error or limit is dropped by name; the other bands are fitted."""
        M, _, _, _ = H.continuity_draws(12.8, 50, seed=5)
        T = synthetic_table(BANDS9[2:], 0.05, M[7], -0.2, 0.4, 10.3)
        kw = dict(systematics=False, n_sfh=300)
        ref = H.fit(T[T.band != "decam_r"], 0.05, 0.05, **kw)
        for col, v, st in (("err_total", 0.0, "ok"), ("err_total", np.nan, "ok"), ("flux", np.nan, "ok"), ("limit", np.nan, "limit"), ("limit", 0.0, "limit")):
            t = T.copy()
            t.loc[t.band == "decam_r", ["status", col]] = [st, v]
            r = H.fit(t, 0.05, 0.05, **kw)
            self.assertEqual(r["logm_p50"], ref["logm_p50"], (col, v))
            self.assertIn("decam_r", {f["code"]: f["text"] for f in r["flags"]}["dropped_nonfinite"])
            c = H.check_bands(t, 0.05, 0.05, n_sfh=300)
            self.assertEqual(list(c.band), [b for b in BANDS9[2:] if b != "decam_r"], (col, v))
            self.assertTrue(np.isfinite(c.pull).all())

    def test_w3_is_not_starlight(self):
        M, _, _, _ = H.continuity_draws(12.8, 50, seed=5)
        T = synthetic_table(BANDS9[2:], 0.05, M[7], -0.2, 0.4, 10.3)
        T.loc[len(T)] = ["wise_w3", 1000.0, 150.0, "ok", np.nan, True]
        with self.assertRaisesRegex(ValueError, "wise_w3.*ir='auto'"):
            H.fit(T, 0.05, 0.05)

    def test_evidence_does_not_count_the_grid(self):
        """SYNTHETIC: ten times the histories or twice the A_V nodes are the same prior: the same evidence."""
        M, _, _, _ = H.continuity_draws(12.8, 50, seed=5)
        T = synthetic_table(BANDS9[2:], 0.05, M[7], -0.2, 0.4, 10.3)
        kw = dict(systematics=False, ml_check=False, ir="off")
        e = [H.fit(T, 0.05, 0.05, n_sfh=n, **kw)["log_evidence"] for n in (500, 5000)]
        self.assertLess(abs(e[0] - e[1]), 0.4)                                                  # was ln 10 = 2.3
        fine = H.GridSpec(av=tuple(np.arange(0.0, 2.5001, 0.025)))
        self.assertLess(abs(H.fit(T, 0.05, 0.05, n_sfh=500, spec=fine, **kw)["log_evidence"] - e[0]), 0.1)      # was ln 2

    def test_few_models_do_not_shrink_the_intervals(self):
        """SYNTHETIC: 1 % photometry and 400 histories: two models carry the posterior; the 95 % intervals must still hold the truths
        (they held half of them)."""
        rng, g = np.random.default_rng(3), H.grid()
        M, frac, _, _ = H.continuity_draws(12.8, 400, seed=77)
        hit, n_flag = [], 0
        for k in range(12):
            lz, av = rng.uniform(-0.7, 0.4), rng.uniform(0, 2.5)
            f, lm = H.model_photometry(BANDS9, 0.05, 0.05, M[k], lz, av)
            f = f[0] * 10 ** (10 - lm[0])
            e = 0.2 * f * np.array([H.BANDS[b].floor for b in BANDS9])
            T = pd.DataFrame(dict(band=BANDS9, flux=f + e * rng.standard_normal(9), err_total=e, status="ok", limit=np.nan, fit=True))
            r = H.fit(T, 0.05, 0.05, dust="calzetti", ir="off", systematics=False, ml_check=False, n_sfh=400)
            Lr = g.at_logz(lz)[2]
            true = dict(logm=10.0, av=av, log_sfr=np.log10(frac[k] / 1e8) + 10 - lm[0], log_age_lw=np.log10((M[k] * Lr) @ g.age / (M[k] @ Lr) / 1e9))
            hit += [r[q + "_p2.5"] <= v <= r[q + "_p97.5"] for q, v in true.items()]
            n_flag += "few_models" in [x["code"] for x in r["flags"]]
        self.assertGreater(np.mean(hit), 0.9)
        self.assertEqual(n_flag, 12)

    def test_distance_from_the_cmb_frame(self):
        """SYNTHETIC: without z_cmb the photometry's position gives it (toward the CMB apex z_cmb > z_hel); a bare table says that it cannot."""
        from sncandler import frames
        M, _, _, _ = H.continuity_draws(13.3, 50, seed=5)
        T = synthetic_table(BANDS9[2:], 0.01, M[7], -0.2, 0.4, 10.3)
        kw = dict(systematics=False, ml_check=False, n_sfh=300)
        bare = H.fit(T, 0.01, **kw)
        self.assertIn("z_cmb_not_given", [f["code"] for f in bare["flags"]])
        for ra, dec, sign in ((168.0, -7.0, 1), (348.0, 7.0, -1)):
            r = H.fit(H.Photometry(T, [], {}, dict(ra=ra, dec=dec)), 0.01, **kw)
            self.assertAlmostEqual(r["logm_p50"], H.fit(T, 0.01, frames.zcmb(0.01, ra, dec), **kw)["logm_p50"], places=9)
            self.assertGreater(sign * (r["logm_p50"] - bare["logm_p50"]), 0.09)
            self.assertNotIn("z_cmb_not_given", [f["code"] for f in r["flags"]])

    def test_check_bands_finds_a_bad_band(self):
        """SYNTHETIC: one band 60 % too bright (e.g. a blend in W1) is the one flagged."""
        M, _, _, _ = H.continuity_draws(12.8, 50, seed=5)
        T = synthetic_table(BANDS9[2:], 0.05, M[3], 0.0, 0.3, 10.0)
        T.loc[T.band == "wise_w1", "flux"] *= 1.6
        c = H.check_bands(T, 0.05, 0.05, n_sfh=600)
        self.assertEqual(list(c[c.suspect].band), ["wise_w1"])

    def test_gas_light_switch(self):
        """'cloudy' is Bagpipes' gas light unchanged, 'off' stars only, and the default scales each group of lines by its factor."""
        with np.load(H.sedgrids.path("ssp")) as a:
            stars, neb = a["stellar"].astype(float), a["nebular"].astype(float)
        full = stars.copy()
        full[:, :neb.shape[1]] += neb
        np.testing.assert_allclose(H.grid(gas="cloudy").ssp, full, rtol=1e-12)
        np.testing.assert_allclose(H.grid(gas="off").ssp, stars, rtol=1e-12)
        self.assertEqual(dict(H.grid().gas), H.GAS_SDSS)
        self.assertEqual(dict(H.gas_scale({"oiii": 1.0})), {**H.GAS_SDSS, "oiii": 1.0})
        M = H.continuity_draws(12.8, 50, seed=5)[0]
        c, s = (H.grid(gas=x).line_ew(M, -0.2) for x in ("cloudy", "sdss"))
        for q in H.GAS_LINES:                                              # the continuum loses its gas part too: a little above the factor
            k = c[q] > 5
            self.assertTrue(np.all((s[q][k] / c[q][k] > 0.999 * H.GAS_SDSS[q]) & (s[q][k] / c[q][k] < 1.35 * H.GAS_SDSS[q])), q)
        for bad in ("SDSS", {"halpha": 1.0}, {"oii": -1.0}, None):
            with self.assertRaisesRegex(ValueError, "gas"):
                H.gas_scale(bad)

    def test_gas_lines_as_strong_as_in_real_galaxies(self):
        """A main-sequence galaxy (log sSFR -9.8) has EW(Ha + [N II]) of 30-90 A, and [O III] weaker than Ha (REAL MaNGA galaxies with Dn4000
        below 1.25: medians 42 and 9 A); Bagpipes' own gas light gave 130 A and 42 A."""
        g, (M, frac, _, _) = H.grid(), H.continuity_draws(12.8, 2000)
        ms = np.abs(np.log10(frac / 1e8 / (M @ g.at_logz(0.0)[1])) + 9.8) < 0.1
        e = {k: float(np.median(v[ms])) for k, v in g.line_ew(M, 0.0).items()}
        self.assertTrue(30 < e["ha_nii"] < 90, e)
        self.assertTrue(e["oiii"] < 0.3 * e["ha_nii"], e)

    def test_lyman_alpha_does_not_fill_the_far_ultraviolet(self):
        """Above z 0.105 Lyman alpha lies in the GALEX FUV band: at full strength it adds more than 15 % to a star-forming galaxy, really a few."""
        M = H.delayed_bins([5.0], [10.0], H.grid().edges)
        f = {(z, x): H.model_photometry(["galex_fuv"], z, z, M, 0.0, 0.3, H.grid(gas=x))[0][0, 0] for z in (0.05, 0.16) for x in ("cloudy", "sdss", "off")}
        self.assertGreater(f[0.16, "cloudy"] / f[0.16, "off"], 1.15)
        self.assertLess(f[0.16, "sdss"] / f[0.16, "off"], 1.05)
        self.assertLess(f[0.05, "cloudy"] / f[0.05, "off"], 1.07)                      # only the continuum of the gas

    def test_fit_reports_the_gas_it_used(self):
        """SYNTHETIC: the strength given is the strength used, also by the second fit and by check_bands; without gas there are no lines."""
        M = H.continuity_draws(12.8, 50, seed=5)[0]
        T = synthetic_table(BANDS9, 0.05, M[7], -0.2, 0.4, 10.3)
        kw = dict(n_sfh=300, ir="off")
        r = {x: H.fit(T, 0.05, 0.05, gas=x, **kw) for x in ("sdss", "cloudy", "off")}
        self.assertEqual(r["sdss"]["gas"], H.GAS_SDSS)
        self.assertEqual(r["off"]["ew_ha_nii_p50"], 0.0)
        self.assertGreater(r["cloudy"]["ew_ha_nii_p50"], 1.3 * r["sdss"]["ew_ha_nii_p50"])
        self.assertLess(abs(r["cloudy"]["logm_p50"] - r["sdss"]["logm_p50"]), 0.1)
        self.assertEqual(r["sdss"]["logm_p50"], H.fit(T, 0.05, 0.05, **kw)["logm_p50"])
        with self.assertRaisesRegex(ValueError, "gas"):
            H.fit(T, 0.05, 0.05, gas="none", **kw)
        self.assertTrue(np.isfinite(H.check_bands(T, 0.05, 0.05, n_sfh=100, gas="off", ir="off").pull).all())

    def test_bagpipes_instructions(self):
        c = H.bagpipes_instructions(0.05)
        e = c["continuity"]["bin_edges"]
        self.assertEqual(e[:3], [0.0, 30.0, 100.0])
        self.assertAlmostEqual(e[-2], 0.85 * e[-1])
        self.assertEqual(sum(k.startswith("dsfr") and k[4:].isdigit() for k in c["continuity"]), len(e) - 2)
        self.assertEqual(H.bagpipes_instructions(0.03, "delayed", "exp03")["dust"]["Av_prior"], "exponential")
        with self.assertRaises(ValueError):
            H.bagpipes_instructions(0.05, "lognormal")


def true_ldust(m, logz, av):
    """SYNTHETIC: Lsun absorbed by Calzetti dust A_V from populations with formed mass m per Bagpipes age bin."""
    g = H.grid()
    ssp, _, _ = g.at_logz(logz)
    return float(np.log10(m @ (ssp @ ((1 - 10 ** (-0.4 * av * g.kcal)) * g.lam * g.dlnlam))))


def wise_rows(w1, w2, w3, w4, err=(1.0, 1.0, 5.0, 20.0)):
    return pd.DataFrame(dict(band=["wise_w1", "wise_w2", "wise_w3", "wise_w4"], flux=[w1, w2, w3, w4], err=list(err), err_total=list(err), status="ok",
                             limit=np.nan, fit=[True, True, False, False]))


class Infrared(unittest.TestCase):
    def test_cluver_relation_and_modes(self):
        """W4 at a known nu L_nu gives Cluver+17 eq. 2 plus the K correction and zero point; the modes switch as documented."""
        from sncandler import sky
        z = 0.02
        dl = sky.COSMO.luminosity_mpc(z) * H.MPC_CM
        nu = H.C_AA / (22.88e4)
        f4 = 1e9 * H.LSUN_CGS / (4 * np.pi * dl ** 2 * nu * 1e-29)            # microJy for nu L_nu = 1e9 Lsun (observed)
        T = wise_rows(1.0, 0.7, f4 / 3, f4 + 0.059, err=(0.01, 0.01, f4 / 15, f4 / 50))
        r = H.ir_luminosity(T, z)
        kz = np.interp(z, H.K_Z, H.CLUVER17["wise_w4"]["k"])
        self.assertEqual((r["mode"], r["band"]), ("measured", "wise_w4"))
        self.assertAlmostEqual(r["log_lir"], 0.915 * (9 + kz) + 1.96 + H.IR_ZERO_POINT, places=6)
        self.assertEqual(H.ir_luminosity(wise_rows(100.0, 60.0, 30.0, 10.0), z)["mode"], "upper")        # W3/W1 0.3: old stars can make it
        self.assertEqual(H.ir_luminosity(wise_rows(100.0, 200.0, 900.0, 3000.0), z)["mode"], "off")      # W1 - W2 = 1.4 Vega: AGN
        self.assertEqual(H.ir_luminosity(wise_rows(10.0, 6.0, 2.0, 3.0), z)["mode"], "upper")             # not detected
        self.assertEqual(H.ir_luminosity(wise_rows(10.0, 6.0, 2.0, 3.0).iloc[2:], z)["mode"], "off")      # no W1
        self.assertEqual(H.ir_luminosity(wise_rows(10.0, 6.0, 1.0, 900.0, err=(0.1, 0.1, 1.0, 20.0)), z)["band"], "wise_w3")   # W4 400 x W3: not used

    def test_image_w4_stands_without_w3(self):
        """An image W4 (one aperture on the galaxy) counts where W3 was rejected; a forced catalogue W4 does not."""
        T = wise_rows(1.0, 0.6, 9.0, 30.0, err=(0.01, 0.01, 0.5, 2.0)).assign(source="IMG_unwise-w3w4")
        T.loc[T.band == "wise_w3", "status"] = "rejected"
        r = H.ir_luminosity(T, 0.005)
        self.assertEqual((r["mode"], r["band"]), ("measured", "wise_w4"))
        self.assertEqual(H.ir_luminosity(T.assign(source="LS_tractor_release_10000"), 0.005)["mode"], "off")

    def test_energy_balance_helps_without_uv(self):
        """SYNTHETIC: a dusty star-forming galaxy seen in optical + W1/W2 only; the dust luminosity pins its star formation."""
        g = H.grid()
        M, frac, _, _ = H.continuity_draws(12.8, 3000, seed=11)
        k = int(np.argmax(frac > 0.06))
        m = M[k] * 10 ** 10.3 / (M[k] @ g.at_logz(0.0)[1])
        bands = ["sdss_u", "decam_g", "decam_r", "decam_i", "decam_z", "wise_w1", "wise_w2"]
        f = H.model_photometry(bands, 0.05, 0.05, m, 0.0, 1.2)[0][0]
        T = pd.DataFrame(dict(band=bands, flux=f, err_total=0.05 * f, status="ok", limit=np.nan, fit=True))
        true_sfr = np.log10(frac[k] * m.sum() / 1e8)
        a = H.fit(T, 0.05, 0.05, ir="off")
        b = H.fit(T, 0.05, 0.05, ir=dict(log_lir=true_ldust(m, 0.0, 1.2), err=0.1))
        self.assertLess(abs(b["log_sfr_p50"] - true_sfr), 0.1)
        self.assertLess(abs(b["av_p50"] - 1.2), 0.3)
        self.assertLess(b["log_sfr_p84"] - b["log_sfr_p16"], a["log_sfr_p84"] - a["log_sfr_p16"])


class Indices(unittest.TestCase):
    def test_ssp_trends(self):
        """Dn4000 rises with age; HdA peaks near 0.3-1 Gyr (A stars); [MgFe]' rises with metallicity."""
        IG = H.index_grid()
        ages = H.grid().age
        M = np.eye(42)
        c = IG.composite(M, 0.0, 150.0)
        old = ages > 1e9
        self.assertTrue(np.all(np.diff(c["Dn4000"][old]) > -0.01))
        self.assertTrue(1.9 < c["Dn4000"][np.argmin(abs(ages - 1e10))] < 2.4)
        self.assertTrue(2e8 < ages[np.argmax(c["HdA"])] < 1.5e9)
        lo, hi = IG.composite(M[[35]], -0.7, 150.0), IG.composite(M[[35]], 0.3, 150.0)
        self.assertGreater(hi["MgFe"][0], lo["MgFe"][0])

    def test_indices_pin_the_age(self):
        """SYNTHETIC: a delayed-tau galaxy (another family) seen through a fibre (ugriz) with its Dn4000 and HdA: the two
        families agree better than with the colours alone, and the truth lies inside the interval with the systematic term
        (the indices fix the spectrum, not the history: the continuity family still reads 0.2 dex older)."""
        g = H.grid()
        m = H.delayed_bins([6.0], [1.5], g.edges)[0] * 1e10
        bands = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z"]
        f = H.model_photometry(bands, 0.05, 0.05, m, 0.0, 0.3)[0][0]
        T = pd.DataFrame(dict(band=bands, flux=f, err_total=0.05 * f, status="ok", limit=np.nan, fit=True))
        c = H.index_grid().composite(m[None], 0.0, 150.0)
        dn = c["Dn4000"][0] * 10 ** (-0.4 * 0.3 * (np.interp(4050, g.lam, g.kcal) - np.interp(3900, g.lam, g.kcal)))
        idx = {"Dn4000": (dn, 0.02), "HdA": (c["HdA"][0], 0.3)}
        _, _, Lr = g.at_logz(0.0)
        true = np.log10((m * Lr) @ g.age / (m @ Lr) / 1e9)
        r0, r1 = (H.fit(T, 0.05, 0.05, ir="off", indices=i, sigma_kms=150.0, ml_check=False) for i in (None, idx))
        d0, d1 = (H.fit(T, 0.05, 0.05, ir="off", indices=i, sigma_kms=150.0, family="delayed", ml_check=False) for i in (None, idx))
        self.assertLess(abs(r1["log_age_lw_p50"] - d1["log_age_lw_p50"]), 0.6 * abs(r0["log_age_lw_p50"] - d0["log_age_lw_p50"]))
        self.assertTrue(r1["log_age_lw_p2.5_tot"] < true < r1["log_age_lw_p97.5_tot"])
        self.assertEqual(r1["n_indices"], 2)
        self.assertLess(max(abs(v) for v in r1["index_pull_best"].values()), 3)

    def test_mgfe_and_balmer_drop(self):
        v, e = H.mgfe_prime(4.0, 3.0, 2.5, 0.1, 0.1, 0.1)
        self.assertAlmostEqual(v, np.sqrt(4.0 * (0.72 * 3.0 + 0.28 * 2.5)))
        self.assertGreater(e, 0)
        fl = []
        self.assertEqual([k for k, _, _ in H._index_terms({"Dn4000": (1.5, 0.02), "HdA": (1.0, 0.5)}, "drop", fl)], ["Dn4000"])
        self.assertEqual(fl[0]["code"], "balmer_dropped")
        with self.assertRaises(ValueError):
            H._index_terms({"D4000": (1.5, 0.02)}, "corrected", [])


class Verdicts(unittest.TestCase):
    def galaxy(self, logm=10.3):
        M, _, _, _ = H.continuity_draws(12.8, 50, seed=5)
        return synthetic_table(BANDS9, 0.05, M[7], -0.2, 0.4, logm)

    def test_good_galaxy_ok_and_systematics(self):
        r = H.fit(self.galaxy(), 0.05, 0.05)
        self.assertEqual(r["grade"]["logm"], "ok")
        self.assertFalse([f for f in r["flags"] if f["level"] == "bad"])
        for k in H.GRADE_KEYS:
            self.assertGreater(r[k + "_sys"], 0)
            self.assertLessEqual(r[k + "_p16_tot"], r[k + "_p16"])
            self.assertGreaterEqual(r[k + "_p97.5_tot"], r[k + "_p97.5"])
        self.assertEqual(r["grade_logm"], r["grade"]["logm"])

    def test_sparse_wise_mass(self):
        """SYNTHETIC. A narrow posterior with only g, W1 and W2 needs another band."""
        t = self.galaxy()
        bands = ["decam_g", "wise_w1", "wise_w2"]
        r = H.fit(t, 0.05, 0.05, bands=bands)
        self.assertLess(r["logm_p84"] - r["logm_p16"], H.WEAK_MASS_DEX)
        self.assertEqual(r["grade_logm"], "weak")
        self.assertEqual(r["grade"]["logm"], "weak")
        self.assertIn("sparse_wise", [f["code"] for f in r["flags"]])
        more = H.fit(t, 0.05, 0.05, bands=bands + ["decam_i"])
        self.assertEqual(more["grade_logm"], "ok")
        self.assertNotIn("sparse_wise", [f["code"] for f in more["flags"]])
        bad = H.fit(t, 0.05, 0.05, bands=bands, checks={"bad": True})
        self.assertEqual(bad["grade_logm"], "bad")

    def test_sparse_wise_keeps_low_signal_flux(self):
        """SYNTHETIC. A noisy fourth measurement enters the fit without clearing the warning."""
        t = self.galaxy()
        t.loc[t.band == "decam_i", "err_total"] = t.loc[t.band == "decam_i", "flux"]
        r = H.fit(t, 0.05, 0.05, bands=["decam_g", "decam_i", "wise_w1", "wise_w2"])
        self.assertEqual(r["n_bands"], 4)
        self.assertIn("sparse_wise", [f["code"] for f in r["flags"]])
        self.assertEqual(r["grade_logm"], "weak")

    def test_broken_band_is_bad(self):
        """SYNTHETIC: one band from another aperture (five times too bright): no model fits; every grade bad."""
        T = self.galaxy()
        T.loc[T.band == "decam_z", "flux"] *= 5
        r = H.fit(T, 0.05, 0.05)
        self.assertIn("chi2_high", [f["code"] for f in r["flags"] if f["level"] == "bad"])
        self.assertEqual(set(r["grade"].values()), {"bad"})

    def test_mass_out_of_range_is_bad(self):
        r = H.fit(self.galaxy(4.3), 0.05, 0.05, ml_check=False)
        self.assertIn("mass_out_of_range", [f["code"] for f in r["flags"]])
        self.assertEqual(r["grade"]["logm"], "bad")

    def test_aperture_and_agn_checks(self):
        r = H.fit(self.galaxy(), 0.05, 0.05, checks={"r_tractor_minus_sdss_cmodel_mag": 1.2, "w1_minus_w2_vega": 1.1})
        codes = {f["code"]: f["level"] for f in r["flags"]}
        self.assertEqual(codes.get("aperture_mismatch"), "bad")
        self.assertEqual(codes.get("agn_w1w2"), "bad")
        self.assertEqual(r["grade"]["log_sfr"], "bad")

    def test_too_few_bands_flag(self):
        r = H.fit(self.galaxy().iloc[3:5], 0.05, 0.05)
        self.assertEqual(r["flags"][0]["code"], "too_few_bands")
        self.assertEqual(r["grade"]["logm"], "bad")

    def test_prior_weak_without_blue_light(self):
        """SYNTHETIC: three red bands of an old galaxy say little about its star formation: graded weak, not ok."""
        g = H.grid()
        T = synthetic_table(["decam_i", "decam_z", "wise_w1"], 0.05, H.delayed_bins([10.0], [0.5], g.edges)[0], 0.0, 0.2, 10.5)
        r = H.fit(T, 0.05, 0.05, ml_check=False)
        self.assertEqual(r["grade"]["log_sfr"], "weak")

    def test_young_light_flag(self):
        """SYNTHETIC: a galaxy whose light is mostly from the last 100 Myr: flagged, with a wider mass error."""
        g = H.grid()
        m = H.delayed_bins([0.3], [0.2], g.edges)[0]
        r = H.fit(synthetic_table(BANDS9, 0.05, m, -0.4, 0.2, 9.0), 0.05, 0.05, ml_check=False)
        self.assertGreater(r["log_ssfr_p50"], -9.0)
        self.assertIn("young_light", [f["code"] for f in r["flags"]])
        self.assertGreaterEqual(r["logm_sys"], 0.4)

    def test_population_prior_option(self):
        T = self.galaxy()
        r = H.fit(T.iloc[2:], 0.05, 0.05, prior="population")
        self.assertEqual(r["prior"], "population")
        self.assertIn("population_prior", [f["code"] for f in r["flags"]])
        with self.assertRaises(ValueError):
            H.fit(T, 0.05, 0.05, prior="gswlc")


class Fibre(unittest.TestCase):
    def test_fibre_reader(self):
        row = {**{f"fiberFlux_{b}": v for b, v in zip("ugriz", (2.0, 8.0, 15.0, 20.0, 24.0))}, **{f"fiberFluxIvar_{b}": 100.0 for b in "ugriz"},
               "extinction_r": 2.751 * 0.03, "ra": 1.0, "dec": 2.0}
        p = H.fibre_photometry(row=row)
        self.assertEqual(list(p.table.band), [f"sdss_{b}" for b in "ugriz"])
        self.assertTrue(p.table.fit.all())
        self.assertEqual(p.table.aperture[0], "sdss_fiber_3arcsec")
        self.assertAlmostEqual(p.checks["ebv_sfd"], 0.03)
        self.assertAlmostEqual(p.table.flux[2], 15.0 * 3.631 * 10 ** (0.4 * 2.285 * 0.03), places=6)


class BrokenRealPhotometry(unittest.TestCase):
    def test_big_galaxies_as_assembled_are_bad(self):
        """REAL: M101 and NGC 1316 as assemble() built them (Tractor pieces of a big galaxy, negative W1 for M101): every grade bad."""
        from pathlib import Path
        d = json.loads((Path(__file__).parent / "hostsed_broken_photometry.json").read_text())
        for name in ("M101", "NGC1316"):
            ph = H.Photometry.from_json(json.dumps(d[name]["photometry"]))
            r = H.fit(ph, d[name]["z_hel"], d[name]["z_hel"], systematics="table")
            self.assertEqual(set(r["grade"].values()), {"bad"}, name)
            self.assertIn("chi2_high", [f["code"] for f in r["flags"] if f["level"] == "bad"])


if __name__ == "__main__":
    unittest.main()

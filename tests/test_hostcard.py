"""Offline tests of hostcard (sncandler host): which Dossier keys it writes, how grades and failed archives are handled.
Every archive reply, photometry table, fit result and spectrum row here is SYNTHETIC; nothing is fetched.
Run: python -m unittest tests/test_hostcard.py"""
import io, json, os, sys, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sncandler import cli, dossier as D, hostcard as HC, hostsed, hostspectra as HSP, query as Q, sedgrids
from test_dossier import fake_fetch

requires_colour_grid = unittest.skipUnless(sedgrids.find("eazy"), "colour templates unavailable: sncandler data --sed --get")


def phot(method="catalogue", bad=False, flags=(), bands=("galex_nuv", "decam_g", "decam_r", "decam_z", "wise_w1"), host=None):
    """SYNTHETIC hostsed.Photometry: five bands of 100 microJy."""
    t = pd.DataFrame(dict(band=list(bands), flux=100.0, err_total=5.0, status="ok", fit=True, source="SYNTHETIC"))
    checks = dict(flags=list(flags), warnings=[], aperture_arcsec=60.0)
    if method == "bigphot":
        checks.update(method="bigphot", bad=bad)
    return hostsed.Photometry(t, [], checks, dict(host or {}))


def fit(logm=10.4, sfr=0.1, grades=("ok", "ok", "ok"), flags=(), p_passive=0.1):
    """SYNTHETIC hostsed.fit result."""
    o = dict(n_bands=5, chi2_min=3.0, chi2_p=0.5, flags=list(flags), p_passive=p_passive)
    for k, v, w in (("logm", logm, 0.1), ("log_sfr", sfr, 0.3), ("log_ssfr", sfr - logm, 0.3), ("log_age_lw", 0.6, 0.2)):
        o.update({f"{k}_p50": v, f"{k}_p16": v - w, f"{k}_p84": v + w, f"{k}_p16_tot": v - 1.5 * w, f"{k}_p84_tot": v + 1.5 * w})
    o.update(grade_logm=grades[0], grade_log_sfr=grades[1], grade_log_age_lw=grades[2], grade=dict(logm=grades[0], log_sfr=grades[1], log_age_lw=grades[2]))
    return o


TRACTOR = dict(ls_id=7, ra=10.0, dec=20.0, type="EXP", shape_r=4.0, shape_e1=0.2, shape_e2=0.0, sersic=1.0, release=10000,
               **{f"flux_{b}": f for b, f in zip("griz", (60.0, 100.0, 120.0, 140.0))}, flux_w1=90.0,
               **{f"flux_ivar_{b}": 100.0 for b in ("g", "r", "i", "z", "w1")}, **{f"mw_transmission_{b}": 0.95 for b in ("g", "r", "i", "z", "w1")},
               **{f"nobs_{b}": 3 for b in ("g", "r", "i", "z", "w1")})


def found_host():
    """The dict dossier._host returns, with a SYNTHETIC Legacy Surveys row for the host."""
    h = SimpleNamespace(ra=10.0, dec=20.0, name="SYNTHETIC host", catalog="LS", source_id=7, zspec=np.nan, zspec_src="", zspec_state="", voters=["DLR"])
    return dict(decision=SimpleNamespace(host=h, klass="firm"), tables={"ls": pd.DataFrame([TRACTOR])}, klass="firm", zspec=None, zspec_err=None, state="", src="")


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"SNCANDLER_CACHE": self.tmp.name, "SNCANDLER_SFD": "", "SNCANDLER_TEMPLATES": ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def body(self, p, o, hd=None, sn=(10.001, 20.001), mode="standard", uvir=None, z=0.03):
        d = D.Dossier("SYNTHETIC")
        uv = dict(log_sfr_fuv_w4=np.nan, log_sfr_nuv_w4=np.nan) if uvir is None else dict(log_sfr_fuv_w4=uvir, log_sfr_nuv_w4=np.nan)
        ass = mock.Mock(return_value=p) if not isinstance(p, Exception) else mock.Mock(side_effect=p)
        with mock.patch.object(hostsed, "assemble", ass), mock.patch.object(hostsed, "fit", mock.Mock(return_value=o)), \
                mock.patch.object(hostsed, "sfr_uv_ir", mock.Mock(return_value=uv)):
            HC.body(d, hd or HC.given_host(10.0, 20.0), sn[0] if sn else None, sn[1] if sn else None, z, z + 0.001, 0.3, mode)
        return d, ass


class Body(Env):
    def test_adopted_mass_inputs_are_available_in_a_flat_row(self):
        d, _ = self.body(phot(), fit(), sn=None)
        v = d.row()
        self.assertEqual(v["host_logm_z_hel"], .03)
        self.assertEqual(v["host_logm_dl_mpc"], v["host_distance_mpc"])
        self.assertEqual(v["host_logm_distance_kind"], "hubble")
        self.assertEqual(v["host_logm_photometry"], "catalogues")
        self.assertEqual(v["host_logm_photometry_hash"], hostsed.photometry_hash(phot()))
        rejected, _ = self.body(phot(), fit(grades=("bad", "ok", "ok")), sn=None)
        self.assertNotIn("host_logm_z_hel", rejected.values)
        self.assertNotIn("host_logm_photometry_hash", rejected.values)
        self.assertNotIn("host_logm_dl_mpc", rejected.values)

    def test_mass_step_keeps_the_posterior_separate_from_the_tail_model(self):
        from sncandler import measure
        draws = pd.DataFrame({"logm": [8.5, 10.01, 10.02, 10.03]})
        for grade in ("ok", "weak", "bad"):
            o = fit(logm=10.015, grades=(grade, "ok", "ok"))
            o["logm_sys"] = .15
            with mock.patch.object(hostsed, "assemble", return_value=phot()), \
                    mock.patch.object(hostsed, "fit", return_value=(o, draws.copy())) as fitted, \
                    mock.patch.object(hostsed, "sfr_uv_ir", return_value={}):
                d = D.Dossier("SYNTHETIC")
                HC.body(d, HC.given_host(10., 20.), None, None, .03, .031, .3)
            self.assertEqual(fitted.call_args.kwargs["thresholds"], (10.,))
            self.assertTrue(fitted.call_args.kwargs["return_draws"])
            if grade == "bad":
                self.assertFalse(any(k.startswith("host_p_logm_above_10") for k in d.values))
                continue
            sigma = d.extra["host_fit"]["dist_dex_in_mass"]
            self.assertGreater(sigma, 0.)
            raw = measure.posterior_above(draws.logm, 10., extra_logsd=sigma)
            total = measure.posterior_above(draws.logm, 10., extra_logsd=np.hypot(sigma, .15))
            self.assertAlmostEqual(d.get("host_p_logm_above_10_sed"), raw)
            self.assertAlmostEqual(d.row()["host_p_logm_above_10_sed_sys"], total)
            self.assertAlmostEqual(d.get("host_p_logm_above_10"), measure.prob_above(10.015, d.err("host_logm")))
            self.assertNotAlmostEqual(raw, total)
            self.assertNotAlmostEqual(raw, .75)

    def test_catalogue_card_records_the_flow_distance_of_the_mass(self):
        from sncandler import sky
        d, _ = self.body(phot(), fit(), z=.03)
        self.assertAlmostEqual(d.get("host_distance_mpc"), sky.COSMO.luminosity_mpc(.031, .03))
        self.assertGreater(d.err("host_distance_mpc"), 0.)

    def test_nearby_blueshift_requires_an_independent_distance(self):
        g = dict(name="SYNTHETIC", ra=10., dec=20., a25_arcsec=120., q=.5, pa_deg=30.,
                 size_source="SYNTHETIC", r50_r_arcsec=25., r50_r_err=2.,
                 distance=dict(mpc=8.,err_mpc=.2,mu_err=.054,source="SYNTHETIC ladder",kind="ladder"))
        d, ass = self.body(phot("bigphot", host=g), fit(), z=-.001)
        self.assertEqual(ass.call_args.args[2], -.001)
        self.assertEqual(d.get("host_logm_grade"),"ok")
        self.assertAlmostEqual(d.get("host_re_kpc"), 25. * 8000. * np.radians(1/3600.) / .999**2)
        d, _ = self.body(phot(), fit(), z=-.001)
        self.assertNotIn("host_logm", d.values)

    def test_a_position_with_no_survey_id_can_still_be_measured(self):
        hd = found_host()
        hd["decision"].host.source_id = pd.NA
        d, ass = self.body(phot(), fit(), hd=hd)
        self.assertIsNone(ass.call_args.kwargs.get("ls_id"))
        self.assertEqual(d.get("host_logm_grade"), "ok")

    def test_host_card_keeps_the_selected_tractor_object(self):
        """SYNTHETIC. The confirmed galaxy projects onto a brighter, unrelated one."""
        from sncandler import bigphot
        chosen = dict(TRACTOR, ls_id=9907736875173635, sep=0.0, ebv=.02)
        neighbour = dict(chosen, ls_id=chosen["ls_id"] + 1, flux_r=2000., ra=10.001, sep=3.38)
        hd = found_host()
        hd["decision"].host.source_id = chosen["ls_id"]
        hd["decision"].host.zspec_state = "consistent"
        hd["tables"]["ls"] = pd.DataFrame([chosen, neighbour])
        d = D.Dossier("SYNTHETIC")
        down = Q.SourceDown("SYNTHETIC")
        with mock.patch.object(bigphot, "galaxy", return_value=None), mock.patch.object(hostsed, "_ls_rows", return_value=hd["tables"]["ls"]), \
                mock.patch.object(hostsed, "galex_catalog", side_effect=down), mock.patch.object(hostsed, "sdss_photometry", side_effect=down), \
                mock.patch.object(hostsed, "ps1_kron", side_effect=down), mock.patch.object(Q, "vizier", side_effect=down), \
                mock.patch.object(hostsed, "fit", return_value=fit()):
            p, _ = HC.body(d, hd, 10.0001, 20., .03, .031, .3)
        self.assertEqual(p.host["ls_id"], chosen["ls_id"])
        self.assertEqual(p.host["ra"], chosen["ra"])
        self.assertNotIn("folded_from_sep_arcsec", p.checks)

    def test_mismatched_tractor_photometry_is_not_a_colour_fallback(self):
        """SYNTHETIC. Only the neighbour survives the second lookup."""
        from sncandler import bigphot
        d = D.Dossier("SYNTHETIC")
        other = pd.DataFrame([dict(TRACTOR, ls_id=8, ra=10.0001, sep=.34)])
        down = Q.SourceDown("SYNTHETIC")
        with mock.patch.object(bigphot, "galaxy", return_value=None), mock.patch.object(hostsed, "_ls_rows", return_value=other), \
                mock.patch.object(hostsed, "galex_catalog", side_effect=down), mock.patch.object(hostsed, "sdss_photometry", side_effect=down), \
                mock.patch.object(hostsed, "ps1_kron", side_effect=down), mock.patch.object(Q, "vizier", side_effect=down), \
                mock.patch.object(hostsed, "fit", return_value=fit()) as sed:
            HC.body(d, found_host(), 10.0001, 20., .03, .031, .3)
        sed.assert_not_called()
        self.assertNotIn("host_logm", d.values)
        self.assertEqual(d.get("host_logm_grade"), "bad")
        self.assertIn("ls_id", d.values["host_logm_grade"]["note"])

    def test_missing_templates_leave_independent_measurements(self):
        from sncandler import measure
        for have_sed in (False, True):
            d = D.Dossier("SYNTHETIC")
            with mock.patch.object(measure, "mass_from_tractor", side_effect=Q.SourceDown("SYNTHETIC colour grid down")), \
                    mock.patch.object(hostsed, "assemble", return_value=phot()), \
                    mock.patch.object(hostsed, "fit", return_value=fit(), side_effect=None if have_sed else sedgrids.Missing("SYNTHETIC SSP grid missing")):
                HC.body(d, found_host(), 10., 20.001, .03, .031, .3)
            self.assertIn("host_re_kpc", d.values)
            self.assertIn("sn_d_dlr", d.values)
            self.assertEqual("host_logm" in d.values, have_sed)
            self.assertEqual(sum(a["status"] == D.FAILED for a in d.asked), 1 if have_sed else 2)

    def test_no_distance_does_not_revert_to_heliocentric_redshift(self):
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(hostsed, "assemble", return_value=phot()), mock.patch.object(hostsed, "fit", return_value=fit()) as sed:
            HC.body(d, HC.given_host(10., 20.), None, None, .001, -.0001, .3)
        sed.assert_not_called()
        self.assertNotIn("host_logm", d.values)

    def test_no_unusable_size_or_rate_on_the_card(self):
        """A SYNTHETIC point source and a failed SED do not measure a radius or a UV+IR rate."""
        p = phot(host=dict(TRACTOR, type="PSF", shape_r=0.0))
        d, _ = self.body(p, fit())
        self.assertNotIn("host_re_arcsec", d.values)
        self.assertNotIn("host_re_kpc", d.values)
        ir = phot(bands=("galex_fuv", "decam_g", "decam_r", "decam_z", "wise_w1", "wise_w3", "wise_w4"))
        flags = [dict(code="agn_w1w2", level="bad", text="AGN light contaminates the rates")]
        d, _ = self.body(ir, fit(grades=("ok", "bad", "ok"), flags=flags), uvir=0.8)
        self.assertNotIn("host_log_sfr", d.values)
        self.assertNotIn("host_log_sfr_uvir", d.values)
        self.assertIn("AGN", d.values["host_log_sfr_grade"]["note"])

    def test_sed_without_a_fit_is_not_found(self):
        o = dict(n_bands=2, flags=[dict(code="too_few_bands", level="bad", text="2 bands")],
                 grade={k: "bad" for k in hostsed.GRADE_KEYS}, **{"grade_" + k: "bad" for k in hostsed.GRADE_KEYS})
        d, _ = self.body(phot(bands=("decam_g", "decam_r")), o)
        self.assertEqual(next(a["status"] for a in d.asked if a["service"] == "SED fit"), D.NONE)
        self.assertNotIn("host_logm", d.values)

    def test_position_without_a_distance_still_has_angular_information(self):
        d = D.Dossier("SYNTHETIC")
        HC.body(d, found_host(), 10., 20. + 4 / 3600, None, None, 0.0, "quick")
        self.assertAlmostEqual(d.get("sn_d_dlr"), 1.0, places=3)
        self.assertAlmostEqual(d.get("sn_light_inside"), 0.5, places=3)
        self.assertAlmostEqual(d.get("host_q"), 2/3, places=4)
        for key in ("host_re_kpc", "sn_r_kpc", "v_esc_sn", "host_logm"):
            self.assertNotIn(key, d.values)

    def test_stale_separation_updated_even_without_a_size(self):
        """A revised distance must replace the one used for the original match."""
        from sncandler import sky
        d = D.Dossier("SYNTHETIC")
        d.put("host_sep_arcsec", 8., 0.3, "arcsec")
        d.put("host_sep_kpc", 1.0, None, "kpc", "find_host")
        with mock.patch.object(hostsed, "assemble", side_effect=Q.SourceDown("SIMULATED")):
            HC.body(d, HC.given_host(10., 20.), 10., 20. + 8 / 3600, .03, .031, .3)
        self.assertAlmostEqual(d.get("host_sep_kpc"), 8 * sky.COSMO.kpc_per_arcsec(.031), delta=.01)
        self.assertGreater(d.err("host_sep_kpc"), 0.)

    def test_full_at_host_fits_size_even_when_no_tractor_profile(self):
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(hostsed, "assemble", side_effect=Q.SourceDown("SIMULATED")), mock.patch.object(HC, "_sersic") as image_fit:
            HC.body(d, HC.given_host(10., 20.), None, None, .03, .031, None, mode="full")
        image_fit.assert_called_once_with(d, 10., 20., .031)

    def test_escape_velocity_propagates_radius_and_shared_distance(self):
        """SYNTHETIC: M scales as D^2 while R scales as D. The distance enters v as sqrt(D)."""
        d = D.Dossier("SYNTHETIC")
        d.put("host_logm", 10., .20, "log10 Msun")
        d.extra["host_fit"] = dict(dist_dex_in_mass=.16)
        HC._site(d, found_host(), TRACTOR, None, 10., 20.001, .01, .011, .2, "standard")
        frac = .5 * np.log(10) * np.sqrt(.20**2 - .16**2 + .08**2 + .075**2)
        self.assertAlmostEqual(d.err("v_esc_re") / d.get("v_esc_re"), frac, delta=.005)

    def test_a_photometric_redshift_far_away_moves_sizes_less_than_luminosities(self):
        """At z 1 the angular scale is nearly flat in z; ln M/R follows D_L^2 / D_A.  Compared with the same quantities at z +- its error."""
        from sncandler import sky
        z, e, C = 1.0, 0.06, sky.COSMO
        d = D.Dossier("SYNTHETIC")
        d.put("z", z, e, "", "SYNTHETIC")
        d.put("host_logm", 10.5, .15, "log10 Msun")
        d.put("host_sep_arcsec", 2., 0.0, "arcsec")
        lum = np.log(C.luminosity_mpc(z + e) / C.luminosity_mpc(z - e)) / 2
        size = np.log(C.kpc_per_arcsec(z + e) / C.kpc_per_arcsec(z - e)) / 2
        d.extra["host_fit"] = dict(dist_dex_in_mass=2 * lum / np.log(10))
        HC._site(d, found_host(), TRACTOR, None, 10., 20.001, z, z, .0, "standard")
        self.assertAlmostEqual(d.err("host_sep_kpc") / d.get("host_sep_kpc"), size, delta=.002)          # sigma_z / z would be .060, right is .015
        rest = np.sqrt((np.log(10) * .15) ** 2 - (2 * lum) ** 2)
        self.assertAlmostEqual(d.err("v_esc_re") / d.get("v_esc_re"), .5 * np.sqrt(rest ** 2 + (2 * lum - size) ** 2 + (np.log(10) * .075) ** 2), delta=.004)
        self.assertAlmostEqual(HC._sfr_error(D.Dossier("SYNTHETIC"), 0.0, .01)[0], 2 * .001 / .01 / np.log(10), delta=.002)
        d.extra.clear()
        self.assertAlmostEqual(HC._sfr_error(d, 0.0, z)[0], 2 * lum / np.log(10), delta=.001)

    def test_input_redshift_uncertainty_reaches_flow_rates_and_sizes(self):
        def one(z_err):
            d = D.Dossier("SYNTHETIC")
            d.put("z", .02, z_err)
            with mock.patch.object(hostsed, "assemble", return_value=phot(host=dict(TRACTOR))), mock.patch.object(hostsed, "fit", return_value=fit()):
                HC.body(d, HC.given_host(10., 20.), 10., 20.001, .02, .021, .1)
            return d
        a, b = one(.00001), one(.003)
        for k in ("host_logm", "host_log_sfr", "host_re_kpc", "sn_r_kpc"):
            self.assertGreater(b.err(k), a.err(k), k)
            self.assertAlmostEqual(b.get(k), a.get(k), delta=.01)

    def test_good_fit_gives_values_with_total_errors(self):
        d, _ = self.body(phot(), fit())
        self.assertAlmostEqual(d.get("host_logm"), 10.4)
        self.assertAlmostEqual(d.err("host_logm"), 0.153, 2)             # half of the 16-84 % interval with systematics, and 300 km/s
        self.assertGreater(d.get("host_p_logm_above_10"), 0.95)
        self.assertEqual(d.get("host_logm_scale"), "hostsed")
        self.assertEqual(d.get("host_logm_grade"), "ok")
        self.assertAlmostEqual(d.get("host_log_ssfr"), -10.3)
        self.assertEqual(d.get("host_photometry"), "catalogues")
        self.assertIn("decam_r", d.get("host_bands"))

    def test_peculiar_velocity_is_in_the_errors_of_a_nearby_host(self):
        """300 km/s is 10 % of the distance at z_cmb .010: 0.09 dex in mass and star formation, 10 % in kpc; hardly anything at z .1."""
        ir = phot(bands=("galex_fuv", "decam_g", "decam_r", "decam_z", "wise_w1", "wise_w3", "wise_w4"), host=dict(TRACTOR))
        near, far = (self.body(ir, fit(sfr=0.8), z=z, uvir=0.8)[0] for z in (0.009, 0.099))
        for key, alone, dex in (("host_logm", 0.15, 0.087), ("host_log_sfr", 0.45, 0.087), ("host_log_sfr_uvir", far.err("host_log_sfr_uvir"), 0.087)):
            self.assertAlmostEqual(near.err(key), np.hypot(alone, dex), 2, key)
            self.assertAlmostEqual(far.err(key), alone, 2, key)
        for key in ("host_re_kpc", "sn_r_kpc"):
            rel = [d.err(key) / d.get(key) for d in (near, far)]
            self.assertAlmostEqual(np.sqrt(rel[0] ** 2 - rel[1] ** 2), 0.10, 1, key)
            self.assertGreater(rel[0], 0.10, key)
        self.assertAlmostEqual(near.get("host_logm"), far.get("host_logm"))          # an error, not a shift

    def test_bad_grade_is_never_written_under_its_own_key(self):
        f = [dict(code="mass_out_of_range", text="log M = 4.9 is outside 6-12.5", level="bad")]
        d, _ = self.body(phot(), fit(logm=4.9, grades=("bad", "bad", "bad"), flags=f))
        for k in ("host_logm", "host_log_sfr", "host_log_age_lw", "host_p_logm_above_10", "host_logm_scale", "host_log_ssfr", "v_esc_sn"):
            self.assertNotIn(k, d.values)
        self.assertAlmostEqual(d.get("host_logm_rejected"), 4.9)
        self.assertIn("NOT usable", d.values["host_logm_rejected"]["note"])
        self.assertEqual(d.get("host_logm_grade"), "bad")
        self.assertTrue(any("outside" in n for n in d.notes))
        self.assertNotIn("host_logm", d.row())                           # a table read by key cannot pick the number up
        self.assertIn("host_logm_rejected", d.row())

    def test_sparse_wise_reason_on_card(self):
        f = [dict(code="sparse_wise", level="check", text="only one band besides W1 and W2")]
        d, _ = self.body(phot(), fit(grades=("weak", "ok", "ok"), flags=f))
        self.assertEqual(d.get("host_logm_grade"), "weak")
        self.assertIn("W1 and W2", d.values["host_logm"]["note"])
        self.assertNotIn("wider than", d.values["host_logm"]["note"])

    def test_weak_grade_keeps_the_value_and_says_why(self):
        f = [dict(code="sfr_prior", text="the star-formation rate is mostly the prior's", level="check")]
        d, _ = self.body(phot(), fit(grades=("ok", "weak", "ok"), flags=f))
        self.assertEqual(d.get("host_log_sfr_grade"), "weak")
        self.assertIn("grade weak", d.values["host_log_sfr"]["note"])

    def test_dusty_starburst_uv_ir_disagreement_downgrades_the_fit(self):
        ir = phot(bands=("galex_fuv", "decam_g", "decam_r", "decam_z", "wise_w1", "wise_w3", "wise_w4"))
        d, _ = self.body(ir, fit(sfr=-0.1), uvir=0.8)                    # SYNTHETIC M82-like case: fit -0.1, FUV + 22 micron +0.8
        self.assertAlmostEqual(d.get("host_log_sfr_uvir"), 0.8)
        self.assertEqual(d.get("host_log_sfr_grade"), "weak")
        self.assertIn("prefer host_log_sfr_uvir", d.values["host_log_sfr"]["note"])
        d, _ = self.body(ir, fit(sfr=-2.5, p_passive=0.95), uvir=-0.5)          # passive: the infrared is an upper bound, no downgrade
        self.assertEqual(d.get("host_log_sfr_grade"), "ok")
        self.assertIn("UPPER bound", d.values["host_log_sfr_uvir"]["note"])

    def test_uv_and_infrared_rate_needs_a_detected_22_micron_flux(self):
        """SYNTHETIC, dust-free: with W4 noise at 1-2 sigma the rate used to come out up to .6 dex too high and downgraded the fit."""
        def one(w4, w3=(400.0, 40.0), big=False, uv=(5.0, 0.5), down=False):
            p = phot("bigphot" if big else "catalogue", bands=("galex_fuv", "decam_g", "decam_r", "decam_z", "wise_w1", "wise_w3", "wise_w4"),
                     host=dict(distance=dict(mpc=100.0, err_mpc=10.0, source="SYNTHETIC", kind="flow")) if big else None)
            for b, (f, e) in (("galex_fuv", uv), ("wise_w3", w3), ("wise_w4", w4)):
                p.table.loc[p.table.band == b, ["flux", "err_total"]] = f, e
            d = D.Dossier("SYNTHETIC")
            from sncandler import bigphot
            broken = mock.patch.object(hostsed, "sfr_uv_ir", mock.Mock(side_effect=ZeroDivisionError("SIMULATED"))) if down else mock.patch.dict({})
            with mock.patch.object(hostsed, "assemble", mock.Mock(return_value=p)), mock.patch.object(hostsed, "fit", mock.Mock(return_value=fit(sfr=-1.0))), \
                    mock.patch.object(bigphot, "fit", mock.Mock(return_value=fit(sfr=-1.0))), broken:
                HC.body(d, HC.given_host(10.0, 20.0), None, None, 0.03, 0.031, 0.3)
            return d, {a["service"]: (a["status"], a["note"]) for a in d.asked}.get("UV + infrared star formation", ("", ""))
        for w4, w3, big, why in (((3000.0, 2000.0), (400.0, 40.0), False, "S/N 1.5"), ((-900.0, 2000.0), (400.0, 40.0), False, "S/N -0.5"), ((3000.0, 2000.0), (400.0, 40.0), True, "S/N 1.5"),
                                 ((9000.0, 2000.0), (50.0, 40.0), False, "without 12 micron"), ((9000.0, 2000.0), (400.0, 40.0), False, "outside")):
            d, (status, note) = one(w4, w3, big)
            self.assertNotIn("host_log_sfr_uvir", d.values, why)
            self.assertEqual(status, D.NONE)
            self.assertIn(why, note)
            self.assertEqual(d.get("host_log_sfr_grade"), "ok")
        p = phot(bands=("galex_fuv", "decam_g", "decam_r", "decam_z", "wise_w1", "wise_w4"))
        for status, flags, want, said in (("source_down", {"why": "SIMULATED 502"}, D.FAILED, "SIMULATED 502"), ("rejected", {"why": "ghost of a star"}, D.NONE, "rejected: ghost of a star"),
                                          ("limit", {}, D.NONE, "not detected")):
            p.table = p.table.assign(status=["ok"] * 5 + [status], flags=["{}"] * 5 + [json.dumps(flags)])
            p.table.loc[5, "flux"] = np.nan
            a = next(a for a in self.body(p, fit())[0].asked if a["service"] == "UV + infrared star formation")
            self.assertEqual(a["status"], want)                                  # an archive that did not answer is not a galaxy without dust
            self.assertIn(said, a["note"])
        d, _ = one((2000.0, 200.0))                                      # detected: 22 micron dominates, 10 % flux error and .15 dex calibration
        self.assertAlmostEqual(d.err("host_log_sfr_uvir"), 0.16, 2)
        self.assertAlmostEqual(one((2000.0, 200.0), big=True)[0].err("host_log_sfr_uvir"), np.hypot(0.1565, 0.2 / np.log(10)), 2)            # and 10 % in distance
        self.assertEqual(one((2000.0, 200.0), down=True)[1][0], D.FAILED)

    def test_large_galaxy_that_cannot_be_measured_gives_no_number(self):
        f = [dict(code="inside_larger_galaxy", text="NGC 5195 lies inside the D25 ellipse of M51", level="bad")]
        q = phot("bigphot", host=dict(name="NGC 1", a25_arcsec=60.0, size_source="HyperLEDA", catalogue_down=["SGA-2020: HTTP 502"]))
        self.assertTrue(any("SGA-2020 did not answer" in n and "HyperLEDA" in n for n in self.body(q, fit())[0].notes))
        p = phot("bigphot", bad=True, flags=f, host=dict(name="NGC 5195", a25_arcsec=170.0, size_source="SYNTHETIC"))
        d, _ = self.body(p, fit())
        self.assertNotIn("host_logm", d.values)
        self.assertNotIn("host_logm_rejected", d.values)
        self.assertEqual(d.get("host_logm_grade"), "bad")
        self.assertEqual(d.get("host_photometry"), "images")
        self.assertTrue(any("NOT given" in n and "M51" in n for n in d.notes))

    def test_large_galaxy_uses_its_distance_and_image_size(self):
        g = dict(name="SYNTHETIC big", ra=10.0, dec=20.0, a25_arcsec=120.0, q=0.5, pa_deg=30.0, size_source="SYNTHETIC", r50_r_arcsec=40.0, r50_r_err=2.0,
                 distance=dict(mpc=20.0, err_mpc=1.0, mu=31.505, mu_err=0.11, source="SYNTHETIC ladder", kind="ladder", note=""))
        d = D.Dossier("SYNTHETIC")
        d.put("host_sep_arcsec", 18.0, None, "arcsec")
        d.put("host_sep_kpc", 1.65, None, "kpc", "find_host", "at the redshift given to find_host")
        from sncandler import bigphot
        with mock.patch.object(hostsed, "assemble", mock.Mock(return_value=phot("bigphot", host=g))), mock.patch.object(bigphot, "fit", mock.Mock(return_value=fit())) as bf, \
                mock.patch.object(hostsed, "sfr_uv_ir", mock.Mock(return_value={})):
            HC.body(d, HC.given_host(10.0, 20.0), 10.005, 20.0, 0.0045, 0.0050, 0.3)
        self.assertEqual(bf.call_args[0][2]["kind"], "ladder")           # fitted at the measured distance
        self.assertAlmostEqual(d.get("host_distance_mpc"), 20.0)
        self.assertAlmostEqual(d.get("host_logm_z_hel"), .0045)
        self.assertAlmostEqual(d.get("host_logm_dl_mpc"), 20.)
        self.assertEqual(d.get("host_logm_distance_kind"), "ladder")
        self.assertEqual(d.get("host_logm_photometry"), "images")
        self.assertEqual(d.get("host_logm_photometry_hash"), hostsed.photometry_hash(d.extra["host_phot"]))
        self.assertAlmostEqual(d.err("host_re_kpc") / d.get("host_re_kpc"), np.hypot(2 / 40, 1 / 20), 2)           # kpc carry the distance error
        self.assertAlmostEqual(d.get("host_re_arcsec"), 40.0)
        self.assertAlmostEqual(d.get("host_re_kpc"), 40.0 * 20.0e3 * np.radians(1/3600.) / (1 + 0.0045) ** 2)
        self.assertAlmostEqual(d.get("host_sep_kpc"), 18.0 * 20.0e3 * np.radians(1/3600.) / (1 + 0.0045) ** 2)
        self.assertEqual(d.get("host_size_source"), "images")
        self.assertIn("sn_d_dlr", d.values)

    @requires_colour_grid
    def test_archives_down_falls_back_to_the_catalogue_row(self):
        d, _ = self.body(Q.SourceDown("SIMULATED outage"), fit(), hd=found_host())
        self.assertTrue(any(a["status"] == D.FAILED and a["service"] == "host photometry" for a in d.asked))
        self.assertEqual(d.get("host_logm_grade"), "weak")               # a colour mass stands in, marked weak
        self.assertIn("host_logm", d.values)
        self.assertIn("Taylor+11", d.values["host_logm"]["note"])
        self.assertEqual(d.row()["host_logm_scale"], "taylor11")         # 0.16 dex from the other: a table that mixes them must show it
        self.assertAlmostEqual(d.get("host_re_arcsec"), 4.0)             # size from the catalogue row all the same
        self.assertEqual(d.get("host_logm_z_hel"), .03)
        self.assertAlmostEqual(d.get("host_logm_dl_mpc"), HC.sky.COSMO.luminosity_mpc(.031, .03))
        self.assertEqual(d.get("host_logm_distance_kind"), "hubble")
        self.assertEqual(d.get("host_logm_photometry"), "colour")
        from sncandler.measure import tractor_photometry_hash
        self.assertEqual(d.get("host_logm_photometry_hash"), tractor_photometry_hash(TRACTOR))
        self.assertEqual(d.get("host_ls_id"), "7")
        self.assertEqual(d.get("host_phot_ra"), TRACTOR["ra"])

    @requires_colour_grid
    def test_quick_mode_asks_no_photometry_archive(self):
        d, ass = self.body(phot(), fit(), hd=found_host(), mode="quick")
        ass.assert_not_called()
        self.assertIn("host_logm", d.values)
        self.assertIn("host_logm_colour", d.values)
        self.assertIn("sn_d_dlr", d.values)

    @requires_colour_grid
    def test_quick_mode_at_the_galaxys_own_position_reads_its_row(self):
        """No host search has brought the row there: the card used to say that the galaxy has none."""
        t = pd.DataFrame([TRACTOR | dict(sep=0.1)])
        for reply, mass, status in ((mock.Mock(return_value=t), True, D.FOUND), (mock.Mock(return_value=t.assign(sep=9.0)), False, D.NONE),
                                    (mock.Mock(side_effect=Q.SourceDown("SIMULATED")), False, D.FAILED)):
            with mock.patch.object(hostsed, "_ls_rows", reply):
                d, ass = self.body(phot(), fit(), sn=None, mode="quick")
            ass.assert_not_called()
            self.assertEqual(("host_logm" in d.values, "host_re_kpc" in d.values), (mass, mass))
            self.assertEqual(next(a["status"] for a in d.asked if a["service"] == "Legacy Surveys"), status)

    def test_galaxy_alone_has_no_supernova_site(self):
        d, _ = self.body(phot(host=dict(TRACTOR)), fit(), sn=None)
        self.assertIn("host_re_kpc", d.values)
        for k in ("sn_d_dlr", "sn_r_kpc", "v_esc_sn"):
            self.assertNotIn(k, d.values)

    @requires_colour_grid
    def test_colour_mass_far_from_the_fit_is_said(self):
        d, _ = self.body(phot(), fit(logm=11.6), hd=found_host())
        self.assertTrue(any("differ by more than 0.5 dex" in n for n in d.notes))


def spec_rows():
    """SYNTHETIC hostspectra.search / measure / combine replies: an SDSS fibre at the host's z and a DESI one of another object."""
    s = pd.DataFrame([dict(survey="SDSS", release="DR17", kind="fibre", id="spec-1", ra=10.0, dec=20.0, sep_arcsec=0.1, sep_sn_arcsec=4.0, aperture_arcsec=1.5, snr=20.0,
                           z=0.0301, z_ok=True, flux_calibrated=True, size_mb=0.2, covers_centre=True, covers_sn=False),
                      dict(survey="DESI", release="DR1", kind="fibre", id="desi-2", ra=10.0003, dec=20.0, sep_arcsec=1.1, sep_sn_arcsec=4.5, aperture_arcsec=0.75, snr=8.0,
                           z=0.2100, z_ok=True, flux_calibrated=True, size_mb=0.1, covers_centre=True, covers_sn=False),
                      dict(survey="MaNGA", release="DR17", kind="ifu", id="8000-12701", ra=10.0, dec=20.0, sep_arcsec=0.2, sep_sn_arcsec=4.0, aperture_arcsec=16.0, snr=np.nan,
                           z=0.0301, z_ok=True, flux_calibrated=True, size_mb=200.0, covers_centre=True, covers_sn=True)])
    s.attrs.update(down={"LAMOST": "SIMULATED outage"}, asked=["SDSS", "DESI", "LAMOST", "MaNGA", "MUSE"])
    m = pd.DataFrame([dict(survey="SDSS", id="spec-1", kind="fibre", ra=10.0, dec=20.0, z=0.0301, aperture_arcsec=1.5, snr_per_A=20.0, represents="centre", flux_calibrated=True,
                           continuum_method="nnls", bpt="SF", whan="SF", ew_ha=25.0, ew_ha_err=1.0, flags=[dict(what="oh_pp04_o3n2", code="x", text="SYNTHETIC reason, with a comma", level="check"), dict(what="all", code="y", text="a note", level="note")], dn4000=1.3, dn4000_err=0.02, sep_sn_arcsec=4.0, **{"class": "star-forming"}),
                      dict(survey="DESI", id="desi-2", kind="fibre", ra=10.0003, dec=20.0, z=0.2100, aperture_arcsec=0.75, snr_per_A=8.0, represents="centre", flux_calibrated=True,
                           continuum_method="nnls", bpt="", whan="", ew_ha=0.2, ew_ha_err=0.5, dn4000=1.9, dn4000_err=0.05, sep_sn_arcsec=4.5, **{"class": "passive"})])
    return s, m


class Spectra(Env):
    def test_agn_halpha_upper_bound_has_no_detection_confidence(self):
        s, m = spec_rows()
        m = m.iloc[:1].assign(log_sfr_ha_ap=np.nan, log_sfr_ha_ap_err=np.nan, log_sfr_ha_ap_upper=-1.88,
                              log_sfr_ha_ap_limit_kind="agn_halpha", log_sfr_ha_ap_flag="check", **{"class": "AGN"})
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(HSP, "search", return_value=s), mock.patch.object(HSP, "fetch", return_value=pd.DataFrame()), \
                mock.patch.object(HSP, "measure", return_value=m), mock.patch.object(HC, "_fibre"):
            HC.spectra(d, HC.given_host(10., 20.), None, None, .03, .031, .02)
        self.assertNotIn("hostspec_log_sfr_ha_ap", d.values)
        limit = d.values["hostspec_log_sfr_ha_ap_upper"]
        self.assertEqual(limit["value"], -1.88)
        self.assertIn("AGN", limit["note"])
        self.assertNotIn("95 %", limit["note"])
        self.assertEqual(d.get("hostspec_ew_halpha"), 25.)

    def test_hostspec_does_not_retry_disabled_dust_query(self):
        s, m = spec_rows()
        with mock.patch.object(HSP, "search", return_value=s), mock.patch.object(HSP, "fetch", return_value=pd.DataFrame()), \
                mock.patch.object(HSP, "measure", return_value=m) as meas, mock.patch.object(HC, "_fibre"):
            D.build("SYNTHETIC", 10., 20., .03, at_host=True, parts=("hostspec",))
        self.assertIsNone(meas.call_args.kwargs["ebv_mw"])
        self.assertIsNotNone(meas.call_args.kwargs["z_cmb"])

    def test_bad_limit_and_foreground_sfr_are_not_usable(self):
        s, m = spec_rows()
        m = m.assign(log_sfr_ha_ap=[np.nan, 0.2], log_sfr_ha_ap_err=[np.nan, .1], log_sfr_ha_ap_lower=[-1., np.nan],
                     log_sfr_ha_ap_flag=["bad", "note"])
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(HSP, "search", return_value=s), mock.patch.object(HSP, "fetch", return_value=pd.DataFrame()), \
                mock.patch.object(HSP, "measure", return_value=m), mock.patch.object(HC, "_fibre"):
            rows = HC.spectra(d, HC.given_host(10., 20.), None, None, .03, .031, .02)
        self.assertNotIn("hostspec_log_sfr_ha_ap_lower", d.values)
        self.assertEqual(rows.iloc[1]["log_sfr_ha_ap_flag"], "bad")

    def test_repeated_spectra_share_the_sed_distance_error(self):
        s, m = spec_rows()
        m = m.assign(z=.03, aperture_arcsec=1.5, log_sfr_ha_ap=0., log_sfr_ha_ap_err=.1)
        d = D.Dossier("SYNTHETIC")
        d.extra["host_fit"] = dict(dist_dex_in_mass=.2, z_cmb_equiv=.01567)
        with mock.patch.object(HSP, "search", return_value=s), mock.patch.object(HSP, "fetch", return_value=pd.DataFrame()), \
                mock.patch.object(HSP, "measure", return_value=m) as meas, mock.patch.object(HC, "_fibre"):
            HC.spectra(d, HC.given_host(10., 20.), None, None, .03, .031, .02)
        self.assertEqual(meas.call_args.kwargs["z_cmb"], .01567)
        self.assertAlmostEqual(d.err("hostspec_log_sfr_ha_ap"), np.hypot(.2, .1/np.sqrt(2)), delta=.005)
        details = next(x for x in d.get("hostspec_by_aperture") if x["quantity"] == "log_sfr_ha_ap")
        self.assertAlmostEqual(details["err"], np.hypot(.2, .1/np.sqrt(2)))

    def test_discordant_spectra_without_target_redshift_do_not_mix(self):
        d, seen, *_ = self.run_spectra(z=None)
        self.assertNotIn("used", seen)
        self.assertNotIn("hostspec_class", d.values)
        self.assertTrue(any("redshifts disagree" in n for n in d.notes))
        self.assertEqual(len(d.get("hostspec_list")), 2)

    def test_order_prefers_good_redshifts_then_calibration_and_snr(self):
        s, _ = spec_rows()
        s = s.assign(z_ok=[True, True, False], flux_calibrated=[True, True, True], snr=[10., 50., 100.])
        self.assertEqual(HC._order(s).survey.tolist(), ["DESI", "SDSS", "MaNGA"])
        s = s.assign(z_ok=["1", "True", "False"], flux_calibrated=["1", "False", "True"])
        self.assertEqual(HC._order(s).survey.tolist(), ["SDSS", "DESI", "MaNGA"])

    def test_real_combiner_keeps_aperture_measurements_separate(self):
        """SYNTHETIC measured rows through the actual hostspectra.combine interface."""
        s, m = spec_rows()
        m = m.assign(z=[.0301, .03], snr_per_A=[10., 30.], ew_ha=[25., 7.],
                     log_sfr_ha_ap=[0.2, -1.0], log_sfr_ha_ap_err=[0.1, 0.2])
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(HSP, "search", return_value=s), mock.patch.object(HSP, "fetch", return_value=pd.DataFrame()), \
                mock.patch.object(HSP, "measure", return_value=m) as meas, mock.patch.object(HC, "_fibre"):
            HC.spectra(d, HC.given_host(10., 20.), None, None, .03, .031, .02)
        self.assertEqual(meas.call_args.kwargs["z_cmb"], .031)
        self.assertIsNone(meas.call_args.kwargs["z"])     # preserve each spectrum's wavelength redshift
        self.assertEqual(d.get("hostspec_ew_halpha"), 7.)
        self.assertEqual(d.get("hostspec_log_sfr_ha_ap"), -1.)
        self.assertIn("0.75", d.values["hostspec_ew_halpha"]["note"])
        detail = d.get("hostspec_by_aperture")
        self.assertEqual({r["value"] for r in detail if r["quantity"] == "ew_ha"}, {25., 7.})
        np.testing.assert_allclose(sorted(r["value"] for r in detail if r["quantity"] == "log_sfr_ha_ap"), [-1., .2])

    def test_spectrum_without_redshift_is_listed_and_explained(self):
        s, m = spec_rows()
        empty = pd.DataFrame([dict(survey="SDSS", id="spec-1", kind="fibre",
                                   flags=[HSP.flag("all", "no_redshift", "no redshift given or in the archive", "bad")])])
        for rows in (empty, pd.concat([empty, m.iloc[1:].assign(z=.03)], ignore_index=True)):
            d = D.Dossier("SYNTHETIC")
            with mock.patch.object(HSP, "search", return_value=s), mock.patch.object(HSP, "fetch", return_value=pd.DataFrame()), \
                    mock.patch.object(HSP, "measure", return_value=rows):
                retained = HC.spectra(d, HC.given_host(10., 20.), None, None, .03, .031, .02)
            self.assertEqual(len(retained), len(rows))
            self.assertEqual(len(d.get("hostspec_list")), 2)
            self.assertTrue(any("no redshift" in msg for msg in d.get("hostspec_flags")))
            self.assertEqual("hostspec_class" in d.values, len(rows) > 1)
            if len(rows) > 1:
                self.assertEqual(d.get("hostspec_class"), "passive")
                self.assertIn("best of 1 measured", d.values["hostspec_file"]["note"])

    def test_spectrum_uses_measured_luminosity_distance(self):
        from sncandler import sky
        s, m = spec_rows()
        d = D.Dossier("SYNTHETIC")
        d.put("host_distance_mpc", 25., 1.0, "Mpc")
        with mock.patch.object(HSP, "search", return_value=s), mock.patch.object(HSP, "fetch", return_value=pd.DataFrame()), \
                mock.patch.object(HSP, "measure", return_value=m) as meas, mock.patch.object(HC, "_fibre") as fib:
            HC.spectra(d, HC.given_host(10., 20.), None, None, .03, .031, .02)
        zdist = meas.call_args.kwargs["z_cmb"]
        self.assertAlmostEqual(sky.COSMO.luminosity_mpc(zdist, .03), 25., places=6)
        self.assertEqual(fib.call_args.args[-1], zdist)

    def run_spectra(self, z=0.030, z_err=0.0002):
        s, m = spec_rows()
        seen = {}

        def combine(use):
            seen["used"] = list(use.survey)
            return pd.DataFrame([dict(represents="centre", quantity="ew_ha", value=25.0, err=1.0, n=1, chi2nu=np.nan, used=["SDSS:spec-1"], left_out=[], apertures=[1.5],
                                      contradictions=[], flag=""),
                                 dict(represents="supernova site", quantity="oh_pp04_o3n2", value=8.6, err=0.05, n=1, chi2nu=np.nan, used=["x"], left_out=[], apertures=[2.0],
                                      contradictions=[], flag="check")])
        d = D.Dossier("SYNTHETIC")
        tab = pd.DataFrame(dict(wave_vac=[5000.0], flux=[1.0], ivar=[1.0]))
        with mock.patch.object(HSP, "search", mock.Mock(return_value=s)), mock.patch.object(HSP, "fetch", mock.Mock(return_value=tab)) as fetch, \
                mock.patch.object(HSP, "measure", mock.Mock(return_value=m)) as meas, mock.patch.object(HSP, "combine", combine), \
                mock.patch.object(HC, "_fibre", mock.Mock()) as fib:
            HC.spectra(d, HC.given_host(10.0, 20.0), 10.001, 20.0005, z, z, 0.02, z_err=z_err)
        return d, seen, fetch, meas, fib

    def test_photometric_redshift_keeps_or_refuses_spectra(self):
        self.assertEqual(self.run_spectra(0.10, z_err=0.03)[1]["used"], ["SDSS"])       # 0.07 away, 2.3 sigma: may be the galaxy
        d, seen = self.run_spectra(0.12, z_err=0.05)[:2]                             # both 0.03 and 0.21 are possible: neither is taken
        self.assertNotIn("used", seen)
        self.assertTrue(any("too uncertain to choose" in n for n in d.notes))

    def test_lists_measures_combines(self):
        d, seen, fetch, meas, fib = self.run_spectra()
        self.assertEqual(fetch.call_count, 2)                                    # the cube is listed, not downloaded
        self.assertEqual(len(d.get("hostspec_list")), 2)
        self.assertEqual(d.get("hostspec_cubes")[0]["size_mb"], 200.0)
        self.assertEqual(meas.call_args.kwargs["method"], "nnls")
        self.assertEqual(seen["used"], ["SDSS"])                                 # the z 0.21 spectrum is another object: not combined
        self.assertTrue(any("0.21000" in n and "not combined" in n for n in d.notes))
        self.assertEqual(d.get("hostspec_class"), "star-forming")
        self.assertAlmostEqual(d.get("hostspec_ew_halpha"), 25.0)
        self.assertAlmostEqual(d.get("hostspec_oh_pp04_o3n2_site"), 8.6)         # another region gets its own key
        self.assertIn("12+log O/H (O3N2) (SN site)", d.card("en"))
        self.assertIn("see hostspec_flags", d.values["hostspec_oh_pp04_o3n2_site"]["note"])
        self.assertEqual(d.get("hostspec_flags"), ["oh_pp04_o3n2: SYNTHETIC reason, with a comma"])            # a flag without its reason helps nobody
        self.assertIn("SYNTHETIC reason, with a comma", d.card("en"))
        self.assertIn("hostspec_sn_light_in_fibre", d.values)
        fib.assert_called_once()                                                 # an SDSS 3" fibre: carried to the whole galaxy
        st = {a["service"]: a["status"] for a in d.asked}
        self.assertEqual((st["LAMOST"], st["MUSE"], st["SDSS"]), (D.FAILED, D.NONE, D.FOUND))    # down is not the same as nothing there

    def test_fibre_near_the_centre_of_a_big_galaxy_is_the_centre(self):
        s, m = spec_rows()
        m = m.iloc[:1].assign(represents="off-centre", sep_centre_arcsec=1.7)       # SYNTHETIC: 1.7" from the catalogued centre of a 170" galaxy
        got = {}
        for re in (170.0, 4.0):
            d = D.Dossier("SYNTHETIC")
            d.put("host_re_arcsec", re, None, "arcsec")
            with mock.patch.object(HSP, "search", mock.Mock(return_value=s)), mock.patch.object(HSP, "fetch", mock.Mock(return_value=pd.DataFrame())), \
                    mock.patch.object(HSP, "measure", mock.Mock(return_value=m)), mock.patch.object(HC, "_fibre", mock.Mock()), \
                    mock.patch.object(HSP, "combine", lambda use: got.setdefault(re, list(use.represents)) and pd.DataFrame(columns=["represents", "quantity", "value", "err", "n", "apertures", "contradictions", "flag"])):
                HC.spectra(d, HC.given_host(10.0, 20.0), None, None, 0.030, 0.030, 0.02)
        self.assertEqual(got, {170.0: ["centre"], 4.0: ["off-centre"]})

    def test_a_limit_of_the_rate_in_the_aperture_is_shown_where_there_is_no_rate(self):
        s, m = spec_rows()
        m = m.assign(z=0.0301, log_sfr_ha_ap_lower=[-1.5, np.nan], log_sfr_ha_ap_upper=[np.nan, -2.5], represents=["centre", "off-centre"])
        rate = pd.DataFrame([dict(represents="centre", quantity="log_sfr_ha_ap", value=-1.0, err=0.1, n=1, apertures=[1.5], contradictions=[], flag="")])
        for best, have in ((rate.iloc[:0], {"hostspec_log_sfr_ha_ap_lower", "hostspec_log_sfr_ha_ap_upper_off"}), (rate, {"hostspec_log_sfr_ha_ap", "hostspec_log_sfr_ha_ap_upper_off"})):
            d = D.Dossier("SYNTHETIC")
            with mock.patch.object(HSP, "search", mock.Mock(return_value=s)), mock.patch.object(HSP, "fetch", mock.Mock(return_value=pd.DataFrame())), \
                    mock.patch.object(HSP, "measure", mock.Mock(return_value=m)), mock.patch.object(HSP, "combine", mock.Mock(return_value=best)), mock.patch.object(HC, "_fibre", mock.Mock()):
                HC.spectra(d, HC.given_host(10.0, 20.0), None, None, 0.030, 0.030, 0.02)
            self.assertEqual({k for k in d.values if "sfr_ha_ap" in k}, have)
        d = D.Dossier("SYNTHETIC")
        d.put("hostspec_log_sfr_ha_ap_lower", -1.5, None, "log10 Msun/yr")
        self.assertIn("log SFR in the aperture >", d.card("en"))

    def test_nothing_public(self):
        e = pd.DataFrame(columns=HSP.COLUMNS)
        e.attrs.update(down={}, asked=["SDSS", "DESI"])
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(HSP, "search", mock.Mock(return_value=e)):
            self.assertIsNone(HC.spectra(d, HC.given_host(10.0, 20.0), None, None, 0.03, 0.03, 0.02))
        self.assertEqual(d.status("hostspec"), D.NONE)
        self.assertFalse([k for k in d.values if k.startswith("hostspec_")])


class Build(Env):
    def test_galaxy_alone_offline_and_card(self):
        with mock.patch.object(Q, "fetch", fake_fetch()), mock.patch.object(hostsed, "assemble", mock.Mock(return_value=phot(host=dict(TRACTOR)))), \
                mock.patch.object(hostsed, "fit", mock.Mock(return_value=fit(grades=("ok", "ok", "bad"), flags=[dict(code="chi2_high", text="no model fits", level="bad")]))), \
                mock.patch.object(hostsed, "sfr_uv_ir", mock.Mock(return_value={})), mock.patch.object(HSP, "search", mock.Mock(side_effect=Q.SourceDown("SIMULATED"))):
            d = HC.host(ra=10.0, dec=20.0, z=0.03, at_host=True)
        self.assertEqual(d.get("host_class"), "given")
        self.assertEqual(d.status("lightcurve"), D.NOT_ASKED)
        self.assertEqual(d.status("hostspec"), D.FAILED)
        self.assertIn("host_logm", d.values)
        for lang, head, bad in (("en", "- stellar mass", "age (NOT usable)"), ("zh", "- 恒星质量", "恒星年龄（不能用）")):
            c = d.card(lang)
            self.assertIn(head, c)
            self.assertIn(bad, c)
            self.assertNotIn("mass grade", c)                                    # an 'ok' grade is not printed
            self.assertNotIn("- where the supernova sits", c)                    # no empty sub-heading

    def test_supernova_position_without_the_name_step_asks_no_resolver(self):
        f = fake_fetch()

        def strict(url, params=None, *a, **k):
            if "sesame" in url or "wis-tns" in url or "alerce" in url:
                raise AssertionError("a resolver was asked: " + url)
            return f(url, params, *a, **k)
        with mock.patch.object(Q, "fetch", strict), mock.patch.object(D, "tns_post", mock.Mock(side_effect=AssertionError("TNS asked"))):
            d = D.build("my SN", 210.774, 54.274, 0.01, parts=("dust", "host"), host_mode="quick")
        self.assertEqual(d.get("name"), "my SN")
        self.assertEqual(d.status("name"), D.NOT_ASKED)
        self.assertEqual(d.get("host_class"), "no_host")

    def test_modes_are_checked(self):
        with self.assertRaises(ValueError):
            D.build(ra=1.0, dec=2.0, host_mode="best")
        with self.assertRaises(ValueError):
            D.build("SN 2011fe", at_host=True)

    def test_cli(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(Q, "fetch", fake_fetch()), redirect_stdout(out), redirect_stderr(err):
            cli.main(["host", "10.0", "20.0", "--z", "0.03", "--at-host", "--quick", "--lang", "en"])
        self.assertIn("[3 Host]", out.getvalue())
        self.assertIn("public archives", err.getvalue())
        with self.assertRaises(SystemExit):
            cli.main(["host"])
        with self.assertRaises(SystemExit):
            cli.main(["host", "SN 2011fe", "--at-host"])


if __name__ == "__main__":
    unittest.main()

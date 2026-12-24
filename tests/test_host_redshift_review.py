"""SYNTHETIC. The same close image must not conceal incompatible redshifts."""

import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sncandler import dossier as D, hosts as H, query as Q


def scene(values):
    ls = pd.DataFrame([dict(ra=150.0, dec=0.0, type="SER", shape_r=2.0, shape_e1=0.0, shape_e2=0.0, flux_r=100.0)])
    spec = pd.DataFrame([dict(ra=150.0, dec=0.0, z=z, sep=0.0) for z in values])
    return Q.decide_tables(150.0001, 0.0, 0.05, dict(ls=ls, desi=spec), z_err=0.001)


class HostRedshiftReview(unittest.TestCase):
    def test_conflict(self):
        for zs, state in [([0.2], "inconsistent"), ([0.05, 0.2], "ambiguous")]:
            with self.subTest(state=state):
                d = scene(zs)
                self.assertEqual(d.host.zspec_state, state)
                self.assertEqual(d.klass, "doubtful")
                self.assertTrue(np.isnan(d.row()["p_host"]))
                self.assertAlmostEqual(d.host.ra, 150.0)
                self.assertIn(state, d.row()["reasons"])

    def test_consistent(self):
        d = scene([0.05])
        self.assertEqual(d.klass, "firm")
        self.assertGreaterEqual(d.p_host, H.NEARBY.p_firm)

    def test_centre(self):
        for zs, state in [([0.2], "inconsistent"), ([0.05, 0.2], "ambiguous")]:
            with self.subTest(state=state):
                card = D.Dossier("SYNTHETIC")
                with patch.object(Q, "find_host", return_value=(scene([]), {}, {})):
                    hd = D._host(card, 150.0001, 0.0, 0.05, 0.001, None, False)
                self.assertEqual(card.get("host_class"), "firm")
                rows = pd.DataFrame([dict(z=z, sep=i * 0.1) for i, z in enumerate(zs)])
                with patch.object(Q, "sdss_redshifts", return_value=rows), patch.object(Q, "desi_redshifts", return_value=pd.DataFrame()):
                    D._host_centre_z(card, hd, 0.05, 0.001)
                self.assertEqual(hd["state"], state)
                self.assertEqual(hd["klass"], "doubtful")
                self.assertEqual(card.get("host_class"), "doubtful")
                self.assertNotIn("host_p_host", card.values)
                self.assertNotIn("host_p_none", card.values)
                self.assertIsNone(D.choose_redshift([], hd)[0])
                if state == "ambiguous":
                    self.assertNotIn("host_zspec", card.values)

    def test_photometric_transient_redshift(self):
        """A spectrum 0.10 from a redshift known to 0.10 says little; one 0.35 away belongs to another galaxy."""
        for z, state, klass in ((.6, "uncertain", "firm"), (.85, "inconsistent", "doubtful")):
            hd = dict(klass="firm", decision=scene([]), zspec=None)
            rows = pd.DataFrame([dict(z=z, sep=.1)])
            with patch.object(Q, "sdss_redshifts", return_value=rows), patch.object(Q, "desi_redshifts", return_value=pd.DataFrame()):
                D._host_centre_z(D.Dossier("SYNTHETIC"), hd, .5, .1)
            self.assertEqual((hd["state"], hd["klass"]), (state, klass))
            self.assertAlmostEqual(hd["zspec"], z)

    def test_different_surveys(self):
        ls = pd.DataFrame([dict(ra=150., dec=0., type="SER", shape_r=2., shape_e1=0., shape_e2=0., flux_r=100.)])
        rows = pd.DataFrame([dict(ra=150., dec=0., z=.05, sep=.1)])
        other = rows.assign(z=.08)
        d = Q.decide_tables(150., 0., .05, dict(ls=ls, desi=rows, sdss=other))
        self.assertEqual(d.klass, "doubtful")
        self.assertIn("discordant_spectra", d.review_flags)
        for extra, state in ((other, "ambiguous"), (other.assign(sep=3.), "consistent")):
            hd = dict(klass="firm", decision=scene([]), zspec=None)
            with patch.object(Q, "desi_redshifts", return_value=rows), patch.object(Q, "sdss_redshifts", return_value=extra):
                D._host_centre_z(D.Dossier("SYNTHETIC"), hd, .05, .001)
            self.assertEqual(hd["state"], state)
            if state == "ambiguous":
                self.assertIsNone(hd["zspec"])
            else:
                self.assertAlmostEqual(hd["zspec"], .05)
                self.assertIn("3.00 arcsec", hd["decision"].nearby_spectra[0])

    def test_blend_point_source_and_nearby_spectrum(self):
        ls = pd.DataFrame([dict(ra=150., dec=0., type="SER", shape_r=2., shape_e1=0., shape_e2=0., flux_r=100.)])
        star = pd.DataFrame([dict(ra=150., dec=0., Gmag=22., pm_snr=30., plx_snr=0.)])
        far = pd.DataFrame([dict(ra=150.+3/3600, dec=0., z=.05)])
        for table, flag in ((dict(ls=ls, gaia=star), "stellar_overlap"), (dict(ls=ls.assign(type="PSF")), "point_source"),
                            (dict(ls=ls.assign(pmra=40., pmdec=0., parallax=0., pmra_ivar=1., pmdec_ivar=1., parallax_ivar=1.)), "stellar_overlap")):
            d = Q.decide_tables(150.00001, 0., .05, dict(**table, desi=far))
            self.assertEqual(d.klass, "doubtful")
            self.assertTrue(np.isnan(d.p_host))
            self.assertTrue(np.isnan(d.host.zspec))
            self.assertIn(flag, d.row()["review_flags"])
            self.assertIn("3.00 arcsec", d.row()["nearby_spectra"])
        d = Q.decide_tables(150.00001, 0., .05, dict(ls=ls, gaia=star.assign(ra=150.+2/3600)))
        self.assertEqual(d.review_flags, [])

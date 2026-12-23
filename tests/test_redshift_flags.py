"""Offline host-redshift regressions. All positions, redshifts and archive replies are synthetic."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sncandler import dossier as D, hosts as H, query as Q


def catalogue(n=1, **columns):
    return pd.DataFrame(dict(ra=150.0 + np.arange(n) / 36000, dec=0., z=.02, z_err=.00004, **columns))


class NedFlags(unittest.TestCase):
    def test_technique_is_the_first_character(self):
        yes = ["SLS", "S1L ", " sun ", "SCO", "SLS?", "SSN", "SPEC"]
        no = ["PUN", "PSE", " pml ", "UUN", "IUN", "MUN", "LUN", "PHOT", "", "  ", None, np.nan, pd.NA]
        flags = yes + no
        t = catalogue(len(flags), prefname="synthetic", prefphytype="G", zflag=flags, z_bibcode="synthetic")
        with patch.object(Q, "tap", return_value=t.rename(columns={"z_err": "zunc"})):
            out = Q.ned_redshifts(150., 0.)
        self.assertEqual(out.is_spec.tolist(), [True] * len(yes) + [False] * len(no))
        self.assertEqual(out.zflag.iloc[2], " sun ")
        self.assertIn("bibcode", out)

    def test_empty_or_all_missing_flags(self):
        for n, flags in ((0, {"zflag": np.nan}), (2, {"zflag": np.nan}), (1, {})):
            t = catalogue(n, prefname="synthetic", prefphytype="G", **flags)
            with patch.object(Q, "tap", return_value=t):
                result = Q.ned_redshifts(150., 0.)
            self.assertEqual(result.is_spec.tolist(), [False] * n)
            self.assertEqual(result.is_spec.dtype, bool)

    def test_replay_ignores_stale_positive_flags_but_keeps_positions(self):
        for flag in ("PUN", "UUN", "SSN", "SLS?", None):
            with self.subTest(flag=flag):
                t = catalogue(zflag=flag, is_spec=True)
                v = H.redshift_vote(150., 0., .02, t)
                self.assertTrue(np.isnan(v.zspec))
                result = Q.decide_tables(150., 0., .02, {"ned": t}, nearby=False)
                self.assertAlmostEqual(result.host.ra, 150.)
                self.assertEqual(result.host.zspec_state, "none")
                self.assertTrue(t.is_spec.iloc[0])      # offline input is reusable

    def test_old_photo_z_cannot_reject_a_host(self):
        pos = H.Vote("SURVEY", 150., 0.)
        t = catalogue(zflag="PUN", is_spec=True).assign(z=.08)
        result = Q.decide_tables(150., 0., .02, {"ned": t}, extra_votes=[pos])
        self.assertEqual(result.host.zspec_state, "none")
        t["zflag"] = "SLS"
        result = Q.decide_tables(150., 0., .02, {"ned": t}, extra_votes=[pos])
        self.assertEqual(result.host.zspec_state, "inconsistent")


class CatalogueInputs(unittest.TestCase):
    def test_specz_filters_saved_rows_without_discarding_another_survey(self):
        t = catalogue(4, src=["NED", "NED", "GLADE", "SDSS"], zflag=["PUN", "SUN", None, None],
                      f_dL=[None, None, 2, None], is_spec=[True, True, True, True])
        self.assertEqual(H.SpecZ(t).t.src.tolist(), ["NED", "SDSS"])
        self.assertEqual(H.SpecZ(t.iloc[:1]).at(150., 0.)[2], "none")

    def test_boolean_flags_in_saved_or_user_tables(self):
        for value in (False, "False", "0", 0, "", "unknown", np.nan, pd.NA, None):
            with self.subTest(flag=value):
                t = catalogue(is_spec=value)
                self.assertTrue(np.isnan(H.redshift_vote(150., 0., .02, t).zspec))
                self.assertEqual(Q.decide_tables(150., 0., .02, {"ned": t}).host.zspec_state, "none")
        for value in (True, " True ", 1, "1", np.bool_(True)):
            with self.subTest(flag=value):
                t = catalogue(is_spec=value)
                self.assertEqual(H.redshift_vote(150., 0., .02, t).zspec, .02)
                self.assertEqual(Q.decide_tables(150., 0., .02, {"ned": t}).host.zspec_src, "NED")

    def test_unflagged_tables_and_explicit_opt_out(self):
        for key in ("ned", "glade"):
            self.assertEqual(Q.decide_tables(150., 0., .02, {key: catalogue()}).host.zspec_state, "none")
        for key in ("sdss", "desi"):
            r = Q.decide_tables(150., 0., .02, {key: catalogue()}, extra_votes=[H.Vote("SURVEY", 150., 0.)])
            self.assertEqual(r.host.zspec_src, key.upper())
        self.assertEqual(H.redshift_vote(150., 0., .02, catalogue(), spectroscopic=True).zspec, .02)
        self.assertEqual(H.redshift_vote(150., 0., .02, catalogue(zflag="SLS")).zspec, .02)
        self.assertTrue(np.isnan(H.redshift_vote(150., 0., .02, catalogue(zflag="SLS", is_spec=False)).zspec))

    def test_uncertainty_belongs_to_the_spectrum(self):
        # A photometric record lies exactly at the centre. The spectrum is 0.1 arcsec away.
        t = catalogue(2, is_spec=[False, True], zflag=["PUN", "SLS"])
        t.loc[0, "z_err"] = .012
        tables = {"ned": t}
        result = Q.decide_tables(150., 0., .02, tables)
        with patch.object(Q, "find_host", return_value=(result, {}, tables)):
            hd = D._host(D.Dossier("synthetic"), 150., 0., .02, .001, .1, False)
        self.assertEqual(hd["src"], "NED")
        self.assertAlmostEqual(hd["zspec_err"], .00004)

    def test_centre_query_skips_false_and_unknown_flags(self):
        centre = H.decide(150., 0., .02, [H.Vote("SURVEY", 150., 0.)])
        hd = dict(klass="firm", decision=centre, zspec=None)
        t = catalogue(3, is_spec=["False", None, "True"], sep=[0., .1, .2]).assign(z=[.04, .05, .02])
        with patch.object(Q, "sdss_redshifts", return_value=pd.DataFrame()), \
                patch.object(Q, "vizier_redshifts", return_value=t), patch.object(Q, "desi_redshifts", return_value=pd.DataFrame()):
            D._host_centre_z(D.Dossier("synthetic"), hd, .02, .001)
        self.assertEqual(hd["zspec"], .02)


class GladeFlags(unittest.TestCase):
    def test_nearby_join_skips_unknown_flags_and_uses_2mrs(self):
        leda = pd.DataFrame(dict(ra=[150.], dec=0., PGC=1, logD25=1., logR25=0., PA=0.))
        for missing in ({}, {"f_dL": np.nan}, {"f_dL": 1}, {"f_dL": ""}):
            with self.subTest(flag=missing):
                glade = pd.DataFrame(dict(ra=[150.], dec=0., PGC=1, zhelio=.018, **missing))
                twomrs = pd.DataFrame(dict(ra=[150.], dec=0., cz=6000.))
                with patch.object(Q, "vizier", side_effect=[leda, glade, twomrs]):
                    t = Q.nearby_galaxies(150., 0.)
                self.assertEqual(t.z_src.tolist(), ["2MRS"])

    def test_glade_needs_a_spectroscopic_flag_and_the_existing_redshift_cut(self):
        t = catalogue(5, f_dL=["3", "2", "1", None, "3"]).rename(columns={"z": "zhelio"})
        t.loc[4, "zhelio"] = Q.GLADE_ZMIN / 2
        with patch.object(Q, "vizier", return_value=t):
            out = Q.vizier_redshifts(150., 0.)
        self.assertEqual(out.is_spec.tolist(), [True, False, False, False, False])

    def test_distance_estimate_can_check_position_but_is_not_a_spectrum(self):
        big = catalogue(a_arcsec=30., z_kind="distance", z_src="GLADE+")
        c = H.catalogued(150., 0., .02, big)
        self.assertEqual(c.zstate.iloc[0], "consistent")
        self.assertTrue(np.isnan(c.zspec.iloc[0]))
        r = H.decide_nearby(150., 0., .02, [], big=big)
        self.assertIsNotNone(r.host)
        self.assertTrue(np.isnan(r.host.zspec))
        self.assertEqual(r.evidence["spec"], "none")

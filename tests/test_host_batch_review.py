"""SYNTHETIC host-search failures and resumed input changes."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sncandler import query as Q, dossier as D


class BatchReview(unittest.TestCase):
    def test_incomplete(self):
        with patch.object(Q, "gather", return_value=({}, dict(ls="SYNTHETIC failure"))):
            d, bad, _ = Q.find_host(150.0, 0.0, 0.05)
            self.assertEqual(d.status, "incomplete")
            self.assertEqual(d.klass, "incomplete")
            self.assertTrue(np.isnan(d.p_none))
            self.assertIn("incomplete", str(d))
            card = D.Dossier("SYNTHETIC")
            D._host(card, 150.0, 0.0, 0.05, 0.001, None, False)
            self.assertEqual(card.get("host_class"), "incomplete")
            self.assertNotIn("host_p_none", card.values)
        with patch.object(Q, "gather", return_value=({}, {})):
            d, _, _ = Q.find_host(150.0, 0.0, 0.05)
            self.assertEqual(d.klass, "no_host")
            self.assertTrue(np.isfinite(d.p_none))

    def test_changed_input(self):
        with TemporaryDirectory() as tmp, patch.object(Q, "gather", return_value=({}, {})) as mocked:
            out = Path(tmp) / "SYNTHETIC.csv"
            table = pd.DataFrame([dict(name="SYNTHETIC", ra=150.0, dec=0.0, z=0.05)])
            Q.find_hosts(table, out, verbose=False)
            for k, v in [("ra", 151.0), ("dec", 1.0), ("z", 0.02), ("z_err", 0.005), ("z", np.nan)]:
                table[k] = v
                Q.find_hosts(table, out, verbose=False)
                Q.find_hosts(table, out, verbose=False)
            self.assertEqual(mocked.call_count, 6)
            self.assertTrue(np.isnan(pd.read_csv(out).z.iat[0]))

    def test_long_ids_remain_exact_across_missing_hosts_and_resume(self):
        ls = pd.DataFrame([dict(ra=150., dec=0., type="SER", shape_r=2., shape_e1=0., shape_e2=0.,
                                flux_r=100., ls_id=10**16 + 1)])
        with TemporaryDirectory() as tmp, patch.object(Q, "gather", side_effect=[({"ls": ls}, {}), ({}, {})]) as mocked:
            out = Path(tmp) / "SYNTHETIC.csv"
            rows = [dict(name=str(i), ra=150.+i, dec=0., z=.05) for i in (0, 1)]
            for _ in range(2):
                t = Q.find_hosts(rows, out, verbose=False)
                self.assertEqual(t.host_source_id[0], "10000000000000001")
                self.assertTrue(pd.isna(t.host_source_id[1]))
                self.assertIn("10000000000000001", out.read_text())
            self.assertEqual(mocked.call_count, 2)

    def test_the_other_input_columns_come_back(self):
        with TemporaryDirectory() as tmp, patch.object(Q, "gather", return_value=({}, {})):
            src, out = Path(tmp) / "SYNTHETIC.csv", Path(tmp) / "out.csv"
            src.write_text("name,survey,ra,dec,z,host_logm,status\nA,one,150,0,.05,10.50,x\nA,two,150,0,.05,9.1,\nB,one,151,0,.05,,y\n")
            for table in (src, pd.read_csv(src)):
                Q.find_hosts(table, out, verbose=False)
                t = pd.read_csv(out)
                self.assertEqual(t.survey.tolist(), ["one", "two", "one"])          # A twice: by position, not by name
                self.assertEqual(t.host_logm.tolist()[:2], [10.5, 9.1])
                self.assertEqual(t.in_status.tolist()[::2], ["x", "y"])
                self.assertEqual(t.status.tolist(), ["no_host"] * 3)
                self.assertEqual(list(t.columns[:5]), ["name", "ra", "dec", "z", "z_err"])

    def test_pass_through_nullable_ids_remain_exact_in_memory_and_csv(self):
        data = pd.DataFrame(dict(name=["001", "002"], ra=[150., 151.], dec=0.,
                                 HOST_OBJID=pd.array([2**53 + 1, None], dtype="Int64")), index=[9, 8])
        with TemporaryDirectory() as tmp, patch.object(Q, "gather", return_value=({}, {})):
            out = Path(tmp) / "SYNTHETIC.csv"
            for _ in range(2):
                t = Q.find_hosts(data, out, verbose=False)
                self.assertEqual(str(t.HOST_OBJID.iat[0]), "9007199254740993")
                self.assertTrue(pd.isna(t.HOST_OBJID.iat[1]))
                self.assertIn("9007199254740993", out.read_text())

    def test_distance_frame_is_explicit_and_part_of_each_cache_key(self):
        ls = pd.DataFrame([dict(ra=150.+1/3600, dec=0., type="EXP", shape_r=1., shape_e1=0., shape_e2=0.,
                                flux_r=100., flux_g=80.)])
        data = pd.DataFrame(dict(name="SYNTHETIC", ra=150., dec=0., z=.01, z_cmb=[.009, .011]))
        with TemporaryDirectory() as tmp, patch.object(Q, "gather", return_value=({"ls": ls}, {})) as gather:
            out = Path(tmp) / "out.csv"
            default = Q.find_hosts(data, out, verbose=False)
            self.assertEqual(default.sep_kpc.nunique(), 1)
            gather.reset_mock()
            for _ in range(2):
                result = Q.find_hosts(data, out, z_cmb_column="z_cmb", verbose=False)
                self.assertEqual(result.z_cmb.tolist(), [.009, .011])
                self.assertLess(result.sep_kpc.iat[0], result.sep_kpc.iat[1])
                self.assertLess(result.logm_proxy.iat[0], result.logm_proxy.iat[1])
                self.assertEqual(gather.call_count, 2)
            data.loc[0, "z_cmb"] = np.nan
            result = Q.find_hosts(data, out, z_cmb_column="z_cmb", verbose=False)
            self.assertTrue(pd.isna(result.sep_kpc.iat[0]))
            self.assertEqual(gather.call_count, 3)

    def test_no_input_column_replaces_another(self):
        t = pd.DataFrame(dict(name=["A"], ra=[150.], dec=[0.], in_status=["mine"], status=["x"]))
        with TemporaryDirectory() as tmp, patch.object(Q, "gather", return_value=({}, {})):
            r = Q.find_hosts(t, Path(tmp) / "out.csv", verbose=False).iloc[0]
        self.assertEqual((r.status, r.in_status, r.in_in_status), ("no_host", "mine", "x"))

    def test_a_change_of_rules_recomputes_saved_rows(self):
        with TemporaryDirectory() as tmp, patch.object(Q, "gather", return_value=({}, {})) as mocked:
            row, out = [dict(name="SYNTHETIC", ra=150., dec=0., z=.05)], Path(tmp) / "out.csv"
            for revision, calls in ((Q.RULES_REVISION, 1), (Q.RULES_REVISION, 1), (Q.RULES_REVISION + 1, 2)):
                with patch.object(Q, "RULES_REVISION", revision):
                    Q.find_hosts(row, out, verbose=False)
                self.assertEqual(mocked.call_count, calls)

    def test_survey_name_can_identify_two_explosions(self):
        hits = [dict(objname="2021aaa"), dict(objname="2024bbb")]
        with patch.object(D, "tns_ready", return_value=True), patch.object(D, "tns_post", return_value=hits), \
                patch.object(D, "sesame") as alternate, patch.object(D, "_dust"), \
                patch.object(D, "_lightcurve") as lc, patch.object(D, "_spectra") as spectra:
            d = D.build("ZTF21aaaaaaa", ra=11., dec=2., parts=("name", "lightcurve", "spectra"))
            self.assertEqual(d.get("tns_candidates"), ["2021aaa", "2024bbb"])
            self.assertIsNone(d.get("iau_name", None))
            alternate.assert_not_called()
            lc.assert_not_called()
            spectra.assert_not_called()

    def test_profile_requires_the_same_centre_and_exact_identifier(self):
        from sncandler import hosts as H, hostcard
        from types import SimpleNamespace
        table = pd.DataFrame([dict(ra=150., dec=0., type="SER", shape_r=2., shape_e1=0., shape_e2=0.,
                                   flux_r=100., ls_id=float(10**16 + 1))])
        with self.assertRaisesRegex(ValueError, "ls_id"):
            H.candidates_from_tractor(table)
        h = SimpleNamespace(catalog="LS", ra=150.001, dec=0., source_id=10**16)
        hd = dict(decision=SimpleNamespace(host=h), tables={"ls": table})
        self.assertIsNone(hostcard._tractor_row(hd))

"""Offline tests of sncandler.samples on SYNTHETIC catalogues.  Run: python -m pytest -q tests/test_samples.py"""
import sys, unittest, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sncandler import moment_slopes, samples as S

A = 1 / 3600


def table(name, ra, dec=None, z=.05, **k):
    return pd.DataFrame(dict(name=name, ra=ra, dec=np.zeros(len(name)) if dec is None else dec, z=z, **k))


class Merge(unittest.TestCase):
    def test_uncertain_redshift_cannot_bridge_incompatible_photometric_rows(self):
        t = table(list("abc"), 10 + np.array([0., .25, .7]) * A, z=[.15, .20, .60], ez=[.03, .20, .03])
        o, r = S.merge_supernovae(t, z_err="ez")
        self.assertEqual(list(o.sn_id), [0, 0, 1])
        self.assertEqual(r["refused_pairs"], [(0, 2), (1, 2)])
        self.assertEqual(list(r["conflicts"].sn_id), [0, 1])  # even the singleton needs review
        details = r["refused_details"]
        self.assertEqual(list(details.reason), ["redshift", "group redshift"])
        np.testing.assert_allclose(details.sep_arcsec, [.7, .45], atol=1e-7)
        np.testing.assert_allclose(details.delta_z, [.45, .40])
        np.testing.assert_allclose(details.z_limit, 3 * np.hypot([.03, .20], .03))
        self.assertTrue(details.delta_days.isna().all())
        # Two names can link rows before either end of a conflicting pair is considered on the sky.
        t = table(["a", "a", "b", "b"], [np.nan, 10., 10. + .3 * A, np.nan],
                  z=[.15, .20, np.nan, .60], ez=[.03, .20, .1, .03])
        o, r = S.merge_supernovae(t, z_err="ez")
        self.assertEqual(list(o.sn_id), [0, 0, 1, 1])
        self.assertEqual(r["refused_pairs"], [(1, 2)])

    def test_same_name_keeps_photometric_conflict_for_review(self):
        t = table(["a", "a", "b", "b"], [10., 10., 20., 20.], z=[.15, .60, .15, .21], ez=.03)
        o, r = S.merge_supernovae(t, z_err="ez")
        self.assertEqual(list(o.sn_id), [0, 0, 1, 1])
        self.assertEqual(list(r["conflicts"].reason), ["redshift"])
        self.assertAlmostEqual(r["conflicts"].dz.iloc[0], .45)
        self.assertTrue(r["refused_details"].empty)

    def test_invalid_uncertainty_cannot_erase_a_disagreement(self):
        t = table(["a", "b"], [10., 10.], z=[.15, .60], ez=[np.inf, .03], pk=[60000., 60100.])
        o, r = S.merge_supernovae(t, z_err="ez")
        self.assertEqual(list(o.sn_id), [0, 1])
        _, r = S.merge_supernovae(t, z_err="ez", peak="pk")
        self.assertEqual(list(r["refused_details"].reason), ["redshift, date"])
        self.assertEqual(list(r["refused_details"].delta_days), [100.])

    def test_undated_row_does_not_join_two_supernovae(self):
        t = table(["a", "x", "b"], [10, 10 + .3 * A, 10 + .7 * A], pk=[58200.0, np.nan, 59400.0])
        o, r = S.merge_supernovae(t, peak="pk")
        self.assertEqual(list(o.sn_id), [0, 0, 1])                       # with the nearer one
        self.assertEqual(r["refused_pairs"], [(0, 2), (1, 2)])
        self.assertEqual(list(r["refused_details"].reason), ["date", "group date"])
        self.assertEqual([list(q) for q in r["conflicts"].rows], [[0, 1], [2]])
        self.assertTrue(r["conflicts"].reason.str.contains("another supernova").all())
        o, r = S.merge_supernovae(t.drop(columns="pk").assign(z=[.05, np.nan, .09]))       # the same with redshifts
        self.assertEqual(o.sn_id.nunique(), 2)

    def test_every_disagreement_is_listed(self):
        o, r = S.merge_supernovae(table(["a1b", "a1b"], [10.0, 10.0], pk=[58000.0, 59200.0]), peak="pk")
        self.assertEqual((o.sn_id.nunique(), list(r["conflicts"].reason), r["conflicts"]["dt"][0]), (1, ["date"], 1200))
        o, r = S.merge_supernovae(table(["SN 2019abc", "2019abc", "2019ABC"], [np.nan, 10.0, 200.0], [np.nan, 0.0, 40.0]))
        self.assertEqual((o.sn_id.nunique(), list(r["conflicts"].reason)), (1, ["position"]))
        self.assertGreater(r["conflicts"].max_sep[0], 3e5)
        o, r = S.merge_supernovae(table(["a", "b"], [10.0, 50.0]))
        self.assertEqual((o.sn_id.nunique(), len(r["conflicts"]), "reason" in r["conflicts"]), (2, 0, True))

    def test_names(self):
        none = ["N/A", "N/A", "unknown", "unknown", "--", "--", "<NA>", "<NA>", "-9", "-9", None, np.nan, "", "Anonymous", "anonymous"]
        o, _ = S.merge_supernovae(table(none, 5.0 * np.arange(len(none))))
        self.assertEqual(o.sn_id.nunique(), len(none))
        o, _ = S.merge_supernovae(table(["1234.0", "1234", "1234"], [np.nan] * 3, sv=["P", "P", "Q"]), survey="sv")
        self.assertEqual(list(o.sn_id), [0, 0, 1])
        self.assertEqual({S.normal_name(q) for q in ("SN  2011fe", "sn_2011fe", "AT2011FE ", "2011fe")}, {"2011fe"})

    def test_crossmatch_without_position(self):
        a, b = table(["p", "q", "r"], [10.0, np.nan, 20.0]), table(["s", "t"], [np.nan, 10.0 + .5 * A])
        j, s, k = S.crossmatch(a, b)
        self.assertEqual((list(j), list(k)), ([1, -1, -1], [1, 0, 0]))
        np.testing.assert_allclose(s, [.5, np.nan, np.nan], atol=1e-6)


    def test_missing_coordinates_and_survey_are_not_evidence(self):
        t = table(["101", "101", "a", "b"], [10, 90, -999, -999], [0, 0, -999, -999], sv=[None] * 4)
        out, report = S.merge_supernovae(t, survey="sv")
        self.assertEqual(report["supernovae"], 4)
        np.testing.assert_array_equal(S.crossmatch(t, t)[0], [0, 1, -1, -1])
        self.assertEqual(list(out.name), list(t.name))
        with self.assertRaisesRegex(ValueError, "radius"):
            S.crossmatch(t, t, radius=-1)
        with self.assertRaisesRegex(ValueError, "radius"):
            S.merge_supernovae(t, radius=-1)
        with self.assertRaisesRegex(ValueError, "sn_id"):
            S.merge_supernovae(t.assign(sn_id="original"))

    def test_name_column_as_string_and_fits_bytes(self):
        t = table([b"SN 2011fe ", "2011fe", b"N/A", b"N/A"], [np.nan] * 4)
        out, _ = S.merge_supernovae(t, names="name")
        self.assertEqual(list(out.sn_id), [0, 0, 1, 2])


class ValidationGroups(unittest.TestCase):
    def test_large_and_missing_identifiers(self):
        i = 2 ** 60
        for v in (pd.Series([i, i + 1, pd.NA], dtype="Int64"), [i, i + 1, np.nan]):
            with self.assertWarns(UserWarning):
                h = S.host_key(v)
            self.assertEqual(list(h[:2]), [str(i), str(i + 1)])
        with self.assertWarns(UserWarning):
            h = S.host_key(["~no id, row 1", None, b"galaxy  ", "galaxy"])
        self.assertNotEqual(h[0], h[1])
        self.assertEqual(h[2], h[3])

    def test_components_keep_both_duplicates_and_siblings_together(self):
        # One SN in two releases, two different host assignments and a missing one.
        sn = [0, 0, 1, 2, 2, 3, None, None]
        host = ["a", "b", "a", "b", None, "c", None, None]
        with self.assertWarns(UserWarning):
            g = S.validation_groups(sn, host)
        self.assertEqual(len(set(g)), 4)
        self.assertEqual(len(set(g[:5])), 1)
        self.assertEqual(len(set(S.host_folds(g, n_folds=4))), 4)
        with self.assertRaises(ValueError):
            S.validation_groups(sn, host[:3])
        for f in (0, 1, 2.5, -2):
            with self.assertRaisesRegex(ValueError, "n_folds"):
                S.host_folds(g, n_folds=f)
        with self.assertRaisesRegex(ValueError, "at least two"):
            S.host_folds(["a"] * 10)

    def test_matching_numeric_ids_across_inputs(self):
        identifiers = [1, 1., 2, np.float32(2), 3, "001", "002"]
        np.testing.assert_array_equal(S.host_key(identifiers), ["1", "1", "2", "2", "3", "001", "002"])
        g = S.validation_groups(identifiers, ["a", "b", "c", "d", "a", "x", "y"])
        assert g[0] == g[1] == g[4] and g[2] == g[3] and len(set(g)) == 4
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            k = S.host_key([0] * 7 + [1], zero_is_missing=False)
            np.testing.assert_array_equal(S.host_key(k), k)
            assert len(set(S.host_folds(k, 2)[:7])) == 1

    def test_known_zero_convention(self):
        g = S.validation_groups(np.arange(8), [0] * 7 + [1], zero_is_missing=False)
        self.assertEqual(len(set(g)), 2)
        with self.assertWarns(UserWarning):
            g = S.validation_groups(np.arange(4), ["0", "0", "a", "a"], zero_is_missing=True)
        self.assertEqual(len(set(g)), 3)


class Hosts(unittest.TestCase):
    def test_missing_ids_are_hosts_of_their_own(self):
        h = np.r_[np.arange(100.0), np.full(100, np.nan)]
        with self.assertWarnsRegex(UserWarning, "100 of 200 rows have no host id"):
            f = S.host_folds(h)
        self.assertEqual(list(np.bincount(f)), [40] * 5)                  # one host called 'nan' gave 120, 20, 20, 20, 20
        for v in ([None, "NGC 1", "", "NGC 1", "-", "n/a"], pd.Series([pd.NA, "NGC 1", "nan", "NGC 1", "None", "-999"]),
                  np.ma.masked_array([1, 7, 1, 7, 1, 1], mask=[1, 0, 1, 0, 1, 1])):
            with self.assertWarns(UserWarning):
                k = S.host_key(v)
            self.assertEqual((len(set(k)), k[1]), (5, k[3]))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertEqual(list(S.host_key(k)), list(k))            # a second pass changes and says nothing
        with self.assertRaises(ValueError):
            S.host_key(np.arange(3), 4)

    def test_zero_as_no_host(self):
        """SNANA files hold HOSTGAL_OBJID 0 for a supernova without a host; a host numbered 0 is left alone."""
        for v in (np.zeros(40, int), np.r_[np.zeros(12), 7, 7, np.arange(100, 180)], ["0"] * 5 + ["n1", "n2"]):
            with self.assertWarnsRegex(UserWarning, "0 is read as none"):
                k = S.host_key(v)
            self.assertEqual(len(set(k)), len(v) - (len(v) == 94))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for v in (np.arange(100) // 2, [0, 0, 0, 1, 2], np.repeat([0, 1, 2], [500, 50, 40])):
                self.assertEqual(len(set(S.host_key(v))), len(set(v)))

    def test_complete_ids_give_the_folds_of_earlier_versions(self):
        h = np.repeat(["n7", "n10", "a", "b2", "zz"], 2)
        u, gi = np.unique(h, return_inverse=True)
        f = np.arange(5) % 3
        np.random.default_rng(4).shuffle(f)
        np.testing.assert_array_equal(S.host_folds(h, 3, 4), f[gi])

    def test_groups_of_moment_slopes(self):
        with self.assertWarns(UserWarning):
            g = moment_slopes._groups(np.array(["a", None, None, "a", None], object), 5)
        self.assertEqual([list(q) for q in g], [[0, 3]])

    def test_a_missing_position_written_as_zero_joins_nothing(self):
        t = pd.DataFrame(dict(name=["2024aa", "2024bb", "2024cc", "2024dd"], ra=[0.0, 0.0, 0.0, 0.0], dec=[0.0, 0.0, 0.0, 1e-4], z=[0.05, np.nan, np.nan, 0.05]))
        out, report = S.merge_supernovae(t)
        self.assertEqual((out.sn_id.nunique(), report["joined"]["position"]), (4, 0))
        self.assertEqual(S.crossmatch(t, t)[0].tolist(), [-1, -1, -1, 3])

    def test_floats(self):
        for v in ([1.0, None], pd.Series([1, pd.NA], dtype="Int64"), np.ma.masked_array([1, 99], mask=[0, 1]), pd.array([1.0, None], "Float64")):
            np.testing.assert_array_equal(S.floats(v), [1.0, np.nan])

    def test_nullable_labels_and_astropy_masks(self):
        from astropy.utils.masked import Masked
        for dtype in ("string", "Int64"):
            np.testing.assert_array_equal(S.row_labels(pd.Series([1, 2], dtype=dtype), 2, "survey").astype(str), ["1", "2"])
            with self.assertRaisesRegex(ValueError, "survey"):
                S.row_labels(pd.Series([1, pd.NA], dtype=dtype), 2, "survey")
        v = Masked(np.array([7, 7, 7]), mask=[0, 1, 0])
        np.testing.assert_array_equal(S.floats(v), [7., np.nan, 7.])
        with self.assertWarns(UserWarning):
            self.assertEqual(len(set(S.host_key(v))), 2)
        self.assertEqual(len(set(S.validation_groups(v, ["a", "b", "c"]))), 2)


if __name__ == "__main__":
    unittest.main()

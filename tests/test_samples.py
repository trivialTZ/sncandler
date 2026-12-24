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
    def test_undated_row_does_not_join_two_supernovae(self):
        t = table(["a", "x", "b"], [10, 10 + .3 * A, 10 + .7 * A], pk=[58200.0, np.nan, 59400.0])
        o, r = S.merge_supernovae(t, peak="pk")
        self.assertEqual(list(o.sn_id), [0, 0, 1])                       # with the nearer one
        self.assertEqual(r["refused_pairs"], [(0, 2), (1, 2)])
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

    def test_floats(self):
        for v in ([1.0, None], pd.Series([1, pd.NA], dtype="Int64"), np.ma.masked_array([1, 99], mask=[0, 1]), pd.array([1.0, None], "Float64")):
            np.testing.assert_array_equal(S.floats(v), [1.0, np.nan])


if __name__ == "__main__":
    unittest.main()

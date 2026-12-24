"""Offline tests of labels: the family map, years in designations, merging with reasons, agreement tables.
The label strings are the forms real sources use (TNS, WISeREP, ZTF DR2, survey expert types); the supernova names and
the label sets of the merge / compare cases are SYNTHETIC.  Run: python -m pytest -q tests/test_labels.py

Choices: a Ca-rich label that is not an Ia ('SN Ib-Ca-rich') is non-Ia; '09dc' counts as 03fg (super-Chandrasekhar); 'SN Ien' is
non-Ia; 'norm' is normal; the TNS class 'Galaxy' (the transient was a galaxy) is non-Ia; 'Gal-E' templates give None.
"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from sncandler import labels as L

TABLE = {
    "SN Ia": "normal", "Ia": "normal", "snia-cosmo": "normal", "norm": "normal", "Ia-norm": "normal", "norm/04gs": "normal", "Norm=Y": "normal",
    "SN Ia-91T-like": "91T", "91t": "91T", "99aa": "91T", "norm/99aa": "91T", "99aa/91t": "91T", "Ia-91T": "91T",
    "SN Ia-91bg-like": "91bg", "91bg/86G": "91bg", "Ia-91bg": "91bg",
    "SN Iax[02cx-like]": "Iax", "iax": "Iax", "Ia-02cx": "Iax",
    "SN Ia-SC": "03fg", "03fg": "03fg", "Ia-03fg": "03fg", "SN Ia-09dc-like": "03fg",
    "SN Ia-CSM": "CSM", "csm": "CSM", "Ia-csm": "CSM",
    "SN Ia-pec": "pec", "02es": "pec", "18byg": "pec", "00cx": "pec", "19yvq": "pec", "SN Ia-Ca-rich": "pec", "Norm=N": "pec",
    "SN II": "non-Ia", "SN IIn": "non-Ia", "SN Ic-BL": "non-Ia", "SLSN-I": "non-Ia", "TDE": "non-Ia", "TDE-H-He": "non-Ia", "IIn-pec": "non-Ia",
    "Ic-norm": "non-Ia", "SN Ib-Ca-rich": "non-Ia", "SN Ien": "non-Ia", "NA/Unknown": None, "Galaxy": "non-Ia", "AGN": "non-Ia", "Nova": "non-Ia", "Other": "non-Ia", "SN I-faint": "non-Ia",
    "SN": "unknown", "SN I": "unknown", "SN Ia?": "unknown", "Ia?": "unknown", "SN Ia*": "unknown", "SN*": "unknown",
    # spellings of papers, telegrams and hand-made tables
    "Type II": "non-Ia", "SN Type II": "non-Ia", "SN-II": "non-Ia", "Type IIP supernova": "non-Ia", "CC": "non-Ia", "CCSN": "non-Ia", "SN CC": "non-Ia",
    "core-collapse": "non-Ia", "Core collapse SN": "non-Ia", "non-Ia": "non-Ia", "SN non-Ia": "non-Ia", "not a type Ia": "non-Ia", "PISN": "non-Ia",
    "Seyfert 2": "non-Ia", "dwarf nova": "non-Ia", "Supernova Type Ib/c": "non-Ia",
    "Type Ia": "normal", "SN-Ia": "normal", "type Ia supernova": "normal", "SN Type Ia-91bg": "91bg", "Type Iax": "Iax", "SN-Ia-CSM": "CSM", "type Ia pec": "pec",
    # classes of alert brokers and simulated challenges
    "SESN": "non-Ia", "SNcc-II": "non-Ia", "KN": "non-Ia", "KN_K17": "non-Ia", "VS": "non-Ia", "YSO": "non-Ia", "LPV": "non-Ia", "EB/EW": "non-Ia", "RRLab": "non-Ia",
    "CEP": "non-Ia", "DSCT": "non-Ia", "Microlensing": "non-Ia", "asteroid": "non-Ia", "SNIa-SALT3": "normal", "SNIa-91bg": "91bg", "SNIax": "Iax",
    "abnormal Ia": "unknown", "SNIa/SNIb": "unknown", "Transient": "unknown", "notSNoffnuclear": "unknown",
    # a text that the map cannot read is not an empty label
    "Ia/Ic": "unknown", "typ la": "unknown", "E2": "unknown",
    "": None, "unclassified": None, "Computed-Ia": None, "Computed-IIP": None, "Gal-E": None, "Gal-Sc": None, None: None, float("nan"): None,
}


class Family(unittest.TestCase):
    def test_table(self):
        bad = {k: (L.family(k), v) for k, v in TABLE.items() if L.family(k) != v}
        self.assertEqual(bad, {})

    def test_plain_kept_apart_and_spacing(self):
        self.assertEqual([L.family(x, plain="Ia") for x in ("SN Ia", "  sn   ia ", "snia-cosmo", "Ia-norm")], ["Ia", "Ia", "Ia", "normal"])
        self.assertEqual(L.family("SN Ia (phot)"), "normal")
        self.assertTrue(L.REMOVE.isdisjoint({"normal", "91T", "unknown"}))

    def test_years(self):
        self.assertEqual(L.years_of("SN 2020abcde"), {2020})
        cases = {"SN 2019abc": {2019}, "AT2026anrn": {2026}, "ZTF18aaqcozd": {2018}, "PS1-13ab": {2013}, "PS15bwh": {2015}, "ASASSN-14lp": {2014},
                 "iPTF13ebh": {2013}, "SNF20080514-002": {2008}, "LSQ12gdj": {2012}, "1999ac": {1999}, "DES14X3taz": {2014}, "M101": set(), "foo": set()}
        self.assertEqual({k: L.years_of(k, pivot=26) for k in cases}, cases)
        self.assertEqual(L.years_of("19abc", pivot=26), {2019})
        self.assertEqual(L.years_of("27abc", pivot=26), {1927})
        self.assertEqual([L.year_test({2019}, {2020}), L.year_test({2016}, {2019}), L.year_test(set(), {2019}), L.year_test({2019}, set())],
                         ["ok", "mismatch", "no_record_year", "no_sn_year"])


class Merge(unittest.TestCase):
    """SYNTHETIC label sets for one supernova."""
    def test_photometric_suffix_never_vetoes_a_spectrum(self):
        for label in ("SN II (phot)", "SN II Photometric", "SN II (PHOTOMETRIC) "):
            m = L.merge(["SN Ia", label])
            self.assertEqual((m["family"], m["remove"]), ("normal", False))
            self.assertEqual([r["label"] for r in m["photometric"]], [label])
        self.assertIsNone(L.merge(["SN Ia (phot)"])["family"])

    def test_year_and_date_checks_use_distinct_information(self):
        # A spectrum observed in 2019 does not turn an old designation into a 2019 event. With no
        # designation year for a source, test the MJD window even within the same calendar year.
        m = L.merge(["SN Ia", "SN II", "91bg"], names=["2019abc", "2009abc", "M101-SN"],
                    sn_names=["SN 2019abc"], mjd=[58500., 58501., 58750.], sn_mjd=58500.)
        self.assertEqual((m["family"], m["remove"]), ("normal", False))
        self.assertEqual(len(m["ignored"]), 2)
        self.assertIn("250 d apart", m["reason"])
        self.assertIsNone(L.merge(["SN II"], mjd=[58750.], sn_mjd=58500.)["family"])

    def test_scalar_and_nullable_metadata(self):
        self.assertEqual(L.merge("SN Ia")["family"], "normal")
        wrong_year = L.merge(["SN II"], names="SN 2009abc", sn_names="SN 2019abc")
        self.assertIsNone(wrong_year["family"])
        m = L.merge(["SN Ia", "SN II"], names=["2019abc", pd.NA], match=[pd.NA, " Position "],
                    kinds=[pd.NA, "spec"], mjd=[pd.NA, pd.NA])
        self.assertEqual(m["family"], "normal")
        self.assertEqual(len(m["ignored"]), 1)
        with self.assertRaises(ValueError):
            L.merge(["SN Ia", "91bg"], names=["2019abc"])

    def test_subtype_wins_over_plain_and_rule_a(self):
        m = L.merge(["SN Ia", "91bg"], sources=["TNS", "ZTF DR2"], names=["2019abc", "ZTF19aaaaaaa"], sn_names=["SN 2019abc", "ZTF19aaaaaaa"])
        self.assertEqual((m["family"], m["remove"], m["conflict"], m["subtype_given"]), ("91bg", True, False, True))
        self.assertIn("year agrees", m["reason"])

    def test_position_and_wrong_year_never_count(self):
        m = L.merge(["SN Ia", "SN II", "SN Ia-91bg-like"], sources=["TNS", "TNS", "WISeREP"], names=["2019abc", "2019abd", "2009xyz"],
                    match=["name", "position", "alias"], sn_names=["2019abc"])
        self.assertEqual((m["family"], m["remove"]), ("normal", False))
        self.assertEqual(sorted(r["why"][:12] for r in m["ignored"]), ["matched by p", "record 2009x"])

    def test_no_year_uses_dates(self):
        m = L.merge(["SN Ia-pec"], sources=["X"], names=["M101-SN"], mjd=[55000.0], sn_names=["SN 2011fe"], sn_mjd=55800.0)
        self.assertIsNone(m["family"])
        m = L.merge(["SN Ia-pec"], sources=["X"], names=["M101-SN"], mjd=[55790.0], sn_names=["SN 2011fe"], sn_mjd=55800.0)
        self.assertEqual(m["family"], "pec")

    def test_conflict_photometric_computed_prefer(self):
        m = L.merge(["norm", "SN Ia-91T-like"], sources=["ZTF DR2", "TNS"])
        self.assertEqual((m["family"], m["remove"], m["flag_91T"]), ("conflict", False, True))
        m = L.merge(["SN Ia", "SN II"], sources=["A", "B"])
        self.assertEqual((m["family"], m["remove"]), ("conflict", True))
        m = L.merge(["SN Ia", "SN II", "Computed-IIP"], sources=["spec", "phot", "WISeREP"], kinds=["spec", "phot", "spec"])
        self.assertEqual((m["family"], len(m["photometric"]), len(m["ignored"])), ("normal", 1, 1))
        m = L.merge(["Ia-norm", "SN Ia-91bg-like"], sources=["OWN", "TNS"], prefer=["OWN"])
        self.assertEqual((m["family"], m["remove"], [r["source"] for r in m["beside"]]), ("normal", False, ["TNS"]))
        self.assertEqual(L.merge(["SN", "SN Ia?"])["family"], "unknown")
        self.assertIsNone(L.merge([])["family"])


    def test_spelling_does_not_keep_a_core_collapse_supernova(self):
        for lab in ("SN Type II", "CCSN", "non-Ia"):
            m = L.merge([lab, "SN Ia"])
            self.assertEqual((m["family"], m["remove"]), ("conflict", True), lab)

    def test_unread_label_is_reported(self):
        m = L.merge(["Ia/Ic", "SN Ia"], sources=["paper", "TNS"])
        self.assertEqual((m["family"], m["remove"], m["unread"]), ("normal", False, ["Ia/Ic"]))
        self.assertIn("paper 'Ia/Ic' -> unknown (label not recognised)", m["reason"])
        m = L.merge(["Ia/Ic"])
        self.assertEqual(m["family"], "unknown")
        self.assertTrue(m["reason"].startswith("label not recognised"), m["reason"])
        m = L.merge(["", "Computed-Ia"])
        self.assertEqual((m["family"], m["unread"]), (None, []))


class Compare(unittest.TestCase):
    def test_missing_ids_do_not_establish_a_match(self):
        for key in (None, float("nan"), "  "):
            with self.assertRaisesRegex(ValueError, "missing"):
                L.compare({key: "SN II"}, {key: "SN Ia"})

    def test_duplicate_ids_cannot_be_matched_by_row_order(self):
        a = pd.Series(["SN Ia", "SN II"], index=["same", "same"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            L.compare(a, a.iloc[::-1])

    def test_missing_family_on_either_side(self):
        a = pd.Series(["91bg", pd.NA, "SN Ia", None, "SN Ia?"], dtype="string")
        b = pd.Series([None, "91T", "unclassified", pd.NA, "SN Ia"], dtype="string")
        result = L.compare(a, b)
        self.assertEqual(result["rows"].category.tolist(), ["no_label"] * len(a))
        self.assertTrue(result["disagreements"].empty)
        self.assertEqual(result["by_family"].no_label.sum(), len(a))

    def test_categories(self):
        a = pd.Series({"s1": "norm", "s2": "91t", "s3": "91bg", "s4": "norm", "s5": "csm", "s6": None, "s7": "norm"})       # SYNTHETIC
        b = pd.Series({"s1": "SN Ia", "s2": "SN Ia-91T-like", "s3": "SN Ia", "s4": "SN Ia-91T-like", "s5": "SN IIn", "s6": "SN Ia", "s8": "SN Ia"})
        r = L.compare(a, b, names=("DR2", "TNS"))
        self.assertEqual(r["n"], 6)
        self.assertEqual(dict(r["rows"].category), dict(s1="plain_vs_subtype", s2="same", s3="plain_vs_subtype", s4="differ", s5="differ", s6="no_label"))
        by = r["by_family"]
        self.assertEqual(by.loc["normal", "n"], 2)
        self.assertEqual(by.loc["91T", "agree"], 1.0)
        self.assertEqual((by.loc["normal", "agree"], by.loc["normal", "consistent"]), (0.0, 0.5))
        self.assertEqual(sorted(r["disagreements"].index), ["s4", "s5"])
        self.assertEqual(r["table"].loc["normal", "Ia (no subtype)"], 1)


class Probabilities(unittest.TestCase):
    def test_what_counts(self):
        nan = float("nan")
        for prob, want, top in ((0.93, 0.93, 0.93), ({"SNIa": 0.91, "SNII": 0.05, "SNIbc": 0.04}, 0.91, 0.91), ({"SN": 0.67, "AGN": 0.33}, nan, 0.67),
                                ({"SNIa-norm": 0.6, "SN Ia-91T": 0.1, "SNIa-91bg": 0.2, "SNIax": 0.1}, 0.7, 0.7), ({"SNIa": 0.5, "SN": 0.2, "SNII": 0.3}, 0.5, 0.7),
                                ({"stamp": {"SN": 0.7, "AGN": 0.3}, "curve": {"SNIa": 0.6, "SNII": 0.4}}, 0.6, 0.6), (None, nan, nan), ({}, nan, nan),
                                ({"SNIa": nan, "SNII": 1.0}, nan, 0.0), ({"some broker": 0.9}, nan, 0.9)):
            r = L.p_ia(prob)
            self.assertEqual([str(round(r["p_ia"], 9)), str(round(r["p_ia_max"], 9))], [str(want), str(float(top))], prob)
        self.assertIn("0.40", L.p_ia({"SNIa": 0.4})["p_ia_note"])
        self.assertEqual(L.p_ia({"a": {"SNIa": 0.8, "SNII": 0.2}, "b": {"SNIa": 0.3, "SNII": 0.7}})["p_ia_all"], {"a": 0.8, "b": 0.3})
        for bad in (1.2, -0.1, {"SNIa": 5}):
            with self.assertRaises(ValueError):
                L.p_ia(bad)

    def test_a_probability_is_never_a_type(self):
        plain = L.merge(["SN II"], sources=["TNS"])
        self.assertNotIn("p_ia", plain)
        both = L.merge(["SN II"], sources=["TNS"], prob={"SNIa": 0.99, "SNII": 0.01})
        self.assertEqual({k: both[k] for k in plain}, plain)                    # nothing else changes
        self.assertEqual(both["p_ia"], 0.99)                                    # and the spectrum does not touch the probability
        r = L.merge([], prob=0.999)
        self.assertEqual((r["family"], r["remove"], r["p_ia"]), (None, False, 0.999))


if __name__ == "__main__":
    unittest.main()

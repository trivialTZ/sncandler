"""The uncertain host as candidates with probabilities, and as the dict that popfit takes.  All tables are SYNTHETIC."""
import io
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sncandler import hosts as H, query as Q

RA, DEC = 150.0, 2.0


def at(dx, dy=0.0):
    return dict(ra=RA + dx / 3600 / np.cos(np.radians(DEC)), dec=DEC + dy / 3600)


def tractor(*rows):
    base = dict(type="EXP", ref_cat="", shape_r=0.8, shape_e1=0.0, shape_e2=0.0, flux_g=3.0, flux_r=5.0, flux_z=8.0, galdepth_r=400.0, fracflux_r=0.0)
    return pd.DataFrame([dict(base, ls_id=10995145134640594 + i, **r) for i, r in enumerate(rows)])


CROWDED = tractor(at(1.0), dict(at(-1.6), flux_r=9.0), dict(at(0, 2.2), flux_r=4.0), dict(at(20), flux_r=50.0))
LONELY = tractor(at(0.3))


class Candidates(unittest.TestCase):
    def test_probabilities_add_up(self):
        d = Q.decide_tables(RA, DEC, 0.3, dict(ls=CROWDED), 0.001)
        c = H.candidate_table(d)
        self.assertEqual(c.kind.tolist(), ["named", "other", "other", "unseen"])
        self.assertAlmostEqual(c.p.sum(), 1.0, places=9)
        self.assertEqual(c.p[0], d.p_host)
        self.assertEqual(c.p.iloc[-1], d.p_none)
        self.assertGreater(c.p[1], c.p[2])                                           # more light at the transient, more probability
        self.assertEqual(c.source_id[0], str(d.host.source_id))
        self.assertEqual(len(H.candidate_table(d, 1)), 3)
        self.assertAlmostEqual(H.candidate_table(d, 1).p[1], d.p_other)

    def test_from_a_csv(self):
        r = [dict(name=n, z=0.3, **Q.decide_tables(RA, DEC, 0.3, dict(ls=t), 0.001).row()) for n, t in (("a", CROWDED), ("b", LONELY))]
        t = pd.DataFrame(r)
        a = H.candidate_table(t)
        text = t.to_csv(index=False)
        b = H.candidate_table(pd.read_csv(io.StringIO(text), dtype={"host_source_id": "string"}))
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
        self.assertEqual(a.name.tolist(), ["a"] * 4 + ["b"] * 2)
        with warnings.catch_warnings(record=True) as w:                               # ids that lost digits are left out, not passed on
            warnings.simplefilter("always")
            f = H.candidate_table(t.assign(host_source_id=[1.0995145134640594e16, np.nan]))
        self.assertTrue(f.source_id[0] is pd.NA and "floating-point" in str(w[0].message))
        with self.assertRaisesRegex(ValueError, "others"):
            H.candidate_table(t.drop(columns="others"))

    def test_redshift_for_each_galaxy(self):
        ls = tractor(dict(at(1.0), z_phot_l95=0.2, z_phot_median=0.31, z_phot_u95=0.4), at(-1.2))
        d = Q.decide_tables(RA, DEC, np.nan, dict(ls=ls, desi=pd.DataFrame([dict(at(-1.2), z=0.28, spectype="GALAXY")])))
        c = H.candidate_table(d)
        self.assertEqual(sorted(c.z.dropna()), [0.28, 0.31])
        self.assertEqual(c.sort_values("z").z_source.tolist(), ["host_zspec", "host_zphot", "missing"])
        override = H.candidate_table(d, z=[0.5])
        self.assertEqual(set(override.z), {0.5})
        self.assertEqual(set(override.z_source), {"transient"})

    def test_withheld_probabilities(self):
        d = Q.decide_tables(RA, DEC, 0.3, dict(ls=tractor(dict(at(0.4)), at(-1.5)), desi=pd.DataFrame([dict(at(0.4), z=0.31, spectype="GALAXY"), dict(at(0.4), z=0.42, spectype="GALAXY")])), 0.001)
        self.assertTrue(d.review_flags and np.isnan(d.p_host))
        self.assertTrue(H.candidate_table(d).p[0] != H.candidate_table(d).p[0])
        self.assertEqual(H.candidate_table(d, p_review=0.75).p.tolist()[0], 0.75)

    def test_a_knot_of_the_host_is_no_candidate(self):
        ls = tractor(dict(at(6.0), shape_r=8.0, flux_r=2000.0), dict(at(0.2), flux_r=3.0))
        d = Q.decide_tables(RA, DEC, 0.05, dict(ls=ls), 0.001)
        self.assertAlmostEqual(d.sep_arcsec, 6.0, places=2)
        self.assertEqual(H.candidate_table(d).kind.tolist(), ["named", "unseen"])


class Alternatives(unittest.TestCase):
    def table(self):
        rows = [Q.decide_tables(RA, DEC, 0.3, dict(ls=t), 0.001) for t in (CROWDED, LONELY)] + [Q.decide_tables(RA, DEC, 0.3, dict(ls=tractor(at(50))), 0.001)]
        return H.candidate_table(rows)

    def test_shapes_and_values(self):
        c = self.table()
        c["logm"], c["e"] = np.where(c.kind == "unseen", np.nan, 9.0 + c.slot), 0.1
        a = H.alternatives(c, "logm", "e", unseen="mass", zero=10)
        self.assertEqual(set(a), {"weight", "host", "host_err"})
        self.assertEqual({v.shape for v in a.values()}, {(3, 4)})
        np.testing.assert_allclose(np.nansum(a["weight"], 1)[:2], 1.0, atol=0.02)
        np.testing.assert_allclose(a["host"][0, :3], [-1.0, 0.0, 1.0])
        m, s = H.unseen_logm(0.3, c.depth_r[0])
        np.testing.assert_allclose([a["host"][0, 3], a["host_err"][0, 3]], [m - 10, s])
        self.assertTrue(np.isfinite(a["host"][a["weight"] > 0]).all() and np.isfinite(a["host_err"][a["weight"] > 0]).all())
        self.assertTrue(np.isnan(a["weight"][1, 1]))                                 # an empty slot
        b = H.alternatives(c, "logm", "e", unseen=(8.0, 0.5), below=10)
        self.assertEqual(set(b), {"weight", "p_low"})
        self.assertGreater(b["p_low"][0, 0], 0.99)
        self.assertLess(b["p_low"][0, 2], 0.05)
        self.assertGreater(b["p_low"][0, 3], 0.99)
        self.assertEqual(H.alternatives(c, "logm", "e", unseen=None)["weight"][0, 3] > 0, False)
        self.assertEqual(set(H.alternatives(c, unseen="mass")), {"weight"})

    def test_supernovae_without_a_usable_weight(self):
        c = self.table()
        c["logm"] = np.where((c.sn == 1) & (c.kind == "named") | (c.kind == "unseen"), np.nan, 10.5)
        with self.assertWarnsRegex(UserWarning, "1 of 3 supernovae have no usable weight: 0 with withheld probabilities, 1 without a value"):
            a = H.alternatives(c, "logm", unseen=(8.0, 0.5))
        self.assertEqual((np.nansum(a["weight"], 1) > 0).tolist(), [True, False, True])
        self.assertEqual(a["host"][2, 3], 8.0)                                       # nobody named: the prior stands for the host

    def test_no_redshift_no_mass_for_an_unseen_host(self):
        c = H.candidate_table([Q.decide_tables(RA, DEC, np.nan, dict(ls=t), np.nan) for t in (CROWDED, tractor(at(100)))]).assign(logm=9.0)
        with self.assertWarnsRegex(UserWarning, "1 of 2 supernovae have no usable weight"):
            a = H.alternatives(c, "logm", unseen="mass")
        self.assertTrue(np.isnan(a["weight"][:, 3]).all() and a["weight"][0, 0] > 0)
        self.assertTrue(np.isnan(H.unseen_logm(np.nan)).all())
        self.assertGreater(np.nansum(H.alternatives(c, "logm", unseen=(9.0, 1.0))["weight"][:, 3]), 0)

    def test_the_share_of_hidden_hosts(self):
        for z in (0.03, 0.1, 0.3):
            self.assertAlmostEqual(H.unseen_share(z), H.unseen_prior(z), delta=0.005)
        self.assertGreater(H.unseen_share(0.9), 3 * H.unseen_prior(0.9))
        import dataclasses
        far = dict(ls=tractor(dict(at(1.6), flux_r=0.9, flux_g=0.4)))
        a, b = (Q.decide_tables(RA, DEC, 0.9, far, 0.001, rules=dataclasses.replace(H.NEARBY, deep_unseen=k)) for k in (False, True))
        self.assertGreater(b.p_none, 2 * a.p_none)
        self.assertEqual(Q.decide_tables(RA, DEC, 0.9, far, 0.001).p_none, b.p_none)          # the default

    def test_many_hidden_hosts_at_once(self):
        z, depth = np.array([0.01, 0.22, 0.5, 0.9, 2.26, 4.0, -9.0, np.nan]), np.array([23.5, 21.8, 23.5, 25.4, np.nan, 26.6, 23.5, 23.5])
        np.testing.assert_allclose(H._unseen_logm(z, depth), [H.unseen_logm(*q) for q in zip(z, depth)], rtol=1e-13)
        np.testing.assert_allclose(H.unseen_logm(0.5, 23.5), (8.87517477585542, 1.06522204528286), rtol=1e-12)      # as version 0.11.2
        self.assertTrue(np.isnan(H._unseen_logm(z, depth)[-2:]).all())

    def test_a_firm_host_gives_the_plain_answer(self):
        c = H.candidate_table(Q.decide_tables(RA, DEC, 0.3, dict(ls=LONELY), 0.001)).assign(logm=9.3)
        a = H.alternatives(c, "logm", unseen=None)
        self.assertEqual(a["host"][0, 0], 9.3)
        self.assertEqual(int((a["weight"] > 0).sum()), 1)

    def test_bad_input(self):
        c = self.table()
        with self.assertRaisesRegex(ValueError, "unseen"):
            H.alternatives(c, unseen="light")
        with self.assertRaises(TypeError):
            H.alternatives(c)
        with self.assertRaisesRegex(ValueError, "two rows"):
            H.alternatives(pd.concat([c, c]), unseen=None)

    def test_hidden_hosts_get_heavier_with_redshift(self):
        m = [H.unseen_logm(z, 23.5)[0] for z in (0.05, 0.1, 0.3, 0.6, 1.0)]
        self.assertTrue(np.all(np.diff(m) > 0))
        self.assertTrue(5 < m[0] < 7 and 9.5 < m[-1] < 10.5)
        self.assertLess(H.unseen_logm(0.6, 26.6)[0], H.unseen_logm(0.6, 23.5)[0])
        self.assertAlmostEqual(H.unseen_prior(0.1), 0.0147, places=3)                # unchanged


class ClosedForm(unittest.TestCase):
    def test_the_average_over_candidates_is_unbiased(self):
        """SYNTHETIC: hosts drawn from the stated weights.  Taking the likeliest galaxy dilutes a step, the average over candidates does not."""
        rng = np.random.default_rng(3)
        n = 40000
        p = rng.dirichlet([4, 1, 0.5], n)
        low = rng.random((n, 3)) < 0.4                                               # class of each candidate
        pick = (rng.random(n)[:, None] > np.cumsum(p, 1)).sum(1).clip(0, 2)
        true = low[np.arange(n), pick]
        y = 0.05 * true + rng.normal(0, 0.1, n)
        named, mean = low[np.arange(n), p.argmax(1)].astype(float), (p * low).sum(1)
        b = [np.polyfit(x, y, 1)[0] for x in (named, mean)]
        self.assertLess(b[0], 0.043)
        self.assertAlmostEqual(b[1], 0.05, delta=0.004)


if __name__ == "__main__":
    unittest.main()

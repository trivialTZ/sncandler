"""Offline tests of the host decision for deep surveys, on SYNTHETIC tables: photometric redshifts of the transient, tables with
fitted profiles that are not Legacy Surveys, transients without a redshift, and 64-bit ids."""
import dataclasses
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sncandler import hosts as H, query as Q, samples as S, sky

RA, DEC = 150.0, 2.0


def at(dx, dy=0.0):
    return dict(ra=RA + dx / 3600 / np.cos(np.radians(DEC)), dec=DEC + dy / 3600)


def tractor(*rows):
    base = dict(type="EXP", ref_cat="", shape_r=0.6, shape_e1=0.0, shape_e2=0.0, flux_g=3.0, flux_r=5.0, flux_z=8.0, galdepth_r=400.0, fracflux_r=0.0)
    return pd.DataFrame([dict(base, **r) for r in rows])


def decide(ls, z, z_err, spectra=(), rules=H.NEARBY):
    desi = pd.DataFrame([dict(at(dx), z=zs, spectype="GALAXY") for dx, zs in spectra]) if spectra else None
    return Q.decide_tables(RA, DEC, z, dict(ls=ls, desi=desi), z_err, rules=rules)


class PhotometricRedshift(unittest.TestCase):
    def test_spectrum_within_the_error_does_not_exclude_the_host(self):
        ls = tractor(at(0.5))
        for zs, state, klass in ((0.52, "consistent", "firm"), (0.60, "uncertain", "firm"), (0.75, "uncertain", "firm"), (0.85, "inconsistent", "doubtful")):
            d = decide(ls, 0.5, 0.1, [(0.5, zs)])
            self.assertEqual((d.host.zspec_state, d.klass), (state, klass), zs)
        self.assertLess(decide(ls, 0.5, 0.1, [(0.5, 0.6)]).p_host, decide(ls, 0.5, 0.1, [(0.5, 0.5)]).p_host)    # it is no support either
        self.assertEqual(decide(ls, 0.5, 0.005, [(0.5, 0.6)]).host.zspec_state, "inconsistent")
        self.assertEqual(decide(ls, 0.5, 0.02, [(0.5, 0.5601)]).host.zspec_state, "inconsistent")                 # up to .02 nothing changes

    def test_the_true_host_wins_over_a_neighbour(self):
        ls = tractor(dict(at(1.5), shape_r=2.0), dict(at(-2.6), shape_r=2.0))     # the host's spectrum is 1 sigma off, the neighbour has none
        d = decide(ls, 0.5, 0.1, [(1.5, 0.6)])
        self.assertAlmostEqual(d.sep_arcsec, 1.5, places=2)

    def test_photo_z_interval_and_transient_error(self):
        ls = tractor(dict(at(0.5), z_phot_l95=0.62, z_phot_median=0.66, z_phot_u95=0.7))
        self.assertTrue(decide(ls, 0.5, 0.005).host.zphot_excludes)
        self.assertFalse(decide(ls, 0.5, 0.1).host.zphot_excludes)
        c = H.candidates_from_tractor(ls).iloc[0]
        self.assertEqual([H._source_z_weight(c, 0.5, e, None, H.NEARBY) for e in (np.nan, 0.025, 0.1)], [0.05, 0.05, 0.5])

    def test_states(self):
        got = [H.redshift_state(zs, 0.5, e) for zs, e in ((0.51, np.nan), (0.52, np.nan), (0.55, 0.02), (0.57, 0.02), (0.57, 0.03), (0.6, 0.03))]
        self.assertEqual(got, ["consistent", "inconsistent", "consistent", "inconsistent", "uncertain", "inconsistent"])
        self.assertEqual(H.redshift_state(0.5, np.nan), "no_transient_z")


class OtherProfileTables(unittest.TestCase):
    """The decision depends on fitted profiles, not on the name of the catalogue."""

    def test_name_of_the_table_does_not_matter(self):
        ls = H.candidates_from_tractor(tractor(at(1.0), dict(at(-1.6), flux_r=4.0), dict(at(20.0), flux_r=50.0)))
        out = []
        for name in ("LS", "SYNTHETIC deep survey"):
            c = ls.assign(catalog=name)
            v, _ = H.dlr_vote(RA, DEC, c, 0.5, rules=H.NEARBY, max_blend=1.0)
            d = H.decide(RA, DEC, 0.5, [v], [c], rules=H.NEARBY)
            out.append((d.klass, d.p_host, d.p_none, d.other_light_share, d.host.ra))
        self.assertEqual(out[0], out[1])
        self.assertGreater(out[0][3], 0.1)          # the neighbour's light counts

    def test_catalogues_without_profiles_are_unchanged(self):
        self.assertEqual([H._terms(dict(catalog=c))["not_ls"] for c in ("LS", "", np.nan, "PS1", "NSC", "position_only")], [0, 0, 0, 1, 1, 1])


class TwoVotesOnTwoGalaxies(unittest.TestCase):
    """Votes 3" apart: at depth these are two galaxies, not a knot and its galaxy."""

    def setUp(self):
        self.ls = tractor(dict(at(0.3), flux_r=3.0), dict(at(3.2), flux_r=6.0))
        self.other = H.Vote("PROST", at(3.2)["ra"], DEC)

    def named(self, **kw):
        return Q.decide_tables(RA, DEC, 0.5, dict(ls=self.ls, **kw), 0.005, extra_votes=[self.other])

    def test_light_at_the_transient_decides_not_brightness(self):
        d = self.named()                    # the brighter galaxy is 5 light radii away
        self.assertAlmostEqual(d.sep_arcsec, 0.3, places=2)
        self.assertGreater(d.p_host, 0.9)
        self.assertAlmostEqual(d.runner_up.ra, self.other.ra)

    def test_a_spectrum_that_agrees_comes_first(self):
        d = self.named(desi=pd.DataFrame([dict(at(3.2), z=0.5, spectype="GALAXY")]))
        self.assertAlmostEqual(d.sep_arcsec, 3.2, places=2)


class NarrowTable(unittest.TestCase):
    def test_warning(self):
        rng = np.random.default_rng(3)
        ls = H.candidates_from_tractor(tractor(at(0.5), *(at(*rng.uniform(-40, 40, 2)) for _ in range(60))))
        near = ls[sky.separation(RA, DEC, ls.ra, ls.dec) < 25]
        self.assertGreater(len(near), 10)
        vote = [H.dlr_vote(RA, DEC, ls, 0.5, rules=H.NEARBY)[0]]
        with self.assertWarnsRegex(UserWarning, "60"):
            H.decide(RA, DEC, 0.5, vote, [near], rules=H.NEARBY)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            H.decide(RA, DEC, 0.5, vote, [ls], rules=H.NEARBY)


class NoRedshift(unittest.TestCase):
    def test_assumed_redshift(self):
        ls = tractor(at(1.0))
        p = [decide(ls, np.nan, np.nan, rules=dataclasses.replace(H.NEARBY, z_unknown=zu)).p_none for zu in (0.1, 0.5, 1.0, (0.1, 1.0))]
        self.assertEqual(p[0], decide(ls, np.nan, np.nan).p_none)
        self.assertTrue(p[0] < p[1] < p[2] and p[0] < p[3] < p[2], p)
        far = dataclasses.replace(H.NEARBY, z_unknown=1.0)
        self.assertEqual(decide(ls, 0.3, 0.005, rules=far).p_none, decide(ls, 0.3, 0.005).p_none)     # a known redshift is used
        empty = tractor(at(40.0))
        self.assertGreater(decide(empty, np.nan, np.nan, rules=far).p_none, decide(empty, np.nan, np.nan).p_none)


class LocalCatalogue(unittest.TestCase):
    """The same SYNTHETIC galaxies as Tractor rows and as a table in nJy with sizes, axis ratios and angles."""

    def setUp(self):
        rng = np.random.default_rng(11)
        n = 900
        self.ls = pd.DataFrame(dict(ra=RA + rng.uniform(-300, 300, n) / 3600, dec=DEC + rng.uniform(-300, 300, n) / 3600, type="SER", ref_cat="",
                                    shape_r=rng.uniform(0.3, 1.5, n), shape_e1=rng.normal(0, 0.2, n), shape_e2=rng.normal(0, 0.2, n), sersic=1.5,
                                    flux_r=10 ** rng.uniform(-1.3, 1.5, n), fracflux_r=0.0, z_phot_l95=0.3, z_phot_u95=0.7, z_phot_median=0.5,
                                    galdepth_r=25 / 10 ** (-0.8 * (26.5 - 22.5)), release=10000, brickid=7, objid=np.arange(n)))
        a, q, pa, _ = sky.tractor_ellipse(self.ls.type, self.ls.shape_r, self.ls.shape_e1, self.ls.shape_e2, floor=0.0)
        self.t = pd.DataFrame(dict(ra=self.ls.ra, dec=self.ls.dec, a_arcsec=a, q=q, pa_deg=np.degrees(pa), sersic=1.5, flux=self.ls.flux_r * 10 ** (0.4 * 8.9),
                                   blend=0.0, zphot_lo=0.3, zphot_hi=0.7, zphot=0.5, source_id=170028512345678901 + np.arange(n)))
        k = rng.choice(n, 25)
        self.sn = pd.DataFrame(dict(ra=self.ls.ra[k] + rng.normal(0, 0.6, 25) / 3600, dec=self.ls.dec[k] + rng.normal(0, 0.6, 25) / 3600,
                                    z=np.where(np.arange(25) % 5, 0.5, np.nan), z_err=0.05)).set_index(np.arange(25) + 100)

    def test_profile_table_in_njy(self):
        c, d = H.candidates_from_tractor(self.ls), H.candidates_from_profiles(self.t, 31.4, catalog="SYNTHETIC", depth_r=26.5)
        for k in ("ra", "dec", "r_half", "a", "q", "sersic", "flux_r", "depth_r"):
            np.testing.assert_allclose(c[k], d[k], rtol=2e-4, err_msg=k)
        np.testing.assert_allclose(np.cos(2 * (c.pa - d.pa)), 1, atol=1e-9)
        self.assertEqual(list(d.source_id[:2]), [170028512345678901, 170028512345678902])
        p = H.candidates_from_profiles(self.t.assign(point=np.arange(900) % 2 == 0), 31.4, catalog="x")
        self.assertEqual((p.type[0], p.a[0], p.q[0], p.type[1]), ("PSF", 0.5, 1.0, "SER"))
        with self.assertRaises(ValueError):
            H.candidates_from_profiles(self.t, np.nan, catalog="x")

    def test_decide_many(self):
        far = pd.DataFrame(dict(ra=[RA + 3, np.nan], dec=[DEC, DEC], z=0.5), index=[7, 8])
        a = H.decide_many(pd.concat([self.sn, far]), H.candidates_from_tractor(self.ls))
        b = H.decide_many(self.sn, H.candidates_from_profiles(self.t, 31.4, catalog="SYNTHETIC", depth_r=26.5))
        self.assertEqual(list(a.index), [*self.sn.index, 7, 8])
        self.assertEqual(list(a.host_class[-2:]), ["incomplete"] * 2)
        m = a.iloc[:-2]
        self.assertGreater(m.host_ra.notna().sum(), 20)
        np.testing.assert_allclose(m.p_host, b.p_host, atol=1e-3)
        np.testing.assert_array_equal(m.host_ra.isna(), b.host_ra.isna())
        np.testing.assert_allclose(m.host_ra.astype(float), b.host_ra.astype(float))
        self.assertEqual(str(b.host_source_id.dtype), "Int64")
        for i, r in list(self.sn.iterrows())[:8]:           # the same answer as the route of find_host
            near = self.ls[sky.separation(r.ra, r.dec, self.ls.ra, self.ls.dec) <= 60]
            d = Q.decide_tables(r.ra, r.dec, r.z, dict(ls=near), r.z_err)
            self.assertAlmostEqual(d.p_host, m.p_host[i], places=9)
            self.assertEqual(d.host.ra if d.host is not None else None, m.host_ra[i] if d.host is not None else None)

    def test_a_batch_without_rows(self):
        d = H.decide_many(self.sn.iloc[:0], H.candidates_from_tractor(self.ls))
        c = H.candidate_table(d)
        self.assertEqual((len(d), len(c), H.alternatives(c, unseen=None)["weight"].shape[0]), (0, 0, 0))
        self.assertEqual(list(d.columns), list(H.decide_many(self.sn.iloc[:1], H.candidates_from_tractor(self.ls)).columns))

    def test_99_is_no_redshift(self):
        """SYNTHETIC.  99, 999 and 9999 for a failed redshift: of the transient, its error, a photometric or a spectroscopic one of the galaxy."""
        cat = pd.DataFrame(dict(ra=[10., 10.004], dec=[2., 2.001], a_arcsec=0.8, q=1., pa_deg=0., flux=[4e2, 3e2], zphot=[0.4, 0.4], zphot_lo=[0.3, 0.3], zphot_hi=[0.5, 0.5]))
        sn = pd.DataFrame(dict(ra=[10. + 1.2 / 3600], dec=[2.], z=[0.4], z_err=[0.01]))
        run = lambda t, g: H.decide_many(t, H.candidates_from_profiles(g, 31.4, catalog="SYNTHETIC", depth_r=26.5)).iloc[0]      # noqa: E731
        for bad in (99., 9999., -99.):
            r, no_z = run(sn.assign(z=bad), cat), run(sn.assign(z=np.nan), cat)
            self.assertEqual((r.host_class, r.p_host, r.p_none), ("firm", no_z.p_host, no_z.p_none))
            self.assertTrue(np.isnan(r.z))
            self.assertEqual(run(sn.assign(z_err=bad), cat).p_host, run(sn.assign(z_err=np.nan), cat).p_host)
            failed = run(sn, cat.assign(zphot=[bad, 0.4], zphot_lo=[bad, 0.3], zphot_hi=[bad, 0.5]))
            none = run(sn, cat.assign(zphot=[np.nan, 0.4], zphot_lo=[np.nan, 0.3], zphot_hi=[np.nan, 0.5]))
            self.assertEqual(failed.p_host, none.p_host)
            r = run(sn, cat.assign(zspec=[bad, np.nan]))
            self.assertEqual((r.host_class, r.host_zspec_state), ("firm", "none"))
        self.assertEqual(H.SpecZ(pd.DataFrame(dict(ra=[1., 2.], dec=0., z=[99., 0.1], src="DESI", rank=0))).t.z.tolist(), [0.1])
        self.assertAlmostEqual(H.unseen_share(99.), H.unseen_share(np.nan))

    def test_redshifts_reach_named_and_unseen_hosts(self):
        # SYNTHETIC.  The second transient has catalogue coverage but no nearby host.
        t = pd.DataFrame(dict(ra=[10., 20., 30.], dec=2., z=[0.5, 0.8, -99.], z_cmb=[0.51, 0.81, 0.91]), index=[9, 3, 9])
        cat = pd.DataFrame(dict(ra=t.ra + np.array([0.2, 35., 0.2]) / 3600, dec=t.dec,
                                a_arcsec=1., q=1., pa_deg=0., flux=2., zphot=[0.45, 0.75, 0.54]))
        d = H.decide_many(t, H.candidates_from_profiles(cat, 22.5, catalog="SYNTHETIC"))
        c = H.candidate_table(d)
        self.assertEqual(c.kind.tolist(), ["named", "unseen", "unseen", "named", "unseen"])
        np.testing.assert_allclose(c.z, [0.5, 0.5, 0.8, 0.54, np.nan])
        self.assertEqual(c.z_source.tolist(), ["transient"] * 3 + ["host_zphot", "missing"])
        alt = H.alternatives(c.assign(logm=10.), "logm", unseen="mass")
        self.assertGreater(d.p_none.iloc[1], 0.5)
        np.testing.assert_allclose(alt["weight"][:2, -1], d.p_none.iloc[:2])
        np.testing.assert_allclose(H.candidate_table(d, z=[-9., 0.9, -0.001]).z, [0.45, np.nan, 0.9, -0.001, -0.001])

    def test_invalid_catalogue_redshift_is_no_fallback(self):
        d = H.decide_many(pd.DataFrame([at(0)]), H.candidates_from_tractor(tractor(at(0.3))))
        c = H.candidate_table(d.assign(host_zspec=-99., host_zphot=0.4))
        np.testing.assert_allclose(c.z, [0.4, np.nan])
        self.assertTrue(H.candidate_table(d.assign(host_zphot=-9.)).z.isna().all())


class LongIds(unittest.TestCase):
    ids = np.array([170028512345678901 + k for k in range(6)], dtype=np.int64)       # SYNTHETIC, consecutive

    def test_floats_are_refused(self):
        with_gap = pd.Series([*self.ids, np.nan])                   # pandas turns the whole column into floats
        for f in (S.host_key, lambda v: S.validation_groups(np.arange(len(v)), v), lambda v: S.validation_groups(v, np.arange(len(v)))):
            for v in (self.ids.astype(float), with_gap):
                with self.assertRaisesRegex(ValueError, "strings or integers"):
                    f(v)
        t = pd.DataFrame(dict(name=self.ids.astype(float), ra=np.linspace(10, 60, 6), dec=0.0, z=0.1))
        with self.assertRaisesRegex(ValueError, "strings or integers"):
            S.merge_supernovae(t)
        with self.assertRaisesRegex(ValueError, "strings or integers"):
            Q.find_hosts(t, "unused.csv")

    def test_exact_ids_stay_apart(self):
        for v in (self.ids, self.ids.astype(str), pd.array(self.ids, "Int64"), [int(k) for k in self.ids]):
            self.assertEqual(len(set(S.host_key(v))), 6)
        t = pd.DataFrame(dict(name=self.ids, ra=np.linspace(10, 60, 6), dec=0.0, z=0.1))
        self.assertEqual(S.merge_supernovae(t)[1]["supernovae"], 6)
        self.assertEqual(list(S.host_key(np.array([1234.0, 5.0]))), ["1234", "5"])


class NegativeRightAscension(unittest.TestCase):
    """Fields across RA 0h are often written -180 to 180."""

    def test_the_two_notations_match(self):
        a = pd.DataFrame(dict(name=["a1", "a2", "a3"], ra=[-3.5, 4.0, -9.0], dec=[-1.0, 1.0, -9.0], z=0.1))
        b = pd.DataFrame(dict(name=["b1", "b2", "b3"], ra=[356.5, 4.0, 351.0], dec=[-1.0, 1.0, -9.0], z=0.1))
        self.assertEqual(list(S.crossmatch(a, b)[0]), [0, 1, -1])               # -9, -9 is no position
        o, _ = S.merge_supernovae(pd.concat([a, b], ignore_index=True))
        self.assertEqual(list(o.sn_id), [0, 1, 2, 0, 1, 3])


class PhotometricSamples(unittest.TestCase):
    def test_one_supernova_with_a_spectroscopic_and_a_photometric_redshift(self):
        A = 0.3 / 3600
        t = pd.DataFrame(dict(name=list("abcdef"), ra=[10, 10 + A, 20, 20 + A, 30, 30 + A], dec=0.0, z=[0.50, 0.58, 0.5, 1.4, 0.50, 0.58], z_err=[0.001, 0.05, 0.001, 0.05, 0.001, 0.001],
                              pk=[62000.0, 62003.0, 62000.0, 62001.0, 62000.0, 62001.0]))
        self.assertEqual(S.merge_supernovae(t, peak="pk")[1]["supernovae"], 6)
        o, r = S.merge_supernovae(t, peak="pk", z_err="z_err")
        self.assertEqual(list(o.sn_id), [0, 0, 1, 2, 3, 4])             # 1.6 sigma apart: one; 18 sigma: two; both exact: two
        self.assertEqual((len(r["conflicts"]), r["refused_pairs"]), (0, [(2, 3), (4, 5)]))

    def test_a_photometric_row_does_not_link_two_exact_redshifts(self):
        A = 0.3 / 3600
        t = pd.DataFrame(dict(name=list("abc"), ra=[10, 10 + A, 10 + 2 * A], dec=0.0, z=[0.5, 0.55, 0.6], z_err=[0.001, 0.05, 0.001]))
        o, r = S.merge_supernovae(t, z_err="z_err")
        self.assertEqual(o.sn_id.nunique(), 2)
        self.assertIn("another supernova", r["conflicts"].reason.iloc[0])


if __name__ == "__main__":
    unittest.main()

"""Offline tests of p_host / p_none, the offline decision from gathered tables and the batch form, on SYNTHETIC inputs."""
import sys, tempfile, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import hosts as H, query as Q

A = 1 / 3600.0


def tractor_rows(rows):
    d = pd.DataFrame(rows)
    for k, v in dict(type="SER", ref_cat="", shape_r=2.0, shape_e1=0.0, shape_e2=0.0, sersic=1.0, flux_g=50.0, flux_r=100.0, flux_z=150.0, mw_transmission_g=1.0,
                     mw_transmission_r=1.0, mw_transmission_z=1.0, galdepth_r=1e3, release=10000, brickid=1, brick_primary=True).items():
        d[k] = d[k].fillna(v) if k in d else v
    d["objid"] = np.arange(len(d))
    d["ls_id"] = pd.array([(10000 << 40) | (1 << 16) | i for i in range(len(d))], dtype="Int64")
    return d


class Prior(unittest.TestCase):
    def test_evidence_without_the_choice_of_prior_takes_the_default_one(self):
        # MODEL was fitted with unseen_share: evidence written by hand or read from a table with a gap must not fall back to the older prior.
        ev = dict(score=6, d_dlr=0.8, d_other=9.0, rivals=0.0, spec="none", phot="none", z=0.9, depth_r=23.5, n_fam=1, p_chance=0.005, catalog="LS", profile=True)
        new, old = (H.probability(dict(ev, deep_unseen=k)) for k in (True, False))
        self.assertGreater(new[1], 2 * old[1])
        self.assertEqual(H.probability(ev), new)
        self.assertEqual(H.probability(dict(ev, deep_unseen=np.nan)), new)

    def test_unseen_prior_grows_with_redshift_and_shrinks_with_depth(self):
        p = [H.unseen_prior(z, 23.5) for z in (0.02, 0.1, 0.3, 0.6, 1.0)]
        self.assertTrue(np.all(np.diff(p) > 0))
        self.assertLess(p[0], 0.01)
        self.assertGreater(p[-1], 0.1)
        self.assertGreater(H.unseen_prior(0.3, 21.8), H.unseen_prior(0.3, 23.5))
        self.assertAlmostEqual(H.unseen_prior(np.nan), H.unseen_prior(0.1), 12)      # no redshift: z = .1

    def test_probabilities_add_up(self):
        for ev in (dict(score=10, d_dlr=0.5, d_other=6.0, spec="yes", z=0.05, depth_r=23.5, n_fam=3),
                   dict(score=4, d_dlr=4.0, d_other=4.5, spec="none", z=np.nan, depth_r=21.8, n_fam=1, share=0.4),
                   dict(score=6, d_dlr=np.nan, spec="no", z=0.8, depth_r=23.0, n_fam=1)):
            ph, pn = H.probability(ev)
            self.assertTrue(0 <= ph <= 1 and 0 <= pn <= 1 and ph + pn <= 1 + 1e-12)

    def test_closer_and_alone_is_surer(self):
        base = dict(score=8, d_dlr=0.6, d_other=5.0, spec="none", z=0.1, depth_r=23.5, n_fam=2)
        far = dict(base, d_dlr=4.0, d_other=4.4)
        self.assertGreater(H.probability(base)[0], H.probability(far)[0])
        self.assertGreater(H.probability(far)[1], H.probability(base)[1])

    def test_a_galaxy_next_to_the_transient_is_no_accident_even_where_most_hosts_are_hidden(self):
        """65 % of hosts are hidden at z .9 and r 23.5.  A galaxy within a light radius is then still the host; one 4 radii out is not.
        Planted in REAL deep fields, 1 of 100 galaxies named for a hidden host lies within one radius, and half lie beyond 3.5."""
        near = dict(score=6, d_dlr=0.8, d_other=9.0, rivals=0.0, spec="none", phot="none", z=0.9, depth_r=23.5, n_fam=1, p_chance=0.005, catalog="LS", profile=True, deep_unseen=True)
        far = dict(near, d_dlr=4.0, p_chance=0.15)
        self.assertLess(H.probability(near)[1], 0.02)
        self.assertGreater(H.probability(near)[0], 0.95)
        self.assertGreater(H.probability(far)[1], 0.8)
        fits, not_fits = (H.probability(dict(far, d_dlr=2.0, p_chance=0.02, phot=k))[1] for k in ("ok", "no"))
        self.assertLess(3 * fits, not_fits)          # a photo-z that excludes the transient's redshift makes a hidden host likelier

    def test_an_empty_field_at_high_redshift(self):
        c = H.candidates_from_tractor(tractor_rows([dict(ra=150.0 + 40 * A, dec=0.0, flux_r=30.0)]))
        c["depth_r"] = 23.5
        for z, low, high in ((0.1, 0.2, 0.5), (0.5, 0.8, 0.95), (0.9, 0.97, 1.0)):       # with the prior of version 0.11: .30, .77, .85
            d = H.decide(150.0, 0.0, z, [], [c], rules=H.NEARBY)
            self.assertTrue(low < d.p_none < high, (z, d.p_none))

    def test_an_empty_answer_says_how_likely_a_hidden_host_is(self):
        d = H.decide(150.0, 0.0, 0.3, [], [], tried={"DLR", "CAT"}, rules=H.NEARBY)
        self.assertEqual((d.klass, d.p_host), ("no_host", 0.0))
        self.assertTrue(H.unseen_prior(0.3) < d.p_none < 1)          # nothing named: likelier than the prior that the host is hidden
        self.assertIn("too faint", str(d))


class Decision(unittest.TestCase):
    def scene(self):
        c = H.candidates_from_tractor(tractor_rows([dict(ra=150.0, dec=0.0, shape_r=3.0, flux_r=500.0), dict(ra=150.0 + 20 * A, dec=0.0, shape_r=1.0, flux_r=30.0)]))
        sn = (150.0 + 1.0 * A, 0.5 * A)
        v, _ = H.dlr_vote(*sn, c, 0.05)
        return sn, c, v

    def test_fields_row_and_text(self):
        sn, c, v = self.scene()
        d = H.decide(*sn, 0.05, [v], [c], tried={"CAT"}, rules=H.NEARBY)
        self.assertTrue(0 < d.p_host < 1 and 0 < d.p_none < 1)
        self.assertAlmostEqual(d.p_host + d.p_other + d.p_none, 1.0, 12)
        r = d.row()
        for k in ("p_host", "p_other", "p_none", "d_dlr_other", "depth_r"):
            self.assertIn(k, r)
        self.assertIn("p_host", str(d))
        self.assertGreater(d.evidence["d_other"], d.evidence["d_dlr"])

    def test_calibrated_class_follows_p_host(self):
        sn, c, v = self.scene()
        d = H.decide(*sn, 0.05, [v], [c], tried={"CAT"}, rules=H.NEARBY)
        want = "firm" if d.p_host >= H.NEARBY.p_firm else "fair" if d.p_host >= H.NEARBY.p_fair else "doubtful"
        self.assertEqual(d.klass, want)

    def test_original_rule_keeps_its_score_class(self):
        sn, c, v = self.scene()
        d = H.decide(*sn, 0.05, [v], [c], tried={"CAT"})            # RULES: class from the score, as before
        self.assertEqual(d.klass, "firm" if d.score >= 8 else "fair" if d.score >= 6 else "doubtful")
        self.assertTrue(np.isfinite(d.p_host))                      # the probability is attached all the same

    def test_gaia_marks_a_moving_point_source(self):
        c = H.candidates_from_ps1(pd.DataFrame(dict(ra=[10.0, 10.0 + 5 * A], dec=[5.0, 5.0], KronMag=[18.0, 19.0], KronRad=[4.0, 4.0])))
        g = pd.DataFrame(dict(ra=[10.0 + 0.3 * A], dec=[5.0], pm_snr=[45.0], plx_snr=[3.0]))
        m = H.mark_gaia_stars(c, g)
        self.assertEqual(m.is_star.tolist(), [True, False])
        self.assertEqual(c.is_star.tolist(), [False, False])        # a copy: the input is untouched
        g2 = g.assign(Gmag=[19.5])                                   # the source is 1.5 mag brighter than the star: a galaxy under a star
        self.assertEqual(H.mark_gaia_stars(c, g2).is_star.tolist(), [False, False])
        self.assertEqual(H.mark_gaia_stars(c, g2.assign(Gmag=[18.2])).is_star.tolist(), [True, False])

    def test_a_compact_galaxy_in_gaia_is_not_a_star_unless_it_moves(self):
        rows = [dict(ra=150.0, dec=0.0, shape_r=0.0, flux_r=50.0, type="PSF", ref_cat="G2", pmra=0.1, pmra_ivar=1.0, pmdec=0.0, pmdec_ivar=1.0,
                     parallax=0.1, parallax_ivar=1.0, gaia_phot_g_mean_mag=20.5),
                dict(ra=150.001, dec=0.0, shape_r=0.0, flux_r=50.0, type="PSF", ref_cat="G2", pmra=12.0, pmra_ivar=4.0, pmdec=0.0, pmdec_ivar=4.0,
                     parallax=0.1, parallax_ivar=1.0, gaia_phot_g_mean_mag=20.5)]
        t = tractor_rows(rows)
        self.assertEqual(H.candidates_from_tractor(t).is_star.tolist(), [True, True])                 # the original rule
        self.assertEqual(H.candidates_from_tractor(t, star_snr=5).is_star.tolist(), [False, True])    # 24 sigma proper motion

    def test_fallback_catalogues_have_the_schema(self):
        n = H.candidates_from_nsc(pd.DataFrame(dict(ra=[1.0], dec=[2.0], rmag=[99.99], imag=[20.0], gmag=[21.0], asemi=[2.0], bsemi=[1.0], theta=[30.0], class_star=[0.1])))
        x = H.candidates_from_xsc(pd.DataFrame(dict(ra=[1.0], dec=[2.0], k_m_k20fe=[11.0], j_r_eff=[np.nan], r_k20fe=[20.0], sup_ba=[0.5], sup_phi=[45.0])))
        for t in (n, x):
            self.assertTrue(set(H.CAND_COLUMNS) <= set(t.columns))
        self.assertAlmostEqual(n.flux_r[0], 10 ** (-0.4 * (20.3 - 22.5)), 6)      # r from i when r is missing
        self.assertAlmostEqual(x.a[0], 10.0)                                      # half the K20 radius without a J half-light radius
        self.assertAlmostEqual(np.degrees(x.pa[0]), 45.0)


class Rivals(unittest.TestCase):
    """Two galaxies at one redshift share the light at the transient, and only one of them has a vote."""
    def decide(self, z=0.05, zs=(0.05, 0.05), second=None, **kw):
        g = [dict(ra=150.0, dec=0.0, shape_r=3.0, flux_r=400.0), dict(dict(ra=150.0 + 8 * A, dec=0.0, shape_r=2.0, flux_r=100.0, fracflux_r=0.1), **(second or {}))]
        c = H.candidates_from_tractor(tractor_rows(g), star_snr=5)
        spec = H.SpecZ(pd.DataFrame([dict(ra=r["ra"], dec=0.0, z=x, src="DESI", rank=0) for r, x in zip(g, zs) if np.isfinite(x)]))
        d = H.decide(150.0 + 4 * A, 0.0, z, [H.Vote("DLR", 150.0, 0.0)], [c], spec, z_err=1e-3, rules=H.NEARBY, **kw)
        self.assertAlmostEqual(d.host.ra, 150.0, 6)
        return d

    def test_the_galaxy_without_a_vote_lowers_p_host_and_is_named(self):
        d, alone = self.decide(), self.decide(zs=(0.05, 0.2))
        la, lb = d.host.light_at(150.0 + 4 * A, 0.0), d.runner_up.light_at(150.0 + 4 * A, 0.0)
        self.assertAlmostEqual(d.other_light_share, lb / (la + lb), 6)
        self.assertGreater(d.other_light_share, 0.1)
        self.assertLess(abs(d.p_host - la / (la + lb)), 0.1)          # both spectra agree: little but the light tells them apart
        self.assertNotEqual(d.klass, "firm")
        self.assertAlmostEqual(d.runner_up.ra, 150.0 + 8 * A, 6)
        self.assertAlmostEqual(d.row()["alt_ra"], 150.0 + 8 * A, 6)
        self.assertAlmostEqual(d.row()["other_light_share"], d.other_light_share)
        self.assertIn("other galaxies hold", d.row()["reasons"])
        self.assertIn("runner-up at", str(d))
        self.assertEqual((alone.klass, alone.other_light_share, alone.runner_up), ("firm", 0.0, None))       # the second one lies behind

    def test_the_weight_is_the_redshift_evidence(self):
        both, one, none = self.decide(), self.decide(zs=(0.05, np.nan)), self.decide(z=np.nan)
        r = lambda d: d.evidence["rivals"]      # noqa: E731
        self.assertAlmostEqual(r(one) / r(both), H.NEARBY.zw_unknown, 6)
        self.assertAlmostEqual(r(none), r(both), 6)
        self.assertGreater(one.p_host, both.p_host)

    def test_points_and_pieces_do_not_count(self):
        for second in (dict(type="PSF", shape_r=0.0), dict(flux_r=30.0, fracflux_r=3.0), dict(ra=150.0 + 5 * A, flux_r=30.0)):
            d = self.decide(zs=(0.05, np.nan), second=second)
            self.assertEqual((d.other_light_share, d.klass), (0.0, "firm"), second)
        self.assertGreater(self.decide(zs=(0.05, np.nan), second=dict(flux_r=30.0)).other_light_share, 0.0)
        self.assertGreater(self.decide(zs=(0.05, 0.0525), second=dict(ra=150.0 + 5 * A, flux_r=30.0)).other_light_share, 0.0)    # a redshift of its own

    def test_odds_add(self):
        ev = dict(d_dlr=0.5, d_other=6.0, spec="yes", p_chance=1e-3, z=0.05, depth_r=23.5)
        p = [H.probability(dict(ev, rivals=r)) for r in (0.0, 0.25, 1.0, 4.0)]
        self.assertTrue(all(a[0] > b[0] and a[1] == b[1] for a, b in zip(p, p[1:])))
        self.assertAlmostEqual(1 / p[2][0] - 1 / p[0][0], H.MODEL["rivals"] / (1 - p[0][1]), 9)
        self.assertEqual(H.probability(ev), p[0])


class Gathered(unittest.TestCase):
    def tables(self):
        sn = (150.0, 0.0)
        ls = tractor_rows([dict(ra=150.0 + 2 * A, dec=0.0, shape_r=2.0, flux_r=300.0), dict(ra=150.0 + 90 * A, dec=0.0, shape_r=4.0, flux_r=900.0)])
        ls["fetched"] = "cone"
        spec = pd.DataFrame(dict(ra=[150.0 + 2 * A, 150.0 + 90 * A], dec=[0.0, 0.0], z=[0.015, 0.2], z_err=[1e-4, 1e-4]))
        T = dict(ls=ls, ps1=None, sga=pd.DataFrame(), sdss=spec.assign(**{"class": "GALAXY"}), desi=spec.iloc[:0], ned=None, glade=None,
                 radii=Q.radii(0.015))
        return sn, T

    def test_superset_tables_give_the_answer_of_a_fresh_search(self):
        sn, T = self.tables()
        wide = Q.decide_tables(*sn, 0.015, T, 1e-3, nearby=False, rules=H.RULES)       # 120" images at z .015: both sources
        cut = dict(T, ls=T["ls"].iloc[:1], sdss=T["sdss"].iloc[:1])
        self.assertEqual(Q.radii(np.nan)["images"], 60.0)
        nz = Q.decide_tables(*sn, np.nan, T, np.nan, nearby=False, rules=H.RULES)        # no z: 60", the far source is cut away
        nz2 = Q.decide_tables(*sn, np.nan, dict(cut, radii=None), np.nan, nearby=False, rules=H.RULES)
        self.assertAlmostEqual(wide.host.ra, 150.0 + 2 * A, 9)
        self.assertEqual((nz.klass, nz.score, nz.host.ra), (nz2.klass, nz2.score, nz2.host.ra))


class Fallback(unittest.TestCase):
    def test_a_cached_reply_from_a_later_source_is_used_before_asking(self):
        import hashlib, os, tempfile
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"SNCANDLER_CACHE": d}):
            url_b = "https://b.example.org/t"
            p = Q.cache_dir() / "b.example.org" / (hashlib.sha1(url_b.encode()).hexdigest() + ".txt")
            p.parent.mkdir(parents=True)
            p.write_bytes(b"from b")
            with mock.patch.object(Q, "_read", side_effect=AssertionError("asked an archive")):
                got = Q.first_that_works(lambda: Q.fetch("https://a.example.org/t"), lambda: Q.fetch(url_b))
            self.assertEqual(got, b"from b")


class Batch(unittest.TestCase):
    def test_resumes_and_asks_failed_archives_again(self):
        c = H.candidates_from_tractor(tractor_rows([dict(ra=150.0, dec=0.0)]))
        calls = []

        def fake(ra, dec, z=np.nan, z_err=np.nan, **kw):
            calls.append(ra)
            v, _ = H.dlr_vote(ra, dec, c, z)
            bad = {"ned": "ned.ipac.caltech.edu: timed out"} if len(calls) == 1 else {}
            return H.decide(ra, dec, z, [v] if v else [], [c], rules=H.NEARBY), bad, {}
        t = pd.DataFrame(dict(name=["a", "b"], ra=[150.0 + A, 150.0 + 2 * A], dec=[0.0, 0.0], z=[0.05, np.nan]))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(Q, "find_host", fake):
            out = Path(tmp) / "hosts.csv"
            r1 = Q.find_hosts(t, out, verbose=False)
            self.assertEqual(r1.down.fillna("").tolist(), ["ned", ""])
            r2 = Q.find_hosts(t, out, verbose=False)                      # only 'a' is asked again
            self.assertEqual(len(calls), 3)
            self.assertEqual(r2.name.tolist(), ["a", "b"])
            self.assertTrue((r2.down.fillna("") == "").all())
            self.assertIn("p_host", r2.columns)
            Q.find_hosts(t, out, verbose=False)
            self.assertEqual(len(calls), 3)                               # nothing left to ask


if __name__ == "__main__":
    unittest.main()

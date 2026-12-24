"""Offline tests of the nearby-host review (hosts.decide_nearby, hosts.catalogued, query.nearby_galaxies) on SYNTHETIC scenes."""
import dataclasses, sys, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import hosts as H, query as Q

A = 1 / 3600.0


def tractor(rows):
    d = pd.DataFrame(rows)
    for k, v in dict(type="SER", ref_cat="", shape_r=2.0, shape_e1=0.0, shape_e2=0.0, sersic=1.0, flux_g=50.0, flux_r=100.0, flux_z=150.0, mw_transmission_g=1.0,
                     mw_transmission_r=1.0, mw_transmission_z=1.0).items():
        d[k] = d[k].fillna(v) if k in d else v
    return H.candidates_from_tractor(d)


def big(rows):
    d = pd.DataFrame(rows)
    for k, v in dict(q=1.0, pa_deg=0.0, z=np.nan, z_kind="").items():
        d[k] = d[k].fillna(v) if k in d else v
    return d


SCORED = dataclasses.replace(H.NEARBY, calibrated=False)       # the review's own logic: classes from the score, as the review was built


def both(sn, z, votes, cands, cat, specz=None, **kw):
    old = H.decide(*sn, z, votes, cands, specz, z_err=1e-3, tried={"CAT"})
    new = H.decide_nearby(*sn, z, votes, cands, specz, cat, z_err=1e-3, tried={"CAT"}, **{"rules": SCORED, **kw})
    return old, new


class NearbyReview(unittest.TestCase):
    def test_excluding_leda_prevents_nearby_rescue(self):
        cat = big([dict(name="G", ra=150., dec=0., a_arcsec=20., z=.02, z_kind="spec")])
        d = H.decide_nearby(150., 0., .02, [], big=cat, exclude=["LEDA"])
        self.assertIsNone(d.host)

    def test_a_glade_holdout_also_removes_its_leda_redshift(self):
        cat = big([dict(name="G", ra=150., dec=0., a_arcsec=20., z=.02, z_kind="spec", z_src="GLADE+")])
        d = H.decide_nearby(150., 0., .02, [], big=cat, exclude=["GLADE"])
        self.assertEqual(d.host.name, "G")
        self.assertTrue(np.isnan(d.host.zspec))
        self.assertEqual(cat.z_kind.iat[0], "spec")

    def test_nearby_spectra_use_the_final_image_centre_in_keep_and_rescue(self):
        cat = big([dict(name="G", ra=150., dec=0., a_arcsec=20., z=.02, z_kind="spec", z_src="2MRS")])
        for off in (0., 7.):
            ls = pd.DataFrame([dict(ra=150.+off*A, dec=0., type="EXP", shape_r=1., shape_e1=0., shape_e2=0., flux_r=100.)])
            d = Q.decide_tables(150., 0., .02, dict(ls=ls, leda=cat))
            self.assertEqual(d.host.ra, 150.+off*A)
            self.assertEqual(d.evidence["spec"], "yes" if off == 0 else "none")
            self.assertEqual(np.isfinite(d.host.zspec), off == 0)

    def test_nearby_spectra_are_checked_even_when_the_image_vote_is_kept(self):
        cat = big([dict(name="G", ra=150., dec=0., a_arcsec=20., z=.14, z_kind="spec", z_src="2MRS")])
        ls = pd.DataFrame([dict(ra=150., dec=0., type="EXP", shape_r=1., shape_e1=0., shape_e2=0., flux_r=100.)])
        for spec in (None, pd.DataFrame([dict(ra=150., dec=0., z=.02)])):
            d = Q.decide_tables(150., 0., .02, dict(ls=ls, leda=cat, desi=spec))
            self.assertIn("z_inconsistent" if spec is None else "discordant_spectra", d.review_flags)
            self.assertTrue(np.isnan(d.p_host))

    def test_knot_inside_the_d25_ellipse_is_folded(self):
        c = tractor([dict(ra=150.0, dec=0.0, shape_r=20.0, flux_r=1e4), dict(ra=150.0 + 50 * A, dec=0.0, type="REX", shape_r=0.6, flux_r=20.0)])
        sn = (150.0 + 50.3 * A, 0.0)
        v, _ = H.dlr_vote(*sn, c, 0.01)
        old, new = both(sn, 0.01, [v], [c], big([dict(name="NGC1", ra=150.0, dec=0.0, a_arcsec=60.0, z=0.0101, z_kind="spec")]))
        self.assertAlmostEqual(old.host.ra, 150.0 + 50 * A, 6)          # the original rule names the knot
        self.assertAlmostEqual(new.host.ra, 150.0, 6)
        self.assertEqual(new.host.name, "NGC1")
        self.assertAlmostEqual(new.runner_up.ra, 150.0 + 50 * A, 6)    # the knot is kept as runner-up
        self.assertLess(new.x_d25, 1.0)
        self.assertNotEqual(new.klass, "firm")                          # the knot holds the light at the transient

    def test_outskirts_name_the_galaxy_and_its_partner(self):
        # 2005cf-like: 2.4 D25 radii from A, 2.9 from B, both at the transient's z; a faint knot without a z lies on the transient
        sn = (150.0, 120 * A)
        c = tractor([dict(ra=150.0, dec=0.0, shape_r=15.0, flux_r=5e3), dict(ra=150.0, dec=250 * A, shape_r=15.0, flux_r=5e3),
                     dict(ra=150.0, dec=121 * A, type="REX", shape_r=0.8, flux_r=15.0)])
        v, _ = H.dlr_vote(*sn, c, 0.0065)
        cat = big([dict(name="A", ra=150.0, dec=0.0, a_arcsec=50.0, q=0.3, pa_deg=0.0, z=0.0060, z_kind="spec"),
                   dict(name="B", ra=150.0, dec=250 * A, a_arcsec=45.0, z=0.0068, z_kind="spec")])
        old, new = both(sn, 0.0065, [v], [c], cat)
        self.assertAlmostEqual(old.host.dec, 121 * A, 6)
        self.assertEqual((new.host.name, new.klass), ("A", "doubtful"))
        self.assertEqual(new.runner_up.name, "B")
        self.assertTrue(any("B at the same redshift" in w for w, _ in new.reasons))
        cal = H.decide_nearby(*sn, 0.0065, [v], [c], None, cat, z_err=1e-3, tried={"CAT"})    # calibrated: the review's doubt holds
        self.assertEqual(cal.klass, "doubtful")
        self.assertLess(cal.p_host, H.NEARBY.p_fair)

    def test_dwarf_with_its_own_spectrum_is_kept(self):
        sn = (150.0, 0.0)
        c = tractor([dict(ra=150.0, dec=0.5 * A, shape_r=3.0, flux_r=80.0), dict(ra=150.0 + 100 * A, dec=0.0, shape_r=20.0, flux_r=1e4)])
        spec = H.SpecZ(pd.DataFrame(dict(ra=[150.0], dec=[0.5 * A], z=[0.0102], src=["SDSS"], rank=[1])))
        v, _ = H.dlr_vote(*sn, c, 0.01)
        old, new = both(sn, 0.01, [v], [c], big([dict(name="BIG", ra=150.0 + 100 * A, dec=0.0, a_arcsec=60.0, z=0.0099, z_kind="spec")]), spec)
        self.assertAlmostEqual(new.host.dec, 0.5 * A, 6)
        self.assertEqual((new.klass, new.score), (old.klass, old.score))

    def test_wrong_redshift_is_not_a_candidate(self):
        c = tractor([dict(ra=150.0, dec=0.0, shape_r=20.0, flux_r=1e4), dict(ra=150.0 + 30 * A, dec=0.0, type="REX", shape_r=0.6, flux_r=20.0)])
        sn = (150.0 + 30.2 * A, 0.0)
        v, _ = H.dlr_vote(*sn, c, 0.01)
        # Without the catalogue spectrum the image rule promotes the bright galaxy.
        old, new = both(sn, 0.01, [v], [c], big([dict(name="BG", ra=150.0, dec=0.0, a_arcsec=60.0, z=0.05, z_kind="spec")]))
        self.assertEqual(old.host.ra, 150.)
        self.assertEqual(new.host.ra, 150.+30*A)
        # Supplying the same spectrum directly must rule out the same background galaxy.
        spec = H.SpecZ(pd.DataFrame([dict(ra=150., dec=0., z=.05, src="2MRS")]))
        direct = H.decide(*sn, .01, [v], [c], spec, z_err=.001, tried={"CAT"})
        self.assertEqual((new.host.ra, new.klass, new.score), (direct.host.ra, direct.klass, direct.score))

    def test_no_vote_left_names_the_catalogued_galaxy(self):
        sn = (150.0 + 20 * A, 0.0)
        old, new = both(sn, 0.01, [], [], big([dict(name="N", ra=150.0, dec=0.0, a_arcsec=40.0, z=0.0103, z_kind="spec")]))
        self.assertEqual(old.klass, "no_host")
        self.assertEqual((new.host.name, new.klass), ("N", "fair"))

    def test_two_overlapping_galaxies_are_a_pair(self):
        c = tractor([dict(ra=150.0, dec=0.0, shape_r=10.0, flux_r=3e3), dict(ra=150.0 + 60 * A, dec=0.0, shape_r=10.0, flux_r=3e3)])
        sn = (150.0 + 27 * A, 0.0)
        votes = [H.Vote("DLR", 150.0, 0.0), H.Vote("GLADE", 150.0, 0.0), H.Vote("SURVEY", 150.0, 0.0)]
        cat = big([dict(name="L", ra=150.0, dec=0.0, a_arcsec=30.0, z=0.0100, z_kind="spec"), dict(name="R", ra=150.0 + 60 * A, dec=0.0, a_arcsec=32.0, z=0.0105, z_kind="spec")])
        old, new = both(sn, 0.01, votes, [c], cat)
        self.assertEqual(old.klass, "firm")
        self.assertEqual((new.host.name, new.klass, new.runner_up.name), ("L", "fair", "R"))

    def test_off_by_default_and_above_the_redshift_limit(self):
        c = tractor([dict(ra=150.0, dec=0.0, shape_r=20.0, flux_r=1e4), dict(ra=150.0 + 50 * A, dec=0.0, type="REX", shape_r=0.6, flux_r=20.0)])
        sn = (150.0 + 50.3 * A, 0.0)
        v, _ = H.dlr_vote(*sn, c, 0.01)
        cat = big([dict(name="NGC1", ra=150.0, dec=0.0, a_arcsec=60.0, z=0.0101, z_kind="spec")])
        for z, rules in ((0.01, H.RULES), (0.04, SCORED)):
            old = H.decide(*sn, z, [v], [c], z_err=1e-3)
            new = H.decide_nearby(*sn, z, [v], [c], None, cat.assign(z=z), z_err=1e-3, rules=rules)
            self.assertEqual((new.host.ra, new.klass, new.score, len(new.reasons)), (old.host.ra, old.klass, old.score, len(old.reasons)))

    def test_a_blueshifted_transient_is_reviewed_too(self):
        # M31, M81 and some Virgo galaxies have negative velocities: the sign must not change the method
        c = tractor([dict(ra=150.0 + 1.5 * A, dec=0.0, type="EXP", flux_r=300.0), dict(ra=150.0 + 100 * A, dec=0.0, shape_r=20.0, flux_r=2e5)])
        for z in (0.0005, -0.0005, 0.0):
            cat = big([dict(name="BIG", ra=150.0 + 100 * A, dec=0.0, a_arcsec=180.0, z=z, z_kind="spec")])
            v, _ = H.dlr_vote(150.0, 0.0, c, z)
            d = H.decide_nearby(150.0, 0.0, z, [v], [c], None, cat, z_err=1e-3)
            self.assertEqual((d.host.name, d.klass), ("BIG", "fair"))
            self.assertEqual(np.isfinite(d.sep_kpc), z > 0)             # a blueshift gives no distance
        self.assertAlmostEqual(H.unseen_prior(-0.0005), H.unseen_prior(0.001), 12)
        self.assertFalse(H.is_nearby(np.nan) or H.is_nearby(None) or H.is_nearby(-9.0) or H.is_nearby(0.03) or H.is_nearby(0.01, H.RULES))
        asked = []
        T = dict(ls=None, ps1=None, sga=None)
        with mock.patch.object(Q, "surroundings", return_value=(T, {})), mock.patch.object(Q, "nearby_galaxies", lambda *a: asked.append(a) or cat), \
                mock.patch.multiple(Q, gaia=mock.DEFAULT, nsc=mock.DEFAULT, twomass_xsc=mock.DEFAULT):
            Q.gather(150.0, 0.0, -0.0005)
        self.assertEqual(len(asked), 1)


class NearbyCatalogue(unittest.TestCase):
    def test_duplicate_entries_for_a_centre_are_not_rival_galaxies(self):
        rows = pd.DataFrame(dict(ra=150., dec=0., name=["small", "large"], a_arcsec=[20., 30.], z=-99.))
        b = H.catalogued(150.+A, 0., .01, rows)
        self.assertEqual(b.name.tolist(), ["large"])
        self.assertEqual(b.zstate.tolist(), ["none"])
        self.assertTrue(np.isnan(b.zspec[0]))
        d = H.decide_nearby(150.+A, 0., .01, [], big=rows)
        self.assertIsNone(d.runner_up)
        self.assertNotIn("same redshift", d.row()["reasons"])

    def test_a_blueshift_is_not_a_distance(self):
        b = H.catalogued(150.+A, 0., -.001, pd.DataFrame([dict(ra=150., dec=0., a_arcsec=30., z=-.001)]))
        self.assertEqual(b.zstate[0], "consistent")
        self.assertTrue(np.isnan(b.kpc[0]))

    def test_sizes_and_redshifts_are_joined(self):
        leda = pd.DataFrame(dict(PGC=[54809, 54817, 1018861, 99], OType="G", logD25=[1.21, 1.25, 0.64, np.nan], logR25=[0.2, 0.55, 0.13, 0.1],
                                 PA=[120.0, np.nan, 58.0, 0.0], ANames=["NGC5917 MCG-1-39-002", "MCG-1-39-003", "", "X"],
                                 ra=[230.3854, 230.3888, 230.4329, 230.40], dec=[-7.3781, -7.4481, -7.4456, -7.40]))
        glade = pd.DataFrame(dict(PGC=[54809, np.nan, np.nan], HyperLEDA=["NGC5917", "1018861", "-"], zhelio=[0.0135, 0.0607, 0.0125], f_dL=[3, 2, 3],
                                  ra=[230.3857, 230.4326, 230.38876], dec=[-7.3771, -7.4456, -7.44805]))
        with mock.patch.object(Q, "vizier", side_effect=lambda table, *a, **k: leda if table == "VII/237" else glade):
            t = Q.nearby_galaxies(230.3842, -7.4130, 900).set_index("name")
        self.assertEqual(list(t.index), ["NGC5917", "MCG-1-39-003", "PGC1018861"])        # no D25: dropped
        self.assertAlmostEqual(t.a_arcsec["NGC5917"], 3 * 10 ** 1.21, 6)
        self.assertAlmostEqual(t.q["MCG-1-39-003"], 10 ** -0.55, 6)
        self.assertEqual(tuple(t.loc["NGC5917", ["z", "z_kind"]]), (0.0135, "spec"))       # by PGC number
        self.assertEqual(t.z_kind["PGC1018861"], "distance")                                  # by the HyperLEDA number
        self.assertEqual(t.z["MCG-1-39-003"], 0.0125)                                         # by position
        x = H.catalogued(230.3842, -7.4130, 0.013, t.reset_index(), z_err=1e-3).set_index("name")
        self.assertLess(x.x["MCG-1-39-003"], x.x["NGC5917"])
        self.assertEqual(x.zstate["PGC1018861"], "inconsistent")
        glade.loc[0, "zhelio"] = 0.0064                       # GLADE+ below z = .01 tracks a distance, not a measured velocity
        with mock.patch.object(Q, "vizier", side_effect=lambda table, *a, **k: leda if table == "VII/237" else glade):
            t = Q.nearby_galaxies(230.3842, -7.4130, 900).set_index("name")
        self.assertEqual(t.z_kind["NGC5917"], "")


if __name__ == "__main__":
    unittest.main()

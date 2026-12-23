"""Offline tests on small SYNTHETIC inputs.  Run: python -m unittest discover -s tests"""
import sys, tempfile, unittest, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sncandler import frames as F, hosts as H, lightcurves as L, logbook, measure as M, query as Q, samples, sky, sources, standardize as S


def tractor(rows):
    d = pd.DataFrame(rows)
    for k, v in dict(type="SER", ref_cat="", shape_r=2.0, shape_e1=0.0, shape_e2=0.0, sersic=1.0, flux_g=50.0, flux_r=100.0, flux_z=150.0, mw_transmission_g=1.0, mw_transmission_r=1.0, mw_transmission_z=1.0).items():
        d[k] = d[k].fillna(v) if k in d else v
    return H.candidates_from_tractor(d)


A = 1 / 3600.0


class Sky(unittest.TestCase):
    def test_ellipse_angle_is_north_through_east(self):
        a, q, pa, _ = sky.tractor_ellipse(["EXP"], [10.0], [0.0], [0.5])          # pa = 45 deg: north-east
        self.assertLess(sky.ellipse_radius(5, 5, a, q, pa)[0], sky.ellipse_radius(5, -5, a, q, pa)[0])
        self.assertAlmostEqual(np.degrees(pa[0]), 45.0)

    def test_distance(self):
        from astropy.cosmology import FlatLambdaCDM
        self.assertAlmostEqual(sky.COSMO.mu(0.5), FlatLambdaCDM(70, 0.3).distmod(0.5).value, 4)

    def test_dipole_sign(self):
        self.assertAlmostEqual(F.zcmb(0.0, 167.94, -6.94), 0.00123, 4)
        self.assertLess(F.zcmb(0.02, 347.9, 6.9), 0.02)
        self.assertAlmostEqual(F.zhel(F.zcmb(0.05, 10, 20), 10, 20), 0.05, 12)

    def test_galactic(self):
        l, b = F.galactic(266.405, -28.936)
        self.assertLess(abs(b[0]), 0.01)
        self.assertAlmostEqual(F.galactic(192.8595, 27.1283)[1][0], 90.0, 2)


class Hosts(unittest.TestCase):
    def test_knot_goes_back_to_its_galaxy(self):
        c = tractor([dict(ra=150.0, dec=0.0, shape_r=20.0, flux_r=1e4), dict(ra=150.0 + 12 * A, dec=0.0, shape_r=0.6, flux_r=20.0)])
        sn = (150.0 + 12.1 * A, 0.0)
        v, _ = H.dlr_vote(*sn, c, 0.01)
        r = H.decide(*sn, 0.01, [v, H.Vote("GLADE", 150.0, 0.0), H.Vote("DES", 150.0, 0.0, "SURVEY")], [c], tried={"CAT"})
        self.assertAlmostEqual(r.host.ra, 150.0, 6)
        self.assertTrue(r.host.merged)

    def test_wrong_redshift_is_set_aside(self):
        c = tractor([dict(ra=150.0, dec=0.0), dict(ra=150.0 + 10 * A, dec=0.0)])
        spec = H.SpecZ(pd.DataFrame(dict(ra=[150.0, 150.0 + 10 * A], dec=[0.0, 0.0], z=[0.30, 0.05], src=["SDSS"] * 2, rank=[1, 1])))
        r = H.decide(150.0 + 3 * A, 0.0, 0.05, [H.Vote("DLR", 150.0, 0.0), H.Vote("PROST", 150.0, 0.0), H.Vote("GLADE", 150.0 + 10 * A, 0.0)], [c], spec)
        self.assertAlmostEqual(r.host.ra, 150.0 + 10 * A, 6)
        self.assertEqual(r.host.zspec_state, "consistent")

    def test_same_family_counts_once(self):
        c = tractor([dict(ra=150.0, dec=0.0)])
        r = H.decide(150.0, A, 0.05, [H.Vote("GLADE", 150.0, 0.0), H.Vote("NEDLVS", 150.0, 0.0), H.Vote("SGA", 150.0, 0.0)], [c], tried={"CAT"})
        self.assertEqual(r.host.families, {"CAT"})
        self.assertNotEqual(r.klass, "firm")

    def test_nothing_there(self):
        self.assertEqual(H.decide(10, 10, 0.05, [], []).klass, "no_host")
        far = H.decide(10, 10, 0.05, [H.Vote("SURVEY", 10.5, 10)], [])
        self.assertEqual((far.klass, far.n_dropped_far_votes), ("no_host", 1))

    def test_big_ids_survive(self):
        i = (10000 << 40) | (123456 << 16) | 4321
        d = pd.DataFrame(dict(ra=[1.0, 1.1], dec=[1.0, 1.0], release=10000, brickid=123456, objid=[4321, 4322]))
        self.assertEqual(int(tractor(d).source_id[0]), i)

    def test_adjudicate(self):
        c = tractor([dict(ra=150.0, dec=0.0, shape_r=20.0, flux_r=1e4), dict(ra=150.0 + 12 * A, dec=0.0, shape_r=0.6, flux_r=20.0)])
        r = H.adjudicate(150.0 + 12.5 * A, 0.0, 0.01, (150.0, 0.0), (150.0 + 12 * A, 0.0), (), [c])
        self.assertEqual(r["verdict"], "a_firm")


class Measure(unittest.TestCase):
    def test_mass_scales_with_light(self):
        f = dict(g=100.0, r=200.0, i=270.0, z=320.0)
        e = {k: 0.5 for k in f}
        a = M.stellar_mass(f, e, 0.05, n_mc=20)
        b = M.stellar_mass({k: 10 * v for k, v in f.items()}, {k: 5.0 for k in f}, 0.05, n_mc=20)
        self.assertAlmostEqual(b["logm"] - a["logm"], 1.0, 4)
        self.assertGreater(a["sig_total"], 0.1)

    def test_probability(self):
        self.assertAlmostEqual(float(M.prob_above(10.0, 0.1)), 0.5, 6)
        self.assertGreater(M.prob_above(10.0, 0.1, 9.887), 0.8)

    def test_escape_speed(self):
        v = M.escape_speed(11.0, 5.0, 4.0, np.array([0.5, 1.0, 3.0]))
        self.assertTrue((np.diff(v) < 0).all())
        self.assertAlmostEqual(M.escape_speed(11.6020600, 5.0, 4.0, 1.0) / v[1], 2.0, 5)
        far = M.escape_speed(11.0, 1.0, 1.0, 200.0)           # far outside, a point mass
        self.assertAlmostEqual(far / np.sqrt(2 * M.G_KPC * 1e11 / 200.0), 1.0, 2)

    def test_local_flux(self):
        v, var, miss = M.local_flux(np.full((101, 101), 2.0), np.ones((101, 101)), 50.2, 49.7, 3.0, 0.5, 1.0, 1.5)
        self.assertAlmostEqual(v / (2 * np.pi * 36), 1.0, 2)
        self.assertEqual(miss, 0.0)


class LightCurves(unittest.TestCase):
    def test_snana_zero_point_comes_from_the_header(self):
        s = "SNID: x\nZP_FLUXCAL: 31.4\nREDSHIFT_HELIO: 0.02 +- 0.001\nVARLIST: MJD BAND FLUXCAL FLUXCALERR\nOBS: 1 g -3 1\nOBS: 2 r 5 1\nEND:\n"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.dat"
            p.write_text(s)
            h, t = L.read_snana(p)
        self.assertEqual((t.zp.iloc[0], t.flux.iloc[0], L.header_float(h, "REDSHIFT_HELIO")), (31.4, -3.0, 0.02))

    def test_rounded_covariance_warns(self):
        t = pd.DataFrame(dict(x0=[1e-3], mBERR=[.05], x1ERR=[.1], cERR=[.03], COV_x1_c=[1e-4], COV_x1_x0=[0.0], COV_c_x0=[0.0]))
        with self.assertWarns(UserWarning):
            L.salt_covariance(t)


class Samples(unittest.TestCase):
    def test_merge(self):
        t = pd.DataFrame(dict(name=["SN 2011fe", "2011fe", "1234", "1234", "a"], survey=["P", "Q", "P", "Q", "R"], ra=[210.77, 210.77, 10, 50, 10 + A / 2], dec=[54.27, 54.27, 0, 0, 0.0], z=[.0008, .0008, .05, .1, .05]))
        o, r = samples.merge_supernovae(t, survey="survey")
        self.assertEqual(list(o.sn_id), [0, 0, 1, 2, 1])

    def test_two_supernovae_in_one_galaxy(self):
        t = pd.DataFrame(dict(name=["a", "b"], ra=[10, 10 + A], dec=[0.0, 0.0], z=[.05, .05], pk=[55000.0, 57000.0]))
        self.assertEqual(samples.merge_supernovae(t, peak="pk")[1]["supernovae"], 2)

    def test_folds_keep_hosts_whole(self):
        h = np.repeat(np.arange(40), 3)
        f = samples.host_folds(h)
        self.assertTrue(all(len(set(f[h == k])) == 1 for k in range(40)))


class Standardize(unittest.TestCase):
    def test_step_comes_back(self):
        d = S.synthetic_sample(3000, step=0.06, seed=5)
        f = S.fit_tripp(d["mB"], d["x1"], d["c"], d["cov"], d["mu"], 1 - M.prob_above(d["logm"], d["logm_err"]))
        self.assertLess(abs(f["step"] - 0.06), 3 * S.FACTOR * f["err_step"])
        self.assertLess(abs(f["beta"] - 3.1), 0.2)

    def test_broken_covariance_is_refused(self):
        d = S.synthetic_sample(50)
        d["cov"][0, 0, 2] = d["cov"][0, 2, 0] = 1.0
        with self.assertRaises(ValueError):
            S.fit_tripp(d["mB"], d["x1"], d["c"], d["cov"], d["mu"], d["low"])

    def test_leave_one_out_sees_the_odd_survey(self):
        r = np.random.default_rng(0)
        g, x = np.repeat(["A", "B", "C"], 200), r.integers(0, 2, 600)
        y = r.normal(0, .1, 600) + np.where(g == "C", .2 * x, 0)
        t = S.leave_one_out(y, x, g, n_boot=50).set_index("left_out")
        self.assertLess(abs(t.value["C"]), 3 * t.se["C"])
        self.assertGreater(t.value["A"], 3 * t.se["A"])


class Archives(unittest.TestCase):
    def test_error_pages_are_not_data(self):
        chk = Q._csv_check("ra")
        self.assertTrue(chk(b'<?xml version="1.0"?><VOTABLE><INFO name="QUERY_STATUS" value="ERROR">pool</INFO></VOTABLE>'))
        self.assertTrue(chk(b"<!doctype html><title>Page unavailable</title>"))
        self.assertEqual(chk(b"ra,dec\n1,2\n"), "")


class Books(unittest.TestCase):
    def test_registry(self):
        t = sources.table()
        self.assertTrue(t.key.is_unique and (t.what != "").all())
        self.assertFalse(sources.find(publishable=True).policy.str.contains("internal").any())
        self.assertGreater(len(sources.traps("redshift")), 5)

    def test_log(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.md"
            logbook.append(p, "A_20260101", "step is zero")
            logbook.append(p, "B_20260102", "WITHDRAWN: wrong sign")
            self.assertEqual(list(logbook.index(p).withdrawn), [False, True])
            self.assertEqual(list(logbook.search("step zero", p).tag), ["A_20260101"])
            with self.assertRaises(ValueError):
                logbook.append(p, "A_20260101", "again")


if __name__ == "__main__":
    unittest.main()

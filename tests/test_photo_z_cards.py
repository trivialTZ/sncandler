"""Photometric redshifts in the host search and the cards, and lists with several processes.  Every table here is SYNTHETIC."""
import json
import os
import sys
import tempfile
import unittest
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sncandler import dossier as D, hostcard as HC, hosts as H, hostsed, lightcurves as L, query as Q

RA, DEC = 150.0, 2.0


def at(dx, dy=0.0):
    return dict(ra=RA + dx / 3600 / np.cos(np.radians(DEC)), dec=DEC + dy / 3600)


class Vote(unittest.TestCase):
    CAT = pd.DataFrame([dict(at(1.0), z=0.36), dict(at(5.0), z=0.305), dict(at(0.5), z=0.8)]).assign(is_spec=True)

    def test_window(self):
        v = H.redshift_vote(RA, DEC, 0.30, self.CAT)
        self.assertAlmostEqual(v.zspec, 0.305)                                       # a spectroscopic redshift: within .01
        for e in (0.001, 0.02, np.nan):
            self.assertAlmostEqual(H.redshift_vote(RA, DEC, 0.30, self.CAT, z_err=e).zspec, 0.305)
        self.assertAlmostEqual(H.redshift_vote(RA, DEC, 0.30, self.CAT, z_err=0.03).zspec, 0.36)       # the nearest that the error allows
        self.assertIsNone(H.redshift_vote(RA, DEC, 0.50, self.CAT, z_err=0.03))

    def test_the_catalogue_vote_no_longer_goes_to_a_neighbour(self):
        ls = pd.DataFrame([dict(dict(type="EXP", ref_cat="", shape_r=0.7, shape_e1=0.0, shape_e2=0.0, flux_g=3.0, flux_r=5.0, flux_z=8.0, galdepth_r=400.0, fracflux_r=0.0), **r)
                           for r in (at(1.0), at(5.0))])
        d = Q.decide_tables(RA, DEC, 0.30, dict(ls=ls, ned=self.CAT.assign(zflag="SLS")), 0.03)
        self.assertAlmostEqual(d.sep_arcsec, 1.0, places=2)
        self.assertIn("NEDLVS", d.host.voters)


class Nearby(unittest.TestCase):
    def test_who_is_reviewed(self):
        got = [H.is_nearby(z, z_err=e) for z, e in ((0.02, np.nan), (0.031, 0.001), (0.031, 0.02), (0.04, 0.03), (0.04, 0.005), (0.2, 0.03), (np.nan, 0.03), (-0.001, np.nan))]
        self.assertEqual(got, [True, False, False, True, False, False, False, True])
        self.assertEqual([H.lowest_z(0.04, e) for e in (np.nan, 0.02)], [0.04, 0.04])
        self.assertAlmostEqual(H.lowest_z(0.04, 0.03), 0.01)
        self.assertEqual((H.lowest_z(0.02, 0.05), H.lowest_z(0.002, 0.05)), (0.003, 0.002))

    def test_an_uncertain_redshift_finds_the_big_galaxy(self):
        """A knot 90" from the centre of a galaxy with D25 / 2 = 120", at z .012; the transient is said to be at .04 +- .03."""
        ls = pd.DataFrame([dict(at(1.0), type="EXP", ref_cat="", shape_r=0.8, shape_e1=0.0, shape_e2=0.0, flux_g=20.0, flux_r=25.0, flux_z=28.0, galdepth_r=400.0, fracflux_r=0.0, ls_id=1)])
        leda = pd.DataFrame([dict(at(90.0), name="SYNTHETIC 1", a_arcsec=120.0, q=0.8, pa_deg=90.0, z=0.012, z_kind="spec", z_src="GLADE+")])
        T = dict(ls=ls, leda=leda)
        self.assertEqual(Q.decide_tables(RA, DEC, 0.04, T, 0.03).host.name, "SYNTHETIC 1")
        self.assertEqual(Q.decide_tables(RA, DEC, 0.04, T, 0.003).host.name, "")
        self.assertEqual(Q.decide_tables(RA, DEC, 0.15, T, 0.03).host.name, "")

    def test_gather_asks_for_the_big_galaxies(self):
        radius = []
        empty = dict(ls=pd.DataFrame(), ps1=pd.DataFrame(), sga=None, sdss=None, desi=None, ned=None, glade=None)
        with mock.patch.object(Q, "surroundings", lambda *a, **k: (dict(empty), {})), mock.patch.object(Q, "nearby_galaxies", lambda ra, dec, r: radius.append(r) or pd.DataFrame()):
            for e in (0.03, 0.001):
                T, _ = Q.gather(RA, DEC, 0.04, e, extras=False)
        self.assertEqual(len(radius), 1)
        self.assertAlmostEqual(radius[0], Q.radii(0.01)["leda"])


class Cards(unittest.TestCase):
    PZ = dict(converged=True, quality="ok", reason="", z=0.33, t0=61000.0, t0_err=0.3, x1=0.4, c=-0.02, mB=22.1, cov_z=np.diag([0.02, 0.05, 0.3, 0.06]) ** 2, at_bound=False,
              n=30, chi2=25.0, ndof=26, model="salt3", model_version="2.0", sncosmo_version="0")

    def card(self, host, z=None, fit=None, **kw):
        g = SimpleNamespace(**{**dict(ra=RA, dec=DEC, name="", catalog="LS", source_id=1, zspec=np.nan, zspec_src="none", zspec_state="none", zphot=0.30, zphot_lo=0.22, zphot_hi=0.42), **host})
        hd = dict(decision=SimpleNamespace(host=g, klass="firm"), tables={}, klass=host.get("klass", "firm"), zspec=None, zspec_err=None, state="none", src="")
        lc = pd.DataFrame(dict(mjd=np.arange(61000.0, 61010.0), band="lsstr", flux=100.0, flux_err=1.0, zp=31.4))
        seen = {}

        def pz(p, q, w, same_fluxes, **k):
            seen.update(q=q, w=w, same=same_fluxes)
            return dict(logm_p50=9.9, logm_p16=9.7, logm_p84=10.1, logm_p16_tot=9.6, logm_p84_tot=10.2, log_sfr_p50=0.1, log_sfr_p16=-0.1, log_sfr_p84=0.3, grade_logm="ok", grade_log_sfr="bad",
                        flags=[dict(level="bad", code="x", text="SYNTHETIC reason")], n_bands=5, n_z=len(q), chi2_min=3.0, p_logm_above={10.0: 0.4})

        def body(d, *a):
            d.extra["host_phot"] = SimpleNamespace(checks={"method": "catalogue"}, table=None, host={})
            d.put("host_bands", ["decam_g", "decam_r"])
        with mock.patch.object(D, "_host", lambda *a: hd), mock.patch.object(D, "_host_centre_z", lambda *a, **k: None), mock.patch.object(HC, "body", body), \
                mock.patch.object(hostsed, "fit_pz", pz), mock.patch.object(Q, "irsa_ebv", lambda *a: dict(sfd=0.02, sf11=0.0172)), \
                mock.patch.object(L, "fit_salt_photoz", lambda *a, **k: seen.update(salt=a) or (fit or self.PZ)), mock.patch.object(D, "read_lc", lambda *a, **k: (lc, "SYNTHETIC")):
            d = D.build(None, RA, DEC, z, 0.001 if z else None, parts=("dust", "host", "lightcurve"), lc="SYNTHETIC", **kw)
        return d, seen

    def test_separate_keys(self):
        d, seen = self.card({}, photo_z=True)
        self.assertNotIn("z", d.values)
        self.assertNotIn("z_cmb", d.values)
        self.assertFalse([k for k in d.values if k.startswith("salt_") and not k.startswith("salt_pz_")] or "host_logm" in d.values)
        self.assertEqual((d.get("z_phot"), d.get("z_phot_95")), (0.30, [0.22, 0.42]))
        self.assertAlmostEqual(d.err("z_phot"), 0.2 / 3.92, places=3)
        self.assertEqual((d.get("salt_pz_z"), d.get("salt_pz_x1"), d.get("salt_pz_quality")), (0.33, 0.4, "ok"))
        self.assertEqual(np.shape(d.get("salt_pz_cov_z_mB_x1_c")), (4, 4))
        self.assertAlmostEqual(seen["salt"][1], 0.30)
        self.assertAlmostEqual(seen["salt"][2], 0.2 / 3.92)
        self.assertEqual((d.get("host_logm_pz"), d.get("host_p_logm_above_10_pz"), seen["same"]), (9.9, 0.4, True))
        self.assertAlmostEqual(d.err("host_logm_pz"), 0.3)
        self.assertNotIn("host_logm_pz_photometry_hash", d.values)
        self.assertTrue(any("input digest" in note for note in d.notes))
        self.assertEqual(d.get("host_log_sfr_pz_rejected"), 0.1)                       # a grade 'bad' keeps the number out of its own key
        q, w = seen["q"], seen["w"]
        # The catalogue reports a median, so the two sides have equal probability even with unequal widths.
        np.testing.assert_allclose([w[q < edge].sum() for edge in (.22, .30, .42)], [.025, .50, .975], atol=.0003)
        for lang in ("en", "zh"):
            self.assertIn("0.33", d.card(lang))
        json.dumps(d.as_dict())

    def test_only_on_request_and_only_without_a_redshift(self):
        d, seen = self.card({})
        self.assertFalse([k for k in d.values if "pz" in k or "z_phot" in k] or seen)
        with mock.patch.object(L, "fit_salt", return_value=dict(converged=False, reason="SYNTHETIC")):
            d, seen = self.card({}, z=0.31, photo_z=True)
        self.assertEqual(d.get("z"), 0.31)
        self.assertFalse([k for k in d.values if "pz" in k or "z_phot" in k] or seen)

    def test_not_firm_or_no_interval(self):
        for host, word in ((dict(klass="fair"), "fair"), (dict(zphot=np.nan), "none for the host"), (dict(zphot_lo=0.5), "none for the host")):
            d, seen = self.card(host, photo_z=True)
            self.assertNotIn("z_phot", d.values)
            self.assertIn(word, next(a["note"] for a in d.asked if a["service"] == "photometric redshift"))

    def test_a_doubtful_fit_is_kept_out(self):
        d, _ = self.card({}, photo_z=True, fit={**self.PZ, "quality": "z_ambiguous"})
        self.assertNotIn("salt_pz_x1", d.values)
        self.assertEqual(d.get("salt_pz_x1_rejected"), 0.4)
        d, _ = self.card({}, photo_z=True, fit=dict(converged=False, reason="SYNTHETIC"))
        self.assertEqual(d.get("salt_pz_quality"), "no_fit")

    def test_the_galaxy_itself(self):
        t = pd.DataFrame([dict(at(0.2), type="EXP", sep=0.2, z_phot_l95=0.1, z_phot_median=0.2, z_phot_u95=0.3)])
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(Q, "legacy_surveys", lambda *a, **k: t):
            self.assertEqual(D._photo_z(d, HC.given_host(RA, DEC)), (0.2, 0.1, 0.3))
        with mock.patch.object(Q, "legacy_surveys", side_effect=Q.SourceDown("SYNTHETIC")):
            self.assertIsNone(D._photo_z(D.Dossier("SYNTHETIC"), HC.given_host(RA, DEC)))


class Folded(unittest.TestCase):
    def test_a_companion_in_the_light_of_a_bright_galaxy_is_marked(self):
        base = dict(type="SER", shape_r=10.0, shape_e1=0.0, shape_e2=0.0, sersic=1.0, brick_primary=True)
        t = pd.DataFrame([dict(base, **at(12.0), flux_r=5000.0), dict(base, **at(0.1), flux_r=300.0, shape_r=1.5), dict(base, **at(100.0), flux_r=300.0)])
        t["sep"] = [12.0, 0.1, 100.0]
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(hostsed, "_ls_rows", lambda *a: t):
            self.assertEqual(HC._row_at(d, RA, DEC).flux_r, 5000.0)
        self.assertTrue(d.get("host_folded"))
        d = D.Dossier("SYNTHETIC")
        with mock.patch.object(hostsed, "_ls_rows", lambda *a: t.iloc[1:]):
            self.assertEqual(HC._row_at(d, RA, DEC).flux_r, 300.0)
        self.assertNotIn("host_folded", d.values)


class CandidateMasses(unittest.TestCase):
    def test_every_galaxy_is_measured_once_and_in_order(self):
        c = pd.DataFrame([dict(sn=0, name="a", slot=0, kind="named", p=0.8, ra=10.0, dec=5.0, z=0.1, depth_r=23.5), dict(sn=0, name="a", slot=1, kind="other", p=0.15, ra=10.001, dec=5.0, z=0.1, depth_r=23.5),
                          dict(sn=0, name="a", slot=2, kind="other", p=0.02, ra=10.002, dec=5.0, z=0.1, depth_r=23.5),
                          dict(sn=0, name="a", slot=3, kind="unseen", p=0.03, z=0.1, depth_r=23.5), dict(sn=1, name="b", slot=0, kind="named", p=0.9, ra=11.0, dec=5.0, z=np.nan, depth_r=23.5),
                          dict(sn=1, name="b", slot=3, kind="unseen", p=0.1, z=np.nan, depth_r=23.5)])

        def build(name, ra, dec, z=None, **k):
            self.assertTrue(k["at_host"] and k["photo_z"])
            d = D.Dossier(name)
            if z is None:
                d.put("host_logm_pz", 9.0, 0.4)
            elif ra == 10.0:
                d.put("host_logm", 10.5, 0.1)
                d.put("host_logm_scale", "hostsed")
            elif ra == 10.002:
                d.put("host_logm", 11.0, 0.1)
                HC._folded(d)                                                    # the brighter galaxy was measured, not this one
            else:
                d.put("host_logm_rejected", 7.0, 0.1)                            # graded bad: no mass
            return d
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(D, "build", build), mock.patch("builtins.print"):
            m = HC.candidate_masses(c, folder)
        np.testing.assert_array_equal(m.logm, [10.5, np.nan, np.nan, np.nan, 9.0, np.nan])
        self.assertEqual(m.logm_from.tolist(), ["z", "", "none: piece of a brighter galaxy", "", "photo-z", ""])
        a = H.alternatives(m, "logm", "logm_err", unseen="mass", zero=10)
        self.assertAlmostEqual(a["host"][0, 0], 0.5)
        self.assertEqual((a["weight"] > 0).sum(1).tolist(), [2, 1])
        self.assertEqual(len(HC.candidate_masses(c[c.kind == "unseen"], "unused").logm), 2)


def _claim(folder, n, out):
    os.environ["SNCANDLER_CACHE"] = folder
    from sncandler import query
    clock = query._shared_clock

    def noted(host, change):                 # the moment of the claim, inside the lock: a clock read after the return is late by as long as a busy machine likes
        def claim(t):
            free = change(t)
            out.put(free - 0.15)
            return free
        clock(host, claim)
    query._shared_clock = noted
    for _ in range(n):
        query.shared_wait("SYNTHETIC.host", 0.15)


class SeveralProcesses(unittest.TestCase):
    def test_the_pace_is_shared(self):
        with tempfile.TemporaryDirectory() as folder:
            c = get_context("spawn")
            q = c.Queue()
            ps = [c.Process(target=_claim, args=(folder, 4, q)) for _ in range(3)]
            [p.start() for p in ps]
            t = sorted(q.get(timeout=60) for _ in range(12))
            [p.join() for p in ps]
        self.assertGreater(min(np.diff(t)), 0.149)                                      # never closer than one process alone would come; the file holds milliseconds

    def test_a_rate_limit_stops_everybody(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SNCANDLER_CACHE": folder}):
            # File I/O can consume most of a short real timeout. Check the absolute
            # deadline even when the second caller arrives after a slow first write.
            with mock.patch.object(Q, "time") as clock:
                def advance(delay):
                    clock.time.return_value += delay
                clock.time.return_value = 100.
                clock.sleep.side_effect = advance
                Q.shared_until("SYNTHETIC.host", 100.4)
                clock.time.return_value = 100.17
                Q.shared_until("SYNTHETIC.host", 100.27)
                Q.shared_wait("SYNTHETIC.host")
                self.assertAlmostEqual(clock.sleep.call_args[0][0], .23)
                self.assertAlmostEqual(clock.time(), 100.4)
                record = Path(folder) / "SYNTHETIC.host" / ".next_call"
                self.assertAlmostEqual(float(record.read_text()), 101.4)
                record.write_text("9e12")  # a broken clock is ignored
                Q.shared_wait("SYNTHETIC.host")
                self.assertEqual(clock.sleep.call_count, 2)
                clock.sleep.assert_called_with(0.)
                self.assertAlmostEqual(float(record.read_text()), 101.4)

    def test_a_list_with_workers_equals_one_without(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SNCANDLER_CACHE": folder + "/cache"}):
            src = Path(folder) / "list.csv"
            src.write_text("name,ra,dec,z\n" + "\n".join(f"SYNTHETIC {k},{10 + k},5,0.0{k + 1}" for k in range(4)) + "\nSYNTHETIC 0,11,6,0.05\n")
            kw = dict(parts=("lightcurve",), lc=None, host=False)
            with mock.patch("builtins.print"), mock.patch.object(D, "_lightcurve", lambda *a: None):
                self.assertEqual(D.run_list(src, folder + "/one", **kw), (5, 5))
            a = pd.read_csv(folder + "/one/summary.csv")
            self.assertEqual(a.list_file.nunique(), 5)
            # the same rows from three processes: no step that asks an archive
            kw["parts"] = ("nothing",)
            with mock.patch("builtins.print"):
                self.assertEqual(D.run_list(src, folder + "/three", workers=3, **kw), (5, 5))
                self.assertEqual(D.run_list(src, folder + "/three", workers=3, **kw), (0, 5))        # resumed
            b = pd.read_csv(folder + "/three/summary.csv")
            self.assertEqual((a.list_file.tolist(), a.z.tolist(), a.ra.tolist()), (b.list_file.tolist(), b.z.tolist(), b.ra.tolist()))
            with self.assertRaises(ValueError):
                D.run_list(src, folder, workers=0)


if __name__ == "__main__":
    unittest.main()

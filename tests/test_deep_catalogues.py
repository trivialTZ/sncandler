"""Rubin Object rows and Euclid DR1 rows as host candidates.  All rows are SYNTHETIC, in the public column names of the two archives."""
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sncandler import hosts as H, query as Q, sky

RA, DEC = 53.0, -28.0
TWO_LN2 = 1.3862943611198906


def at(east, north=0.0):
    return RA + east / 3600 / np.cos(np.radians(DEC)), DEC + north / 3600


def lsst_row(east, north=0.0, mag=21.0, a=1.0, q=0.5, pa=30.0, factor=TWO_LN2, **kw):
    """What the pipeline would write for a galaxy of half-light semi-major axis a, axis ratio q and position angle pa (north through east)."""
    ra, dec = at(east, north)
    p, s2, l2 = np.radians(pa), (a * q) ** 2, a ** 2
    ee, nn = l2 * np.sin(p) ** 2 + s2 * np.cos(p) ** 2, l2 * np.cos(p) ** 2 + s2 * np.sin(p) ** 2
    en = (l2 - s2) * np.sin(p) * np.cos(p)
    f = 10 ** (0.4 * (31.4 - mag))
    return dict(dict(objectId=2132231713982612931, coord_ra=ra, coord_dec=dec, sersic_reff_x=np.sqrt(ee) / 0.2 / factor, sersic_reff_y=np.sqrt(nn) / 0.2 / factor,
                     sersic_rho=-en / np.sqrt(ee * nn), sersic_index=1.0, g_sersicFlux=0.6 * f, r_sersicFlux=f, z_sersicFlux=1.5 * f, r_sersicFluxErr=30.0,
                     refExtendedness=1.0, sersic_unknown_flag=False, sersic_no_data_flag=False, ebv=0.0), **kw)


class Lsst(unittest.TestCase):
    def test_ellipse_is_recovered(self):
        for pa in (-80.0, -30.0, 0.0, 20.0, 45.0, 90.0):
            c = H.candidates_from_lsst(pd.DataFrame([lsst_row(0, a=2.0, q=0.4, pa=pa)]), "dp2").iloc[0]
            self.assertAlmostEqual(c.a, 2.0, places=6)
            self.assertAlmostEqual(c.q, 0.4, places=6)
            self.assertAlmostEqual(np.sin(c.pa - np.radians(pa)), 0.0, places=6)
        # a transient on the major axis is nearer in light radii than one on the minor axis: north-east, not north-west
        c = H.candidates_from_lsst(pd.DataFrame([lsst_row(0, a=2.0, q=0.4, pa=45.0)]), "dp2").iloc[0]
        ne, nw = (float(sky.ellipse_radius(x, 1.0, c.a, c.q, c.pa)) for x in (1.0, -1.0))
        self.assertAlmostEqual(nw / ne, 1 / 0.4, places=6)

    def test_theta_columns_run_from_east(self):
        r = lsst_row(0, a=2.0, q=0.4, pa=30.0)
        t = pd.DataFrame([{**{k: v for k, v in r.items() if k not in ("sersic_reff_x", "sersic_reff_y", "sersic_rho")},
                           "sersic_reff_major": 2.0 / TWO_LN2, "sersic_reff_minor": 0.8 / TWO_LN2, "sersic_theta": 60.0}])
        a, b = H.candidates_from_lsst(t, "dp2").iloc[0], H.candidates_from_lsst(pd.DataFrame([r]), "dp2").iloc[0]
        np.testing.assert_allclose([a.a, a.q, a.pa], [b.a, b.q, b.pa], rtol=1e-6)

    def test_the_release_decides_the_factor(self):
        t = pd.DataFrame([lsst_row(0, a=2.0)])
        for release in ("dp1", "DP2"):
            self.assertAlmostEqual(H.candidates_from_lsst(t, release).a[0], 2.0, places=6)
        self.assertAlmostEqual(H.candidates_from_lsst(t, "dr1", size_factor=1.0).a[0], 2.0 / TWO_LN2, places=6)
        with self.assertRaisesRegex(ValueError, "size_factor"):
            H.candidates_from_lsst(t, "dr1")
        with self.assertRaisesRegex(ValueError, "sersic_reff_x"):
            H.candidates_from_lsst(t.drop(columns="sersic_rho"), "dp2")

    def test_flux_dust_depth_and_ids(self):
        t = pd.DataFrame([lsst_row(0, mag=21.0, ebv=0.1), lsst_row(5, mag=25.3, objectId=-545340000482145341), lsst_row(9, mag=25.4)])
        t["objectId"] = t.objectId.astype("Int64")
        c = H.candidates_from_lsst(t, "dp2")
        self.assertAlmostEqual(22.5 - 2.5 * np.log10(c.flux_r[0]), 21.0 - 2.273 * 0.1, places=5)       # nJy, and the dust of the SFD98 scale
        self.assertAlmostEqual(22.5 - 2.5 * np.log10(c.flux_r[2]), 25.4, places=5)
        self.assertEqual(c.source_id.tolist(), [2132231713982612931, -545340000482145341, 2132231713982612931])
        self.assertAlmostEqual(c.depth_r[0], 31.4 - 2.5 * np.log10(150), places=5)
        self.assertEqual(H.candidates_from_lsst(t, "dp2", depth_r=24.7).depth_r[0], 24.7)

    def test_points_failed_fits_and_blends(self):
        t = pd.DataFrame([lsst_row(0, mag=19.0, refExtendedness=0.0), lsst_row(5, mag=24.5, refExtendedness=0.0),
                          lsst_row(9, sersic_unknown_flag=True, r_cModel_exp_reff_major=1.5, r_cModel_exp_reff_minor=0.6, r_cModel_exp_theta=70.0),
                          lsst_row(20, sersic_reff_x=np.nan), lsst_row(30, r_blendedness=0.75), lsst_row(40, r_blendedness=-51.0)])
        c = H.candidates_from_lsst(t, "dp2")
        self.assertEqual(c.is_star.tolist(), [True, False, False, False, False, False])
        self.assertEqual(c.type[1], "PSF")
        np.testing.assert_allclose([c.a[2], c.q[2], np.degrees(c.pa[2])], [1.5, 0.4, 20.0])              # no factor for the cModel ellipse
        self.assertEqual((c.a[3], c.q[3]), (0.5, 1.0))
        np.testing.assert_allclose(c.blend[4:], [3.0, 0.0])

    def test_a_runaway_radius_is_held(self):
        c = H.candidates_from_lsst(pd.DataFrame([lsst_row(0, mag=20.7, a=35.0, q=0.5), lsst_row(60, mag=17.0, a=12.0, q=0.5)]), "dp1")
        self.assertAlmostEqual(20.7 + 2.5 * np.log10(2 * np.pi * c.a[0] ** 2 * 0.5), H.SB_FAINTEST, places=5)
        self.assertAlmostEqual(c.a[1], 12.0, places=5)

    def test_photo_z_columns(self):
        t = pd.DataFrame([lsst_row(0, bpz_z_median=0.5, bpz_z_err95_lower=0.4, bpz_z_err95_upper=0.7)])
        c = H.candidates_from_lsst(t, "dp2", photo_z="bpz").iloc[0]
        self.assertEqual((c.zphot_lo, c.zphot, c.zphot_hi), (0.4, 0.5, 0.7))
        self.assertTrue(np.isnan(H.candidates_from_lsst(t, "dp2").zphot[0]))
        with self.assertRaisesRegex(ValueError, "fzboost_z_err95_lower"):
            H.candidates_from_lsst(t, "dp2", photo_z="fzboost")

    def test_host_of_a_transient(self):
        rng = np.random.default_rng(1)
        rows = [lsst_row(1.2, 0.8, mag=22.0, a=0.8, objectId=11), lsst_row(-9.0, 2.0, mag=21.0, objectId=12)]
        rows += [lsst_row(*(rng.choice([-1, 1], 2) * rng.uniform(20, 40, 2)), mag=rng.uniform(23, 25), a=0.4, objectId=100 + i) for i in range(30)]
        d = H.decide_many(pd.DataFrame(dict(ra=[RA], dec=[DEC], z=[0.4], z_err=[0.001])), H.candidates_from_lsst(pd.DataFrame(rows), "dp2"))
        self.assertEqual((d.host_source_id[0], d.host_class[0], d.image_catalog[0]), (11, "firm", "LSST"))


def euclid_row(east, north=0.0, mag=22.0, a=1.0, q=0.6, pa=30.0, **kw):
    ra, dec = at(east, north)
    f = 10 ** (0.4 * (23.9 - mag))
    return dict(dict(object_id=-530992479280996108, ra=ra, dec=dec, spurious_flag=0, point_like_prob=0.01, gal_ebv=0.0, semimajor_axis=a / 0.12, position_angle=pa, ellipticity=1 - q,
                     flux_detection_total=f, fluxerr_detection_total=0.02, flux_vis_sersic=f, flux_y_sersic=2 * f, flux_j_sersic=2.5 * f, flux_h_sersic=3 * f,
                     phz_median=0.42, phz_95_int_1=0.3, phz_95_int_2=0.6, phz_flags=0, phz_classification=2), **kw)


class Euclid(unittest.TestCase):
    def test_rows(self):
        t = pd.DataFrame([euclid_row(0, a=2.0), euclid_row(5, point_like_prob=0.99), euclid_row(9, spurious_flag=1), euclid_row(12, phz_flags=10), euclid_row(20, phz_classification=1, phz_flags=1),
                          euclid_row(30, mag=25.9, gal_ebv=0.1)])
        c = H.candidates_from_euclid(t)
        self.assertEqual(len(c), 5)
        np.testing.assert_allclose([c.a[0], c.q[0], np.degrees(c.pa[0])], [2.0, 0.6, 30.0])
        self.assertEqual(c.is_star.tolist(), [False, True, False, True, False])
        np.testing.assert_allclose([c.zphot_lo[0], c.zphot[0], c.zphot_hi[0]], [0.3 - 0.071, 0.42, 0.6 + 0.071])      # flag 0: the published interval is too narrow
        self.assertEqual((c.zphot_lo[3], c.zphot_hi[3]), (0.3, 0.6))
        self.assertTrue(np.isnan(c.zphot_hi[2]))
        self.assertAlmostEqual(22.5 - 2.5 * np.log10(c.flux_r[0]), 22.2, places=6)                       # r = VIS + 0.2
        self.assertAlmostEqual(22.5 - 2.5 * np.log10(c.flux_r[4]), 25.9 + 0.2 - 0.19, places=6)
        self.assertAlmostEqual(c.flux_h[0] / c.flux_vis[0], 3.0)
        self.assertEqual(c.source_id[0], -530992479280996108)

    def test_query_asks_deep_then_wide_and_keeps_ids(self):
        asked = []

        def tap(service, adql, must_have, **kw):
            asked.append(adql)
            if "phz" in adql:
                return pd.DataFrame(dict(object_id=[-530992479280996108], phz_median=[0.4], phz_70_int_1=[0.3], phz_70_int_2=[0.5], phz_95_int_1=[0.2], phz_95_int_2=[0.6], phz_flags=[0], phz_classification=[2]))
            return pd.DataFrame([euclid_row(1.0)]).drop(columns=["phz_median", "phz_95_int_1", "phz_95_int_2", "phz_flags", "phz_classification"]) if "wide" in adql else pd.DataFrame(columns=["object_id", "ra", "dec"])
        with mock.patch.object(Q, "tap", tap):
            t = Q.euclid(RA, DEC)
        self.assertEqual(["deep" in q for q in asked], [True, False, False])
        self.assertIn("-530992479280996108", asked[2])
        self.assertEqual((t.object_id[0], t.layer[0], t.phz_median[0]), (-530992479280996108, "wide", 0.4))
        asked.clear()
        with mock.patch.object(Q, "tap", tap):
            Q.euclid(150.0, 2.0, photo_z=False)
        self.assertEqual(len(asked), 1)                                                                 # far from the Deep Fields

    def test_sources_survive_failed_redshifts(self):
        def tap(service, adql, must_have, **kw):
            if "phz" in adql:
                raise Q.SourceDown("SYNTHETIC outage")
            return pd.DataFrame([euclid_row(1.0)])
        with mock.patch.object(Q, "tap", tap), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = Q.euclid(RA, DEC)
        self.assertEqual((len(t), len(t.attrs["down"])), (1, 1))

    def test_find_host_uses_it_only_on_request(self):
        base = dict(ls=pd.DataFrame(), ps1=pd.DataFrame(), sga=None, sdss=None, desi=None, ned=None, glade=None)
        eu = pd.DataFrame([euclid_row(0.6, mag=24.8, a=0.5), euclid_row(8.0, mag=21.0)])
        with mock.patch.object(Q, "surroundings", lambda *a, **k: (dict(base), {})), mock.patch.object(Q, "gaia", lambda *a: pd.DataFrame()), \
                mock.patch.object(Q, "nsc", lambda *a: pd.DataFrame()), mock.patch.object(Q, "twomass_xsc", lambda *a: pd.DataFrame()), \
                mock.patch.object(Q, "_euclid", lambda *a: eu) as m:
            d, bad, T = Q.find_host(RA, DEC, 0.42, 0.001, euclid=True)
            self.assertEqual((d.image_catalog, d.klass, bad), ("EUCLID", "firm", {}))
            self.assertLess(d.sep_arcsec, 1.0)
            d, bad, T = Q.find_host(RA, DEC, 0.42, 0.001)
            self.assertIsNone(d.host)
            self.assertNotIn("euclid", T)
        del m

    def test_nearby_legacy_surveys_votes_first(self):
        ls = pd.DataFrame([dict(ra=at(2)[0], dec=DEC, type="EXP", shape_r=3.0, shape_e1=0.0, shape_e2=0.0, flux_g=50.0, flux_r=100.0, flux_z=150.0, ls_id=5)])
        eu = pd.DataFrame([euclid_row(2.0, mag=17.7, a=3.0), euclid_row(0.5, mag=23.0, a=0.6)])
        for z, name in ((0.05, "LS"), (0.4, "EUCLID"), (np.nan, "EUCLID")):
            self.assertEqual(Q.decide_tables(RA, DEC, z, dict(ls=ls, euclid=eu), 0.001).image_catalog, name)


if __name__ == "__main__":
    unittest.main()

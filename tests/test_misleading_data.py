"""SYNTHETIC data that a simple rule reads wrongly: host variability, bands without signal, quasar colours, lines with wings."""
import unittest
import warnings

import numpy as np
import pandas as pd

from sncandler import hostsed as HS, hostspec as H, hostspectra as HP, lightcurves as lc


class StartingDate(unittest.TestCase):
    def test_a_season_of_host_variability_does_not_hide_the_supernova(self):
        """200 epochs of a faint offset (7 sigma) in one season, a normal supernova with about 35 detections in another."""
        import sncosmo
        for seed in range(3):
            r = np.random.default_rng(seed)
            m = sncosmo.Model("salt3")
            m.set(z=.135, t0=59400., x1=.3, c=.02)
            m.set_source_peakabsmag(-19.1, "bessellb", "ab")
            t = np.concatenate([58200. + 365.25 * k + np.arange(0, 200, 2.) for k in range(6)])
            err, d = 10 ** (.4 * 4.2) / 5, []
            for b in ("ztfg", "ztfr"):
                f = np.clip(m.bandflux(b, t, 25., "ab"), 0, None) + 7 * err * ((t > 58565) & (t < 58770)) + r.normal(0, err, len(t))
                d.append(pd.DataFrame(dict(mjd=t, band=b, flux=f, flux_err=err, zp=25., zpsys="ab")))
            q = lc.fit_salt(pd.concat(d, ignore_index=True), .135, 0.)
            self.assertLess(abs(q["t0"] - 59400), 2., q["quality"])
            self.assertEqual(q["quality"], "ok")


class NoRedBand(unittest.TestCase):
    def test_a_forced_w1_flux_without_signal_is_no_red_band(self):
        g, z = HS.grid(), .9
        M = HS.delayed_bins(np.array([4.]), np.array([.8]), g.edges)[0] * 10 ** 10.6
        bands = ["lsst_" + b for b in "ugrizy"] + ["wise_w1", "wise_w2"]
        f = HS.model_photometry(bands, z, z, M, 0., .3)[0][0]
        e = np.r_[f[:6] / 25, 1e4, 1e4]
        for n in (6, 8):
            T, _ = HS.combine([HS.Measurement(b, q, s, "SYNTHETIC", "total", mw_transmission=1.) for b, q, s in list(zip(bands, f, e))[:n]], 0.)
            self.assertIn("no_red_band", [x["code"] for x in HS.fit(T, z, z)["flags"]], f"{n} bands")


class ActiveNucleus(unittest.TestCase):
    def test_a_quasar_colour_above_the_limit_of_the_rule_is_named(self):
        """z 1.5, hot dust as bright as the galaxy in W1 with W1 - W2 = 1.35: log M comes out 0.5 dex too high."""
        g, z = HS.grid(), 1.5
        M = HS.delayed_bins(np.array([1.5]), np.array([1.]), g.edges)[0] * 10 ** 10.6
        bands = ["decam_" + b for b in "griz"] + ["wise_w1", "wise_w2"]
        f = HS.model_photometry(bands, z, z, M, 0., .5)[0][0]
        logm = []
        for share in (0., 1.):
            q = f + share * f[4] * np.r_[0, 0, 0, 0, 1, 10 ** (.4 * (1.35 - .64))]
            T, _ = HS.combine([HS.Measurement(b, x, x / 30, "SYNTHETIC", "total", mw_transmission=1.) for b, x in zip(bands, q)], 0.)
            o = HS.fit(T, z, z)
            logm.append(o["logm_p50"])
        self.assertGreater(logm[1] - logm[0], .4)
        self.assertTrue([x for x in o["flags"] if x["level"] in ("check", "bad")], f"grades {o['grade']}")


class LineProfile(unittest.TestCase):
    def spectrum(self, ew, sn, comps, broad=0., sb=1000.):
        z, w = .03, 3700 * 10 ** (1e-4 * np.arange(3900))
        lam = H.vac_to_air(w / (1 + z))
        a, b = H._edges(lam)
        f = np.ones(len(w))
        for n, x in dict(Halpha=1., Hbeta=.35, NII6584=.315, NII6548=.106, OIII5007=.28, OIII4959=.094, SII6716=.157, SII6731=.115).items():
            for share, sig in comps:
                f = f + share * ew * x * H._gauss_pix(a, b, H.LAM[n], np.hypot(sig / 2.998e5, 1 / 2000 / 2.3548) * H.LAM[n])
            if n in ("Halpha", "Hbeta"):
                f = f + broad * ew * x * H._gauss_pix(a, b, H.LAM[n], sb / 2.998e5 * H.LAM[n])
        e = np.sqrt(f) / sn
        return H._table(w, f + np.random.default_rng(1).normal(0, e), 1 / e ** 2, w / 2000, frame_in="vacuum", flux_unit=1e-17, ra=150., dec=2., flux_calibrated=True)

    def codes(self, t):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = HP.measure([t], z=.03, z_cmb=.03, ebv_mw=0., method="local", populations=False, n_draws=0).iloc[0]
        return [x["code"] for x in r["flags"]], r["f_Halpha"]

    def test_a_normal_wing_at_high_signal_is_no_broad_line_agn(self):
        """80 % of the light at 100 km/s, 20 % at 260 km/s: the flux is right to 1 %."""
        for ew, sn in ((100., 60), (30., 200), (300., 50)):
            c, f = self.codes(self.spectrum(ew, sn, ((.8, 100.), (.2, 260.))))
            self.assertLess(abs(f / ew - 1), .05)
            self.assertNotIn("line_profile", c, f"EW {ew}, S/N {sn}")

    def test_a_broad_line_is_flagged_at_low_signal_too(self):
        """Narrow EW 10, broad Halpha of 10 times its light at 1000 km/s, S/N 20: the flux comes out 5 times too high."""
        c, f = self.codes(self.spectrum(10., 20, ((1., 120.),), broad=10.))
        self.assertGreater(f, 40.)
        self.assertIn("line_profile", c)


if __name__ == "__main__":
    unittest.main()

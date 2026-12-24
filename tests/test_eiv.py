"""Offline tests of sncandler.eiv on SYNTHETIC supernovae.  Run: python -m pytest -q tests/test_eiv.py"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.optimize import minimize
from sncandler import eiv, standardize as st


def data(n=400, seed=0, L=None, dmag=0.0, survey=None, trunc=None, keep=None, **kw):
    """SYNTHETIC sample of standardize.synthetic_sample as EIVData."""
    s = st.synthetic_sample(n=n, seed=seed, **kw)
    k = np.ones(n, bool) if keep is None else keep(s)
    L = s["low"] if L is None else L
    return eiv.EIVData(np.column_stack([s["mB"] + dmag, s["x1"], s["c"]])[k], s["cov"][k], None, s["mu"][k], np.zeros(k.sum()), L[k],
                       trunc=trunc, survey=None if survey is None else survey[k])


class Likelihood(unittest.TestCase):
    def test_one_sided_colour_cut(self):
        for lo, hi in ((-np.inf, .13), (-.05, np.inf)):
            D = data(120, 17, trunc=(lo, hi), keep=lambda s: (s["c"] >= lo) & (s["c"] <= hi))
            th = eiv.starts_for(D)[0]
            with np.errstate(invalid="raise"):
                np.testing.assert_allclose(eiv.nll_grad(th, D)[1], eiv.numgrad(th, D), rtol=1e-5, atol=1e-4)
            self.assertTrue(eiv.fit(D)["converged"])

    def test_duplicating_a_measurement_state_preserves_the_density(self):
        D = data(30, 17)
        th = eiv.starts_for(D)[0]
        for lw in (None, np.log([[.3, .7]] * D.n), np.tile([0., -np.inf], (D.n, 1))):
            two = eiv.EIVData(D.y, np.repeat(D.Sig, 2, axis=1), lw, D.mu, D.vpec, D.L)
            self.assertAlmostEqual(eiv.nll_grad(th, two)[0], eiv.nll_grad(th, D)[0], places=10)

    def test_gradient(self):
        r = np.random.default_rng(1)
        sv = np.array(["A", "B", "C"])[r.integers(0, 3, 60)]
        two = data(60, 2)
        two = eiv.EIVData(two.y, np.stack([two.Sig[:, 0], 3 * two.Sig[:, 0]], 1), np.log([[.7, .3]] * 60), two.mu, two.vpec + .001, two.L)
        cut = data(60, 3, trunc=(-.1, .15), survey=sv, keep=lambda s: (s["c"] > -.1) & (s["c"] < .15))
        for D, rho in ((data(60, 2, L=r.normal(3, 2, 60)), True), (two, False), (cut, True), (data(60, 2, survey=sv), False)):
            th = np.r_[-19.2, .12, 2.8, .05, -2.3, -.1, .3, -.1, .02, .01, -2.8, [.3] * rho, [.05, -.04, .3, -.2, .02, -.01] * (len(D.surveys) > 0)]
            g = eiv.nll_grad(th, D, rho)[1]
            self.assertEqual(len(g), len(eiv.param_names(D, rho)))
            np.testing.assert_allclose(g, eiv.numgrad(th, D, rho), rtol=1e-5, atol=1e-4)

    def test_formula_error_is_the_half_unit_contour(self):
        D = data(500, 4, step=.05)
        f = eiv.fit(D)
        e = eiv.wald(f["theta"], D)
        for sign in (-1, 1):
            q = eiv.fit(D, fixed={"gamma": f["params"]["gamma"] + sign * e["gamma"]})
            self.assertAlmostEqual(2 * (q["nll"] - f["nll"]), 1.0, delta=.03)


class Fixed(unittest.TestCase):
    def test_lr_degrees_of_freedom_require_distinct_free_parameters(self):
        d = data(150, 17, step=.05)
        for names, fixed in ((["gamma", "gamma"], None), ("gamma", {"gamma": .1}), ([], None)):
            with self.assertRaisesRegex(ValueError, "distinct free parameters"):
                eiv.lr_test(d, names, fixed=fixed)

    def test_held_parameter_against_brute_force(self):
        D = data(300, 5, step=.08)
        q = eiv.fit(D, fixed={"gamma": 0.0})
        self.assertEqual(q["params"]["gamma"], 0.0)
        k = [i for i in range(11) if i != 3]
        full = lambda p: np.insert(p, 3, 0.0)  # noqa: E731
        b = minimize(lambda p: eiv.nll_grad(full(p), D, want_grad=False), np.array(eiv.fit(D)["theta"])[k], method="BFGS",
                     jac=lambda p: eiv.nll_grad(full(p), D)[1][k])
        self.assertAlmostEqual(q["nll"], b.fun, places=5)
        e = eiv.wald(q["theta"], D, fixed=("gamma",))
        self.assertTrue(np.isnan(e["gamma"]) and np.isfinite([v for n, v in e.items() if n != "gamma"]).all())
        with self.assertRaises(ValueError):
            eiv.fit(D, fixed={"step": 0.0})

    def test_lr_test_separates_brightness_from_width(self):
        """Hosts that differ only in x1 (by 0.8, noise 0.9) must not pass for a step; a real step must."""
        kw = dict(dx=.8, dc=0.0, sig=(.05, .9, .035))
        lr = [eiv.lr_test(data(400, 10 + k, step=0.0, **kw))["lr"] for k in range(6)]
        self.assertLess(np.mean(lr), 3.0)                      # chi-square with one degree of freedom has mean 1
        r = eiv.lr_test(data(600, 10, step=.08, **kw))
        self.assertLess(r["p"], 1e-3)
        self.assertEqual((r["df"], r["reason"], r["held"]["params"]["gamma"]), (1, "", 0.0))

    def test_one_kind_of_host(self):
        n = 300
        base = eiv.fit(data(n, 6, L=np.zeros(n)), fixed=dict(gamma=0.0, delta_x=0.0, delta_c=0.0))
        for L in (np.zeros(n), np.ones(n), np.full(n, .3)):
            D = data(n, 6, L=L)
            f = eiv.fit(D)
            e = eiv.wald(f["theta"], D)
            self.assertTrue(np.isnan([f["params"][k] for k in ("gamma", "delta_x", "delta_c")]).all())
            self.assertEqual(set(f["cannot"]), {"gamma", "delta_x", "delta_c"})
            self.assertAlmostEqual(f["params"]["beta"], base["params"]["beta"], places=5)
            self.assertTrue(0 < e["alpha"] < .03 and 0 < e["beta"] < .3 and np.isnan(e["gamma"]))
            t = eiv.lr_test(D)
            self.assertTrue(np.isnan(t["lr"]) and np.isnan(t["p"]) and "same value" in t["reason"])


class Units(unittest.TestCase):
    def test_zero_point_of_the_magnitudes(self):
        a = eiv.fit(data(400, 7, step=.06))
        for dmag in (4.6, 5.0, -10.635, 19.3):
            b = eiv.fit(data(400, 7, step=.06, dmag=dmag))
            for k in ("alpha", "beta", "gamma", "log_sigma_int"):
                self.assertAlmostEqual(a["params"][k], b["params"][k], places=5)
            self.assertAlmostEqual(b["params"]["M"] - a["params"]["M"], dmag, places=5)
            self.assertEqual(b["at_bound"], [])

    def test_unit_of_the_host_variable(self):
        r = np.random.default_rng(8)
        v = r.normal(500, 150, 400)                             # like a velocity in km/s
        D = data(400, 8, L=v)
        a = eiv.fit(D)
        ea = eiv.wald(a["theta"], D)
        for unit, zero in ((1e3, 0.0), (1e-3, 0.0), (1e9, 0.0), (1.0, -500.0)):
            D = data(400, 8, L=unit * v + zero)
            b = eiv.fit(D)
            self.assertAlmostEqual(a["nll"], b["nll"], places=5)
            self.assertAlmostEqual(b["params"]["gamma"] * unit / ea["gamma"], a["params"]["gamma"] / ea["gamma"], places=3)
            self.assertAlmostEqual(eiv.wald(b["theta"], D)["gamma"] * unit / ea["gamma"], 1.0, places=3)

    def test_one_zero_point_per_survey(self):
        r = np.random.default_rng(9)
        sv = np.array(["A", "B", "C"])[r.integers(0, 3, 500)]
        off = np.where(sv == "B", 10.6, np.where(sv == "C", -.05, 0.0))
        a, b = eiv.fit(data(500, 9, survey=sv)), eiv.fit(data(500, 9, survey=sv, dmag=off))
        self.assertAlmostEqual(a["params"]["gamma"], b["params"]["gamma"], places=5)
        self.assertAlmostEqual(b["params"]["dM_B"] - a["params"]["dM_B"], 10.6, places=4)
        D = data(500, 9, survey=np.where(data(500, 9).L > 0, "A", "B"))          # each survey has one kind of host
        f = eiv.fit(D)
        self.assertTrue(np.isnan([f["params"][k] for k in ("gamma", "delta_x", "delta_c")]).all() and "inside any survey" in f["cannot"]["gamma"])
        e = eiv.wald(f["theta"], D)
        self.assertTrue(0 < e["alpha"] < .03 and 0 < e["beta"] < .3 and np.isnan(e["delta_x"]))

    def test_mean_width_and_colour_of_a_survey_do_not_matter(self):
        """Supernovae of survey B wider by 0.7 and bluer by 0.05: the step, its error and lr stay; B holds more low-mass hosts."""
        a = data(800, 11, sig=(.05, .7, .035), step=0.0)
        sv = np.where(np.random.default_rng(11).random(800) < .2 + .5 * a.L, "B", "A")
        x, c = .7 * (sv == "B"), -.05 * (sv == "B")
        out = []
        for y in (a.y, a.y + np.column_stack([-.15 * x + 3.1 * c, x, c])):
            D = eiv.EIVData(y, a.Sig, None, a.mu, a.vpec, a.L, survey=sv)
            f = eiv.fit(D)
            out.append([f["params"]["gamma"], eiv.wald(f["theta"], D)["gamma"], eiv.lr_test(D)["lr"], f["params"]["delta_x"]])
        np.testing.assert_allclose(out[0], out[1], atol=1e-4)
        self.assertAlmostEqual(f["params"]["dmu_x_B"], .7, delta=.2)


class SmallSurveys(unittest.TestCase):
    def test_restricted_likelihood(self):
        """Several surveys: nll is that of the surveys one by one, plus half ln det of the information on each survey's three means."""
        sv = np.array(["A", "B", "C"])[np.arange(12) % 3]
        D = data(12, 12, survey=sv)
        th = np.r_[-19.2, .12, 2.8, .05, -2.3, -.1, .3, np.log(.9), .02, .01, -2.8, .05, -.04, .3, -.2, .02, -.01]
        A, want = np.array([[-.12, 2.8], [1, 0], [0, 1]]), 0.0
        for k, own in enumerate((np.zeros(3), th[[11, 13, 15]], th[[12, 14, 16]])):
            i = np.flatnonzero(D.sv == k)
            one = eiv.EIVData(D.y[i], D.Sig[i], None, D.mu[i], D.vpec[i], D.L[i])
            q = th[:11].copy()
            q[[0, 5, 8]] += own
            V = A @ np.diag(np.exp(2 * th[[7, 10]])) @ A.T + np.diag([np.exp(2 * th[4]), 0, 0]) + D.Sig[i, 0]
            want += eiv.nll_grad(q, one)[0] + .5 * np.linalg.slogdet(np.linalg.inv(V).sum(0))[1]
        self.assertAlmostEqual(eiv.nll_grad(th, D)[0], want, places=9)

    def test_many_small_surveys(self):
        """80 surveys of 5: with their means maximised over instead, sigma_int came out as .05 for .10, alpha as .176 for .15."""
        out = []
        for k in range(5):
            d, r, g = st.synthetic_sample(400, step=.05, sigma_int=.1, seed=40 + k, sig=(.05, .6, .035)), np.random.default_rng(k), np.arange(400) % 80
            x, c = r.normal(0, .3, 80)[g], r.normal(0, .02, 80)[g]
            f = st.fit_tripp(d["mB"] - .15 * x + 3.1 * c + r.normal(0, .05, 80)[g], d["x1"] + x, d["c"] + c, d["cov"], d["mu"], d["low"], groups=g)
            out.append([f["sigma_int"], f["alpha"], f["step"], f["err_alpha"], f["err_step"]])
        s, a, t, ea, et = np.mean(out, 0)
        self.assertLess(abs(s - .1), .02)
        self.assertLess(abs(a - .15), 2 * ea / 5 ** .5)
        self.assertLess(abs(t - .05), 3 * et / 5 ** .5)

    def test_small_surveys_and_a_narrow_colour_window(self):
        """The window leaves the mean colours of small surveys open; that must not spoil the fit."""
        d, g = st.synthetic_sample(1600, step=.05, seed=50, sig=(.05, .6, .035)), np.arange(1600) % 40
        k = np.abs(d["c"] - .03) < .07
        f = st.fit_tripp(*(d[a][k] for a in ("mB", "x1", "c", "cov", "mu", "low")), groups=g[k], c_window=(-.04, .10))
        self.assertTrue(f["converged"] and f["reason"] == "" and abs(f["step"] - .05) < 3 * f["err_step"])


class Refused(unittest.TestCase):
    def test_symmetric_finite_covariance_required(self):
        D = data(20, 17)
        eiv.check_covariance(D.Sig[0, 0])
        C = D.Sig.copy()
        C[3, 0, 0, 2] = 0.0                      # one missing mirror term changes beta by about 0.16
        with self.assertRaisesRegex(ValueError, "symmetric.*rows 3"):
            eiv.check_covariance(C)
        for cov in (np.ma.masked_where(C != D.Sig, D.Sig), np.where(C != D.Sig, np.nan, D.Sig)):
            with self.assertRaisesRegex(ValueError, "rows 3"):
                eiv.check_covariance(cov)

    def test_bad_rows_cannot_enter_by_the_low_level_interface(self):
        D = data(20, 17)
        y = np.ma.masked_array(D.y, mask=False)
        y[7, 0] = np.ma.masked
        lw = np.zeros((D.n, 1))
        lw[7] = -np.inf
        for field, value in (("y", y), ("vpec", -1. * (np.arange(20) == 7)), ("logw", lw)):
            with self.assertRaisesRegex(ValueError, "rows 7"):
                eiv.EIVData(**{**dict(y=D.y, Sig=D.Sig, logw=None, mu=D.mu, vpec=D.vpec, L=D.L), field: value})
        with self.assertRaisesRegex(ValueError, "shape"):
            eiv.EIVData(D.y, D.Sig, None, D.mu[:, None], D.vpec, D.L)
        with self.assertRaisesRegex(ValueError, "window"):
            data(20, 17, trunc=(np.nan, np.inf))
        with self.assertRaisesRegex(ValueError, "rows 7"):
            D.with_host(np.ma.masked_where(np.arange(20) == 7, D.L))

    def test_rows_are_named(self):
        d = data(50, 0)
        a = lambda **k: eiv.EIVData(**dict(dict(y=d.y, Sig=d.Sig, logw=None, mu=d.mu, vpec=d.vpec, L=d.L), **k))  # noqa: E731
        y = d.y.copy()
        y[[3, 17], 2] = np.nan
        with self.assertRaisesRegex(ValueError, r"2 of 50 rows have nan .*rows 3, 17"):
            a(y=y)
        neg, odd = d.Sig[:, 0].copy(), d.Sig[:, 0].copy()
        neg[5, 2, 2] *= -1
        s = np.sqrt(np.diag(odd[7]))
        odd[7] = np.outer(s, s) * [[1, .9, .9], [.9, 1, -.9], [.9, -.9, 1]]         # every pair below 1, together impossible
        for C, text in ((neg, "negative variance .rows 5"), (odd, "not positive definite .*rows 7")):
            with self.assertRaisesRegex(ValueError, text):
                a(Sig=C)
        with self.assertRaisesRegex(ValueError, "outside the window"):
            a(trunc=(-.05, .05))


if __name__ == "__main__":
    unittest.main()

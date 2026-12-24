"""Offline tests of sncandler.standardize on SYNTHETIC samples.  Run: python -m pytest -q tests/test_standardize.py"""
import sys, unittest, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sncandler import standardize as S


def sample(n=500, **kw):
    d = S.synthetic_sample(n, **kw)
    return dict(mB=d["mB"], x1=d["x1"], c=d["c"], cov=d["cov"], mu=d["mu"], p_low=d["low"])


def rows(d, k):
    return {a: v[k] for a, v in d.items()}


class LeastSquares(unittest.TestCase):
    def test_one_kind_of_host_has_no_step(self):
        r = np.random.default_rng(0)
        g, x = np.repeat(["A", "B", "C"], 200), r.integers(0, 2, 600).astype(float)
        x[g == "B"], x[g == "C"] = 0, 1
        y = .06 * x + np.where(g == "C", .08, 0) + r.normal(0, .12, 600)
        for zero in (0.0, -19.3):                          # raw magnitudes gave a "step" of -9.6 +- 0.004
            t = S.by_group(y + zero, x, g, n_boot=50).set_index("group")
            self.assertTrue(np.isfinite(t.value["A"]) and np.isnan(t.loc[["B", "C"], ["value", "se"]].to_numpy()).all())
            self.assertIn("one kind of host", t.reason["B"])
            self.assertEqual((t.hosts_1["C"], t.hosts_0["C"], t.reason["A"]), (200, 0, ""))
        k = g != "A"
        t = S.leave_one_out(y[k], x[k], g[k], n_boot=20)          # B and C together: x is the difference of the two levels
        self.assertTrue(np.isnan(t.value).all())
        e = S.effect(y, 2.0 * (g == "A") - 3.0, S.design(g), n_boot=10)          # any combination of the nuisance columns
        self.assertTrue(np.isnan(e["value"]) and np.isnan(e["se"]))

    def test_effect_is_least_squares_and_counts_lost_draws(self):
        r = np.random.default_rng(1)
        x, X = r.random(80), np.column_stack([np.ones(80), r.normal(size=80)])
        y = .1 * x + r.normal(0, .1, 80)
        e = S.effect(y, x, X, n_boot=20)
        w = S.bootstrap_weights(np.arange(80), 20, 0)
        np.testing.assert_allclose(e["draws"], [S.ols(np.column_stack([x, X]), y, q)[0] for q in w], rtol=1e-8)
        self.assertAlmostEqual(e["value"], S.ols(np.column_stack([x, X]), y)[0], places=12)
        few = np.r_[1.0, 1.0, np.zeros(78)]                # two low-mass hosts: about 13 % of the draws hold none
        e = S.effect(y, few, np.ones((80, 1)), n_boot=200)
        self.assertEqual(e["n_lost"], int(np.isnan(e["draws"]).sum()))
        self.assertTrue(10 < e["n_lost"] < 50 and "one kind of host" in e["reason"] and e["se"] > .02)

    def test_error_carried_by_few_hosts(self):
        """With 1 or 2 low-mass hosts the bootstrap gave 0.01 and 0.05 for true errors of 0.12 and 0.09."""
        r = np.random.default_rng(4)
        for m in (1, 2, 30):
            x = np.r_[np.ones(m), np.zeros(100 - m)]
            e = [S.effect(r.normal(0, .12, 100), x, np.ones((100, 1)), n_boot=60) for _ in range(60)]
            v, q = np.array([k["value"] for k in e]), np.array([k["se"] for k in e])
            self.assertAlmostEqual(np.median(q) / (1.1 * .12 * np.sqrt(1 / m + 1 / (100 - m))), 1.0, delta=.12)
            self.assertGreater(np.mean(abs(v) < 1.96 * q), .88)
        one = S.effect(r.normal(size=60), r.random(60), np.ones((60, 1)), ["the same host"] * 60, n_boot=10)
        self.assertGreater(one["se"], .2)                    # it was 0

    def test_supernova_without_host_id_is_its_own_host(self):
        r = np.random.default_rng(2)
        x, y = r.integers(0, 2, 600).astype(float), r.normal(0, .12, 600)
        ref = S.effect(y, x, np.ones((600, 1)), np.arange(600), n_boot=200)["se"]
        for none in (np.nan, None, "", "-"):
            h = np.arange(600).astype(object)
            h[r.random(600) < .6] = none
            with self.assertWarnsRegex(UserWarning, "no host id"):
                e = S.effect(y, x, np.ones((600, 1)), h, n_boot=200)
            self.assertAlmostEqual(e["se"] / ref, 1.0, delta=.15)          # one host called 'nan' gave a factor 1.5
        with self.assertRaises(ValueError):
            S.effect(y, x, np.ones((600, 1)), np.arange(100), n_boot=5)

    def test_measured_width_warns(self):
        r = np.random.default_rng(3)
        x, w, g = r.integers(0, 2, 90), r.normal(size=90), np.repeat(["A", "B"], 45)
        for call in (lambda **k: S.by_group(w, x, g, width=w, n_boot=3, **k), lambda **k: S.leave_one_out(w, x, g, width=w, n_boot=3, **k),
                     lambda **k: S.design(g, width=w, **k)):
            with self.assertWarnsRegex(UserWarning, "false step"):
                call()
            with self.assertWarnsRegex(UserWarning, "of its variance is noise"):
                call(width_err=.6)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                call(width_err=0)

    def test_binned_holds_the_last_edge(self):
        x = np.linspace(0, 1, 41)
        t = S.binned(x, x, [0, .25, .5, .75, 1], n_boot=5)
        self.assertEqual(list(t.n), list(np.histogram(x, [0, .25, .5, .75, 1])[0]))


class Tripp(unittest.TestCase):
    def test_no_step_without_two_kinds_of_host(self):
        d = sample(400, step=.06, seed=3)
        k = d["p_low"] == 0
        for low in (0.0, 1.0, .3, None):
            q = dict(rows(d, k), p_low=None if low is None else np.full(k.sum(), low))
            f = S.fit_tripp(**q)
            e = S.bootstrap_tripp(f, np.arange(k.sum()), 12)
            self.assertTrue(np.isnan(f["err_step"]) and np.isnan(e["step"]))
            self.assertTrue(0 < f["err_alpha"] < .03 and 0 < f["err_beta"] < .4 and e["beta"] >= f["err_beta"])
            if low is None:
                self.assertEqual((f["step"], f["reason"]), (0.0, ""))
            else:
                self.assertTrue(np.isnan(f["step"]) and "same value" in f["reason"])

    def test_returned_covariance_and_differences(self):
        d = sample(600, step=.05, seed=4)
        f = S.fit_tripp(**d)
        for a in ("alpha", "beta", "step", "delta_x", "delta_c"):
            self.assertAlmostEqual(f["err_" + a], f["cov"].loc[a, a] ** .5, places=12)
        h = d["p_low"] == 1
        self.assertAlmostEqual(f["delta_x"], d["x1"][h].mean() - d["x1"][~h].mean(), delta=.03)
        self.assertEqual((f["n_low"], f["n_low"] + f["n_high"], f["converged"]), (h.sum(), 600, True))
        # the width part of the raw difference, with its error from the covariance: against the scatter over samples
        parts, err = [], []
        for s in range(30):
            g = S.fit_tripp(**sample(400, step=.05, seed=100 + s))
            j = np.array([-g["delta_x"], 1.0, -g["alpha"]])
            parts.append(-g["alpha"] * g["delta_x"] + g["step"])
            err.append(np.sqrt(j @ g["cov"].loc[["alpha", "step", "delta_x"], ["alpha", "step", "delta_x"]].to_numpy() @ j))
        self.assertAlmostEqual(np.std(parts) / np.mean(err), 1.0, delta=.35)

    def test_masked_and_missing_values_are_refused(self):
        d = sample(200, seed=5)
        hidden = np.ma.masked_array(np.where(np.arange(200) < 10, 99.0, d["c"]), mask=np.arange(200) < 10)
        with self.assertRaisesRegex(ValueError, "10 of 200 rows have nan or masked values in c"):
            S.fit_tripp(**dict(d, c=hidden))
        with self.assertRaisesRegex(ValueError, "in x1"):
            S.fit_tripp(**dict(d, x1=pd.Series(d["x1"]).where(np.arange(200) != 7)))
        with self.assertRaisesRegex(ValueError, "shape"):
            S.fit_tripp(**dict(d, cov=d["cov"][:100]))
        with self.assertRaisesRegex(ValueError, "rows .* outside the window"):
            S.fit_tripp(**d, c_window=(-.1, .1))

    def test_a_fit_at_a_bound_is_no_answer(self):
        d = sample(200, seed=6)
        d["mB"] = d["mB"] - 3 * d["x1"]                       # alpha outside its bounds
        with self.assertWarnsRegex(UserWarning, "alpha.* stopped at a bound"):
            f = S.fit_tripp(**d)
        self.assertTrue(np.isnan([f["alpha"], f["beta"], f["step"], f["err_step"]]).all() and "alpha" in f["at_bound"])
        self.assertTrue(np.isnan(S.bootstrap_tripp(f, np.arange(200), 5)["step"]))

    def test_offset_between_surveys(self):
        """20 % and 60 % low-mass hosts, 0.10 mag between the surveys: the offset must not become a step."""
        a, b = sample(1500, step=.05, seed=7), sample(1500, step=.05, seed=8)
        r = np.random.default_rng(0)
        a, b = rows(a, (a["p_low"] == 0) | (r.random(1500) < .3)), rows(b, (b["p_low"] == 1) | (r.random(1500) < .5))
        b["mB"] = b["mB"] + .10
        d, g = {k: np.concatenate([a[k], b[k]]) for k in a}, np.repeat(["A", "B"], [len(a["mB"]), len(b["mB"])])
        with_, without = S.fit_tripp(**d, groups=g), S.fit_tripp(**d)
        self.assertGreater(without["step"], .05 + 3 * without["err_step"])
        self.assertLess(abs(with_["step"] - .05), 3 * with_["err_step"])
        self.assertAlmostEqual(with_["zero_points"]["B"] - with_["zero_points"]["A"], .10, delta=.025)
        self.assertEqual(list(with_["cov"].columns[-4:]), ["log_sigma_c", "dM_B", "dmu_x_B", "dmu_c_B"])
        self.assertTrue(np.isfinite(with_["cov"].to_numpy()).all() and (np.linalg.eigvalsh(with_["cov"]) > 0).all())
        t = S.tripp_leave_one_out(**d, groups=g, n_boot=6).set_index("left_out")
        self.assertEqual(list(t.index), ["(none)", "A", "B"])
        self.assertAlmostEqual(t.value["(none)"], with_["step"], places=5)
        self.assertAlmostEqual(t.value["A"], S.fit_tripp(**b)["step"], places=5)

    def test_surveys_with_other_mean_width_and_colour(self):
        """One mean x1 and c for both surveys gave a step of 0.015 where there is none; one survey holds more low-mass hosts."""
        v, e = [], []
        for k in range(8):
            a, r = sample(1400, step=0.0, dx=.8, dc=0.0, sig=(.05, .9, .035), seed=20 + k), np.random.default_rng(k)
            b = r.random(1400) < np.where(a["p_low"] == 1, .73, .3)
            a["x1"], a["c"], a["mB"] = a["x1"] + .6 * b, a["c"] - .04 * b, a["mB"] - (.15 * .6 + 3.1 * .04) * b
            f = S.fit_tripp(**a, groups=b)
            v.append(f["step"]), e.append(f["err_step"])
        self.assertLess(abs(np.mean(v)), 3 * np.mean(e) / 8 ** .5)

    def test_step_does_not_depend_on_the_noise_of_the_survey(self):
        """Step 0 in a shallow and in a deep survey (x1 errors 0.2 and 0.9): least squares finds -0.06 in the deep one."""
        a, b = (sample(1500, step=0.0, dx=.8, dc=0.0, sig=(.05, s, .035), seed=9) for s in (.2, .9))
        d, g = {k: np.concatenate([a[k], b[k]]) for k in a}, np.repeat(["near", "deep"], 1500)
        t = S.tripp_by_group(**d, groups=g, n_boot=6).set_index("group")
        self.assertTrue((abs(t.value) < 3 * t.se).all() and (t.reason == "").all())
        y = d["mB"] - d["mu"] - 3.1 * d["c"]
        ls = S.by_group(y, d["p_low"], g, width=d["x1"], width_err=0, n_boot=20).set_index("group")
        self.assertLess(ls.value["deep"], -3 * ls.se["deep"])
        few = S.tripp_by_group(**d, groups=np.where(np.arange(3000) < 5, "tiny", np.where(d["p_low"] == 1, "low only", "mixed")), n_boot=3)
        few = few.set_index("group")
        with warnings.catch_warnings():                 # what goes wrong in one survey stands in its line, not on the screen
            warnings.simplefilter("error")
            q = sample(60, seed=11)
            q["p_low"] = np.r_[1.0, 1.0, np.zeros(58)]
            t = S.tripp_by_group(**q, groups=np.zeros(60), n_boot=25)
        self.assertTrue(t.n_lost[0] > 1 and "few hosts" in t.reason[0] and np.isfinite(t.value[0]))
        self.assertTrue(np.isnan(few.value["tiny"]) and "fewer than" in few.reason["tiny"])
        self.assertTrue(np.isnan(few.value["low only"]) and np.isfinite(few.alpha["low only"]))

    def test_bootstrap_needs_one_id_per_row(self):
        f = S.fit_tripp(**sample(200, seed=10))
        with self.assertRaises(ValueError):
            S.bootstrap_tripp(f, np.arange(100), 5)
        h = np.arange(200).astype(object)
        h[20:] = np.nan
        with self.assertWarnsRegex(UserWarning, "180 of 200 rows have no host id"):
            e = S.bootstrap_tripp(f, h, 40)
        self.assertLess(e["step"], 1.6 * f["err_step"])           # one large host gave twice the error
        self.assertEqual((e["n_draws"], e["n_lost"]), (40, 0))


if __name__ == "__main__":
    unittest.main()

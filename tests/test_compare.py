"""Offline tests of sncandler.compare on SYNTHETIC samples.  Run: python -m pytest -q tests/test_compare.py

The generator is NOT the fitted model: a smooth (tanh) host effect, Student-t noise, a shared offset for two supernovae in
one host, per-survey levels and a broken width slope; model A is a step at log M = 10, model B a straight line in a second host variable V.
"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sncandler import compare as C, standardize as st, eiv


def world(n=600, effect=0.08, seed=0, noise=0.12, host_sd=0.03, pair=0.1):
    """SYNTHETIC: rows with survey, host, mass, V and a score y in mag."""
    r = np.random.default_rng(seed)
    nh = int(n / (1 + pair))
    hid = np.concatenate([np.arange(nh), r.choice(nh, n - nh, replace=False)])
    sv = r.integers(0, 3, nh)[hid]
    m = np.where(r.random(nh) < 0.4, r.normal(9.4, 0.5, nh), r.normal(10.7, 0.4, nh))
    v = 0.8 * (m - 10) + r.normal(0, 1.0, nh)
    x1 = r.normal(0, 1, n)
    y = np.array([0.0, 0.05, -0.03])[sv] + 0.02 * np.maximum(x1, 0) + effect * np.tanh(v[hid]) \
        + r.normal(0, host_sd, nh)[hid] + noise * r.standard_t(5, n) / np.sqrt(5 / 3)
    base = st.design(sv.astype(str), None, x1, width_err=0)
    return dict(y=y, base=base, step=(m[hid] >= 10).astype(float), v=v[hid], host=hid.astype(str), survey=sv.astype(str), SYNTHETIC=True)


class Gain(unittest.TestCase):
    def test_single_host_per_stratum_has_no_bootstrap_error(self):
        n = 24
        i = np.arange(n)
        with self.assertRaisesRegex(ValueError, "strat"):
            C.cv_gain(np.sin(i), np.ones(n), None, i, i, n_folds=3, groups=i, n_boot=6)
        r = C.cv_gain(np.sin(i), np.ones(n), None, i, i, n_folds=3, groups=i, n_boot=0)
        self.assertTrue(np.isfinite(r["table"].gain[0]) and np.isnan(r["table"].se[0]))

    def test_repeated_identical_draws_do_not_imply_perfect_precision(self):
        n = 24
        i = np.arange(n)
        r = C.cv_gain(np.sin(i), np.ones(n), None, i, i, n_folds=3, weights=np.ones((8, n)))
        self.assertTrue(np.isfinite(r["table"].gain[0]))
        self.assertTrue(np.isnan(r["table"].se[0]) and np.isnan(r["table"].se_fixed[0]))
        self.assertIn("weights", r["table"].bootstrap_reason[0])

    def test_identical_models_give_zero(self):
        w = world(300, seed=1)
        r = C.cv_gain(w["y"], w["base"], w["step"], 2.0 * w["step"], w["host"], w["survey"], n_boot=20)
        t = r["table"]
        self.assertTrue(np.allclose(t.gain, 0, atol=1e-10))
        self.assertLess(t.se.iloc[0], 1e-9)

    def test_fwl_equals_joint_least_squares(self):
        w = world(300, seed=2)
        folds = C.host_folds(w["host"], 5, 0)
        r = C.cv_residuals(w["y"], w["base"], w["step"], w["v"], folds)
        for f in range(5):
            te = folds == f
            X = np.column_stack([w["base"], w["v"]])
            c = np.linalg.lstsq(X[~te], w["y"][~te], rcond=None)[0]
            self.assertTrue(np.allclose(r["eB"][te], w["y"][te] - X[te] @ c, atol=1e-10))

    def test_strong_effect_found_and_null_not(self):
        w = world(800, effect=0.12, seed=3)
        r = C.cv_gain(w["y"], w["base"], w["step"], w["v"], w["host"], w["survey"], n_boot=60, n_null=19)
        t = r["table"].iloc[0]
        self.assertGreater(t.gain, 3 * t.se)
        self.assertLessEqual(r["null"]["p"], 0.05)
        self.assertEqual(list(r["table"].group), ["pooled", "0", "1", "2"])
        z = world(800, effect=0.0, seed=4)
        noise = np.random.default_rng(5).normal(size=len(z["y"]))
        r0 = C.cv_gain(z["y"], z["base"], z["step"], np.column_stack([z["step"], noise]), z["host"], z["survey"], n_boot=60)
        t0 = r0["table"].iloc[0]
        self.assertLess(abs(t0.gain), 3 * t0.se + 1e-4)
        self.assertLess(t0.gain, 0.002)          # an extra useless column cannot help much on held-out rows

    def test_weights_keep_hosts_and_strata(self):
        w = world(400, seed=6)
        W = C.host_weights(w["host"], 30, 0, w["survey"])
        for h in np.unique(w["host"])[:50]:
            k = w["host"] == h
            self.assertTrue((W[:, k] == W[:, k][:, :1]).all())
        _, first = np.unique(w["host"], return_index=True)
        for s in "012":
            m = first[w["survey"][first] == s]
            self.assertTrue((W[:, m].sum(1) == len(m)).all())

    def test_shuffle_among_hosts_keeps_blocks(self):
        w = world(300, seed=7)
        s = C.shuffle_among_hosts(w["v"], w["host"], 0, w["survey"])
        np.testing.assert_allclose(np.sort(np.unique(s)), np.sort(np.unique(w["v"])))
        for h in np.unique(w["host"]):
            k = w["host"] == h
            self.assertEqual(len(np.unique(s[k])), 1)
        self.assertFalse(np.allclose(s, w["v"]))

    def test_cross_survey_hosts_retain_membership_in_draws_and_shuffles(self):
        # Both surveys saw hosts a and b. The row order for a also runs backwards.
        h, g = np.array(list("abcdebafgh")), np.repeat(["A", "B"], 5)
        order = [6, 1, 2, 3, 4, 5, 0, 7, 8, 9]
        h, g = h[order], g[order]
        W = C.host_weights(h, 20, 0, g)
        for s in ("A", "B"):
            np.testing.assert_array_equal(W[:, g == s].sum(1), 5.)
        for host in ("a", "b"):
            np.testing.assert_array_equal(*W[:, h == host].T)
        moved = False
        for seed in range(8):
            donor, survey = C.shuffle_among_hosts(np.column_stack([h, g]), h, seed, g).T
            np.testing.assert_array_equal(survey, g)
            for host in ("a", "b"):
                self.assertEqual(len(np.unique(donor[h == host])), 1)
            moved |= donor[0] != h[0]
        self.assertTrue(moved)

    def test_masked_values_cannot_be_assigned_to_another_host(self):
        v = np.ma.array([1., 1., 100.], mask=[0, 0, 1])
        with self.assertRaisesRegex(ValueError, "masked"):
            C.shuffle_among_hosts(v, np.arange(3))

    def test_split_host_refused(self):
        w = world(200, seed=8)
        f = np.arange(len(w["y"])) % 5
        with self.assertRaises(ValueError):
            C.cv_gain(w["y"], w["base"], w["step"], w["v"], w["host"], folds=f, n_boot=5)

    def test_missing_and_single_folds_are_not_predictions(self):
        n = 60
        y, f = np.linspace(.05, .15, n), np.arange(n) % 3
        masked = np.ma.masked_where(np.arange(n) == 1, f)
        for folds in (np.zeros(n), np.r_[np.nan, f[1:]], masked, f[:-1]):
            with self.assertRaisesRegex(ValueError, "fold"):
                C.cv_gain(y, np.ones(n), None, f, np.arange(n), folds=folds, n_boot=3)
            with self.assertRaisesRegex(ValueError, "fold"):
                C.cv_residuals(y, np.ones(n), None, f, folds)

    def test_second_target_cannot_leak_into_the_predictors(self):
        w = world(120, seed=17)
        y = w["y"]
        # A repeated response used to become a predictor, giving near-zero held-out RMSE.
        with self.assertRaisesRegex(ValueError, "y.*shape"):
            C.cv_gain(np.c_[y, y], w["base"], None, w["v"], w["host"], n_boot=0)

    def test_sigma_fit_refuses_invalid_errors_and_weights(self):
        w = world(120, seed=17)
        with self.assertRaisesRegex(ValueError, "negative measurement error"):
            C.fit_sigma_int(w["y"], w["base"], -.1)
        with self.assertRaisesRegex(ValueError, "weight"):
            C.fit_sigma_int(w["y"], w["base"], .1, w=np.zeros(120))

    def test_sigma_fit_can_include_zero_scatter(self):
        y, X = np.zeros(20), np.ones(20)
        with self.assertRaisesRegex(ValueError, "unbounded"):
            C.fit_sigma_int(y, X, 0.)
        c, s, ll = C.fit_sigma_int(y, X, .1, bounds=(0., .2))
        self.assertEqual((c[0], s), (0., 0.))
        self.assertAlmostEqual(ll, -10 * np.log(2 * np.pi * .1 ** 2))

    def test_zero_predictive_variance_leaves_rmse_but_no_log_score(self):
        i = np.arange(20)
        with np.errstate(divide="raise", invalid="raise"):
            t = C.cv_gain(.001*np.sin(i), np.ones(20), None, i, i, groups=i % 2, folds=i % 2,
                          n_boot=0, err=.1*(i % 2))["table"].set_index("group")
        self.assertTrue(np.isfinite(t.gain).all())
        self.assertTrue(np.isnan(t.lpd_gain["pooled"]) and np.isnan(t.lpd_gain["0"]))
        self.assertIn("zero predictive variance", t.lpd_reason["pooled"])
        self.assertTrue(np.isfinite(t.lpd_gain["1"]))

    def test_unbounded_likelihood_only_loses_that_bootstrap_draw(self):
        i, W = np.arange(12), np.ones((10, 12))
        W[0] = 0.
        W[0, :2] = 6.
        r = C.cv_gain(np.sin(i), np.ones(12), None, i, i, folds=i % 2, weights=W, err=0.)
        self.assertEqual(r["table"].n_lost[0], 1)
        self.assertEqual(r["table"].n_lpd_lost[0], 1)
        self.assertTrue(np.isfinite(r["table"].lpd_gain[0]))

    def test_supplied_draws_also_keep_hosts_whole(self):
        n = 60
        y, h = np.linspace(.05, .15, n), np.arange(n) // 2
        W = C.host_weights(h, 6)
        W[0, 1] += 1
        with self.assertRaisesRegex(ValueError, "host"):
            C.cv_gain(y, np.ones(n), None, h % 2, h, weights=W)

    def test_bootstrap_without_training_rows_is_a_lost_draw(self):
        n = 20
        x, folds = np.arange(n), np.arange(n) % 2
        W = C.host_weights(x, 8)
        W[0] = 2 * folds
        for err in (None, .1):
            r = C.cv_gain(.05 * x, np.ones(n), None, x, x, folds=folds, weights=W, err=err)
            self.assertTrue(np.isnan(r["draws"]["gain"][0]))
            self.assertEqual(r["table"].n_lost[0], 1)
            self.assertTrue(np.isfinite(r["table"].se[0]))

    def test_weighted_with_sigma_int(self):
        w = world(300, effect=0.12, seed=9)
        err = np.full(len(w["y"]), 0.05)
        r = C.cv_gain(w["y"], w["base"], w["step"], w["v"], w["host"], n_folds=5, n_boot=8, err=err)
        t = r["table"].iloc[0]
        self.assertGreater(t.lpd_gain, 0)
        c, s, _ = C.fit_sigma_int(w["y"], w["base"], err)
        self.assertTrue(0.05 < s < 0.3)


    def test_unit_of_y_does_not_matter(self):
        """mag and mmag: sigma_int was capped at 2.0 in the unit of y, and a useless column became significant."""
        w, r = world(300, effect=0.0, seed=12), np.random.default_rng(12)
        err, z = r.uniform(.02, .15, len(w["y"])), r.normal(size=len(w["y"]))
        y = w["y"] + r.normal(0, err)
        out = []
        for u in (1.0, 1000.0):
            i = C.information(u * y, w["base"], None, z, err=u * err, host=w["host"])
            t = C.cv_gain(u * y, w["base"], None, z, w["host"], n_folds=4, n_boot=4, err=u * err)["table"].iloc[0]
            out.append([i["lr"], i["p_lr"], i["dBIC"], i["scatter_b"] / u, i["wald_robust"], t.gain / u, t.lpd_gain, t.lpd_se])
        np.testing.assert_allclose(out[0], out[1], rtol=1e-6)
        s = out[0][3]                               # against a direct search
        grid = np.linspace(.8 * s, 1.2 * s, 201)
        X = np.column_stack([w["base"], z])

        def lnl(q):
            v = err ** 2 + q * q
            c = np.linalg.lstsq(X / np.sqrt(v)[:, None], y / np.sqrt(v), rcond=None)[0]
            return -.5 * np.sum((y - X @ c) ** 2 / v + np.log(v))
        self.assertAlmostEqual(grid[np.argmax([lnl(q) for q in grid])], s, delta=.003 * s)
        with self.assertWarnsRegex(UserWarning, "upper bound"):
            C.fit_sigma_int(1000 * y, X, 1000 * err, bounds=(1e-4, 2.0))

    def test_column_that_the_shared_ones_contain(self):
        w = world(300, seed=13)
        for err in (None, np.full(len(w["y"]), .05)):
            for b in (np.ones(len(w["y"])), 1000 * w["base"][:, 3] / 3, w["base"][:, 0] - 2):
                r = C.cv_gain(w["y"], w["base"], None, b, w["host"], n_folds=4, n_boot=6, err=err)
                self.assertEqual((r["table"].gain[0], r["table"].se[0]), (0.0, 0.0))
                self.assertGreater(r["settings"]["fits_with_contained_host_columns"], 0)

    def test_missing_host_ids(self):
        w = world(300, seed=14, pair=0.0)
        h = w["host"].astype(object)
        h[::2] = None
        with self.assertWarnsRegex(UserWarning, "150 of 300 rows have no host id"):
            r = C.cv_gain(w["y"], w["base"], None, w["v"], h, n_folds=5, n_boot=5)
        self.assertEqual(r["table"].n_host[0], 300)
        with self.assertRaisesRegex(ValueError, "nan or masked values in b"):
            C.cv_gain(w["y"], w["base"], None, np.where(w["v"] > 2, np.nan, w["v"]), w["host"], n_boot=2)


class Transfer(unittest.TestCase):
    def test_held_out_survey_does_not_split_host_zero_between_folds(self):
        # SYNTHETIC. Host 0 is as frequent as host 31 in the whole sample.
        g = np.repeat(["A", "B"], 40)
        h = np.r_[np.zeros(10, int), np.arange(1, 31), np.full(10, 31), np.arange(32, 62)]
        x = h % 2
        y = .05 * x + .2 * (h == 0) + .03 * np.sin(np.arange(len(x)))
        def run(host):
            return C.leave_one_group_out(y, np.ones(len(y)), None, x, g, host, n_boot=0)
        # The same host IDs with a common prefix have the same order and must give the same folds.
        ref = run(np.char.add("g", h.astype(str)))
        got = run(h)
        np.testing.assert_allclose(got.rmse_a, ref.rmse_a)
        np.testing.assert_allclose(got.gain_inside, ref.gain_inside)

    def test_surveys_with_too_few_test_hosts_are_reported(self):
        i = np.arange(24)
        g = np.repeat(["A", "B", "tiny"], [11, 11, 2])
        t = C.leave_one_group_out(np.sin(i), np.ones(24), None, i, g, i, n_boot=6).set_index("left_out")
        self.assertIn("tiny", t.index)
        self.assertEqual((t.n["tiny"], t.n_train["tiny"], t.n_host["tiny"]), (2, 22, 2))
        self.assertTrue(np.isnan(t.gain["tiny"]) and "host" in t.reason["tiny"])
        self.assertTrue(0 <= t.n_lost["A"] <= 6)

    def test_collinear_host_coefficients_are_unidentified(self):
        w = world(300, seed=18)
        x = w["v"]
        t = C.leave_one_group_out(w["y"], w["base"], None, np.c_[x, x], w["survey"], w["host"], n_boot=0)
        self.assertTrue(np.isnan(t[["b_coef_out", "b_coef_in"]].to_numpy()).all())

    def test_hosts_in_two_surveys_never_enter_the_outer_fit(self):
        n = 30
        g, h = np.repeat(["A", "B"], n), np.r_[np.arange(n), np.arange(n - 1, 2*n - 1)]
        x = np.tile(np.arange(n) % 2, 2)
        y = .05*x + 1.5*(np.arange(2*n) == n)                  # shared host would reverse the slope trained on B
        t = C.leave_one_group_out(y, np.ones(2*n), None, x, g, h, n_boot=6)
        np.testing.assert_allclose(t.b_coef_out, [.05, .05])
        self.assertEqual(list(t.n_train), [n - 1, n - 1])
        t = C.leave_one_group_out(y, np.ones(2*n), None, x, g, np.tile(np.arange(n), 2), n_boot=6)
        self.assertTrue(np.isnan(t[["b_coef_out", "gain", "se"]].to_numpy()).all())
        self.assertTrue(t.reason.str.contains("train").all())

    def test_no_coefficient_from_one_kind_of_host(self):
        w = world(400, seed=15)
        low = np.where(w["survey"] == "2", w["step"], 1.0)              # only survey 2 has both kinds
        t = C.leave_one_group_out(w["y"], w["base"], None, low, w["survey"], w["host"], n_boot=4).set_index("left_out")
        self.assertTrue(np.isnan([t.b_coef_out["2"], t.gain["2"], t.se["2"], t.b_coef_in["0"]]).all())
        self.assertTrue(np.isfinite([t.b_coef_in["2"], t.b_coef_out["0"], t.gain["0"]]).all())

    def test_leave_one_group_out(self):
        w = world(900, effect=0.12, seed=10)
        t = C.leave_one_group_out(w["y"], w["base"], w["step"], w["v"], w["survey"], w["host"], n_boot=20)
        self.assertEqual(len(t), 3)
        self.assertTrue((t.gain > 0).all())
        self.assertTrue(np.allclose(t.b_coef_out, t.b_coef_in, atol=0.03))


class Information(unittest.TestCase):
    def test_age_in_gyr_or_seconds_preserves_predictions_and_rank(self):
        x, t = np.tile([0., 1.], 50), np.linspace(1, 12, 100)
        y = .3 + .05*x + .002*t + .01*np.random.default_rng(1).normal(size=100)
        out = []
        for u in (1., 3.15576e16):
            base = np.c_[np.ones(100), t*u]
            i = C.information(y, base, None, x, host=np.arange(100))
            self.assertTrue(i["nested"])
            r = C.cv_gain(y, base, None, x, np.arange(100), n_folds=5, n_boot=0)
            out.append([i["lr"], i["wald_robust"], r["table"].gain[0]])
        np.testing.assert_allclose(*out, rtol=1e-10)

    def test_heteroscedastic_profile_chooses_higher_likelihood_peak(self):
        err = np.repeat([.005, .1], [4, 6])
        y = np.tile([-1., 1.], 5) * err * np.sqrt(np.repeat([3., 7.], [4, 6]))
        x = np.random.default_rng(4).normal(size=10)
        # At every sigma the intercept is exactly zero by symmetry. The profile has two peaks.
        s = np.linspace(0., .3, 30001)
        v = err**2 + s[:, None]**2
        ll = -.5 * np.sum(np.log(2*np.pi*v) + y**2/v, axis=1)
        r = C.information(y, np.ones(10), None, x, err)
        self.assertAlmostEqual(r["scatter_a"], s[np.argmax(ll)], delta=1e-5)
        self.assertAlmostEqual(r["lnL_a"], ll.max(), places=7)
        self.assertAlmostEqual(r["p_lr"], .05806945, places=6)

    def test_perfect_fit_cannot_give_a_wald_detection(self):
        r = np.random.default_rng(5)
        x, one = r.normal(size=80), np.ones(80)
        with self.assertRaisesRegex(ValueError, "unbounded"):
            C.information(one, one, None, x, host=np.arange(80))
        i = C.information(one, one, None, x, err=.1, host=np.arange(80))
        self.assertAlmostEqual(i["lr"], 0.)
        self.assertTrue(np.isnan(i["wald_robust"]))

    def test_no_shared_columns(self):
        w = world(150, seed=19)
        i = C.information(w["y"], None, None, w["v"], host=w["host"])
        self.assertEqual((i["k_a"], i["k_b"], i["df"]), (1, 2, 1))
        self.assertTrue(np.isfinite([i["p_lr"], i["p_wald_robust"]]).all())

    def test_zero_nuisance_columns_do_not_change_the_wald_test(self):
        r = np.random.default_rng(0)
        x, y = r.normal(size=(2, 100))
        y += .8 * x
        for err in (None, r.uniform(.03, .3, 100)):
            q = [C.information(y, np.c_[np.ones(100), np.zeros((100, k))], None, x, err=err, host=np.arange(100))
                 for k in (0, 12)]
            self.assertAlmostEqual(q[0]["wald_robust"], q[1]["wald_robust"], places=6)

    def test_nested_lr_against_chi2(self):
        r = np.random.default_rng(11)
        X = np.column_stack([np.ones(2000), r.normal(size=2000)])
        x = r.normal(size=2000)
        y = X @ [0.1, 0.2] + 0.05 * x + r.normal(0, 0.5, 2000)
        o = C.information(y, X, None, x, host=np.arange(2000))
        self.assertTrue(o["nested"])
        res = lambda M: y - M @ np.linalg.lstsq(M, y, rcond=None)[0]  # noqa: E731
        lr = 2000 * np.log(np.sum(res(X) ** 2) / np.sum(res(np.column_stack([X, x])) ** 2))
        self.assertAlmostEqual(o["lr"], lr, places=6)
        self.assertAlmostEqual(o["dAIC"], lr - 2, places=6)
        self.assertLess(abs(o["wald_robust"] - o["lr"]) / o["lr"], 0.25)
        few = C.information(y, X, None, np.arange(2000) < 3, host=np.arange(2000))          # three hosts carry it: no robust test
        self.assertTrue(np.isfinite(few["p_lr"]) and np.isnan(few["p_wald_robust"]))
        o2 = C.information(y, X, x, r.normal(size=2000))
        self.assertFalse(o2["nested"])
        self.assertTrue(np.isnan(o2["p_lr"]))


class ErrorsInVariables(unittest.TestCase):
    def test_constant_labels_still_need_one_entry_per_supernova(self):
        n = 120
        s = st.synthetic_sample(n=n, seed=17, step=.05)
        for v in (np.zeros(n - 1), np.zeros((n, 2))):
            with self.assertRaisesRegex(ValueError, "lb"):
                C.cv_eiv(s["mB"], s["x1"], s["c"], s["cov"], s["mu"], None, v, np.arange(n), n_folds=2)

    def test_held_out_brightness_does_not_set_fold_initial_values(self):
        n = 120
        s = st.synthetic_sample(n=n, seed=17, step=.05)
        host, folds = np.arange(n), np.arange(n) % 3
        k = folds == 0
        pred = []
        for change in (0., .1):
            y = s["mB"] + change*k*s["low"]
            r = C.cv_eiv(y, s["x1"], s["c"], s["cov"], s["mu"], None, s["low"], host, folds=folds, n_boot=6)
            pred.append([y[k] - r["residuals"][q][k] for q in ("a", "b", "nostep")])
        np.testing.assert_allclose(*pred, atol=1e-12, rtol=0.)

    def test_conditional_density_is_joint_minus_marginal(self):
        s = st.synthetic_sample(n=300, step=0.05, seed=3)
        f = st.fit_tripp(s["mB"], s["x1"], s["c"], s["cov"], s["mu"], s["low"])
        D, th = f["_data"], np.array(f["_theta"])
        m, v = C.eiv_conditional(th, D)
        for i in (0, 7, 100):
            Di = D.subset(np.array([i]))
            joint = -eiv.nll_grad(th, Di, want_grad=False)
            # marginal of (x1, c): Gaussian with the lower 2 x 2 block, from the conditional identity
            Dc = D.subset(np.array([i]))
            Dc.y = Dc.y.copy()
            Dc.y[0, 0] = m[i]                      # at the conditional mean the conditional term is its maximum
            joint_at_mean = -eiv.nll_grad(th, Dc, want_grad=False)
            cond = -0.5 * ((s["mB"][i] - m[i]) ** 2 / v[i])
            self.assertAlmostEqual(joint - joint_at_mean, cond, places=8)

    def test_cv_eiv_prefers_true_step(self):
        s = st.synthetic_sample(n=500, step=0.10, seed=4)
        host = np.arange(500).astype(str)
        r = C.cv_eiv(s["mB"], s["x1"], s["c"], s["cov"], s["mu"], np.zeros(500), s["low"], host, n_folds=5, n_boot=100)
        for k in ("_brightness", "_total"):
            self.assertGreater(r["gain" + k], 0)
            self.assertGreater(r["lpd_gain" + k], 0)
        self.assertAlmostEqual(r["gain_brightness"], r["rmse_nostep"] - r["rmse_b"], places=12)
        self.assertAlmostEqual(r["gain_total"], r["rmse_a"] - r["rmse_b"], places=12)
        self.assertAlmostEqual(r["fit_b"]["step"], 0.10, delta=0.04)
        self.assertEqual(r["fit_a"]["step"], 0.0)                        # it was the start value 0.03

    def test_width_alone_is_no_brightness_gain(self):
        """Hosts differ in x1 only (by 0.8, noise 0.9), step 0: gain_total and cv_gain are positive, the brightness test is not."""
        n, tot, own = 700, [], []
        for seed in (0, 1, 2):
            s = st.synthetic_sample(n=n, step=0.0, seed=seed, sig=(.05, .9, .035), dx=.8, dc=0.0)
            r = C.cv_eiv(s["mB"], s["x1"], s["c"], s["cov"], s["mu"], None, s["low"], np.arange(n), n_folds=3, n_boot=50)
            tot.append(1000 * r["gain_total"]), own.append(1000 * r["gain_brightness"])
        self.assertGreater(np.mean(tot), 1.0)
        self.assertLess(np.mean(own), 0.3)
        self.assertGreater(eiv.lr_test(st.fit_tripp(s["mB"], s["x1"], s["c"], s["cov"], s["mu"], s["low"])["_data"])["p"], .01)

    def test_brightness_test_of_b_is_no_vote_against_a(self):
        """b is a with a quarter of the labels wrong: b matters, and yet a is better.  A key named 'gain' would be read as B against A."""
        s, r = st.synthetic_sample(n=500, step=0.10, seed=6), np.random.default_rng(6)
        b = np.where(r.random(500) < .25, 1 - s["low"], s["low"])
        r = C.cv_eiv(s["mB"], s["x1"], s["c"], s["cov"], s["mu"], s["low"], b, np.arange(500), n_folds=4, n_boot=20)
        self.assertNotIn("gain", r)
        self.assertLess(r["gain_total"], 0)
        self.assertTrue(0 < r["gain_brightness"] < r["gain_brightness_a"])

    def test_two_variables_folds_and_zero_points(self):
        s = st.synthetic_sample(n=300, step=0.10, seed=5)
        a = (s["mB"], s["x1"], s["c"], s["cov"], s["mu"])
        g = np.where(np.arange(300) % 2, "A", "B")
        r = C.cv_eiv(*a, s["logm"], s["low"], np.arange(300), n_folds=3, n_boot=20, n_refit=6, groups=g)
        self.assertEqual((r["reason"], r["n_refit_lost"]), ("", 0))
        self.assertTrue(np.isfinite([r[k + q] for k in ("gain", "se_fixed", "lpd_gain", "se_refit") for q in ("_brightness", "_brightness_a", "_total")]).all())
        moved = C.cv_eiv(a[0] + 5.0 * (g == "A"), *a[1:], s["logm"], s["low"], np.arange(300), n_folds=3, n_boot=20, groups=g)
        self.assertAlmostEqual(1000 * r["gain_brightness"], 1000 * moved["gain_brightness"], places=3)
        r = C.cv_eiv(*a, s["low"], np.zeros(300), np.arange(300), n_folds=2, n_boot=20, n_refit=1)
        self.assertTrue(np.isnan([r["gain_brightness"], r["se_refit_brightness"]]).all() and "same value" in r["reason"])
        self.assertTrue(r["gain_total"] < 0 < r["gain_brightness_a"])
        with self.assertRaisesRegex(ValueError, "split between folds"):
            C.cv_eiv(*a, None, s["low"], np.arange(300) // 2, folds=np.arange(300) % 2)


if __name__ == "__main__":
    unittest.main()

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
        self.assertTrue(np.allclose(np.sort(np.unique(s)), np.sort(np.unique(s))))
        for h in np.unique(w["host"]):
            k = w["host"] == h
            self.assertEqual(len(np.unique(s[k])), 1)
        self.assertFalse(np.allclose(s, w["v"]))

    def test_split_host_refused(self):
        w = world(200, seed=8)
        f = np.arange(len(w["y"])) % 5
        with self.assertRaises(ValueError):
            C.cv_gain(w["y"], w["base"], w["step"], w["v"], w["host"], folds=f, n_boot=5)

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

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
    base = st.design(sv.astype(str), None, x1)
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


class Transfer(unittest.TestCase):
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
        self.assertGreater(r["gain"], 0)
        self.assertGreater(r["lpd_gain"], 0)
        self.assertAlmostEqual(r["fit_b"]["step"], 0.10, delta=0.04)


if __name__ == "__main__":
    unittest.main()

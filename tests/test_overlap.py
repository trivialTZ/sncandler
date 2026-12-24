"""SYNTHETIC offline checks of logistic overlap weights."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sncandler.overlap import overlap_weights, CommonBalance


class Balance(unittest.TestCase):
    def test_three_way(self):
        # On binary support, the common log odds are the mean input log odds.
        x = np.array([[0., 2.], [1., 2.], [0., 2.]])
        f = [x, x, x]
        w = np.array([[1., 4., 1.], [2., 1., 4.], [1., 9., 0.]])
        solver = CommonBalance(f)
        y, dual = solver.fit(w)
        odds = (2.*9./6.)**(1./3.)
        np.testing.assert_allclose(np.array(y)[:, 1], odds/(1.+odds))
        np.testing.assert_allclose(y[-1][-1], 0.)
        np.testing.assert_allclose(np.array(y).sum(1), 1.)
        np.testing.assert_allclose(y, solver.fit(w*[[.1],[3.],[2.]], dual)[0], atol=1.e-8)
        np.testing.assert_allclose(y, solver.fit(w[::-1])[0][::-1], atol=1.e-8)
        with self.assertRaises(ValueError):
            solver.fit([w[0], w[1], -w[2]])

    def test_different_groups(self):
        rng = np.random.default_rng(756)
        f = [rng.normal(j*.15, 1., (77+j*8, 3)) for j in range(4)]
        u, v = CommonBalance(f).fit()
        np.testing.assert_allclose(np.diff([p @ x for p, x in zip(u,f)], axis=0), 0., atol=1.e-7)
        for p, q in zip(u, CommonBalance([np.c_[x, x[:,1], 2.+x[:,0]] for x in f]).fit()[0]):
            np.testing.assert_allclose(p, q, atol=1.e-7)
        with self.assertRaises(ValueError):
            CommonBalance([np.zeros((4,2)), np.ones((5,2))]).fit()
        np.testing.assert_allclose(CommonBalance([np.zeros((5,1))]*2).fit()[0], .2)

    def test_balance(self):
        r = np.random.default_rng(1234)
        x = r.normal(size=(120, 2))
        g = (x[:, 0] + r.normal(size=len(x))) > 0
        w = r.multinomial(len(g), np.ones(len(g)) / len(g), size=6)
        a = overlap_weights(x, g, w)
        np.testing.assert_allclose(a[1], overlap_weights(x, g, w[1]), atol=1e-7)
        np.testing.assert_allclose(a, overlap_weights(x, ~g, w), atol=1e-7)
        np.testing.assert_allclose((a * g) @ x, (a * ~g) @ x, atol=1e-7)
        np.testing.assert_allclose(a @ g, a @ ~g, atol=1e-7)
        self.assertTrue(((a >= 0) & (a <= w)).all())

    def test_support(self):
        x = np.arange(8.)[:, None]
        with self.assertRaises(ValueError):
            overlap_weights(x, x[:, 0] > 3)
        with self.assertRaises(ValueError):
            overlap_weights(x, np.zeros(8))
        with self.assertRaises(ValueError):
            overlap_weights(x, np.arange(8) % 2, -np.ones(8))
        np.testing.assert_allclose(overlap_weights(x * 0, np.arange(8) % 2), 0.5)

    def test_only_the_draw_sets_the_numerical_scale(self):
        x = np.array([0., 1., 2., 3., 1.e14])[:, None]
        g = np.array([0, 1, 0, 1, 1])
        got = overlap_weights(x, g, [1., 1., 1., 1., 0.])
        np.testing.assert_allclose(got[:-1], overlap_weights(x[:-1], g[:-1]))
        self.assertEqual(got[-1], 0.)

    def test_separation_with_ties_and_an_extreme_but_supported_case(self):
        for x in ([0., 1., 1., 2.], [-1., -1.e-11, 1.e-11, 1.]):
            with self.assertRaises(ValueError):
                overlap_weights(np.array(x)[:, None], [0, 0, 1, 1])
        # An extreme fitted probability alone is not a separating direction.
        x = np.array([-1.e3, -1., 0., 1., 2., 3., 1.e3])[:, None]
        g = np.array([0, 0, 1, 0, 1, 1, 1])
        a = overlap_weights(x, g)
        self.assertLess(a.min(), 1.e-8)
        np.testing.assert_allclose((a*g)@x, (a*(1-g))@x, atol=1.e-6)
        counts = np.array([[1]*7, [0, 1, 1, 1, 1, 1, 0]])
        together = overlap_weights(x, g, counts)
        np.testing.assert_allclose(together[1], overlap_weights(x, g, counts[1]), atol=1.e-7)
        np.testing.assert_allclose(together, overlap_weights(x, g, counts[::-1])[::-1], atol=1.e-7)


if __name__ == "__main__":
    unittest.main()

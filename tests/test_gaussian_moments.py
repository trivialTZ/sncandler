"""SYNTHETIC quadrature checks of weighted polynomial moments, no real data."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sncandler.gaussian_moments import weighted_monomials


class Moments(unittest.TestCase):
    def test_impossible_noise(self):
        # A correlation above one can mimic an intrinsic cross moment.
        with self.assertRaises(ValueError):
            weighted_monomials([[1., 2.]], [[[1., .2], [.2, .01]]], (), lambda _: 1.)
        with self.assertRaises(ValueError):
            weighted_monomials(np.ma.array([[1.]], mask=True), [[[.1]]], (), lambda _: 1.)

    def test_joint_tilted_moments(self):
        # Gauss-Hermite integration for coupled errors and a nonseparable tilt.
        x, w = np.polynomial.hermite.hermgauss(24)
        z = np.array(np.meshgrid(x, x)).reshape(2, -1).T * np.sqrt(2)
        weight = np.outer(w, w).ravel() / np.pi
        mu, cov = np.array([-.17, .07]), np.array([[.086, .011], [.011, .008]])
        o = mu + z @ np.linalg.cholesky(cov).T
        v = np.broadcast_to(cov, (len(z), 2, 2))
        # f = cos(a . o), derivatives known to all orders
        a = np.array([1.2, -4.8])
        def f(t):
            return np.prod(a**t) * np.cos(o @ a + sum(t)*np.pi/2)
        get = weighted_monomials(o, v, (0, 1), f)
        expected = np.exp(-.5 * a @ cov @ a) * np.cos(a @ mu)
        for p in [(), (1,), (1, 0), (0, 1, 1), (1, 0, 1, 0), (0,)*4]:
            self.assertAlmostEqual(weight @ get(p), expected*np.prod(mu[list(p)]), places=11)
            np.testing.assert_array_equal(get(p), get(p[::-1]))

    def test_pointwise(self):
        y = np.array([1., 2., 3.])
        v = np.array([.2, .3, .4])
        g = weighted_monomials(y[:, None], v[:, None, None], (), lambda _: 1.)
        np.testing.assert_allclose(g((0, 0)), y*y-v)
        np.testing.assert_allclose(g((0,)*4), y**4-6*y*y*v+3*v*v)
        with self.assertRaises(ValueError):
            g((-1,))
        with self.assertRaises(ValueError):
            weighted_monomials(y, v, (), lambda _: 1.)


    def test_a_result_may_be_changed_in_place(self):
        o, v = np.array([[1.], [2.], [4.]]), np.full((3, 1, 1), .5)
        g = weighted_monomials(o, v, (), lambda _: 1.)
        for i in ((), (0,), (0, 0)):
            m = g(i)
            m -= m.mean() + 3.
        x = o[:, 0]
        for i, q in (((), 1.), ((0,), x), ((0, 0), x*x - .5), ((0, 0, 0), x**3 - 1.5*x)):
            np.testing.assert_allclose(g(i), np.broadcast_to(q, 3), atol=1e-12)


if __name__ == '__main__':
    unittest.main()

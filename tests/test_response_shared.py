"""Synthetic shared denominators. Compare with exact contrasts."""
import unittest
import numpy as np
from scipy.stats import chi2
from sncandler.response_rank import proportionality_shared as fit

class TestShared(unittest.TestCase):
    def test_repeat(self):
        X=np.array([[2.,2.],[6.,2.]])
        V=np.array([[4,0,0,0],[0,.04,0,.04],[0,0,4,0],[0,.04,0,.04]])
        m=fit(X,V,steps=128)
        self.assertEqual(m['denominator_rank'],1)
        self.assertAlmostEqual(m['best'],2.,places=6)
        self.assertAlmostEqual(m['q'],(6-2)**2/8)
        for f in m['ranges'][0]:
            self.assertAlmostEqual(2+(4-2*f)**2/(2+.04*f*f),chi2.ppf(.95,2),places=6)
        with self.assertRaises(ValueError):fit(X+[[0,.1],[0,0]],V)
        # Under a weak denominator, contrast information still survives.
        self.assertFalse(fit([[2.,.01],[14.,.01]],V)['ranges'])
    def test_general(self):
        rng=np.random.default_rng(4)
        M=rng.normal(size=(5,5))
        B=np.array([[1,0,0,0,0],[0,0,0,1,0],[0,1,0,0,0],[0,0,0,0,1],
                    [0,0,1,0,0],[0,0,0,2,1]],float)
        V=B@M@M.T@B.T
        z=np.array([[1,1],[6,2],[2,4]],float)
        a=fit(z,V)
        f=a['best']
        A=np.kron(np.eye(3),[1,-f])
        v=A@z.ravel()
        self.assertAlmostEqual(v@np.linalg.solve(A@V@A.T,v),a['q'])
        t=np.diag([1.,.25]*3)
        b=fit(z*[1.,.25],t@V@t)
        self.assertAlmostEqual(b['best']/4,f,places=6)
        self.assertAlmostEqual(a['q'],b['q'])
    def test_regular(self):
        m=fit([[2.,2.],[4.,4.]],np.eye(4))
        self.assertAlmostEqual(m['best'],1.,places=6)

"""SYNTHETIC Wald tests for fixed, weak and unidentified directions."""
import unittest
import numpy as np
from sncandler.response_rank import profile_null_direction as rank, _waldfun


class TestRank(unittest.TestCase):
    def test_identical_errors(self):
        A=np.diag([5.,1.,3.])
        for B in (A,A[:,:2],np.vstack([A,[.4,.01,.6]])):
            val=rank(B,np.eye(B.size))
            target=np.linalg.svd(B,compute_uv=False)[-1]**2
            self.assertAlmostEqual(val['q'],target,10)
            self.assertLessEqual(val['lower'],target+1.e-9)
        A[1,1]=0.
        self.assertLess(rank(A,np.eye(9))['q'],1.e-13)

    def test_general(self):
        rng=np.random.default_rng(122)
        for p,d in [(3,2),(3,3),(5,3)]:
            A=rng.normal(size=(p,d))
            C=rng.normal(size=(A.size,A.size))
            C=C@C.T+np.eye(A.size)
            m=rng.normal(size=d)
            f=lambda x:_waldfun(A,C.reshape(p,d,p,d),x)
            h=1.e-6*np.eye(d)
            grad=np.array([(f(m+v)-f(m-v))/.000002 for v in h])
            np.testing.assert_allclose(grad,_waldfun(A,C.reshape(p,d,p,d),m,True)[1],atol=1.e-8)
            src=rank(A,C)
            assert src['q']>=src['lower']-1.e-9
            for w in rng.normal(size=(80,d)):
                assert src['lower']<=f(w)+1.e-9
            T=np.eye(d)
            T[:-1,-1]=np.arange(1,d)
            R=np.eye(p)+.01
            op=np.kron(R,T.T)
            self.assertAlmostEqual(src['q'],rank(R@A@T,op@C@op.T)['q'],9)

    def test_invalid(self):
        with self.assertRaises(ValueError): rank(np.zeros((2,3)),np.eye(6))
        with self.assertRaises(np.linalg.LinAlgError): rank(np.eye(2),np.zeros((4,4)))

class TestProportionality(unittest.TestCase):
    def test_flat_or_exactly_critical_at_infinity(self):
        from scipy.stats import chi2
        from sncandler.response_rank import proportionality
        limit=chi2.ppf(.95,2)
        d=np.sqrt(limit)
        flat=proportionality(np.eye(2)*d,np.eye(4))
        self.assertIsNone(flat['best'])
        self.assertEqual(flat['ranges'],[(None,None)])
        # With the quadratic term exactly cancelled the test is linear in f.
        half=proportionality([[3.,d],[0.,0.]],np.eye(4))['ranges']
        self.assertEqual(len(half),1)
        self.assertIsNone(half[0][1])
        self.assertAlmostEqual(half[0][0],(9.-limit)/(6.*d))
        # No finite value attains the limiting statistic.
        self.assertEqual(proportionality([[0.,d],[3.,0.]],np.eye(4))['ranges'],[])

    def test_known(self):
        from sncandler.response_rank import proportionality
        v=np.array([[1.,1.],[1.,1.]])
        p=proportionality(v,.04*np.eye(4))
        self.assertAlmostEqual(p['best'],1.,6)
        wanted=np.sort(np.roots([50.-p['critical'],-100.,50.-p['critical']]))
        np.testing.assert_allclose(p['ranges'][0],wanted,atol=1.e-7)
        r=proportionality(np.array([[1.,0.],[1.,0.]]),.04*np.eye(4))
        self.assertIsNone(r['best'])  # The optimum is at infinity.
        self.assertEqual(len(r['ranges']),2)
        self.assertEqual(r['ranges'][0][0],None)
        self.assertEqual(r['ranges'][1][-1],None)
    def test_empty_weak_and_shared(self):
        from sncandler.response_rank import proportionality as pr
        self.assertFalse(pr(np.eye(2),.01*np.eye(4))['ranges'])
        self.assertEqual(pr(np.zeros((2,2)),np.eye(4))['ranges'],[(None,None)])
        self.assertIsNone(pr(np.zeros((2,2)),np.eye(4))['best'])  # All ratios fit equally well.
        z=np.random.default_rng(897).normal(size=(8,8))
        c=z@z.T+np.eye(len(z))
        d=np.array([[2.,1.],[-4.,-2.],[8.,4.],[0.,0.]])
        p=pr(d,c*.01)
        self.assertAlmostEqual(p['best'],2.,6)
        for r in p['ranges'][0]:
            u=np.kron(np.eye(4),[[1.,-r]])
            y=u@d.ravel()
            self.assertAlmostEqual(y@np.linalg.solve(.01*u@c@u.T,y),p['critical'],6)
    def test_invalid(self):
        from sncandler.response_rank import proportionality
        with self.assertRaises(ValueError):proportionality(np.eye(3),np.eye(9))
        with self.assertRaises(ValueError):proportionality(np.eye(2),np.eye(4),steps=3)

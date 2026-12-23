import unittest
from sncandler.mixture_bounds import *
class TestTurnover(unittest.TestCase):
    def test_contrasts(self):
        rng=np.random.default_rng(85)
        x=np.column_stack([np.ones(101),rng.normal(size=(101,3))])
        z=rng.normal(size=len(x))+.21*x[:,2]
        y=rng.normal(size=len(x))
        m=rng.multinomial(101,np.ones(101)/101,size=7)
        w,r=endpoint_weights(z,x,m)
        for i,t in enumerate(m):
            g=w[i,1]-w[i,0]
            P=np.column_stack([z,x])
            ref=np.linalg.lstsq(P*np.sqrt(t)[:,None],np.sqrt(t)*y,rcond=None)[0]
            np.testing.assert_allclose(g@x,0.,atol=1.e-10)
            self.assertAlmostEqual(g@y/(g@z),ref[0],10)
        with self.assertRaises(ValueError):endpoint_weights(x[:,1],x)
    def test_pure(self):
        a=np.array([[[.2,.2,.8],[.7,.7,.3]],[[.1,.1,.9],[.3,.3,.7]]])
        z=turnover(a,np.zeros((2,6,6)))
        np.testing.assert_allclose(z['joint']['tail_only'],[.5,.2],atol=1.e-10)
        x=turnover(a[0],np.zeros((6,6)))
        self.assertAlmostEqual(x['joint']['min_binary'],.5,10)
    def test_arbitrary(self):
        rng=np.random.default_rng(405)
        p,q=np.sort(rng.random((2,400)),axis=0)
        h=rng.random((400,2,3))
        w=np.stack([1-np.stack([p,q],axis=1),np.stack([p,q],axis=1)],axis=2)
        a=w@h
        x=turnover(a,np.zeros((400,6,6)))
        for key,v in [('min_binary',q-p),('min_deep',q),('min_shallow',1.-p)]:
            self.assertTrue(np.all(x['point'][key]<=v+1.e-10))
    def test_empty(self):
        a=np.array([[.5,0,0],[.5,0,0]])
        self.assertEqual(turnover(a,np.zeros((6,6)))['joint']['min_binary'],0.)
        np.testing.assert_allclose(ratio_upper([.10,.4],np.diag([.01,0.]),2),.75,atol=1.e-10)
        self.assertEqual(ratio_upper([.02,.03],np.diag([.01,.01]),2),1.)
if __name__=='__main__':unittest.main()


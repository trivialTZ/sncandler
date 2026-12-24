"""SYNTHETIC contrasts, ratio limits and mixture turnover checks."""
import unittest
import numpy as np
from sncandler.mixture_bounds import binary_floor,endpoint_weights,ratio_upper,turnover
class TestTurnover(unittest.TestCase):
    def test_impossible_uncertainties_do_not_imply_a_precise_bound(self):
        with self.assertRaises(ValueError):
            ratio_upper([.4,.6],[[.01,.1],[.1,.01]],2.)
        with self.assertRaises(ValueError):
            ratio_upper([.4,.6],np.eye(2),np.nan)
        c=np.eye(6)*.01
        c[0,3]=c[3,0]=.1
        with self.assertRaises(ValueError):
            turnover([[.1,.2,.3],[.7,.6,.4]],c)
        with self.assertRaises(ValueError):
            endpoint_weights([0.,np.nan,1.],np.ones((3,1)))

    def test_masked_input_gives_no_bound(self):
        x=np.ma.array([[.1,.4],[.1,.4]],mask=[[0,1],[0,0]])
        y=ratio_upper(x,np.zeros((2,2,2)),2.)
        self.assertTrue(np.isnan(y[0]))
        self.assertAlmostEqual(y[1],.25)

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

    def test_endpoint_units(self):
        x=np.arange(10.)
        z=x%3+.3*x
        w,r=endpoint_weights(z,np.c_[np.ones(len(x)),x])
        for scale in (1.e-9,1.e9):
            u,t=endpoint_weights(z*scale,np.c_[np.ones(len(x)),x*scale])
            np.testing.assert_allclose(u,w,atol=1.e-10)
            np.testing.assert_allclose(t/scale,r,atol=1.e-10)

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
    def test_missing_input_gives_no_bound(self):
        """An upper bound of 0 says that a component is entirely replaced: missing input must not say it."""
        v=np.array([[.1,.5],[np.nan,.5],[.1,np.nan],[.1,.5]])
        c=np.tile(np.eye(2)*1.e-4,(4,1,1));c[3,0,1]=np.nan
        u=ratio_upper(v,c,1.64)
        self.assertTrue(.2<u[0]<.3)
        np.testing.assert_array_equal(np.isnan(u),[False,True,True,True])
        self.assertTrue(np.isnan(binary_floor(u[1],.2)))
if __name__=='__main__':unittest.main()


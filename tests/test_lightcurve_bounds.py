import unittest,numpy as np
from scipy.spatial.distance import cdist
from sncandler.lightcurve_bounds import augmented,cost_bound,deleted_influence,graph_weights,mixed_bound,one_dimension,survey_blocks
class TestBounds(unittest.TestCase):
    def test_interaction(self):
        xy=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
        h=np.array([1.,-1.,-1.,1.])
        C,v=cost_bound(xy,h,np.zeros(4),[2,1])
        self.assertAlmostEqual(C['upper'],2.)
        self.assertAlmostEqual(C['lower'],2.)
        self.assertAlmostEqual(v@h,2.)
        self.assertAlmostEqual(sum(C['additive']),0.)
    def test_ordered(self):
        x=np.array([0,1,2,3.])
        h=np.array([-2.,1.,0.,1.])
        self.assertAlmostEqual(one_dimension(x,h),4.)
        C,v=cost_bound(x[:,None],h,[0]*4,[1])
        self.assertAlmostEqual(C['upper'],4.)
    def test_graph(self):
        rng=np.random.default_rng(47)
        N=116;g=np.arange(N)%2
        x=rng.normal(size=(N,2));z=rng.normal(size=N);w=rng.normal(size=(N,3))
        h,d=graph_weights(x,z,w,g,[.2,.3],.1)
        self.assertAlmostEqual(h@z,1.)
        a=augmented(w,x,g)
        np.testing.assert_allclose(h@a,0.,atol=1.e-9)
        C,f=cost_bound(x,h,g,[.2,.3])
        self.assertGreaterEqual(d['direct']+1.e-9,C['upper'])
        for j in survey_blocks(g):
            assert np.all(cdist(f[j,None],f[j,None])<=cdist(x[j]*[.2,.3],x[j]*[.2,.3],'cityblock')+1.e-8)
        self.assertAlmostEqual(C['upper'],h@f,7)
        ids=np.arange(N)//2
        Y=rng.normal(size=(N,2))
        s,m,u,l=deleted_influence(h,a,ids)
        t=s@Y-m@(u.T@Y)
        for j in np.unique(ids):
            b=ids==j
            r=Y[b]-a[b]@np.linalg.lstsq(a[~b],Y[~b],rcond=None)[0]
            np.testing.assert_allclose(h[b]@r,t[j],atol=1.e-9)
    def test_missing(self):
        with self.assertRaises(ValueError):cost_bound(np.eye(2),[.3,.5],[1,1],[1.,1.])
    def test_mixed(self):
        xy=np.array([[.3,.9],[1.,.1],[-.6,.2],[.1,-.7],[1.,0.]])
        h=np.array([.8,-2.,1.,.4,.3])
        v=mixed_bound(xy,h,np.zeros(5))
        x,c=xy.T
        A=B=0.
        def sign(a,t):return (a>t).astype(float)-float(0>t)
        X=np.unique(np.r_[x,0.]);C=np.unique(np.r_[c,0.])
        for a,l in zip(X,np.diff(X)):
            B+=l*abs((sign(x,a)*c)@h)
            for b,u in zip(C,np.diff(C)):
                A+=l*u*abs((sign(x,a)*sign(c,b))@h)
        self.assertAlmostEqual(A,v['mixed'],11)
        self.assertAlmostEqual(B,v['beta'],11)
        self.assertGreaterEqual(v['beta']+1.e-9,abs((h*x)@c))

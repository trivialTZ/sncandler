"""Offline checks of photometric bounds on SYNTHETIC survey designs."""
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
    def test_missing_or_short_labels_cannot_remove_a_row(self):
        xy = np.array([[0., 1.], [1., 1.], [4., -2.]])
        h = np.array([1., -1., 2.])
        for group in ([0, 0], [0, 0, np.nan], ["a", "a", None], ["a", "a", " "], [0, 0, 0, 1]):
            with self.subTest(group=group):
                with self.assertRaises(ValueError):
                    mixed_bound(xy, h, group)
                with self.assertRaises(ValueError):
                    cost_bound(xy, h, group, [1., 1.])
                with self.assertRaises(ValueError):
                    augmented(np.ones((3, 1)), xy, group)

    def test_unpredictable_host_block(self):
        # Leaving the first host out erases both predictors. Relative SVD
        # cutoffs alone once inverted roundoff and returned weights of 1e15.
        design = np.array([[1, 1], [1, -1], [0, 0]], float)
        with self.assertRaisesRegex(ValueError, "Unpredictable"):
            deleted_influence(np.ones(3), design, ["A", "A", "B"])
        with self.assertRaises(ValueError):
            deleted_influence(np.ones(3), design, ["A", None, "B"])
        s, _, _, _ = deleted_influence([0, 0, 1], design, ["A", "A", "B"])
        np.testing.assert_allclose(s.toarray(), [[0, 0, 0], [0, 0, 1]])

    def test_unbalanced_one_dimensional_bound_is_not_finite(self):
        # A constant shift has zero Lipschitz norm and arbitrary size.
        with self.assertRaises(ValueError):
            one_dimension(np.array([0., 1.]), np.array([1., 0.]))
        self.assertAlmostEqual(one_dimension([1., 0.], [1., -1.]), 1.)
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

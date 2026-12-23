"""SYNTHETIC foreground examples with no event-level data."""
import unittest
import numpy as np
from sncandler.dust_transport import screen_coordinates,intrinsic_limit,level_interval,split_monotone,infer_envelope


class Tests(unittest.TestCase):
    def test_example_exact_mixed(self):
        rng=np.random.default_rng(18331)
        N=700
        c=rng.normal(-.071,.032,N);y=c+.12*rng.standard_t(4,N)
        a=rng.uniform(0,.2,(4,N))
        r=np.array([2*c+3.,np.full(N,2.),np.full(N,4.),np.clip(2.6+12*a[3],2,4)])
        Y=y+r*a;C=c+a
        q=intrinsic_limit(Y.mean(1),C.mean(1),2.,4.)
        self.assertAlmostEqual(q,c.mean())
        sides=level_interval(Y.mean(1),C.mean(1),q,2.,4.)
        self.assertAlmostEqual(sides[:,0].max(),y.mean())
        self.assertAlmostEqual(sides[:,1].min(),y.mean())
        wrong=level_interval(Y.mean(1),C.mean(1),q+.01,2.,4.)
        self.assertGreater(wrong[:,0].max(),wrong[:,1].min())
        # Arbitrary correlation with origin makes no difference to positivity.
        z=screen_coordinates(Y,C,2.,4.)
        np.testing.assert_allclose(z.sum(2)*.5,C,atol=1.e-11)
        self.assertGreaterEqual((z-screen_coordinates(y,c,2.,4.)).min(),-1.e-12)

    def test_envelope(self):
        import itertools
        r=np.random.default_rng(32).normal(size=(120,4,2))
        v=infer_envelope(r,1.1)
        a=np.stack([r[:,np.arange(4),w].sum(1) for w in itertools.product(range(2),repeat=4)],axis=-1)
        self.assertAlmostEqual(a[0].min(),v['point'])
        self.assertAlmostEqual(np.quantile((a[0]-a[1:]).max(1),.95)*1.1,v['penalty'])

    def test_partition(self):
        x=np.linspace(-.7,.6,100)
        for bins in [[],[-.1,.1],[0.],[-.5,-.25,0.,.1]]:
            a=split_monotone(x,bins)
            self.assertGreaterEqual(np.diff(a,axis=0).min(),-1.e-11)
            np.testing.assert_allclose(a.sum(1),x,atol=1.e-10)
        with self.assertRaises(ValueError):split_monotone(x,[4.,1.])
        with self.assertRaises(ValueError):screen_coordinates(x,x,4.,4.)

if __name__=='__main__':unittest.main()

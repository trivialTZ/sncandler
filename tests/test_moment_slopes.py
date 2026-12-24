"""Small offline synthetic checks."""
import unittest
import numpy as np
from sncandler.moment_slopes import slope_moments, weighted_fits

class TestMoments(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(197)
        self.F=np.c_[np.ones(20),r.normal(size=(20,3))]
        self.Y=r.normal(size=(20,3))
        self.err=np.tile(np.diag([.2,.06,.07]),(20,1,1))
        self.w=r.uniform(.25,1.5,(3,20))
        self.g=np.r_[np.arange(16),2,5,9,5]

    def test_directed(self):
        F,y,e,w,g=self.F,self.Y,self.err,self.w,self.g
        d=slope_moments(F,y,e,w,[1,2],group=g,method='directed')
        s=slope_moments(F,y,e,w,[1,2],group=g)
        np.testing.assert_allclose((d.spread+d.spread.swapaxes(2,3))/2,s.spread)
        for j,a in enumerate(w):
            def solve(q,z):return np.linalg.lstsq(F*np.sqrt(q[:,None]),z*np.sqrt(q),rcond=None)[0]
            v=np.array([(y[i,0]-F[i]@solve(a*(g!=g[i]),y[:,0]))*y[i,1]-e[i,0,1] for i in range(len(g))])
            np.testing.assert_allclose(d.spread[j,:,0,1],solve(a,v)[1:3],atol=1.e-12)

    def test_brute(self):
        F,y,e,w,g=self.F,self.Y,self.err,self.w,self.g
        w[2,1:5]=0.
        got=slope_moments(F,y,e,w,[1,3],group=g,block=2)
        self.assertTrue(got.ok.all())
        for k,a in enumerate(w):
            def solve(z,q):
                return np.linalg.lstsq(np.sqrt(q)[:,None]*F,np.sqrt(q)[:,None]*z,rcond=None)[0]
            np.testing.assert_allclose(got.mean[k],solve(y,a)[[1,3]],atol=3.e-12)
            v=[]
            for j in range(len(F)):
                leave=y[j]-F[j]@solve(y,a*(g!=g[j]))
                m=np.outer(y[j],leave)
                v.append((m+m.T)*.5-e[j])
            b=solve(np.array(v).reshape(len(F),-1),a)[[1,3]]
            np.testing.assert_allclose(got.spread[k].reshape(2,-1),b,atol=3.e-12)
    def test_exact_expectation(self):
        # Walsh signs, including shared fluctuations inside a host and unequal variances.
        from scipy.linalg import hadamard
        F=self.F
        g=self.g
        z=hadamard(32)[:,1:17][:,g]
        e=np.c_[np.linspace(0.,1.,len(g)),np.ones(len(g))]
        y=(F@np.array([[1.,.3],[.4,-.2],[-.1,.2],[.6,.7]]))[None]+z[:,:,None]*e
        V=self.err[:,:2,:2]
        r=slope_moments(F,y,V,self.w[:1],[0,1,2],group=g,block=9)
        s=(e[:,:,None]*e[:,None,:]-V).reshape(len(g),-1)
        a=np.sqrt(self.w[0])[:,None]
        b=np.linalg.lstsq(a*F,a*s,rcond=None)[0][:3]
        np.testing.assert_allclose(r.spread.mean(0).reshape(3,-1),b,atol=2.e-12)
    def test_invariant(self):
        T=np.array([[1.,.2,-1.],[.2,-.2,.05]])
        for mode in ['deleted','hc2']:
            a=slope_moments(self.F,self.Y,self.err,self.w,[1,0],method=mode)
            b=slope_moments(self.F,self.Y@T.T,T@self.err@T.T,self.w,[1,0],method=mode)
            np.testing.assert_allclose(a.mean@T.T,b.mean,atol=1.e-13)
            np.testing.assert_allclose(T@a.spread@T.T,b.spread,atol=1.e-13)
    def test_leverage_and_singular(self):
        F=np.c_[self.F,self.g==5]
        w=self.w.copy();w[0,2:]=0.
        a=slope_moments(F,self.Y,self.err,w,[0])
        self.assertEqual(a.ok.tolist(),[False,True,True])
        b=slope_moments(F,self.Y,self.err,w,[0],group=self.g)
        self.assertFalse(b.ok.any())
        self.assertTrue(np.isnan(b.mean).all() and np.isnan(b.spread).all())
        same=slope_moments(self.F,self.Y,self.err,self.w,[0],group=np.zeros(20),zero_is_missing=False)
        self.assertFalse(same.ok.any())
    def test_weighted(self):
        fixed=weighted_fits(self.F,self.Y,self.w)
        varied=weighted_fits(self.F,np.stack([self.Y,-self.Y,2*self.Y]),self.w)
        np.testing.assert_allclose(varied,fixed*np.array([1.,-1.,2.])[:,None,None],atol=1.e-12)
        for w,v in zip(self.w,fixed):
            s=np.sqrt(w[:,None])
            np.testing.assert_allclose(v,np.linalg.lstsq(s*self.F,s*self.Y,rcond=None)[0],atol=1.e-12)
        with self.assertRaises(ValueError):weighted_fits(self.F,self.Y,-self.w)

    def test_design_units(self):
        units=np.array([1.,1.e9,1.e-8,1.])
        ref=weighted_fits(self.F,self.Y,self.w)
        res=weighted_fits(self.F*units,self.Y,self.w)
        np.testing.assert_allclose(res*units[:,None],ref,atol=1.e-11)
        a=slope_moments(self.F,self.Y,self.err,self.w,[1,2],group=self.g)
        b=slope_moments(self.F*units,self.Y,self.err,self.w,[1,2],group=self.g)
        self.assertTrue(b.ok.all())
        np.testing.assert_allclose(b.mean*units[1:3,None],a.mean,atol=1.e-11)
        np.testing.assert_allclose(b.spread*units[1:3,None,None],a.spread,atol=1.e-11)

    def test_invalid(self):
        F,y,v,w=self.F,self.Y,self.err,self.w
        bad=v.copy()
        bad[0,0,1]=bad[0,1,0]=.15  # .15² > .2 × .06
        for x in [[F,y,v,-w,[0]],[F,y,v[:,:2],w,[1]],[F,y,v,w,[4]],[F,y,np.nan*v,w,[3]],[F,y,bad,w,[0]]]:
            with self.assertRaises(ValueError):slope_moments(*x)

if __name__=='__main__':unittest.main()

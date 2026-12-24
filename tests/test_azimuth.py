"""SYNTHETIC checks of paired marks and sky geometry."""
import unittest
import numpy as np
from sncandler.azimuth import paired_flux,rotate_offsets,pair_logit,angular_modes
class TestMarks(unittest.TestCase):
    def test_harmonic_components(self):
        for n in (7,8,10):
            q=np.arange(n)*2*np.pi/n
            f=np.stack([3+np.sin(q),np.cos(2*q+.3),np.cos((n//2)*q)])
            h=angular_modes(f)
            np.testing.assert_allclose(h.sum(-2),f-f.mean(-1,keepdims=True),atol=1.e-13)
            np.testing.assert_allclose(h[0,0],np.sin(q),atol=1.e-13)
            np.testing.assert_allclose(h[1,1],f[1],atol=1.e-13)
            np.testing.assert_allclose(h[2,-1],f[2],atol=1.e-13)
            np.testing.assert_allclose(angular_modes(np.roll(f,1,-1)),np.roll(h,1,-1),atol=1.e-13)
        with self.assertRaises(ValueError):angular_modes([1.,2.,np.nan])
    def test_antipodes(self):
        f=np.random.default_rng(715).normal(size=(33,2,8))
        h=angular_modes(f)
        np.testing.assert_allclose(2*h[...,::2,:].sum(-2),f-np.roll(f,4,-1),atol=1.e-13)
        np.testing.assert_allclose(h.mean(-1),0.,atol=1.e-13)
    def test_radius(self):
        x,y,q,pa=[np.array(t) for t in ([.3,-2.,1.],[1.2,3.,-1.],[.3,.04,1.],[44.,18.,0.])]
        s=rotate_offsets(x,y,q,pa,[0,90,180,270])
        np.testing.assert_allclose(s[:,0,:],[*np.stack([x,y],1)])
        np.testing.assert_allclose(s[:,:2,:],-s[:,2:,:])
        c=np.cos(np.deg2rad(pa))[:,None];a=np.sin(np.deg2rad(pa))[:,None]
        u,v=s[:,:,0],s[:,:,1]
        d=np.hypot(u*a+v*c,(u*c-v*a)/q[:,None])
        np.testing.assert_allclose(np.diff(d),0.,atol=1.e-11)
        np.testing.assert_allclose(rotate_offsets(0,4,.25,0,[90])[0],[1.,0.],atol=1.e-11)
    def test_swap(self):
        f=np.array([[-1.,.5],[2.,3.],[4.,8.]])
        v=np.array([[3.,4.],[4.,2.],[.02,.05]])
        a,x,H=paired_flux(f,v)
        b,z,V=paired_flux(f[:,::-1],v[:,::-1])
        np.testing.assert_allclose(a,-b)
        np.testing.assert_allclose(x,z)
        np.testing.assert_allclose(H,V*np.array([[1,-1],[-1,1]]))
        np.testing.assert_allclose(paired_flux(7*f,49*v)[0],a)
    def test_limit(self):
        a,x,V=paired_flux([2.,1.],[1.e-10,1.e-10])
        self.assertAlmostEqual(a,2.5*np.log10(2.))
        self.assertGreater(np.linalg.eigvalsh(V).min(),0.)
    def test_covariance(self):
        f=np.array([.3,-.8]);v=np.array([[.2,.1],[.1,.3]])
        D=lambda f:np.array(paired_flux(f,v.diagonal(),scale=1.,cov=.1)[:2])
        jac=np.column_stack([(D(f+h)-D(f-h))/.00002 for h in .00001*np.eye(2)])
        V=paired_flux(f,v.diagonal(),scale=1.,cov=.1)[2]
        np.testing.assert_allclose(V,jac@v@jac.T)
    def test_boundary_correlation_has_no_negative_variance(self):
        for sign in (1, -1):
            V=paired_flux([2.,2.],[1.,1.],cov=sign*(1.+1.e-10))[2]
            self.assertGreaterEqual(np.linalg.eigvalsh(V).min(),0.)
    def test_scale_multiplies_the_noise(self):
        """SYNTHETIC fluxes: with scale 1 the quoted error is the scatter; scale s says that the true noise is s times the input."""
        f=np.random.default_rng(2).normal([30.,20.],[3.,4.],(20000,2))
        for s in (1.,1.5):
            d,_,V=paired_flux(f if s==1. else np.array([30.,20.])+s*(f-[30.,20.]),[9.,16.],scale=s)
            self.assertAlmostEqual(d.std()/np.sqrt(np.median(V[:,0,0])),1.,delta=.05)
        self.assertIn("standard deviations are multiplied by",paired_flux.__doc__)       # said, not only done
    def test_pair_choice(self):
        X=np.array([[1.,0.],[-1.,0.],[0.,.5],[0.,-.5]])
        u=np.array([[3.,1.,2.,1.],[1.,3.,1.,2.],[0.,0.,0.,0.],[1.,0.,2.,1.]])
        b,ok=pair_logit(X,u)
        np.testing.assert_array_equal(ok,[True,True,False,False])
        np.testing.assert_allclose(b[:2],np.outer([1.,-1.],[np.log(3.),2.*np.log(2.)]))
        np.testing.assert_allclose(pair_logit(X,u[:1],X@b[0])[0],0.,atol=1.e-8)
        with self.assertRaises(ValueError):pair_logit(X,[-1.,2.,3.,1.])
    def test_recovery(self):
        rng=np.random.default_rng(14051)
        X=rng.normal(size=(1200,2))
        p=1./(1.+np.exp(-X@np.array([1.2,-.75])))
        D=np.r_[X,-X]
        u=np.r_[p,1.-p]
        b,ok=pair_logit(D,u)
        self.assertTrue(ok[0])
        np.testing.assert_allclose(b[0],[1.2,-.75],atol=1.e-9)
        b1,_=pair_logit(-D,u)
        np.testing.assert_allclose(b1,-b,atol=1.e-10)
    def test_invalid(self):
        with self.assertRaises(ValueError):rotate_offsets(1,1,0,4,[30])
        with self.assertRaises(ValueError):paired_flux([0,0],[1,1],cov=1.1)
if __name__=='__main__':unittest.main()

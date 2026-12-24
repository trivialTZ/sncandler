"""SYNTHETIC multi-cell balancing on small examples."""
from sncandler.factorial_balance import layout,fit
from scipy.optimize import minimize
import numpy as np
import unittest
class TestBalance(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(22)
        n=60
        self.b=rng.integers(0,2,(n,2))
        self.v=rng.normal(size=(n,3))+self.b[:,1,None]*.88
        self.m=rng.integers(1,4,n)

    def test_solution(self):
        t=layout(self.b,self.v,[-1,0,1])
        w,d=fit(t,self.m,1.7)
        A=t.design[:,:4];B=t.design[:,4:]
        Q=np.diag(1./self.m)+1.7*B@B.T
        x=fit(t,self.m,0.)[0]
        sol=minimize(lambda z:z@Q@z,x,jac=lambda z:2*Q@z,
                constraints=[{'type':'eq','fun':lambda z:z@A-1,'jac':lambda z:A.T}],
                bounds=[(0,None)]*len(w),method='SLSQP',options={'ftol':1.e-13})
        self.assertTrue(sol.success)
        np.testing.assert_allclose(w,sol.x,atol=2.e-6)
        np.testing.assert_allclose(w@A,1.,atol=1.e-8)

    def test_labels(self):
        f=layout(self.b,self.v,[0,1,0])
        y=f.pattern
        z=.3*y[:,0]+.2*y[:,1]-1.2*y[:,0]*y[:,1]
        np.testing.assert_allclose(f.contrast@z,[-.3,-.4,-1.2])
        w=fit(f,self.m)[0]
        t=layout(1-self.b[:,::-1],self.v,[1,0,1])
        np.testing.assert_allclose(w,fit(t,self.m)[0],atol=1.e-9)
        with self.assertRaises(ValueError):fit(f,(f.group!=0).astype(float))

    def test_masked_cell_label(self):
        with self.assertRaises(ValueError):
            layout(np.ma.array([[0],[1]],mask=[[1],[0]]),np.ones((2,1)))

    def test_repeat(self):
        t=layout(self.b,self.v)
        w=fit(t,self.m)[0]
        idx=np.repeat(np.arange(len(w)),self.m)
        from dataclasses import replace
        obj=replace(t,group=t.group[idx],design=t.design[idx])
        np.testing.assert_allclose(w,np.bincount(idx,weights=fit(obj)[0]),atol=1.e-8)

    def test_units(self):
        # A small physical flux still carries the same information as its rescaled value.
        p=self.v*[1.e-14,1.,1.e-16]
        w,_=fit(layout(self.b,self.v,[-1,0,1]))
        z,_=fit(layout(self.b,p,[-1,0,1]))
        np.testing.assert_allclose(w,z,atol=1.e-10)

    def test_target(self):
        from sncandler.factorial_balance import fit_target
        x=self.v
        m=self.m
        v=x.mean(0)+[.25,.5,.06]
        w,_=fit_target(x,v,m,2.)
        R=x-v
        Q=np.diag(1./m)+2.*R@R.T
        ref=minimize(lambda z:z@Q@z,m/m.sum(),jac=lambda z:2*Q@z,
            constraints=[dict(type='eq',fun=lambda z:z.sum()-1)],
            bounds=[(0,None)]*len(m),method='SLSQP',options={'ftol':1.e-13})
        self.assertTrue(ref.success)
        np.testing.assert_allclose(w,ref.x,atol=2.e-6)
        np.testing.assert_allclose(fit_target(x,x.T@m/m.sum(),m)[0],m/m.sum())
        with self.assertRaises(ValueError):fit_target(x,[0.,1.])
        with self.assertRaises(ValueError):fit_target(x,[0.,1.,np.nan])
    def test_three(self):
        a=np.repeat([[i,j,h] for i in [0,1] for j in [0,1] for h in [0,1]],4,axis=0)
        t=layout(a,np.column_stack([a,np.tile(np.arange(4),8)]),[0,1,2,-1])
        np.testing.assert_allclose(fit(t)[0],.25)
        np.testing.assert_allclose(t.contrast[:3]@t.pattern,np.eye(3))
if __name__=='__main__':unittest.main()

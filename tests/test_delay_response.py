"""Offline SYNTHETIC checks for the common monotone response geometry."""
import unittest
import numpy as np
from scipy.optimize import minimize
from sncandler.delay_response import (continuity_mass,ssp_delay_mass,threshold_design,
                                     binary_cluster_bound,project_hull)

class TestDelayResponse(unittest.TestCase):
    def test_formation_order(self):
        mass=continuity_mass([[1.,-1.],[0.,0.]],[0.,.1,1.,3.],[9.,8.])
        # Old-to-young relative SFR in the first row is 1,10,1.
        ideal=np.array([[.1,9.,2.],[.1,.9,2.]])
        np.testing.assert_allclose(mass.sum(axis=1),[1.e9,1.e8])
        np.testing.assert_allclose(mass/mass[:,[0]],ideal/ideal[:,[0]])
        with self.assertRaises(ValueError):continuity_mass([[1]],[0.,1.,.3],[9.])

    def test_ssp(self):
        q=ssp_delay_mass([.02,.1,1.],[[10.,1.,1.]],[.04,.1,1.,2.])
        np.testing.assert_allclose(q,[[0.,10./11,1./11]])
        np.testing.assert_allclose(threshold_design(q),[[1.,1.,1./11,0.]])
        with self.assertRaises(ValueError):ssp_delay_mass([.02],[1.],[.04,.5])
        with self.assertRaises(ValueError):threshold_design([[.2,.4]])
        with self.assertRaises(ValueError):ssp_delay_mass([.2],[1.],[.3,.4])

    def test_monotone_equivalence(self):
        rng=np.random.default_rng(174)
        q=rng.dirichlet(np.ones(10),size=120)
        f=np.sort(rng.uniform(size=10))
        T=threshold_design(q)
        np.testing.assert_allclose(q@f,T@np.diff(np.r_[0.,f,1.]))
        # Individually all coordinates are possible, jointly impossible.
        V=threshold_design(np.eye(2))
        r=project_hull(V,[.8,.2])
        np.testing.assert_allclose(r['fitted'],[.5,.5])
        self.assertAlmostEqual(r['distance2'],.18)
        self.assertLess(r['gap'],1.e-10)

    def test_random_projection(self):
        rng=np.random.default_rng(133)
        for t in range(24):
            V=rng.normal(size=(5,14));V[:,2]=V[:,0]
            C=rng.normal(size=(5,7));C=C@C.T+np.eye(5)*.03
            y=rng.normal(size=5)
            r=project_hull(V,y,C)
            w=r['weights']
            self.assertAlmostEqual(w.sum(),1.)
            self.assertGreaterEqual(w.min(),0.)
            np.testing.assert_allclose(V@w,r['fitted'])
            self.assertAlmostEqual(r['normal']@y-max(r['normal']@V),r['distance2'],places=7)
            M=np.linalg.solve(np.linalg.cholesky(C),V-y[:,None])
            fit=minimize(lambda x:np.square(M@x).sum(),np.ones(14)/14.,jac=lambda x:2.*M.T@(M@x),
                         method='SLSQP',bounds=[(0.,1.)]*14,
                         constraints={'type':'eq','fun':lambda x:x.sum()-1.},options={'ftol':1.e-12})
            self.assertLess(abs(fit.fun-r['distance2']),5.e-7)

    def test_cluster_bound(self):
        A=np.array([[.5,.5,-1.],[1.,-1.,0.]])
        c=binary_cluster_bound(A,['x','x','y'])
        for sign in [-1.,1.]:
            V=.25*np.array([[1.,sign,0.],[sign,1.,0.],[0.,0.,1.]])
            self.assertGreaterEqual(np.linalg.eigvalsh(c-A@V@A.T).min(),-1.e-12)

if __name__=='__main__':unittest.main()

"""SYNTHETIC geometry and optional Clarabel solver checks."""
import importlib.util
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
import unittest
from sncandler.optimal_balance import rect_edges,optimal_weights
from sncandler.lightcurve_bounds import graph_weights,cost_bound


class TestBalance(unittest.TestCase):
    def test_masked_coordinates_do_not_define_edges(self):
        x=np.ma.array([[1.,1.],[0.,0.]],mask=[[1,0],[0,0]])
        with self.assertRaises(ValueError):
            rect_edges(x,[0,0])

    def test_geometry(self):
        rng=np.random.default_rng(48)
        group=np.arange(85)%3
        for u in (rng.normal(size=(85,2)),rng.integers(-3,4,size=(85,2))):
            i,j=rect_edges(u,group)
            self.assertTrue(np.all(group[i]==group[j]))
            d=cdist(u,u,'cityblock')
            path=sparse.csgraph.shortest_path(sparse.csr_matrix((d[i,j],(i,j)),shape=d.shape),directed=False)
            d[group[:,None]!=group[None,:]]=np.inf
            np.testing.assert_allclose(d,path,atol=1.e-10)

    @unittest.skipUnless(importlib.util.find_spec('clarabel'),'optional Clarabel missing')
    def test_square(self):
        u=np.array([[0,0],[0,1],[1,0],[1,1]])
        z=np.array([1.,-1.,-1.,1.])
        g=np.ones(4)
        h,stats,c,v=optimal_weights(u,z,g[:,None],g,[1,1],.32)
        np.testing.assert_allclose(h,z/4.,atol=1.e-8)
        self.assertAlmostEqual(stats['dual'],.5+.16,7)
        self.assertAlmostEqual(h@v,.50,7)

    @unittest.skipUnless(importlib.util.find_spec('clarabel'),'optional Clarabel missing')
    def test_graph_dominated(self):
        rng=np.random.default_rng(164)
        n=87
        g=np.arange(n)%2
        u=rng.normal(size=(n,2));f=rng.normal(size=(n,4))
        z=rng.normal(size=n)
        scale=[.15,.2]
        for xy in [u,u.round(0)]:
            h,a,c,v=optimal_weights(xy,z,f,g,scale,.32)
            p,b=graph_weights(xy,z,f,g,scale,.12)
            self.assertAlmostEqual(h@z,1.,8)
            np.testing.assert_allclose(h@f,0.,atol=1.e-8)
            bound,_=cost_bound(xy,p,g,scale)
            self.assertLess(a['primal'],bound['upper']+.32*np.linalg.norm(p)+1.e-8)
            self.assertLess(abs(a['gap']),1.e-7)
        with self.assertRaises(ValueError):optimal_weights(u,f[:,0],f,g,scale,.32)
if __name__=='__main__':unittest.main()


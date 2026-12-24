"""Small SYNTHETIC independent checks of the latent variance bound."""
import unittest,numpy as np
from sncandler.delay_capacity import prepare,project,response,slack
class TestCeiling(unittest.TestCase):
    def setUp(self):
        n=28
        rng=np.random.default_rng(189)
        self.K=rng.dirichlet([.2,.6,.9,1.],n)
        self.x=rng.normal(size=n)
        self.s=np.arange(n)%2
        self.F=np.column_stack([np.ones(n),self.s,rng.normal(size=(n,3))])
        self.m=rng.integers(0,5,(6,n)).astype(float)
        self.m[0]=1.
        self.p=prepare(self.F,self.x,self.m)
    def test_big(self):
        a=self.p
        k=self.K
        u=project(a,k,self.s,True)
        i,t=np.indices(k.shape).reshape(2,-1)
        f=np.column_stack([self.F[i],np.eye(8)[4*self.s[i]+t]])
        for j,p in enumerate(a.p):
            w=p[i]*k[i,t]
            b=np.linalg.lstsq(np.sqrt(w[:,None])*f,np.sqrt(w)*a.r[j,i],rcond=1.e-10)[0]
            np.testing.assert_allclose(w@(f@b)**2,u.g[j],atol=1.e-8)
            np.testing.assert_allclose((f@b)[w>0],(u.host[j,i]+u.latent[j,self.s[i],t])[w>0],atol=1.e-8)
            self.assertGreaterEqual(u.g[j]+1.e-12,u.simple[j])
    def test_extremes(self):
        a=self.p
        n=len(self.x)
        lo=project(a,np.ones((n,1)),self.s)
        np.testing.assert_allclose(lo.g,0.,atol=1.e-13)
        hi=project(a,np.eye(n))
        np.testing.assert_allclose(hi.g,1.,atol=1.e-12)
        np.testing.assert_allclose(hi.tv,1.,atol=1.e-12)
        with self.assertRaises(ValueError):project(a,self.K*.9)
    def test_response(self):
        a=self.p
        y=self.x-.5
        r=response(a,y)
        np.testing.assert_allclose(r.cov[:,0],a.sd)
        np.testing.assert_allclose(r.residual[:,0],a.sd**2)
        np.testing.assert_allclose(slack(-a.sd,a.sd**2,.36).rms_excess,.8*a.sd)
        np.testing.assert_allclose(slack(-.6,1.,.36).replacement,0.)

    def test_dimensionless_slack(self):
        for units in (1.,1.e-5):
            with self.assertRaises(ValueError):
                slack(10.*units,units**2,.1)
        with self.assertRaises(ValueError):
            slack(.5,1.,np.nan)

    def test_paired_draws_and_large_response_origin(self):
        a=self.p
        g=project(a,self.K,self.s).g
        y=self.x*.001
        r=response(a,y)
        # A change of time origin can change the raw moment, never the residual.
        np.testing.assert_allclose(response(a,y+60000.).residual,r.residual,rtol=1.e-6)
        q=slack(r.cov,r.v,g)
        self.assertEqual(q.limit.shape,r.cov.shape)
        np.testing.assert_allclose(q.limit[:,0],np.sqrt(r.v[:,0]*g))
        from sncandler.delay_capacity import min_reweight_ratio
        self.assertEqual(slack(r.cov,1.,g).limit.shape,r.cov.shape)
        self.assertEqual(slack(r.cov,r.v[:,0],g).limit.shape,r.cov.shape)
        self.assertEqual(min_reweight_ratio(q.rho,g).shape,r.cov.shape)

    def test_missing_stratum_is_not_a_new_response_law(self):
        s=self.s.astype(float)
        s[0]=np.nan
        with self.assertRaises(ValueError):
            project(self.p,self.K,s)
    def test_miss(self):
        a=self.p
        h=.13
        k=np.column_stack([(1-h)*self.K,h*np.eye(len(self.x))])
        u=project(a,k,self.s)
        ideal=h+(1-h)*project(a,self.K,self.s).g
        self.assertTrue(np.all(u.g<=ideal+1.e-10))
    def test_achieved(self):
        a=self.p
        u=project(a,self.K,self.s,True)
        l=u.host[:,:,None]+u.latent[:,self.s]
        y=(l*self.K).sum(2)
        c=np.sum(y*a.pr,axis=1)
        v=np.sum((l*l*self.K).sum(2)*a.p,axis=1)
        np.testing.assert_allclose(slack(c,v,u.g).absolute,0.,atol=1.e-9)
        q=.45*l/np.sqrt(u.g)[:,None,None]+.2*(a.r[:,:,None]-l)/np.sqrt(1-u.g)[:,None,None]
        v=np.sum((q*q*self.K).sum(2)*a.p,axis=1)
        c=np.sum((q*self.K).sum(2)*a.pr,axis=1)
        np.testing.assert_allclose(slack(c,v,u.g).rms_excess,.2,atol=1.e-9)

class TestRatio(unittest.TestCase):
    def test_recovery(self):
        from sncandler.delay_capacity import min_reweight_ratio
        for z in [.0,.05,.4,.8,.99]:
            for v in [1.,1.05,2.,10.]:
                u=np.sqrt(v)
                if u*z>=1.:continue
                a=.5*(u-1./u)
                t=(z*u+a*np.sqrt(1.+a*a-z*z*u*u))/(1.+a*a)
                np.testing.assert_allclose(min_reweight_ratio(t,z*z),v,atol=1.e-7)
        self.assertTrue(np.isinf(min_reweight_ratio(1.,0.)))
    def test_random_tilts(self):
        from sncandler.delay_capacity import min_reweight_ratio
        rng=np.random.default_rng(711)
        n=53;F=np.c_[np.ones(n),rng.normal(size=(n,2))]
        a=prepare(F,rng.normal(size=n))
        for i in range(24):
            k=rng.dirichlet([1,.5,1.,.1],n)
            t=np.exp(rng.normal(scale=.42,size=k.shape))
            t=t/(k*t).sum(1,keepdims=True)
            base=project(a,k)
            tilt=project(a,k*t)
            self.assertLessEqual(min_reweight_ratio(np.sqrt(tilt.g),base.g)[0],(t.max(1)/t.min(1)).max())


class TestMulti(unittest.TestCase):
    setUp=TestCeiling.setUp
    def test_units(self):
        import sncandler.delay_capacity as dc
        a=self.p
        r=dc.latent_moments(a,a.pr[:,None,:],self.K,self.s)
        phi=np.c_[np.ones(4),[.1,.3,1.,7.]]
        proj=dc.combine_latent(r,phi,True)
        for scale in (1.e9,1.e-9):
            np.testing.assert_allclose(dc.combine_latent(r,phi*[1.,scale],True),proj,atol=1.e-10)
            t=dc.prepare(self.F*[1.,1.,scale,1.,1.],self.x*scale,self.m)
            np.testing.assert_allclose(t.pr,a.pr,atol=1.e-10)
            np.testing.assert_allclose(dc.project(t,self.K,self.s).g,dc.project(a,self.K,self.s).g,atol=1.e-10)

    def test_gram(self):
        import sncandler.delay_capacity as dc
        rng=np.random.default_rng(5)
        a=self.p
        aug=rng.normal(size=len(a.x))
        b=prepare(np.c_[self.F,aug],self.x,self.m)
        z=np.stack([a.p*aug,b.pr,a.pr],1)
        r=dc.latent_moments(a,z,self.K,self.s)
        k0=np.array([[1,0],[1,0],[0,1],[0,1]])
        for U,k in [(None,self.K),(k0,self.K@k0)]:
            t=dc.combine_latent(r,U)
            G=dc.gram_from_projection(r,t)
            D=dc.gram_from_projection(r,t,1)
            np.testing.assert_allclose(D[:,0,0],project(b,k,self.s).g,atol=1.e-8)
            np.testing.assert_allclose(G[:,2,2],project(a,k,self.s).g,atol=1.e-8)
            self.assertLess(np.max(G[:,1,1]-D[:,0,0]),1.e-7)
            P=dc.combine_latent(r,k0 if U is not None else np.eye(4),True)
            np.testing.assert_allclose(t,P,atol=1.e-8)
    def test_arbitrary(self):
        import sncandler.delay_capacity as dc
        a=self.p
        phi=np.c_[np.ones(4),[.1,.3,1.0,7.]]
        z=np.stack([a.p*self.x,a.pr],1)
        r=dc.latent_moments(a,z,self.K,self.s)
        G=dc.gram_from_projection(r,dc.combine_latent(r,phi,True))
        i,t=np.indices(self.K.shape).reshape(2,-1)
        f=np.column_stack([self.F[i],phi[t]*(self.s[i,None]==0),phi[t]*(self.s[i,None]==1)])
        for j,p in enumerate(a.p):
            w=np.sqrt(p[i]*self.K[i,t])
            v=np.c_[self.x[i],a.r[j,i]]
            co=np.linalg.lstsq(f*w[:,None],v*w[:,None],rcond=1.e-10)[0]
            proj=(f@co)*w[:,None]
            np.testing.assert_allclose(proj.T@proj,G[j],atol=1.e-9)


class TestShape(unittest.TestCase):
    setUp=TestCeiling.setUp
    def test_cone(self):
        from sncandler.delay_capacity import cone_length
        g=np.diag([2.,4.,1.,2.])
        c=np.array([[1.,3.,-1.,0.],[-1.,-3.,-2.,-2.]])
        y=cone_length(g,c)
        np.testing.assert_allclose(y.upper,[np.sqrt(2.75),0.])
        np.testing.assert_allclose(y.lower,y.upper)
        self.assertTrue((y.weights>=0.).all())
        with self.assertRaises(ValueError):
            cone_length(np.array([[1.,.5],[.1,1.]])*1.e-16,[1.e-8,1.e-8])
    def test_order(self):
        import sncandler.delay_capacity as dc
        a=self.p
        m=dc.latent_moments(a,a.pr[:,None,:],self.K,self.s)
        sel=np.broadcast_to(np.array([1.,-1.])[None,:,None],(len(a.p),2,1))
        t=dc.ordered_length(m,sel,np.eye(4))
        r=dc.ordered_length(m,sel,np.eye(4)[::-1])
        np.testing.assert_allclose(t.upper,r.lower[:,::-1],atol=1.e-8)
        g=project(a,self.K,self.s).g
        self.assertTrue((np.max(t.upper,axis=1)**2<=g+1.e-8).all())
        # Independently enumerate every face of a six-generator cone.
        from itertools import product
        i,j=np.indices(self.K.shape).reshape(2,-1)
        x=np.column_stack([(j>=l)&(self.s[i]==s) for s in [0,1] for l in range(1,4)])
        w=np.sqrt(a.p[0,i]*self.K[i,j])
        mx=0.
        for on in product([False,True],repeat=6):
            mask=np.array(on)
            z=np.c_[self.F[i],x[:,mask]]
            b=np.linalg.lstsq(w[:,None]*z,w*a.r[0,i],rcond=1.e-10)[0]
            if np.all(b[self.F.shape[1]:]>=-1.e-8):
                mx=max(mx,np.linalg.norm((z@b)*w))
        np.testing.assert_allclose(mx,t.upper[0,0],atol=1.e-8)
if __name__=='__main__':unittest.main()


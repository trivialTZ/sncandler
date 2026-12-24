"""SYNTHETIC normalization, derivatives and analytic convolution checks."""
import unittest
import numpy as np
from scipy import stats
from scipy.integrate import quad
from sncandler.color_columns import column_terms
from sncandler.dustlaw import core_tail_logpdf


class TestColumns(unittest.TestCase):
    def test_one_sided_selection(self):
        for shape in (0,1,2):
            with np.errstate(all="raise"):
                lp,g,cdf,dcdf=column_terms([-np.inf,.1,np.inf],-.06,.04,.12,shape)
            np.testing.assert_array_equal(cdf[[0,2]],[0.,1.])
            np.testing.assert_array_equal(dcdf[[0,2]],0.)
            self.assertTrue(np.isneginf(lp[[0,2]]).all())
            self.assertTrue(np.isnan(g[[0,2]]).all())

    def test_narrow_response_at_red_end(self):
        # In this limit the Gaussian becomes a point, leaving just the positive column.
        for shape in (1,2):
            x=.235
            lp,g,cdf,_=column_terms(x,0.,1.e-8,.1,shape)
            ref=stats.gamma(shape,scale=.1/shape)
            self.assertAlmostEqual(lp,ref.logpdf(x),places=10)
            self.assertAlmostEqual(cdf,ref.cdf(x),places=10)
            self.assertAlmostEqual(g[0],shape/.1-(shape-1)/x,places=9)

    def test_exponential(self):
        c=np.linspace(-.28,.28,21)
        s=np.linspace(.01,.11,21)
        q=core_tail_logpdf(c,-.06,.041,.07,s,(-.30,.30))
        lp,g,F,G=column_terms(np.array([c*0.-.3,c,c*0.+.3]),-.06,np.hypot(.041,s),.07)
        np.testing.assert_allclose(lp[1]-np.log(F[2]-F[0]),q,atol=1.e-12)

    def test_gamma(self):
        for x in [-.15,-.06,.015,.245]:
            for t in [.011,.110]:
                lp,_,f,_=column_terms(x,-.06,.045,t,2)
                for pred,op in [(np.exp(lp),stats.norm.pdf),(f,stats.norm.cdf)]:
                    y=quad(lambda e: op(x-e,loc=-.06,scale=.045)*stats.gamma.pdf(e,2,scale=t/2.),0.,2.,epsabs=1.e-12)[0]
                    self.assertAlmostEqual(pred,y,places=9)

    def test_derivatives(self):
        c=np.linspace(-.295,.295,19)
        for shape in range(3):
            for tau in [.01,.04,.18]:
                p=np.array([-.07,np.log(.045),np.log(tau)])
                def compute(p):
                    return column_terms(c,p[0],*np.exp(p[1:]),shape)
                lp,g,f,h=compute(p)
                for k,d in enumerate(np.eye(3)*1.e-5):
                    u,v=compute(p+d),compute(p-d)
                    for j,a in [(0,g),(2,h)]:
                        np.testing.assert_allclose((u[j]-v[j])/2.e-5,a[:,k],rtol=2.e-6,atol=1.e-6)

    def test_small_column(self):
        """Down to a column of 1e-6 the density stays the Gaussian's (shifted by the column) and the score of log column
        goes to 0 instead of growing: checked against the convolution itself, summed at 60 Gauss-Laguerre nodes."""
        w,m=.045,-.05
        c=m+w*np.array([-3.,-1.,-.2,.4,1.5,4.])
        s,g=np.polynomial.laguerre.laggauss(60)
        for shape in (1,2):
            for t in (4.e-3,2.e-3,1.e-3,3.e-4,1.e-4,1.e-5,1.e-6):
                z=(c[:,None]-m-t/shape*s)/w
                n=stats.norm.pdf(z)*g*s**(shape-1)
                p=n.sum(1)
                q=np.stack([(n*z).sum(1)/w,(n*(z*z-1)).sum(1),(n*z*t/shape*s/w).sum(1)],-1)/p[:,None]
                h=np.stack([-p/w,-(n*z).sum(1),-(n*t/shape*s/w).sum(1)],-1)
                lp,score,f,k=column_terms(c,m,w,t,shape)
                np.testing.assert_allclose(lp,np.log(p/w),rtol=0,atol=1.e-10)
                np.testing.assert_allclose(score,q,rtol=1.e-9,atol=1.e-10)
                np.testing.assert_allclose(f,(stats.norm.cdf(z)*g*s**(shape-1)).sum(1),rtol=0,atol=1.e-12)
                np.testing.assert_allclose(k,h,rtol=1.e-9,atol=1.e-10)
        # SYNTHETIC colours without a column: no spurious maximum at a small column
        x=np.random.default_rng(0).normal(m,w,1000)
        gauss=column_terms(x,m,w,1.,0)[0].sum()
        gain=[column_terms(x,m,w,t,2)[0].sum()-gauss for t in (1.e-4,3.e-5,1.e-5,1.e-6)]
        self.assertLess(np.max(np.abs(gain)),.2)

    def test_bounds(self):
        for a in [(.0,.2,1),(.05,-.3,2),(.05,.1,3)]:
            with self.assertRaises(ValueError):
                column_terms(1.,2.,*a)


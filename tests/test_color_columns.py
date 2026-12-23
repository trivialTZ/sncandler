"""SYNTHETIC normalization, derivatives and analytic convolution checks."""
import unittest
import numpy as np
from scipy import stats
from scipy.integrate import quad
from sncandler.color_columns import column_terms
from sncandler.dustlaw import core_tail_logpdf


class TestColumns(unittest.TestCase):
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

    def test_bounds(self):
        for a in [(.0,.2,1),(.05,-.3,2),(.05,.1,3)]:
            with self.assertRaises(ValueError):
                column_terms(1.,2.,*a)


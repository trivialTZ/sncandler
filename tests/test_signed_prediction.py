"""Independent integrals for a noisy held-out flux with a signed response."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr, logsumexp

from sncandler import _massgrid as G


def direct(t,r,a):
    # Integrate over amplitude perturbations. Cut only negligible
    # marginal Gaussian mass in the absolute-error examples.
    lo = max(-t,-14.)
    cuts = [(a-x)/r-t for x in (-10.,-3.,0.,3.,10.)] if r else []
    f = lambda z: np.exp(-.5*z*z)*ndtr(a-r*(t+z))
    area = quad(f,lo,14.,points=[z for z in cuts if lo<z<14.],epsabs=1.e-13,epsrel=1.e-12)[0]
    return area/np.sqrt(2.*np.pi)+ndtr(-t)*ndtr(a-r*t)


@pytest.mark.parametrize("a", [-15., -2., -.1, 0., .02, .99, 7., 18.])
def test_signed_thresholds_and_rates_agree_at_moderate_probabilities(a):
    pairs = [(s,r) for s in [1.e-6,.1,.9,2.,6.,10.,22.,100.] for r in
             [-1.e5,-35.,-1.7,-.02,0.,1.e-6,.5,1.,15.,1.e4,a/s]]
    t,r = np.array(pairs).T
    low = G.predictive_logcdf(t,r,a)
    high = G.predictive_logcdf(t,-r,-a)
    assert np.all(low<=0.) and np.isfinite(low).all()
    np.testing.assert_allclose(np.logaddexp(low,high),0.,atol=2.e-12)
    want = [direct(x,y,a) for x,y in pairs]
    np.testing.assert_allclose(np.exp(low),want,rtol=2.e-12,atol=1.e-13)


@pytest.mark.parametrize("t,r,a", [
    (.1,1.,-14.),(5.,.1,-26.),(.1,-.5,-45.),(18.,2.,-28.),(100.,1.,-3.),
    (500.,1.,14.),(35.,1.,.5),(250.,.05,-16.),(.01,1.e4,-12.),(6.,400.,1.),
    (9.,150.,-10.),(.002,-22.,-62.),(8.,-1.e-4,-12.),(1.e-4,3.,-120.)
])
def test_extreme_events_match_scale_adjusted_scalar_integrals(t,r,a):
    # Scalar quadrature of the positive-amplitude contribution with
    # an independently optimized log scale and split at the maximum.
    from scipy.optimize import minimize_scalar
    logf = lambda x: float(-.5*(x-t)**2+log_ndtr(a-r*x))
    opt = minimize_scalar(lambda x:-logf(x),bounds=(0.,t+abs(a)+30.),method="bounded",
                          options={"xatol":1.e-13})
    x = opt.x if logf(opt.x)>logf(0.) else 0.
    k = logf(x)
    def half(sign):
        stop = min(64.,x) if sign<0 else 64.
        if not stop:
            return 0.
        width = stop
        while logf(x+sign*width) < k-75.:
            width *= .5
        edge = min(2.*width,stop)
        return edge*quad(lambda y:np.exp(logf(x+sign*edge*y)-k),0.,1.,
                         epsabs=2.e-12,epsrel=2.e-11)[0]
    pos = k+np.log(half(-1.)+half(1.))-.5*np.log(2.*np.pi)
    target = logsumexp([pos, log_ndtr(-t)+log_ndtr(a-r*t)])
    value = G.predictive_logcdf(np.array([t]),np.array([r]),a)
    assert value[0]==pytest.approx(target,abs=1.e-7)


def test_nearly_zero_and_infinite_response():
    for a in (-1200.,0.,1.,20.):
        got=G.predictive_logcdf([3.,3.,3.],[-np.inf,0.,np.inf],a)
        np.testing.assert_allclose(got,[0.,log_ndtr(a),-np.inf],rtol=1.e-13,atol=1.e-14)

"""SYNTHETIC. Apertures in subpixel, clipped and well sampled regimes."""
import numpy as np
import pytest
from scipy.integrate import quad

from sncandler import hostspec as H, measure as M


def reference(dx, dy, r):
    """Integrate a vertical slice of one pixel with an independent adaptive solver."""
    a, b = max(dx-.5, -r), min(dx+.5, r)
    if a >= b:
        return 0.
    def integrand(x):
        h = np.sqrt(max(0., r*r-x*x))
        return max(0., min(dy+.5,h) - max(dy-.5,-h))
    cuts = [0.]
    for y in (dy-.5,dy+.5):
        if abs(y)<r:
            t = np.sqrt(r*r-y*y)
            cuts.extend([-t,t])
    return quad(integrand, a, b, points=cuts, epsabs=2.e-13, epsrel=1.e-12)[0]


@pytest.mark.parametrize("r", [1.e-6,.02,.1,.499,.5,.71,1.,1.375,2.,5.,17.1,41.])
def test_total_area_and_reflection(r):
    side = int(np.ceil(r))+3
    n = 2*side+1
    for dx,dy in [(0.,0.),(.5,.5),(.44261,-.19373),(.25,0.)]:
        w,cov = H.circle_weights(n,n,side+dx,side+dy,r)
        assert np.all((w>=0.) & (w<=1.))
        assert w.sum()==pytest.approx(np.pi*r*r, rel=5.e-13, abs=1.e-23)
        assert 0. <= cov <= 1. and cov == pytest.approx(1., abs=6.e-13)
        b,_ = H.circle_weights(n,n,side-dy,side-dx,r)
        np.testing.assert_allclose(b[::-1,::-1].T,w,rtol=0.,atol=3.e-14)


@pytest.mark.parametrize("r", [.15,.83,1.44,3.183,6.,55.])
def test_fractional_pixel_integrals_near_axes_and_corners(r):
    rng = np.random.default_rng(789)
    for theta in np.r_[0.,np.pi/2.,rng.uniform(0.,2*np.pi,25)]:
        d = r+rng.uniform(-.6,.6)
        x,y = d*np.cos(theta),d*np.sin(theta)
        v,cov = H.circle_weights(1,1,x,y,r)
        assert v[0,0]==pytest.approx(reference(x,y,r),abs=2.e-12)
        assert cov==pytest.approx(v[0,0]/(np.pi*r*r),abs=1.e-12)


def test_exact_tangency_and_empty_exterior():
    for x,frac in [(-1.5,0.),(-.5,.5),(3.5,1.), (7.5,.5), (8.5,0.),(900.,0.)]:
        w,c=H.circle_weights(8,8,x,3.5,1.)
        assert c == pytest.approx(frac,abs=1.e-13)
        if not frac:assert not w.any()
    w,c=H.circle_weights(8,8,-.5,-.5,.25)
    assert c==pytest.approx(.25) and np.count_nonzero(w)==1
    w,c=H.circle_weights(8,8,-1.5+1.e-7,3.,1.)
    assert 0.<w.sum()<1.e-9


def test_explicit_sampling_and_invalid_inputs():
    w,c = H.circle_weights(11,11,5.,5.,.1,ss=10)
    assert w.sum()==pytest.approx(.04) and c==pytest.approx(.04/(.01*np.pi))
    for ss in (-1,0,2.5,True):
        with pytest.raises(ValueError,match="ss"):
            H.circle_weights(5,5,1.,1.,.5,ss=ss)
    for r in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError,match="radius"):
            H.circle_weights(8,8,3.,3.,r)
        with pytest.raises(ValueError,match="radius"):
            M.aperture_weights(r,0.)
    for sigma in (-1., np.inf, np.nan):
        with pytest.raises(ValueError,match="sigma"):
            M.aperture_weights(1.,sigma)
    for x in (np.nan,np.inf):
        with pytest.raises(ValueError, match="centre"):
            H.circle_weights(7,7,x,1.,1.)


@pytest.mark.parametrize("sigma", [0.,.12,.29,.9,2.1])
def test_local_colour_uses_the_same_area_before_convolution(sigma):
    for radius in (.02,.3,1.,2.45,7.):
        w,h = M.aperture_weights(radius,sigma,.28,-.41)
        assert w.sum()==pytest.approx(np.pi*radius**2,rel=2.e-12,abs=1.e-16)
        if sigma==0.:
            ref,_=H.circle_weights(2*h+1,2*h+1,h+.28,h-.41,radius)
            np.testing.assert_allclose(w,ref,rtol=0.,atol=1.e-14)


def test_local_flux_and_masked_area_remain_in_physical_units():
    d,v = np.full((7,7),3.), np.full((7,7),4.)
    r=.02
    f,s,m = M.local_flux(d,v,3.,3.,r,1.,0.,0.)
    assert f==pytest.approx(3*np.pi*r*r,abs=1.e-15) and m==0.
    assert s==pytest.approx(4*(np.pi*r*r)**2,abs=1.e-16)
    v[3,3]=0.
    f,s,m = M.local_flux(d,v,3.5,3.5,.3,1.,0.,0.)
    assert m==pytest.approx(.25)
    assert f==pytest.approx(3.*.75*np.pi*.3**2)
    assert s==pytest.approx(3*4*(.25*np.pi*.3**2)**2)

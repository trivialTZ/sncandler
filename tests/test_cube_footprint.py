"""SYNTHETIC. Spatial coverage, PSF smoothing and per-wavelength masks for local spectra."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from sncandler import hostspec as H, measure


class Linear:
    def __init__(self, scale):
        self.pixel_scale_matrix = np.diag([-scale, scale])/3600.

    def all_world2pix(self, u, v, origin):
        assert not origin
        return u,v


def cube(size=11, scale=1.):
    data=np.ones((4,size,size))
    return dict(data=np.ma.array(data,mask=False), var=np.ma.array(np.ones_like(data),mask=False),
                wave_vac=np.arange(5000.,5004.), instrument="MUSE",wcs=Linear(scale),unit=1.,
                frame_in="vacuum",fwhm=1.)


@pytest.mark.parametrize("x,y,r,s", [(0.,5.,.4,1.), (.7,4.,2.,.9), (.2,.1,3.,1.8),
                                     (7.3,8.6,1.,1.25), (5.,5.,3.2,.3), (5.,4.,1.,0.)])
def test_edge_loss_is_a_property_of_the_smoothed_aperture(x,y,r,s):
    a=cube()
    t=H.extract_aperture(a,x,y,r,s)
    original,_=H.circle_weights(71,71,30.+x,30.+y,r)
    p=gaussian_filter(original,measure._sampled_sigma(s),mode="constant",truncate=8.) if s else original
    w=p[30:41,30:41]
    assert t.attrs["coverage"]==pytest.approx(w.sum()/(np.pi*r*r),abs=1.e-11)
    assert t.attrs["coverage_geometric"]==pytest.approx(original[30:41,30:41].sum()/(np.pi*r*r),abs=1.e-11)
    assert t.attrs["psf_sigma_arcsec"]==s
    np.testing.assert_allclose(t.flux,w.sum(),rtol=1.e-10)
    np.testing.assert_allclose(t.ivar,1./(w*w).sum(),rtol=1.e-10)
    np.testing.assert_allclose(t.completeness,1.,rtol=1.e-12)
    np.testing.assert_allclose(t.fraction_retained,t.attrs["coverage"],rtol=1.e-12)
    assert (t.completeness<=1.).all() and (t.fraction_retained<=1.).all()


def test_masked_values_are_never_read_as_valid_spectra():
    a=cube()
    a["data"].data[1,5,5]=1.e20
    a["data"].mask[1,5,5]=True
    a["var"].mask[2,5,5]=True
    a["var"][3,5,5]=np.nan
    r=1.
    t=H.extract_aperture(a,5.,5.,r)
    np.testing.assert_allclose(t.flux,[np.pi]+[np.pi-1.]*3,atol=1.e-13)
    assert t.ivar.iloc[0]>0. and t.ivar.iloc[1:].eq(0.).all()
    np.testing.assert_allclose(t.completeness,[1.]+[1.-1./np.pi]*3,atol=1.e-13)
    np.testing.assert_allclose(t.fraction_retained,t.completeness)


def test_mask_and_loss_of_spatial_coverage_are_distinct():
    a=cube()
    a["var"].mask[0,5,0]=True
    t=H.extract_aperture(a,0.,5.,.4,1.)
    assert t.attrs["coverage_geometric"]==pytest.approx(1.)
    assert .69<t.attrs["coverage"]<.71
    assert t.ivar.iloc[0]==0. and t.completeness.iloc[0]<.95
    assert t.completeness.iloc[1]==pytest.approx(1.)
    np.testing.assert_allclose(t.fraction_retained,t.flux/(np.pi*.4**2),rtol=1.e-10)


@pytest.mark.parametrize("sigma",[.01,.2,.4,.8,1.,1.5])
def test_variance_of_the_added_gaussian_matches_requested_physical_scale(sigma):
    a=cube(41,.3)
    yy,xx=np.mgrid[-20:21,-20:21]
    a["data"][0]=xx*xx
    a["data"][1]=yy*yy
    t=H.extract_aperture(a,20.,20.,.1,.3*sigma)
    np.testing.assert_allclose(t.flux[:2]/t.flux.iloc[-1],sigma**2,atol=3.e-7)


@pytest.mark.parametrize("sigma", [-1.,np.nan,np.inf])
def test_bad_psf_cannot_silently_disable_smoothing(sigma):
    with pytest.raises(ValueError,match="psf_sigma_arcsec"):
        H.extract_aperture(cube(),5.,5.,1.,sigma)


@pytest.mark.parametrize("x,y", [(-15.,0.),(15.,0.),(100.,100.)])
def test_no_geometric_overlap_is_not_a_site(x,y):
    with pytest.raises(ValueError,match="outside"):
        H.extract_aperture(cube(),x,y,.5,5.)

@pytest.mark.parametrize("sigma", [1., np.nextafter(1.,0.), np.nextafter(1.,2.), 1.01, 1.12, 1.25, 1.5])
def test_smoothing_moment_is_continuous_near_one_pixel(sigma):
    x = np.arange(-16,17)
    s = measure._sampled_sigma(sigma)
    w = np.exp(-.5*(x/s)**2)
    assert w @ (x*x)/w.sum() == pytest.approx(sigma**2, rel=1.e-11)

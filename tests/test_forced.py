"""SYNTHETIC signed forced photometry with ignored pixels and unresolved neighbours."""
import numpy as np
import pytest


def pair(gap=2.1):
    y, x = np.indices((19, 21), float)
    x -= 10.
    y -= 9.
    p = np.array([np.exp(-.5*((x-d)**2+(y+.3*d)**2)/1.6**2) for d in (0.,gap)])
    p /= p.sum(axis=(1,2),keepdims=True)
    im = p[0]*128. - p[1]*21. + 1.7 + .015*x - .037*y
    iv = 2. + .05*(x+y)
    return im, iv, p, x, y


def test_signed_faint_neighbour_and_plane_with_holes():
    from sncandler import forced
    f,v,t,x,y=pair()
    f[3,4]=np.nan
    v[8,10]=0.
    f[8,10]=2.e8
    mask=np.zeros_like(f,bool)
    mask[10,12]=True
    f[mask]=-3.e6
    before=[u.copy() for u in (f,v,t,mask)]
    r=forced.solve(f,v,t,mask=mask,sky="plane",contrasts={"difference":[1.,-1.]})
    for a,b in zip((f,v,t,mask),before):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(r["flux"],[128.,-21.],atol=1.e-11)
    np.testing.assert_allclose(r["sky"],[1.7,.015,-.037],atol=1.e-12)
    good=np.isfinite(f)&(v>0.)&~mask
    X=np.stack([*t,np.ones_like(x),x,y])[:,good].T
    cov=np.linalg.inv(X.T @ (X*v[good,None]))[:2,:2]
    np.testing.assert_allclose(r["cov"],cov,rtol=2.e-12)
    np.testing.assert_allclose(r["err"],np.sqrt(cov.diagonal()),rtol=2.e-12)
    np.testing.assert_allclose(r["model"][good],f[good],atol=1.e-12)
    assert r["chi2"]<1.e-19 and r["dof"]==good.sum()-5 and r["rank"]==5
    assert r["total_flux"]==pytest.approx(107.)
    assert r["total_err"]==pytest.approx(np.sqrt(cov.sum()))
    assert r["contrasts"]["difference"]["flux"]==pytest.approx(149.)
    assert r["contrasts"]["difference"]["err"]==pytest.approx(np.sqrt(np.trace(cov)-2.*cov[0,1]))
    assert r["cov"][0,1]<0. and np.min(r["inflation"])>1.


def test_exactly_coincident_sources_leave_only_the_sum():
    from sncandler import forced
    f,v,t,*_=pair(0.)
    r=forced.solve(f,v,t,sky="plane",contrasts={"diff":[1.,-1.]})
    single=forced.solve(f,v,t[:1],sky="plane")
    assert r["rank"]==4 and r["dof"]==f.size-4
    assert np.isnan(r["flux"]).all() and np.isnan(r["err"]).all() and np.isnan(r["cov"]).all()
    assert np.isinf(r["inflation"]).all() and np.isinf(r["condition"])
    assert r["total_flux"]==pytest.approx(107.) and r["total_err"]==pytest.approx(single["err"][0])
    assert np.isnan(r["contrasts"]["diff"]["flux"]) and not r["identifiable"].any()
    assert r["chi2"]<1.e-19
    np.testing.assert_allclose(r["model"],f,atol=1.e-11)


def test_a_degenerate_pair_does_not_destroy_the_third_source():
    from sncandler import forced
    f,v,t,*_=pair()
    r=forced.solve(f,v,t[[1,0,1]],sky="plane",contrasts={"pair":[1.,0.,1.]})
    assert r["identifiable"].tolist()==[False,True,False]
    assert r["flux"][1]==pytest.approx(128.)
    assert r["contrasts"]["pair"]["flux"]==pytest.approx(-21.)
    assert np.isnan(r["cov"][0]).all() and np.isfinite(r["cov"][1,1])
    assert r["total_flux"]==pytest.approx(107.)
    s=forced.solve(f,v,np.stack([t[0],t[1],np.zeros_like(f)]),sky="plane")
    assert np.isnan(s["flux"][2]) and np.isnan(s["total_flux"])
    np.testing.assert_allclose(s["flux"][:2],[128.,-21.],atol=1.e-10)


def test_nearly_coincident_and_exactly_coincident_are_different():
    from sncandler import forced
    f,v,t,*_=pair(1.e-4)
    r=forced.solve(f,v,t,sky="plane")
    assert r["identifiable"].all() and r["condition"]>1.e4 and np.min(r["inflation"])>1.e4
    assert r["total_flux"]==pytest.approx(107.,abs=1.e-7)
    single=forced.solve(f,v,t[:1],sky="plane")
    assert r["total_err"]<1.2*single["total_err"]


def test_kernel_errors_match_explicit_noise_matrix_with_mask_and_edges():
    from scipy.signal import convolve2d
    from sncandler import forced
    rng=np.random.default_rng(7541)
    shape=(5,6)
    a=rng.uniform(.5,1.5,size=(2,*shape))
    a/=a.sum(axis=(1,2),keepdims=True)
    v=rng.uniform(.5,1.5,size=shape)
    v[1,3]=v[4,4]=0.
    f=a[0]*10.-a[1]*2.+.03
    K=np.asarray([[.07,0.,0.],[.23,.9,.05],[.12,.3,.04]])
    r=forced.solve(f,v,a,noise_kernel=K)
    good=v>0.
    X=np.array([*a,np.ones(shape)])[:,good].T*np.sqrt(v[good,None])
    B=np.linalg.pinv(X)[:2]
    n=shape[0]+2
    Z=np.eye(n*(n+1)).reshape(-1,n,n+1)
    A=np.stack([convolve2d(e,K,mode="valid")[good] for e in Z]).T
    np.testing.assert_allclose(r["cov"],B@A@A.T@B.T,rtol=1.e-11)
    np.testing.assert_allclose(r["flux"],[10.,-2.],atol=1.e-11)
    assert r["total_err"]==pytest.approx(np.sqrt((B@A@A.T@B.T).sum()))


def test_unit_conversion_and_no_sky():
    from sncandler import forced
    f,v,t,x,y=pair()
    f=f-1.7-.015*x+.037*y
    r=forced.solve(f,v,t,sky=None)
    q=forced.solve(f*.074,v/.074**2,t[::-1],sky=None)
    assert len(r["sky"])==0
    np.testing.assert_allclose(q["flux"],r["flux"][::-1]*.074,rtol=1.e-12)
    np.testing.assert_allclose(q["cov"],r["cov"][::-1,::-1]*.074**2,rtol=1.e-12)
    np.testing.assert_allclose(q["inflation"],r["inflation"][::-1],rtol=1.e-12)


def test_design_never_renormalizes_a_masked_or_cropped_source():
    from sncandler import forced
    f,v,t,*_=pair()
    r=forced.solve(f[9:,9:],v[9:,9:],t[:,9:,9:],sky="plane")
    np.testing.assert_allclose(r["flux"],[128.,-21.],atol=1.e-10)
    mask=t[0]>.02
    q=forced.solve(f,v,t,mask=mask,sky="plane")
    np.testing.assert_allclose(q["flux"],[128.,-21.],atol=1.e-10)


@pytest.mark.parametrize("failure", ["wrong_shape","two_dim","blank","tiny","mask","badkernel","even","empty","sky","nan","contrast","dup"])
def test_bad_inputs(failure):
    from sncandler import forced
    f,v,t,*_=pair()
    kw={}
    if failure=="wrong_shape":
        v=v[:-1]
    if failure=="two_dim":
        t=t[0]
    if failure=="blank":
        v*=0.
    if failure=="tiny":
        v*=0.
        v[0,:3]=1.
    if failure=="mask":
        kw["mask"]=np.zeros_like(f,int)
    if failure=="badkernel":
        kw["noise_kernel"]=np.zeros((1,1))
    if failure=="even":
        kw["noise_kernel"]=np.ones((4,5))
    if failure=="empty":
        t=t[:0]
    if failure=="sky":
        kw["sky"]="unknown"
    if failure=="nan":
        t[0,2,3]=np.nan
    if failure=="contrast":
        kw["contrasts"]={"bad":[1.,2.,3.]}
    if failure=="dup":
        kw["contrasts"]={"bad":[np.inf,0.]}
    with pytest.raises(ValueError):
        forced.solve(f,v,t,**kw)

def test_implicit_masks_are_respected_independently_of_explicit_mask():
    from sncandler import forced
    f,v,t,*_=pair()
    im=np.ma.array(f,mask=False)
    iv=np.ma.array(v,mask=False)
    im[8,11]=1.e7
    im.mask[8,11]=True
    im[9,15]=-1.e7
    iv.mask[9,15]=True
    extra=np.zeros_like(f,bool)
    extra[11,6]=True
    im[11,6]=3.e5
    r=forced.solve(im,iv,t,mask=extra,sky="plane")
    np.testing.assert_allclose(r["flux"],[128.,-21.],atol=1.e-11)
    assert r["dof"]==f.size-3-5
    with pytest.raises(ValueError):
        forced.solve(f,v,np.ma.masked_where(t>.02,t))


def test_render_point_psf_edge_and_small_extended_control():
    from sncandler import forced, morph
    psf=morph.moffat_psf(2.6,half=7)
    shape=(31,37)
    t=forced.templates(shape,psf,[(15.,17.),(0.,1.),(17.6,14.2,1.75,1.,.6,.4)])
    np.testing.assert_allclose(t[0,10:25,8:23],psf/psf.sum(),atol=2.e-13)
    np.testing.assert_allclose(t[1,:9,:8],psf[6:,7:]/psf.sum(),atol=2.e-13)
    assert t.shape==(3,*shape) and 0.<t[1].sum()<.9 and np.max(abs(t[1,-6:]))<1.e-12
    im=2.+13.*t[0]+22.*t[1]-1.*t[2]
    r=forced.solve(im,np.ones(shape),t)
    np.testing.assert_allclose(r["flux"],[13.,22.,-1.],atol=1.e-10)
    assert r["total_flux"]==pytest.approx(34.)


@pytest.mark.parametrize("profile", [(),(2.,),(np.nan,2.),(.5,3.,0.,1.,.8,1.),(1.,1.,.3,.4,.75,1.),
                                     (1.,1.,2.,9.,.75,1.),(1.,1.,2.,2.,0.,1.),(2.,3.,1.,1.,2.,0.),(2.,3.,1.,1.,.8,np.nan)])
def test_invalid_source_profile(profile):
    from sncandler import forced
    with pytest.raises(ValueError):
        forced.templates((10,11),np.ones((3,3)),[profile])


def test_long_range_psf_cannot_wrap_around_the_stamp():
    from sncandler import forced
    t=np.zeros((29,29))
    t[14,14]=1.
    t[14,1]=.02
    r=forced.templates((9,9),t,[(.0,1.)])
    assert r.sum()==pytest.approx(1./1.02)
    assert abs(r[0,1,-1])<1.e-12
    with pytest.raises(ValueError):
        forced.templates((10,12),t,[],pad=1.1)
    with pytest.raises(ValueError):
        forced.templates((10,12),t,[(4.,2.)],pad=1.1)

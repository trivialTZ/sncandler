"""SYNTHETIC reference frames. No network or external catalogue."""
from dataclasses import asdict

import numpy as np
import pytest

from sncandler import hostreview as R, hosts

Y, X = np.indices((121, 121))
A, B, SITE = (46., 60.), (65., 60.), (60., 86.)


def blob(p, width, amplitude=100):
    return amplitude * np.exp(-((X - p[0])**2 + (Y - p[1])**2) / (2 * width**2))


DISK = blob(A, 10) + blob(A, 4)
TWO = blob(A, 5) + blob(B, 4, 60)
POINT = blob(B, 4 / 2.355, 100)


def inspect(data, coords=(A, B), **kw):
    images = np.stack([data, data * .8]) if data.ndim == 2 else data
    args = dict(sn_xy=SITE, fwhm=4, bands="gr", transient_free=True)
    args.update(kw)
    return R.review(images, np.ones_like(images), coords, **args)


def test_two_extended_peaks_with_faint_saddle():
    r = inspect(TWO)
    assert r.pairs[0].relation == "two_peaks"
    assert r.pairs[0].bands == ("g", "r")
    for p in r.planes:
        assert [c.state for c in p.cores] == ["resolved", "resolved"]
        assert p.pairs[0].bridge.drop > 3
        assert p.site_links[0].state == "gap"
        assert p.pairs[0].a_residual.state == "resolved"
    assert asdict(r)["pairs"][0]["index"] == 1


def test_mirror_and_host_order():
    r = inspect(DISK)
    assert r.pairs[0].relation == "alternate_on_wing"
    assert r.planes[0].pairs[0].bridge.state == "light"
    assert abs(r.planes[0].pairs[0].b_residual.snr) < 1e-10
    assert inspect(DISK, (B, A)).pairs[0].relation == "selected_on_wing"
    assert inspect(DISK[:, ::-1], [(120 - x, y) for x, y in (B, A)]).pairs[0].relation == "selected_on_wing"


def test_a_point_is_never_declared_part_of_a_galaxy():
    r = inspect(DISK + POINT, (B, A))
    assert r.pairs[0].relation == "selected_compact"
    assert r.planes[0].pairs[0].a_residual.state == "compact"
    # A compact source in just one filter vetoes a smooth-parent interpretation.
    x = inspect(np.stack([DISK, DISK, DISK + POINT]), (B, A), bands="grz")
    assert x.pairs[0].relation == "conflict"
    assert inspect(np.stack([DISK, DISK]), (B, A), fwhm=[4, 20]).pairs[0].relation == "inconclusive"


def test_reference_required_at_site_and_mask_cannot_make_a_valley():
    r = inspect(DISK + 1.e5 * POINT, (B, A), sn_xy=B, transient_free=[False, True])
    assert r.planes[0].cores[0].state == "missing"
    assert r.planes[0].site_links[1].state == "missing"
    assert r.pairs[0].relation == "inconclusive"
    mask = (X == 55)
    for img in (TWO, TWO + mask * 1.e9):
        r = inspect(img, mask=mask)
        assert r.planes[0].pairs[0].bridge.state == "missing"
        assert r.pairs[0].relation == "inconclusive"


def test_empty_single_band_unresolved_and_outside():
    zero = np.zeros_like(X, dtype=float)
    r = R.review(TWO, np.ones_like(X), [A, B], sn_xy=SITE, fwhm=4)
    assert r.pairs[0].relation == "inconclusive"
    assert r.planes[0].pairs[0].relation == "two_peaks"
    assert inspect(zero).pairs[0].relation == "inconclusive"
    assert inspect(TWO, [A, (49, 60)]).pairs[0].relation == "unresolved"
    r = inspect(TWO, [A, B, (0, 0), (200, 200)])
    assert [p.relation for p in r.pairs] == ["two_peaks", "inconclusive", "inconclusive"]
    r = R.review(TWO, zero, [A], sn_xy=SITE, fwhm=4)
    assert not r.pairs and r.planes[0].cores[0].state == "missing"


def test_sky_noise_and_no_mutation():
    rng = np.random.default_rng(7325)
    im = TWO + rng.normal(size=X.shape)
    im[0] = np.nan
    v = np.ones_like(im)
    v[:3] = -1
    v[4] = np.inf
    im0, v0 = im.copy(), v.copy()
    def measure(f, w):
        return R.review(f, w, [A, B], sn_xy=SITE, fwhm=4).planes[0]
    p, q = measure(im, v), measure(7 * im - 50, v / 49)
    assert p.pairs[0].relation == q.pairs[0].relation == "two_peaks"
    assert p.cores[0].snr == pytest.approx(q.cores[0].snr)
    np.testing.assert_equal(im, im0)
    np.testing.assert_equal(v, v0)


@pytest.mark.parametrize("kw", [dict(fwhm=-1), dict(fwhm=np.nan), dict(fwhm=[4]), dict(bands="gg"),
                                dict(bands=["g"]), dict(transient_free="yes"), dict(mask=np.ones((3, 4), bool)),
                                dict(sn_xy=(np.nan, 3)), dict(coords=[]), dict(coords=[(1, np.inf)])])
def test_bad_input(kw):
    with pytest.raises(ValueError):
        inspect(TWO, **kw)


def test_cutout_wcs_and_decision_are_preserved():
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.crpix = [61., 61.]
    w.wcs.crval = [359.999, 65.]
    w.wcs.cdelt = [.0001, -.0001]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    g, h = [hosts.Galaxy(*p) for p in w.all_pix2world([B, A], 0)]
    hd = hosts.HostDecision("ok", "firm", 91., host=g, runner_up=h, others=[(.6, h)], p_host=.94)
    cut = dict(image=np.stack([DISK, DISK]), ivar=np.ones((2,) + X.shape), wcs=w, bands=list("rz"), xy=SITE)
    r = R.review_cutout(cut, hd, fwhm=[4, 4], transient_free=True)
    np.testing.assert_allclose(r.candidate_xy, [B, A], atol=1.e-7)
    assert r.pairs[0].relation == "selected_on_wing"
    assert hd.host is g and hd.klass == "firm" and hd.p_host == .94 and not hd.review_flags
    assert not R.review_cutout(cut, hd, fwhm=4, max_others=0).pairs
    with pytest.raises(ValueError):
        R.review_cutout(cut, hosts.HostDecision("no_host", "no_host", 0), fwhm=4)

def test_masked_outer_shape_and_unknown_epochs():
    p = inspect(TWO, sn_xy=(60., 74.), transient_free=False)
    assert p.pairs[0].relation == "inconclusive"
    assert p.planes[0].cores[1].state == "missing"
    assert p.planes[0].site_links[0].state == "missing"
    q = inspect(TWO, sn_xy=(60., 74.), transient_free=True)
    assert q.pairs[0].relation == "two_peaks"
    assert q.planes[0].site_links[0].state == "uncertain"

def test_missing_band_and_masked_data_do_not_vote():
    v = np.ones((3,) + Y.shape)
    v[1] = 0
    f = np.ma.array(np.stack([TWO, TWO, TWO]), mask=np.zeros_like(v, bool))
    f.mask[0, :, 55] = True
    r = R.review(f, v, [A, B], sn_xy=SITE, fwhm=4, bands="grz")
    assert [p.pairs[0].relation for p in r.planes] == ["inconclusive", "inconclusive", "two_peaks"]
    assert r.pairs[0].relation == "inconclusive"


def test_plot_uses_the_same_masks_and_sign():
    plt = pytest.importorskip("matplotlib.pyplot")
    args = dict(sn_xy=SITE, fwhm=4, mode="dark")
    fig = R.plot_pair(DISK + POINT, np.ones_like(X), [A, B], **args)
    try:
        fig.canvas.draw()
        v = fig.axes[1].images[0].get_array()
        assert v.mask[86, 60]
        assert v[60, 65] > 10 and v[60, 27] == pytest.approx(-v[60, 65])
    finally:
        plt.close(fig)
    with pytest.raises(ValueError):
        R.plot_pair(DISK, np.zeros_like(X), [A, B], **args)


def test_per_plane_psf_and_masks_are_not_shared():
    p = inspect(TWO, fwhm=[4, 5], mask=np.stack([X == 55, X == -1]))
    assert p.planes[1].fwhm == 5
    assert p.planes[1].pairs[0].relation == "two_peaks"
    assert p.pairs[0].relation == "inconclusive"
    with pytest.raises(ValueError):
        inspect(TWO, fwhm=1.5)
    with pytest.raises(ValueError):
        inspect(TWO, mask=np.ones_like(TWO))
    with pytest.raises(ValueError):
        R.review(TWO, X[0], [A, B], sn_xy=SITE, fwhm=4)

"""SYNTHETIC checks for a local effective PSF, including a direct leave-one-out calculation."""
import numpy as np
import pytest

from sncandler import morph


XY = np.array([(-50., -45.), (-30., 55.), (30., -40.), (50., 45.),
               (-35., 12.), (34., 3.), (-3., 46.), (11., -37.)])
SLOPE = np.array([.001, -.00027])


def calibration(xy=XY, noise=0., offset=0.):
    scales = np.exp(xy@SLOPE + noise + offset)
    return dict(star_xy=xy, scales=scales, n_stars=len(xy), fwhm_pix=2.4,
                psf=morph.moffat_psf(7.2, half=24), psf_oversample=3, psf_has_pixel=True)


def test_fitted_centres_follow_the_retained_widths():
    yy, xx = np.mgrid[:181, :181]
    xy = XY + 90.
    widths = 3. * np.exp(XY@SLOPE)
    widths[2] *= 1.8
    im = sum(1400.*morph._moffat(xx, yy, u, v, w, 3., .02, 0.)
             for (u, v), w in zip(xy, widths))
    positions = [(0., 0.), *list(xy + [.18, -.23]), xy[6], (np.nan, 3.)]
    cal = morph.star_psf(im, np.ones_like(im), positions, half=9, core=False, psf_oversample=3)
    k = [0, 1, 3, 4, 5, 6, 7]
    assert cal["n_stars"] == len(k) and cal["n_dropped"] == 1
    np.testing.assert_array_equal(cal["star_indices"], np.array(k)+1)
    np.testing.assert_allclose(cal["star_xy"], xy[k], atol=.005)
    np.testing.assert_allclose(cal["scales"]*cal["fwhm_pix"], widths[k], rtol=.01)
    # Losing the broad star also removes the south-east corner of the support.
    assert morph.local_psf(cal, 123., 82.)["status"] == "outside"
    assert morph.local_psf(cal, 110., 82.)["supported"]


@pytest.mark.parametrize("x,y", [(27., 0.), (-34., 24.), (50., 45.)])
def test_scale_in_detector_coordinates_and_support(x, y):
    c = calibration()
    p = morph.local_psf(c, x, y)
    s = np.exp(SLOPE@[x, y])
    assert p["supported"] and p["status"] == "ok"
    assert p["proposed_scale"] == pytest.approx(s)
    assert p["scale"] == pytest.approx(s)
    assert p["fwhm_pix"] == pytest.approx(2.4*s)
    assert p["psf_has_pixel"] and p["psf_oversample"] == 3
    assert p["loo_rms"] < 1.e-14
    np.testing.assert_allclose(p["gradient"], SLOPE)
    np.testing.assert_allclose(p["psf"], morph.scale_psf(c["psf"], s), atol=1.e-13)


def test_loo_plane_against_refitting():
    c = calibration(noise=np.random.default_rng(115).normal(0., .009, len(XY)))
    pos = np.array([28., 8.])
    out = morph.local_psf(c, *pos)
    train = np.log(c["scales"])
    design = np.c_[np.ones(len(XY)), XY]
    def rms(x):
        return np.mean(np.square(x))**.5
    held, flat, pred = [], [], []
    for j in range(len(XY)):
        keep = np.arange(len(XY)) != j
        coef = np.linalg.lstsq(design[keep], train[keep], rcond=None)[0]
        held.append(train[j]-design[j]@coef)
        flat.append(train[j]-train[keep].mean())
        pred.append(np.r_[1., pos]@coef)
    assert out["loo_rms"] == pytest.approx(rms(held))
    assert out["constant_rms"] == pytest.approx(rms(flat))
    assert out["common_rms"] == pytest.approx(rms(train))
    assert out["loo_range"] == pytest.approx(np.exp([min(pred), max(pred)]))
    assert out["supported"]
    shifted = dict(c, star_xy=XY*12.+1.e6)
    alt = morph.local_psf(shifted, *(pos*12.+1.e6))
    assert alt["scale"] == pytest.approx(out["scale"])


def unchanged(out, c, status):
    assert out["status"] == status
    assert out["scale"] == 1. and not out["supported"]
    np.testing.assert_allclose(out["psf"], c["psf"])
    assert not np.shares_memory(out["psf"], c["psf"])


@pytest.mark.parametrize("pos", [(49., -30.), (120., 120.), (50.001, 45.)])
def test_no_extrapolation_even_in_bounding_box(pos):
    c = calibration()
    p = morph.local_psf(c, *pos)
    unchanged(p, c, "outside")
    assert p["proposed_scale"] is None


def test_no_support_for_small_sample_and_singular_geometry():
    for xy, status in ((XY[:5], "too_few"), (XY*[1., 0.], "geometry"),
                       (XY*[1., 1.e-10], "geometry"),
                       (np.array([[i, float(i == 0)] for i in range(8)]), "geometry"),
                       (np.repeat(XY[:4], 2, axis=0), "geometry")):
        c = calibration(xy)
        unchanged(morph.local_psf(c, 1., 0.), c, status)


def test_prediction_must_be_stable_and_beat_both_baselines():
    c = calibration(noise=[.001, -.001, .002, -.002]*2)
    p = morph.local_psf(c, 0., 0.)
    unchanged(p, c, "unstable")
    assert p["loo_range"][0] < 1. < p["loo_range"][1]
    c = dict(c, scales=np.full(len(XY), 1.021))
    unchanged(morph.local_psf(c, 22., 4.), c, "no_gain")
    c["scales"] = np.exp([.01, .04, -.03, .02, -.01, -.02, .00, .01])
    unchanged(morph.local_psf(c, 0., 0.), c, "no_gain")


@pytest.mark.parametrize("edits", [
    dict(star_xy=XY.T), dict(scales=np.ones(7)), dict(scales=np.ones((8, 1))),
    dict(scales=np.zeros(8)), dict(scales=np.full(8, np.inf)), dict(star_xy=XY*np.nan),
    dict(n_stars=5), dict(fwhm_pix=np.nan), dict(psf_oversample=2.4),
    dict(psf_has_pixel=False), dict(psf=np.zeros((3, 3))),
    dict(star_xy=np.ma.masked_equal(XY, 11.)),
])
def test_bad_inputs(edits):
    with pytest.raises(ValueError):
        morph.local_psf(dict(calibration(), **edits), 15., 32.)


@pytest.mark.parametrize("x,y", [(None, 2.), (1., np.nan), (np.inf, 1.), ([10.], [12.])])
def test_malformed_targets(x, y):
    with pytest.raises(ValueError):
        morph.local_psf(calibration(), x, y)

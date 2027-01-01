"""SYNTHETIC point sources for PSF selection, with repeated and negative detections."""
import numpy as np
import pytest

from sncandler import morph


XY = np.array([(12.5, 12.8), (38.15, 37.6), (41.2, 12.4)])


def scene(strengths=(1., 1., 1.)):
    yy, xx = np.mgrid[:56, :56]
    im = 2.+sum(s*500*morph._moffat(xx, yy, x, y, 2.5, 3.5, 0., 0.)
                for (x, y), s in zip(XY, strengths))
    return im, np.full_like(im, 10.)


@pytest.mark.parametrize("core", [False, True])
@pytest.mark.parametrize("second", [12.51, 13.3, 14.9])
def test_one_star_in_two_different_stamps_is_one_calibrator(core, second):
    im, iv = scene()
    pair = [(12.49, 12.8), (second, 12.8)]
    assert morph.star_psf(im, iv, pair, half=8, core=core) is None
    assert morph.star_psf(im, iv, [*pair, XY[1]], half=8, core=core, min_stars=3) is None


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 1, 2, 0)])
def test_keep_closest_input_and_track_indices(order):
    im, iv = scene()
    points = np.array([(13.4, 12.8), *XY])[list(order)]
    # Two independent fits converge to the star in the first stamp.
    result = morph.star_psf(im, iv, iter(points), half=8)
    wanted = np.flatnonzero(np.array(order) != 0)
    assert result["n_stars"] == 3
    np.testing.assert_array_equal(result["star_indices"], wanted)
    np.testing.assert_allclose(result["star_xy"], points[wanted], atol=1.e-4)
    np.testing.assert_allclose(result["scales"], np.ones(3), atol=1.e-4)
    assert result["fwhm_pix"] == pytest.approx(2.5, abs=1.e-4)


@pytest.mark.parametrize("core", [True, False])
def test_reject_negative_images_of_stars_before_combining_widths(core):
    im, iv = scene((-1., -1., -1.))
    assert morph.star_psf(im, iv, XY, half=8, core=core) is None
    im, iv = scene((1., -1., 1.))
    result = morph.star_psf(im, iv, XY, half=8, core=core)
    assert result["n_stars"] == 2
    np.testing.assert_array_equal(result["star_indices"], [0, 2])
    np.testing.assert_allclose(result["star_xy"], XY[[0, 2]], atol=1.e-4)


def test_invalid_core_at_refined_position():
    im, iv = scene()
    # Valid at the requested centre, masked at the fitted centre.
    iv[13, 10:12] = 0.
    assert morph.star_psf(im, iv, [(14.1, 12.8), XY[1]], half=8) is None


@pytest.mark.parametrize("keyword,value", [("min_stars", 0), ("min_stars", True), ("min_stars", 2.4),
                    ("half", 1), ("stamp_half", 0), ("max_dev", np.nan), ("floor", -1.)])
def test_invalid_limits_do_not_supply_calibrators(keyword, value):
    im, iv = scene()
    with pytest.raises(ValueError, match=keyword):
        morph.star_psf(im, iv, XY, **{"half":8, keyword:value})


def test_inconsistent_detector_grids():
    im, iv = scene()
    with pytest.raises(ValueError, match="image"):
        morph.star_psf(im, iv[:-2], XY, half=8)

@pytest.mark.parametrize("stage", ["common", "width"])
def test_recheck_the_joint_fit_and_individual_widths(monkeypatch, stage):
    original = morph.least_squares
    once = True

    def move_or_fail(fun, p0, **kw):
        nonlocal once
        q = original(fun, p0, **kw)
        if once and stage == "common" and len(p0) == 10:
            q.x[4] = 0.1  # fitted core has walked to the boundary
            once = False
        if once and stage == "width" and len(p0) == 3 and "loss" not in kw:
            q.success = False
            once = False
        return q

    monkeypatch.setattr(morph, "least_squares", move_or_fail)
    im, iv = scene()
    p = morph.star_psf(im, iv, XY, half=8)
    assert not once
    assert p["n_stars"] == 2
    np.testing.assert_array_equal(p["star_indices"], [1, 2])
    np.testing.assert_allclose(p["star_xy"], XY[1:], atol=1.e-4)
    np.testing.assert_allclose(p["scales"], np.ones(2), atol=1.e-4)


def test_old_calibration_can_have_same_star_in_adjacent_stamps():
    xy = np.array([(1., 1.), (1.00001, .99999), (0., 15.), (19., 0.), (25., 25.), (22., 13.)])
    cal = dict(star_xy=xy, scales=np.exp(xy@[.002, .001]), n_stars=len(xy), fwhm_pix=2.4,
               psf=morph.moffat_psf(2.4, half=12), psf_oversample=1, psf_has_pixel=True)
    out = morph.local_psf(cal, 20., 11.)
    assert not out["supported"] and out["status"] == "geometry"

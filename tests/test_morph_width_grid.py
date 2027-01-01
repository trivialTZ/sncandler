"""SYNTHETIC PSF scale scans, including nonuniform grids and negative controls."""
import numpy as np
import pytest

from sncandler import morph


GRID = [.81, .93, 1., 1.07, 1.11, 1.17, 1.30]
CENTRES = [(12., 12.)]


def scan(points=CENTRES, scales=GRID, sign=1., **kw):
    p = morph.moffat_psf(2.9, half=12)
    img = 3. + sign*650.*morph.scale_psf(p, 1.075)
    return morph.psf_scale_from_stars(img, np.full_like(img, 16.), p, points, scales=scales,
                                       return_err=True, half=8, **kw)


@pytest.mark.parametrize("factory", [tuple, list, np.asarray, iter])
def test_single_pass_grid_for_all_sources(factory):
    result, err = scan(CENTRES*2, factory(GRID))
    np.testing.assert_allclose(result, [1.075]*2, rtol=0., atol=.003)
    assert np.isfinite(err).all() and (err > 0.).all()
    assert result[0] == result[1] and err[0] == err[1]


@pytest.mark.parametrize("grid", [[.9, 1.], [1., .9, 1.1], [.8, .8, .9], [0., .9, 1.1], [.7, np.nan, 1.2],
                                  [.75, np.inf, 1.2], [[.9, 1., 1.1]], [.7, True, 1.1], [], None,
                                  np.ma.array(GRID, mask=[0, 1, 0, 0, 0, 0, 0])])
def test_invalid_scale_grid_rejected(grid):
    with pytest.raises(ValueError, match="scales"):
        scan(scales=grid)


def test_bad_positions_keep_row_alignment():
    pts = [(np.nan, 12.), *CENTRES, (None, 10.), (13., np.inf), (.1, .2)]
    result, err = scan(iter(pts), scales=np.array(GRID))
    np.testing.assert_array_equal(np.isfinite(result), [False, True, False, False, False])
    np.testing.assert_array_equal(np.isfinite(err), np.isfinite(result))
    p = np.ma.array(CENTRES*2, mask=[[0, 1], [0, 0]])
    result, err = scan(p, scales=np.array(GRID))
    assert np.isnan(result[0]) and np.isnan(err[0]) and np.isfinite(result[1])


def test_no_width_from_negative_calibration_peak():
    result, err = scan(scales=np.asarray(GRID), sign=-1.)
    assert np.isnan(result).all() and np.isnan(err).all()


def test_width_is_undefined_at_endpoint():
    result, err = scan(scales=np.array([.7, .8, .9]))
    assert np.isnan(result).all() and np.isnan(err).all()


def test_width_rejects_unconverged_neighbour(monkeypatch):
    original = morph.least_squares
    calls = 0

    def fail_one(*a, **kw):
        nonlocal calls
        q = original(*a, **kw)
        calls += 1
        if calls == 3:
            q.success = False
        return q

    monkeypatch.setattr(morph, "least_squares", fail_one)
    result, err = scan(scales=np.asarray(GRID))
    assert np.isnan(result).all() and np.isnan(err).all()


def test_wrong_shape_before_stamp_extraction():
    p = morph.moffat_psf(3., half=12)
    with pytest.raises(ValueError, match="image"):
        morph.psf_scale_from_stars(p, np.ones((31, 30)), p, CENTRES, half=8, scales=np.array(GRID))

def test_stellar_calibrator_with_missing_position_is_skipped():
    yy, xx = np.mgrid[:52, :52]
    stars = [(12.5, 12.8), (38.15, 37.6)]
    image = sum(600*morph._moffat(xx, yy, x, y, 2.8, 3.4, 0., 0.) for x,y in stars)
    xy = [(None, 12.), stars[0], np.ma.array(stars[1], mask=[True, False]), stars[1]]
    cal = morph.star_psf(image, np.ones_like(image), xy, half=8)
    np.testing.assert_array_equal(cal["star_indices"], [1,3])


@pytest.mark.parametrize("name,value", [("max_dev", "missing"), ("floor", 1j)])
def test_bad_weight_settings(name, value):
    p = morph.moffat_psf(3., half=12)
    with pytest.raises(ValueError, match=name):
        morph.star_psf(p, np.ones_like(p), CENTRES, half=8, **{name:value})


def test_steady_sky_has_no_stellar_scale():
    p = morph.moffat_psf(3., half=12)
    width = morph.psf_scale_from_stars(np.full_like(p, 13.), np.ones_like(p), p, CENTRES,
                                      half=8, scales=GRID)
    assert np.isnan(width[0])

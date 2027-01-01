"""SYNTHETIC tests of star-derived effective PSFs and detector sampling in cutouts."""
import numpy as np
import pytest

from sncandler import imphot, morph


def stars():
    yy, xx = np.mgrid[:85, :85]
    positions = [(18.15, 16.3), (62.73, 17.1), (20.42, 65.85), (66.3, 62.42)]
    im = sum(1200*morph._moffat(xx, yy, x, y, 2.4, 3.5, .04, -.02) for x, y in positions)
    return im+2., np.full_like(im, 100.), positions


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("core", [True, False])
def test_effective_psf_finer_sampling(k, core):
    im, iv, xy = stars()
    kw = dict(stamp_half=12, half=8, core=core)
    base = morph.star_psf(im, iv, xy, **kw)
    fine = morph.star_psf(im, iv, xy, **kw, psf_oversample=k)
    assert fine["psf_has_pixel"] is True and fine["psf_oversample"] == k
    assert fine["psf"].shape == (24*k + 1,)*2
    assert fine["psf"].sum() == pytest.approx(1.)
    assert fine["fwhm_pix"] == pytest.approx(base["fwhm_pix"], abs=1.e-9)
    assert fine["fwhm_pix"] == pytest.approx(2.4, abs=.002)
    assert max(fine["phase_resultant"]) < .9
    # Native samples must be evaluations of the same fitted function.
    pick = fine["psf"][::k, ::k]
    np.testing.assert_allclose(pick/pick.sum(), base["psf"], atol=1.e-12)
    y, x = np.mgrid[-12*k:12*k+1, -12*k:12*k+1]/k
    truth = morph._moffat(x, y, 0., 0., 2.4, 3.5, .04, -.02)
    np.testing.assert_allclose(fine["psf"], truth/truth.sum(), atol=5.e-6)


def test_duplicate_centres_do_not_add_independent_information():
    im, iv, xy = stars()
    assert morph.star_psf(im, iv, [xy[0], xy[0]], half=8) is None
    p = morph.star_psf(im, iv, xy + [xy[0]], half=8)
    assert p["n_stars"] == 4


def test_bad_coordinates_skipped_and_insufficient_phase_reported():
    yy, xx = np.mgrid[:64, :64]
    xy = np.array([(15.1, 15.7), (48.1, 48.7)])
    im = sum(500*morph._moffat(xx, yy, x, y, 2.4, 3.5, .0, .0) for x, y in xy)
    p = morph.star_psf(im, np.ones_like(im), [*xy, (np.nan, 4.)], half=8, psf_oversample=3)
    assert p["n_stars"] == 2
    assert min(p["phase_resultant"]) > .99


@pytest.mark.parametrize("k", [0, -1, 1.5, True, np.nan])
def test_invalid_star_grid_rejected(k):
    im, iv, xy = stars()
    with pytest.raises(ValueError, match="psf_oversample"):
        morph.star_psf(im, iv, xy, psf_oversample=k)
    with pytest.raises(ValueError, match="psf_oversample"):
        morph.Band(im, iv, np.ones((1, 1)), psf_oversample=k)


def test_masked_psf_data_not_unmasked():
    p = np.ma.array(np.ones((7, 7)), mask=False)
    p[3, 3] = 1.e8
    p.mask[3, 3] = True
    with pytest.raises(ValueError, match="PSF"):
        morph.scale_psf(p, 1.)
    with pytest.raises(ValueError, match="PSF"):
        morph.Band(np.ones((9, 9)), np.ones((9, 9)), p)


def cut(monkeypatch):
    image = np.ones((2, 51, 51))
    base = dict(image=image, ivar=image, bands=list("gr"), pixscale=.25, layer="ls-dr10", xy=(25., 25.), wcs=None)
    monkeypatch.setattr(imphot, "legacy_cutout", lambda *a, **kw: base)
    monkeypatch.setattr(imphot, "legacy_psf", lambda *a, **kw: pytest.fail("native PSF requested"))
    monkeypatch.setattr(imphot, "stars_to_mask", lambda *a, **kw: ([], [], []))
    monkeypatch.setattr(morph, "segment_mask", lambda *a, **kw: (np.zeros((51, 51), bool), None))
    log = {}
    def mask(*a, **kw):
        log["seeing"] = a[5]
        return np.zeros((51, 51), bool)

    def fit(ims, ivs, psfs, *a, **kw):
        log.update(psfs=psfs, kw=kw)
        return dict(status="ok", flags=[])

    monkeypatch.setattr(morph, "catalogue_mask", mask)
    monkeypatch.setattr(morph, "fit_sersic", fit)
    return log


def test_masking_uses_detector_width_for_a_given_fine_model(monkeypatch):
    log = cut(monkeypatch)
    p = morph.moffat_psf(9., half=30)
    morph.from_legacy(0., 0., bands="gr", catalogue=[], psfs={"r": p},
                      psf_oversample=3, psf_has_pixel=False)
    assert log["seeing"] == pytest.approx(.75, abs=.02)
    assert log["kw"]["psf_has_pixel"] is False


@pytest.mark.parametrize("kw", [dict(psf="viewer", psf_oversample=3), dict(psf_has_pixel=False),
                                 dict(psf="unknown"), dict(psf_oversample=0)])
def test_unavailable_model_rejected_before_fetch(monkeypatch, kw):
    monkeypatch.setattr(imphot, "legacy_cutout", lambda *a, **kw: pytest.fail("fetch"))
    with pytest.raises(ValueError, match="PSF|psf"):
        morph.from_legacy(0., 0., bands="gr", catalogue=[], **kw)


def test_missing_fine_model_is_never_filled_at_the_wrong_scale(monkeypatch):
    log = cut(monkeypatch)
    p = morph.moffat_psf(9., half=30)

    def from_stars(*args, **kw):
        assert kw["psf_oversample"] == 3
        return {"g": p}, {"g": dict(width_sd=.04, psf_oversample=3)}

    monkeypatch.setattr(morph, "psf_from_stars", from_stars)
    d = morph.from_legacy(0., 0., bands="gr", catalogue=[], psf_oversample=3)
    assert d["bands_used"] == "g" and d["psf_source"] == "stars"
    assert any("oversampled" in v and "r" in v for v in d["flags"])
    assert log["kw"]["psf_oversample"] == 3
    assert d["psf_fwhm_err"] == pytest.approx(.04)
    assert log["seeing"] == pytest.approx(.75, abs=.02)


def test_no_fine_models_returns_an_explicit_failure(monkeypatch):
    cut(monkeypatch)
    monkeypatch.setattr(morph, "psf_from_stars", lambda *a, **kw: ({}, {}))
    d = morph.from_legacy(0., 0., bands="gr", catalogue=[], psf_oversample=3)
    assert d["status"] == "failed"
    assert any("oversampled" in v for v in d["flags"])

@pytest.mark.parametrize("which", ["image", "ivar", "mask"])
def test_masked_elements_do_not_leak_through_band(which):
    im = np.ma.array(np.ones((11, 11)), mask=False)
    iv = im.copy()
    mask = np.ma.array(np.zeros((11, 11), bool), mask=False)
    {"image": im, "ivar": iv, "mask": mask}[which].mask[3, 5] = True
    psf = np.ones((1, 1))
    b = morph._bands(im, iv, psf, mask, 1, True, "fourier")[0]
    assert b.ivar[3, 5] == 0. and b.data[3, 5] == 0.
    if which != "mask":
        direct = morph.Band(im, iv, psf)
        assert direct.ivar[3, 5] == 0. and direct.data[3, 5] == 0.


def test_pixel_convention_is_boolean():
    im = np.ones((11, 11))
    with pytest.raises(ValueError, match="psf_has_pixel"):
        morph.Band(im, im, im, psf_has_pixel="False")
    band = morph.Band(im, im, im)
    with pytest.raises(ValueError, match="psf_has_pixel"):
        band.set_psf(im, psf_has_pixel=0.4)


def test_fwhm_rejects_masked_psf():
    p = np.ma.array(np.ones((7, 7)), mask=False)
    p.mask[2, 2] = True
    with pytest.raises(ValueError, match="PSF"):
        morph.psf_fwhm(p)

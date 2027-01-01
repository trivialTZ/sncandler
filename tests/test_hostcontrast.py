"""SYNTHETIC registered images with known components and known masks."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS

from sncandler import hostcontrast as C, hostrank, hosts


Y, X = np.indices((101, 101))
A, B = (54., 50.), (66., 50.)
SITE = (50., 50.)
IV = np.ones((3, 101, 101))


def light(pos, sigma=6., height=70.):
    return height * np.exp(-.5 * ((X - pos[0])**2 + (Y - pos[1])**2) / sigma**2)


def cube(image):
    return np.stack([image, image * .82, image * 1.12])


def ranking(flag="blend_dominated", grade="doubtful", with_z=False):
    ra = 11.
    t = pd.DataFrame(dict(ra=[ra + 1/3600, ra + 4/3600], dec=0., type=["REX", "EXP"],
                          shape_r=[.5, 1.4], shape_e1=0., shape_e2=0., flux_r=[.4, 150.],
                          flux_z=[.4, 150.], flux_g=[.4, 150.], fracflux_r=[2., .15], ls_id=[2, 3]))
    g = hosts.Galaxy(t.ra.iat[0], 0., catalog="LS", type="REX", families={"DLR"})
    d = hosts.HostDecision("ok", grade, 3., g, p_host=.55)
    if flag:
        d.require_review(flag, "test")
    if with_z:
        d.evidence["z"] = .05
    return hostrank.rank(ra, 0., hosts.candidates_from_tractor(t), d)


def frame(im):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [11., 0.]
    w.wcs.crpix = [51., 51.]
    w.wcs.cdelt = [.25 / 3600, .25 / 3600]
    return dict(image=cube(im), ivar=IV.copy(), bands="grz", fwhm=4., xy=SITE, wcs=w)


def search(im, **options):
    kw = dict(radius=32, sn_xy=SITE, bands="grz", transient_free=True, fwhm=4)
    kw.update(options)
    return C.peaks(im, IV.copy(), SITE, **kw)


def test_blind_recovery_beneath_a_bright_wing():
    pos = (59., 50.)
    data = cube(light(SITE) + light(pos, 2.2, 6.))
    saved = data.copy()
    # No coordinate for the fainter member is given to the search.
    peaks = search(data)
    assert len(peaks) == 1
    assert peaks[0].xy == pytest.approx(pos, abs=.05)
    assert peaks[0].method == "reflected" and set(peaks[0].bands) == set("grz")
    assert peaks[0].strength > 3
    assert not search(data, radius=8.)
    assert np.array_equal(data, saved)
    rev = search(data[:, :, ::-1])
    assert len(rev) == 1 and rev[0].xy == pytest.approx((41, 50), abs=.05)


def test_direct_and_mirrored_peaks_not_counted_twice():
    data = cube(light(SITE, 4) + light((71., 52.), 3., 20))
    peaks = search(data)
    assert len(peaks) == 1 and peaks[0].method == "direct"
    assert peaks[0].xy == pytest.approx((71, 52), abs=.05)


def test_smooth_halo_and_uneven_sky_alone():
    background = .1 * X - .25 * Y
    data = cube(light(SITE) + background)
    assert not search(data)
    result = C.compare(data, IV, [(57., 50.), SITE], sn_xy=(35, 50), bands="grz",
                       fwhm=4, transient_free=True)
    assert result.reason == "alternative_light" and not result.both_distinct
    assert abs(result.planes[0].selected.residual) < .1


def test_masked_site_and_one_band_artifacts():
    im = cube(light(SITE))
    im[0] += light((59., 50.), 2, 80)
    assert not search(im)
    im = cube(light(SITE) + light((59., 50.), 2, 20))
    hole = (X - 59)**2 + (Y - 50)**2 < 8**2
    assert not search(im, mask=hole)
    assert not search(im, sn_xy=(59, 50), transient_free=False)
    assert not search(np.ma.array(im, mask=np.broadcast_to(hole, im.shape)))
    mask = np.zeros_like(im, bool)
    mask[:2] = hole
    assert not search(im, mask=mask)


def test_blend_review_keeps_catalogue_order_and_hides_transient():
    r = ranking()
    assert r.reviewable and r.reason == "protected" and r.choice == r.original
    f = frame(light(B))
    v = C.review_cutout(f, r)
    assert v.reason == "reflected_light" and v.proposed_index == 1
    assert v.supporting_bands == ("g", "r", "z")
    assert v.proposed_radec == r.positions[1] and v.candidate_radec == r.positions
    assert np.isnan(v.planes[0].selected.peak)
    assert all(not p.transient_free for p in v.planes)
    f["image"][:, (X-50)**2 + (Y-50)**2 <= 8**2] = 1.e8
    t = C.review_cutout(f, r)
    assert t.proposed_radec == v.proposed_radec
    assert t.planes[0].alternative.peak == v.planes[0].alternative.peak
    assert r == ranking()


def test_distinct_faint_core_veto_and_missing_epochs():
    f = frame(light(B) + light(A, 2.6, 13.))
    f.update(mjd_start=55000., mjd_end=[56000., 56000., np.nan])
    v = C.review_cutout(f, ranking(), before_mjd=57000.)
    assert v.reason == "two_cores" and v.both_distinct and v.proposed_radec is None
    assert [p.transient_free for p in v.planes] == [True, True, False]
    assert np.isnan(v.planes[2].selected.peak)
    # A band touching the cutoff is still masked.
    assert not any(p.transient_free for p in C.review_cutout(f, ranking(), before_mjd=56000.).planes)


@pytest.mark.parametrize("kw", [dict(flag="stellar_overlap"), dict(flag="unfitted_gaia"),
                                dict(with_z=True), dict(flag=None, grade="firm"),
                                dict(flag=None, grade="fair")])
def test_protected_evidence_is_never_reassigned(kw):
    r = ranking(**kw)
    assert not r.reviewable
    assert C.review_cutout(frame(light(B)), r).proposed_index is None


def test_empty_data_and_bad_registration():
    r = ranking()
    f = frame(light(B))
    assert C.review_cutout(f, replace(r, gap=.1)).proposed_index is None
    assert C.review_cutout(f, replace(r, positions=())).reason == "no_pair"
    f["ivar"][:2] = 0
    assert C.review_cutout(f, r).proposed_index is None
    f["xy"] = (52, 50)
    with pytest.raises(ValueError, match="same event"):
        C.review_cutout(f, r)


def test_outside_and_unresolved():
    kw = dict(sn_xy=SITE, fwhm=4, bands="grz")
    for a, reason in [((-5, 50), "outside_cutout"), ((65, 50), "insufficient_resolution")]:
        x = C.compare(cube(light(B)), IV, [a, B], **kw)
        assert x.reason == reason and not x.both_distinct
    x = C.compare(light(B), IV[0], [A, B], sn_xy=SITE, fwhm=4)
    assert x.reason == "single_band" and x.proposed_index is None
    with pytest.raises(ValueError):
        C.compare(cube(light(B)), IV, [A], **kw)


@pytest.mark.parametrize("kw", [dict(radius=0), dict(radius=np.inf), dict(radius="2"), dict(bands="grG"),
                                dict(sn_xy=(2, -1)), dict(fwhm=55), dict(transient_free=1)])
def test_invalid_search_inputs(kw):
    with pytest.raises(ValueError):
        search(cube(light(SITE)), **kw)

def test_bright_unrelated_core_does_not_get_a_vote():
    # A bright, narrow profile dies out before the reflected event position.
    f = frame(light(B, sigma=3., height=200))
    r = ranking()
    z = C.review_cutout(f, r)
    assert all(p.alternative.supported for p in z.planes)
    assert z.proposed_index is None and z.reason == "insufficient_support"
    # Only one of three filters has enough extended light.
    f["image"][0] = light(B)
    z = C.review_cutout(f, r)
    assert z.proposed_radec is None and z.supporting_bands == ("g",)


def test_prior_outside_physical_gate_is_unchanged():
    r = ranking()
    lead, other = r.ranked
    for candidate in (replace(lead, softened_dlr=7), replace(lead, blend=np.nan),
                      replace(lead, kind="PSF"), replace(lead, score=other.score)):
        invalid = replace(r, ranked=(candidate, other))
        assert C.review_cutout(frame(light(B)), invalid).proposed_index is None


def test_repeated_nearer_wings_when_the_site_is_masked():
    r = ranking()
    p, q = r.ranked
    # Put the event outside B, 1.25 arcsec from B and 4.25 arcsec from A.
    r = replace(r, ranked=(replace(p, sep_arcsec=1.25), replace(q, sep_arcsec=4.25)),
                site_radec=(11. + 5.25/3600, 0.))
    f = frame(light(B, sigma=4.))
    f["xy"] = (71., 50.)
    z = C.review_cutout(f, r)
    assert z.reason == "nearer_light" and z.proposed_index == 1
    assert all(np.isnan(p.alternative.peak) for p in z.planes)
    f["ivar"][:2] = 0.
    assert C.review_cutout(f, r).proposed_index is None


def test_two_cores_require_support_in_the_same_filters():
    f = frame(light(B) + light(A, 2.6, 13.))
    f["image"][0] = light(B)
    f["image"][1] = light(A, 2.6, 13.)
    f.update(mjd_start=55000., mjd_end=56000.)
    z = C.review_cutout(f, ranking(), before_mjd=57000.)
    assert not z.both_distinct and z.proposed_index is None
    assert z.reason == "selected_core"

def test_catalogue_lead_preserves_the_pre_image_comparison():
    r = ranking()
    assert C.catalogue_lead(r) == r.positions[1]
    assert C.review_cutout(frame(light(B, sigma=3., height=200)), r).proposed_radec is None
    assert C.catalogue_lead(r) == r.positions[1] and r.choice == r.positions[0]
    assert C.catalogue_lead(ranking(with_z=True)) is None
    assert C.catalogue_lead(replace(r, gap=np.log(4))) is None
    assert C.catalogue_lead(replace(r, positions=())) is None
    with pytest.raises(ValueError):
        C.catalogue_lead(None)


def test_dated_search_recovers_weak_site_only_in_verified_filters():
    site = (59., 50.)
    f = frame(light(SITE) + light(site, 2.2, 6.))
    f.update(xy=site, mjd_start=54000., mjd_end=[55000., 56000., 57000.])
    assert not C.peaks_cutout(f, SITE, radius=32)
    assert not C.peaks_cutout(f, SITE, radius=32, before_mjd=56000.)
    peaks = C.peaks_cutout(f, SITE, radius=32, before_mjd=57000.)
    assert len(peaks) == 1 and peaks[0].bands == ("g", "r")
    assert peaks[0].method == "reflected" and peaks[0].xy == pytest.approx(site, abs=.05)
    f["mask"] = np.zeros_like(IV, dtype=bool)
    f["mask"][0, :, 54:64] = True
    assert not C.peaks_cutout(f, SITE, radius=32, before_mjd=57000.)


def test_search_never_trusts_missing_metadata_under_a_mask():
    site = (59., 50.)
    f = frame(light(SITE) + light(site, 2.2, 6.))
    f.update(xy=site, mjd_start=54000., mjd_end=np.ma.array([55000.]*3, mask=[1, 1, 0]))
    assert not C.peaks_cutout(f, SITE, radius=32, before_mjd=57000.)
    f["mjd_end"] = 55000.
    assert not C.peaks_cutout(f, SITE, radius=32, before_mjd=np.ma.array(57000., mask=True))
    del f["mjd_start"]
    assert not C.peaks_cutout(f, SITE, radius=32, before_mjd=57000.)


def test_unknown_band_cleanliness_cannot_certify_a_site_peak():
    site = (59., 50.)
    flags = np.ma.array([True, True, True], mask=[True, True, False])
    data = cube(light(SITE) + light(site, 2.2, 6.))
    assert not search(data, sn_xy=site, transient_free=flags)
    with pytest.raises(ValueError, match="fwhm"):
        search(data, fwhm=np.ma.array([4., 4., 4.], mask=[False, True, False]))


def test_all_review_adapters_check_event_registration():
    from sncandler import hostreview, hostscene
    r = ranking()
    f = frame(light(B))
    f["xy"] = (54., 50.)
    with pytest.raises(ValueError, match="same event"):
        hostscene.fit_cutouts([f], r, before_mjd=57000.)
    with pytest.raises(ValueError, match="same event"):
        hostreview.review_cutout(f, r, fwhm=4.)


def test_stored_and_extra_pixel_masks_are_both_respected():
    from sncandler import hostreview
    r = ranking()
    f = frame(light(B) + light(A))
    f["mask"] = (X - A[0])**2 + (Y - A[1])**2 < 2**2
    extra = np.zeros_like(IV, bool)
    extra[1] = (X - B[0])**2 + (Y - B[1])**2 < 2**2
    v = hostreview.review_cutout(f, r, fwhm=4., mask=extra, transient_free=True)
    assert all(p.cores[0].state == "missing" for p in v.planes)
    assert v.planes[1].cores[1].state == "missing" and v.planes[0].cores[1].state != "missing"
    assert not extra[0].any()
    with pytest.raises(ValueError, match="mask"):
        hostreview.review_cutout(f, r, fwhm=4., mask=np.zeros((101, 1), bool))
    with pytest.raises(ValueError, match="mask"):
        hostreview.review_cutout(f, r, fwhm=4., mask=np.zeros((101, 101), int))


def test_duplicate_filter_names_cannot_supply_two_votes():
    from sncandler import hostreview, hostscene
    for check in (hostreview.review, hostscene.fit):
        with pytest.raises(ValueError, match="distinct"):
            check(cube(light(B)), IV, [A, B], sn_xy=SITE, bands=["g", " G ", "r"], fwhm=4)

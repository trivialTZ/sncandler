"""SYNTHETIC coadds, independent redshift provenance and blended sources."""
import numpy as np
import pandas as pd
import pytest

from sncandler import hosts, hostscene as S

Y, X = np.indices((99, 99))
A, B = (45., 50.), (54., 49.)
SITE = (53., 51.)
R = [(9., 15.), (9.003, 15.)]


def light(p, sigma, amplitude):
    return amplitude * np.exp(-((X - p[0])**2 + (Y - p[1])**2) / (2 * sigma**2))


BOTH = light(A, 4, 49) + light(B, 3.1, 20)
IV = np.ones((3, *X.shape))


def fit(im=BOTH, **kw):
    args = dict(bands="grz", transient_free=True, sn_xy=SITE, fwhm=4)
    args.update(kw)
    return S.fit(np.stack([im, im * .8, im * 1.2]), IV, [A, B], **args)


def spectra(z=(.13, .056)):
    return hosts.SpecZ(pd.DataFrame(dict(ra=np.array(R)[:, 0], dec=15., z=z, z_err=.0001,
                                         spectype="GALAXY", src="DESI", rank=0, pedigree="independent")))


def test_two_cores_are_recovered_without_a_deep_valley():
    c = fit()
    assert c.pairs[0].detected and c.pairs[0].both_extended
    assert c.pairs[0].bands == ("g", "r", "z")
    for p in c.planes:
        assert max(s.site_fraction for s in p.sources) > .6
        assert sum(s.site_fraction for s in p.sources) == pytest.approx(1.)
        assert p.sources[1].gain > 6
    assert c.proposed_index is None


def test_photometric_or_adopted_host_z_cannot_select_a_rival():
    for provenance in ("host", "photo_z", "unknown"):
        c = fit(radec=R, spectra=spectra(), redshift=S.Redshift(.055, .004, provenance))
        assert c.proposed_index is None
        assert all(s.state == "no_transient_z" for s in c.spectra)
    c = fit(radec=R, spectra=spectra(), redshift=S.Redshift(.055, .004, "sn_spectrum"))
    assert c.proposed_index == 1
    assert [s.state for s in c.spectra] == ["inconsistent", "consistent"]
    assert c.spectra[1].source == "DESI"


def test_no_spectral_override_for_shared_z_or_poor_imaging():
    z = S.Redshift(.055, .004, "sn_spectrum")
    assert fit(radec=R, spectra=spectra((.054, .056)), redshift=z).proposed_index is None
    assert fit(radec=R, spectra=spectra(), redshift=z, transient_free=False).proposed_index is None
    assert fit(im=light(A, 4, 49), radec=R, spectra=spectra(), redshift=z).proposed_index is None
    assert fit(radec=R, spectra=spectra(), redshift=S.Redshift(.055, np.nan, "sn_spectrum")).proposed_index is None
    s = spectra()
    s.t.loc[1, "pedigree"] = "sn_targeted_site_fibre"
    assert fit(radec=R, spectra=s, redshift=z).proposed_index is None


def test_never_reuse_a_fibre_or_an_ambiguous_redshift():
    z = S.Redshift(.055, .003, "sn_spectrum")
    c = fit(radec=[R[0], (9.00018, 15.)], spectra=spectra(), redshift=z)
    assert all(s.state == "ambiguous" for s in c.spectra)
    s = spectra()
    duplicate = s.t.iloc[[1]].assign(z=.3)
    c = fit(radec=R, spectra=hosts.SpecZ(pd.concat([s.t, duplicate])), redshift=z)
    assert c.spectra[1].state == "ambiguous" and c.proposed_index is None


def test_mixed_epoch_pixel_guard():
    c = fit(im=BOTH + light(SITE, 1.7, 3000), transient_free=False)
    assert not c.pairs[0].detected
    assert all(p.sources[1].state == "missing" and np.isnan(p.sources[0].site_fraction) for p in c.planes)
    assert not fit(transient_free=[False, False, True]).pairs[0].detected


def test_bad_pixels_and_unresolved_are_not_deblended():
    assert not fit(mask=np.hypot(X - B[0], Y - B[1]) <= 2).pairs[0].detected
    assert not fit(im=X * 0.).pairs[0].detected
    assert not fit(im=light(A, 4, 49)).pairs[0].detected
    c = S.fit(BOTH, IV[0], [A, (46, 50)], sn_xy=SITE, fwhm=4, transient_free=True)
    assert all(s.state == "blended" for s in c.planes[0].sources)
    assert not c.pairs[0].detected


def test_order_rotation_offset_and_signal_scale():
    r = fit()
    f = np.rot90(BOTH)
    rot = lambda p: (p[1], 98 - p[0])
    c = S.fit(np.stack([f, f*.8, f*1.2])*7 + 53, IV / 49, [rot(B), rot(A)], sn_xy=rot(SITE),
              bands="grz", fwhm=4, transient_free=True)
    assert c.pairs[0].detected
    for a, b in zip(r.planes, c.planes):
        assert b.sources[0].gain == pytest.approx(a.sources[1].gain)
        assert b.sources[0].site_fraction == pytest.approx(a.sources[1].site_fraction)


def test_only_complete_spans_before_the_cut():
    good = S.pre_event([58000, 58000, np.nan, 60000, -99], [59000, 59500, 59000, 58500, 58000], before_mjd=59500)
    assert list(good) == [True, False, False, False, False]
    assert not S.pre_event(57000, 58000, before_mjd=np.nan)
    with pytest.raises(ValueError):
        S.pre_event([58000], [59000, 59001], before_mjd=60000)


def test_cutout_fallback_wcs_and_decision_preserved():
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [359.9999, 65.]
    w.wcs.crpix = [50., 50.]
    w.wcs.cdelt = [-.0001, .0001]
    a, b = [hosts.Galaxy(*p) for p in w.all_pix2world([A, B], 0)]
    d = hosts.HostDecision("ok", "fair", 73., host=a, rival=b, others=[(.2, b)], p_host=.83)
    cut = dict(image=np.stack([BOTH]*3), ivar=IV, wcs=w, xy=SITE, bands="grz", fwhm=4.)
    c = S.fit_cutouts([dict(cut, mjd_start=59000, mjd_end=60100),
                       dict(cut, mjd_start=[57100]*3, mjd_end=[58500, 58111, np.nan])],
                      d, before_mjd=60000.)
    assert c.reference_index == 1 and c.pairs[0].bands == ("g", "r")
    np.testing.assert_allclose(c.candidate_xy, [A, B], atol=1.e-7)
    assert d.host is a and d.p_host == .83 and d.klass == "fair" and not d.review_flags
    c = S.fit_cutouts([cut], d, before_mjd=60000)
    assert all(not p.transient_free for p in c.planes) and not c.pairs[0].detected

def test_measured_psf_prevents_forcing_a_galaxy_and_needs_valid_stamp():
    from sncandler.morph import moffat_psf
    psf = moffat_psf(4, beta=2.7)
    im = np.zeros_like(BOTH)
    h = len(psf) // 2
    for x, y in [A, (68, 65)]:
        im[int(y)-h:int(y)+h+1, int(x)-h:int(x)+h+1] += 2100 * psf
    c = S.fit([im, im], IV[:2], [A, (68, 65)], sn_xy=SITE, bands="gr", fwhm=4, psfs=[psf, psf], transient_free=True)
    assert c.pairs[0].detected and not c.pairs[0].both_extended
    assert all(s.state == "compact" for p in c.planes for s in p.sources)
    for kernels in ([psf], [psf, psf, np.zeros((4, 4))], [np.full((5, 5), np.nan)] * 3):
        with pytest.raises(ValueError):
            fit(psfs=kernels)


def test_three_way_background_and_spatially_missing_rival():
    spot = (28., 27.)
    f = BOTH + light(spot, 3., 15.) + .01 * X - .05 * Y
    c = S.fit([f, f], IV[:2], [A, B, spot, (-7, 57)], sn_xy=SITE, fwhm=4., transient_free=True, bands="gr")
    assert [p.detected for p in c.pairs] == [True, True, False]
    assert c.planes[0].sources[-1].state == "missing"
    assert all(np.isnan(s.site_fraction) for s in c.planes[0].sources)


def test_local_hole_makes_a_nominally_earlier_layer_unusable():
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [20., 1.]
    w.wcs.crpix = [50., 50.]
    w.wcs.cdelt = [-.0001, .0001]
    a, b = [hosts.Galaxy(*p) for p in w.all_pix2world([A, B], 0)]
    d = hosts.HostDecision("ok", "fair", 77., host=a, runner_up=b, p_host=.81)
    cut = dict(image=np.stack([BOTH]*3), ivar=IV, wcs=w, xy=SITE, bands="grz", fwhm=4., mjd_start=56000., mjd_end=57000.)
    no_centre = np.hypot(X - 50, Y - 50) < 25
    backup = dict(cut, mjd_end=[58000., 58000., 59000.])
    c = S.fit_cutouts([dict(cut, mask=no_centre), backup], d, before_mjd=58500.)
    assert c.reference_index == 1 and c.pairs[0].detected
    with pytest.raises(ValueError):
        S.fit_cutouts([], d, before_mjd=60000.)


def test_evidence_is_unavailable_for_bad_spectra_or_missing_centre():
    s = spectra()
    s.t.loc[1, "spectype"] = "QSO"
    c = fit(radec=R, spectra=s, redshift=S.Redshift(.055, .005, "sn_spectrum"))
    assert c.proposed_index is None
    with pytest.raises(ValueError):
        fit(spectra=s)
    with pytest.raises(ValueError):
        fit(radec=R[:1])
    assert all(v.state == "missing" for v in fit(mask=X >= 0).planes[0].sources)


def test_neighbourhood_does_not_override_an_independent_redshift():
    c = fit(sn_xy=A, radec=R, spectra=spectra(), redshift=S.Redshift(.056, .003, "sn_spectrum"))
    assert c.light_index == 0 and c.proposed_index is None and c.reason == "light_conflict"
    c = fit(sn_xy=B, radec=R, spectra=spectra(), redshift=S.Redshift(.056, .003, "sn_spectrum"))
    assert c.proposed_index == 1

def test_central_spike_masked_and_abstention_with_one_missing_spectrum():
    z = S.Redshift(.056, .005, "sn_spectrum")
    only_b = hosts.SpecZ(spectra().t.iloc[[1]])
    assert fit(radec=R, spectra=only_b, redshift=z).proposed_index is None
    cut = (X == 45) & (Y == 50)
    c = fit(mask=cut, radec=R, spectra=spectra(), redshift=z)
    assert c.proposed_index is None and not c.pairs[0].detected
    assert fit(radec=R, spectra=hosts.SpecZ(), redshift=z).proposed_index is None


def test_masked_dates_and_negative_flux_are_preserved():
    t = np.ma.array([57000., 57111.], mask=[True, False])
    assert list(S.pre_event(t, [58000., 58223.], before_mjd=58500.)) == [False, True]
    cube = np.stack([BOTH - 150., BOTH - 30.])
    original = cube.copy()
    result = S.fit(cube, IV[:2], [A, B], fwhm=4, bands="gr", transient_free=True, sn_xy=SITE)
    np.testing.assert_array_equal(cube, original)
    assert result.pairs[0].detected


def test_same_band_cannot_be_its_own_confirmation():
    with pytest.raises(ValueError):
        fit(bands=["g", "r", "r"])
    c = S.fit(BOTH, IV[0], [A, B], fwhm=4, sn_xy=SITE, transient_free=True)
    assert len(c.pairs[0].bands) == 1 and not c.pairs[0].detected
    with pytest.raises(ValueError):
        S.fit(BOTH, IV[0], [A] * 9, fwhm=4., sn_xy=SITE)

def test_a_spectral_lead_survives_an_image_veto_as_a_separate_diagnostic():
    z = S.Redshift(.055, .004, "sn_spectrum")
    r = fit(radec=R, spectra=spectra(), redshift=z, transient_free=False)
    assert r.spectral_index == 1
    assert r.proposed_index is None and r.reason == "insufficient_image_support"
    assert fit(radec=R, spectra=spectra((.055, .054)), redshift=z).spectral_index is None
    assert fit(radec=R, spectra=spectra(), redshift=S.Redshift(.055, .004, "host")).spectral_index is None
    assert fit(radec=R, spectra=spectra(), redshift=S.Redshift(.13, .004, "sn_spectrum")).spectral_index == 0

def test_only_one_active_source_uses_the_full_sky_residual_as_null():
    for centres in ([A], [A, (-8., 20.)]):
        c = S.fit(light(A, 4., 49.), IV[0], centres, sn_xy=SITE, fwhm=4, transient_free=True)
        primary = c.planes[0].sources[0]
        assert primary.detected and primary.gain >= primary.extension > 5
        assert not any(p.detected for p in c.pairs)
        assert c.proposed_index is None


@pytest.mark.parametrize("edge", [(98.75, 40.), (40., 98.75)])
def test_partial_edge_pixel_is_not_a_measured_centre_or_site(edge):
    # The nearest integer lies outside a 99 x 99 array.
    scene = S.fit(BOTH, IV[0], [A, edge], sn_xy=SITE, fwhm=4., transient_free=True)
    assert scene.planes[0].sources[1].state == "missing"
    assert np.isnan(scene.planes[0].sources[0].site_fraction)
    off = fit(sn_xy=edge)
    assert off.light_index is None
    assert all(np.isnan(s.site_fraction) for p in off.planes for s in p.sources)

"""Offline tests of frames and sky: broadcasting of positions, missing redshifts, survey releases.  Inputs are SYNTHETIC."""
import numpy as np
import pytest

from sncandler import frames as F, measure as M, sky

RA, DEC = np.array([10.0, 168.0, 348.0]), np.array([0.0, -7.0, 7.0])


@pytest.mark.parametrize("f", [F.zcmb, F.zhel])
def test_one_redshift_many_positions(f):
    """A cluster redshift with many member positions gives one value per position, not the first one for all."""
    one = [f(0.05, a, d) for a, d in zip(RA, DEC)]
    assert all(isinstance(v, float) for v in one) and np.ptp(one) > 0.002
    np.testing.assert_allclose(f(0.05, RA, DEC), one)
    np.testing.assert_allclose(f(np.full(3, 0.05), RA, DEC), one)
    np.testing.assert_allclose(f(0.05, RA, 5.0), [f(0.05, a, 5.0) for a in RA])
    np.testing.assert_allclose(f(0.05, 40.0, DEC), [f(0.05, 40.0, d) for d in DEC])
    assert np.shape(f([0.01, 0.05], 10.0, 0.0)) == (2,)


def test_dust_map_one_value_per_position(tmp_path):
    """SYNTHETIC 64-pixel maps, E(B-V) linear in the pixel, another slope in the south: one value per position, also when only one of
    ra and dec is a list."""
    from astropy.io import fits
    y, x = np.mgrid[0:64, 0:64]
    for hemi, k in (("ngp", 0.01), ("sgp", 0.02)):
        h = fits.PrimaryHDU(k * x + 0.001 * y)
        h.header.update(LAM_SCAL=32.0, CRPIX1=32.5, CRPIX2=32.5)
        h.writeto(tmp_path / f"SFD_dust_4096_{hemi}.fits")

    def hand(ra, dec):
        l, b = (np.radians(float(v[0])) for v in F.galactic(ra, dec))
        r = 32.0 * np.sqrt(1 - abs(np.sin(b)))                                     # SFD98 Appendix C: equal areas around either pole
        return (0.01 if b > 0 else 0.02) * (31.5 + r * np.cos(l)) + 0.001 * (31.5 - np.sign(b) * r * np.sin(l))
    get = lambda ra, dec, **kw: F.ebv(ra, dec, sfd_dir=tmp_path, **kw)               # noqa: E731
    one = [get(a, d, scale="sfd") for a, d in zip(RA, DEC)]
    assert all(isinstance(v, float) for v in one)
    np.testing.assert_allclose(one, [hand(a, d) for a, d in zip(RA, DEC)])
    np.testing.assert_allclose(get(RA, DEC), F.SF11_SCALE * np.array(one))
    dec = np.array([-60.0, 0.0, 60.0])
    np.testing.assert_allclose(get(40.0, dec, scale="sfd"), [hand(40.0, d) for d in dec])
    np.testing.assert_allclose(get(RA, 5.0, scale="sfd"), [hand(a, 5.0) for a in RA])
    grid = np.array([[hand(a, d) for a in RA] for d in DEC])
    np.testing.assert_allclose(get(RA, DEC[:, None], scale="sfd"), grid)


def test_icrs_apex_and_grids():
    from astropy.coordinates import SkyCoord
    ref = SkyCoord(RA, DEC[:, None], unit="deg").galactic
    l, b = F.galactic(RA, DEC[:, None])
    np.testing.assert_allclose(l, ref.l.deg, rtol=0., atol=2.e-5)
    np.testing.assert_allclose(b, ref.b.deg, rtol=0., atol=2.e-5)
    z = np.linspace(.01, .1, 9).reshape(3, 3)
    cmb = F.zcmb(z, RA, DEC[:, None])
    np.testing.assert_allclose(F.zhel(cmb, RA, DEC[:, None]), z, atol=5.e-16)
    assert np.isnan(F.zcmb(.05, [12, 15], [91, -999])).all()
    assert np.isnan(F.zcmb(np.ma.array([.05, .03], mask=[1, 0]), 10., 3.)[0])


def test_offsets_across_poles_and_ra_wrap():
    from astropy.coordinates import SkyCoord
    ra0 = [0., 10., 359.99, 14., 93., 180.]
    dec0 = [89.9999, -89.999, 80., 1., 89.5, -87.]
    ra = [180., 100., .01, 14., 48., 120.]
    dec = [89.9999, -89.999, 80., 1., 84., 82.]
    p, centre = SkyCoord(ra, dec, unit="deg"), SkyCoord(ra0, dec0, unit="deg")
    sep, pa = centre.separation(p).arcsec, centre.position_angle(p).rad
    np.testing.assert_allclose(sky.separation(ra, dec, ra0, dec0), sep, atol=1.e-8)
    np.testing.assert_allclose(sky.offsets(ra, dec, ra0, dec0), [sep*np.sin(pa), sep*np.cos(pa)], atol=1.e-8)
    np.testing.assert_array_equal(sky.unit_vectors([0, 360], [56, 56])[0], sky.unit_vectors(0, 56)[0])
    np.testing.assert_array_equal(sky.unit_vectors(360, 56)[0], sky.unit_vectors(0, 56)[0])
    assert np.isnan(sky.separation(1, -999, 1, 0))


def test_distances_distinguish_blueshift_and_bad_distance():
    from astropy.cosmology import FlatLambdaCDM
    zdist = np.array([.001, .0108, .0543, .405, 1.94, 3.])
    zhel = zdist - .002
    cosmo = FlatLambdaCDM(70., .3)
    ref = cosmo.distmod(zdist).value + 5*np.log10((1 + zhel)/(1 + zdist))
    np.testing.assert_allclose(sky.COSMO.mu(zdist, zhel), ref, atol=2.e-6, rtol=0.)
    with np.errstate(all="raise"):
        assert np.isnan(sky.COSMO.mu([-99, -.0003, 0., 5.2])).all()
        assert np.isnan(sky.COSMO.mu(.01, -99))
        assert np.isnan(sky.COSMO.comoving_mpc(-99.))
        assert np.isnan(sky.COSMO.mu(np.ma.array([.05], mask=[1]))[0])
        assert np.isnan(F.sigma_mu_from_velocity([-.0004, 0., np.nan])).all()
    with pytest.raises(ValueError, match="non-negative"):
        F.sigma_mu_from_velocity(.04, -100.)


def test_missing_redshift_has_no_scale():
    k = sky.COSMO.kpc_per_arcsec([-99.0, -9.0, 0.0, np.nan, 1e-3, 0.1])
    assert np.isnan(k[:4]).all()
    # small z: c z / H0 per radian, less (1 + z)^2 effects
    assert k[4] == pytest.approx(sky.C_KMS * 1e-3 / 70 * 1e3 * np.radians(1 / 3600), rel=3e-3)
    r, resolved = M.local_radius(1.0, 0.0, 1.0)
    assert np.isnan(r) and resolved is False
    assert M.local_radius(1.0, 0.1, 1.0)[0] == pytest.approx(1.0 / k[5]) and M.local_radius(1.0, 0.1, 9.0) == (4.5, False)


def test_northern_releases(monkeypatch):
    """https://www.legacysurvey.org/release/: BASS + MzLS are 4000, 6000, 8001, 9011 and 11011; everything else is DECam."""
    seen = {}
    monkeypatch.setattr(M, "stellar_mass", lambda f, e, zh, zc=None, system=None, **kw: seen.setdefault("s", []).append(system))
    row = {f"{q}_{b}": 1.0 for q in ("flux", "flux_ivar", "mw_transmission", "nobs") for b in "grz"}
    rel = {4000: "north", 5000: "south", 6000: "north", 7000: "south", 8000: "south", 8001: "north", 9010: "south", 9011: "north", 9012: "south",
           10000: "south", 10002: "south", 11010: "south", 11011: "north"}
    for k in rel:
        M.mass_from_tractor({**row, "release": k}, 0.05)
    assert dict(zip(rel, seen["s"])) == rel


def test_own_masses_have_a_scale():
    """Masses of hostsed.fit and measure.stellar_mass can be moved to a released system's threshold."""
    z = float(M.convert_mass(10.0, "ztf_dr2", "hostsed"))
    assert 10.12 < z < 10.20                                              # ZTF DR2's 10 on the scale of hostsed.fit
    assert float(M.convert_mass(10.0, "taylor11", "hostsed")) == pytest.approx(10.15, abs=0.03)
    assert float(M.prob_above(M.convert_mass(10.1, "hostsed", "ztf_dr2"), 0.02, tail=False)) < 0.01


def test_refractive_index_in_either_frame():
    """The index at the air wavelength stands in for that at the vacuum one: 1e-8 above 3300 A, 4e-8 at 2100 A."""
    for lam, lim in ((2100.0, 4.5e-8), (3300.0, 1e-8), (6563.0, 3e-9)):
        assert abs(F.refractive_index(lam) - F.refractive_index(lam * F.refractive_index(lam))) < lim
    np.testing.assert_allclose(F.vac_to_air(F.air_to_vac([2100.0, 6562.8])), [2100.0, 6562.8], atol=1e-6)


def test_lsst_and_roman_extinction():
    """LSST bands beside DECam's; Roman bands fall with wavelength and agree with 2MASS where they overlap."""
    k = F.A_PER_EBV_SFD
    for b in "griz":
        assert k[f"lsst_{b}"] == pytest.approx(k[f"decam_{b}"], rel=0.10)
    lsst = [k[f"lsst_{b}"] for b in "ugrizy"]
    roman = [k[f"roman_f{n}"] for n in ("062", "087", "106", "129", "158", "184", "213")]
    assert lsst == sorted(lsst, reverse=True) and roman == sorted(roman, reverse=True)
    for a, b in (("f129", "2mass_j"), ("f158", "2mass_h"), ("f213", "2mass_k")):
        assert k[f"roman_{a}"] == pytest.approx(k[b], rel=0.10)
    for a, b in (("y", "f106"), ("j", "f129"), ("h", "f184")):                                     # Euclid beside its Roman neighbours
        assert k[f"euclid_{a}"] == pytest.approx(k[f"roman_{b}"], rel=0.10)
    assert k["lsst_i"] < k["euclid_vis"] < k["lsst_r"]                                              # VIS spans r, i and z
    assert k["roman_f158"] < k["roman_f146"] < k["roman_f106"]          # the wide filter
    np.testing.assert_allclose(F.mw_extinction("lsst_r", [0.1, 0.2]), [0.2273, 0.4546])


def test_the_host_fit_and_the_table_use_one_coefficient():
    from sncandler import hostsed
    for b in ("lsst_u", "roman_f146", "roman_f158", "euclid_vis", "euclid_h", "decam_r"):
        assert hostsed.mw_coefficient(b) == F.A_PER_EBV_SFD[b] == float(F.mw_extinction(b, 1.0))


def test_distance_error_holds_velocity_and_lensing():
    z = np.array([0.02, 0.2, 1.0])
    np.testing.assert_allclose(F.sigma_mu(z, lensing=0.0), F.sigma_mu_from_velocity(z))
    np.testing.assert_allclose(F.sigma_mu(z), np.hypot(F.sigma_mu_from_velocity(z), 0.055 * z))
    assert F.sigma_mu(0.02) == pytest.approx(F.sigma_mu_from_velocity(0.02), rel=1e-3) and F.sigma_mu(1.0) == pytest.approx(0.055, rel=1e-3)
    np.testing.assert_allclose(F.sigma_mu([0.05, 0.2, 1.0]), [0.036, 0.014, 0.055], atol=5e-4)
    assert np.isnan(F.sigma_mu([-0.1, np.nan])).all()
    with pytest.raises(ValueError):
        F.sigma_mu(0.1, lensing=-0.05)

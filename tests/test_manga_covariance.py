"""Synthetic DR17-style sparse spatial correlation tables, Euclidean aperture by hand."""
import numpy as np
import pytest
from astropy.io import fits

from sncandler import hostspec as hs
from sncandler import starpop


class Pixels:
    pixel_scale_matrix = np.eye(2)/3600.

    def all_world2pix(self, x, y, origin):
        return x, y


def make(mirrored=False, omit=False):
    # 3 x 2 pixels. Horizontal and vertical correlations are deliberately different.
    wave = np.arange(4000., 9001., 500.)
    x, y = np.tile(np.arange(3), 2), np.repeat(np.arange(2), 3)
    length = (x[:, None]-x)**2+3.*(y[:, None]-y)**2
    anchors = np.arange(5000., 8001., 1000.)
    hdul = fits.HDUList([fits.PrimaryHDU()])
    matrices = []
    for k, (name, ref) in enumerate(zip("GRIZ", anchors)):
        rho = np.exp(-length/(1.+k))
        matrices.append(rho)
        i, j = np.indices(rho.shape).reshape(2, -1) if mirrored else np.triu_indices(6)
        if omit and k == 1:
            keep = (i != 3) & (j != 3)
            i, j = i[keep], j[keep]
        cols = [fits.Column(name=label, array=value, format="J") for label, value in zip(
            ("INDXI_C1", "INDXI_C2", "INDXJ_C1", "INDXJ_C2"), (x[i], y[i], x[j], y[j]))]
        cols.append(fits.Column(name="RHOIJ", array=rho[i, j], format="D"))
        table = fits.BinTableHDU.from_columns(cols, name=name+"CORREL")
        table.header.update(COVTYPE="Correlation", BBWAVE=ref, COVSHAPE="(6, 6)",
                            BBINDEX=int(np.flatnonzero(wave == ref)[0]))
        hdul.append(table)
    shape = (len(wave), 2, 3)
    data = np.ones(shape)
    var = np.ma.array(np.arange(data.size).reshape(shape)+1., mask=False)
    cube = dict(data=data, var=var, unit=1.e-17, wcs=Pixels(), wave_vac=wave, instrument="MaNGA",
                fwhm=2.3, frame_in="vacuum", hdul=hdul)
    return cube, matrices, anchors


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("xc,yc,radius", [(1., .5, 3.), (.7, .8, .93), (1., 0., .12)])
def test_sparse_quadratic_form_against_dense(mirrored, xc, yc, radius):
    cube, matrices, anchors = make(mirrored)
    w = hs.circle_weights(2, 3, xc, yc, radius)[0].ravel()
    t = hs.extract_aperture(cube, xc, yc, radius, covariance="drp")
    approx = hs.extract_aperture(cube, xc, yc, radius)
    np.testing.assert_allclose(t.flux, approx.flux)
    np.testing.assert_allclose(t.completeness, approx.completeness)
    assert t.attrs["spatial_covariance"] == "drp" and t.attrs["cov_factor"] is None
    assert approx.attrs["spatial_covariance"] == "law16"
    assert t.covariance_supported.all()
    assert t.covariance_edge.tolist() == [True, True, False, False, False, False, False, False, False, True, True]
    for k, wave in enumerate(t.wave_vac):
        frac = np.clip((wave-anchors[0])/1000., 0., 3.)
        left = min(int(frac), 2)
        m = matrices[left]*(1.-frac+left)+matrices[left+1]*(frac-left)
        sigma = np.sqrt(np.asarray(cube["var"][k]).ravel())
        variance = (w*sigma) @ m @ (w*sigma)
        assert t.ivar[k] == pytest.approx(1./variance, rel=2.e-12)
        assert t.cov_factor[k] == pytest.approx(np.sqrt(variance/np.sum((w*sigma)**2)))
    if radius > 1:
        assert not np.allclose(t.ivar, approx.ivar)


def test_missing_diagonal_is_never_treated_as_independent():
    cube, _, _ = make(omit=True)
    t = hs.extract_aperture(cube, 1., .5, 3., covariance="drp")
    assert np.array_equal(np.flatnonzero(~t.covariance_supported), [3, 4, 5])
    assert t.ivar.iloc[3:6].eq(0.).all()
    assert t.cov_factor.iloc[3:6].isna().all()
    assert t.ivar.iloc[2] > 0. and t.ivar.iloc[6] > 0.
    u = hs.extract_aperture(cube, 2., 0., .18, covariance="drp")
    assert u.covariance_supported.all()


def test_bad_spaxels_are_excluded_before_multiplying():
    cube, matrices, _ = make()
    cube["var"].mask[4, 1, 0] = True
    t = hs.extract_aperture(cube, 1., .5, 3., covariance="drp")
    vec = np.sqrt(cube["var"][4].filled(0.).ravel())
    expected = np.sqrt((vec @ matrices[1] @ vec)/(vec @ vec))
    assert t.cov_factor.iloc[4] == pytest.approx(expected)
    assert t.completeness.iloc[4] == pytest.approx(5./6.)
    assert t.ivar.iloc[4] == 0.
    cube["var"].mask[7] = True
    t = hs.extract_aperture(cube, 1., .5, 3., covariance="drp")
    assert t.ivar.iloc[7] == 0. and not t.covariance_supported.iloc[7]


def test_site_passes_the_mode():
    cube, _, _ = make()
    s = starpop.site_spectrum(cube, 1., .5, 3., centre=(1., 1.), covariance="drp")
    for tag in ("site", "centre"):
        assert s[tag].attrs["spatial_covariance"] == "drp"
    with pytest.raises(ValueError, match="cov_factor"):
        starpop.site_spectrum(cube, 1., .5, 3., covariance="drp", cov_factor=2.)


@pytest.mark.parametrize("bad", ["mode", "instrument", "absent", "kind", "bounds", "shape",
                                  "finite", "range", "anchor", "ordering", "duplicate", "asymmetric", "diagonal"])
def test_invalid_native_data_rejected(bad):
    cube, _, _ = make(mirrored=True)
    mode = "drp"
    g = cube["hdul"]["GCORREL"]
    if bad == "mode":
        mode = "best"
    elif bad == "instrument":
        cube["instrument"] = "MUSE"
    elif bad == "absent":
        del cube["hdul"]["RCORREL"]
    elif bad == "kind":
        g.header["COVTYPE"] = "Covariance"
    elif bad == "bounds":
        g.data["INDXI_C1"][5] = -1
    elif bad == "shape":
        g.header["COVSHAPE"] = "(12,12)"
    elif bad == "finite":
        g.data["RHOIJ"][7] = np.nan
    elif bad == "range":
        g.data["RHOIJ"][7] = 2.
    elif bad == "anchor":
        g.header["BBWAVE"] = -1.
    elif bad == "ordering":
        g.header["BBWAVE"] = 6200.
    elif bad == "duplicate":
        g.data["INDXJ_C1"][1] = 0
    elif bad == "asymmetric":
        g.data["RHOIJ"][1] = .95
    elif bad == "diagonal":
        g.data["RHOIJ"][0] = .1
    with pytest.raises(ValueError, match="covariance|MaNGA|CORREL"):
        hs.extract_aperture(cube, 1., .5, 3., covariance=mode)

def test_high_level_site_records_model_and_missing_support(monkeypatch):
    import pandas as pd
    from sncandler import hostspectra
    cube, _, _ = make(omit=True)
    def capture(spectra, **kwargs):
        assert spectra[0].attrs["spatial_covariance"] == "drp"
        return pd.DataFrame([dict(flags=[], age_flag="ok")])
    monkeypatch.setattr(hostspectra, "measure", capture)
    result = hostspectra.site(cube, 1., .5, .01, radius_arcsec=3., register=False, covariance="drp")
    row = result["site"]
    assert row["spatial_covariance"] == "drp"
    assert row["n_missing_spatial_covariance"] == 3
    assert row["n_edge_spatial_covariance"] == 4
    assert any(v["code"] == "spatial_covariance_missing" for v in row["flags"])


def test_negative_quadratic_form_is_not_clipped():
    cube, _, _ = make()
    tab = cube["hdul"]["GCORREL"].data
    off = (tab["INDXI_C1"] != tab["INDXJ_C1"]) | (tab["INDXI_C2"] != tab["INDXJ_C2"])
    tab["RHOIJ"][off] = -.9
    with pytest.raises(ValueError, match="negative aperture variance"):
        hs.extract_aperture(cube, 1., .5, 3., covariance="drp")

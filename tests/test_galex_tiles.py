"""Select a registered GALEX count and response pair from one direct visit."""
from io import BytesIO

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from sncandler import bigphot as b, query as Q


def exposure(key, depth, **kw):
    return {**dict(obsid=key, t_exptime=depth, target_name=f"field{key}", s_ra=40., s_dec=0.), **kw}


def product(name, kind, *, band="nd", attempt=3):
    filename = f"{name}-{band}-{kind}.fits.gz"
    return dict(productFilename=filename, dataURI=f"mast:GALEX/01-main/{attempt}-try/{filename}")


def mock_tile(monkeypatch, visits, products, *, dx=0, shape=24, cd=False, bad=False):
    asked, fetched = [], []

    def mast(service, params):
        if service == "Mast.Caom.Products":
            key = int(params["obsid"])
            asked.append(key)
            return products[key]
        return visits

    def fetch(url, params, *args, **kw):
        uri = params["uri"]
        fetched.append(uri)
        rr = "rrhr" in uri
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [40., 0.]
        w.wcs.crpix = [12. + (dx if rr else 0), 12.]
        w.wcs.cdelt = [-1.5/3600, 1.5/3600]
        hdr = w.to_header()
        if cd:
            hdr["CD1_1"], hdr["CD2_2"] = hdr.pop("CDELT1"), hdr.pop("CDELT2")
        pix = np.ones((shape if rr else 24, 24)) * (5. if rr else 10.)
        if bad and not rr:
            pix[11, 11] = np.nan
        s = BytesIO()
        fits.PrimaryHDU(data=pix, header=hdr).writeto(s)
        return s.getvalue()
    monkeypatch.setattr(b, "_mast", mast)
    monkeypatch.setattr(Q, "fetch", fetch)
    return asked, fetched


def test_try_the_next_observation_after_a_grism_or_a_split_pair(monkeypatch):
    products = {1: [product("g", "cnt", band="ng"), product("g", "rrhr", band="ng")],
                2: [product("c", "cnt"), product("c", "rrhr", attempt=4)],
                3: [product("x", "cnt"), product("y", "rrhr")],
                4: [product("d", "cnt"), product("d", "rrhr")]}
    visits = [exposure(i, 500.-i) for i in range(1, 5)]
    asked, fetched = mock_tile(monkeypatch, visits, products)
    o = b.galex_tile(40., 0., "NUV", 6., 1.5)
    assert asked == [1, 2, 3, 4] and len(fetched) == 2
    assert o["tile"] == "field4" and np.all(o["image"] == 2.)
    assert o["obsid"] == "4" and o["skipped_observations"] == 3


@pytest.mark.parametrize("kw", [dict(dx=1), dict(shape=23)])
def test_never_divide_unregistered_exposures(monkeypatch, kw):
    mock_tile(monkeypatch, [exposure(1, 500.)], {1: [product("d", "cnt"), product("d", "rrhr")]}, **kw)
    with pytest.raises(Q.SourceDown, match="grid"):
        b.galex_tile(40., 0., "NUV", 6., 1.5)


def test_invalid_pixels_do_not_count_as_coverage(monkeypatch):
    mock_tile(monkeypatch, [exposure(1, 500.)], {1: [product("d", "cnt"), product("d", "rrhr")]}, bad=True)
    o = b.galex_tile(40., 0., "NUV", 6., 1.5)
    assert np.isfinite(o["image"]).all() and (~o["cov"]).sum() == 1


def test_binned_wcs_for_a_cd_matrix(monkeypatch):
    mock_tile(monkeypatch, [exposure(1, 500.)], {1: [product("d", "cnt"), product("d", "rrhr")]}, cd=True)
    o = b.galex_tile(40., 0., "NUV", 6., 3.)
    assert o["image"].shape == (1, 4, 4) and np.all(o["image"] == 8.)
    np.testing.assert_allclose(np.abs(o["wcs"].pixel_scale_matrix.diagonal()) * 3600., [3., 3.], atol=1e-8)
    np.testing.assert_allclose(o["wcs"].world_to_pixel_values(40., 0.), [1.75, 1.75], atol=1e-8)

@pytest.mark.parametrize("damage", ["gzip", "pixels", "empty", "table"])
def test_invalid_cached_content_must_be_refetched(monkeypatch, tmp_path, damage):
    import gzip
    monkeypatch.setenv("SNCANDLER_CACHE", str(tmp_path))
    monkeypatch.setattr(Q, "_turn", lambda *args: None)
    monkeypatch.setattr(Q, "_down", {})
    s = BytesIO()
    fits.PrimaryHDU(data=np.ones((48, 48), dtype="f4")).writeto(s)
    ok = gzip.compress(s.getvalue())
    if damage in {"empty", "table"}:
        f = BytesIO()
        fits.PrimaryHDU(data=None if damage == "empty" else np.ones(20)).writeto(f)
        bad = f.getvalue()
    else:
        bad = ok[:-16] if damage == "gzip" else s.getvalue()[:-2880]
    data = iter([bad, ok])
    monkeypatch.setattr(Q, "_read", lambda *args: next(data))
    u = "mast:GALEX/01-main/3-try/d-nd-cnt.fits.gz"
    Q.fetch("https://mast.stsci.edu/api/v0.1/Download/file", {"uri": u}, suffix="fits.gz")
    for _ in range(2):
        pix, hdr = b._galex_image(u)
        assert pix.shape == (48, 48) and hdr["NAXIS"] == 2
        assert np.all(pix == 1.)
    assert list(data) == []


def test_equal_length_nonorthogonal_axes_are_not_square(monkeypatch):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [40., 0.]
    w.wcs.crpix = [12., 12.]
    w.wcs.cd = np.array([[-1., .6], [0., .8]]) * (1.5/3600)
    h = w.to_header()
    a = np.ones((24, 24))
    with pytest.raises(Q.SourceDown, match="grid"):
        b._galex_grid(a, h, a, h)


@pytest.mark.parametrize("name,value", [("s_ra", np.nan), ("t_exptime", np.inf), ("t_exptime", -1.),
                                        ("s_dec", 91.)])
def test_invalid_metadata_never_wins(monkeypatch, name, value):
    asked, _ = mock_tile(monkeypatch, [exposure(1, 500., **{name: value}), exposure(2, 1.)],
                         {2: [product("d", "cnt"), product("d", "rrhr")]})
    assert b.galex_tile(40., 0., "NUV", 6., 1.5)["obsid"] == "2"
    assert asked == [2]

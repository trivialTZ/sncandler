"""Exact spectrum IDs, per-pixel validity and input geometry on the two DESI paths."""
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import MaskedColumn

from sncandler import hostspec as H


def record(**changes):
    r = dict(targetid=9, wavelength=[4000., 4001., 4002.], flux=[1., 2., 3.],
             ivar=[3., 3., 3.], mask=[0, 0, 0])
    r.update(changes)
    return r


def coadd(tmp_path, ids=(1, 9), fmt="K", invalid=False, short=False):
    n = len(ids)
    col = fits.Column(name="TARGETID", format=fmt, array=ids)
    hd = [fits.PrimaryHDU(), fits.BinTableHDU.from_columns([col], name="FIBERMAP")]
    for b, start in zip("BRZ", (4000., 4002., 4004.)):
        w = start + np.arange(3)
        f = np.full((n, 3), 7. if b == "B" else 5.)
        iv = np.full_like(f, 2.)
        if invalid and b == "B":
            iv[-1] = [-1., np.nan, np.inf]
        if short and b == "B":
            iv = iv[:, :1]
        r = np.broadcast_to(np.array([.1, .8, .1])[None, :, None], (n, 3, 3))
        for k, a in (("WAVELENGTH", w), ("FLUX", f), ("IVAR", iv), ("MASK", np.zeros_like(f, dtype=np.int32)), ("RESOLUTION", r)):
            hd.append(fits.ImageHDU(a, name=f"{b}_{k}"))
    file = tmp_path / "coadd.fits"
    fits.HDUList(hd).writeto(file)
    return file


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    return coadd(tmp_path_factory.mktemp("spectra"))


@pytest.mark.parametrize("value", [9.01, np.float32(9.9), np.nan, np.inf, True, np.bool_(True), "9.0", None, [9], 2**63])
def test_fits_selector_cannot_alias_another_source(path, value):
    with pytest.raises(ValueError, match="targetid"):
        H.read_desi(path, value)


@pytest.mark.parametrize("value", [float(2**53 + 1), np.float32(2**24 + 1)])
def test_float_beyond_exact_id_fails_before_lookup(tmp_path, value):
    p = coadd(tmp_path, (int(value), int(value) + 1))
    with pytest.raises(ValueError, match="targetid"):
        H.read_desi(p, value)
    with pytest.raises(ValueError, match="targetid"):
        H.read_desi(record(targetid=value))


def test_large_exact_id_survives_the_two_paths(tmp_path):
    tid = 2**60 + 1
    p = coadd(tmp_path, (tid - 1, tid))
    j = tmp_path / "record.json"
    j.write_text(json.dumps(record(targetid=str(tid), specid=4)))
    for t in (H.read_desi(p, str(tid)), H.read_desi(j, np.int64(tid))):
        assert t.attrs["targetid"] == tid
    with pytest.raises(KeyError, match="targetid"):
        H.read_desi(j, tid - 1)


def test_unsafe_in_file_before_cast(tmp_path):
    p = coadd(tmp_path, (9.5,), fmt="D")
    with pytest.raises(ValueError, match="targetid"):
        H.read_desi(p, 9)


@pytest.mark.parametrize("ids", [(9, 9), (1, 2)])
def test_fits_selector_still_requires_a_single_match(tmp_path, ids):
    with pytest.raises(KeyError, match="targetid"):
        H.read_desi(coadd(tmp_path, ids), "9")


def test_json_identity_check_does_not_substitute_specid():
    a = record(specid=4)
    with pytest.raises(KeyError, match="targetid"):
        H.read_desi(a, 4)
    assert H.read_desi(a, 9.).attrs["targetid"] == 9
    del a["targetid"]
    with pytest.raises(ValueError, match="targetid"):
        H.read_desi(a, 4)
    assert H.read_desi(a).attrs["specid"] == 4


@pytest.mark.parametrize("key", ["mask", "flux", "ivar", "wave_sigma"])
@pytest.mark.parametrize("kind", ["scalar", "length_one", "matrix"])
def test_no_accidental_broadcasting(key, kind):
    value = {"scalar": 1, "length_one": [1], "matrix": [[1, 1, 1]]}[kind]
    with pytest.raises(ValueError, match=key):
        H.read_desi(record(**{key: value}))


@pytest.mark.parametrize("grid", [[1., 2., np.nan], [4001., 4002., 4002.], [4000., 3999., 4001.], [-1., 1., 2.], []])
def test_bad_wavelength_grid_fails(grid):
    with pytest.raises(ValueError, match="wavelength"):
        H.read_desi(record(wavelength=grid))


@pytest.mark.parametrize("key", ["flux", "ivar", "mask"])
@pytest.mark.parametrize("container", [np.ma.array, MaskedColumn])
def test_masks_on_pixels_survive_conversion(key, container):
    d = record()
    d[key] = container(d[key], mask=[False, True, False])
    t = H.read_desi(d)
    assert list(t.ivar) == [3., 0., 3.]
    assert list(H.rest_frame(t, .01)[3]) == [True, False, True]


def test_lsf_masks_and_invalid_widths_mean_unknown():
    t = H.read_desi(record(wave_sigma=np.ma.array([.7, .6, -.1], mask=[False, True, False])))
    assert t.fwhm.iloc[0] == pytest.approx(.7 * H.FWHM)
    assert t.fwhm.iloc[1:].isna().all()
    assert (t.ivar > 0).all()


def test_no_bad_weight_is_advertised_as_usable():
    t = H.read_desi(record(flux=[np.nan, 1., 2.], ivar=[1., -1., np.inf]))
    assert list(t.ivar) == [0., 0., 0.]
    # Also shared by SDSS and slit spectra.
    t = H._table([1., 2., 3.], [np.inf, 2., 3.], [1., -2., 4.], np.nan)
    assert list(t.ivar) == [0., 0., 4.]


def test_nonfinite_weight_does_not_poison_the_other_arm(tmp_path):
    with np.errstate(all="raise"):
        t = H.read_desi(coadd(tmp_path, invalid=True), 9)
    assert list(t.ivar.iloc[:3]) == [0., 0., 2.]
    assert t.flux.iloc[2] == 5.
    assert np.isfinite(t.fwhm.iloc[2])


def test_short_arm_does_not_broadcast(tmp_path):
    with pytest.raises(ValueError, match="IVAR"):
        H.read_desi(coadd(tmp_path, short=True), 9)

@pytest.mark.parametrize("value", [9., np.float32(9.), "0009", " +9 ", -5, -(2**63), np.uint64(2**63 - 1)])
def test_exact_native_desi_ids(value):
    assert H.read_desi(record(targetid=value)).attrs["targetid"] == int(value)


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf, [3000.]])
def test_invalid_nominal_resolution(value):
    with pytest.raises(ValueError, match="resolution"):
        H.read_desi(record(), resolution=value)


def test_specid_alone_is_no_target_identifier():
    r = record(specid=12)
    del r["targetid"]
    t = H.read_desi(r)
    assert t.attrs["targetid"] is None
    assert t.attrs["specid"] == 12


def test_malformed_resolution_cannot_be_broadcast(tmp_path):
    p = coadd(tmp_path)
    with fits.open(p, mode="update") as hd:
        hd["R_RESOLUTION"].data = hd["R_RESOLUTION"].data[:, :, :1].copy()
    with pytest.raises(ValueError, match="R_RESOLUTION"):
        H.read_desi(p, 9)


def test_non_increasing_arm_grid(tmp_path):
    p = coadd(tmp_path)
    with fits.open(p, mode="update") as hd:
        hd["Z_WAVELENGTH"].data[1] = hd["Z_WAVELENGTH"].data[0] + .0001
    with pytest.raises(ValueError, match="wavelength"):
        H.read_desi(p, 9)

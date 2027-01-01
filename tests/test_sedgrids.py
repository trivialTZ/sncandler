"""Fetching and building the templates that do not ship.  SYNTHETIC grids, except where a test says REAL."""
import hashlib
import io
import json
import subprocess
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import numpy as np
import pytest
from astropy.io import fits

from sncandler import query, sedgrids as G

ROOT = Path(__file__).resolve().parents[1]


def synthetic_raw(hi=7000.):
    """Seven flat 'metallicity' grids whose flux is Z x (1 + age / Gyr), one emission line, nebular continuum = young bin number."""
    lam, ages = np.linspace(900.0, hi, 400), np.concatenate([[0.0], np.logspace(5.5, 10.2, 60)])

    def pack(images):
        b = io.BytesIO()
        fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(x) for x in images]).writeto(b)
        return b.getvalue()
    stars = [z * (1 + ages[:, None] / 1e9) * np.ones(lam.size) for z in G.METALS]
    live = np.column_stack([ages] + [np.linspace(1, 0.5, ages.size)] * 7)
    cont, line = np.zeros((16, lam.size + 1)), np.zeros((16, 2))
    cont[0, 1:], cont[1:, 1:], line[1:, 1] = lam, np.arange(15.0)[:, None], 5.0
    n = 7 * len(G.LOG_U)
    return {G.STARS: pack(stars + [live, ages, lam]), G.CONTINUUM: pack([cont] * n), G.LINES: pack([line] * n), G.LINE_WAVES: b"5000.0"}


def test_age_bins_and_constant_star_formation():
    age, edges = G.age_bins()
    assert (len(age), edges[0]) == (42, 0.0) and edges[-1] == pytest.approx(1.3467e10, rel=1e-3)
    raw = np.concatenate([[0.0], np.logspace(5, 10.25, 400)])
    W = G._age_weights(raw, edges)
    assert np.allclose(W.sum(1), 1.0) and (W >= 0).all()
    assert (W @ raw)[5:-1] == pytest.approx(0.5 * (edges[1:] + edges[:-1])[5:-1], rel=0.02)      # mean age of a constant rate


def test_nebular_light_keeps_line_flux_and_the_cut_bin():
    r = G._Raw(synthetic_raw())
    lam = np.linspace(1000.0, 6000.0, 501)
    neb, stars = r.nebular(lam, 1e7), r.stars(lam)
    assert stars.shape == (7, 42, 501) and neb.shape == (7, 11, 501)
    assert np.allclose(stars[4] / stars[2], 5.0)                                                  # Z enters linearly here
    line = (neb[0, 3] - np.median(neb[0, 3])).sum() * 10.0
    assert line == pytest.approx(5.0)
    cut = (1e7 - r.edges[10]) / (r.edges[11] - r.edges[10])
    assert np.median(neb[0, 10]) == pytest.approx(10.0 * cut) and 0 < cut < 1
    lam = np.geomspace(1000., 6000., 501)
    assert np.trapezoid(r.nebular(lam, 1e7)[0, 10] - 10 * cut, lam) == pytest.approx(5 * cut)
    meta = json.loads(G._ssp(r, R=100., t_bc=5e6)["meta"])
    assert "R=100" in meta["units"] and "5 Myr" in meta["source"]


def test_index_moments_for_flat_flambda():
    from sncandler import hostspec as H
    r = G._Raw(synthetic_raw())
    a = G._index(r, sigmas=(0.,))   # only the unbroadened synthetic spectra
    meta = json.loads(a["meta"])
    assert "c * F_nu" in meta["units"]   # the factor c cancels in Dn4000
    f = r.stars([4200.])[..., 0]
    for k, (lo, hi) in zip(("dn_b", "dn_r"), H.DN4000):
        assert a[k][0] == pytest.approx(f * (lo**2 + lo * hi + hi**2) / 3, rel=1e-6)
    for name in meta["indices"]:
        lo, hi = H.INDEX[name][0]
        assert a[name + "_s0"][0] == pytest.approx(f * (hi - lo), rel=1e-6)
        assert a[name + "_s1"][0] == pytest.approx(np.zeros_like(f), abs=1e-9)
        assert a[name + "_s2"][0] == pytest.approx(f * (hi - lo)**3 / 12, rel=3e-4)


def test_missing_templates_are_explained_and_nothing_is_fetched(tmp_path, monkeypatch):
    monkeypatch.setenv("SNCANDLER_CACHE", str(tmp_path))
    monkeypatch.delenv("SNCANDLER_SED", raising=False)
    with mock.patch.object(query, "_read", side_effect=AssertionError("network")):
        for k in G.SETS:
            assert G.find(k) is None
            with pytest.raises(G.Missing, match="sncandler data --sed --get"):
                G.path(k)


@pytest.fixture
def copied(tmp_path, monkeypatch):
    monkeypatch.setenv("SNCANDLER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SNCANDLER_SED", str(tmp_path))
    return tmp_path


def test_a_folder_from_another_machine(copied):
    np.savez_compressed(copied / G.SSP, **G._ssp(G._Raw(synthetic_raw())))
    assert G.path("ssp") == copied / G.SSP
    assert not (copied / "cache").exists()  # a copied grid does not require a writable default cache
    assert G.find("eazy") is None


def test_same_second_template_replacement_on_shared_storage(tmp_path, monkeypatch):
    """Some shared file systems report both modification and change times in whole seconds."""
    from types import SimpleNamespace
    p = tmp_path / "model.npz"
    p.write_bytes(b"model-1")
    stat = p.stat()
    whole_second = (stat.st_mtime_ns // 10**9) * 10**9
    stamp = SimpleNamespace(st_dev=stat.st_dev, st_ino=stat.st_ino, st_size=stat.st_size,
                            st_ctime_ns=whole_second, st_mtime_ns=whole_second)
    original = Path.stat
    monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: stamp if self == p else original(self, *a, **kw))
    monkeypatch.setattr(G.time, "time_ns", lambda: whole_second + 100_000_000)
    first = G._file_key(p)
    assert G._file_key(p) == first
    p.write_bytes(b"model-2")
    second = G._file_key(p)
    assert second != first
    monkeypatch.setattr(G.time, "time_ns", lambda: whole_second + 60 * 10**9)
    assert G._file_key(p) == second
    with mock.patch.object(Path, "open", side_effect=AssertionError("stable template was read again")):
        assert G._file_key(p) == second


def test_coarse_eazy_key_is_also_the_validation_digest(tmp_path, monkeypatch):
    """A fresh coarse stamp needs one hash on first check, even when the file also has a known digest."""
    from types import SimpleNamespace
    p = tmp_path / "spectrum"
    raw = b"100 42\n"
    p.write_bytes(raw)
    s = p.stat()
    old = Path.stat
    stamp = SimpleNamespace(st_dev=s.st_dev, st_ino=s.st_ino, st_size=len(raw), st_ctime_ns=0, st_mtime_ns=0)
    monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: stamp if self == p else old(self,*a,**kw))
    monkeypatch.setattr(G.time, "time_ns", lambda: 1)
    filename,key = G._file_key(p)
    with mock.patch.object(Path, "open", side_effect=AssertionError("same file hashed twice")):
        G._check_cached("eazy", filename, hashlib.sha256(raw).hexdigest(), key)
        with pytest.raises(query.SourceDown):
            G._check_cached("eazy", filename, "wrong", key)


def test_cached_models_follow_the_file_and_folder(copied, monkeypatch):
    from sncandler import hostsed as h

    p = copied / G.SSP
    a = G._ssp(G._Raw(synthetic_raw()))
    np.savez_compressed(p, **a)
    first = h.grid()
    assert h.grid() is first
    second = copied / "second"
    second.mkdir()
    q = second / G.SSP
    np.savez_compressed(q, **{**a, "stellar": a["stellar"] * 2})
    monkeypatch.setenv("SNCANDLER_SED", str(second))
    np.testing.assert_allclose(h.grid().ssp[:, -1], first.ssp[:, -1] * 2)
    np.savez_compressed(q, **a)
    np.testing.assert_allclose(h.grid().ssp[:, -1], first.ssp[:, -1])
    np.savez_compressed(q, **{**a, "age": a["age"][::-1]})
    with pytest.raises(query.SourceDown, match="age"):
        h.grid()


def test_file_supplied_by_path_has_the_same_axes_as_a_cached_grid(copied):
    from sncandler import hostsed as h

    a = G._ssp(G._Raw(synthetic_raw()))
    p = copied / "other.npz"
    np.savez_compressed(p, **{**a, "age": a["age"][::-1]})
    for load in (h.grid, h.SSPGrid):
        with pytest.raises(query.SourceDown, match="age"):
            load(p)


def test_cached_ssp_rejects_misaligned_or_incomplete_arrays(copied):
    p = copied / G.SSP
    a = G._ssp(G._Raw(synthetic_raw()))
    np.savez_compressed(p, **a)
    assert G.path("ssp") == p
    for key, bad in (("age", a["age"][::-1]), ("lam", a["lam"] * 1.01), ("live_frac", a["live_frac"] * np.nan),
                     ("nebular", a["nebular"][:, :-1]), ("meta", a["meta"].replace("1.3.6", "0.0.0"))):
        np.savez_compressed(p, **{**a, key: bad})
        with pytest.raises(query.SourceDown, match=key):
            G.path("ssp")
    p.write_bytes(b"truncated")
    with pytest.raises(query.SourceDown, match=G.SSP):
        G.path("ssp")


def test_cached_index_matches_band_definitions_and_age_axis(copied, monkeypatch):
    p = copied / G.INDEX
    raw = synthetic_raw()
    a = G._index(G._Raw(raw), sigmas=(0.,))
    # Flat spectra are unchanged by broadening. Reuse their analytic moments for all five nodes.
    a.update({k: np.repeat(v, 5, axis=0) for k, v in a.items() if np.ndim(v) == 3})
    a["sigma"] = np.arange(5.) * 75.
    monkeypatch.setattr(G, "_index", lambda r: a)
    monkeypatch.setattr(G, "GRID_SHA", {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()})
    G.build(raw, copied)
    assert G.path("index") == p and G.path("ssp") == copied / G.SSP
    from sncandler import hostsed as h
    model = h.index_grid()
    assert h.index_grid() is model
    np.savez_compressed(p, **{**a, "meta": a["meta"].replace(G._DN_UNITS, "hostspec's F_nu band means")})
    assert G.path("index") == p  # existing grids used this shorthand
    meta = json.loads(a["meta"])
    meta["bands"]["Hb"][0][0] += 12.
    for key, bad in (("age", a["age"][::-1]), ("sigma", a["sigma"][::-1]), ("meta", json.dumps(meta)), ("Hb_mb", a["Hb_mb"][:, :, :-1])):
        np.savez_compressed(p, **{**a, key: bad})
        with pytest.raises(query.SourceDown, match=key):
            G.path("index")
        for load, args in ((h.index_grid, ()), (h.IndexGrid, (p,))):
            with pytest.raises(query.SourceDown, match=key):
                load(*args)


def test_eazy_copy_refuses_partial_and_swapped_templates(copied, monkeypatch):
    d = copied / G.EAZY
    d.mkdir()
    b = [f"100 {i}\n200 4\n".encode() for i in range(12)]
    monkeypatch.setattr(G, "EAZY_SHA", tuple(hashlib.sha256(x).hexdigest() for x in b))
    for i, data in enumerate(b, 1):
        if i == 12:
            with pytest.raises(G.Missing):
                G.path("eazy")
        (d / G.eazy_name(i)).write_bytes(data)
    # Once the timestamp has settled, a repeated lookup must not even open the files.
    settled = max((d / G.eazy_name(i)).stat().st_ctime_ns for i in range(1,13)) + 60 * 10**9
    monkeypatch.setattr(G.time, "time_ns", lambda: settled)
    assert G.path("eazy") == d
    with mock.patch.object(Path, "open", side_effect=AssertionError("repeated hash")):
        assert G.path("eazy") == d
    G._write(d / G.eazy_name(1), lambda t: t.write_bytes(b[1]))
    with pytest.raises(query.SourceDown, match=G.eazy_name(1)):
        G.path("eazy")


def test_wrong_bagpipes_version_is_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "_index", lambda r: {})  # no broadening if the guard regresses
    with pytest.raises(ValueError, match="version"):
        G.build(synthetic_raw(), tmp_path)
    assert not list(tmp_path.iterdir())


def test_failed_write_preserves_original_and_cleans_up(tmp_path):
    dst = tmp_path / G.SSP
    dst.write_bytes(b"original")

    def interrupted(t):
        t.write_bytes(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        G._write(dst, interrupted)
    assert dst.read_bytes() == b"original" and list(tmp_path.iterdir()) == [dst]


def test_eazy_retries_only_the_unavailable_template(copied, monkeypatch):
    monkeypatch.delenv("SNCANDLER_NO_DOWNLOAD", raising=False)
    one, two = b"SYNTHETIC 1", b"SYNTHETIC 2"
    monkeypatch.setattr(G, "EAZY_SHA", tuple(hashlib.sha256(b).hexdigest() for b in (one, two)))
    url = G.EAZY_URL + G.eazy_name(2)
    response = io.BytesIO()
    error = HTTPError(url, 503, "Backend.max_conn reached", {}, response)
    with mock.patch.object(query, "_read", side_effect=[one, error, two]) as read, mock.patch("time.sleep") as wait:
        d = G.path("eazy")
    assert [call.args[0] for call in read.call_args_list] == [G.EAZY_URL + G.eazy_name(1), url, url]
    assert wait.call_count == 1 and response.closed
    assert (d / G.eazy_name(2)).read_bytes() == two


@pytest.mark.parametrize("code, headers, attempts", [(503, {}, 3), (503, {"Retry-After": "120"}, 1), (404, {}, 1)])
def test_template_retries_stop_on_persistent_errors_or_server_instructions(code, headers, attempts):
    url = G.EAZY_URL + G.eazy_name(1)
    errors = [HTTPError(url, code, "SYNTHETIC", headers, io.BytesIO()) for _ in range(attempts)]
    with mock.patch.object(query, "_read", side_effect=errors) as read, mock.patch("time.sleep") as wait:
        with pytest.raises(query.SourceDown, match=str(code)) as exc:
            G._get(url, G.EAZY_SHA[0], 60)
    if headers:
        assert "Retry-After: 120" in str(exc.value)
    assert read.call_count == attempts and wait.call_count == attempts - 1
    assert all(error.closed for error in errors)


def test_wrong_content_is_refused_and_not_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("SNCANDLER_CACHE", str(tmp_path))
    for k in ("SNCANDLER_SED", "SNCANDLER_NO_DOWNLOAD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(G, "_installed_grids", lambda: None)
    for k in ("eazy", "ssp"):
        with mock.patch.object(query, "_read", return_value=b"<html>not here</html>") as read, pytest.raises(query.SourceDown, match="checksum"):
            G.path(k)
        read.assert_called_once()
        assert G.find(k) is None
    with mock.patch.object(G, "_fetch_eazy"), pytest.raises(query.SourceDown, match="incomplete"):
        G.path("eazy")


def test_built_grids_are_the_validated_ones():
    """REAL: sums of the files that docs/VALIDATION.md was made with (shipped until 0.6.0)."""
    with np.load(G.path("ssp")) as a, np.load(G.path("index")) as b:
        got = [float(a[k].astype(float).sum()) for k in ("stellar", "nebular", "live_frac")] + [float(b[k].astype(float).sum()) for k in ("dn_b", "dn_r", "HdA_s1", "Fe5335_s2")]
    assert got == pytest.approx(REFERENCE, rel=1e-6)


REFERENCE = [4977.14871, 2058.71306, 209.34291, 126362129, 127018255, -14.6582602, 18613.7195]


def test_unlicensed_files_stay_out_of_the_repository():
    if (ROOT / ".git").exists():
        output = subprocess.check_output(["git", "ls-files", "-z", "src/sncandler/data"], cwd=ROOT, text=True)
        names = output.split("\0")
    else:  # extracted source distribution
        names = [str(p.relative_to(ROOT)) for p in (ROOT / "src/sncandler/data").rglob("*") if p.is_file()]
    assert not [n for n in names if any(w in n for w in ("bc03", "eazy", "emiles", "galaxev", "fsps"))]

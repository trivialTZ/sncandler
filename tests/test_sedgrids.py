"""Fetching and building the templates that do not ship.  SYNTHETIC grids, except where a test says REAL."""
import io
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from astropy.io import fits

from sncandler import query, sedgrids as G

ROOT = Path(__file__).resolve().parents[1]


def synthetic_raw():
    """Seven flat 'metallicity' grids whose flux is Z x (1 + age / Gyr), one emission line, nebular continuum = young bin number."""
    lam, ages = np.linspace(900.0, 7000.0, 400), np.concatenate([[0.0], np.logspace(5.5, 10.2, 60)])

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


def test_missing_templates_are_explained_and_nothing_is_fetched(tmp_path, monkeypatch):
    monkeypatch.setenv("SNCANDLER_CACHE", str(tmp_path))
    monkeypatch.delenv("SNCANDLER_SED", raising=False)
    with mock.patch.object(query, "_read", side_effect=AssertionError("network")):
        for k in G.SETS:
            assert G.find(k) is None
            with pytest.raises(G.Missing, match="sncandler data --sed --get"):
                G.path(k)


def test_a_folder_from_another_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("SNCANDLER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SNCANDLER_SED", str(tmp_path))
    (tmp_path / G.SSP).write_bytes(b"x")
    assert G.path("ssp") == tmp_path / G.SSP and G.find("eazy") is None


def test_wrong_content_is_refused_and_not_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("SNCANDLER_CACHE", str(tmp_path))
    for k in ("SNCANDLER_SED", "SNCANDLER_NO_DOWNLOAD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(G, "_installed_grids", lambda: None)
    for k in ("eazy", "ssp"):
        with mock.patch.object(query, "_read", return_value=b"<html>not here</html>"), pytest.raises(query.SourceDown, match="checksum"):
            G.path(k)
        assert G.find(k) is None


def test_built_grids_are_the_validated_ones():
    """REAL: sums of the files that docs/VALIDATION.md was made with (shipped until 0.6.0)."""
    with np.load(G.path("ssp")) as a, np.load(G.path("index")) as b:
        got = [float(a[k].astype(float).sum()) for k in ("stellar", "nebular", "live_frac")] + [float(b[k].astype(float).sum()) for k in ("dn_b", "dn_r", "HdA_s1", "Fe5335_s2")]
    assert got == pytest.approx(REFERENCE, rel=1e-6)


REFERENCE = [4977.14871, 2058.71306, 209.34291, 126362129, 127018255, -14.6582602, 18613.7195]


def test_unlicensed_files_stay_out_of_the_repository():
    r = subprocess.run(["git", "ls-files", "src/sncandler/data"], cwd=ROOT, capture_output=True, text=True)
    names = r.stdout.split() if r.returncode == 0 else []
    assert not [n for n in names if any(w in n for w in ("bc03", "eazy", "emiles", "galaxev", "fsps"))]

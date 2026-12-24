"""look.montage on SYNTHETIC images: every letter belongs to its own panel, and the key says why an image is missing."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from sncandler import look, query

plt = pytest.importorskip("matplotlib")
Image = pytest.importorskip("PIL.Image")


def tile(ra, dec, size, px):
    b = io.BytesIO()
    Image.new("RGB", (px, px), (40, 40, 40)).save(b, "JPEG")
    return b.getvalue()


def test_a_distant_candidate_keeps_its_letter_in_its_own_panel(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    figs, save = [], Figure.savefig
    monkeypatch.setattr(Figure, "savefig", lambda self, f, *a, **k: (figs.append(self), save(self, f, *a, **k)))
    rows = [dict(id=f"SN{i}", ra=150.0, dec=0.0, candidates=dict(near=(150 + 3 / 3600, 0.0), far=(150 + x / 3600, y / 3600)))
            for i, (x, y) in enumerate([(300, 0), (-300, 0), (0, 400), (0, -400), (160, 0), (0, 165)])]
    look.montage(rows, tmp_path / "m", fetch=tile)
    figs[0].canvas.draw()
    n = 0
    for a in figs[0].axes:
        for t in a.texts:
            if a.get_title() and t.get_text()[:1] in ("A", "B"):
                n += 1
                box, home = t.get_window_extent(), a.get_window_extent()
                assert home.x0 - 1 <= box.x0 and box.x1 <= home.x1 + 1 and home.y0 - 1 <= box.y0 and box.y1 <= home.y1 + 1, (a.get_title(), t.get_text())
    assert n == 12
    key = pd.read_csv(tmp_path / "m_key.csv").set_index("id")
    out = {i: {json.loads(r.letters)[k]: v for k, v in json.loads(r.outside).items()} for i, r in key.iterrows()}
    assert out == {"SN0": {"far": 300}, "SN1": {"far": 300}, "SN2": {"far": 400}, "SN3": {"far": 400}, "SN4": {}, "SN5": {}}
    assert (key.image_status == "ok").all() and key.image.all()


def test_the_key_tells_an_outage_from_no_coverage(tmp_path):
    def down(*a):
        raise query.SourceDown("SYNTHETIC")
    row = [dict(id="SN", ra=150.0, dec=0.0, candidates=dict(a=(150 + 3 / 3600, 0.0)))]
    for f, status in ((down, "down"), (lambda *a: None, "no coverage")):
        look.montage(row, tmp_path / "m", fetch=f)
        key = pd.read_csv(tmp_path / "m_key.csv")
        assert key.image_status[0] == status and not np.bool_(key.image[0])


def test_montage_preflights_all_positions_and_supports_many_candidates(tmp_path):
    calls = []

    def fetch(*a):
        calls.append(a)
        return b"bad JPG, SYNTHETIC corrupt image"

    row = dict(id="SN", ra=150., dec=2., candidates={f"C{i}": (150. + i/3600., 2.) for i in range(27)})
    out = tmp_path / "review" / "page"
    for bad in (dict(row, ra=np.nan), dict(row, candidates={"C": (0, -999)})):
        with pytest.raises(ValueError, match="position"):
            look.montage([row, bad], out, fetch=fetch)
    for options in (dict(per_page=0), dict(ncol=-1)):
        with pytest.raises(ValueError, match="positive"):
            look.montage([row], out, fetch=fetch, **options)
    assert not calls
    files = look.montage([row], out, fetch=fetch)
    assert len(files) == 1 and files[0].is_file()
    key = pd.read_csv(tmp_path / "review" / "page_key.csv")
    assert key.image_status[0] == "down"
    labels = json.loads(key.letters[0])
    assert len(labels) == 27 and "AA" in labels and set(labels.values()) == set(row["candidates"])
    with pytest.raises(ValueError, match="row"):
        look.montage([], out, fetch=fetch)
    pd.testing.assert_frame_equal(key, pd.read_csv(tmp_path / "review" / "page_key.csv"))

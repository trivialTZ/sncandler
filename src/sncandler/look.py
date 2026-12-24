"""Look at hosts by eye without fooling yourself: a montage whose candidates carry random letters and whose key is a separate file."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import query, sky


def _letter(index):
    """A to Z, then AA, AB, ... for crowded fields."""
    name = ""
    n = index + 1
    while n:
        n, k = divmod(n - 1, 26)
        name = chr(65 + k) + name
    return name


def montage(rows, out, per_page=30, ncol=6, seed=0, fetch=query.cutout):
    """rows: list of dicts with id, ra, dec and candidates = {name: (ra, dec)}.

    Writes <out>_p1.png ... and <out>_key.csv.  Panels are shuffled and candidates lettered at random, so a reader
    cannot tell which one the rule chose.  Write your reading down before opening the key.

    A panel reaches at most 170" from the transient.  A candidate farther out (a big nearby galaxy) is an arrow at the edge, with its
    letter and distance.  Key columns: panel, id, letters, image (was there one), image_status ('ok', 'no coverage', or 'down': ask
    again) and outside (the letters off the image, with their distances in arcsec).
    """
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    from . import _style, hosts
    if any(not isinstance(v, (int, np.integer)) or v < 1 for v in (ncol, per_page)):
        raise ValueError("ncol and per_page must be positive integers")
    if not len(rows):
        raise ValueError("give at least one row for the montage")
    checked = []
    for i, r in enumerate(rows):
        try:
            ra, dec = hosts._position(r["ra"], r["dec"])
            candidates = {k: hosts._position(*p) for k, p in r["candidates"].items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"row {i}: invalid position for transient or candidate") from exc
        checked.append(dict(id=r["id"], ra=ra, dec=dec, candidates=candidates))
    rng, out = np.random.default_rng(seed), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [checked[i] for i in rng.permutation(len(checked))]
    key, pages = [], []
    for pg in range(0, len(rows), per_page):
        part = rows[pg:pg + per_page]
        nrow = int(np.ceil(len(part) / ncol))
        with _style.theme("light", size=9) as c:
            fig = Figure(figsize=(ncol * 2.4, nrow * 2.5), dpi=120)
            ax = fig.subplots(nrow, ncol, squeeze=False)
            for a in ax.ravel():
                a.set_axis_off()
            for i, r in enumerate(part):
                a, panel = ax.ravel()[i], pg + i + 1
                off = {k: sky.offsets(p[0], p[1], r["ra"], r["dec"]) for k, p in r["candidates"].items()}
                half = float(np.clip(1.35 * max([np.hypot(*o) for o in off.values()] + [0]), 15, 170))
                try:
                    img = fetch(r["ra"], r["dec"], 2 * half, 320)
                    status = "ok" if img is not None else "no coverage"
                except query.SourceDown:
                    img, status = None, "down"
                letters, outside = {}, {}
                if img is not None:
                    try:
                        pixels = imread(io.BytesIO(img), format="jpg")
                    except (OSError, ValueError):  # a truncated tile is no evidence for an empty field
                        img, status = None, "down"
                    else:
                        a.imshow(pixels, extent=(half, -half, -half, half))
                if img is None:
                    a.text(0, -.4 * half, "no image" if status == "no coverage" else "image server down", ha="center", color=c.muted)
                a.plot(0, 0, "+", color=c.bad, ms=10, mew=1.3)
                names = list(off)
                for n, j in enumerate(rng.permutation(len(names))):
                    x, y = off[names[j]]
                    letter = _letter(n)
                    letters[letter] = names[j].item() if isinstance(names[j], np.generic) else names[j]
                    if max(abs(x), abs(y)) < half:
                        a.plot(x, y, "o", mfc="none", mec="cyan", ms=12)
                        up = 1 if y < .8 * half else -2          # below the circle at the upper edge: text is not cut at the panel
                        a.text(np.clip(x, -.93 * half, .93 * half), y + 0.09 * half * up, letter, color="yellow", ha="center", weight="bold")
                    else:
                        d = float(np.hypot(x, y))
                        u, v = x / max(abs(x), abs(y)), y / max(abs(x), abs(y))
                        a.annotate("", (.97 * half * u, .97 * half * v), (.8 * half * u, .8 * half * v), arrowprops=dict(arrowstyle="->", color="cyan"))
                        a.text(.68 * half * u, .68 * half * v, f'{letter} {d:.0f}"', color="yellow", ha="center", va="center", weight="bold")
                        outside[letter] = round(d)
                bar = 10 if half < 60 else 30
                a.plot([half * .9, half * .9 - bar], [-half * .9] * 2, color="white", lw=1.5)
                a.text(half * .9 - bar / 2, -half * .84, f'{bar}"', color="white", fontsize=7, ha="center")
                a.set_xlim(half, -half)
                a.set_ylim(-half, half)
                a.set_title(str(panel), fontsize=8, pad=2, loc="center")
                key.append(dict(panel=panel, id=r["id"], letters=json.dumps(letters), image=img is not None, image_status=status,
                                outside=json.dumps(outside)))
            fig.subplots_adjust(left=.005, right=.995, top=1 - .16 / (nrow * 2.5), bottom=.005, wspace=.03, hspace=.1)
            f = Path(f"{out}_p{pg // per_page + 1}.png")
            fig.savefig(f)
        pages.append(f)
    pd.DataFrame(key).to_csv(f"{out}_key.csv", index=False)
    return pages

"""One look for every figure the package draws, on a light or a dark page.  Needs matplotlib.

    with _style.theme("dark") as c:            # c.blue, c.amber, c.teal, c.violet, c.ink, c.muted, c.grid, c.surface
        fig, ax = plt.subplots()
        ...
        _style.save(fig, "out.png")

Colours keep one order (blue, amber, teal, violet): checked for colour-blind readers on both surfaces.  Never blue against
violet without another mark.  Bands: g teal, r amber, i violet, each with its own marker.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

LIGHT = dict(name="light", surface="#ffffff", ink="#1f2328", muted="#59636e", grid="#e4e8ec", edge="#d1d9e0",
             blue="#2563EB", amber="#D97706", teal="#0D9488", violet="#8B5CF6", bad="#CF222E", soft="#f6f8fa")
DARK = dict(name="dark", surface="#0d1117", ink="#f0f6fc", muted="#9198a1", grid="#21262d", edge="#3d444d",
            blue="#3B82F6", amber="#D98A0B", teal="#12A594", violet="#9B7BF7", bad="#F85149", soft="#151b23")
SERIES = ("blue", "amber", "teal", "violet")
BANDS = {"g": ("teal", "o"), "r": ("amber", "s"), "i": ("violet", "D"), "c": ("teal", "o"), "o": ("amber", "s"), "u": ("blue", "^"),
         "z": ("blue", "v"), "b": ("blue", "^"), "v": ("teal", "o")}
FONTS = ["Inter", "Arial", "Helvetica Neue", "DejaVu Sans"]      # Arial before Helvetica Neue: matplotlib finds no bold face in the latter


def colours(mode="light"):
    """The colours of one theme as attributes."""
    return SimpleNamespace(**(DARK if mode == "dark" else LIGHT))


def band(name, c):
    """(colour, marker) of a filter by its last letter: 'ztfg' -> teal circle."""
    k, m = BANDS.get(str(name)[-1:].lower(), ("blue", "o"))
    return getattr(c, k), m


@contextmanager
def theme(mode="light", size=11):
    """matplotlib settings for one figure; the settings outside are left alone."""
    import matplotlib as mpl
    from cycler import cycler
    c = colours(mode)
    rc = {"figure.facecolor": c.surface, "axes.facecolor": c.surface, "savefig.facecolor": c.surface, "font.family": "sans-serif",
          "font.sans-serif": FONTS, "font.size": size, "text.color": c.ink, "axes.labelcolor": c.muted, "axes.edgecolor": c.edge,
          "axes.titlecolor": c.ink, "axes.titlesize": size + 1, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
          "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.axisbelow": True, "axes.grid": False,
          "grid.color": c.grid, "grid.linewidth": 0.8, "xtick.color": c.edge, "ytick.color": c.edge, "xtick.labelcolor": c.muted,
          "ytick.labelcolor": c.muted, "xtick.labelsize": size - 1, "ytick.labelsize": size - 1, "legend.frameon": False,
          "legend.fontsize": size - 1, "lines.linewidth": 2, "lines.markersize": 5, "axes.unicode_minus": True,
          "axes.prop_cycle": cycler(color=[getattr(c, k) for k in SERIES]), "mathtext.fontset": "dejavusans"}
    with mpl.rc_context(rc):
        yield c


def sky_axis(ax, image, size_arcsec, bar=None):
    """An image (north up, east left, size_arcsec on a side) without ticks, with a scale bar.  Coordinates are arcsec east, north."""
    h = size_arcsec / 2
    ax.imshow(image, extent=(h, -h, -h, h), interpolation="lanczos")
    ax.set_xlim(h, -h)
    ax.set_ylim(-h, h)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    bar = bar or min((5, 10, 20, 30, 60, 120, 300, 600), key=lambda b: abs(b - 0.22 * size_arcsec))
    x, y = 0.92 * h, -0.90 * h
    ax.plot([x, x - bar], [y, y], color="white", lw=2.2, solid_capstyle="butt")
    ax.text(x - bar / 2, y + 0.03 * size_arcsec, f"{bar // 60}'" if bar >= 60 else f'{bar}"', color="white", ha="center", va="bottom", fontsize=9)


def save(fig, path, width_px=None, quality=90, colours_png=128):
    """Write a figure.  width_px: exact pixel width.  .png: palette of colours_png colours (charts); .webp: photographs."""
    import io

    from PIL import Image
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=(width_px + 0.5) / fig.get_figwidth() if width_px else 150)
    im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".webp":
        im.save(path, quality=quality, method=6)
    elif colours_png:
        im.quantize(colours_png, dither=Image.Dither.NONE).save(path, optimize=True)
    else:
        im.save(path, optimize=True)
    return path

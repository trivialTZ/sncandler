"""The catalogue source nearest to a supernova need not be its host: SN 2007af in NGC 5584.

    python examples/find_the_host.py [--theme light|dark|both] [--out DIR]

Downloads the public catalogues around one position (Legacy Surveys, Pan-STARRS, SDSS, DESI, HyperLEDA, NED ...) and two
colour images from the Legacy Surveys viewer, a few MB in all.  About a minute the first time, seconds after that (replies
are cached).  Needs matplotlib and Pillow, and no account.
"""
import argparse
import io
from pathlib import Path

import numpy as np

from sncandler import query, sky

NAME, RA, DEC, Z = "SN 2007af", 215.587583, -0.393778, 0.0055           # SIMBAD; dossier.sesame(NAME) looks them up
GALLERY = Path(__file__).resolve().parents[1] / "assets" / "gallery"


def science():
    """The host sncandler picks, and what a nearest-neighbour match picks from the same tables."""
    decision, down, tables = query.find_host(RA, DEC, Z)
    print(decision)
    if down:
        print("archives that did not answer:", ", ".join(down))

    t = tables["ls"]                                                       # Legacy Surveys sources near the supernova
    t = t[t.type.astype(str).str.strip() != "DUP"]
    east, north = sky.offsets(t.ra.to_numpy(float), t.dec.to_numpy(float), RA, DEC)
    t = t.assign(east=east, north=north, away=np.hypot(east, north)).sort_values("away")

    big = tables.get("leda")                                               # the host's catalogued ellipse (HyperLEDA)
    if big is None or not len(big):
        raise SystemExit("HyperLEDA (VizieR) did not answer; try again later")
    big = big[big.name == decision.host.name].iloc[0]
    e, n = sky.offsets(big.ra, big.dec, RA, DEC)
    on_galaxy = sky.ellipse_radius(t.east.to_numpy() - e, t.north.to_numpy() - n, big.a_arcsec, big.q, np.radians(big.pa_deg)) <= 1
    return dict(host=decision, near=t.iloc[0], pieces=t[on_galaxy], ellipse=(e, n, big.a_arcsec, big.q, big.pa_deg))


def outline(e, n, a, q, pa_deg):
    """An ellipse on the sky as (east, north) points; position angle from north through east."""
    t, pa = np.linspace(0, 2 * np.pi, 200), np.radians(pa_deg)
    u, v = a * np.cos(t), a * q * np.sin(t)
    return e + u * np.sin(pa) + v * np.cos(pa), n + u * np.cos(pa) - v * np.sin(pa)


def photo(ra, dec, size, pixels):
    from PIL import Image
    return Image.open(io.BytesIO(query.cutout(ra, dec, size, pixels)))


def draw(r, mode, path):
    import matplotlib.pyplot as plt
    from matplotlib.patheffects import withStroke

    from sncandler import _style
    near, host = r["near"], r["host"]
    on = _style.colours("dark")                                            # marks on a dark photograph: the same in both themes
    halo = [withStroke(linewidth=2, foreground=on.surface, alpha=0.6)]
    w, h, top = 838, 559, 58                                               # pixels: the card, and the title strip
    wide, mid = 356.0, (-61.0, 23.0)                                       # arcsec: width of the picture; its centre from the supernova
    left, up = mid[0] + wide / 2, mid[1] + wide / 2 * (h - top) / w
    with _style.theme(mode) as c:
        fig = plt.figure(figsize=(4.19, 2.8))
        fig.text(0, 0.985, "The nearest source is not the host", fontsize=13, fontweight="bold", color=c.ink, va="top")
        ax = fig.add_axes([0, 0, 1, 1 - top / h])
        ra = RA + mid[0] / 3600 / np.cos(np.radians(DEC))
        ax.imshow(photo(ra, DEC + mid[1] / 3600, wide, w), extent=(left, left - wide, mid[1] - wide / 2, mid[1] + wide / 2))
        ax.set(xlim=(left, left - wide), ylim=(2 * mid[1] - up, up))
        ax.axis("off")
        ax.plot(r["pieces"].east, r["pieces"].north, "o", ms=2.6, mfc="none", mec="white", mew=0.45, alpha=0.8)
        ax.plot(*outline(*r["ellipse"]), color=on.teal, lw=1.8)
        ax.plot([-7, left - wide * 556 / w], [2, up - wide * 200 / w], color="white", lw=0.8)
        ax.text(1, -8, NAME, color="white", fontsize=8.5, ha="center", va="top", fontweight="bold", path_effects=halo)

        # a close look at the supernova's position, with the half-light ellipse of the nearest source
        zoom, side = 12.0, 268
        box = fig.add_axes([(w - side - 14) / w, 1 - (top + 14 + side) / h, side / w, side / h])
        box.imshow(photo(RA, DEC, zoom, 256), extent=(zoom / 2, -zoom / 2, -zoom / 2, zoom / 2), interpolation="lanczos")
        box.set(xlim=(zoom / 2, -zoom / 2), ylim=(-zoom / 2, zoom / 2), xticks=[], yticks=[])
        for s in box.spines.values():
            s.set(visible=True, color="white", linewidth=0.8)
        a, q, pa, _ = sky.tractor_ellipse(np.array([near.type]), *(np.array([near[k]], float) for k in ("shape_r", "shape_e1", "shape_e2")))
        box.plot(*outline(near.east, near.north, a[0], q[0], np.degrees(pa[0])), color=on.amber, lw=1.8)
        for x in (ax, box):
            x.plot(0, 0, "+", color="white", ms=9, mew=1.7)

        mag = 22.5 - 2.5 * np.log10(near.flux_r)
        for y, colour, size, line in ((371, "white", 3.2, f"{len(r['pieces'])} catalogue sources"),
                                      (413, on.amber, 6, f"Nearest: {near.away:.1f}\" away\nmagnitude {mag:.1f}"),
                                      (486, on.teal, 6, f"Host: {host.host.name.replace('NGC', 'NGC ')}\nprobability {host.p_host:.3f}")):
            ax.plot(left - wide * 568 / w, up - wide * (y - top) / w, "o", ms=size, mfc="none", mec=colour, mew=size / 4)
            ax.text(left - wide * 587 / w, up - wide * (y - 13 - top) / w, line, color="white", fontsize=8.5, va="top",
                    linespacing=1.25, path_effects=halo)
        _style.save(fig, path, width_px=w, quality=88)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=GALLERY)
    ap.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    args = ap.parse_args()
    result = science()
    n = result["near"]
    print(f"nearest catalogue source: {n.away:.2f}\" away, r = {22.5 - 2.5 * np.log10(n.flux_r):.1f}, type {n.type}; "
          f"{len(result['pieces'])} catalogue sources lie on the galaxy")
    for mode in ("light", "dark") if args.theme == "both" else (args.theme,):
        print(path := args.out / f"find-the-host-{mode}.webp")
        draw(result, mode, path)

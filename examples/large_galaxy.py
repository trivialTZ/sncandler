"""The stellar mass of a large nearby galaxy, M101: from its catalogue row, and from one ellipse laid on every image.

    python examples/large_galaxy.py [--theme light|dark|both] [--out DIR]

Downloads images of M101 from GALEX (MAST), the Legacy Surveys and WISE (Legacy Surveys viewer), about 30 MB, and the stellar
templates of the fit once per machine (250 MB).  Two to ten minutes the first time, about 15 s after that (replies are cached).
If an archive does not answer, another image takes its place, the script says so, and the mass can move by a few per cent.
Needs matplotlib and Pillow, and no account.
"""
import argparse
from pathlib import Path

import numpy as np

from sncandler import bigphot, measure, query

RA, DEC, Z = 210.802417, 54.34875, 0.000811                            # M101 (SIMBAD); dossier.sesame("M101") looks them up
SHOWN = {"NUV": "Ultraviolet", "r": "Visible", "W1": "Infrared"}
GALLERY = Path(__file__).resolve().parents[1] / "assets" / "gallery"


def science():
    """Images, the matched ellipse, and log10 stellar mass (value, minus, plus) by three routes at one distance."""
    images = bigphot.measure(RA, DEC, Z, keep_images=True)                 # the same ellipse on every band, UV to infrared
    phot = bigphot.assemble(RA, DEC, Z)                                    # its fluxes, Milky Way dust removed, and a distance
    distance = phot.host["distance"]
    fit = bigphot.fit(phot, Z, distance)

    row = query.legacy_surveys(RA, DEC, 30)
    row = row.loc[row.flux_r.idxmax()]                                     # the brightest catalogue row at the centre
    cat = measure.mass_from_tractor(row, Z, bigphot.z_cmb_for_distance(distance["mpc"], Z))
    cat_err = np.sqrt(cat["sig_total"] ** 2 - cat["sig_dist"] ** 2)        # the distance is common to all three

    pub = bigphot.z0mgs(RA, DEC).iloc[0]                                   # Leroy et al. 2019, moved to the same distance
    pub_logm = pub.logmass + 2 * np.log10(distance["mpc"] / pub.dist_mpc)
    mid = fit["logm_p50"]
    return images, dict(catalogue=(cat["logm"], cat_err, cat_err), images=(mid, mid - fit["logm_p16_tot"], fit["logm_p84_tot"] - mid),
                        published=(pub_logm, pub.e_logmass, pub.e_logmass)), phot, fit


def draw(images, masses, mode, path):
    import matplotlib.pyplot as plt
    from matplotlib.patheffects import withStroke

    from sncandler import _style
    w, h, side, gap, top = 838, 559, 270, 14, 58                           # pixels
    on = _style.colours("dark")
    reach = 1.06 * images["aperture_arcsec"]
    with _style.theme(mode) as c:
        fig = plt.figure(figsize=(4.19, 2.8))
        fig.text(0, 0.985, "The catalogue gives M101 too little mass", fontsize=13, fontweight="bold", color=c.ink, va="top")
        for k, (band, text) in enumerate(SHOWN.items()):
            image, _, radius, scale = images["images"][band]               # radius in arcsec, scale in arcsec per pixel
            image = image - images["bands"][band]["sky_level"]
            bright = np.nanpercentile(image[radius < 0.3 * images["galaxy"]["a25"]], 99)
            ax = fig.add_axes([k * (side + gap) / w, 1 - (top + side) / h, side / w, side / h])
            half = [n * scale / 2 for n in image.shape]
            box = (-half[1], half[1], -half[0], half[0])
            ax.imshow(np.arcsinh(12 * image / bright), origin="lower", extent=box, cmap="gray", vmin=0, vmax=np.arcsinh(12))
            ax.contour(radius, levels=[images["aperture_arcsec"]], extent=box, colors=[on.teal], linewidths=1.8)
            ax.set(xlim=(-reach, reach), ylim=(-reach, reach))
            ax.axis("off")
            ax.text(0.5, 0.09, text, transform=ax.transAxes, color="white", fontsize=8.5, fontweight="bold", ha="center",
                    path_effects=[withStroke(linewidth=2, foreground="black", alpha=0.7)])

        ax = fig.add_axes([0.345, 42 / h, 0.655, 168 / h])
        for y, key, text, colour in ((2, "catalogue", "Catalogue row", c.amber), (1, "images", "Ellipse on images", c.teal),
                                     (0, "published", "Published value", c.muted)):
            m, lo, hi = masses[key]
            x = 10 ** (np.array([m, m - lo, m + hi]) - 9)                  # billion Suns
            ax.plot(x[1:], [y, y], color=colour, lw=2.4, solid_capstyle="butt")
            ax.plot(x[0], y, "o", color=colour, ms=8, mec=c.surface, mew=1)
            ax.text(-0.527, y, text, transform=ax.get_yaxis_transform(), color=c.ink, fontsize=8.5, va="center")
            right = key == "catalogue"
            ax.text(x[2] * 1.12 if right else x[1] / 1.12, y, f"{x[0]:.2g} billion Suns" if right else f"{x[0]:.0f}",
                    color=c.ink, fontsize=8.5, fontweight="bold", va="center", ha="left" if right else "right")
        ax.set(xscale="log", xlim=(0.7, 42), ylim=(-0.6, 2.6), yticks=[])
        ax.set_xticks([1, 3, 10, 30], ["1 billion", "3", "10", "30 billion"])
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", which="major")
        ax.spines["left"].set_visible(False)
        _style.save(fig, path, width_px=w, quality=90)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=GALLERY)
    ap.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    args = ap.parse_args()
    images, masses, phot, fit = science()
    distance = phot.host["distance"]
    print(f"{images['galaxy']['name']}: one ellipse, semi-major axis {images['aperture_arcsec']:.0f}\", "
          f"at {distance['mpc']:.2f} Mpc ({distance['source']})")
    for key, (m, lo, hi) in masses.items():
        print(f"  log10 M* {key:10s} {m:.2f} -{lo:.2f} +{hi:.2f}   ({10 ** (m - 9):.1f} billion Suns)")
    print(f"  grade of the image mass: {fit['grade']['logm']}")
    for x in phot.checks["flags"]:
        if x["code"].endswith("_down"):
            print("  " + x["text"])
    for mode in ("light", "dark") if args.theme == "both" else (args.theme,):
        draw(images, masses, mode, args.out / f"large-galaxy-{mode}.webp")
        print(args.out / f"large-galaxy-{mode}.webp")

"""From a supernova's position to its host's mass, star formation and age: SN 2007af in NGC 5584, ultraviolet to infrared.

    python examples/fit_a_galaxy.py [--theme light|dark|both] [--out DIR]

Downloads images from GALEX (MAST), the Legacy Surveys and WISE (Legacy Surveys viewer), about 50 MB, and the stellar templates
of the fit once per machine (250 MB).  About five minutes the first time, 5 s after that (replies are cached).
Needs matplotlib and Pillow, and no account.
"""
import argparse
from pathlib import Path

import numpy as np

from sncandler import bigphot, frames, hostsed, query

NAME, RA, DEC, Z = "SN 2007af", 215.587583, -0.393778, 0.0055           # SIMBAD; dossier.sesame(NAME) looks them up
GALLERY = Path(__file__).resolve().parents[1] / "assets" / "gallery"


def science():
    """Photometry in every band, the fit, and the fluxes its models predict (one row per draw)."""
    g = query.find_host(RA, DEC, Z)[0].host                                # the galaxy, with its own redshift
    phot = hostsed.assemble(g.ra, g.dec, g.zspec)                          # a galaxy this large is measured on images (bigphot)
    if phot.checks.get("method") == "bigphot":
        fit, draws = bigphot.fit(phot, g.zspec, phot.host["distance"], return_draws=True)
    else:
        fit, draws = hostsed.fit(phot, g.zspec, frames.zcmb(g.zspec, g.ra, g.dec), return_draws=True)
    return phot, fit, draws


def draw(phot, fit, draws, mode, path):
    import matplotlib.pyplot as plt

    from sncandler import _style
    w, h = 838, 559                                                        # pixels
    t = phot.table[(phot.table.status == "ok") & phot.table.fit.astype(bool)]
    lam = np.array([hostsed.BANDS[b].lam_um for b in t.band])
    with _style.theme(mode) as c:
        fig = plt.figure(figsize=(4.19, 2.8))
        fig.text(0, 0.985, "From starlight to mass, star formation, age", fontsize=13, fontweight="bold", color=c.ink, va="top")
        ax = fig.add_axes([116 / w, 188 / h, 1 - 116 / w, 1 - (188 + 62) / h])
        for x, b in zip(lam, t.band):                                      # what 95 % of the fitted models predict
            lo, hi = np.percentile(draws[f"flux_{b}"], [2.5, 97.5]) / 1e3
            ax.fill_between([x / 1.1, x * 1.1], lo, hi, color=c.teal, alpha=0.7, lw=0)
        ax.errorbar(lam, t.flux / 1e3, t.err_total / 1e3, fmt="o", color=c.ink, ms=5, elinewidth=1.4, mec=c.surface, mew=0.6, zorder=3)
        for name, start, y in (("GALEX", "galex", 20), ("Legacy Surveys", "decam", 36), ("WISE", "wise", 23)):
            x = lam[t.band.str.startswith(start).to_numpy()]
            ax.text(np.sqrt(x.min() * x.max()), y, name, color=c.muted, fontsize=8.5, ha="center")
        host = phot.host["name"].replace("NGC", "NGC ")
        ax.text(0.135, 172, f"{host}, host of {NAME}", color=c.ink, fontsize=8.5, va="center")
        ax.plot(1.32, 13.5, "o", color=c.ink, ms=5)
        ax.text(1.5, 13.5, "measured", color=c.ink, fontsize=8.5, va="center")
        ax.fill_between([1.32 / 1.07, 1.32 * 1.07], 8.0, 9.3, color=c.teal, alpha=0.7, lw=0)
        ax.text(1.5, 8.6, "fitted model", color=c.ink, fontsize=8.5, va="center")
        ax.set(xscale="log", yscale="log", xlim=(0.125, 5.8), ylim=(6, 230))
        ax.set_xticks([0.2, 0.5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4 µm"])
        ax.set_yticks([10, 30, 100], ["10", "30", "100 mJy"])
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", which="major")

        f = {k: 10 ** fit[k] for k in fit if k.startswith(("logm_p", "log_sfr_p", "log_age_lw_p"))}
        for x, what, value, unit, grade in (
                (0, "Mass in stars (Suns)", f"{f['logm_p50'] / 1e9:.1f} billion", f"{f['logm_p16_tot'] / 1e9:.0f} to {f['logm_p84_tot'] / 1e9:.0f}", "logm"),
                (0.37, "New stars (Suns)", f"{f['log_sfr_p50']:.1f} a year", f"{f['log_sfr_p16_tot']:.1f} to {f['log_sfr_p84_tot']:.1f}", "log_sfr"),
                (0.70, "Age of the light", f"{f['log_age_lw_p16w']:.0f} to {f['log_age_lw_p84w']:.0f} billion", "years", "log_age_lw")):
            fig.text(x, 121 / h, what, color=c.muted, fontsize=8.5, va="top")
            fig.text(x, 88 / h, value, color=c.ink, fontsize=11, fontweight="bold", va="top")
            fig.text(x, 46 / h, f"{unit}, grade {fit['grade'][grade]}", color=c.muted, fontsize=8.5, va="top")
        _style.save(fig, path, width_px=w)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=GALLERY)
    ap.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    args = ap.parse_args()
    phot, fit, draws = science()
    print(phot.table[["band", "flux", "err_total", "status", "fit"]].to_string(index=False))
    print(f"distance {phot.host['distance']['mpc']:.1f} Mpc ({phot.host['distance']['source']}); "
          f"chi2 {fit['chi2_min']:.1f} for {fit['n_bands']} bands")
    for key, text in (("logm", "log10 M* / Msun"), ("log_sfr", "log10 SFR / (Msun/yr)"), ("log_age_lw", "log10 age of the light / Gyr")):
        lo, hi = ("p16w", "p84w") if key == "log_age_lw" else ("p16_tot", "p84_tot")
        print(f"  {text}: {fit[key + '_p50']:.2f} ({fit[f'{key}_{lo}']:.2f} to {fit[f'{key}_{hi}']:.2f}), grade {fit['grade'][key]}")
    for mode in ("light", "dark") if args.theme == "both" else (args.theme,):
        draw(phot, fit, draws, mode, args.out / f"fit-a-galaxy-{mode}.png")
        print(args.out / f"fit-a-galaxy-{mode}.png")

"""Measure how fast a supernova expands, from the silicon line in its public spectra.

    python examples/measure_a_spectrum.py [--out DIR] [--theme light|dark|both]

Needs matplotlib.  Downloads five spectra of SN 2011fe from WISeREP (no key, about 0.5 MB, under a minute; cached afterwards).
Spectra: Pereira et al. 2013, A&A 554, A27 (Nearby Supernova Factory), from WISeREP (Yaron & Gal-Yam 2012, PASP 124, 668).
"""
import argparse
from pathlib import Path

import numpy as np

from sncandler import _style, services, snspec

NAME = "SN 2011fe"
T_MAX = 55814.51                      # day of maximum light in B, MJD (Pereira et al. 2013, Table 3)
DAYS = (-15, -10, -5, 0, 10)          # wanted days from maximum light; the nearest spectrum of the series is taken
XLIM = (5700, 6660)                   # rest wavelength shown, Angstrom


def measure():
    """[(days from maximum, spectrum in the rest frame, line measurement)], one per spectrum."""
    z = float(services.wiserep_objects(NAME).redshift.iloc[0])                      # heliocentric
    table = services.wiserep_spectra(NAME)
    table = table[table.group == "SNfactory"]
    table = table.assign(day=(table.mjd - T_MAX) / (1 + z))
    nearest = [(table.day - d).abs().idxmin() for d in DAYS]

    out = []
    for row, spec, note in services.wiserep_download(table.loc[nearest]):
        if spec is None:
            raise SystemExit(f"spectrum {row['spec_id']}: {note}")
        line = snspec.measure_line(spec.wave_obs, spec.flux, z=z, line="Si6355", medium="air", res_kms=300)
        spec["wave_rest"] = snspec.rest_wave(spec.wave_obs, z)
        out.append((row["day"], spec, line))
    return sorted(out, key=lambda r: r[0])


def draw(rows, mode, path):
    import matplotlib.pyplot as plt
    rest = snspec.LINES["Si6355"][0]
    with _style.theme(mode, size=17) as c:
        fig, ax = plt.subplots(figsize=(8.38, 5.6))
        fig.subplots_adjust(left=0.035, right=0.965, top=0.80, bottom=0.145)
        fig.text(0.035, 0.925, f"One silicon line clocks the explosion of {NAME}", size=20, weight="bold")
        for k, (day, spec, m) in enumerate(rows):
            wave, flux, base = spec.wave_rest.to_numpy(), spec.flux.to_numpy(), -0.72 * k
            ends = [m["lam_blue"], m["lam_red"]]                                    # the continuum the tool chose
            flux = flux / np.interp(wave, ends, np.interp(ends, wave, flux), left=np.nan, right=np.nan)
            ax.plot(wave, base + flux, color=c.blue, lw=2.2)
            ax.fill_between(wave, base + flux, base + 1, color=c.blue, alpha=0.16, lw=0)
            ax.plot(m["lam_min"], base + np.interp(m["lam_min"], wave, flux), "o", ms=11, color=c.amber, mec=c.surface, mew=1.6, zorder=5)
            label = f"{round(day):+d}".replace("-", "\N{MINUS SIGN}") if round(day) else "0"
            ax.text(XLIM[0], base + 0.72, label, va="center", color=c.muted)
            ax.text(XLIM[1], base + 0.72, f"{round(m['v'], -2):,.0f} km/s", va="center", ha="right", weight="bold")
        ax.axvline(rest, color=c.muted, lw=1.4, ls=(0, (4, 3)), zorder=0)
        error = max(m["v_err_rec"] for _, _, m in rows)
        for x, text, side in ((XLIM[0], "days from peak", "left"), (rest, f"at rest {rest:.0f} Å", "center"), (XLIM[1], f"speed ± {round(error, -1):.0f}", "right")):
            ax.text(x, 1.17, text, ha=side, va="bottom", color=c.muted)
        ax.set(xlim=XLIM, ylim=(-0.72 * (len(rows) - 1) + 0.2, 1.15), xlabel="rest wavelength (Å)", yticks=[], xticks=[6000, 6200, 6400])
        ax.spines["left"].set_visible(False)
        _style.save(fig, path, width_px=838)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets/gallery")
    p.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    a = p.parse_args()
    rows = measure()
    print(f"{NAME}, Si II 6355:", "; ".join(f"day {d:+.1f}: {m['lam_min']:.1f} A, {m['v']:.0f} +- {m['v_err']:.0f} (noise and method), +- {m['v_err_rec']:.0f} (with repeat scatter) km/s" for d, _, m in rows))
    for mode in ("light", "dark") if a.theme == "both" else (a.theme,):
        draw(rows, mode, a.out / f"measure-a-spectrum-{mode}.png")


if __name__ == "__main__":
    main()

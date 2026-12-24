"""Two SYNTHETIC surveys with the same brightness step between hosts: in one it is dust, in the other it is not.  Tell them apart.

    python examples/grey_or_dust.py [--quick] [--out DIR] [--theme light|dark|both]

Needs matplotlib.  Offline, no download.  About 30 seconds; --quick (1,000 supernovae per survey instead of 6,000) takes 5.
The usual fit gives a step of 0.05 to 0.06 mag for both surveys.  popfit.fit has the dust of each kind of host and the survey's
magnitude limit in its likelihood, so it can say how much of the step is grey, that is, the same at every colour.  One survey of 6,000
supernovae gives the grey part to 0.006 mag; averaged over 40 surveys of each kind (seeds 7000 to 7039) it is right to 0.001 mag.
The table that is printed splits the step into its parts.  It describes the supernovae that exploded; the usual fit sees those that
passed the magnitude limit, which removes the dustiest, so its step is smaller than the total where dust makes the step.
"""
import argparse
from pathlib import Path

import numpy as np

from sncandler import _style, popfit, standardize

WORLDS = {"Dust costs more in small galaxies": dict(gamma=0.0, r=1.1, lt=-0.2),       # r, lt: change of dust cost and ln(mean dust colour)
          "Small galaxies: fainter supernovae": dict(gamma=0.06, r=0.0, lt=0.0)}      # gamma: grey step, mag


def analyse(s):
    """What the usual fit says and what popfit says about one survey."""
    d = popfit.inputs(s)
    usual = standardize.fit_tripp(d["mB"], d["x1"], d["c"], d["cov"], d["mu"], p_low=d["p_low"], sigma_mu=d["sigma_mu"], c_window=(-0.3, 0.3))
    fit = popfit.fit(**d)
    residual = d["mB"] - d["mu"] + usual["alpha"] * d["x1"] - usual["beta"] * d["c"]
    return dict(step=(usual["step"], usual["err_step"]), grey=(fit["params"]["gamma"], fit["err"]["gamma"]), notes=fit["notes"],
                parts=popfit.decompose(fit, alpha=usual["alpha"], beta=usual["beta"])["table"],
                c=d["c"], residual=residual - np.average(residual, weights=1 - d["p_low"]), low=d["p_low"] > 0.5)


def binned(c, y, edges):
    """Mean colour, mean of y and its error in each bin; nan with fewer than 12 supernovae."""
    k = np.digitize(c, edges)
    nan = (np.nan,) * 3
    return np.array([(c[k == i].mean(), y[k == i].mean(), y[k == i].std(ddof=1) / np.sqrt((k == i).sum())) if (k == i).sum() >= 12 else nan
                     for i in range(1, len(edges))]).T


def signed(v, e):
    return f"{v:.3f} ± {e:.3f}".replace("-", "\N{MINUS SIGN}").replace("\N{MINUS SIGN}0.000", "0.000")


def draw(results, mode, path):
    import matplotlib.pyplot as plt
    edges = np.arange(-0.15, 0.251, 0.05)
    with _style.theme(mode, size=15) as c:
        fig, axes = plt.subplots(2, 2, figsize=(8.38, 6.9), sharex=True, sharey="row", height_ratios=(1.55, 1))
        fig.subplots_adjust(left=0.115, right=0.985, top=0.79, bottom=0.215, wspace=0.07, hspace=0.12)
        fig.text(0.03, 0.948, "The same step between hosts, once dust, once not", size=19, weight="bold")
        fig.text(0.03, 0.902, f"SYNTHETIC supernovae, {len(next(iter(results.values()))['c']):,} per column", color=c.muted)
        for (ax, gap), (name, r) in zip(axes.T, results.items()):
            means = {}
            for low, colour, marker, label in ((False, c.amber, "s", "massive galaxies"), (True, c.blue, "o", "small galaxies")):
                m = r["low"] == low
                ax.plot(r["c"][m], r["residual"][m], ".", ms=2.5, color=colour, alpha=0.2, mec="none", rasterized=True, zorder=1)
                x, y, e = means[low] = binned(r["c"][m], r["residual"][m], edges)
                ax.errorbar(x, y, yerr=e, fmt=marker, ms=8, color=colour, mec=c.surface, mew=1.2, elinewidth=2, capsize=0, zorder=3, label=label)
            (_, y0, e0), (_, y1, e1) = means[False], means[True]
            middle = (edges[1:] + edges[:-1]) / 2
            gap.errorbar(middle, y1 - y0, yerr=np.hypot(e0, e1), fmt="D", ms=8, color=c.teal, mec=c.surface, mew=1.2, elinewidth=2, capsize=0)
            for a in (ax, gap):
                a.axhline(0, color=c.edge, lw=1, zorder=0)
            ax.set(xlim=(-0.17, 0.27), ylim=(0.36, -0.36), yticks=[-0.3, 0, 0.3])
            gap.set(ylim=(0.17, -0.05), xlabel="colour c (redder →)", xticks=[-0.1, 0, 0.1, 0.2], yticks=[0, 0.1])
            ax.set_title(name, size=14)
            box = gap.get_position()
            for row, (what, v, ink) in enumerate((("usual fit: step", r["step"], c.muted), ("popfit: grey part", r["grey"], c.ink))):
                fig.text(box.x0, 0.075 - 0.044 * row, what, color=ink, weight="bold" if row else "normal")
                fig.text(box.x1, 0.075 - 0.044 * row, signed(*v), color=ink, weight="bold" if row else "normal", ha="right")
        axes[0, 0].set_ylabel("too faint  (mag)  too bright")
        axes[1, 0].set_ylabel("gap (mag)")
        axes[0, 1].legend(loc="lower right", handletextpad=0.2, borderpad=0.1)
        _style.save(fig, path, width_px=838)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="1,000 supernovae per survey instead of 6,000")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets/gallery")
    p.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    a = p.parse_args()
    results = {}
    for name, truth in WORLDS.items():
        r = results[name] = analyse(popfit.world(1000 if a.quick else 6000, "near", seed=101, **truth))
        print(f"SYNTHETIC, {name} (true grey step {truth['gamma']:g}): usual fit {signed(*r['step'])}, popfit grey part {signed(*r['grey'])} mag")
        print(r["parts"].round(3).to_string(index=False), *r["notes"], sep="\n")
    for mode in ("light", "dark") if a.theme == "both" else (a.theme,):
        draw(results, mode, a.out / f"grey-or-dust-{mode}.png")


if __name__ == "__main__":
    main()

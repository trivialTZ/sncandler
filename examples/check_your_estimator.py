"""Hide a known brightness step in SYNTHETIC supernovae and see which method gives it back.

    python examples/check_your_estimator.py [--quick] [--out DIR] [--theme light|dark|both]

Needs matplotlib.  Offline, no download.  About 10 seconds on a laptop; --quick (8 samples per test instead of 60) takes 3.
Every sample holds 800 synthetic supernovae.  The two host groups differ in brightness by the step, and also in mean width and
colour (standardize.synthetic_sample).  "Typical noise" is its default; "low noise" has a third of every measurement error.
"""
import argparse
from pathlib import Path

import numpy as np

from sncandler import _style, measure, standardize

STEP = 0.06                                                                         # mag
NOISE = {"low noise": dict(sig=(0.05 / 3, 0.3 / 3, 0.035 / 3), logm_err=0.12 / 3),  # errors of brightness, width, colour; host mass
         "typical noise": dict(sig=(0.05, 0.3, 0.035), logm_err=0.12)}


def simple_fit(s):
    """Least squares that takes width and colour as exact, and cuts the hosts at a mass of 10^10 suns."""
    low = (s["logm"] < 10).astype(float)
    r = standardize.effect(s["mB"] - s["mu"], low, np.column_stack([np.ones(len(low)), s["x1"], s["c"]]), n_boot=20)
    return r["value"], r["se"]


def full_fit(s):
    """sncandler: errors on brightness, width and colour in the likelihood, and a probability for each host's side of the cut."""
    p_low = 1 - measure.prob_above(s["logm"], s["logm_err"], 10.0)
    r = standardize.fit_tripp(s["mB"], s["x1"], s["c"], s["cov"], s["mu"], p_low=p_low)
    return r["step"], r["err_step"]


METHODS = {"simple fit": simple_fit, "sncandler": full_fit}


def compare(n_samples):
    """{(noise, method): table with one row per hidden step: truth, mean, bias, bias_err, scatter, within_1se}"""
    out = {}
    for noise, setting in NOISE.items():
        worlds = {f"step {v}": (v, lambda seed, v=v, kw=setting: standardize.synthetic_sample(step=v, seed=seed, **kw)) for v in (0.0, STEP)}
        for method, fit in METHODS.items():
            out[noise, method] = standardize.recovery(fit, worlds, n_rep=n_samples)
    return out


def draw(results, n_samples, mode, path):
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory as blend
    with _style.theme(mode, size=17) as c:
        fig, ax = plt.subplots(figsize=(8.38, 5.6))
        fig.subplots_adjust(left=0.215, right=0.965, top=0.75, bottom=0.145)
        fig.text(0.035, 0.925, "Noise pulls a simple fit off the true step", size=20, weight="bold")
        fig.text(0.035, 0.865, f"SYNTHETIC supernovae, {n_samples} samples per test", color=c.muted)
        for v in (0.0, STEP):
            ax.axvline(v, color=c.muted, lw=1.6, ls=(0, (4, 3)), zorder=0)
            ax.text(v, 1.02, f"true step {v:g} mag" if v else "no true step", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=c.muted)
        y = {("low noise", "simple fit"): 1, ("low noise", "sncandler"): 2, ("typical noise", "simple fit"): 4, ("typical noise", "sncandler"): 5}
        for noise, row in (("low noise", 0.15), ("typical noise", 3.15)):
            ax.text(0.035, row, noise, transform=blend(fig.transFigure, ax.transData), va="center", weight="bold")
        for key, t in results.items():
            colour, marker = (c.blue, "o") if key[1] == "sncandler" else (c.amber, "s")
            ax.errorbar(t["mean"], [y[key]] * len(t), xerr=t.scatter, fmt=marker, color=colour, ms=11, mec=c.surface, mew=1.2, elinewidth=3, capsize=0)
            for m in t["mean"]:
                ax.text(m, y[key] - 0.24, f"{m:.3f}".replace("-0.000", "0.000").replace("-", "\N{MINUS SIGN}"), ha="center", va="bottom", size=15,
                        bbox=dict(fc=c.surface, ec="none", pad=1.5), zorder=1)
        ax.set(xlim=(-0.032, 0.092), ylim=(5.6, -0.2), xlabel="recovered step (mag)", xticks=[0, 0.03, 0.06], yticks=list(y.values()))
        ax.set_yticklabels([k[1] for k in y])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        _style.save(fig, path, width_px=838)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="8 samples per test instead of 60")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets/gallery")
    p.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    a = p.parse_args()
    n = 8 if a.quick else 60
    results = compare(n)
    print(f"SYNTHETIC, {n} samples per test: recovered minus true step (mag)")
    for method in METHODS:
        print(f"  {method}: " + "; ".join(f"{noise}, step {r.truth:g}: {r.bias:+.4f} +- {r.bias_err:.4f}" for noise in NOISE for r in results[noise, method].itertuples()))
    for mode in ("light", "dark") if a.theme == "both" else (a.theme,):
        draw(results, n, mode, a.out / f"check-your-estimator-{mode}.png")


if __name__ == "__main__":
    main()

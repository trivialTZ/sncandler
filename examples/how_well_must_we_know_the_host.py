"""SYNTHETIC forecast for Rubin and Roman: what do differences between host galaxies do to dark energy, and how well must we know them?

    python examples/how_well_must_we_know_the_host.py [--quick] [--out DIR] [--theme light|dark|both]

Needs matplotlib.  Offline, no download.  About 15 seconds; --quick (a survey of 1,000 supernovae for the last step instead of 3,000) takes 8.
Three causes, one at a time.  Each is left out of the simulation that corrects the distances, so that the distances keep it:
  1. supernovae in small galaxies (below 10^10 Msun) are fainter by 0.05 mag, alike in all colours
  2. dust in small galaxies dims more light for the same reddening: 1 mag of B more per mag of colour (R_V larger by 1), at a mean dust
     colour of 0.08 mag
  3. supernovae from young stars are fainter by 0.05 mag, alike in all colours
hostbias.distance_bias gives the distance error at each redshift, cosmoshift.shift what it does to w0 and wa, cosmoshift.requirement how small it
has to be.  Last, a popfit fit of one survey corrects causes 1 and 2 together, and its errors say what remains.

Published numbers: supernovae per redshift and their scatter (cosmoshift.forecast_sample lists the sources), the CMB prior and the BAO
distances.  The share of young stars is 1 / [1 + (1 + z)^-2.8 / 0.87] (Rigault et al. 2020, A&A 644, A176).
Assumptions: the three sizes; 35 % small galaxies at z = 0 and 55 % from z = 1 on; the magnitude limits (HALF below); 0.005 mag of systematic
error per row and per instrument.  Change them and run it again.  Without the limits the dust arrow turns round (w0 -0.018, wa -0.024), because a
limit takes away the dustiest supernovae; how well R_V must be known stays the same, 0.05.
"""
import argparse
from pathlib import Path

import numpy as np

from sncandler import _style, cosmoshift, hostbias, popfit
from sncandler.sky import COSMO

ALPHA, BETA = 0.15, 3.0               # slopes of the standardisation
HALF = dict(lowz=1.0, rubin_wide=0.7, rubin_deep=1.1, roman_wide=1.25, roman_deep=2.2)      # redshift at which a survey loses half of the supernovae
EDGES = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])


def small(z):
    return 0.35 + 0.2 * np.minimum(z, 1)


def young(z):
    return 1 / (1 + (1 + z) ** -2.8 / 0.87)


CAUSES = {"Small galaxies: fainter": (small, dict(gamma=0.05), "0.05 mag", "mag"),
          "Small galaxies: costlier dust": (small, dict(r=1.0), "1.0 in $R_V$", "in $R_V$"),      # r: mag of B per mag of colour
          "Young stars: fainter": (young, dict(gamma=0.05), "0.05 mag", "mag")}


def supernovae(sn, share):
    """What distance_bias needs for every row of the forecast: distance, errors, share of the hosts in question, and what the survey keeps."""
    z, survey = sn.zhd, sn.hd.survey.to_numpy()
    limit = {s: dict(m_lim=-19.05 + float(COSMO.mu(HALF[s])), width=0.3, c_window=(-0.3, 0.3), x1_window=(-3, 3)) for s in np.unique(survey)}
    return dict(z=z, mu=COSMO.mu(z), cov=np.repeat(np.diag([0.04, 0.3, 0.035])[None] ** 2, len(z), 0), p_low=share(z), groups=survey, selection=limit)


def forecast():
    """Distance error, shift of w0 and wa, and allowed size, for every cause."""
    sn, cmb, bao = cosmoshift.forecast_sample(), cosmoshift.planck18_distance_prior(), cosmoshift.desi_bao("dr2")
    kw, out = dict(cmb=cmb, bao=bao, models="w0wa", combos="SN+BAO+CMB", asimov=True), {}
    for name, (share, cause, _, _) in CAUSES.items():
        b = hostbias.distance_bias(popfit.TRUTH | cause, supernovae(sn, share), edges=EDGES, alpha=ALPHA, beta=BETA, counterfactual=dict.fromkeys(cause, 0.0))
        size = next(iter(cause.values()))
        t = cosmoshift.shift(b["per_sn"], sn, **kw).set_index("param")
        need = cosmoshift.requirement(b["per_sn"] / size, sn, **kw).set_index("param")
        out[name] = dict(z=np.bincount(np.digitize(sn.zhd, EDGES) - 1, sn.zhd) / b["table"].n.to_numpy(), dmu=b["dmu"], shift=t["shift"][["w0", "wa"]].to_numpy(),
                         sigma=t.shift_over_sigma["ellipse:w0,wa"], allowed=need.amplitude_mmag["w0,wa"] / 1000, size=size)
    f = cosmoshift.Likelihood("w0wa", sn, cmb, bao, asimov=True).fit()
    j = np.digitize(sn.zhd, EDGES) - 1
    return sn, kw, out, f["cov"][1:3, 1:3], 1 / np.sqrt(np.bincount(j, 1 / sn.hd.err ** 2))


def after_a_fit(sn, kw, n):
    """Causes 1 and 2 together, corrected with a popfit fit of n SYNTHETIC supernovae: what the errors of that fit leave in w0 and wa."""
    fit = popfit.fit(**popfit.inputs(popfit.world(n, "deep", seed=4, gamma=0.05, r=1.0)))
    b = hostbias.distance_bias(fit, supernovae(sn, small), edges=EDGES, alpha=ALPHA, beta=BETA, counterfactual=dict(gamma=0.0, r=0.0, lt=0.0))
    return cosmoshift.shift(b["dmu"], sn, edges=EDGES, cov_dmu=b["cov"], **kw).set_index("param").err_shift[["w0", "wa"]].to_numpy()


def draw(n_total, causes, cov, band, mode, path):
    import matplotlib.pyplot as plt
    with _style.theme(mode, size=15) as c:
        fig, (ax, plane) = plt.subplots(1, 2, figsize=(8.38, 7.0))
        fig.subplots_adjust(left=0.10, right=0.965, top=0.80, bottom=0.40, wspace=0.42)
        fig.text(0.03, 0.950, "How well must we know the host galaxies?", size=19, weight="bold")
        fig.text(0.03, 0.905, f"SYNTHETIC forecast for Rubin and Roman, {round(int(n_total), -3):,} supernovae", color=c.muted)
        style = [(c.blue, "o"), (c.amber, "s"), (c.teal, "D")]
        ax.fill_between([0, *np.repeat(EDGES[1:-1], 2), 3], -np.repeat(band, 2), np.repeat(band, 2), color=c.edge, alpha=0.45, lw=0)
        ax.axhline(0, color=c.muted, lw=1)
        t = np.linspace(0, 2 * np.pi, 200)
        x, y = np.array([[-1.0], [0.0]]) + np.sqrt(2.30) * np.linalg.cholesky(cov) @ np.array([np.cos(t), np.sin(t)])
        plane.fill(x, y, color=c.edge, alpha=0.45, lw=0)
        plane.plot(x, y, color=c.muted, lw=1.6)
        fig.text(0.03, 0.265, "Left out of the analysis", color=c.muted)
        for at, text in ((0.545, "size"), (0.765, "w$_0$, w$_a$ move by"), (0.965, "know it to")):
            fig.text(at, 0.265, text, color=c.muted, ha="right")
        for i, ((name, r), (colour, marker)) in enumerate(zip(causes.items(), style)):
            ax.plot(r["z"], r["dmu"], marker=marker, ms=6, color=colour, mec=c.surface, mew=0.8, lw=2.4)
            plane.annotate("", np.array([-1, 0]) + r["shift"], (-1, 0),
                           arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.7", color=colour, lw=2.8, shrinkA=0, shrinkB=0))
            row, (_, _, size, unit) = 0.205 - 0.052 * i, CAUSES[name]
            fig.add_artist(plt.Line2D([0.04], [row + 0.011], marker=marker, ms=9, color=colour))
            fig.text(0.062, row, name, weight="bold")
            fig.text(0.545, row, size, ha="right")
            fig.text(0.765, row, f"{r['sigma']:.1f} of their error", ha="right")
            fig.text(0.965, row, f"{r['allowed']:.{3 if unit == 'mag' else 2}f} {unit}", ha="right", weight="bold")
        fig.text(0.03, 0.035, "know it to: what is left then moves $w_0$ and $w_a$ by a tenth of their error.  Grey: errors of the forecast.", color=c.muted, size=12)
        ax.set(xlim=(0, 3), xlabel="redshift", xticks=[0, 1, 2, 3], yticks=[-0.01, 0, 0.01, 0.02])
        ax.set_title("Error of the distances (mag)", size=14)
        plane.set(xlabel="dark energy today, $w_0$", ylabel="its change, $w_a$", xlim=(-1.066, -0.954), ylim=(-0.21, 0.25), xticks=[-1.05, -1.0], yticks=[-0.2, 0, 0.2])
        plane.set_title("Shift of dark energy", size=14)
        _style.save(fig, path, width_px=838)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="1,000 supernovae in the survey of the last step instead of 3,000")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets/gallery")
    p.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    a = p.parse_args()
    sn, kw, causes, cov, band = forecast()
    print(f"SYNTHETIC forecast, {sn.hd.n.sum():,.0f} supernovae: error of w0 {cov[0, 0] ** 0.5:.3f}, of wa {cov[1, 1] ** 0.5:.3f}")
    for name, r in causes.items():
        print(f"{name} ({CAUSES[name][2].replace('$', '')}): w0 {r['shift'][0]:+.3f}, wa {r['shift'][1]:+.3f}, together {r['sigma']:.1f} of their error; "
              f"must be known to {r['allowed']:.4f} {CAUSES[name][3].replace('$', '')}")
    n = 1000 if a.quick else 3000
    left = after_a_fit(sn, kw, n)
    print(f"Causes 1 and 2 corrected with a popfit fit of {n:,} SYNTHETIC supernovae: its errors leave {left[0]:.3f} in w0 and {left[1]:.3f} in wa")
    for mode in ("light", "dark") if a.theme == "both" else (a.theme,):
        draw(sn.hd.n.sum(), causes, cov, band, mode, a.out / f"how-well-must-we-know-the-host-{mode}.png")


if __name__ == "__main__":
    main()

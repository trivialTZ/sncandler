"""What does a small calibration error do to dark energy?  Move the nearby supernovae by 0.01 mag and fit again.

    python examples/shift_cosmology.py [--out DIR] [--theme light|dark|both]

Needs matplotlib.  Downloads the public DES-SN5YR distances and covariance (16 MB, once) and takes a few seconds.
The result is the SHIFT, not a measurement of dark energy: the CMB enters as a compressed prior (see sncandler.cosmoshift).
Data: DES-SN5YR (DES Collaboration 2024, ApJL 973, L14; release 1.3), Planck 2018 distance prior (Chen, Huang & Wang 2019,
JCAP 02, 028), DESI DR2 BAO (DESI Collaboration 2025, arXiv:2503.14738).
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np

from sncandler import _style, cosmoshift, query

RELEASE = "https://raw.githubusercontent.com/des-science/DES-SN5YR/1.3/4_DISTANCES_COVMAT/"
OFFSET, BELOW_Z = 0.01, 0.1           # mag (positive = fainter), redshift


def des_distances():
    """The public DES-SN5YR Hubble diagram.  query.fetch keeps the downloads in the package's cache."""
    with tempfile.TemporaryDirectory() as folder:
        files = [Path(folder) / name for name in ("DES-SN5YR_HD.csv", "STAT+SYS.txt.gz")]
        for f in files:
            f.write_bytes(query.fetch(RELEASE + f.name.replace("+", "%2B"), timeout=300))
        return cosmoshift.read_des_sn5yr(*files)


def fits():
    """Shift table, and the (w0, wa) best fit and covariance before and after the offset."""
    sn, cmb, bao = des_distances(), cosmoshift.planck18_distance_prior(), cosmoshift.desi_bao("dr2")
    dmu = np.where(sn.zhd < BELOW_Z, OFFSET, 0.0)
    table = cosmoshift.shift(dmu, sn, cmb, bao, models=["w0wa"], combos=["SN+BAO+CMB"]).set_index("param")
    like = cosmoshift.Likelihood("w0wa", sn, cmb, bao)
    pair = [like.fit(), like.fit(dmu=dmu)]
    j = [like.free.index("w0"), like.free.index("wa")]
    return table, [(f["x"][j], f["cov"][np.ix_(j, j)]) for f in pair], int((dmu > 0).sum()), sn.n


def ellipse(mean, cov, dchi2=2.30):
    """Outline of the 68 % region of two parameters, Gaussian around the best fit."""
    t = np.linspace(0, 2 * np.pi, 200)
    return mean[:, None] + np.sqrt(dchi2) * np.linalg.cholesky(cov) @ np.array([np.cos(t), np.sin(t)])


def draw(table, pair, mode, path):
    import matplotlib.pyplot as plt
    with _style.theme(mode, size=17) as c:
        fig, ax = plt.subplots(figsize=(8.38, 5.6))
        fig.subplots_adjust(left=0.13, right=0.965, top=0.85, bottom=0.145)
        fig.text(0.035, 0.925, f"A {OFFSET} mag calibration error moves the dark energy fit", size=20, weight="bold")
        for (mean, cov), colour in zip(pair, (c.blue, c.amber)):
            x, y = ellipse(mean, cov)
            ax.fill(x, y, color=colour, alpha=0.14, lw=0)
            ax.plot(x, y, color=colour, lw=2.6)
        a, b = pair[0][0], pair[1][0]
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.8", color=c.ink, lw=2.4, shrinkA=0, shrinkB=0))
        ax.set(xlabel="dark energy today, $w_0$", ylabel="its change with time, $w_a$", xticks=[-0.8, -0.7], yticks=[-1.2, -0.8, -0.4])
        ax.legend(handles=[plt.Line2D([], [], color=c.blue, lw=4, label="published distances"),
                           plt.Line2D([], [], color=c.amber, lw=4, label=f"nearby supernovae\n{OFFSET} mag fainter")],
                  title="68% regions", title_fontsize=17, alignment="left", loc="upper right", borderaxespad=0, handlelength=1.1, fontsize=17, labelcolor=c.ink)
        ax.text(0.03, 0.05, f"$w_0$ moves by {table['shift']['w0']:+.2f},\n{abs(table.shift_over_sigma['w0']):.1f} of its error", transform=ax.transAxes)
        _style.save(fig, path, width_px=838)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets/gallery")
    p.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    a = p.parse_args()
    table, pair, n_moved, n = fits()
    print(f"+{OFFSET} mag on {n_moved} of {n} supernovae (z < {BELOW_Z}): " + ", ".join(
        f"{k} {table['shift'][k]:+.3f} ({table.shift_over_sigma[k]:+.2f} sigma)" for k in ("w0", "wa")))
    for mode in ("light", "dark") if a.theme == "both" else (a.theme,):
        draw(table, pair, mode, a.out / f"shift-cosmology-{mode}.png")


if __name__ == "__main__":
    main()

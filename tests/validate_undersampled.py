"""Point-source fluxes on undersampled Roman images with ztfimg.fit_psf.  SYNTHETIC, offline, about 20 s.

    python tests/validate_undersampled.py

The stars do not come from the code under test: the diffraction pattern of an obstructed circular mirror (2.36 m, linear obstruction 0.303) averaged
over a filter, blurred by the diffusion of charge (Gaussian, 0.29 pixels) and integrated over pixels of 0.11 arcsec by a sum over 11 x 11 points at
the star's true place.  The fit gets a stamp of the same function centred on a pixel: on the image's own pixels, or 4 times finer.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scipy.special import j1

from sncandler import morph, ztfimg

PIX, EPS, DIFFUSION = 0.11, 0.303, 0.29
FILTERS = {"F062": (0.48, 0.76), "F087": (0.76, 0.977), "F106": (0.927, 1.192), "F129": (1.131, 1.454), "F158": (1.38, 1.774), "F184": (1.683, 2.0)}
HALF, SUB = 12, 11                                                       # stamp half width (pixels), points per pixel side


def blurred_pattern(lo, hi):
    """Radial profile (radius in pixels) of the diffraction pattern averaged over the filter and blurred by charge diffusion."""
    n = 12
    x = (np.arange(-(HALF + 4) * n, (HALF + 4) * n + 1)) / n
    r = np.hypot(*np.meshgrid(x, x))
    out = 0
    for lam in np.linspace(lo, hi, 9):
        v = np.pi * np.maximum(r, 1e-9) * PIX / 206264.806 * 2.36e6 / lam
        out = out + (2 * j1(v) / v - EPS ** 2 * 2 * j1(EPS * v) / (EPS * v)) ** 2 / lam ** 2
    out = gaussian_filter(out, DIFFUSION * n)
    c = len(x) // 2
    return CubicSpline(x[c:], out[c, c:])                                 # along +x: the pattern is round


def star(f, x, y, size, step=1.0, points=SUB):
    """Light in cells of `step` pixels, `size` cells wide, of a star x, y pixels from the middle; points=1: the value at the cell's centre."""
    o = ((np.arange(points) + 0.5) / points - 0.5) * step
    g = ((np.arange(size) - (size - 1) / 2) * step)[:, None] + o
    r = np.hypot((g - y).ravel()[:, None], (g - x).ravel()[None, :])
    return f(np.minimum(r, HALF + 3)).reshape(size, points, size, points).sum(axis=(1, 3)) * (step / points) ** 2


def run(name, n=60, seed=1):
    f, rng, size, k = blurred_pattern(*FILTERS[name]), np.random.default_rng(seed), 2 * HALF + 1, 4
    own, fine = star(f, 0, 0, size), star(f, 0, 0, size * k, 1 / k)            # the second does not hold the pixel, as the stamps of STPSF
    total, rows = own.sum(), []
    for _ in range(n):
        x, y = rng.uniform(-0.5, 0.5, 2)
        image = np.zeros((41, 41))
        image[20 - HALF:21 + HALF, 20 - HALF:21 + HALF] = star(f, x, y, size) / total
        at = (20 + x, 20 + y)
        amp = [ztfimg.fit_psf(image, p, at, sigma=1.0, poisson=False, **kw)["amp"][0] for p, kw in
               ((own, {}), (fine, dict(psf_oversample=k, psf_has_pixel=False)))]
        noisy = 1000 * image + rng.normal(0, 5.0, image.shape)
        b = ztfimg.fit_psf(noisy, fine, at, sigma=5.0, poisson=False, psf_err=0.0, psf_oversample=k, psf_has_pixel=False)
        rows.append([*amp, (b["amp"][0] - 1000) / np.sqrt(b["cov"][0, 0])])
    a = np.array(rows)
    return dict(band=name, fwhm_pix=morph.psf_fwhm(own), own_mean=a[:, 0].mean() - 1, own_sd=a[:, 0].std(), fine_mean=a[:, 1].mean() - 1,
                fine_sd=a[:, 1].std(), pull_mean=a[:, 2].mean(), pull_sd=a[:, 2].std(ddof=1))


if __name__ == "__main__":
    print("SYNTHETIC. Flux error in %, stamp on the image's pixels and 4 times finer; pull of the second at S/N 60 to 100")
    for b in FILTERS:
        r = run(b)
        print(f"{b}  FWHM {r['fwhm_pix']:.2f} pixels   own pixels {100 * r['own_mean']:+.2f} +- {100 * r['own_sd']:.2f}   "
              f"finer {100 * r['fine_mean']:+.3f} +- {100 * r['fine_sd']:.3f}   pull {r['pull_mean']:+.2f}, SD {r['pull_sd']:.2f}")

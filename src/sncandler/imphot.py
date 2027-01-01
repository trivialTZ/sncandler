"""Host photometry on public images: cutouts with inverse variance, star masks, PSF matching, elliptical apertures,
curves of growth, neighbour-free totals from the Tractor model, honest errors, and a supernova-light warning.

What this is: a tested numerical core for photometry of host images, fed by web cutouts through the package's cached client (query.fetch: checked replies only, SourceDown when an archive fails).
What it is not: it does not read Legacy Surveys bricks with their maskbits, and has no source detection or de-blending.

Units: Legacy Surveys and PS1 images come back in nanomaggies per pixel (AB, zero point 22.5), NOT corrected for Milky Way
dust (correct once, later); inverse variance in nmgy^-2.  Pixels are [y, x], pixel (i, j) centred at x = j, y = i (0-based).
Angles in pixel space run from +x; sky_angle converts a position angle (north through east) using the WCS.

Lessons (r band, median method - truth, NMAD; most from runs on whole bricks):
- Total flux: image - Tractor model + the host's Tractor flux on the aperture ('modsub') read GAMA -0.016 (0.074, n 701),
  NSA -0.006 (0.176); the HostPhot-style curve of growth read GAMA -0.085, NSA -0.112 (it eats neighbours); Tractor alone
  GAMA -0.045.  modsub fails where the Tractor source is a PIECE of the galaxy (NSA r50 < 6" and mu_e >= 23.5: +3.3 mag) and
  inherits the model's misses on large low-surface-brightness hosts.  Never take a DUP row as the host (it subtracts the host).
- Errors: coadd and resampled-cutout pixels are correlated (viewer cutouts: lag-1 correlation up to 0.6); empty apertures
  exceed the ivar prediction by 1.26-1.55 on bricks (g-z) and more on cutouts.  Subtract local_background, then scale by
  empty_aperture_ratio (totals) or noise_factor (small local apertures).
- PSF matching: a Gaussian kernel left stars 0.04-0.07 mag faint and failed a 0.02 g-r gate; a Fourier kernel from measured
  PSFs (legacy_psf or stacked stars) left 0.01-0.02.  The viewer's PSF stamps come in the pixels of the camera, which differ
  between bands in the north: legacy_psf puts them on the image's grid (SYNTHETIC: without it r - z is off by 0.33 mag at 1").
- SN light: the predicted SN fraction in a coadd overstated the damage (measured/predicted 0.18-0.51) because coadd outlier
  rejection removes most of it; damage showed only above 0.3.  Flag, do not correct.
- PS1 cutouts: request badvalue -1e30 (the default 0 turns clean mask zeros into NaN); headers carry PC001001 keywords that
  astropy ignores; an asinh-compressed stack (BSOFTEN) has no simple variance.  PS1 apertures biased masses below log M 9.5.
- The viewer's fits-cutout has no maskbits: only ivar <= 0 and Gaia stars are masked here.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from . import _aperture, _astrometry
from ._arrays import floats, median_nearest
from scipy.signal import fftconvolve

from . import query
from .measure import _sampled_sigma, aperture_weights

FWHM_TO_SIGMA = 1 / 2.354820045
LS_URL = "https://www.legacysurvey.org/viewer/"
PS1_URL = "https://ps1images.stsci.edu/cgi-bin/"
GALEX_ZP = {"FUV": 18.82, "NUV": 20.08}            # AB zero points for counts/s (Morrissey+2007)
SDSS_AB_OFFSET = {"u": -0.04, "g": 0.0, "r": 0.0, "i": 0.0, "z": 0.02}
PS1_STACK_MJD = (55197.0, 56990.0)                  # span of the PS1 3pi stack exposures
BASS_PIXSCALE = 0.454                               # arcsec: the 90Prime camera, g and r of the northern Legacy Surveys
LS_PIXSCALE = 0.262                                 # arcsec per coadd pixel, both north and south
LS_BAD_BITS = sum(1 << b for b in (2, 3, 4, 5, 6, 7, 14, 15))     # SATUR and ALLMASK in brick maskbits; BRIGHT/MEDIUM cover nuclei


# ------------------------------------------------------------------ cutouts
def _fits_ok(b):
    return "" if b[:6] == b"SIMPLE" else "not FITS: " + b[:120].decode("utf-8", "replace")


def _wcs(h):
    from astropy.wcs import WCS
    h = h.copy()
    for i in (1, 2):
        for j in (1, 2):
            if f"PC{i:03d}{j:03d}" in h and f"PC{i}_{j}" not in h:
                h[f"PC{i}_{j}"] = h[f"PC{i:03d}{j:03d}"]
    return WCS(h, naxis=2)


def legacy_cutout(ra, dec, size_arcsec=60.0, bands="griz", layer="ls-dr10", pixscale=0.262, model=False):
    """Legacy Surveys coadd cutout: dict(image, ivar, model, bands, wcs, pixscale, layer, xy, no_data) with cubes [band, y, x].
    no_data: the asked bands without one good pixel here (often i: 32 of 48 cached southern positions had none).

    ls-dr10 images are DECam (south); where it has no data ls-dr9-north (BASS/MzLS, g r z) is asked.  The cutout is resampled
    onto a tangent plane centred on (ra, dec), which correlates pixel noise (r band: empty apertures 1.4-4.0 x the ivar error)
    and can leave sky of a few tenths of the pixel noise: use local_background and empty_aperture_ratio.  model=True also
    returns the Tractor model image of every catalogued source (layer <layer>-model).  No maskbits come with it.
    As in bigphot.cutout, resampled DR9/10 coadds and models are converted from per-native to per-output pixel.
    The viewer can omit inverse variance at coarse sampling. In that case try the native 0.262 arcsec grid.
    """
    from astropy.io import fits
    if not bands or not np.isfinite(pixscale) or pixscale <= 0:
        raise ValueError("legacy_cutout needs bands and a finite positive pixel scale")
    npx = int(round(size_arcsec / pixscale))
    north = "ls-dr9-north"
    for lay in (layer, north) if layer == "ls-dr10" and any(b in "grz" for b in bands) else (layer,):
        bb = bands if lay != "ls-dr9-north" else "".join(b for b in bands if b in "grz")
        if not bb:
            raise ValueError("ls-dr9-north provides only g, r and z")
        p = dict(ra=f"{ra:.6f}", dec=f"{dec:.6f}", layer=lay, pixscale=f"{pixscale}", size=npx, bands=bb)
        with fits.open(io.BytesIO(query.fetch(LS_URL + "fits-cutout", dict(p, invvar=""), _fits_ok, suffix="fits", timeout=90))) as h:
            if len(h) < 2 or h[1].data is None:
                raise query.SourceDown(f"{lay} provided no inverse variance at {pixscale} arcsec/pixel")
            img, iv, hdr = h[0].data.astype(float), h[1].data.astype(float), h[0].header
            if img.shape != iv.shape or h[1].header.get("BANDS", hdr.get("BANDS", bb)).strip() != hdr.get("BANDS", bb).strip():
                raise query.SourceDown(f"{lay} image and inverse variance disagree in shape or bands")
        if img.ndim == 2:                                   # one band: the viewer sends a plain image
            img, iv = img[None], iv[None]
        if img.ndim != 3 or img.shape[0] != len(hdr.get("BANDS", bb).strip()):
            raise query.SourceDown(f"{lay} image shape disagrees with band list")
        iv[~np.isfinite(img) | ~np.isfinite(iv) | (iv < 0)] = 0.0
        if (iv > 0).any():
            break
    area = (pixscale / LS_PIXSCALE) ** 2 if lay in ("ls-dr10", "ls-dr9", north) else 1.0
    out = dict(image=img * area, ivar=iv / area ** 2, bands=list(hdr.get("BANDS", bb).strip()), wcs=_wcs(hdr), pixscale=pixscale, layer=lay, model=None)
    out["no_data"] = [b for b in bands if b not in out["bands"] or not (iv[out["bands"].index(b)] > 0).any()]
    out["xy"] = tuple(float(v) for v in out["wcs"].world_to_pixel_values(ra, dec))
    if model:
        with fits.open(io.BytesIO(query.fetch(LS_URL + "fits-cutout", dict(p, layer=lay + "-model"), _fits_ok, suffix="fits", timeout=90))) as h:
            m = h[0].data.astype(float)
            m = m[None] if m.ndim == 2 else m
            if m.shape != img.shape or list(h[0].header.get("BANDS", bb).strip()) != out["bands"]:
                raise query.SourceDown(f"{lay} image and model disagree in shape or bands")
            out["model"] = m * area
    return out


def _regrid_stamp(p, ratio, half):
    """A centred odd PSF stamp on pixels `ratio` times its own (quintic spline, values at the new pixel centres), padded with zeros
    or cut to 2 half + 1 pixels, unit sum."""
    from scipy.ndimage import map_coordinates
    c, h = p.shape[0] // 2, min(half, int(p.shape[0] // 2 / ratio))
    g = c + np.arange(-h, h + 1) * ratio
    out = p[c - h:c + h + 1, c - h:c + h + 1] if ratio == 1 else np.clip(map_coordinates(p, np.meshgrid(g, g, indexing="ij"), order=5), 0, None)
    return np.pad(out, half - h) / out.sum()


def legacy_psf(ra, dec, layer="ls-dr10", bands="griz", timeout=400, pixscale=0.262):
    """The coadd PSF model at a position (viewer coadd-psf), one unit-sum stamp per band on pixels of `pixscale` arcsec, the grid of
    legacy_cutout; all stamps 16.5" wide.  The viewer builds it on request: seconds at normal depth, 0.5-3 min in deep fields,
    and HTTP 429 when two requests run at once.

    The viewer sends each stamp in the pixels of the camera and does not say so: 63 x 63 pixels of 0.262" (DECam; MzLS z), but
    31 x 31 pixels of 0.454" for g and r in the north (BASS).  They are put on one grid here.  Up to version 0.8.0 the northern g and
    r stamps came back as sent, 1.7 times too narrow on a 0.262" image.  Check (REAL, 23 northern positions): FWHM of
    the r stamp over the Tractor's psfsize_r 0.75-0.89 read at 0.454", 0.43-0.51 at 0.262"; at 18 DECam positions 0.62-0.81."""
    from astropy.io import fits
    b = query.fetch(LS_URL + "coadd-psf/", dict(ra=f"{ra:.6f}", dec=f"{dec:.6f}", layer=layer, bands=bands), _fits_ok, suffix="fits", timeout=timeout)
    with fits.open(io.BytesIO(b)) as h:
        st = {x.header.get("BAND", "").strip(): np.asarray(x.data, float) for x in h if x.data is not None}
    return {b_: _regrid_stamp(p, pixscale / (BASS_PIXSCALE if p.shape[0] == 31 else 0.262), int(round(31 * 0.262 / pixscale))) for b_, p in st.items()}


def ps1_cutout(ra, dec, size_arcsec=60.0, band="r"):
    """PS1 3pi stack cutout (0.25"/pix): dict(image nmgy, ivar, mask, wcs, exptime, reason).  nmgy = counts / EXPTIME / 10
    (ZP = 25 + 2.5 log10 EXPTIME); the stack.wt map is a variance in counts^2. Pixels with mask != 0 get ivar 0.
    Uses the first sky cell with one stack, variance and mask in this band. Returns image=None and a reason if none qualifies."""
    from astropy.io import fits
    t = query.fetch(PS1_URL + "ps1filenames.py", dict(ra=f"{ra:.6f}", dec=f"{dec:.6f}", filters=band, type="stack,stack.wt,stack.mask"),
                    lambda b: "" if b.startswith(b"projcell") else "not a file list", suffix="txt")
    tab = pd.read_csv(io.BytesIO(t), sep=r"\s+")
    tab = tab[tab["filter"] == band]
    if not (tab.type == "stack").any():
        return dict(image=None, reason="no PS1 stack here")
    products = ("stack", "stack.wt", "stack.mask")
    for _, cell in tab.groupby(["projcell", "subcell"], sort=False):
        files = cell.set_index("type").filename
        if files.index.is_unique and all(k in files and pd.notna(files[k]) for k in products):
            break
    else:
        return dict(image=None, reason="no PS1 sky cell with a matched stack, variance and mask")
    arr = {}
    for k in products:
        b = query.fetch(PS1_URL + "fitscut.cgi", dict(red=files[k], ra=f"{ra:.6f}", dec=f"{dec:.6f}", size=int(round(size_arcsec / 0.25)),
                                                     format="fits", badvalue=-1e30), _fits_ok, suffix="fits", timeout=90)
        with fits.open(io.BytesIO(b)) as h:
            arr[k] = (h[0].data.astype(float), h[0].header)
    img, hdr = arr["stack"]
    if "BSOFTEN" in hdr and "BOFFSET" in hdr:
        return dict(image=None, reason="asinh-compressed stack: variance not linear")
    if not 0 < hdr.get("EXPTIME", np.nan) < np.inf or any(arr[k][0].shape != img.shape for k in products):
        return dict(image=None, reason="invalid PS1 exposure or mismatched image shapes")
    f = 0.1 / hdr["EXPTIME"]
    bad = (img < -1e29) | ~np.isfinite(img)
    var = arr["stack.wt"][0] * f ** 2
    mask = arr["stack.mask"][0]
    bad |= ~(var > 0) | (var > 1e29) | (mask != 0)
    w = _wcs(hdr)
    return dict(image=np.where(bad, 0.0, img * f), ivar=np.where(bad, 0.0, 1 / np.where(bad, 1.0, var)), mask=mask, wcs=w, pixscale=0.25,
                exptime=float(hdr["EXPTIME"]), xy=tuple(float(v) for v in w.world_to_pixel_values(ra, dec)), reason="")


def galex_flux(intbgsub, skybg, rrhr, band):
    """GALEX intbgsub tile (counts/s) to (nmgy, variance nmgy^2): Poisson (source + sky) / exposure, one-count floor."""
    k = 10 ** (0.4 * (22.5 - GALEX_ZP[band]))
    rate, t = np.clip(np.asarray(intbgsub, float) + np.asarray(skybg, float), 0, None), np.asarray(rrhr, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(t > 0, np.maximum(rate / t, 1 / t ** 2), np.nan)
    return np.asarray(intbgsub, float) * k, v * k ** 2


def sdss_variance(img_nmgy, calib_row, sky_counts, gain, dark_variance):
    """SDSS frame variance (nmgy^2): dn = img / cimg + sky; var = (dn / gain + darkVariance) cimg^2 (SDSS frame data model)."""
    c = np.broadcast_to(np.asarray(calib_row, float)[None, :], np.shape(img_nmgy))
    return (np.clip(img_nmgy / c + sky_counts, 0, None) / gain + dark_variance) * c ** 2


# ------------------------------------------------------------------ apertures
def _offsets(sub):
    if not isinstance(sub, (int, np.integer)) or isinstance(sub, bool) or sub <= 0:
        raise ValueError("sub must be a positive integer or None")
    return (np.arange(sub) + 0.5) / sub - 0.5


def ellipse_weights(shape, x0, y0, a, q=1.0, theta=0.0, sub=5):
    """Fraction of each pixel in an ellipse with semi-major a pixels, axis ratio q and theta radians from +x.

    sub=None computes the actual intersection for 0 < q <= 1. An integer
    sub retains sub x sub sampling and the historical q clip to [0.05, 1].
    """
    if sub is None:
        if not 0. < q <= 1.:
            raise ValueError("axis ratio must be in (0, 1]")
        if not np.isfinite([x0, y0, theta, a]).all() or a < 0:
            raise ValueError("finite centre, angle and nonnegative semi-major axis required")
        if a == 0.:
            return np.zeros(shape)
        if q == 1.:
            return _aperture.circle(shape, x0, y0, a)
        c, s = np.cos(theta), np.sin(theta)
        return _aperture.ellipse(shape, x0, y0, [[a*c, -a*q*s], [a*s, a*q*c]])
    off = _offsets(sub)
    if not a > 0 or not np.isfinite([x0, y0]).all():
        return np.zeros(shape)
    c, s, q = np.cos(theta), np.sin(theta), float(np.clip(q, 0.05, 1.0))
    full = np.zeros(shape)
    box = tuple(slice(int(np.clip(m - a - 1, 0, n)), int(np.clip(m + a + 2, 0, n))) for m, n in ((y0, shape[0]), (x0, shape[1])))
    yy, xx = np.mgrid[box]                     # no pixel beyond a circle of radius a can hold light of the ellipse
    w = full[box]
    for dy in off:
        for dx in off:
            u, v = (xx + dx - x0) * c + (yy + dy - y0) * s, -(xx + dx - x0) * s + (yy + dy - y0) * c
            w += np.hypot(u, v / q) <= a       # same boundary arithmetic as curve_of_growth
    return full / sub ** 2


def sky_angle(pa_rad, wcs):
    """Pixel-frame angle (from +x) of a major axis with position angle pa (north through east), through the WCS CD matrix."""
    v = np.linalg.solve(wcs.pixel_scale_matrix, [np.sin(pa_rad), np.cos(pa_rad)])
    return float(np.arctan2(v[1], v[0]))


def aperture_flux(image, ivar, weights, kernel=None, filled=None):
    """Aperture sum on a (PSF-matched) image and its 1-sigma error from ivar through W = A * K_flipped.

    Pixels with missing or non-positive ivar inside take the aperture's median ivar and are counted in frac_nodata.
    Non-finite pixels inside the aperture require filling before a flux can be reported. Multiply err by the
    empty_aperture_ratio (totals) or noise_factor (small local apertures).
    Masked arrays: a masked entry counts as missing (here and in the other functions of this module).
    """
    image, ivar = floats(image), floats(ivar)
    W = weights if kernel is None or kernel.shape == (1, 1) else fftconvolve(weights, kernel[::-1, ::-1], mode="same")
    iv = np.array(ivar, float)
    nod = ~np.isfinite(iv) | (iv <= 0) | ~np.isfinite(image)
    if nod.any():
        g = iv[(np.abs(W) > 1e-6) & ~nod]
        iv[nod] = np.median(g) if g.size else np.nan
    var = float(np.sum(W ** 2 / iv)) if np.all(np.isfinite(iv)) else np.nan
    area = float(weights.sum())
    inside = weights != 0
    flux = np.sum(weights[inside] * image[inside]) if np.isfinite(image[inside]).all() else np.nan
    return dict(flux=float(flux), err=np.sqrt(var), area_pix=area,
                frac_filled=float(np.sum(weights * filled) / area) if filled is not None and area > 0 else 0.0,
                frac_nodata=float(np.sum(weights * nod) / area) if area > 0 else np.nan)


def curve_of_growth(image, x0, y0, a, q, theta, radii, sub=5):
    """Flux inside ellipses of semi-major axis radii (pixels), same q and theta. Fill missing pixels first if their
    flux is to count. sub=None integrates exact ellipse areas, one radius at a time, with the same q
    convention as ellipse_weights. Integer sub keeps the faster shared histogram for long curves."""
    image = floats(image)
    r = np.asarray(radii, float)
    if not np.all(np.isfinite(r) & (r >= 0)) or np.any(np.diff(r) < 0):
        raise ValueError("radii must be finite, non-negative and sorted")
    image = np.where(np.isfinite(image), image, 0.0)
    if sub is None:
        return np.array([np.sum(image*ellipse_weights(image.shape, x0, y0, v, q, theta, sub=None)) for v in r])
    off = _offsets(sub)
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    c, s, q = np.cos(theta), np.sin(theta), float(np.clip(q, 0.05, 1.0))
    val = image.ravel() / sub ** 2
    h = np.zeros(len(r) + 1)
    for dy in off:
        for dx in off:
            u, v = (xx + dx - x0) * c + (yy + dy - y0) * s, -(xx + dx - x0) * s + (yy + dy - y0) * c
            # Each subpixel enters at the first radius >= its distance, as in ellipse_weights.
            i = np.searchsorted(r, np.hypot(u, v / q).ravel(), side="left")
            h += np.bincount(i, weights=val, minlength=len(h))
    return np.cumsum(h[:-1]) * (r > 0)


def grow(image, x0, y0, a, q, theta, floor_a=None, cap_a=None, eps=1e-4, step=0.01):
    """HostPhot-style growth: semi-major a * s, s from 1 to 10 in `step`, until |F_s - F_{s-step}| / |F_s| < eps per step.  The
    difference is taken over at least half a pixel (m steps, limit m eps): two ellipses closer than the 0.2-pixel sampling of
    curve_of_growth hold the same samples, a change of exactly 0, which for a below 2.5 pixels used to end the growth at once, with
    1-12 % of the light and flag 0.  Start near the half-light radius: the last ellipse is 10 a.

    floor_a: smallest semi-major axis (pixels) allowed to stop (4 r_half worked on injections: the test is
    noise-limited near the core; SYNTHETIC S/N 30 without it: median 0.92 of the light, flag 0).  Returns (semi-major axis in
    pixels, flag): 0 converged, 1 never converged (use 2.5 a, the canonical Kron scale, and flag it; also for a = 0 or nan, a
    catalogue's point source), 2 reached the cutout edge (ask a larger cutout), 4 hit cap_a.  Mask or remove neighbours first:
    growth into neighbours cost -0.5 to -1.9 mag on faint dwarfs.
    """
    if not np.isfinite(a) or a <= 0:
        return float(a), 1
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    s = np.arange(1, 10, step)
    A = a * s
    f = curve_of_growth(image, x0, y0, a, q, theta, A)
    smin = 1.0 if floor_a is None else max(1.0, floor_a / max(a, 1e-3))
    c, s_th, q = np.cos(theta), np.sin(theta), float(np.clip(q, 0.05, 1.0))
    h, w = image.shape
    edge = min((min(x0 + 0.5, w - x0 - 0.5) - 2) / np.hypot(c, q * s_th),
               (min(y0 + 0.5, h - y0 - 0.5) - 2) / np.hypot(s_th, q * c))
    m = max(1, int(np.ceil(0.5 / (a * step) - 1e-9))) if a > 1e-6 else len(s)      # steps in half a pixel; no radius: never converged
    for k in range(len(s)):
        if A[k] > edge:
            return float(A[max(k - 1, 0)]), 2
        if cap_a is not None and A[k] > cap_a and s[k] > smin:
            return float(A[max(k - 1, 0)]), 4
        if k >= m and s[k] >= smin and f[k] > 0 and abs(f[k] - f[k - m]) / f[k] < m * eps:
            return float(A[k]), 0
    return float(A[-1]), 1


def model_subtracted_flux(image, model, ivar, weights, host_model_flux):
    """Neighbour-free total: sum of (image - Tractor model) in the aperture + the host's own Tractor flux.
    The model holds every catalogued source, so neighbours and their wings go; light Tractor did not model stays.  The host
    must be the nearest non-DUP, non-star Tractor source.  Subtract local_background(image - model) from image first.
    Error from ivar only: scale by empty_aperture_ratio."""
    image, model, ivar = floats(image), floats(model), floats(ivar)
    m = aperture_flux(np.where(ivar > 0, image - model, 0.0), ivar, weights)
    return dict(m, flux=m["flux"] + float(host_model_flux), residual=m["flux"])


# ------------------------------------------------------------------ PSF matching
def gaussian_kernel(fwhm_band, fwhm_target, pixscale, nsig=5.0):
    """Unit-sum Gaussian taking a Gaussian PSF of fwhm_band to fwhm_target (arcsec).  Returns (kernel, sigma_pix, matched);
    matched False (kernel = delta) when the band is already at or above the target."""
    sb, st = fwhm_band * FWHM_TO_SIGMA / pixscale, fwhm_target * FWHM_TO_SIGMA / pixscale
    if not (np.isfinite(sb) and sb > 0) or sb >= st:
        return np.ones((1, 1)), 0.0, False
    sk = np.sqrt(st ** 2 - sb ** 2)
    h = max(1, int(np.ceil(nsig * sk)))
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    k = np.exp(-0.5 * (x * x + y * y) / _sampled_sigma(sk) ** 2)
    return k / k.sum(), float(sk), True


def fourier_kernel(psf, target, reg=1e-4, crop_half=None):
    """Kernel K with psf * K = target: K^ = T^ conj(P^) / (|P^|^2 + reg |P^(0)|^2); both centred, odd, same shape, unit sum."""
    from numpy.fft import fft2, fftshift, ifft2, ifftshift
    P, T = fft2(ifftshift(psf)), fft2(ifftshift(target))
    K = np.real(fftshift(ifft2(T * np.conj(P) / (np.abs(P) ** 2 + reg * np.abs(P[0, 0]) ** 2))))
    if crop_half is not None:
        c = K.shape[0] // 2
        K = K[c - crop_half:c + crop_half + 1, c - crop_half:c + crop_half + 1]
    return K / K.sum()


def gaussian_psf(n_half, fwhm_pix):
    y, x = np.mgrid[-n_half:n_half + 1, -n_half:n_half + 1]
    g = np.exp(-0.5 * (x * x + y * y) / (fwhm_pix * FWHM_TO_SIGMA) ** 2)
    return g / g.sum()


def psf_match(image, kernel):
    image = floats(image)
    return image.copy() if kernel.shape == (1, 1) else fftconvolve(image, kernel, mode="same")


# ------------------------------------------------------------------ masks
def _image_sources(cat, fields):
    """Primary Tractor detections for masking or calibration, preserving missing values."""
    from ._native import columns, text
    from ._redshifts import positive_flag

    t = columns(cat, (), "Tractor sources", optional=set(fields) | {"type", "ra", "dec", "brick_primary"})
    if "brick_primary" in t:
        t = t[positive_flag(text(t["brick_primary"]))].copy()
    for key in ("type", "ref_cat"):
        if key in t:
            t[key] = text(t[key])
    return t


def star_radius_arcsec(gmag):
    """Mask radius for a Gaia star: 2" x 10^(0.12 (18 - G)), between 2" and 12"."""
    g = np.where(np.isfinite(gmag) & (np.asarray(gmag, float) > 0), gmag, 18.0)
    return np.clip(2.0 * 10 ** (0.12 * (18.0 - g)), 2.0, 12.0)


def stars_to_mask(cat, ra0, dec0):
    """Gaia point sources from a Tractor table (query.legacy_surveys) to mask: (ra, dec, radius").  A Gaia source within 1"
    of (ra0, dec0) without significant parallax or proper motion (S/N <= 3) is the galaxy's nucleus and is kept.
    Require a Gaia association. Use the minimum radius when the G magnitude is missing."""
    from .sky import separation

    if cat is None or not len(cat):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    cat = _image_sources(cat, {"ref_cat", "gaia_phot_g_mean_mag", "pmra", "pmdec", "parallax",
                               "pmra_ivar", "pmdec_ivar", "parallax_ivar"})
    if not {"ref_cat", "type", "ra", "dec"} <= set(cat):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    ra, dec = floats(cat.ra), floats(cat.dec)
    good = np.isfinite(ra) & (np.abs(dec) <= 90.)
    star = good & cat.type.eq("PSF").to_numpy(bool) & cat.ref_cat.isin(["G2", "GE", "G3"]).to_numpy(bool)
    x, y, plx = _astrometry.tractor_significance(cat)
    moving = (plx > 3) | (np.abs(x) > 3) | (np.abs(y) > 3)
    star[good] &= (separation(ra0, dec0, ra[good], dec[good]) > 1.0) | moving[good]
    mag = floats(cat.gaia_phot_g_mean_mag) if "gaia_phot_g_mean_mag" in cat else np.full(len(cat), np.nan)
    return ra[star], dec[star], star_radius_arcsec(mag[star])


def disc_mask(shape, xs, ys, r_pix):
    """Boolean mask of discs (pixel centres and radii)."""
    m = np.zeros(shape, bool)
    for x, y, r in zip(xs, ys, np.broadcast_to(r_pix, np.shape(xs))):
        x0, x1, y0, y1 = max(0, int(x - r - 1)), min(shape[1], int(x + r + 2)), max(0, int(y - r - 1)), min(shape[0], int(y + r + 2))
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m[y0:y1, x0:x1] |= np.hypot(xx - x, yy - y) <= r
    return m


def fill_masked(image, bad, x0, y0, q=1.0, theta=0.0):
    """Replace bad pixels by the median of good pixels in the same 1-pixel ring about (x0, y0); a ring without good pixels
    takes the nearest ring's value. If there are no good pixels anywhere, the filled values remain undefined (NaN).

    q, theta: axis ratio and pixel angle of the rings, as in ellipse_weights.  Give them for an inclined galaxy: with round
    rings (the default) a star mask on the major axis is filled too faint, on the minor axis too bright.  SYNTHETIC discs, a mask
    of 0.6 R_e radius at 1 R_e: total flux -6 % / +4 % at q = 0.6, -17 % / +6 % at q = 0.3; with q and theta 0.5 % and 1.7 %."""
    image = floats(image)
    out = image.copy()
    bad = np.asarray(bad, bool) | ~np.isfinite(out)
    if not bad.any():
        return out
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    c, s = np.cos(theta), np.sin(theta)
    u, v = (xx - x0) * c + (yy - y0) * s, -(xx - x0) * s + (yy - y0) * c
    ring = np.floor(np.hypot(u, v / float(np.clip(q, 0.05, 1.0)))).astype(int)
    good = ~bad & np.isfinite(image)
    med = np.full(ring.max() + 1, np.nan)
    rg, vg = ring[good], out[good]
    o = np.argsort(rg, kind="stable")
    rg, vg = rg[o], vg[o]
    lo = np.searchsorted(rg, np.arange(len(med) + 1))
    for r in np.flatnonzero(np.diff(lo)):
        med[r] = np.median(vg[lo[r]:lo[r + 1]])
    have = np.flatnonzero(np.isfinite(med))
    if not len(have):
        out[bad] = np.nan
        return out
    for r in np.unique(ring[bad]):
        if not np.isfinite(med[r]):
            med[r] = med[have[np.argmin(np.abs(have - r))]]
    out[bad] = med[ring[bad]]
    return out


# ------------------------------------------------------------------ background and noise
def local_background(image, x0, y0, r_in, r_out=None, bad=None, nsig=3.0, iters=5):
    """3-sigma-clipped median and robust SD in an annulus r_in..r_out (pixels; default to the cutout edge) about (x0, y0),
    to subtract before every aperture.  Returns (level, rms, n_pixels).
    Viewer cutouts can carry residual sky of a few tenths of the pixel noise: over a large aperture that dominates."""
    image = floats(image)
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    rr = np.hypot(xx - x0, yy - y0)
    sel = (rr >= r_in) & (rr <= (min(image.shape) / 2 - 1 if r_out is None else r_out)) & np.isfinite(image)
    v = image[sel & (True if bad is None else ~bad)]
    if len(v) < 10:
        return np.nan, np.nan, len(v)
    for _ in range(iters):
        m, s = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
        keep = np.abs(v - m) < nsig * s
        if not s > 0 or keep.all():
            break
        v = v[keep]
    return float(np.median(v)), float(1.4826 * np.median(np.abs(v - np.median(v)))), len(v)


def empty_aperture_ratio(image, ivar, ok, x0, y0, r_in, r_out, r_ap, kernel=None, n=30, seed=0):
    """Robust scatter of n random apertures (radius r_ap) centred in the annulus r_in..r_out about (x0, y0), fully on `ok`
    pixels, over their median ivar error.  image: sky-subtracted, already PSF-matched with
    `kernel` if one is given (the kernel only shapes the predicted error, as in aperture_flux).  Unlike noise_factor it keeps
    large-scale sky structure, so it is the larger, safer factor for a total.  Survey bricks: g 1.51, r 1.55, i 1.36, z 1.26;
    viewer cutouts, r, 2": median 2.4 (1.4-4.0).
    Returns (ratio, n_used); nan below 8 apertures or when the annulus is empty (r_out <= r_in)."""
    if not r_out > r_in:
        return np.nan, 0
    image, ivar = floats(image), floats(ivar)
    k = np.ones((1, 1)) if kernel is None else kernel
    ok = np.asarray(ok, bool) & np.isfinite(image) & np.isfinite(ivar) & (ivar > 0)
    rng, sums, preds, tries = np.random.default_rng(seed), [], [], 0
    while len(sums) < n and tries < 20 * n:
        tries += 1
        rr, ph = np.sqrt(rng.uniform(r_in ** 2, r_out ** 2)), rng.uniform(0, 2 * np.pi)
        xc, yc = x0 + rr * np.cos(ph), y0 + rr * np.sin(ph)
        h = int(np.ceil(r_ap + max(k.shape) // 2 + 2))
        xa, ya = int(xc) - h, int(yc) - h
        if xa < 0 or ya < 0 or xa + 2 * h + 1 > image.shape[1] or ya + 2 * h + 1 > image.shape[0] or not ok[ya:ya + 2 * h + 1, xa:xa + 2 * h + 1].all():
            continue
        m = aperture_flux(image[ya:ya + 2 * h + 1, xa:xa + 2 * h + 1], ivar[ya:ya + 2 * h + 1, xa:xa + 2 * h + 1],
                          ellipse_weights((2 * h + 1, 2 * h + 1), xc - xa, yc - ya, r_ap, sub=11), kernel=kernel)
        sums.append(m["flux"]); preds.append(m["err"])
    if len(sums) < 8:
        return np.nan, len(sums)
    s = np.asarray(sums)
    return float(1.4826 * np.median(np.abs(s - np.median(s))) / np.median(preds)), len(sums)


def _smooth_background(img, size):
    if size <= 31:
        return median_nearest(img, size)
    b = max(2, size // 15)
    H, W = img.shape
    Hb, Wb = -(-H // b), -(-W // b)
    binned = np.median(np.pad(img, ((0, Hb * b - H), (0, Wb * b - W)), mode="edge").reshape(Hb, b, Wb, b), axis=(1, 3))
    bg = median_nearest(binned, max(3, -(-size // b)))
    return np.repeat(np.repeat(bg, b, 0), b, 1)[:H, :W]


def noise_factor(image, var, r_pix, sig_k=0.0, n_try=400, seed=0, avoid_xy=None, avoid_r_pix=0.0, min_n=25):
    """Correlated-noise factor e >= 1: robust SD of random aperture sums on the image minus a median filter, over the
    variance-map prediction, at sky-dominated places only.
    The filter is max(9, 10 r) pixels wide.  An image narrower than 20 r takes the widest one it allows, but not below 6 r (then nan).
    It removes sky structure larger than the filter: right for small local apertures, too small for
    totals (use empty_aperture_ratio).  It still takes a little of the noise where pixels are correlated: SYNTHETIC
    noise blurred by 0.5 to 1.0 pixels, r = 2-5 pixels: 0-5 % low (a filter of 6 r took 5-16 %); white noise is right.  Sources are not masked here: give them
    var = 0, or in a deep image they count as noise.  Returns (e, n_used); e is nan with fewer than min_n apertures (use 1 and flag)."""
    image, var = floats(image), floats(var)
    H, Wd = image.shape
    W, hs = aperture_weights(r_pix, sig_k)
    size = int(max(9, min(np.ceil(10 * r_pix), min(H, Wd) // 2 - 1)))
    if size < 6 * r_pix or size >= min(H, Wd) // 2 or 2 * hs + 1 >= min(H, Wd) // 2:
        return np.nan, 0
    good = np.isfinite(image) & np.isfinite(var) & (var > 0)
    if good.sum() < 100:
        return np.nan, 0
    bg = _smooth_background(np.where(good, image, np.nanmedian(image[good])), size)
    S = fftconvolve(np.where(good, image - bg, 0.0), W, mode="same")
    V = fftconvolve(np.where(good, var, 0.0), W ** 2, mode="same")
    M = fftconvolve(np.where(good, bg, 0.0), W, mode="same")
    ND = fftconvolve((~good).astype(float), W, mode="same") / W.sum()
    rng = np.random.default_rng(seed)
    xs, ys = rng.integers(hs, Wd - hs, n_try), rng.integers(hs, H - hs, n_try)
    ok = (ND[ys, xs] < 1e-3) & (V[ys, xs] > 0) & (np.abs(M[ys, xs]) < 0.5 * np.sqrt(np.clip(V[ys, xs], 0, None)))
    if avoid_xy is not None:
        ok &= np.hypot(xs - avoid_xy[0], ys - avoid_xy[1]) >= avoid_r_pix
    v = S[ys, xs][ok] / np.sqrt(V[ys, xs][ok])
    if len(v) < min_n:
        return np.nan, int(len(v))
    return float(max(1.4826 * np.median(np.abs(v - np.median(v))), 1.0)), int(len(v))


# ------------------------------------------------------------------ supernova light
def sn_light_fraction(flux_fn, mjd, sig1, t_peak, f_site, window=(-20.0, 400.0)):
    """Predicted supernova share of a coadd aperture: exposures weighted
    by 1/sig1^2, SN flux_fn(mjd) (same units and aperture as f_site) summed over exposures within window (observer days)
    of t_peak.  Returns (fraction, n_exposures, n_in_window).  An upper bound in practice (see the module lessons)."""
    mjd, sig1 = np.asarray(mjd, float), np.asarray(sig1, float)
    ok = np.isfinite(mjd) & np.isfinite(sig1) & (sig1 > 0)
    mjd, sig1 = mjd[ok], sig1[ok]
    if not len(mjd):
        return np.nan, 0, 0
    if not np.isfinite(t_peak):
        return np.nan, len(mjd), -1
    w, inw = 1 / sig1 ** 2, (mjd >= t_peak + window[0]) & (mjd <= t_peak + window[1])
    num = float(np.sum(w[inw] * flux_fn(mjd[inw]))) if inw.any() else 0.0
    if num == 0.0:
        return 0.0, len(mjd), int(inw.sum())
    return (num / (f_site * float(w.sum())) if f_site > 0 else np.inf), len(mjd), int(inw.sum())


def sn_in_images(mjd_lo, mjd_hi, t_peak, window=(-30.0, 400.0)):
    """True where an image span [mjd_lo, mjd_hi] overlaps t_peak + window ('any exposure while bright')."""
    return (np.asarray(mjd_hi, float) >= np.asarray(t_peak, float) + window[0]) & (np.asarray(mjd_lo, float) <= np.asarray(t_peak, float) + window[1])


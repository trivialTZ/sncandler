"""Offline image evidence for reviewing an ordered list of possible hosts.

Positions are zero-based (x, y), widths in pixels. The first candidate is
the one under review. Nothing here estimates membership probabilities,
deblends fluxes, changes a HostDecision or interprets a missing host.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d, map_coordinates


@dataclass(frozen=True)
class Core:
    """Central signal, drop to a ring one FWHM out (noise units), and shape.

    fraction is the drop divided by the drop to the outer ring. A larger
    value indicates a sharper peak. Neither drop is a formal significance.
    """
    state: str = "missing"  # resolved, compact, no_peak, missing
    snr: float = np.nan
    contrast: float = np.nan
    fraction: float = np.nan


@dataclass(frozen=True)
class Path:
    """Faintest sample in sky noise units and depth below the fainter end."""
    state: str = "missing"  # light, gap, uncertain, missing
    floor: float = np.nan
    drop: float = np.nan


@dataclass(frozen=True)
class Comparison:
    """A is the selected centre. B is candidate index, starting at one.

    a_residual measures A after subtracting the image rotated around B,
    and conversely for b_residual. Check for asymmetric spiral arms.
    """
    index: int
    relation: str
    bridge: Path
    a_residual: Core
    b_residual: Core


@dataclass(frozen=True)
class Plane:
    band: str
    fwhm: float
    transient_free: bool
    sky: float
    noise_factor: float
    cores: tuple[Core, ...]
    site_links: tuple[Path, ...]
    pairs: tuple[Comparison, ...]


@dataclass(frozen=True)
class Finding:
    index: int
    relation: str
    bands: tuple[str, ...]  # filters supporting this relation


@dataclass(frozen=True)
class Review:
    sn_xy: tuple[float, float]
    candidate_xy: tuple[tuple[float, float], ...]
    planes: tuple[Plane, ...]
    pairs: tuple[Finding, ...]
    candidate_radec: tuple[tuple[float, float], ...] = ()


def _smooth(data, kernel):
    tmp = convolve1d(data, kernel, axis=0, mode="constant")
    return convolve1d(tmp, kernel, axis=1, mode="constant")


def _beam(frame, ivar, bad, site, width, clean):
    """PSF-scale surface brightness. Keep signed flux and the original holes."""
    y, x = np.ogrid[:frame.shape[0], :frame.shape[1]]
    ok = np.isfinite(frame) & np.isfinite(ivar) & (ivar > 0) & ~bad
    if not clean:
        ok &= (x - site[0])**2 + (y - site[1])**2 > (2 * width)**2
    border = ((np.minimum(y, frame.shape[0] - 1 - y) < frame.shape[0] / 6)
              | (np.minimum(x, frame.shape[1] - 1 - x) < frame.shape[1] / 6))
    outer = ok & border
    if min(frame.shape) < 8 * width or outer.sum() < max(40, border.sum() / 2):
        return None, np.nan, np.nan

    sky = float(np.median(frame[outer]))
    sigma = width / np.sqrt(8 * np.log(2))
    radius = int(np.ceil(4 * sigma))
    k = np.exp(-.5 * (np.arange(-radius, radius + 1) / sigma)**2)
    k /= k.sum()
    norm = _smooth(ok.astype(float), k)
    use = ok & (norm >= .9)
    outer &= use
    if outer.sum() < max(30, border.sum() / 4):
        return None, sky, np.nan
    scale = np.where(use, norm, 1.)
    value = _smooth(np.where(ok, frame - sky, 0.), k) / scale
    variance = np.divide(1., ivar, out=np.zeros_like(value), where=ok)
    error = np.sqrt(_smooth(variance, k**2)) / scale

    # Estimate a floor on the noise inflation from the actual smoothed
    # border. Extended sources there can make this check conservative.
    z = value[outer] / error[outer]
    factor = max(1., float(1.4826 * np.median(np.abs(z - np.median(z)))))
    return (value, error * factor, use.astype(float)), sky, factor


def _read(beam, xy):
    """Require all pixels used by a bilinear sample, including at a mask edge."""
    v, e, valid = beam
    ij = xy[:, ::-1].T
    if np.any(map_coordinates(valid, ij, order=1, mode="constant") < 1 - 1e-9):
        return None
    return (map_coordinates(v, ij, order=1), map_coordinates(e, ij, order=1))


_THETA = np.arange(12) * np.pi / 6
_RING = np.column_stack([np.cos(_THETA), np.sin(_THETA)])
_SPOKES = np.vstack([np.zeros(2), _RING, 2 * _RING])


def _core(beam, pos, width, about=None):
    if beam is None:
        return Core()
    coords = pos + width * _SPOKES
    samples = _read(beam, coords)
    if samples is None:
        return Core()
    v, e = samples
    if about is not None:
        reflected = _read(beam, 2 * about - coords)
        if reflected is None:
            return Core()
        v, e = v - reflected[0], np.hypot(e, reflected[1])
    inner, outer = v[1:13], v[13:]
    rise = v[0] - np.median(inner)
    total = v[0] - np.median(outer)
    contrast = rise / np.hypot(e[0], np.median(e[1:13]))
    snr = v[0] / e[0]
    # A steep one-sided gradient is not a nucleus. The two radii help
    # distinguish a resolved maximum from a seeing-sized concentration.
    peak = (snr >= 6 and contrast >= 3 and total > 0 and (v[0] > inner).sum() >= 10)
    fraction = rise / total if peak else np.nan
    state = ("compact" if fraction >= .60 else "resolved") if peak else "no_peak"
    return Core(state, float(snr), float(contrast), float(fraction))


def _path(beam, a, b):
    if beam is None:
        return Path()
    ny, nx = beam[0].shape
    if np.any(np.minimum(a, b) < 0) or np.any(np.maximum(a, b) > [nx - 1, ny - 1]):
        return Path()
    n = max(2, 1 + int(np.ceil(2 * np.linalg.norm(a - b))))
    samples = _read(beam, np.linspace(a, b, n))
    if samples is None:
        return Path()
    v, e = samples
    low = int(np.argmin(v))
    drop = min((v[i] - v[low]) / np.hypot(e[i], e[low]) for i in (0, -1))
    floor = float(np.min(v / e))
    state = "light" if floor >= 3 else "gap" if floor < 1 else "uncertain"
    return Path(state, floor, float(drop))


def _relation(a, b, ar, br, link):
    if link.state == "missing" or "missing" in (a.state, b.state):
        return "inconclusive"
    if (a.state == b.state == ar.state == br.state == "resolved" and link.drop >= 3):
        return "two_peaks"
    if link.state == "light":
        for child, parent, residual, side in [(a, b, ar, "selected"), (b, a, br, "alternate")]:
            if parent.state != "resolved":
                continue
            if child.state == "compact" and residual.state == "compact":
                return side + "_compact"
            if (child.state == residual.state == "no_peak" and child.snr >= 5
                    and abs(residual.snr) < 3 and link.drop < 2):
                return side + "_on_wing"
    return "inconclusive"


def _compare(beam, coords, cores, j, width):
    a, b = coords[0], coords[j]
    link = _path(beam, a, b)
    if link.state == "missing":
        return Comparison(j, "inconclusive", link, Core(), Core())
    if np.linalg.norm(a - b) < 2 * width:
        return Comparison(j, "unresolved", link, Core(), Core())
    ar = _core(beam, a, width, b)
    br = _core(beam, b, width, a)
    return Comparison(j, _relation(cores[0], cores[j], ar, br, link), link, ar, br)


def _combine(planes, j):
    relations = [p.pairs[j - 1].relation for p in planes]
    active = set(relations) - {"unresolved", "inconclusive"}
    if len(active) > 1:
        return Finding(j, "conflict", ())
    if not active:
        state = "unresolved" if relations.count("unresolved") >= 2 else "inconclusive"
    else:
        state = active.pop()
        if state.endswith("_on_wing"):
            # A peak in even one other filter is a reason to keep the rival.
            selected = state.startswith("selected")
            for p in planes:
                pair = p.pairs[j - 1]
                direct = p.cores[0 if selected else j]
                residual = pair.a_residual if selected else pair.b_residual
                if any(c.state in ("resolved", "compact") for c in (direct, residual)):
                    return Finding(j, "conflict", ())
    bands = tuple(p.band for p, r in zip(planes, relations) if r == state)
    if state == "inconclusive" or len(bands) < 2:
        return Finding(j, "inconclusive", ())
    return Finding(j, state, bands)

def _vector(value, n, name, boolean=False):
    if np.ma.is_masked(value) and not boolean:
        raise ValueError(f"{name} must be measured for every band")
    v = np.asarray(np.ma.filled(value, False) if boolean else value)
    if v.ndim == 0:
        v = np.repeat(v, n)
    if v.shape != (n,) or (v.dtype.kind != "b" if boolean else v.dtype.kind not in "fiu"):
        raise ValueError(f"{name} needs a scalar or one value per band of the expected type")
    return v if boolean else v.astype(float)


def _bad_pixels(mask, shape):
    bad = np.asarray(np.ma.filled(mask, True)) if mask is not None else np.zeros(shape[-2:], bool)
    if bad.dtype.kind != "b" or bad.shape not in (shape, shape[-2:]):
        raise ValueError("mask must be Boolean and match the image or its spatial shape")
    return bad


def _inputs(image, ivar, candidates, sn_xy, fwhm, bands, mask, transient_free):
    im, iv = np.asarray(image), np.asarray(ivar)
    if im.ndim not in (2, 3) or not im.size or im.shape != iv.shape:
        raise ValueError("image and ivar need the same non-empty 2D or 3D shape")
    if im.dtype.kind not in "fiu" or iv.dtype.kind not in "fiu":
        raise ValueError("image and ivar must be real-valued numeric arrays")
    if im.ndim == 2:
        im, iv = im[None], iv[None]
    n = len(im)
    names = ("image",) if bands is None else tuple(bands)
    if len(names) != n or any(not isinstance(s, str) or not s.strip() for s in names) or len({s.strip().casefold() for s in names}) != n:
        raise ValueError("give a distinct band name for each plane")
    widths = _vector(fwhm, n, "fwhm")
    if not np.isfinite(widths).all() or np.any(widths < 2):
        raise ValueError("fwhm must be finite and at least two pixels")
    clean = _vector(transient_free, n, "transient_free", boolean=True)
    bad = np.broadcast_to(_bad_pixels(mask, im.shape), im.shape)
    for source in (image, ivar):
        if np.ma.is_masked(source):
            bad = bad | np.ma.getmaskarray(source)
    site, coords = np.asarray(sn_xy, float), np.asarray(candidates, float)
    if (site.shape != (2,) or coords.ndim != 2 or not len(coords) or coords.shape[1] != 2
            or not np.isfinite(site).all() or not np.isfinite(coords).all()):
        raise ValueError("supply a finite (x, y) site and one or more finite candidate (x, y) pairs")
    return im, iv, coords, site, widths, names, bad, clean


def review(image, ivar, candidates, *, sn_xy, fwhm, bands=None, mask=None, transient_free=False):
    """Compare candidate zero with each alternative on co-registered cutouts.

    Supply a 2D image or a (band, y, x) cube, matching inverse variance
    and a Boolean bad-pixel mask (optional, shared 2D or matching). Give
    each filter once, named by bands for a cube. fwhm is the effective
    PSF FWHM in pixels, scalar or per filter. Give the transient position
    sn_xy and an ordered list of candidate centres in zero-based (x, y).

    Unless transient_free is explicitly True for a band, mask a two-FWHM
    disc around the explosion. Mask larger artefacts and wings separately.
    Use reference images with blank sky around the edges and adequate
    sampling (at least two pixels per FWHM). No background source removal
    or PSF reconstruction is attempted. Read the per-band planes even if
    the conservative cross-filter finding in pairs is inconclusive.
    """
    im, iv, coords, site, widths, names, bad, clean = _inputs(image, ivar, candidates, sn_xy, fwhm, bands, mask, transient_free)
    planes = []
    for i, band in enumerate(names):
        width = float(widths[i])
        beam, sky, factor = _beam(np.asarray(im[i], float), np.asarray(iv[i], float), bad[i], site, width, clean[i])
        cores = tuple(_core(beam, pos, width) for pos in coords)
        links = tuple(_path(beam, site, pos) for pos in coords)
        pairs = tuple(_compare(beam, coords, cores, j, width) for j in range(1, len(coords)))
        planes.append(Plane(band, width, bool(clean[i]), sky, factor, cores, links, pairs))
    findings = tuple(_combine(planes, j) for j in range(1, len(coords)))
    return Review(tuple(site.tolist()), tuple(map(tuple, coords.tolist())), tuple(planes), findings)


def _positions(decision, max_others):
    from .hostrank import Ranking
    if isinstance(max_others, bool) or not isinstance(max_others, (int, np.integer)) or max_others < 0:
        raise ValueError("max_others must be a nonnegative integer")
    if isinstance(decision, Ranking):
        if not decision.positions:
            raise ValueError("no selected host to review")
        return list(decision.positions[:max_others + 1])
    if decision.host is None:
        raise ValueError("no selected host to review")
    galaxies = [decision.host, decision.runner_up, decision.rival, *(g for _, g in decision.others)]
    positions = []
    for galaxy in galaxies:
        if len(positions) > max_others:
            break
        if galaxy is not None:
            pos = (float(galaxy.ra) % 360, float(galaxy.dec))
            if pos not in positions:
                positions.append(pos)
    return positions


def _project(cutout, positions, decision):
    """Check a ranking against the image before masking its transient position."""
    from astropy.coordinates import SkyCoord

    event = getattr(decision, "site_radec", None)
    coords = positions if event is None else (event, *positions)
    xy = np.column_stack(cutout["wcs"].world_to_pixel(SkyCoord(coords, unit="deg")))
    if event is None:
        return xy
    site = np.asarray(cutout["xy"], float)
    if site.shape != (2,) or not np.isfinite(xy).all() or not np.linalg.norm(site - xy[0]) <= .5:
        raise ValueError("cutout and ranking must refer to the same event")
    return xy[1:]


def review_cutout(cutout, decision, *, fwhm, mask=None, transient_free=False, max_others=3):
    """Review an existing HostDecision in a local imphot.legacy_cutout-like dict.

    Use cutout['xy'] for the transient, even when the target is off-centre.
    Return the selected position first, then runner_up, rival and others
    in that order, skipping repeated positions. A hostrank.Ranking instead
    uses its positions in order. Its event must agree with the cutout
    within half a pixel. fwhm is in output pixels. The cutout's mask
    and any extra mask supplied here both exclude pixels.
    """
    from dataclasses import replace

    positions = _positions(decision, max_others)
    xy = _project(cutout, positions, decision)
    stored = cutout.get("mask")
    if mask is None:
        mask = stored
    elif stored is not None:
        shape = np.shape(cutout["image"])
        mask = _bad_pixels(stored, shape) | _bad_pixels(mask, shape)
    result = review(cutout["image"], cutout["ivar"], xy, sn_xy=cutout["xy"], fwhm=fwhm, bands=cutout["bands"],
                    mask=mask, transient_free=transient_free)
    return replace(result, candidate_radec=tuple(positions))

def plot_pair(image, ivar, candidates, *, sn_xy, fwhm, mask=None, transient_free=False, mode="light"):
    """Show one 2D frame and its signed residuals about each of two centres.

    A (circle) is selected, B (square) is the alternative. The cross marks
    the transient. Grey pixels lack support. Residual colours are shared,
    centred on zero and measured in approximate sky noise units. The
    reflection is a symmetry check, not a fitted galaxy subtraction.
    Returns a matplotlib Figure. Close it after saving in batch use.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm
    from . import _style

    im, iv, coords, site, widths, _, bad, clean = _inputs(image, ivar, candidates, sn_xy, fwhm, None, mask, transient_free)
    if len(coords) != 2:
        raise ValueError("plot_pair needs two candidate centres")
    beam, _, _ = _beam(im[0].astype(float), iv[0].astype(float), bad[0], site, widths[0], clean[0])
    if beam is None:
        raise ValueError("insufficient sky for a review image")
    v, e, valid = beam
    y, x = np.indices(v.shape)
    residuals = []
    for cx, cy in coords:
        pos = np.array([2 * cy - y, 2 * cx - x])
        def reflect(data):
            return map_coordinates(data, pos, order=1, mode="constant")
        use = (valid > 0) & (reflect(valid) >= 1 - 1e-9)
        r = (v - reflect(v)) / np.hypot(e, reflect(e))
        residuals.append(np.where(use, r, np.nan))

    with _style.theme(mode, size=10) as c:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), layout="none")
        fig.subplots_adjust(left=.028, right=.972, top=.84, bottom=.09, wspace=.14)
        raw = np.where(valid > 0, v / e, np.nan)
        limit = max(5., *(float(np.max(np.abs(a[np.isfinite(a)]), initial=0)) for a in residuals))
        for i, (ax, layer, title) in enumerate(zip(axes, [raw, *residuals], ["Smoothed light", "Subtract about A", "Subtract about B"])):
            cap = limit if i else max(5., float(np.nanmax(raw)))
            norm = AsinhNorm(linear_width=3, vmin=-cap if i else -3, vmax=cap)
            ax.set_facecolor(c.muted)
            m = ax.imshow(layer, norm=norm, cmap="RdBu_r" if i else "magma", origin="lower", interpolation="nearest")
            ax.set_title(title)
            for point, marker, colour in zip([*coords, site], ["o", "s", "+"], ["#36eaff", "#ffe25f", "#ffffff"]):
                for edge, lw in [("#15191d", 3.2), (colour, 1.7)]:
                    ax.plot(*point, marker=marker, markersize=10, markeredgewidth=lw, color=edge, markerfacecolor="none", scalex=False, scaley=False)
            ax.set_xticks([])
            ax.set_yticks([])
            ticks = norm.inverse(np.linspace(0, 1, 5))
            ticks[np.abs(ticks) < 1.e-10] = 0.
            bar = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=.05, pad=.045, ticks=ticks, format="%.3g")
            bar.ax.minorticks_off()
        fig.suptitle(f"A  circle     B  square     SN  +       |       FWHM {widths[0]:.2f} px     "
                     f"{'Reference' if clean[0] else 'SN masked'}     |     Sky noise units     |     Grey = missing", color=c.ink)
    return fig

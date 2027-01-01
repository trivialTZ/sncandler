"""Joint fits to local images at supplied candidate centres.

Keep the catalogue decision. A suggestion requires an independent SN
spectrum, securely attributed galaxy spectra and corroborating images.
Nothing here downloads cutouts, changes a host or assigns probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import nnls

from . import hostreview, hosts, sky


@dataclass(frozen=True)
class Redshift:
    """Heliocentric transient redshift. Only origin='sn_spectrum' can arbitrate."""
    z: float
    error: float
    origin: str = "unknown"


@dataclass(frozen=True)
class Check:
    state: str = "none"
    source: str = ""
    z: float = np.nan
    error: float = np.nan


@dataclass(frozen=True)
class Component:
    """Gain on removing a source, extension over a PSF, and central contrast.

    The first two are square roots of weighted sums of squares differences.
    All three are diagnostics, not formal detection significances.
    """
    state: str = "missing"  # missing, blended, weak, compact, extended
    gain: float = np.nan
    extension: float = np.nan
    contrast: float = np.nan
    site_fraction: float = np.nan

    @property
    def detected(self):
        return self.state in ("compact", "extended")


@dataclass(frozen=True)
class Plane:
    band: str
    transient_free: bool
    sources: tuple[Component, ...]
    noise_factor: float


@dataclass(frozen=True)
class Pair:
    index: int
    bands: tuple[str, ...]
    extended_bands: tuple[str, ...]

    @property
    def detected(self):
        return len(self.bands) >= 2

    @property
    def both_extended(self):
        return len(self.extended_bands) >= 2


@dataclass(frozen=True)
class Scene:
    candidate_xy: tuple[tuple[float, float], ...]
    planes: tuple[Plane, ...]
    pairs: tuple[Pair, ...]
    spectra: tuple[Check, ...]
    light_index: int | None
    proposed_index: int | None
    reason: str
    candidate_radec: tuple[tuple[float, float], ...] = ()
    reference_index: int | None = None

    @property
    def spectral_index(self):
        """Unique match against measured alternatives, before the image check."""
        return _spectral_index(self.spectra)


def pre_event(mjd_start, mjd_end, *, before_mjd):
    """Is the complete exposure span strictly before a safe MJD cutoff?

    Supply the earliest plausible onset or an earlier date, allowing for
    uncertainty. A discovery date or time of maximum can be too late.
    Masked, sentinel, missing or inverted dates cannot certify a band.
    """
    start, end = [np.ma.asarray(t, dtype=float).filled(np.nan) for t in (mjd_start, mjd_end)]
    if start.shape != end.shape or np.ndim(before_mjd):
        raise ValueError("matching exposure spans and a scalar cutoff are required")
    cutoff = float(before_mjd) if before_mjd is not None and not np.ma.is_masked(before_mjd) else np.nan
    return (np.isfinite(cutoff) & (start > 0) & (start <= end) & (end < cutoff))


def _checks(coords, spectra, redshift):
    """Use just uniquely owned, independently targeted primary galaxy spectra."""
    if spectra is None or not len(spectra.t):
        return tuple(Check() for _ in coords)
    t = spectra.t
    if not {"spectype", "z_err", "src"} <= set(t):
        return tuple(Check() for _ in coords)
    usable = (t.spectype.astype(str).str.strip().str.upper().eq("GALAXY")
              & t.src.isin(["DESI", "SDSS"]) & t.pedigree.eq("independent"))
    t = t[usable].reset_index(drop=True)
    if t.empty:
        return tuple(Check() for _ in coords)
    from pandas import to_numeric
    t["z_err"] = to_numeric(t.z_err, errors="coerce")
    ra, dec = np.asarray(coords).T
    sep = sky.separation(ra[:, None], dec[:, None], t.ra.to_numpy(), t.dec.to_numpy())
    independent = (redshift is not None and redshift.origin == "sn_spectrum"
                   and 0 < redshift.z < 20 and 0 < redshift.error <= .02)
    checks = []
    for d in sep:
        close = d <= 1.
        g = t[close]
        if g.empty:
            checks.append(Check())
            continue
        if (np.any((sep[:, close] <= 1.5).sum(axis=0) > 1) or hosts.SpecZ.discordant(g, hosts.RULES)
                or not g.z_err.between(0, .001, inclusive="right").fillna(False).all()):
            checks.append(Check("ambiguous"))
            continue
        row = g.sort_values(["rank", "z_err", "z"]).iloc[0]
        state = "no_transient_z"
        if independent:
            states = {hosts.redshift_state(z, redshift.z, np.hypot(redshift.error, err)) for z, err in zip(g.z, g.z_err)}
            state = states.pop() if len(states) == 1 else "ambiguous"
        checks.append(Check(state, str(row.src), float(row.z), float(row.z_err)))
    return tuple(checks)


def _profiles(width, psf):
    """Unit-flux point template and three sizes broadened by the same PSF."""
    if psf is None:
        from .morph import moffat_psf
        psf = moffat_psf(width)
    psf = np.asarray(psf, dtype=float)
    if (psf.ndim != 2 or min(psf.shape) < 3 or any(n % 2 == 0 for n in psf.shape)
            or not np.isfinite(psf).all() or psf.sum() <= 0):
        raise ValueError("each PSF needs a finite odd 2D stamp with positive sum")
    point = np.pad(psf / psf.sum(), int(np.ceil(5 * width)))
    return (point, *(gaussian_filter(point, width * s, mode="constant") for s in (.45, 1., 2.)))


def _columns(stamps, coords, x, y):
    cy, cx = np.array(stamps[0].shape) // 2
    return np.column_stack([map_coordinates(k, [cy + y - b, cx + x - a], order=1, mode="constant")
                            for a, b in coords for k in stamps])


def _solve(design, y):
    # Once the only source is removed the sky-projected residual is y.
    # An NNLS call with zero columns can report a zero residual instead.
    if design.shape[1] == 0:
        return np.empty(0), float(y @ y)
    norm = np.linalg.norm(design, axis=0)
    scale = np.where(norm > 0, norm, 1.)
    coef, cost = nnls(design / scale, y, maxiter=20 * len(scale))
    return coef / scale, cost**2


def _source(j, model, target, y, x, flux, err, xy, width, full, chi, site_fraction):
    """Remove and refit all neighbours, then test a PSF-only replacement."""
    keep = np.ones(model.shape[1], bool)
    keep[j*4:j*4+4] = False
    _, null = _solve(model[:, keep], target)
    keep[j*4] = True
    _, point = _solve(model[:, keep], target)
    gain, extension = np.sqrt(np.maximum(0., np.array([null, point]) - chi))

    # Require a central excess in the actual neighbour-subtracted pixels.
    # This guards against a broad basis absorbing unrelated outlying light.
    d = np.hypot(x - xy[0], y - xy[1]) / width
    inner, ring = d < .55, (d >= 1.25) & (d < 1.85)
    if not inner.any() or ring.sum() < 8:
        return Component()
    residual = flux - full.sum(axis=1) + full[:, j]
    signal = np.mean(residual[inner]) - np.median(residual[ring])
    noise = np.hypot(np.linalg.norm(err[inner]) / inner.sum(), 1.253 * np.median(err[ring]) / np.sqrt(ring.sum()))
    contrast = signal / noise
    state = "weak"
    if gain >= 6 and contrast >= 4:
        state = "extended" if extension >= 5 else "compact"
    return Component(state, float(gain), float(extension), float(contrast), float(site_fraction))


def _detrend(image, ivar, bad):
    """Remove a smooth sky tilt before estimating correlated noise on the rim."""
    ny, nx = image.shape
    if min(ny, nx) < 12:
        return image
    ok = np.isfinite(image) & np.isfinite(ivar) & (ivar > 0) & ~bad
    edges = np.linspace((0, 0), (ny, nx), 7, dtype=int)
    patches = []
    for j in range(6):
        for i in range(6):
            if min(i, j, 5 - i, 5 - j):
                continue
            y0, y1 = edges[j:j+2, 0]
            x0, x1 = edges[i:i+2, 1]
            sl = np.s_[y0:y1, x0:x1]
            if ok[sl].mean() >= .6:
                patches.append(((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2, np.median(image[sl][ok[sl]])))
    if len(patches) < 10:
        return image
    x, y, z = np.asarray(patches).T
    design = np.column_stack([x, y, np.ones_like(x)])
    keep = np.ones(len(z), bool)
    a = b = 0.
    for _ in range(3):
        if keep.sum() < 8 or np.linalg.matrix_rank(design[keep]) < 3:
            break
        a, b, _offset = np.linalg.lstsq(design[keep], z[keep], rcond=None)[0]
        resid = z - a * x - b * y
        diff = np.abs(resid - np.median(resid))
        keep = diff <= 4.5 * np.median(diff)
    return image - a * np.arange(nx) - b * np.arange(ny)[:, None]


def _fit_plane(image, ivar, bad, coords, site, width, clean, psf):
    if not clean:
        y, x = np.ogrid[:image.shape[0], :image.shape[1]]
        bad = bad | ((x - site[0])**2 + (y - site[1])**2 <= (2 * width)**2)
    image = _detrend(image, ivar, bad)
    beam, sky_level, factor = hostreview._beam(image, ivar, bad, site, width, True)
    result = [Component() for _ in coords]
    if beam is None:
        return tuple(result), factor
    valid = beam[2] > 0
    del beam
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    region = np.zeros_like(valid)
    included, supported = [], []
    ny, nx = image.shape
    for i, (x, y) in enumerate(coords):
        if not (0 <= x <= nx - 1 and 0 <= y <= ny - 1):
            continue
        radius = ((xx - x)**2 + (yy - y)**2) / width**2
        region |= radius <= 3.5**2
        included.append(i)
        supported.append(valid[round(y), round(x)] and (valid & (radius < 1)).sum() >= .75 * np.pi * width**2)
    use = valid & region
    if not included or use.sum() < 20 + 4 * len(included):
        return tuple(result), factor

    centres = coords[included]
    stamps = _profiles(width, psf)
    y, x = np.nonzero(use)
    flux = image[use] - sky_level
    # A small modelling floor keeps bright, imperfect PSF cores from
    # dominating. The empirical correlation correction cannot make errors smaller.
    err = np.hypot(factor / np.sqrt(ivar[use]), .03 * flux)
    sky_design = np.column_stack([np.ones_like(x), (x - x.mean()) / width, (y - y.mean()) / width])
    sky_weighted = sky_design / err[:, None]
    if np.linalg.matrix_rank(sky_weighted) < 3:
        return tuple(result), factor
    q, r = np.linalg.qr(sky_weighted, mode="reduced")
    raw = _columns(stamps, centres, x, y)
    weighted = raw / err[:, None]
    data = flux / err
    # Project out an unrestricted tilted sky before nonnegative source fits.
    model = weighted - q @ (q.T @ weighted)
    target = data - q @ (q.T @ data)
    coef, chi = _solve(model, target)
    sky_coef = np.linalg.solve(r, q.T @ (data - weighted @ coef))
    full = (raw * coef).reshape(len(x), len(centres), 4).sum(axis=2)
    sep = np.linalg.norm(centres[:, None] - centres[None, :], axis=2)
    np.fill_diagonal(sep, np.inf)
    blended = sep.min(axis=1) < 1.35 * width

    fractions = np.full(len(centres), np.nan)
    sx, sy = site
    if (clean and all(supported) and len(included) == len(coords) and not blended.any()
            and 0 <= sx <= nx - 1 and 0 <= sy <= ny - 1 and valid[round(sy), round(sx)]):
        value = _columns(stamps, centres, site[:1], site[1:])[0] * coef
        light = value.reshape(-1, 4).sum(axis=1)
        if np.min(light) >= 0 and light.sum() >= 3 * factor / np.sqrt(ivar[round(sy), round(sx)]):
            fractions = light / light.sum()

    for j, i in enumerate(included):
        if supported[j]:
            result[i] = (Component("blended") if blended[j] else
                         _source(j, model, target, y, x, flux - sky_design @ sky_coef, err, centres[j], width, full, chi, fractions[j]))
    return tuple(result), factor


def _spectral_index(checks):
    matches = [j for j, s in enumerate(checks) if s.state == "consistent"]
    if len(checks) > 1 and len(matches) == 1 and all(s.state in ("consistent", "inconsistent") for s in checks):
        return matches[0]
    return None


def _suggest(planes, checks):
    # A site dominated by a single component is a lead only. Keep it
    # distinct from a choice supported by two independent spectra.
    winners = []
    for p in planes:
        for i, source in enumerate(p.sources):
            if source.detected and source.site_fraction >= .85:
                winners.append(i)
    light = winners[0] if len(winners) >= 2 and len(set(winners)) == 1 else None
    j = _spectral_index(checks)
    if j is None:
        return light, None, "spectra_inconclusive"
    if sum(p.transient_free and p.sources[j].detected
           and p.sources[0].state not in ("missing", "blended") for p in planes) < 2:
        return light, None, "insufficient_image_support"
    if any(w != j for w in winners):
        return light, None, "light_conflict"
    return light, j, "spectra_and_image"


def fit(image, ivar, candidates, *, sn_xy, fwhm, bands=None, mask=None, transient_free=False,
        psfs=None, radec=None, spectra=None, redshift=None):
    """Fit up to eight potential hosts together, one filter at a time.

    Arguments follow hostreview.review. Use zero-based (x, y) and PSF FWHM
    in output pixels. Give one centred, odd-sized PSF per band in psfs,
    sampled on this grid. Without stamps use a Moffat with beta=3.5.
    Mask saturation, artifacts and contaminating sources outside the list.
    Unknown epochs mask the site. Set transient_free only on verified data.

    For a spectral check supply the corresponding (RA, Dec) degrees in
    radec, a hosts.SpecZ of vetted direct galaxy spectra, and a Redshift.
    Use heliocentric redshifts. proposed_index is an optional lead into the
    original candidate order, never an automatic switch. light_index is a
    separate diagnostic. Either can be None. No fitted light is photometry.
    """
    im, iv, xy, site, widths, names, bad, clean = hostreview._inputs(image, ivar, candidates, sn_xy, fwhm, bands, mask, transient_free)
    if len(xy) > 8:
        raise ValueError("supply at most eight nearby centres")
    coords = ()
    if radec is not None:
        pos = np.asarray(radec, float)
        if pos.shape != xy.shape:
            raise ValueError("one sky position per candidate is required")
        coords = tuple(hosts._position(*p) for p in pos)
    if spectra is not None and not coords:
        raise ValueError("spectra need sky positions")
    checks = _checks(coords, spectra, redshift) if coords else tuple(Check() for _ in xy)
    if psfs is None:
        psfs = [None] * len(im)
    if len(psfs) != len(im):
        raise ValueError("give one PSF stamp per band")
    planes = []
    for i, name in enumerate(names):
        src, factor = _fit_plane(np.asarray(im[i], float), np.asarray(iv[i], float), bad[i], xy, site,
                                 widths[i], clean[i], psfs[i])
        planes.append(Plane(name, bool(clean[i]), src, float(factor)))
    pairs = []
    for j in range(1, len(xy)):
        detected = tuple(p.band for p in planes if p.sources[0].detected and p.sources[j].detected)
        extended = tuple(p.band for p in planes if p.sources[0].state == p.sources[j].state == "extended")
        pairs.append(Pair(j, detected, extended))
    light, proposed, reason = _suggest(planes, checks)
    return Scene(tuple(map(tuple, xy.tolist())), tuple(planes), tuple(pairs), checks, light, proposed, reason, coords)


def _dates(cut, key, n):
    x = np.ma.asarray(cut.get(key, np.nan), dtype=float).filled(np.nan)
    return hostreview._vector(x, n, key)


def _clean_bands(cut, before_mjd):
    n = len(cut["bands"])
    return pre_event(_dates(cut, "mjd_start", n), _dates(cut, "mjd_end", n), before_mjd=before_mjd)


def fit_cutouts(cutouts, decision, *, before_mjd, spectra=None, redshift=None, max_others=3):
    """Choose one local reference layer and review an existing decision.

    Pass a HostDecision or a hostrank.Ranking. With the latter all indices
    refer to ranking.positions, starting with the guarded choice.
    Give a nonempty sequence of imphot.legacy_cutout-like dictionaries.
    Add fwhm (pixels), mjd_start and mjd_end (scalar or per band) and,
    optionally, Boolean mask and psfs. Each layer has its own WCS and
    transient xy. Supply spans covering ALL contributing exposures.
    Missing dates leave that band masked near the transient. Prefer
    the layer with most available pre-event filters, first on a tie.
    Never add overlapping coadds together or pool their votes.
    """
    coords = hostreview._positions(decision, max_others)
    best = None
    for j, cut in enumerate(cutouts):
        positions = hostreview._project(cut, coords, decision)
        im, iv, _, site, widths, names, bad, _ = hostreview._inputs(
            cut["image"], cut["ivar"], positions, cut["xy"], cut["fwhm"], cut["bands"], cut.get("mask"), False)
        good = _clean_bands(cut, before_mjd)
        def covered(a, v, mask, width):
            x, y = np.rint(site).astype(int)
            h = int(np.ceil(width))
            if min(a.shape) < 8 * width or min(x, y, a.shape[1] - 1 - x, a.shape[0] - 1 - y) < h:
                return False
            sl = np.s_[y-h:y+h+1, x-h:x+h+1]
            ok = np.isfinite(a[sl]) & np.isfinite(v[sl]) & (v[sl] > 0) & ~mask[sl]
            return ok[h, h] and ok.mean() >= .75

        available = np.array([covered(a, v, b, w) for a, v, b, w in zip(im, iv, bad, widths)])
        n = int((good & available).sum())
        if best is None or n > best[0]:
            best = (n, j, positions, site, names, good, cut)
    if best is None:
        raise ValueError("no reference layers supplied")
    _, index, positions, site, names, clean, selected = best
    scene = fit(selected["image"], selected["ivar"], positions, sn_xy=site, fwhm=selected["fwhm"], bands=names,
                mask=selected.get("mask"), transient_free=clean, psfs=selected.get("psfs"), radec=coords,
                spectra=spectra, redshift=redshift)
    return replace(scene, reference_index=index)

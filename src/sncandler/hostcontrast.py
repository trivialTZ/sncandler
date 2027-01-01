"""Inspect faint centres in a bright galaxy's light on local cutouts.

In each band reflect the image about the neighbour, then ask whether a
central excess survives subtraction. The opposite side gives a separate
check of the light profile when the event itself has to be masked.
The cutouts must be co-registered with the same pixel scale and linear
intensities. All coordinates are zero-based (x, y), all widths in pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter

from . import hostrank, hostreview, hostscene


@dataclass(frozen=True)
class Profile:
    """PSF-smoothed measurements in empirical noise units, NaN if unavailable.

    contrast and residual measure the rise from opposing points on a
    ring before and after reflection subtraction. inner and outer follow
    the half of the annulus facing away from the event. path is the
    minimum along the unmasked part of the reflected centre-to-event
    segment. These are diagnostics, not independent Gaussian statistics.
    """
    peak: float = np.nan
    contrast: float = np.nan
    residual: float = np.nan
    inner: float = np.nan
    outer: float = np.nan
    path: float = np.nan

    @property
    def distinct(self):
        return self.peak >= 6 and self.contrast >= 3 and self.residual >= 3

    @property
    def supported(self):
        return ((self.peak >= 6 and self.contrast >= 3)
                or (self.inner >= 6 and self.outer >= 3))


@dataclass(frozen=True)
class Plane:
    band: str
    transient_free: bool
    selected: Profile
    alternative: Profile


@dataclass(frozen=True)
class Comparison:
    """Diagnostics at the first two centres, with no change to the input."""
    planes: tuple[Plane, ...]
    candidate_xy: tuple[tuple[float, float], ...]
    reason: str
    proposed_index: int | None = None
    candidate_radec: tuple[tuple[float, float], ...] = ()
    supporting_bands: tuple[str, ...] = ()

    @property
    def both_distinct(self):
        return sum(p.selected.distinct and p.alternative.distinct for p in self.planes) >= 2

    @property
    def proposed_radec(self):
        if self.proposed_index is not None and self.candidate_radec:
            return self.candidate_radec[self.proposed_index]
        return None


def _read(beam, points):
    # Require all four bilinear samples with nonzero weight to be available.
    ij = points.reshape(-1, 2)[:, ::-1].T
    value, error, ok = (map_coordinates(t, ij, order=1, mode="constant") for t in beam)
    value[ok < 1 - 1.e-9] = np.nan
    error[ok < 1 - 1.e-9] = np.nan
    return value, error


def _median(x, minimum):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size >= minimum else np.nan


_THETA = np.arange(16) * np.pi / 8
_RING = np.column_stack([np.cos(_THETA), np.sin(_THETA)])


def _rise(y, e):
    # Opposed pairs cancel the first-order gradient from a bright neighbour.
    ring = (y[1:9] + y[9:17]) * .5
    sig = np.sqrt(e[0]**2 + (e[1:9]**2 + e[9:17]**2) * .25)
    return _median((y[0] - ring) / sig, 4)


def _inside(pos, shape):
    return 0 <= pos[0] <= shape[1] - 1 and 0 <= pos[1] <= shape[0] - 1


def _profile(beam, a, b, site, width):
    sub = (a - site) / width
    distance = np.linalg.norm(sub)
    outward = sub / distance if distance > 1.e-6 else np.array([1., 0.])
    side = np.array([-outward[1], outward[0]])
    # Sample three parallel rays on the side opposite the transient.
    x = np.linspace(0., 1., 7)
    line = a + width * (x[:, None, None] * sub + np.array([-.5, 0, .5])[None, :, None] * side)
    points = np.vstack([a, a + 1.4 * width * _RING, a + 2 * width * _RING, line.reshape(-1, 2)])
    value, error = _read(beam, points)
    z = value / error
    mir, err = _read(beam, 2 * b - points[:17])
    residual = _rise(value[:17] - mir, np.hypot(error[:17], err))
    away = _RING @ outward >= 0 if distance > 1.e-6 else np.ones(16, bool)
    inner = _median(z[1:17][away], 4)
    outer = _median(z[17:33][away], 4)
    path = np.array([_median(row, 2) for row in z[33:].reshape(7, 3)])
    good = np.flatnonzero(np.isfinite(path))
    support = np.nan
    if distance >= 1. and len(good) >= 3 and np.all(np.isfinite(path[good[0]:])):
        support = float(np.min(path[good[0]:]))
    return Profile(float(z[0]), _rise(value, error), residual, inner, outer, support)


def _beam(image, ivar, bad, site, width, clean):
    if not clean:
        y, x = np.ogrid[:image.shape[0], :image.shape[1]]
        bad = bad | ((x - site[0])**2 + (y - site[1])**2 <= (2 * width)**2)
    # Mask before fitting the sky as well as before smoothing.
    frame = hostscene._detrend(image, ivar, bad)
    return hostreview._beam(frame, ivar, bad, site, width, True)[0]


def _inputs(image, ivar, candidates, sn_xy, fwhm, bands, mask, transient_free):
    data = hostreview._inputs(image, ivar, candidates, sn_xy, fwhm, bands, mask, transient_free)
    im, _, _, site, widths = data[:5]
    if not _inside(site, im.shape[1:]):
        raise ValueError("the event must be inside the cutout")
    if np.max(widths) > min(im.shape[1:]) / 8:
        raise ValueError("cutout needs at least eight FWHM across each axis")
    return data


def compare(image, ivar, candidates, *, sn_xy, fwhm, bands=None, mask=None, transient_free=False):
    """Check exactly two centres on one cutout. No host ranking is needed.

    Use 2D or (band, y, x) images with inverse variances. Supply a Boolean
    bad-pixel mask and the effective PSF FWHM in output pixels. Unknown
    epochs exclude the central two FWHM around the event. Set transient_free
    only for verified clean images. A two-core result warrants a projection
    check. It cannot tell which galaxy contains the transient.
    """
    im, iv, xy, site, widths, names, bad, clean = _inputs(
        image, ivar, candidates, sn_xy, fwhm, bands, mask, transient_free)
    if len(xy) != 2:
        raise ValueError("give two centres")
    valid = all(_inside(v, im.shape[1:]) for v in xy)
    sep = np.linalg.norm(xy[0] - xy[1])
    planes = []
    for u, v, m, w, name, safe in zip(im, iv, bad, widths, names, clean):
        a = b = Profile()
        if valid and sep >= 1.3 * w:
            beam = _beam(u, v, m, site, w, safe)
            if beam is not None:
                a, b = (_profile(beam, p, q, site, w) for p, q in (xy, xy[::-1]))
        planes.append(Plane(name, bool(safe), a, b))
    if not valid:
        reason = "outside_cutout"
    elif np.count_nonzero(sep >= 1.3 * widths) < 2:
        reason = "insufficient_resolution" if len(names) > 1 else "single_band"
    elif sum(p.selected.distinct and p.alternative.distinct for p in planes) >= 2:
        reason = "two_cores"
    elif sum(p.selected.distinct for p in planes) >= 2:
        reason = "selected_core"
    elif sum(p.alternative.supported for p in planes) >= 2:
        reason = "alternative_light"
    else:
        reason = "inconclusive"
    return Comparison(tuple(planes), tuple(map(tuple, xy)), reason)


def _strong_alternative(ranking):
    if not ranking.reviewable or len(ranking.positions) < 2 or len(ranking.ranked) < 2:
        return False
    lead, second = ranking.ranked[:2]
    return (ranking.choice == ranking.original and lead.position == ranking.positions[1]
            and lead.score - second.score > 1.e-10 and ranking.gap > np.log(4.)
            and lead.kind != "PSF" and 0 <= lead.blend <= 1 and lead.softened_dlr <= 6.)


def catalogue_lead(ranking):
    """Return the second sky position for inspection under catalogue criteria alone.

    This is the pre-image comparison used by review_cutout. It also works
    when the cutout is unavailable. A strong raw lead on a doubtful blend
    can still be a bright interloper. Do not treat this as a host decision
    or count it as evidence independent of the image suggestion.
    """
    if not isinstance(ranking, hostrank.Ranking):
        raise ValueError("supply a hostrank ranking")
    return ranking.positions[1] if _strong_alternative(ranking) else None


def review_cutout(cutout, ranking, *, before_mjd=None):
    """Inspect the first two hostrank positions. A proposed position is for review only.

    Pass one co-registered image/ivar cutout with bands, wcs, xy and fwhm.
    Optional mask marks bad pixels. For pre-event images give complete
    mjd_start and mjd_end and a cutoff before the earliest plausible onset.
    Missing date information keeps the transient mask. The cutout xy must
    locate the event used for the ranking, to within half a pixel.
    """
    from dataclasses import replace

    if not isinstance(ranking, hostrank.Ranking) or ranking.site_radec is None:
        raise ValueError("supply a ranking for this event")
    coords = ranking.positions[:2]
    if len(coords) < 2:
        return Comparison((), (), "no_pair")
    xy = hostreview._project(cutout, coords, ranking)
    clean = hostscene._clean_bands(cutout, before_mjd)
    result = compare(cutout["image"], cutout["ivar"], xy, sn_xy=cutout["xy"], fwhm=cutout["fwhm"],
                     bands=cutout["bands"], mask=cutout.get("mask"), transient_free=clean)
    result = replace(result, candidate_radec=coords)
    if (result.reason not in ("alternative_light", "inconclusive")
            or catalogue_lead(ranking) is None):
        return result
    # Angular separation is an observable. Never use a reference host
    # coordinate or infer a missing nucleus from masked central pixels.
    old = next((p for p in ranking.ranked if p.position == ranking.choice), None)
    if old is None:
        return result
    closer = ranking.ranked[0].sep_arcsec < old.sep_arcsec
    if closer:
        # A source nearest the event can lose its core to the event mask.
        support = tuple(p.band for p in result.planes
                        if p.alternative.supported or p.alternative.outer >= 3.)
    else:
        # A bright galaxy elsewhere on the image is not sufficient. Look
        # for extended light to the reflected event radius in each band.
        support = tuple(p.band for p in result.planes
                        if p.alternative.supported and p.alternative.path >= 3.)
    if len(support) < 2:
        return replace(result, reason="insufficient_support", supporting_bands=support)
    return replace(result, proposed_index=1, supporting_bands=support,
                   reason="nearer_light" if closer else "reflected_light")

@dataclass(frozen=True)
class Peak:
    """Location of a repeated local maximum, not a galaxy classification."""
    xy: tuple[float, float]
    bands: tuple[str, ...]
    method: str
    strength: float


def _maxima(beam, centre, radius, width, reflected):
    value, error, good = beam
    y, x = np.ogrid[:value.shape[0], :value.shape[1]]
    d2 = (x - centre[0])**2 + (y - centre[1])**2
    use = good.astype(bool) & (d2 <= radius**2) & (d2 >= (1.3 * width)**2)
    if reflected:
        # Subtract on the native grid, fitting no galaxy shape or colours.
        # Keep holes on both sides. A negative sky fluctuation alone must
        # not seed a detection at the corresponding positive residual.
        yy, xx = np.nonzero(good)
        mirror = 2 * centre - np.column_stack([xx, yy])
        vr, er = _read(beam, mirror)
        use &= value >= 4 * error
        resid = np.full_like(value, np.nan)
        noise = np.full_like(error, np.nan)
        resid[yy, xx] = value[yy, xx] - vr
        noise[yy, xx] = np.hypot(error[yy, xx], er)
        value, error = resid, noise
    field = np.where((good > 0) & np.isfinite(value), value, -np.inf)
    size = 2 * int(np.ceil(.6 * width)) + 1
    top = maximum_filter(field, size=size, mode="constant", cval=-np.inf)
    yy, xx = np.nonzero(use & (field >= 6 * error) & (field == top))
    found = []
    for i, j in zip(xx, yy):
        if i < 1 or j < 1 or i + 1 >= field.shape[1] or j + 1 >= field.shape[0]:
            continue
        patch = field[j-1:j+2, i-1:i+2]
        if not np.isfinite(patch).all():
            continue
        pos = np.array([i, j], float)
        # Subpixel parabolic interpolation along each axis.
        for k, (l, c, r) in enumerate((patch[1], patch[:, 1])):
            if l + r < 2 * c:
                pos[k] += .5 * (l - r) / (l + r - 2 * c)
        if not 1.3 * width <= np.linalg.norm(pos - centre) <= radius:
            continue
        pts = np.vstack([pos, pos + 1.4 * width * _RING])
        v, e = _read(beam, pts)
        if reflected:
            vr, er = _read(beam, 2 * centre - pts)
            v, e = v - vr, np.hypot(e, er)
        rise = _rise(v, e)
        if rise >= 3 and np.count_nonzero(v[0] > v[1:]) >= 12:
            found.append((pos, float(rise)))
    return found


def _repeat(detections, method, tolerance):
    # Anchor on one filter. Do not join a chain of different sources.
    found = []
    for point, _, _ in detections:
        group = {}
        for xy, score, band in detections:
            if np.linalg.norm(xy - point) <= tolerance and (band not in group or group[band][0] < score):
                group[band] = score, xy
        if len(group) >= 2:
            centre = np.median([p for _, p in group.values()], axis=0)
            strength = float(np.median([v for v, _ in group.values()]))
            found.append(Peak(tuple(map(float, centre)), tuple(sorted(group)), method, strength))
    return sorted(found, key=lambda p: (-len(p.bands), -p.strength, p.xy))


def peaks(image, ivar, centre, *, sn_xy, radius, fwhm, bands=None, mask=None, transient_free=False):
    """Find potential companions around a supplied bright centre in pixel coordinates.

    Use registered cutouts and noise maps as for compare. radius is the
    search radius in pixels. The search only uses one known centre. It
    reports direct peaks first, then additional peaks after subtraction
    of a half-turn about centre. Both require at least two distinct
    filters. A reflected peak can be a spiral arm, a star or an artifact.
    This routine never appends a detection to the galaxy catalogue.
    """
    im, iv, xy, site, widths, names, bad, clean = _inputs(
        image, ivar, [centre], sn_xy, fwhm, bands, mask, transient_free)
    if (not _inside(xy[0], im.shape[1:]) or np.ndim(radius) or np.asarray(radius).dtype.kind not in "fiu"
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError("supply a centre on the image and a positive finite radius")
    direct, reflected = [], []
    for u, v, m, w, name, safe in zip(im, iv, bad, widths, names, clean):
        beam = _beam(u, v, m, site, w, safe)
        if beam is None:
            continue
        for dest, subtract in ((direct, False), (reflected, True)):
            dest.extend((p, val, name) for p, val in _maxima(beam, xy[0], radius, w, subtract))
    tolerance = .65 * np.min(widths)
    result = []
    for group, kind in ((direct, "direct"), (reflected, "reflected")):
        for peak in _repeat(group, kind, tolerance):
            if all(np.linalg.norm(np.subtract(peak.xy, p.xy)) > tolerance for p in result):
                result.append(peak)
    return tuple(result)


def peaks_cutout(cutout, centre, *, radius, before_mjd=None):
    """Search around a bright centre on a dated local image.

    Give centre as zero-based (x, y) and radius in pixels. Supply an
    image, ivar, bands, fwhm, event xy and optional bad-pixel mask as
    for review_cutout. Only bands with a complete exposure span strictly
    before the earliest plausible onset may reveal the event site.
    Without a cutoff or dates the search keeps the transient mask.
    """
    return peaks(cutout["image"], cutout["ivar"], centre, sn_xy=cutout["xy"],
                 radius=radius, fwhm=cutout["fwhm"], bands=cutout["bands"],
                 mask=cutout.get("mask"), transient_free=hostscene._clean_bands(cutout, before_mjd))

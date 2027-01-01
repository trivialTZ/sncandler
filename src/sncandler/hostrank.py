"""Optional position-only host ranking on one Legacy Surveys Tractor layer.

Scores order nearby centres for review. They are uncalibrated and must
not be used as association probabilities or sample selection weights.
No query, photometry, redshift transfer or change to a HostDecision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import hosts, sky
from ._arrays import floats


@dataclass(frozen=True)
class Candidate:
    ra: float
    dec: float
    source_id: int | None
    kind: str
    score: float
    sep_arcsec: float
    dlr: float
    softened_dlr: float
    blend: float

    @property
    def position(self):
        return self.ra, self.dec


@dataclass(frozen=True)
class Ranking:
    """The raw score order, guarded first choice and the list for image review.

    With no original host, a provisional lead can be offered for inspection.
    Treat that separately from a change between two existing candidates.
    gap is the raw leader's score minus the original centre's, if available.
    site_radec records the input event. reviewable enables a separate
    image suggestion for a doubtful position-only decision, even if
    blending prevented a catalogue switch.
    """
    ranked: tuple[Candidate, ...]
    original: tuple[float, float] | None
    positions: tuple[tuple[float, float], ...]
    reason: str
    gap: float = np.nan
    site_radec: tuple[float, float] | None = None
    reviewable: bool = False

    @property
    def choice(self):
        return self.positions[0] if self.positions else None

    @property
    def changed(self):
        return self.original is not None and self.choice != self.original

    @property
    def provisional(self):
        return self.original is None and self.choice is not None


# Ridge conditional logit on public YSE and THEx development fields. Fixed
# coefficients in natural-log units. See docs/local-hosts.md for provenance.
_TYPE = {"EXP": 0., "PSF": -.181685, "REX": -.502518, "SER": .004952, "DEV": .070489}


def _ordered(ra, dec, c):
    if c is None or not len(c):
        return ()
    if not c.catalog.eq("LS").fillna(False).all():
        raise ValueError("supply one Legacy Surveys candidate table")
    dx, dy = sky.offsets(ra, dec, c.ra, c.dec)
    a, q, pa, f = (floats(c[k]) for k in ("a", "q", "pa", "flux_r"))
    kind = c.type.to_numpy(str)
    sep = np.hypot(dx, dy)
    dlr = sky.ellipse_radius(dx, dy, a, q, pa)
    # A thin or barely resolved image should not have infinite positional
    # precision across its minor axis. Soften both axes by 0.5 arcsec.
    major = np.hypot(a, .5)
    minor = np.hypot(a * np.maximum(q, .2), .5)
    soft = sky.ellipse_radius(dx, dy, major, minor / major, pa)
    ok = (hosts._eligible(c) & c.has_profile.fillna(False).to_numpy(bool)
          & np.isin(kind, list(_TYPE)) & np.isfinite(f) & (f > 0)
          & (a > 0) & np.isfinite(a) & (q > 0) & (q <= 1) & np.isfinite(pa)
          & (sep <= 60.) & ((dlr <= 12.) | (sep <= 10.)) & (soft <= 12.))
    j = np.flatnonzero(ok)
    blend = floats(c.blend)[j]
    log_f = np.log(np.clip(f[j], .01, 1.e5))
    log_d = np.log1p(soft[j]**2)
    score = (-.483464 * np.log1p(sep[j]**2) - .182441 * log_d
             - .920099 * np.maximum(log_d - 2., 0.)
             + 1.112976 * log_f + .234543 * np.maximum(log_f - 3., 0.)
             - 1.344542 * np.log(np.clip(a[j], .5, 100.))
             - .483162 * np.log1p(np.clip(np.nan_to_num(blend, nan=0.), 0., 100.)))
    rows = []
    for k, i in enumerate(j):
        source = c.source_id.iat[i]
        # Reading ids through a mixed numeric row risks rounding large ints.
        sid = int(source) if pd.notna(source) else None
        rows.append(Candidate(float(c.ra.iat[i]) % 360., float(c.dec.iat[i]), sid, str(kind[i]),
                              float(score[k] + _TYPE[kind[i]]), float(sep[i]), float(dlr[i]),
                              float(soft[i]), float(blend[k])))
    rows.sort(key=lambda p: (-p.score, p.ra, p.dec, p.kind, p.source_id is None, p.source_id))
    unique = {}
    for row in rows:
        unique.setdefault(row.position, row)
    return tuple(unique.values())


def _protected(d, *, inspect_blend=False):
    """Restrict geometric changes to the position-only DLR path."""
    g = d.host
    allowed = {"point_source", "blend_dominated"} if inspect_blend else {"point_source"}
    if d.klass == "firm" or d.nearby_spectra or set(d.review_flags) - allowed:
        return True
    if np.isfinite(hosts.known_z(d.evidence.get("z"))):
        return True
    for source in (g, d.runner_up, d.rival, *d.clusters, *(v for _, v in d.others)):
        if source is None:
            continue
        if (source.families - {"DLR"} or source.zspec_state != "none"
                or np.isfinite(source.zspec) or source.zphot_excludes
                or getattr(source, "_zspec_conflict", False)
                or source.isophote is not None or source.name):
            return True
    return g is not None and (d.klass not in ("fair", "doubtful") or g.catalog != "LS")


def rank(ra, dec, candidates, decision):
    """Rank the same field used for a position-only host decision.

    Supply the full common-schema table from hosts.candidates_from_tractor,
    including sources suppressed by the original vote. Keep marked stars
    in the input, with their vetoes. The returned positions can be used by
    hostscene.fit_cutouts or hostreview.review_cutout. The first position is
    the guarded choice. The old centre, if any, is always among the four.
    Never attach the old score, redshift or photometry to a different centre.
    """
    ra, dec = hosts._position(ra, dec)
    ordered = _ordered(ra, dec, candidates)
    g = decision.host
    original = None
    if g is not None:
        x, y = hosts._position(g.ra, g.dec)
        original = x % 360., y
    by_position = {p.position: p for p in ordered}
    prior = by_position.get(original)
    lead = ordered[0] if ordered else None
    gap = lead.score - prior.score if prior is not None else np.nan
    first = original
    if lead is None:
        reason = "no_candidates"
    elif lead is prior:
        reason = "same_centre"
    elif _protected(decision):
        reason = "protected"
    elif original is not None and prior is None:
        reason = "original_unmeasured"
    elif lead.kind == "PSF" or not 0 <= lead.blend <= 1 or lead.softened_dlr > (5. if g is None else 6.):
        reason = "weak_support"
    elif len(ordered) > 1 and lead.score - ordered[1].score <= 1.e-10:
        reason = "tied"
    elif g is None:
        first, reason = lead.position, "provisional"
    elif gap > np.log(4.):
        first, reason = lead.position, "stronger_profile"
    else:
        reason = "small_gap"
    positions = []
    if first is not None:
        for point in (first, original, *by_position):
            if point is not None and point not in positions:
                positions.append(point)
                if len(positions) == 4:
                    break
    # Keep the catalogue veto in place. A human may inspect a strong
    # blending warning with independent pixel evidence from this field.
    reviewable = (prior is not None and first == original and decision.klass == "doubtful"
                  and not _protected(decision, inspect_blend=True))
    return Ranking(ordered, original, tuple(positions), reason, gap, (ra, dec), reviewable)


def from_tractor(ra, dec, tractor):
    """Position-only comparison using a complete local 60 arcsec Tractor cone.

    Uses the standard offline catalogue decision with no other archives
    or redshift. For an existing decision and additional star flags use rank.
    """
    from . import query
    t = query.local_tables(ra, dec, np.nan, tractor, ls_radius=60.)
    d = query.decide_tables(ra, dec, np.nan, t)
    rows = t["ls"]
    c = hosts.candidates_from_tractor(rows, star_snr=hosts.NEARBY.star_snr) if rows is not None and len(rows) else None
    return rank(ra, dec, c, d)

"""Area of a circular or elliptical aperture in each square pixel, using pixel centres at integer coordinates."""
import numpy as np


def _segment(angle):
    """Twice the area of a circular segment at unit radius."""
    z = angle**2
    return np.where(angle < .1, angle*z*(1./6. - z*(1./120. - z*(1./5040. - z/362880.))),
                    angle-np.sin(angle))


def _quarter(x0, x1, y0, y1, r):
    """Intersection of a positive-quadrant rectangle and the disc.

    The left part spans the full height. The curved remainder is a
    trapezoid plus a circular segment. Its chord determines the angle
    even near tangency, where subtracting two primitives loses precision.
    """
    def edge(y):
        return np.sqrt(np.maximum(0., r-y)*(r+y))

    top, bottom = edge(y1), edge(y0)
    full = np.maximum(0., np.minimum(x1, top)-x0)*(y1-y0)
    a, b = np.maximum(x0, top), np.minimum(x1, bottom)
    part = (a < b) & (y1 > y0)
    if part.any():
        u, v, base = a[part], b[part], y0[part]
        h, k = edge(u), edge(v)
        angle = 2.*np.arcsin(np.minimum(1., .5*np.hypot(v-u, h-k)/r))
        segment = _segment(angle)
        full[part] += .5*((v-u)*((h-base)+(k-base)) + r*r*segment)
    return full


def circle(shape, xc, yc, r):
    """Integrate a disc over a finite image. Uncovered pixels have exactly zero weight."""
    if not np.isfinite([xc, yc]).all():
        raise ValueError("aperture centre must be finite")
    if not 0. < r < np.inf:
        raise ValueError("aperture radius must be finite and positive")
    ny, nx = shape
    w = np.zeros(shape, dtype=float)
    x0, x1 = max(0, int(np.floor(xc-r-.5))), min(nx, int(np.ceil(xc+r+.5))+1)
    y0, y1 = max(0, int(np.floor(yc-r-.5))), min(ny, int(np.ceil(yc+r+.5))+1)
    if x0 >= x1 or y0 >= y1:
        return w
    x = np.abs(np.arange(x0,x1)-xc)
    # Block large stamps. Only boundary pixels need any segment areas.
    rows = max(1, 524288//len(x))
    for first in range(y0,y1,rows):
        last = min(y1, first+rows)
        y = np.abs(np.arange(first,last)-yc)
        inner = np.hypot((y+.5)[:,None], x+.5) <= r
        touch = np.hypot(np.maximum(y-.5,0.)[:,None], np.maximum(x-.5,0.)) < r
        view = w[first:last,x0:x1]
        view[inner] = 1.
        i, j = np.nonzero(touch & ~inner)
        if not len(i):
            continue
        dx, dy = x[j], y[i]
        # Reflect any portion crossing either axis into the first quadrant.
        def intervals(d):
            lo = np.maximum(d-.5, 0.)
            yield lo, d+.5
            if (d < .5).any():
                yield np.zeros_like(lo), np.maximum(.5-d, 0.)

        area = sum(_quarter(a,b,c,d,r) for a,b in intervals(dx) for c,d in intervals(dy))
        view[i,j] = np.clip(area, 0., 1.)
    return w

def _strips(x, y, rx, ry, cross, jac):
    """Ellipse intersections with the unit squares centred at (x, y).

    Cut at the x extrema and every horizontal-edge crossing. Within a
    strip each boundary is one straight line or one elliptical arc. Add
    the area between the two chords, then each arc's segment. The latter
    is a circular segment multiplied by the affine area factor jac.
    """
    left, right = np.maximum(x-.5, -rx), np.minimum(x+.5, rx)
    bottom, top = (y-.5)[:, None], (y+.5)[:, None]
    edges = np.column_stack((bottom, top))
    mid = (cross/ry**2)*edges
    half = (jac/ry**2)*np.sqrt(np.maximum(0., (ry-edges)*(ry+edges)))
    # Extra cuts outside the ellipse have zero width or split one arc.
    cuts = np.column_stack((left, right, mid-half, mid+half))
    cuts = np.clip(cuts, left[:, None], right[:, None])
    cuts.sort(axis=1)

    def limits(u):
        h = np.sqrt(np.maximum(0., (rx-u)*(rx+u)))
        centre, offset = (cross/rx**2)*u, (jac/rx**2)*h
        return centre-offset, centre+offset, h

    low, high, h = limits(cuts)
    height = np.maximum(0., np.minimum(top, high)-np.maximum(bottom, low))
    u, v = cuts[:, :-1], cuts[:, 1:]
    low, high, _ = limits(.5*(u+v))
    curved = (low > bottom).astype(int)+(high < top)
    s, t = h[:, :-1], h[:, 1:]
    angle = np.arctan2(np.maximum(0., v*s-u*t), u*v+s*t)
    trapezoid = (v-u)*(height[:, :-1]+height[:, 1:])
    area = .5*(trapezoid+curved*jac*_segment(angle))
    return np.where((low < top) & (high > bottom), area, 0.).sum(axis=1)


def ellipse(shape, xc, yc, matrix):
    """Integrate a unit disk mapped to pixel offsets (x, y) by a 2 by 2 matrix.

    Matrix columns are the images of the two unit vectors. Either parity
    and non-orthogonal columns are supported. Image indexing remains [y,x].
    """
    if not np.isfinite([xc, yc]).all():
        raise ValueError("aperture centre must be finite")
    m = np.asarray(matrix, float)
    if m.shape != (2, 2) or not np.isfinite(m).all():
        raise ValueError("ellipse requires a finite 2 by 2 matrix")
    (a, b), (c, d) = m
    rx, ry = np.hypot(a, b), np.hypot(c, d)
    jac = abs(a*d-b*c)
    if not 32*np.finfo(float).eps*max(rx, ry)**2 < jac < np.inf:
        raise ValueError("singular ellipse matrix")
    ny, nx = shape
    w = np.zeros(shape, dtype=float)
    x0, x1 = max(0, int(np.floor(xc-rx+.5))), min(nx, int(np.ceil(xc+rx+.5)))
    y0, y1 = max(0, int(np.floor(yc-ry+.5))), min(ny, int(np.ceil(yc+ry+.5)))
    if x0 >= x1 or y0 >= y1:
        return w
    # In disk coordinates (scaled by jac), bound the distance from a
    # pixel centre to any corner. Only the boundary needs strip integrals.
    bound = .5*max(np.hypot(d-b, a-c), np.hypot(d+b, a+c))
    x = np.arange(x0, x1)-xc
    rows = max(1, 65536//len(x))
    for first in range(y0, y1, rows):
        last = min(y1, first+rows)
        y = np.arange(first, last)-yc
        dist = np.hypot(d*x-b*y[:, None], a*y[:, None]-c*x)
        view = w[first:last, x0:x1]
        inside = dist+bound <= jac
        view[inside] = 1.
        i, j = np.nonzero((dist < jac+bound) & ~inside)
        if len(i):
            area = _strips(x[j], y[i], rx, ry, a*c+b*d, jac)
            view[i, j] = np.clip(area, 0., 1.)
    return w

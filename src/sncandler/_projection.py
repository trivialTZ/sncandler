"""Positive piecewise-linear projection of native BC03 spectra."""
import hashlib
import numpy as np


def widths(x):
    """Integrals of the hat functions at each knot, including the two end halves."""
    d = np.diff(x)
    return .5 * np.r_[d[0], d[:-1] + d[1:], d[-1]]


def nodes(base, wavelengths):
    """Resolve the numerical integral of a delta line with a symmetric narrow triangle.

    Its area, rather than peak, sets the luminosity. This is a device for
    broad-band photometry, not a model of the intrinsic spectral profile.
    """
    w = np.sort(wavelengths[(wavelengths > base[0]) & (wavelengths < base[-1])])
    gaps = np.diff(np.r_[base[0], w, base[-1]])
    half = np.minimum(w * 1.e-5, .25 * np.minimum(gaps[:-1], gaps[1:]))
    use = np.all(abs(base[:, None] - w) > 2.*half, axis=1)
    x = np.sort(np.r_[base[use], w - half, w, w + half])
    if not np.all(np.diff(x) > 0.):
        raise ValueError("line wavelengths must be distinct and resolvable")
    return x


def _pieces(grid, a, b):
    i = np.searchsorted(grid, a, side="right") - 1
    d = grid[i+1] - grid[i]
    u, v = (a - grid[i])/d, (b - grid[i])/d
    return ((i, 1.-u, 1.-v), (i+1, u, v))


def matrix(native, x):
    """Map piecewise-linear input F_lambda to area-weighted knot averages.

    Integrating F_lambda times each linear basis function preserves both
    total light and the first wavelength moment of the deposited weights.
    """
    from scipy.sparse import coo_matrix

    for w in (native, x):
        if (w.ndim != 1 or w.size < 2 or not np.isfinite(w).all()
                or w[0] <= 0 or not (np.diff(w) > 0.).all()):
            raise ValueError("expected positive finite increasing wavelengths")
    if native[0] > x[0] or native[-1] < x[-1]:
        raise ValueError("native spectrum does not cover the projected wavelengths")
    edges = np.union1d(x, native[(native > x[0]) & (native < x[-1])])
    a, b = edges[:-1], edges[1:]
    terms = []
    # The product of the two linear interpolants is quadratic on each interval.
    left, right = _pieces(x, a, b), _pieces(native, a, b)
    for i, u, v in left:
        for j, s, t in right:
            terms.append((i, j, ((2*u + v) * s + (u + 2*v) * t) * (b-a) / 6.))
    row, col, val = map(np.concatenate, zip(*terms))
    m = coo_matrix((val, (row, col)), shape=(len(x), len(native))).tocsr()
    return m.multiply(1./widths(x)[:, None]).tocsr()


def digest(arrays):
    """Detect changes to flux arrays, including the relative line powers."""
    h = hashlib.sha256()
    for k in ("lam", "age", "age_edges", "Z", "stellar", "nebular", "line_power", "live_frac"):
        v = arrays[k]
        h.update(v.dtype.str.encode() + b"\0" + str(v.shape).encode() + b"\0" + v.tobytes())
    return h.hexdigest()

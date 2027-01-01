"""Local angular apertures and PSF matching on an IFU pixel grid."""
import numpy as np

from . import _aperture
from .measure import _sampled_sigma


def geometry(wcs, ra, dec):
    """Pixel centre and local tangent-plane Jacobian in arcseconds per pixel.

    A high-level celestial WCS converts the ICRS position into the native
    frame and handles axis order. A symmetric pixel step includes local
    distortion, with offsets on the sphere to avoid RA wrap. A plain
    linear adapter supplies its matrix in degrees per pixel.
    """
    if getattr(wcs, "has_celestial", False):
        from astropy.coordinates import SkyCoord
        x, y = map(float, wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg")))
    else:
        x, y = map(float, wcs.all_world2pix(ra, dec, 0))
    return x, y, jacobian(wcs, x, y)


def jacobian(wcs, x, y):
    """Local tangent-plane Jacobian at a given pixel, arcseconds per pixel."""
    if getattr(wcs, "has_celestial", False):
        if not np.isfinite([x, y]).all():
            raise ValueError("position outside the cube")
        centre = wcs.pixel_to_world(x, y)
        delta = np.array([[.5, 0.], [0., .5], [-.5, 0.], [0., -.5]])
        offsets = centre.spherical_offsets_to(wcs.pixel_to_world(x+delta[:, 0], y+delta[:, 1]))
        points = np.array([v.arcsec for v in offsets])
        j = points[:, :2]-points[:, 2:]
    else:
        j = np.asarray(wcs.pixel_scale_matrix, float)*3600.
    if (j.shape != (2, 2) or not np.isfinite(j).all()
            or abs(np.linalg.det(j)) <= 32*np.finfo(float).eps*np.sum(j*j)):
        raise ValueError("invalid cube pixel scale")
    return j


def _tilted_kernel(widths, sx, sy, corr):
    """Resolve very narrow kernels on an oblique integer pixel grid.

    On a strongly sheared grid the shortest angular steps may run
    across several pixels in each direction. If the moment problem
    cannot be solved in the image-aligned box, choose two shorter
    whole-pixel steps spanning exactly the same lattice. Map the taps
    back without interpolation, preserving sums and second moments.
    """
    try:
        return _solve_kernel(widths, sx, sy, corr)
    except ValueError:
        pass
    cov = np.array([[sx*sx, corr*sx*sy], [corr*sx*sy, sy*sy]])
    metric = np.linalg.inv(cov)
    basis = np.eye(2, dtype=int)
    for _ in range(64):
        gram = basis.T @ metric @ basis
        if gram[1, 1] < gram[0, 0]:
            basis = basis[:, ::-1].copy()
            continue
        n = int(np.rint(gram[0, 1]/gram[0, 0]))
        if not n:
            break
        basis[:, 1] -= n*basis[:, 0]
    else:
        raise ValueError("cannot match PSF moments on this pixel grid")
    transform = np.linalg.inv(basis)
    xx, xy, yy = (transform @ cov @ transform.T).ravel()[[0, 1, 3]]
    u, v = np.sqrt([xx, yy])
    sizes = np.array([_sampled_sigma(u), _sampled_sigma(v)])
    kernel = _solve_kernel(sizes, u, v, xy/(u*v))
    iy, ix = np.nonzero(kernel)
    x, y = basis @ np.array([ix-kernel.shape[1]//2, iy-kernel.shape[0]//2])
    hx, hy = np.max(abs(x)), np.max(abs(y))
    if (2*int(hx)+1)*(2*int(hy)+1) > 2**22:
        raise ValueError("cannot represent the required PSF support on this pixel grid")
    out = np.zeros((2*hy+1, 2*hx+1))
    out[y+hy, x+hx] = kernel[iy, ix]
    return out


def _solve_kernel(widths, sx, sy, corr):
    """Discrete Gaussian matching the two variances and correlation.

    Tilt the separable pixel kernel by the three quadratic statistics.
    The log partition function has gradient E[statistics] - target and
    Hessian Cov[statistics]. Solve for the natural parameters with damped
    Newton steps. Check the moments explicitly even for subpixel widths.
    """
    from scipy.special import logsumexp

    hx, hy = np.maximum(3, (8.*widths+.5).astype(int))
    y, x = np.mgrid[-hy:hy+1, -hx:hx+1]
    u, v = x.ravel()/sx, y.ravel()/sy
    z = np.array([u*u-1., v*v-1., u*v-corr])
    p = np.array([-.5*(sx/widths[0])**2, -.5*(sy/widths[1])**2, 0.])
    for _ in range(50):
        logw = p @ z
        objective = logsumexp(logw)
        w = np.exp(logw-objective)
        grad = z @ w
        if np.max(np.abs(grad)) < 2.e-11:
            return w.reshape(x.shape)
        centered = z-grad[:, None]
        try:
            step = np.linalg.solve((centered*w) @ centered.T, grad)
        except np.linalg.LinAlgError:
            break
        for _ in range(50):
            trial = p-step
            if logsumexp(trial @ z) <= objective-1.e-4*(grad @ step)+1.e-15:
                p = trial
                break
            step *= .5
        else:
            break
    raise ValueError("cannot match PSF moments on this pixel grid")


def smoothing(j, sigma):
    """Return an angular smoothing operator and its y,x stencil half-widths."""
    from scipy.ndimage import gaussian_filter
    from scipy.signal import convolve

    if sigma == 0.:
        return (lambda a: a), (0, 0)
    transform = np.linalg.inv(j)
    xx, xy, yy = (transform @ transform.T).ravel()[[0, 1, 3]]
    corr = xy/np.sqrt(xx*yy)
    sx, sy = sigma*np.sqrt([xx, yy])
    widths = np.array([_sampled_sigma(sx), _sampled_sigma(sy)])
    if abs(corr) <= 1.e-12:
        def smooth(a):
            return gaussian_filter(a, widths[::-1], mode="constant", truncate=8.)
        return smooth, (8.*widths[::-1]+.5).astype(int)
    kernel = _tilted_kernel(widths, sx, sy, corr)
    return (lambda a: convolve(a, kernel, mode="same")), np.array(kernel.shape)//2


def weights(shape, x, y, j, radius, sigma):
    """Geometric and PSF-weighted coverage of a local sky circle."""
    if not 0. < radius < np.inf:
        raise ValueError("aperture radius must be finite and positive")
    transform = np.linalg.inv(j)
    area = np.pi*radius**2/abs(np.linalg.det(j))
    xx, xy, yy = (transform @ transform.T).ravel()[[0, 1, 3]]
    corr = xy/np.sqrt(xx*yy)
    aligned = abs(corr) <= 1.e-12
    circular = aligned and abs(xx-yy) <= 1.e-12*(xx+yy)
    ny, nx = shape

    def aperture(py=0, px=0):
        size = (ny+2*py, nx+2*px)
        if circular:
            return _aperture.circle(size, x+px, y+py, np.sqrt(area/np.pi))
        return _aperture.ellipse(size, x+px, y+py, radius*transform)

    w = aperture()
    geometric = float(np.clip(w.sum()/area, 0., 1.))
    if geometric == 0.:
        raise ValueError("position outside the cube")
    if sigma == 0.:
        return w, geometric, geometric
    smooth, (py, px) = smoothing(j, sigma)
    # Include missing parts of the aperture before cropping to the cube.
    if geometric < 1.-1.e-14:
        w = aperture(py, px)
    else:
        px = py = 0
    matched = smooth(w)
    if not aligned:
        # Remove roundoff outside the support after FFT convolution.
        matched[matched < 8*np.finfo(float).eps*matched.max()] = 0.
    w = matched[py:py+ny, px:px+nx]
    return w, geometric, float(np.clip(w.sum()/area, 0., 1.))

def projection(wcs, ref, shape, padding):
    """Map cube pixels to a reference grid, allowing different sky frames.

    Use a linear map only for undistorted WCS pairs that agree with it
    within one millionth of a pixel on a 5 by 5 grid across the search.
    """
    if not (getattr(wcs, "has_celestial", False) and getattr(ref, "has_celestial", False)):
        return lambda x, y: ref.all_world2pix(*wcs.all_pix2world(x, y, 0), 0)

    def exact(x, y):
        return ref.world_to_pixel(wcs.pixel_to_world(x, y))

    if wcs.has_distortion or ref.has_distortion:
        return exact
    ny, nx = shape
    px, py = padding
    x, y = np.meshgrid(np.linspace(-px, nx-1.+px, 5), np.linspace(-py, ny-1.+py, 5))
    a, b = exact(x, y)
    if not np.isfinite([a, b]).all():
        return exact
    design = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    coords = np.column_stack([a.ravel(), b.ravel()])
    linear, _, _, _ = np.linalg.lstsq(design, coords, rcond=None)
    if np.max(abs(design @ linear-coords)) > 1.e-6:
        return exact
    (a, b), (c, d), (u, v) = linear
    return lambda x, y: (a*x+c*y+u, b*x+d*y+v)

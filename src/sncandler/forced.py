"""Local signed photometry for a known set of profiles, including blends.

Use calibrated images and a unit-total template for each source. The linear
fit does not assign a host, alter a catalogue, or choose a stellar mass.
The errors condition on the supplied positions, profiles and noise model.
"""
from collections.abc import Mapping

import numpy as np


def _array(a):
    """Never recover the hidden value of a masked detector pixel."""
    return np.ma.asarray(a, dtype=float).filled(np.nan) if np.ma.isMaskedArray(a) else np.asarray(a, float)


def templates(shape, psf, sources, *, pad=2., psf_oversample=1, psf_has_pixel=True):
    """Unit-total point and Sérsic images on one pixel grid, in input order.

    shape is (height, width). A point source is (x, y). A resolved source is
    (x, y, re, n, q, theta), where re is the half-light semi-major axis in
    pixels, n the Sérsic index, q the minor/major axis ratio and theta the
    position angle from +x towards +y in radians. Pixel (0, 0) is the centre
    of the first pixel. Use a stamp containing the centres of all neighbours
    whose wings contribute, masking pixels as needed when calling solve.

    The supplied PSF must be centred, odd-sized and representative of a unit
    flux point source. It is normalized before rendering with morph.Band. If
    it already includes the detector pixel response keep psf_has_pixel=True.
    pad is the Fourier padding factor. Check convergence by increasing pad and
    stamp size for large sources and extended wings. A truncated PSF, colour
    gradient, or incorrect assumed morphology can bias the fitted fluxes.
    """
    from .morph import Band, _sampling_factor
    dims = tuple(shape)
    if len(dims) != 2 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1 for n in dims):
        raise ValueError("shape must be a positive integer height and width")
    if not (np.isscalar(pad) and np.isfinite(pad) and pad >= 2.):
        raise ValueError("pad must be a finite factor of at least two")
    psf_oversample = _sampling_factor(psf_oversample)
    if not isinstance(psf_has_pixel, (bool, np.bool_)):
        raise ValueError("psf_has_pixel must be boolean")
    models = []
    for source in sources:
        v = _array(source)
        if v.shape not in ((2,), (6,)) or not np.isfinite(v).all():
            raise ValueError("provide (x, y) or (x, y, re, n, q, theta) per source")
        x, y = v[:2]
        if not (-.5 <= x < dims[1] - .5 and -.5 <= y < dims[0] - .5):
            raise ValueError("a source centre is outside the requested stamp")
        if len(v) == 2:
            models.append((x, y, 0., 1., 1., 0.))
        elif v[2] <= 0. or not (.5 <= v[3] <= 8. and 0. < v[4] <= 1.):
            raise ValueError("need positive re, 0.5 <= n <= 8 and 0 < q <= 1")
        else:
            models.append(tuple(v))
    if not models:
        raise ValueError("need at least one source")
    p = _array(psf)
    if p.ndim != 2:
        raise ValueError("PSF must be two-dimensional")
    # Band adds the PSF halo separately on each axis, including for asymmetric wings.
    band = Band(np.zeros(dims), np.ones(dims), p, pad=pad,
                psf_oversample=psf_oversample, psf_has_pixel=psf_has_pixel)
    return np.stack([band.render(*source) for source in models])


def _sky(shape, sky):
    if sky is None:
        return np.empty((0, *shape))
    if sky == "constant":
        return np.ones((1, *shape))
    if sky == "plane":
        y, x = np.indices(shape, dtype=float)
        return np.stack((np.ones(shape), x - (shape[1] - 1) / 2., y - (shape[0] - 1) / 2.))
    raise ValueError("sky must be None, 'constant' or 'plane'")


def _noise_response(operator, good, kernel):
    """Response to a white noise field extending beyond the fitted stamp."""
    if kernel is None:
        return operator
    from scipy.signal import fftconvolve
    k = _array(kernel)
    if k.ndim != 2 or any(n % 2 == 0 for n in k.shape) or not np.isfinite(k).all() or not k.any():
        raise ValueError("noise_kernel must be a finite nonzero odd two-dimensional stamp")
    maps = np.zeros((len(operator), *good.shape))
    maps[:, good] = operator
    # A masked or out-of-frame pixel has zero fitting weight. The independent
    # noise that touched an adjacent measured pixel still contributes.
    mapped = fftconvolve(maps, k[None, ::-1, ::-1], mode="full", axes=(1, 2))
    return mapped.reshape(len(operator), -1)


def solve(image, ivar, templates, *, sky="constant", mask=None, noise_kernel=None, contrasts=None):
    """Fit all source amplitudes and a local sky simultaneously.

    image and inverse variance ivar are matched 2-D arrays. Nonfinite image
    pixels, nonpositive or nonfinite weights, and True pixels of a boolean
    mask are excluded. templates has shape (n_sources, height, width). Give
    the expected image at *unit total flux*, including the PSF. Templates
    are never renormalized after cropping or masking. sky is None, "constant"
    or "plane". The returned sky coefficients are the value at stamp centre
    followed by x and y slopes in image units per pixel if fitted.

    flux (signed), err and cov are in the input flux units and their square
    for cov. Check identifiable before using an individual flux. Coincident
    profiles can constrain total_flux and total_err without constraining
    their individual fluxes. Pass contrasts={"pair": [1, 1, 0]} to also get
    the sum of just two of three sources with its covariance included. The
    model is the joint prediction on the input grid. Values on excluded
    pixels are extrapolations. condition refers to the column-normalized
    design, inflation to each source's formal standard error divided by that
    in a fit with the same sky and no other sources.

    By default pixels are independent. For correlated noise pass a kernel K
    such that the noise times sqrt(ivar) is unit white noise convolved with
    K, e.g. morph.noise_kernel estimated on blank sky. This propagates
    covariance through the same diagonal-weight fit, without refitting or
    normalizing K. chi2 and inflation always use diagonal weights. No
    rescaling by reduced chi-square. These errors do not include uncertain
    positions, background structure, incorrect PSFs or missing sources.
    """
    return _fit(image, ivar, templates, sky, mask, noise_kernel, contrasts)[0]


def _fit(image, ivar, templates, sky, mask, noise_kernel, contrasts):
    f, v, t = map(_array, (image, ivar, templates))
    if f.ndim != 2 or f.shape != v.shape:
        raise ValueError("image and ivar must be matched 2-D arrays")
    if t.ndim != 3 or t.shape[1:] != f.shape or not len(t) or not np.isfinite(t).all():
        raise ValueError("give a nonempty finite stack of image-shaped templates")
    good = np.isfinite(f) & np.isfinite(v) & (v > 0.)
    if mask is not None:
        masked = np.ma.filled(mask, True) if np.ma.isMaskedArray(mask) else np.asarray(mask)
        if masked.shape != f.shape or masked.dtype.kind != "b":
            raise ValueError("mask must be an image-shaped boolean array")
        good &= ~masked

    n = len(t)
    background = _sky(f.shape, sky)
    profiles = np.concatenate((t, background))
    m, cols = int(good.sum()), len(profiles)
    if m <= cols:
        raise ValueError("need more measured pixels than fitted coefficients")
    sw = np.sqrt(v[good])
    data = f[good] * sw
    A = profiles[:, good].T * sw[:, None]
    # Scaling makes the rank test independent of the units and sky basis.
    norm = np.linalg.norm(A, axis=0)
    norm[norm == 0.] = 1.
    u, s, vh = np.linalg.svd(A / norm, full_matrices=False)
    tol = np.finfo(float).eps * max(m, cols)
    rank = int(np.sum(s > tol * s[0]))
    if not rank:
        raise ValueError("no measured support for any template")
    basis = vh[:rank].T / norm[:, None]
    op = (basis / s[:rank]) @ u[:, :rank].T
    coeff = op @ data
    resid = data - A @ coeff
    null = vh[rank:]
    valid = np.linalg.norm(null, axis=0) <= tol
    response = _noise_response(op, good, noise_kernel)
    cov = response[:n] @ response[:n].T
    cov[~valid[:n], :] = np.nan
    cov[:, ~valid[:n]] = np.nan
    # Project out the same sky columns in the isolated-source comparison.
    stars = A[:, :n]
    if len(background):
        b, sv, _ = np.linalg.svd(A[:, n:] / norm[n:], full_matrices=False)
        q = b[:, sv > tol * sv[0]]
        stars = stars - q @ (q.T @ stars)
    inflation = np.linalg.norm(stars, axis=0) * np.linalg.norm(op[:n], axis=1)
    inflation[~valid[:n]] = np.inf

    def combine(weights):
        z = _array(weights)
        if z.shape != (n,) or not np.isfinite(z).all() or not z.any():
            raise ValueError("each contrast needs a finite nonzero vector of source weights")
        scaled = z / norm[:n]
        if np.linalg.norm(null[:, :n] @ scaled) > tol * np.linalg.norm(scaled):
            return {"flux": np.nan, "err": np.nan}
        return {"flux": float(z @ coeff[:n]), "err": float(np.linalg.norm(z @ response[:n]))}

    if contrasts is not None and not isinstance(contrasts, Mapping):
        raise ValueError("contrasts must map names to source weight vectors")
    extra = {name: combine(weights) for name, weights in (contrasts or {}).items()}
    total = combine(np.ones(n))
    result = dict(flux=np.where(valid[:n], coeff[:n], np.nan), err=np.sqrt(cov.diagonal()), cov=cov,
                identifiable=valid[:n], inflation=inflation,
                total_flux=total["flux"], total_err=total["err"], contrasts=extra,
                sky=np.where(valid[n:], coeff[n:], np.nan), rank=rank, dof=m-rank,
                chi2=float(resid @ resid), condition=float(s[0]/s[-1]) if rank == cols else np.inf,
                model=np.einsum("i,iyx->yx", coeff, profiles))
    return result, A[:, :n], op[:n], response[:n]


def compare(image, ivar, before, after, contrasts, *, sky="constant", mask=None, noise_kernel=None):
    """Compare two fixed template sets on the *same* pixels, weights and sky basis.

    Give contrasts={name: (weights_before, weights_after)}. For example, use
    {"host": ([1, 0], [1, 0, 0]), "group": ([1, 1], [1, 1, 1])} if a second
    neighbour is included in the alternative fit. Source counts and order
    may change. Image, ivar, mask, sky and noise_kernel are as in solve.

    before and after in the result are the two solve outputs. Each entry in
    contrasts has delta (after minus before), err (conditional pixel noise of
    this difference), cov (between the two flux estimates), and identifiable.
    delta_cov gives the full covariance of differences in names order. Shared
    pixels can cancel most of the statistical noise. Unidentifiable contrasts
    have NaN estimates and covariance rows even when a group sum survives.

    per_before and per_after are the signed responses of this same difference
    to a unit of light in each source, assuming the before or after profiles,
    respectively. Dot either vector with the corresponding true fluxes for
    the expected change if those profiles are correct. These are conditional
    sensitivity checks. They cannot select the correct model, estimate the
    probability of an omitted source or account for fitting a profile to the
    same noisy image.
    """
    if not isinstance(contrasts, Mapping) or not contrasts:
        raise ValueError("give a nonempty mapping of contrast names to pairs of weights")
    left, right = {}, {}
    for name, pair in contrasts.items():
        try:
            a, b = pair
        except (TypeError, ValueError) as exc:
            raise ValueError("each contrast needs weights for both template sets") from exc
        left[name], right[name] = _array(a), _array(b)

    f, t, p, r = _fit(image, ivar, before, sky, mask, noise_kernel, left)
    g, u, q, s = _fit(image, ivar, after, sky, mask, noise_kernel, right)
    changes, responses = {}, []
    for name in left:
        v, w = left[name], right[name]
        x, y = f["contrasts"][name]["flux"], g["contrasts"][name]["flux"]
        if np.isfinite(x) and np.isfinite(y):
            d = w @ q - v @ p
            a, b = v @ r, w @ s
            noise = b - a
            changes[name] = dict(identifiable=True, delta=y-x, err=float(np.linalg.norm(noise)),
                                 cov=float(a @ b), per_before=d @ t, per_after=d @ u)
        else:
            noise = np.full(r.shape[1], np.nan)
            changes[name] = dict(identifiable=False, delta=np.nan, err=np.nan, cov=np.nan,
                                 per_before=np.full(v.size, np.nan), per_after=np.full(w.size, np.nan))
        responses.append(noise)
    z = np.stack(responses)
    return dict(before=f, after=g, contrasts=changes, names=tuple(left), delta_cov=z @ z.T)

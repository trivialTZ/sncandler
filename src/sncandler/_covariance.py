"""Validation of measurement covariances and scale-aware Gram matrix solves."""
import numpy as np

from ._arrays import floats


def check_covariance(cov, name="covariance", *, return_mask=False):
    """Check the final two axes and return the float array without repairing it.

    Test correlations so changing the units of one coordinate cannot hide
    a negative eigenvalue. An exactly known coordinate may have zero variance
    only if all of its covariances vanish. Exact linear constraints are valid.
    With return_mask=True return one validity flag per matrix and preserve the batch axes.
    """
    c = floats(cov)
    if c.ndim < 2 or not c.shape[-1] or c.shape[-1] != c.shape[-2]:
        raise ValueError(f"{name} must be square on the last two axes")

    def require(ok, message):
        if not return_mask and not np.all(ok):
            raise ValueError(f"{name} {message}")
        return ok

    axes = (-2, -1)
    good = require(np.isfinite(c).all(axis=axes), "contains nonfinite or masked entries")
    v = np.diagonal(c, axis1=-2, axis2=-1)
    good &= require((v >= 0).all(axis=-1), "has a negative variance")
    zero = v == 0
    coupled = (zero[..., :, None] | zero[..., None, :]) & (c != 0)
    good &= require(~coupled.any(axis=axes), "has a nonzero covariance with a zero-variance coordinate")
    sigma = np.sqrt(np.where(v > 0, v, 1.))
    with np.errstate(over="ignore", invalid="ignore"):
        r = c / sigma[..., :, None] / sigma[..., None, :]
    good &= require((np.abs(r) <= 1. + 1.e-10).all(axis=axes), "has a correlation outside [-1, 1]")
    if return_mask and not np.all(good):
        r = np.where(good[..., None, None], r, 0.)  # invalid matrices never reach the eigensolver
    rt = r.swapaxes(-1, -2)
    good &= require(np.isclose(r, rt, rtol=1.e-9, atol=1.e-11).all(axis=axes), "must be symmetric")
    e = np.linalg.eigvalsh(.5 * (r + rt))
    round_off = np.finfo(float).eps * r.shape[-1] * e[..., -1]          # of the eigenvalue solver: passes 1e-10 for a fully shared error of 5,000 rows
    good &= require(e[..., 0] >= -np.maximum(1.e-10, round_off), "must be positive semidefinite")
    return good if return_mask else c


def gram_scales(gram):
    """Column norms for each weighted design, with a safe divisor for empty columns."""
    d = np.diagonal(gram, axis1=-2, axis2=-1)
    return np.sqrt(np.where(d > 0., d, 1.))


def gram_inverse(gram, reference=None, *, rcond=1.e-10, return_rank=False):
    """Generalized inverse after normalizing columns, returned in the original units.

    For a residual Gram use the original Gram as reference. A column
    explained exactly by the latent bins must not amplify roundoff.
    """
    s = gram_scales(gram if reference is None else reference)
    a = gram / s[..., None, :] / s[..., :, None]
    e, u = np.linalg.eigh((a + a.swapaxes(-1, -2)) * .5)
    if (e < -1.e-8).any():
        raise ArithmeticError("Inconsistent Gram matrix")
    cutoff = rcond if reference is not None else rcond * e.max(axis=-1, keepdims=True, initial=0.)
    keep = e > cutoff
    inv = np.divide(1., e, out=np.zeros_like(e), where=keep)
    u = u / s[..., :, None]
    result = (u * inv[..., None, :]) @ u.swapaxes(-1, -2)
    if return_rank:
        return result, keep.sum(axis=-1)
    return result

"""SYNTHETIC covariance checks, including exact constraints and changes of units."""
import numpy as np
import pytest

from sncandler._covariance import check_covariance, gram_inverse


def test_duplicate_or_empty_controls_preserve_the_fitted_subspace():
    x = np.arange(4.)
    design = np.c_[np.ones(4), x, x, np.zeros(4)]
    basis = design[:, :2]
    expected = basis @ np.linalg.pinv(basis)
    for unit in ([1., 1., 1., 1.], [1.e-9, 1.e9, 1., 1.]):
        f = design * unit
        inv, rank = gram_inverse(f.T @ f, return_rank=True)
        assert rank == 2
        np.testing.assert_allclose(f @ inv @ f.T, expected, atol=1.e-12)


def test_accepts_singular_batches_without_modifying_them():
    x = np.array([1.e-12, -3.e7, 0., .1])
    v = np.stack([np.outer(x, x), np.zeros((4, 4))])
    ref = v.copy()
    v.flags.writeable = False
    np.testing.assert_array_equal(check_covariance(v), ref)
    np.testing.assert_array_equal(check_covariance(v[0]), ref[0])


@pytest.mark.parametrize("bad", [
    [[1., .2], [.5, 1.]], [[0., 1.e-20], [1.e-20, 1.]], [[-1.e-20]], [[np.inf]],
    [[1., .9, .9], [.9, 1., -.9], [.9, -.9, 1.]], [[1., 2., 3.]], [1., 2.],
    np.ma.array(np.eye(2), mask=[[0, 1], [0, 0]]),
])
def test_rejects_invalid_covariance(bad):
    with pytest.raises(ValueError, match="noise"):
        check_covariance(bad, "noise")


def test_scale_does_not_hide_bad_correlations():
    x = np.array([1.e-12, 3.e7, .1])
    units = np.outer(x, x)
    invalid = units * np.array([[1., .7, .7], [.7, 1., -.7], [.7, -.7, 1.]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        check_covariance(np.stack([units, invalid]))


def test_mask_is_per_matrix_and_does_not_repair_input():
    batch = np.broadcast_to(np.eye(3), (2, 3, 3, 3)).copy()
    batch[0, 1, 2, 2] = np.nan
    batch[1, 1, 1, 2] = .3
    batch[1, 2, 0, 0] = -.001
    result = check_covariance(batch, return_mask=True)
    np.testing.assert_array_equal(result, [[True, False, True], [True, False, False]])
    assert np.isnan(batch[0, 1, 2, 2])
    assert not check_covariance(batch[0, 1], return_mask=True)

"""TensorTrain container: validation, dense reconstruction, the entry cap."""

import numpy as np
import pytest

from src.tn.core import (MAX_DENSE_TT_ENTRIES, TensorTrain, keep_rank,
                         robust_svd)


def product_train(vectors):
    """A rank-1 train, one (1, d, 1) site per vector."""
    return TensorTrain([v.reshape(1, -1, 1) for v in vectors])


def test_shapes_are_reported():
    tt = product_train([np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])])
    assert tt.n_sites == 2
    assert tt.phys_dims == (2, 3)
    assert tt.bond_dims() == [1]
    assert tt.num_parameters() == 5


def test_rank_one_train_reconstructs_the_outer_product():
    a, b = np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])
    np.testing.assert_allclose(product_train([a, b]).to_dense(), np.outer(a, b))


def test_bond_mismatch_is_rejected_at_construction():
    with pytest.raises(ValueError, match="bond mismatch"):
        TensorTrain([np.zeros((1, 2, 3)), np.zeros((4, 2, 1))])


def test_open_ends_must_be_dimension_one():
    with pytest.raises(ValueError, match="bond dimension 1"):
        TensorTrain([np.zeros((2, 2, 3)), np.zeros((3, 2, 1))])


def test_sites_must_be_three_dimensional():
    with pytest.raises(ValueError, match="must be 3-D"):
        TensorTrain([np.zeros((1, 2)), np.zeros((2, 2, 1))])


def test_copy_is_independent():
    tt = product_train([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
    other = tt.copy()
    other.sites[0][0, 0, 0] = 99.0
    assert tt.sites[0][0, 0, 0] == 1.0


def test_to_dense_refuses_to_exceed_the_cap():
    # 40 sites of physical dimension 2 is 2**40 entries, far above the cap.
    tt = product_train([np.array([1.0, 1.0])] * 40)
    with pytest.raises(ValueError, match=str(MAX_DENSE_TT_ENTRIES)):
        tt.to_dense()


def test_keep_rank_honours_chi_and_eps():
    s = np.array([4.0, 2.0, 1e-9])
    assert keep_rank(s) == 3
    assert keep_rank(s, chi=2) == 2
    assert keep_rank(s, eps=1e-6) == 2
    assert keep_rank(s, chi=10) == 3


def test_keep_rank_never_empties_a_bond():
    """The floor bites only where chi or eps would otherwise keep nothing.

    With neither argument the documented behaviour is "keep everything", so an
    all-zero spectrum keeps all of its values; the floor is what stops a harsh
    eps or a chi of zero from disconnecting the train.
    """
    assert keep_rank(np.array([4.0, 2.0]), eps=10.0) == 1
    assert keep_rank(np.array([4.0, 2.0]), chi=0) == 1
    assert keep_rank(np.array([0.0, 0.0])) == 2      # no cap means keep all


# --------------------------------------------------------------------------
# robust_svd: gesdd, falling back to gesvd when it does not converge.
# --------------------------------------------------------------------------

# A (100, 100) bond matrix from batched_round on MNIST (K=500, D=196,
# snake, chi=50): finite, max entry 4.7, but only 46 singular values above
# 1e-12 s[0]. Apple Accelerate's gesdd raises "SVD did not converge" on it.
NONCONVERGENT = "tests/tn/gesdd_nonconvergent.npy"


def test_robust_svd_factorises_the_matrix_gesdd_rejects():
    a = np.load(NONCONVERGENT)
    u, s, vt = robust_svd(a)
    np.testing.assert_allclose((u * s) @ vt, a, atol=1e-12)
    np.testing.assert_allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-10)
    assert np.all(np.diff(s) <= 0)


def test_robust_svd_falls_back_when_gesdd_fails(monkeypatch):
    """Forced, so the fallback is exercised whatever LAPACK is installed."""
    def refuse(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    a = np.random.default_rng(0).normal(size=(7, 5))
    expected = np.linalg.svd(a, full_matrices=False)[1]
    monkeypatch.setattr(np.linalg, "svd", refuse)
    u, s, vt = robust_svd(a)
    np.testing.assert_allclose(s, expected, rtol=1e-12)
    np.testing.assert_allclose((u * s) @ vt, a, atol=1e-12)
    assert u.shape == (7, 5) and vt.shape == (5, 5)


def test_robust_svd_is_numpys_svd_when_that_converges():
    a = np.random.default_rng(1).normal(size=(6, 9))
    for got, want in zip(robust_svd(a), np.linalg.svd(a, full_matrices=False)):
        np.testing.assert_array_equal(got, want)

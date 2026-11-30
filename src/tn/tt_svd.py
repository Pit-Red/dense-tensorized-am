"""Build the dense interaction tensor and decompose it by TT-SVD.

For F(a) = a^n [Krotov & Hopfield 2016] the order-n coupling tensor is

    T_{i_1...i_n} = sum_{mu=1..K} xi_{i_1}^mu ... xi_{i_n}^mu,

diagonal included; at n = 2 it is the Hopfield matrix [Hopfield 1982].
TT-SVD [Oseledets 2011] is one left-to-right sweep of SVDs; without
truncation it reports the exact Schmidt values at every bond
[Schollwöck 2011, section 4.1]. It allocates N^n entries, so it is a
small-size reference (capped by MAX_DENSE_TT_ENTRIES); the scalable
construction is src.tn.delta_mps.interaction_train.
"""

import string

import numpy as np

from src.tn.core import (MAX_DENSE_TT_ENTRIES, TensorTrain, keep_rank,
                         robust_svd)


def dense_interaction_tensor(patterns, order):
    """The dense order-n interaction tensor T, shape (N,) * order.

    Args:
        patterns: (K, N) array of +-1 spins.
        order: the interaction order n, at least 2.

    Returns:
        A float64 array of shape (N,) * order.

    Raises:
        ValueError: if patterns is not 2-D, order < 2 or too large, or
            N**order exceeds MAX_DENSE_TT_ENTRIES.
    """
    patterns = np.asarray(patterns, dtype=float)
    if patterns.ndim != 2:
        raise ValueError(f"patterns must be 2-D (K, N), got shape {patterns.shape}")
    order = int(order)
    if order < 2:
        raise ValueError(f"order must be >= 2 to have a bond, got {order}")
    if order > len(string.ascii_lowercase):
        raise ValueError(f"order must be <= {len(string.ascii_lowercase)}, got {order}")
    n_neurons = patterns.shape[1]
    n_entries = n_neurons ** order
    if n_entries > MAX_DENSE_TT_ENTRIES:
        raise ValueError(
            f"refusing to build a dense tensor with {n_entries} entries "
            f"(N={n_neurons}, order={order}); the cap is {MAX_DENSE_TT_ENTRIES}"
        )
    legs = string.ascii_lowercase[:order]
    subscripts = ",".join(f"Z{leg}" for leg in legs) + "->" + legs
    return np.einsum(subscripts, *([patterns] * order))


def tt_svd(tensor, chi=None, eps=None):
    """Decompose a dense tensor into a tensor train [Oseledets 2011].

    Args:
        tensor: a dense array of at least 2 modes.
        chi: keep at most this many singular values per bond, or None.
        eps: keep only singular values above eps * s[0] per bond, or None.

    Returns:
        (train, schmidt): the TensorTrain and the n-1 arrays of retained
        singular values, bond 1 first (exact without truncation).

    Raises:
        ValueError: if the tensor has fewer than 2 modes.
    """
    tensor = np.asarray(tensor, dtype=float)
    dims = tensor.shape
    n = len(dims)
    if n < 2:
        raise ValueError(f"a tensor train needs at least 2 modes, got {n}")

    sites, schmidt = [], []
    rest = tensor.reshape(dims[0], -1)
    left = 1
    for k in range(n - 1):
        u, s, vt = robust_svd(rest)
        keep = keep_rank(s, chi, eps)
        u, s, vt = u[:, :keep], s[:keep], vt[:keep]
        schmidt.append(s.copy())
        sites.append(u.reshape(left, dims[k], keep))
        rest = s[:, None] * vt
        left = keep
        if k + 1 < n - 1:
            rest = rest.reshape(keep * dims[k + 1], -1)
    sites.append(rest.reshape(left, dims[n - 1], 1))
    return TensorTrain(sites), schmidt

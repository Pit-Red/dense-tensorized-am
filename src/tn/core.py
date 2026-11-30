"""Tensor-train container shared by every tensorized representation.

A tensor train [Oseledets 2011] / MPS [Fannes et al. 1992; Östlund &
Rommer 1995] stores an order-n tensor as a chain of site tensors of shape
(D_{k-1}, d_k, D_k), D_0 = D_n = 1 [Schollwöck 2011, section 4.1]. Bond k
joins sites k and k+1; per-bond lists are indexed from 0 for bond 1.
MAX_DENSE_TT_ENTRIES caps dense reconstructions.
"""

import numpy as np

MAX_DENSE_TT_ENTRIES = 10 ** 7


def keep_rank(s, chi=None, eps=None):
    """How many singular values to keep.

    Args:
        s: singular values, descending.
        chi: cap on the number kept, or None.
        eps: keep only values above eps * s[0], or None.

    Returns:
        An int in [1, len(s)]; at least one value is always kept.
    """
    s = np.asarray(s, dtype=float)
    keep = int(s.size)
    if eps is not None and s.size and s[0] > 0:
        keep = int(np.count_nonzero(s > eps * s[0]))
    if chi is not None:
        keep = min(keep, int(chi))
    return max(keep, 1)


def robust_svd(a):
    """The thin SVD (u, s, vt), falling back to LAPACK gesvd if gesdd fails.

    gesdd can fail to converge on valid matrices with many tiny singular
    values (e.g. MNIST trains near blank borders).

    Args:
        a: a 2-D array.

    Returns:
        (u, s, vt) with full_matrices=False; s descending.
    """
    try:
        return np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg

        return scipy.linalg.svd(a, full_matrices=False, lapack_driver="gesvd")


class TensorTrain:
    """A chain of site tensors, each (left bond, physical, right bond)."""

    def __init__(self, sites):
        """Validate and store the chain.

        Args:
            sites: 3-D arrays of shape (D_{k-1}, d_k, D_k), D_0 = D_n = 1.

        Raises:
            ValueError: if the chain is empty, a site is not 3-D, an end bond
                is not 1, or consecutive bonds disagree.
        """
        sites = [np.asarray(a, dtype=float) for a in sites]
        if not sites:
            raise ValueError("a tensor train needs at least one site")
        for k, a in enumerate(sites):
            if a.ndim != 3:
                raise ValueError(
                    f"site {k} must be 3-D (left, physical, right), got shape {a.shape}"
                )
        if sites[0].shape[0] != 1 or sites[-1].shape[2] != 1:
            raise ValueError(
                "the open ends must have bond dimension 1, got "
                f"{sites[0].shape[0]} on the left and {sites[-1].shape[2]} on the right"
            )
        for k in range(len(sites) - 1):
            if sites[k].shape[2] != sites[k + 1].shape[0]:
                raise ValueError(
                    f"bond mismatch between sites {k} and {k + 1}: "
                    f"{sites[k].shape[2]} != {sites[k + 1].shape[0]}"
                )
        self.sites = sites

    @property
    def n_sites(self):
        """The number of sites (the interaction order n, for variant B)."""
        return len(self.sites)

    @property
    def phys_dims(self):
        """The physical dimension of each site, as a tuple."""
        return tuple(a.shape[1] for a in self.sites)

    def bond_dims(self):
        """The bond dimensions, as a list of n-1 ints, bond 1 first."""
        return [a.shape[2] for a in self.sites[:-1]]

    def num_parameters(self):
        """Total number of stored floats."""
        return int(sum(a.size for a in self.sites))

    def to_dense(self):
        """Contract the whole chain into the dense tensor it represents.

        Raises:
            ValueError: if the result would exceed MAX_DENSE_TT_ENTRIES.
        """
        n_entries = 1
        for d in self.phys_dims:
            n_entries *= int(d)
        if n_entries > MAX_DENSE_TT_ENTRIES:
            raise ValueError(
                f"refusing to build a dense tensor with {n_entries} entries; "
                f"the cap is {MAX_DENSE_TT_ENTRIES}"
            )
        out = self.sites[0]
        for a in self.sites[1:]:
            out = np.tensordot(out, a, axes=([-1], [0]))
        return out.reshape(self.phys_dims)

    def copy(self):
        """A deep copy: the site arrays are copied, not shared."""
        return TensorTrain([a.copy() for a in self.sites])

    def __repr__(self):
        return (f"TensorTrain(n_sites={self.n_sites}, "
                f"phys_dims={self.phys_dims}, bond_dims={self.bond_dims()})")

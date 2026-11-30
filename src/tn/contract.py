"""Contract a tensor train against a state: energy, gradient and field.

Collapsing each physical leg with the state, M^[k] = sum_i A^[k]_{:,i,:} x_i,
turns the contraction into a chain of matrix products, O(n N chi^2). For
the interaction tensor [Krotov & Hopfield 2016] it equals
sum_mu (xi^mu . x)^n = -E(x).

The gradient -dE/dx_j sums, over the open slot k, the contraction with
cached left and right environments [White 1992; Schollwöck 2011, section
6]; after truncation the slots are no longer symmetric, so all n terms
are kept. loo_field builds the environments from x with component j set
to zero, giving the leave-one-out field [Hopfield 1982; Krotov & Hopfield
2016], which equals DenseAM's field for the exact T.
"""

import numpy as np


def _check_state(tt, x):
    """Validate x against the train's shared physical dimension."""
    dims = set(tt.phys_dims)
    if len(dims) != 1:
        raise ValueError(
            "every site must have the same physical dimension to share one "
            f"state vector, got {tt.phys_dims}"
        )
    x = np.asarray(x, dtype=float)
    (d,) = dims
    if x.shape != (d,):
        raise ValueError(f"state must have shape ({d},), got {x.shape}")
    return x


def site_matrices(tt, x):
    """Each site collapsed with the state: (D_{k-1}, D_k) matrices."""
    x = _check_state(tt, x)
    return [np.tensordot(a, x, axes=([1], [0])) for a in tt.sites]


def contract_state(tt, x):
    """The full contraction of the train with x on every physical leg.

    For the interaction train this is sum_mu (xi^mu . x)^n, so the energy is
    its negation.
    """
    matrices = site_matrices(tt, x)
    out = matrices[0]
    for matrix in matrices[1:]:
        out = out @ matrix
    return float(out.reshape(()))


def environments(tt, x):
    """Left and right environments for every site.

    Returns:
        (lefts, rights) -- lefts[k] is (1, D_{k-1}), the chain to the left of
        site k contracted with x; rights[k] is (D_k, 1), the chain to its
        right. The end environments are 1x1 identities.
    """
    matrices = site_matrices(tt, x)
    n = len(matrices)
    lefts = [np.ones((1, 1))]
    for k in range(n - 1):
        lefts.append(lefts[k] @ matrices[k])
    rights = [None] * n
    rights[n - 1] = np.ones((1, 1))
    for k in range(n - 2, -1, -1):
        rights[k] = matrices[k + 1] @ rights[k + 1]
    return lefts, rights


def open_leg_sum(tt, lefts, rights):
    """sum_k L^{(k-1)} A^[k]_{:, j, :} R^{(k+1)}, as a (d,) array over j.

    With environments built from x this is -dE/dx; with environments built from
    x with component j zeroed, its j-th entry is the leave-one-out field at j.
    """
    total = np.zeros(tt.phys_dims[0])
    for k, site in enumerate(tt.sites):
        total += np.einsum("ap,pjq,qb->j", lefts[k], site, rights[k])
    return total


def loo_field(tt, x):
    """The leave-one-out field at every neuron, as a (d,) array.

    For each j the environments are rebuilt from x with component j set to
    zero, which is what removes neuron j's own contribution from every slot.
    """
    x = _check_state(tt, x)
    n_phys = tt.phys_dims[0]
    field = np.empty(n_phys)
    for j in range(n_phys):
        held_out = x.copy()
        held_out[j] = 0.0
        lefts, rights = environments(tt, held_out)
        field[j] = open_leg_sum(tt, lefts, rights)[j]
    return field

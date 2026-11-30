"""Contract a neuron-indexed MPS against a state, in the log domain.

Terms reach exp(beta D), so every contraction rescales the running bond
vector at each site and accumulates the log of the factor removed. Psi
is returned as (sign, log|Psi|): a truncated train can be negative.

The local feature map is one-hot, phi(sigma_i) = ((1 + sigma_i) / 2,
(1 - sigma_i) / 2), so contracting a leg with phi selects one slice.

scaled_environments caches the chain left and right of every site
[White 1992; Schollwöck 2011, section 6]; local_log_values then gives
log Psi with each site pinned to each spin at O(chi^2) per site, the
primitive behind the energy, the field and the local updates.
"""

import numpy as np


def feature_map(sigma):
    """The one-hot local feature map, shape (..., D, 2).

    Args:
        sigma: (D,) or (B, D) array of +-1 spins.

    Returns:
        A float64 array: (1, 0) at sigma_i = +1, (0, 1) at sigma_i = -1.
    """
    sigma = np.asarray(sigma, dtype=float)
    return np.stack([(1.0 + sigma) / 2.0, (1.0 - sigma) / 2.0], axis=-1)


def rescale(vector):
    """Divide out the largest magnitude, returning (unit vector, its log).

    Returns (vector, -inf) when the vector is exactly zero, which propagates
    through every accumulated log as the correct "this contraction vanished".
    """
    scale = float(np.max(np.abs(vector)))
    if scale == 0.0:
        return vector, -np.inf
    return vector / scale, float(np.log(scale))


def collapse_site(site, phi_site):
    """One site contracted with the feature map: a (left, right) matrix."""
    return np.tensordot(site, phi_site, axes=([1], [0]))


def log_contract(tt, phi):
    """The full contraction of the train against phi.

    Args:
        tt: a TensorTrain of physical dimension 2.
        phi: (D, 2) feature map of one state.

    Returns:
        (sign, log_abs); (0.0, -inf) for a vanishing contraction.

    Raises:
        ValueError: if phi's shape does not match the train.
    """
    phi = _check_phi(tt, phi)
    vector = np.ones((1, 1))
    log_abs = 0.0
    for site, phi_site in zip(tt.sites, phi):
        vector, scale = rescale(vector @ collapse_site(site, phi_site))
        if scale == -np.inf:
            return 0.0, -np.inf
        log_abs += scale
    value = float(vector.reshape(()))
    return float(np.sign(value)), log_abs + float(np.log(abs(value)))


def scaled_environments(tt, phi):
    """Rescaled left and right environments for every site.

    Args:
        tt: a TensorTrain.
        phi: (D, 2) feature map of one state.

    Returns:
        (lefts, rights, log_left, log_right): lefts[k] is the (1, D_{k-1})
        chain left of site k, rescaled to unit maximum, with log_left[k] the
        log removed; rights[k] likewise to the right. Site k's own leg is
        open in both.
    """
    phi = _check_phi(tt, phi)
    n_sites = tt.n_sites
    lefts = [np.ones((1, 1))]
    log_left = [0.0]
    for k in range(n_sites - 1):
        vector, scale = rescale(lefts[k] @ collapse_site(tt.sites[k], phi[k]))
        lefts.append(vector)
        log_left.append(log_left[k] + scale)

    rights = [None] * n_sites
    log_right = [0.0] * n_sites
    rights[n_sites - 1] = np.ones((1, 1))
    for k in range(n_sites - 2, -1, -1):
        vector, scale = rescale(
            collapse_site(tt.sites[k + 1], phi[k + 1]) @ rights[k + 1])
        rights[k] = vector
        log_right[k] = log_right[k + 1] + scale
    return lefts, rights, log_left, log_right


def open_site_values(tt, lefts, rights, site):
    """L A^[site] R with site's physical leg open, as a (2,) array.

    O(chi^2): the contraction of everything but one site is already cached.
    """
    return np.einsum("ap,psq,qb->s", lefts[site], tt.sites[site], rights[site])


def local_log_values(tt, phi):
    """log Psi with each site pinned to each spin, from one environment pass.

    Args:
        tt: a TensorTrain of physical dimension 2.
        phi: (D, 2) feature map of the state; site k's own entry is ignored.

    Returns:
        (signs, log_abs), both (D, 2): entry [k, s] is Psi with site k set
        to spin(s), on the train's scale (add log_scale). A vanishing value
        gives sign 0 and -inf.
    """
    lefts, rights, log_left, log_right = scaled_environments(tt, phi)
    n_sites = tt.n_sites
    signs = np.zeros((n_sites, 2))
    log_abs = np.full((n_sites, 2), -np.inf)
    for k in range(n_sites):
        block = open_site_values(tt, lefts, rights, k)
        base = log_left[k] + log_right[k]
        for s in (0, 1):
            value = float(block[s])
            if value != 0.0 and np.isfinite(base):
                signs[k, s] = np.sign(value)
                log_abs[k, s] = base + np.log(abs(value))
    return signs, log_abs


def _check_phi(tt, phi):
    """Validate the feature map against the train."""
    if set(tt.phys_dims) != {2}:
        raise ValueError(
            "a neuron-indexed MPS has physical dimension 2 at every site, got "
            f"{tt.phys_dims}")
    phi = np.asarray(phi, dtype=float)
    if phi.shape != (tt.n_sites, 2):
        raise ValueError(
            f"feature map must have shape ({tt.n_sites}, 2), got {phi.shape}")
    return phi

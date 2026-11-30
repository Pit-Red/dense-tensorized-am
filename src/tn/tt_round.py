"""Bring a tensor train to canonical form and read its Schmidt values.

A local SVD gives the true Schmidt values only when the rest of the chain
is orthonormal [Schollwöck 2011, section 4.4], so rounding is two sweeps:

  (a) left -> right, QR, no truncation: sites 1..n-1 left-orthonormal.
  (b) right -> left, SVD with optional truncation: when the sweep reaches
      site k, S is the exact spectrum at the bond between sites k-1 and k
      (stored at list index k-1).

Truncating one bond perturbs the next bond's spectrum, so the exact
spectrum comes from an untruncated round. Keeping the largest singular
values is the standard MPS compression [Schollwöck 2011, section 4.5];
the entropy of the retained spectrum is the diagnostic [Vidal 2003;
Eisert et al. 2010].
"""

import warnings

import numpy as np

from src.tn.core import TensorTrain, keep_rank, robust_svd


def tt_round(tt, chi=None, eps=None):
    """Canonicalise a train and report its Schmidt spectrum at every bond.

    The input is not modified.

    Args:
        tt: a TensorTrain of at least 2 sites.
        chi: keep at most this many singular values per bond, or None.
        eps: keep only singular values above eps * s[0] per bond, or None.

    Returns:
        (train, schmidt): a right-canonical TensorTrain, and the n-1 arrays
        of retained singular values, bond 1 first (exact without
        truncation).

    Raises:
        ValueError: if the train has fewer than 2 sites.
    """
    sites = [a.copy() for a in tt.sites]
    n = len(sites)
    if n < 2:
        raise ValueError(f"rounding needs at least 2 sites, got {n}")

    # (a) left -> right, QR only: sites 0..n-2 become left-orthonormal.
    sites = _left_orthonormalise(sites)

    # (b) right -> left, SVD with truncation: site k's SVD is bond k-1.
    schmidt = [None] * (n - 1)
    for k in range(n - 1, 0, -1):
        left, d, right = sites[k].shape
        u, s, vt = robust_svd(sites[k].reshape(left, d * right))
        keep = keep_rank(s, chi, eps)
        u, s, vt = u[:, :keep], s[:keep], vt[:keep]
        schmidt[k - 1] = s.copy()
        sites[k] = vt.reshape(keep, d, right)
        sites[k - 1] = np.tensordot(sites[k - 1], u * s, axes=([2], [0]))

    return TensorTrain(sites), schmidt


def _left_orthonormalise(sites):
    """Sweep (a): QR left to right, leaving sites 0..n-2 left-orthonormal.

    Afterwards the whole norm sits on the last site.
    """
    for k in range(len(sites) - 1):
        left, d, right = sites[k].shape
        q, r = np.linalg.qr(sites[k].reshape(left * d, right))
        sites[k] = q.reshape(left, d, q.shape[1])
        sites[k + 1] = np.tensordot(r, sites[k + 1], axes=([1], [0]))
    return sites


def keep_by_discarded_weight(s, eps, chi_max):
    """The smallest rank whose discarded weight sum_{j>=chi} s_j^2 is <= eps.

    Args:
        s: singular values, descending.
        eps: the per-bond budget on discarded squared weight.
        chi_max: cap on the rank.

    Returns:
        (chi, discarded): the rank kept, in [1, chi_max], and the weight
        discarded (above eps when chi_max binds).
    """
    squared = np.asarray(s, dtype=float) ** 2
    # tail[j] is the weight discarded by keeping j values.
    tail = np.concatenate([np.cumsum(squared[::-1])[::-1], [0.0]])
    within = np.flatnonzero(tail <= eps)
    chi = int(within[0]) if within.size else len(squared)
    chi = max(1, min(chi, int(chi_max), len(squared)))
    return chi, float(tail[chi])


def compress_adaptive(tt, delta=1e-8, chi_max=None, normalize=True):
    """Compress to a target error rather than to a fixed bond dimension.

    The budget eps = delta^2 ||psi||^2 / (N - 1) is split evenly over the
    bonds and each keeps the smallest rank that fits, so delta bounds the
    relative error in norm [Oseledets 2011].

    Args:
        tt: a TensorTrain of at least 2 sites.
        delta: target total error in norm, relative to ||psi||.
        chi_max: cap per bond, or None.
        normalize: rescale the result to the input's norm (not to 1: the
            scale of these trains sets the energy scale).

    Returns:
        (train, discarded, chis): the compressed TensorTrain, and the weight
        discarded and the rank kept at each bond, bond 1 first.

    Raises:
        ValueError: if the train has fewer than 2 sites, or delta < 0.

    Warns:
        UserWarning: naming each bond where chi_max limited the rank.
    """
    if delta < 0:
        raise ValueError(f"delta must be >= 0, got {delta}")
    sites = [a.copy() for a in tt.sites]
    n = len(sites)
    if n < 2:
        raise ValueError(f"compression needs at least 2 sites, got {n}")
    if chi_max is None:
        chi_max = max(max(a.shape[0], a.shape[2]) for a in sites)

    sites = _left_orthonormalise(sites)
    # Every site but the last is now an isometry, so the norm is the last one.
    norm_sq = float((sites[-1] ** 2).sum())
    eps = delta ** 2 * norm_sq / (n - 1)

    discarded = [0.0] * (n - 1)
    chis = [0] * (n - 1)
    limited = []
    for k in range(n - 1, 0, -1):
        left, d, right = sites[k].shape
        u, s, vt = robust_svd(sites[k].reshape(left, d * right))
        chi, dropped = keep_by_discarded_weight(s, eps, chi_max)
        if dropped > eps + 1e-15:
            limited.append(k - 1)
        discarded[k - 1], chis[k - 1] = dropped, chi
        u, s, vt = u[:, :chi], s[:chi], vt[:chi]
        sites[k] = vt.reshape(chi, d, right)
        sites[k - 1] = np.tensordot(sites[k - 1], u * s, axes=([2], [0]))

    if normalize:
        kept_sq = float((sites[0] ** 2).sum())
        if kept_sq > 0:
            sites[0] = sites[0] * np.sqrt(norm_sq / kept_sq)

    if limited:
        warnings.warn(
            f"chi_max={chi_max} limited the rank at bond(s) "
            f"{sorted(limited)} (0-based), so the discarded weight there "
            f"exceeds the per-bond budget {eps:.3e}; the delta={delta} error "
            f"target was not met",
            UserWarning, stacklevel=2,
        )
    return TensorTrain(sites), discarded, chis


def to_mixed_canonical(tt, centre):
    """Mixed canonical form with the orthogonality centre on `centre`.

    Sites before it are left-orthonormal, sites after right-orthonormal
    [Schollwöck 2011, section 4.4]. The input is not modified.

    Args:
        tt: a TensorTrain.
        centre: the site index of the centre.

    Returns:
        A TensorTrain representing the same tensor.

    Raises:
        ValueError: if centre is not a valid site index.
    """
    sites = [a.copy() for a in tt.sites]
    n = len(sites)
    if not 0 <= centre < n:
        raise ValueError(f"centre must be in [0, {n - 1}], got {centre}")

    for k in range(centre):
        left, d, right = sites[k].shape
        q, r = np.linalg.qr(sites[k].reshape(left * d, right))
        sites[k] = q.reshape(left, d, q.shape[1])
        sites[k + 1] = np.tensordot(r, sites[k + 1], axes=([1], [0]))

    for k in range(n - 1, centre, -1):
        left, d, right = sites[k].shape
        # An LQ factorisation, as the QR of the transpose: M = (R^T)(Q^T) with
        # Q^T carrying orthonormal ROWS, which is right-orthonormality.
        q, r = np.linalg.qr(sites[k].reshape(left, d * right).T)
        sites[k] = q.T.reshape(q.shape[1], d, right)
        sites[k - 1] = np.tensordot(sites[k - 1], r.T, axes=([2], [0]))

    return TensorTrain(sites)


def site_reduced_density(tt, site):
    """The reduced density matrix of one site against the rest of the chain.

    rho_{i i'} = sum_{a, b} A[a, i, b] A[a, i', b], in mixed canonical form
    with the centre on `site`.

    Args:
        tt: a TensorTrain.
        site: which site.

    Returns:
        A (d, d) symmetric positive-semidefinite matrix of unit trace
        (unnormalised only for a zero train).
    """
    centre = to_mixed_canonical(tt, site).sites[site]
    rho = np.einsum("aib,ajb->ij", centre, centre)
    trace = float(np.trace(rho))
    return rho / trace if trace > 0 else rho

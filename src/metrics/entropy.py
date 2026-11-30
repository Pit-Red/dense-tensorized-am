"""Entanglement entropy of a tensor network.

For a cut with Schmidt coefficients s_a,

    S = - sum_a p_a log p_a,     p_a = s_a^2 / sum_b s_b^2,

with the natural logarithm [Vidal 2003; Schollwöck 2011, section 4.1].
Here the network is the energy landscape, so S at a bond measures how
strongly one group of neurons is coupled to the rest [Eisert et al. 2010;
Strashko & Stoudenmire 2022].

quimb 1.15.0's mps.entropy() returns bits, so it is converted to nats
below; site entropies use mps.partial_trace_to_dense_canonical.
"""

import numpy as np


def entropy_from_schmidt(s, eps=1e-12):
    """Entanglement entropy from Schmidt coefficients (natural log).

    Args:
        s: singular values at a bond, not necessarily normalised.
        eps: probabilities below this are dropped (p log p -> 0).

    Returns:
        The entropy as a float, >= 0.
    """
    s = np.asarray(s, dtype=float)
    total = float(np.sum(s ** 2))
    if total <= 0:
        return 0.0
    p = s ** 2 / total
    p = p[p > eps]
    return float(-np.sum(p * np.log(p)))


def bipartite_entropy_profile(mps):
    """Entanglement entropy (nats) at every bond of a quimb MatrixProductState.

    Args:
        mps: a quimb MatrixProductState with L sites.

    Returns:
        A list of L-1 floats, the entropy of the cut after each site.
    """
    return [float(mps.entropy(i)) * np.log(2) for i in range(1, mps.L)]


def site_entropy_profile(mps):
    """Single-site entanglement entropy (nats) at every site.

    Moves the MPS's orthogonality centre in place; the state is unchanged.

    Args:
        mps: a quimb MatrixProductState with L sites.

    Returns:
        A list of L floats.
    """
    profile = []
    for i in range(mps.L):
        rho = np.asarray(mps.partial_trace_to_dense_canonical(i))
        evals = np.linalg.eigvalsh(rho)
        evals = np.clip(evals, 0.0, None)
        profile.append(entropy_from_schmidt(np.sqrt(evals)))
    return profile


def gram_spectrum(patterns, project_dc=False):
    """Eigenvalues of the normalised pattern Gram matrix, descending.

    Args:
        patterns: (K, D) +-1 spins.
        project_dc: remove the uniform (all-ones) mode first, which
            otherwise dominates image data.

    Returns:
        A (K,) array of eigenvalues, descending, normalised by D.
    """
    patterns = np.asarray(patterns, dtype=float)
    n_neurons = patterns.shape[1]
    if project_dc:
        patterns = patterns - patterns.mean(axis=1, keepdims=True)
    gram = patterns @ patterns.T / n_neurons
    return np.sort(np.linalg.eigvalsh(gram))[::-1]

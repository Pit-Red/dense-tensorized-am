"""Inverse-density weights for the stored patterns.

    rho_mu = sum_nu exp(-beta d(xi^mu, xi^nu)),     w_mu = rho_mu^(-alpha),

with d the Hamming distance (self term included), so that
E(sigma) = -sum_mu w_mu F(xi^mu . sigma) counters dense clusters of
similar memories. rho is a kernel density with the exponential kernel of
the separation [Demircigil et al. 2017]. alpha = 0 is the unweighted
model; weights are normalised to mean 1.

[Demircigil et al. 2017] M. Demircigil, J. Heusel, M. Löwe, S. Upgang,
    F. Vermet, J. Stat. Phys. 168:288 (2017).
"""

import numpy as np

from src.energy.circle_am import _logsumexp


def pattern_weights(patterns, beta, alpha, chunk=1024):
    """(w, log_rho) for (K, D) +-1 patterns, in the log domain.

    Args:
        patterns: (K, D) array of +-1 spins.
        beta: the kernel's inverse temperature per unit Hamming distance.
        alpha: the reweighting exponent; 0 weighs every pattern 1.
        chunk: rows of the K x K distance matrix held at once.

    Returns:
        (w, log_rho): (K,) arrays; w has mean 1.

    Raises:
        ValueError: if patterns is not a 2-D +-1 array.
    """
    patterns = np.asarray(patterns, dtype=float)
    if patterns.ndim != 2 or not np.all(np.isin(patterns, (-1.0, 1.0))):
        raise ValueError("patterns must be a (K, D) array of +-1 entries")
    n_patterns, n_neurons = patterns.shape
    log_rho = np.empty(n_patterns)
    for start in range(0, n_patterns, int(chunk)):
        rows = slice(start, min(start + int(chunk), n_patterns))
        dist = (n_neurons - patterns[rows] @ patterns.T) / 2.0
        log_rho[rows] = _logsumexp(-float(beta) * dist, axis=1)
    log_w = -float(alpha) * log_rho
    # mean(w) = 1: subtract log mean(exp(log_w)), itself a log-sum-exp.
    log_w -= _logsumexp(log_w, axis=0) - np.log(n_patterns)
    return np.exp(log_w), log_rho


def memory_log_terms(patterns, beta, states, log_weights):
    """(M, K): log of each memory's term of the weighted Psi at each state,
    beta xi^mu . sigma + log w_mu. Their softmax is each memory's share of
    the weighted energy -- the form src.metrics.generalisation.memory_weights
    takes as log_weights."""
    states = np.atleast_2d(np.asarray(states, dtype=float))
    return (float(beta) * (states @ np.asarray(patterns, dtype=float).T)
            + np.asarray(log_weights, dtype=float)[None, :])

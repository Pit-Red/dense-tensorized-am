"""The classical Hopfield network [Hopfield 1982].

Hebbian couplings [Hebb 1949] and energy:

    W_ij = (1/K) sum_mu xi_i^mu xi_j^mu,    W_ii = 0
    E(sigma) = -1/2 sigma^T W sigma

E is a Lyapunov function under asynchronous updates; capacity is about
0.138 D [Amit et al. 1985]. It equals DenseAM with F(a) = a^2 up to an
affine transform of the energy (tests/test_dense_am.py).
"""

import numpy as np

from src.energy.base import EnergyModel


class Hopfield(EnergyModel):
    """Pairwise associative memory with Hebbian couplings."""

    def __init__(self, patterns):
        """Store patterns in a coupling matrix.

        Args:
            patterns: (K, D) array of +-1 spins.
        """
        patterns = np.asarray(patterns, dtype=float)
        if patterns.ndim != 2:
            raise ValueError(f"patterns must be 2-D (K, D), got {patterns.shape}")
        if not np.all(np.isin(patterns, (-1.0, 1.0))):
            raise ValueError("patterns must contain only +-1 entries")
        self.patterns = patterns
        self.n_patterns, self.n_neurons = patterns.shape

        W = patterns.T @ patterns / self.n_patterns
        np.fill_diagonal(W, 0.0)
        self.W = W

    def energy(self, sigma):
        sigma = self._check_state(sigma)
        return float(-0.5 * sigma @ self.W @ sigma)

    def field(self, sigma, i=None):
        sigma = self._check_state(sigma)
        # W_ii = 0, so the leave-one-out exclusion is already built in.
        if i is None:
            return self.W @ sigma
        return float(self.W[i] @ sigma)

    def num_parameters(self):
        d = self.n_neurons
        return d * (d - 1) // 2

    def __repr__(self):
        return f"Hopfield(n_patterns={self.n_patterns}, n_neurons={self.n_neurons})"

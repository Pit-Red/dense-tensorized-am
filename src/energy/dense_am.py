"""Dense Associative Memory [Krotov & Hopfield 2016; Krotov et al. 2025].

    E(sigma) = - sum_{mu=1..K} F( sum_i xi_i^mu sigma_i )

Asynchronous update, with f = F' and the leave-one-out field
[Hopfield 1982]:

    sigma_i <- Sign[ sum_mu xi_i^mu f( sum_{j != i} xi_j^mu sigma_j ) ]

Capacity is O(D^{n-1}) for F(a) = a^n [Krotov & Hopfield 2016] and
O(2^{D/2}) for the exponential [Demircigil et al. 2017]. Optional
per-pattern weights w_mu = exp(log_weights[mu]) scale each term
(src.energy.pattern_weights).
"""

import numpy as np

from src.energy.base import TIE_TOLERANCE, EnergyModel, descent_choice
from src.energy.separation import Exponential


class DenseAM(EnergyModel):
    """Associative memory with a separation function over pattern overlaps."""

    def __init__(self, patterns, separation, log_weights=None):
        """Store patterns and fix the separation function.

        Args:
            patterns: (K, D) array of +-1 spins.
            separation: a Separation instance supplying F and f = F'.
            log_weights: (K,) log w_mu, or None.
        """
        patterns = np.asarray(patterns, dtype=float)
        if patterns.ndim != 2:
            raise ValueError(f"patterns must be 2-D (K, D), got {patterns.shape}")
        if not np.all(np.isin(patterns, (-1.0, 1.0))):
            raise ValueError("patterns must contain only +-1 entries")
        if log_weights is not None:
            log_weights = np.asarray(log_weights, dtype=float)
            if log_weights.shape != (len(patterns),):
                raise ValueError(
                    f"log_weights must have one entry per pattern, shape "
                    f"({len(patterns)},); got {log_weights.shape}")
        self.patterns = patterns
        self.separation = separation
        self.log_weights = log_weights
        self.n_patterns, self.n_neurons = patterns.shape

    def energy(self, sigma):
        sigma = self._check_state(sigma)
        overlaps = self.patterns @ sigma          # (K,)
        if self.log_weights is None:
            return -self.separation.sum_F(overlaps)
        if isinstance(self.separation, Exponential):
            # w F(a) = exp(beta a + log w) / beta, shifted as
            # Exponential.sum_F shifts it, then by the largest log weight
            # term -- so zero weights round exactly as sum_F does.
            beta = self.separation.beta
            m = overlaps.max()
            z = beta * (overlaps - m) + self.log_weights
            peak = z.max()
            with np.errstate(over="ignore"):
                return -float(np.exp(z - peak).sum() / beta
                              * np.exp(beta * m + peak))
        return -float(np.exp(self.log_weights)
                      @ self.separation.F(overlaps))

    def field(self, sigma, i=None):
        sigma = self._check_state(sigma)
        overlaps = self.patterns @ sigma          # (K,)
        if i is None:
            # o_loo[mu, j] = overlaps[mu] - xi_j^mu sigma_j, for every neuron j
            o_loo = overlaps[:, None] - self.patterns * sigma[None, :]   # (K, D)
            f = self.separation.f(o_loo)
            if self.log_weights is not None:
                f = f * np.exp(self.log_weights)[:, None]
            return np.einsum("kj,kj->j", self.patterns, f)
        o_loo = overlaps - self.patterns[:, i] * sigma[i]                # (K,)
        f = self.separation.f(o_loo)
        if self.log_weights is not None:
            f = f * np.exp(self.log_weights)
        return float(self.patterns[:, i] @ f)

    def num_parameters(self):
        return self.n_patterns * self.n_neurons

    def batch_sweep(self, states, order=None):
        """One deterministic sweep for a batch, visiting neurons in `order`.

        Overlaps are updated per neuron in O(nK); the exponential case compares
        log-sum-exp scores, so it never overflows.

        Args:
            states: (n, D) +-1 states. Not modified.
            order: the neuron visit order, default 0..D-1 (an EnergyMPS's
                permutation reproduces its chain order).

        Returns:
            (new_states, changed): (n, D) and an (n,) bool array.
        """
        states = np.array(states, dtype=float, copy=True)
        order = np.arange(self.n_neurons) if order is None else np.asarray(order)
        overlaps = states @ self.patterns.T
        changed = np.zeros(len(states), dtype=bool)
        log_domain = isinstance(self.separation, Exponential)
        for i in order:
            xi = self.patterns[:, i]
            loo = overlaps - states[:, i:i + 1] * xi[None, :]
            plus = self._score(loo + xi, log_domain)
            minus = self._score(loo - xi, log_domain)
            if log_domain:
                new = descent_choice(plus, minus, log_domain=True)
            else:
                tie = (np.abs(plus - minus)
                       <= TIE_TOLERANCE * np.maximum(np.abs(plus),
                                                     np.abs(minus)))
                new = np.where((plus >= minus) | tie, 1.0, -1.0)
            changed |= new != states[:, i]
            states[:, i] = new
            overlaps = loo + new[:, None] * xi[None, :]
        return states, changed

    def _score(self, overlaps, log_domain):
        """Per row: log sum_mu w_mu exp(beta a_mu), or sum_mu w_mu F(a_mu)."""
        if log_domain:
            z = self.separation.beta * overlaps
            if self.log_weights is not None:
                z = z + self.log_weights[None, :]
            peak = z.max(axis=1)
            return peak + np.log(np.exp(z - peak[:, None]).sum(axis=1))
        terms = self.separation.F(overlaps)
        if self.log_weights is not None:
            terms = terms * np.exp(self.log_weights)[None, :]
        return terms.sum(axis=1)

    def __repr__(self):
        return (f"DenseAM(n_patterns={self.n_patterns}, "
                f"n_neurons={self.n_neurons}, separation={self.separation!r})")

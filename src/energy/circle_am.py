"""The circle energy: exponential DenseAM [Demircigil et al. 2017] on grey
states.

A pixel sigma_i in [-1, 1] is the angle theta_i = pi (1 - sigma_i) / 4
with feature map phi = (cos theta_i, sin theta_i) [Stoudenmire & Schwab
2016]; a pattern pixel x is v(x) = (e^{beta x}, e^{-beta x}), and

    Psi(sigma) = sum_mu prod_i (cos theta_i e^{beta x_i^mu}
                                + sin theta_i e^{-beta x_i^mu}),
    E(sigma) = -Psi(sigma) / beta.

At binary sigma this is the exponential DenseAM; between the corners it
keeps physical dimension 2, so the energy MPS represents it exactly at
bond K. This module is the uncompressed reference.

Dynamics: Psi(theta_i) = A cos theta_i + B sin theta_i with the rest
fixed, so each pixel is set to its exact maximum theta_i = atan2(B, A)
and Psi never decreases. Everything runs on log Psi.
"""

import numpy as np

QUARTER = np.pi / 2


def angles(sigma):
    """theta = pi (1 - sigma) / 4: +1 -> 0, -1 -> pi/2."""
    return np.pi * (1.0 - np.asarray(sigma, dtype=float)) / 4.0


def _spins(theta):
    return np.clip(1.0 - 4.0 * theta / np.pi, -1.0, 1.0)


def circle_feature_map(sigma):
    """(cos theta, sin theta) per pixel, shape (..., D, 2).

    [Stoudenmire & Schwab 2016]; one-hot at sigma = +-1, as
    src.tn.log_contract.feature_map.
    """
    theta = angles(sigma)
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def best_angle(a, b):
    """argmax over [0, pi/2] of a cos(theta) + b sin(theta), elementwise.

    Both positive: atan2(b, a), the interior maximum. Otherwise -- only a
    truncated train gives a non-positive amplitude -- the better endpoint,
    ties to theta = 0 (sigma = +1, the sign(0) = +1 convention).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    interior = (a > 0) & (b > 0)
    endpoint = np.where(a >= b, 0.0, np.pi / 2)
    return np.where(interior,
                    np.arctan2(np.where(interior, b, 0.0),
                               np.where(interior, a, 1.0)),
                    endpoint)


# Elements of the (n, K, D) per-pixel factors held at once: 2^24 float64 is
# 128 MB (all at once is 100 GB for n = 2000, K = 8000, D = 784).
MAX_ELEMENTS = 2 ** 24


def _log_factor(theta, x, beta):
    """log(cos theta e^{beta x} + sin theta e^{-beta x}), broadcast."""
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log(np.cos(theta)) + beta * x,
                            np.log(np.sin(theta)) - beta * x)


def _logsumexp(z, axis=-1):
    peak = z.max(axis=axis, keepdims=True)
    return (peak + np.log(np.exp(z - peak).sum(axis=axis,
                                               keepdims=True))).squeeze(axis)


class CircleAM:
    """Exponential DenseAM on the quarter circle: grey states and patterns."""

    def __init__(self, patterns, beta, tol=1e-6):
        """Store the patterns.

        Args:
            patterns: (K, D) array with entries in [-1, 1].
            beta: inverse temperature, > 0.
            tol: a pixel moving less than this counts as unchanged.
        """
        patterns = np.asarray(patterns, dtype=float)
        if patterns.ndim != 2:
            raise ValueError(f"patterns must be 2-D (K, D), got {patterns.shape}")
        if np.any(np.abs(patterns) > 1.0):
            raise ValueError("patterns must lie in [-1, 1]")
        if beta <= 0:
            raise ValueError(f"beta must be positive, got {beta}")
        self.patterns, self.beta, self.tol = patterns, float(beta), float(tol)
        self.n_patterns, self.n_neurons = patterns.shape

    def _check(self, states):
        states = np.asarray(states, dtype=float)
        states = states[None, :] if states.ndim == 1 else states
        if states.shape[1] != self.n_neurons:
            raise ValueError(f"states must have {self.n_neurons} columns, "
                             f"got {states.shape}")
        if np.any(np.abs(states) > 1.0):
            raise ValueError("states must lie in [-1, 1]")
        return states

    def _log_terms(self, theta):
        """(n, K): log prod_i <v(x_i^mu), phi(sigma_i)> per state, pattern.

        Built a block of states at a time, at most MAX_ELEMENTS of the
        (n, K, D) factors at once.
        """
        rows = max(1, MAX_ELEMENTS // self.patterns.size)
        if not len(theta):
            return np.empty((0, self.n_patterns))
        return np.concatenate([
            _log_factor(theta[start:start + rows, None, :],
                        self.patterns[None, :, :], self.beta).sum(axis=2)
            for start in range(0, len(theta), rows)])

    def log_psi(self, states):
        """log Psi for each of the (n, D) states, shape (n,)."""
        theta = angles(self._check(states))
        return _logsumexp(self._log_terms(theta), axis=1)

    def energy(self, sigma):
        """E = -Psi / beta for one (D,) state.

        Overflows to -inf above beta D ~ 709, as Exponential.sum_F does;
        log_psi is the overflow-free accessor.
        """
        log_psi = float(self.log_psi(np.asarray(sigma, dtype=float))[0])
        with np.errstate(over="ignore"):
            return float(-np.exp(log_psi - np.log(self.beta)))

    def memory_log_weights(self, states):
        """(n, K): log of each memory's term of Psi; softmax = its share."""
        return self._log_terms(angles(self._check(states)))

    def batch_sweep(self, states, order=None):
        """Set each pixel, in `order`, to its exact one-pixel maximum.

        Returns:
            (new_states, changed) -- (n, D) and an (n,) bool array, changed
            where some pixel moved by more than tol.
        """
        states = self._check(states).copy()
        order = np.arange(self.n_neurons) if order is None else np.asarray(order)
        theta = angles(states)
        terms = self._log_terms(theta)                       # (n, K)
        changed = np.zeros(len(states), dtype=bool)
        for i in order:
            x = self.patterns[:, i]
            loo = terms - _log_factor(theta[:, i:i + 1], x[None, :], self.beta)
            log_a = _logsumexp(loo + self.beta * x[None, :], axis=1)
            log_b = _logsumexp(loo - self.beta * x[None, :], axis=1)
            peak = np.maximum(log_a, log_b)
            new = np.arctan2(np.exp(log_b - peak), np.exp(log_a - peak))
            changed |= np.abs(_spins(new) - states[:, i]) > self.tol
            theta[:, i], states[:, i] = new, _spins(new)
            terms = loo + _log_factor(new[:, None], x[None, :], self.beta)
        return states, changed

    def num_parameters(self):
        return self.n_patterns * self.n_neurons

    def __repr__(self):
        return (f"CircleAM(n_patterns={self.n_patterns}, "
                f"n_neurons={self.n_neurons}, beta={self.beta})")

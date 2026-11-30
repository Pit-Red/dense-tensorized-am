"""The interface every associative-memory energy implements.

    energy(sigma)     the scalar E(sigma)
    field(sigma, i)   the leave-one-out local field of neuron i (j != i)

Excluding neuron i keeps the energy-descent argument [Hopfield 1982].
The dynamics use only this interface, so they drive every model.
"""

from abc import ABC, abstractmethod

import numpy as np


def sign(x):
    """+1.0 where x >= 0, else -1.0.

    Zero maps to +1, matching both prototypes. np.sign returns 0 at zero,
    which would leave a neuron in an invalid state, so it is never used here.
    """
    return np.where(np.asarray(x, dtype=float) >= 0.0, 1.0, -1.0)


class EnergyModel(ABC):
    """Abstract energy-based associative memory over D binary neurons."""

    n_neurons: int

    @abstractmethod
    def energy(self, sigma):
        """The scalar energy E(sigma)."""

    @abstractmethod
    def field(self, sigma, i=None):
        """The leave-one-out local field.

        Args:
            sigma: (D,) spin configuration.
            i: neuron index, or None for every neuron.

        Returns:
            A float when i is given, otherwise a (D,) array.
        """

    @abstractmethod
    def num_parameters(self):
        """The number of free parameters in the model."""

    def _check_state(self, sigma):
        """Validate and return the state as a float64 (D,) array."""
        sigma = np.asarray(sigma, dtype=float)
        if sigma.shape != (self.n_neurons,):
            raise ValueError(
                f"state must have shape ({self.n_neurons},), got {sigma.shape}"
            )
        return sigma


# Deterministic descent ties: two candidates within this relative distance
# (amplitudes) or absolute distance (log scores) are a tie, and a tie takes
# +1 -- the sign(0) = +1 convention. It makes the batched MPS and DenseAM
# descents agree on exact ties that floating point would otherwise split.
TIE_TOLERANCE = 1e-10


def descent_choice(plus, minus, log_domain):
    """+1 where the +1 candidate is at least as good, else -1.

    Args:
        plus, minus: (n,) scores of sigma_i = +1 and -1; larger is lower
            energy. As amplitudes a non-positive value loses (both
            non-positive gives +1); log scores are compared directly.
    """
    plus, minus = np.asarray(plus, dtype=float), np.asarray(minus, dtype=float)
    if log_domain:
        better = (plus >= minus) | (np.abs(plus - minus) <= TIE_TOLERANCE)
    else:
        scale = np.maximum(np.abs(plus), np.abs(minus))
        tie = np.abs(plus - minus) <= TIE_TOLERANCE * scale
        better = (minus <= 0) | ((plus > 0) & ((plus >= minus) | tie))
    return np.where(better, 1.0, -1.0)

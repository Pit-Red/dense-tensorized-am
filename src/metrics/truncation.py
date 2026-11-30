"""Truncation diagnostics for tensorized energies.

The normalised discarded weight sqrt(sum_{a > chi} s_a^2 / sum_a s_a^2)
[Schollwöck 2011, section 4.5], and the energy error
|E_chi(sigma) - E_exact(sigma)|, exhaustive up to MAX_EXHAUSTIVE_NEURONS.
"""

import itertools

import numpy as np

MAX_EXHAUSTIVE_NEURONS = 20


def truncation_error(s, chi):
    """The normalised weight discarded by keeping only the top chi values.

    Args:
        s: singular values at a bond, any order.
        chi: how many to keep.

    Returns:
        sqrt(discarded / total), a float in [0, 1]; 0 when nothing is dropped.
    """
    s = np.sort(np.asarray(s, dtype=float))[::-1]
    total = float(np.sum(s ** 2))
    if total <= 0:
        return 0.0
    discarded = float(np.sum(s[chi:] ** 2))
    return float(np.sqrt(discarded / total))


def all_states(n_neurons):
    """Every +-1 configuration, shape (2^D, D). Small systems only."""
    if n_neurons > MAX_EXHAUSTIVE_NEURONS:
        raise ValueError(
            f"refusing to enumerate 2^{n_neurons} states; the cap is "
            f"{MAX_EXHAUSTIVE_NEURONS} neurons. Use sample_states instead."
        )
    return np.array(list(itertools.product([-1.0, 1.0], repeat=n_neurons)))


def sample_states(n_neurons, n_samples, rng):
    """Uniformly random +-1 configurations, shape (n_samples, D)."""
    return rng.choice([-1.0, 1.0], size=(n_samples, n_neurons))


def energy_error(model_a, model_b, states):
    """Compare two models' energies over a set of configurations.

    Args:
        model_a: the reference model (typically the exact energy).
        model_b: the approximation (typically the truncated one).
        states: (n, D) array of configurations.

    Returns:
        dict with mae (mean absolute error) and max (largest absolute error).
    """
    diffs = np.array([abs(model_a.energy(s) - model_b.energy(s))
                      for s in np.asarray(states, dtype=float)])
    return {"mae": float(diffs.mean()), "max": float(diffs.max())}

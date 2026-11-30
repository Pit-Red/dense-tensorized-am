"""Landscape diagnostics: are the memories minima, and what else is?

A fixed point satisfies Sign[field(sigma, i)] == sigma_i for every i.
Spurious states, attractors that are neither a pattern nor its mirror,
appear beyond capacity [Amit et al. 1985; Krotov & Hopfield 2016].
Mirrors are not counted for even separation orders.
"""

import numpy as np

from src.energy.base import sign


def is_fixed_point(model, sigma):
    """True when no single-neuron update would change the state."""
    sigma = np.asarray(sigma, dtype=float)
    return bool(np.array_equal(sign(model.field(sigma)), sigma))


def fixed_point_fraction(model, patterns):
    """The fraction of stored patterns that are fixed points."""
    patterns = np.asarray(patterns, dtype=float)
    return float(np.mean([is_fixed_point(model, p) for p in patterns]))


def spurious_minima(model, patterns, dynamics, *, n_starts, max_sweeps, rng):
    """Count attractors reached from random starts that are not memories.

    Args:
        model: an EnergyModel.
        patterns: (K, D) stored patterns.
        dynamics: run_async or run_sync.
        n_starts: how many random initial states to relax.
        max_sweeps: passed to the dynamics.
        rng: numpy Generator.

    Returns:
        dict with n_spurious, spurious_energies, n_starts and n_unconverged
        (runs that did not reach a fixed point, excluded).
    """
    # Built on collect_attractors, which keeps the states themselves. The
    # import is local so that landscape stays free of module-level imports
    # from the generalisation metrics, which may one day need landscape.
    from src.metrics.attractors import collect_attractors

    # mirrors=True: -xi^mu is a memory seen from the other side, not spurious.
    # Unconverged runs are excluded there: a state the dynamics never settled
    # on is not a minimum, and counting it would inflate n_spurious whenever
    # max_sweeps is too small for the landscape.
    out = collect_attractors(model, patterns, dynamics, n_starts=n_starts,
                             max_sweeps=max_sweeps, rng=rng, mirrors=True)
    spurious = out["kind"] == "spurious"
    return {
        "n_spurious": int(np.count_nonzero(spurious)),
        "spurious_energies": [float(e) for e in out["energies"][spurious]],
        "n_starts": int(n_starts),
        "n_unconverged": out["n_unconverged"],
    }

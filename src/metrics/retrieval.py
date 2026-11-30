"""Retrieval metrics: does the memory still return what was stored?

The overlap m = (1/D) sum_i a_i b_i [Amit et al. 1985] is 1 for perfect
recall, 0 for an unrelated state and -1 for the mirror image.
"""

import numpy as np

from src.patterns import corrupt


def overlap(a, b):
    """The normalised overlap (1/D) sum_i a_i b_i, in [-1, 1]."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(a @ b / a.size)


def hamming(a, b):
    """The number of spins in which two states differ."""
    return int((np.asarray(a) != np.asarray(b)).sum())


def evaluate_retrieval(model, patterns, dynamics, *, n_cues, n_flips,
                       max_sweeps, rng):
    """Corrupt stored patterns, run the dynamics, and score the recall.

    Cues cycle through the stored patterns.

    Args:
        model: an EnergyModel.
        patterns: (K, D) stored patterns.
        dynamics: run_async or run_sync.
        n_cues: how many corrupted cues to run.
        n_flips: spins flipped per cue.
        max_sweeps: passed to the dynamics.
        rng: numpy Generator, for corruption and update order.

    Returns:
        dict with retrieval_rate, mean_overlap, mean_sweeps,
        mean_final_energy.
    """
    patterns = np.asarray(patterns, dtype=float)
    successes, overlaps, sweeps, energies = [], [], [], []

    for c in range(n_cues):
        target = patterns[c % len(patterns)]
        cue = corrupt(target, n_flips, rng) if n_flips else target.copy()
        result = dynamics(model, cue, max_sweeps=max_sweeps, rng=rng)
        successes.append(np.array_equal(result.state, target))
        overlaps.append(overlap(result.state, target))
        sweeps.append(result.n_sweeps)
        energies.append(result.energies[-1] if result.energies
                        else model.energy(result.state))

    return {
        "retrieval_rate": float(np.mean(successes)),
        "mean_overlap": float(np.mean(overlaps)),
        "mean_sweeps": float(np.mean(sweeps)),
        "mean_final_energy": float(np.mean(energies)),
    }


def mean_pairwise_overlap(patterns):
    """Mean overlap between distinct stored patterns, in [-1, 1].

    The baseline a state scores without recalling anything in particular:
    about 0 for i.i.d. patterns, large for images sharing a background.

    Args:
        patterns: (K, D) +-1 spins.

    Returns:
        A float; 0 for a single pattern.
    """
    patterns = np.asarray(patterns, dtype=float)
    n_patterns, n_neurons = patterns.shape
    if n_patterns < 2:
        return 0.0
    gram = patterns @ patterns.T / n_neurons
    off_diagonal = ~np.eye(n_patterns, dtype=bool)
    return float(gram[off_diagonal].mean())

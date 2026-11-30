"""Variational energy MPS with the expensive stage shared across cutoffs.

Every cutoff at one (beta, K, chi_max) starts from the same stage-1 train
(src.tn.sum_of_products), so build_init runs once and compress once per
cutoff. The result is the train EnergyMPS(construction="variational")
builds directly with the same seeds.
"""

import numpy as np

from src.energy.separation import Exponential
from src.energy.tensorized.circle_mps import CircleMPS
from src.energy.tensorized.energy_mps import MIN_DEFAULT_BATCH, EnergyMPS
from src.tn.neuron_mps import neuron_permutation
from src.tn.sum_of_products import batched_round, weighted_local_vectors


def build_init(patterns, beta, chi_max, *, ordering="row", ordering_seed=0,
               construction_seed=0, batch_size=None, progress=False,
               log_weights=None):
    """Stage 1: the batched rounding to uniform width chi_max.

    log_weights: per-pattern log weights (src.energy.pattern_weights), or
    None; compress must be given the same ones.
    """
    patterns = np.asarray(patterns, dtype=float)
    chi_max = int(chi_max)
    permutation = neuron_permutation(patterns.shape[1], ordering,
                                     seed=ordering_seed)
    u, _ = weighted_local_vectors(patterns, beta, permutation,
                                  log_weights=log_weights)
    if batch_size is None:
        batch_size = max(chi_max, MIN_DEFAULT_BATCH)
    return batched_round(u, chi_max, batch_size,
                         np.random.default_rng(construction_seed), progress=progress)


def compress(patterns, beta, init, *, chi_max, cutoff=None, ordering="row",
             ordering_seed=0, n_sweeps=8, states="binary", progress=False,
             log_weights=None):
    """Stage 2 from a shared init: uniform chi_max, or pruned to a cutoff.

    cutoff=None is the fixed-width baseline (bond_dim = chi_max); a number is
    the adaptive two-site sweep capped at chi_max. states="circle" reads the
    same train with the circle feature map (CircleMPS).
    """
    width = ({"bond_dim": int(chi_max)} if cutoff is None
             else {"cutoff": float(cutoff), "chi_max": int(chi_max)})
    cls = CircleMPS if states == "circle" else EnergyMPS
    return cls(patterns, Exponential(beta=beta), ordering=ordering,
               ordering_seed=ordering_seed, construction="variational",
               progress=progress, n_sweeps=n_sweeps, init=init,
               log_weights=log_weights, **width)

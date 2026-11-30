"""The energy landscape seen through a PCA plane of the stored digits.

The plane is the patterns' mean plus their two leading principal
directions [Pearson 1901; Jolliffe 2002]. A point z is read as the state
sign(mean + z @ components), so the map is a slice of the hypercube.
The field is the free energy F = -(1/beta) log Psi [Krotov & Hopfield
2016; Demircigil et al. 2017], which orders states as E does without
overflowing; for an EnergyMPS, Psi is the contracted train [Schollwöck
2011, section 4.1]. class_pull pools the memory weights by class and
descent_path records the asynchronous descent [Hopfield 1982].
"""

from dataclasses import dataclass

import numpy as np

from src.energy.base import sign
from src.energy.pattern_weights import memory_log_terms
from src.energy.separation import Exponential
from src.metrics.generalisation import memory_weights
from src.tn.log_contract import feature_map


@dataclass
class Plane:
    mean: np.ndarray        # (D,)
    components: np.ndarray  # (2, D), orthonormal rows
    explained: np.ndarray   # (2,) fraction of variance per component

    def project(self, states):
        """(n, 2) coordinates of (n, D) states."""
        return (np.asarray(states, dtype=float) - self.mean) @ self.components.T


def pca_plane(patterns, n_components=2):
    """The mean and leading principal directions of (K, D) patterns.

    Each direction is signed so its largest-magnitude entry is negative, so
    the plane does not depend on the solver. When LAPACK's SVD does not
    converge (seen with OpenBLAS at 64 threads, K = 4000) the directions come
    from the eigenvectors of the D x D scatter matrix instead.
    """
    patterns = np.asarray(patterns, dtype=float)
    mean = patterns.mean(axis=0)
    centred = patterns - mean
    try:
        _, s, vt = np.linalg.svd(centred, full_matrices=False)
        variance = s ** 2
    except np.linalg.LinAlgError:
        variance, vectors = np.linalg.eigh(centred.T @ centred)
        variance, vt = np.clip(variance[::-1], 0, None), vectors[:, ::-1].T
    components = vt[:n_components]
    largest = components[np.arange(len(components)),
                         np.abs(components).argmax(axis=1)]
    components = components * -np.sign(largest)[:, None]
    return Plane(mean, components, variance[:n_components] / variance.sum())


def grid(x_extent, y_extent, n):
    """(xs, ys, coords): an n x n grid, coords (n*n, 2) row-major in y."""
    xs = np.linspace(*x_extent, n)
    ys = np.linspace(*y_extent, n)
    gx, gy = np.meshgrid(xs, ys)
    return xs, ys, np.column_stack([gx.ravel(), gy.ravel()])


def plane_states(plane, coords):
    """The +-1 states sign(mean + coords @ components), sign(0) = +1."""
    return sign(plane.mean + np.asarray(coords, dtype=float) @ plane.components)


def free_energy(patterns, beta, states, chunk=2048, log_weights=None):
    """-(1/beta) log sum_mu w_mu exp(beta xi^mu . sigma), per row of states;
    w = 1 when log_weights is None."""
    patterns = np.asarray(patterns, dtype=float)
    states = np.atleast_2d(np.asarray(states, dtype=float))
    out = np.empty(len(states))
    for start in range(0, len(states), chunk):
        z = beta * (states[start:start + chunk] @ patterns.T)
        if log_weights is not None:
            z = z + np.asarray(log_weights, dtype=float)[None, :]
        peak = z.max(axis=1)
        out[start:start + chunk] = -(peak + np.log(
            np.exp(z - peak[:, None]).sum(axis=1))) / beta
    return out


def mps_free_energy(model, states):
    """-(1/beta) log Psi from an EnergyMPS, per row; NaN where Psi <= 0
    (reachable only after truncation)."""
    states = np.atleast_2d(np.asarray(states, dtype=float))
    phi = feature_map(states[:, model.permutation])
    left = np.ones((len(states), 1))
    log_scale = np.zeros(len(states))
    for k, site in enumerate(model.train.sites):
        # One physical index at a time: (n, chi) memory, never (n, chi, chi).
        left = sum(phi[:, k, s, None] * (left @ site[:, s, :])
                   for s in range(site.shape[1]))
        peak = np.abs(left).max(axis=1)
        safe = np.where(peak > 0, peak, 1.0)
        left = left / safe[:, None]
        log_scale += np.where(peak > 0, np.log(safe), -np.inf)
    value = left[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_psi = np.where(value > 0, log_scale + np.log(np.abs(value)), np.nan)
    return -(log_psi + model.log_scale) / model.beta


def heldout_gap(stored, heldout, noise):
    """Where the held-out digits sit between memories and noise, in energy.

    (median F_heldout - median F_stored) / (median F_noise - median F_stored),
    NaN energies dropped: 0 when unseen digits lie as deep as the stored
    ones, 1 when they lie as high as noise -- the energy analogue of the gap
    between training and test likelihood.
    """
    s, h, n = (np.nanmedian(np.asarray(x, dtype=float))
               for x in (stored, heldout, noise))
    return float((h - s) / (n - s))


def nearest_pattern(states, patterns):
    """Index of the stored pattern with the largest overlap, per state."""
    return np.argmax(np.asarray(states, dtype=float)
                     @ np.asarray(patterns, dtype=float).T, axis=1)


def basin_counts(states, patterns):
    """(K,) how many states land nearest each stored pattern."""
    return np.bincount(nearest_pattern(states, patterns),
                       minlength=len(patterns))


def class_pull(patterns, labels, beta, states, n_classes=10,
               log_weights=None):
    """(n, n_classes): the memory weight p_mu summed per class.

    The softmax of beta xi . sigma + log w [Krotov & Hopfield 2016], pooled
    over each class's stored digits.
    """
    terms = (None if log_weights is None
             else memory_log_terms(patterns, beta, states, log_weights))
    p = np.atleast_2d(memory_weights(patterns, Exponential(beta=beta), states,
                                     log_weights=terms))
    onehot = np.eye(n_classes)[np.asarray(labels, dtype=int)]
    return p @ onehot


def descent_path(model, starts, order, segments=8, max_sweeps=30):
    """Snapshots of a DenseAM descent, `segments` per sweep, start first.

    Each segment visits the next stretch of `order`; the path stops after
    the first full sweep that changes nothing (so its last `segments`
    snapshots repeat the final state), or after max_sweeps.
    """
    pieces = np.array_split(np.asarray(order), segments)
    states = np.array(starts, dtype=float)
    path = [states]
    for _ in range(max_sweeps):
        moved = np.zeros(len(states), dtype=bool)
        for piece in pieces:
            states, changed = model.batch_sweep(states, piece)
            moved |= changed
            path.append(states)
        if not moved.any():
            break
    return path

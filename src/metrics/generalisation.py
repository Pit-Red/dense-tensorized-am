"""Generalisation: is a sample generated from noise novel, and is it good?

A sample is the end state of the dynamics from a uniform random start.
Below capacity generation is recall; as K grows, basins merge and end
states become new configurations, the memorisation-to-generalisation
transition [Pham et al. 2025; Krotov & Hopfield 2016].

  * Novelty: nearest_distance, memorised and memorisation_ratio (distance
    to the nearest stored pattern over that to the nearest held-out
    digit; 0 for a copy, about 1 for a sample no closer to the training
    set than to unseen digits).
  * Memory use: memory_weights / effective_patterns.
  * Quality and diversity: class_readout, sample_diversity, and the
    random and mixture baselines.

Distances are normalised Hamming distances (D - x.y) / (2D) in [0, 1];
with continuous=True (grey states) the cosine distance (1 - cos) / 2.
"""

import numpy as np

from src.energy.base import sign
from src.energy.separation import Exponential, Polynomial


def _as_states(x, continuous=False):
    """An (n, D) float64 array, promoting a single (D,) state.

    Raises:
        ValueError: on an entry other than +-1 (binary) or outside [-1, 1]
            (continuous).
    """
    x = np.asarray(x, dtype=float)
    x = x[None, :] if x.ndim == 1 else x
    if continuous:
        if np.any(np.abs(x) > 1.0):
            raise ValueError("continuous states must lie in [-1, 1]")
        return x
    bad = (x != 1.0) & (x != -1.0)
    if bad.any():
        raise ValueError(
            f"states must be +-1 spins; found {np.unique(x[bad])[:5].tolist()}")
    return x


def _unit_rows(x):
    """Each row scaled to unit norm; an all-zero row stays zero."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def cosine_distances(a, b):
    """(1 - cos(a_i, b_j)) / 2 for every pair, shape (len(a), len(b)).

    Normalised Hamming distance on +-1 vectors; a zero row has no direction
    and is given cosine 0, so distance 1/2 to everything (never NaN).
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    # Roundoff puts a self-distance at +-1e-16; a negative or tiny positive
    # "zero" would break memorisation_ratio's exact-match cases, so clip and
    # snap below 1e-12 to 0. Real distances on +-1 vectors are >= 1/D.
    d = np.clip((1.0 - _unit_rows(a) @ _unit_rows(b).T) / 2.0, 0.0, 1.0)
    d[d < 1e-12] = 0.0
    return d


# Grey states closer than this (largest pixel difference) are one state:
# descent stops once no pixel moves more than its tol (1e-6), so converged
# copies of one fixed point differ at that scale -- a rounding grid would
# split them across its boundaries. 100x the descent tolerance.
GREY_MERGE_TOL = 1e-4


def group_close(states, tol=GREY_MERGE_TOL):
    """Greedy grouping of grey states by largest pixel difference <= tol.

    Returns (representatives, labels): the index of each group's first
    member, and each state's group, in first-seen order.
    """
    states = np.atleast_2d(np.asarray(states, dtype=float))
    reps = []
    labels = np.empty(len(states), dtype=int)
    for i, state in enumerate(states):
        if reps:
            gap = np.abs(states[reps] - state).max(axis=1)
            near = np.flatnonzero(gap <= tol)
            if near.size:
                labels[i] = near[0]
                continue
        labels[i] = len(reps)
        reps.append(i)
    return np.array(reps, dtype=int), labels


def _distances(block, reference, continuous):
    """The module's distance between every block row and reference row."""
    if continuous:
        return cosine_distances(block, reference)
    n_neurons = block.shape[1]
    return (n_neurons - block @ reference.T) / (2.0 * n_neurons)


def generate(model, dynamics, n_samples, *, max_sweeps, rng,
             **dynamics_options):
    """Run the dynamics from uniform random +-1 states.

    Args:
        model: an EnergyModel.
        dynamics: a src.dynamics.base.Dynamics.
        n_samples: how many samples.
        max_sweeps: passed to the dynamics.
        rng: a numpy Generator, for the starts and the dynamics.
        **dynamics_options: extra keywords for the dynamics.

    Returns:
        (states, converged): the (n_samples, D) end states and an
        (n_samples,) bool array, True where the run reached a fixed point.
        Unconverged runs are kept.
    """
    n_samples = int(n_samples)
    states = np.empty((n_samples, model.n_neurons))
    converged = np.zeros(n_samples, dtype=bool)
    for i in range(n_samples):
        start = rng.choice([-1.0, 1.0], size=model.n_neurons)
        result = dynamics(model, start, max_sweeps=max_sweeps, rng=rng,
                          **dynamics_options)
        states[i] = result.state
        converged[i] = bool(result.converged and not result.cycle_detected)
    return states, converged


def nearest_distance(samples, reference, mirrors=False, chunk=1024,
                     continuous=False):
    """The distance from each sample to its nearest reference state.

    Args:
        samples: (n, D) or (D,) +-1 states.
        reference: (M, D) +-1 states.
        mirrors: measure min(d, 1 - d), for even energies.
        chunk: samples per matrix product; bounds memory at chunk x M.
        continuous: grey states, cosine distance.

    Returns:
        (dist, index): (n,) distances in [0, 1] and the (n,) index of the
        nearest reference state.

    Raises:
        ValueError: if samples and reference have different D.
    """
    samples = _as_states(samples, continuous)
    reference = _as_states(reference, continuous)
    n_neurons = samples.shape[1]
    if reference.shape[1] != n_neurons:
        raise ValueError(
            f"samples have {n_neurons} neurons but the reference has "
            f"{reference.shape[1]}")
    dist = np.empty(len(samples))
    index = np.empty(len(samples), dtype=int)
    for start in range(0, len(samples), int(chunk)):
        block = samples[start:start + int(chunk)]
        d = _distances(block, reference, continuous)
        if mirrors:
            d = np.minimum(d, 1.0 - d)
        nearest = d.argmin(axis=1)
        dist[start:start + len(block)] = d[np.arange(len(block)), nearest]
        index[start:start + len(block)] = nearest
    return dist, index


def memorisation_ratio(samples, train, heldout, mirrors=False,
                       continuous=False):
    """d(sample, nearest train) / d(sample, nearest held-out), per sample.

    The two reference sets must be the same size, since the nearest
    distance shrinks as a set grows.

    Returns:
        (n,) ratios: 0 where the sample is a training pattern, inf where it
        is only a held-out digit.

    Raises:
        ValueError: if train and heldout differ in size.
    """
    train = _as_states(train, continuous)
    heldout = _as_states(heldout, continuous)
    if len(train) != len(heldout):
        raise ValueError(
            f"train and heldout must be the same size: got {len(train)} and "
            f"{len(heldout)}. Nearest-neighbour distances shrink with the "
            "reference size, so unequal sets bias the ratio.")
    d_train, _ = nearest_distance(samples, train, mirrors=mirrors,
                                  continuous=continuous)
    d_held, _ = nearest_distance(samples, heldout, mirrors=mirrors,
                                 continuous=continuous)
    ratio = np.full(len(d_train), np.inf)
    finite = d_held > 0
    ratio[finite] = d_train[finite] / d_held[finite]
    ratio[d_train == 0] = 0.0
    return ratio


def prototype_overlap(samples, prototypes):
    """Each sample's best signed overlap with a hidden prototype, in [-1, 1].

    The stored patterns are noisy copies of prototypes the model never sees
    (src.patterns.patterns.clustered_patterns); landing on one is
    generalisation [Pham et al. 2025].

    Args:
        samples: (n, D) states.
        prototypes: (P, D) +-1 prototypes.

    Returns:
        (n,) max over prototypes of xi^c . sigma / D.
    """
    samples = np.atleast_2d(np.asarray(samples, dtype=float))
    prototypes = np.atleast_2d(np.asarray(prototypes, dtype=float))
    return (samples @ prototypes.T).max(axis=1) / samples.shape[1]


def memorised(samples, train, tau=0.02, mirrors=False, continuous=False):
    """True where a sample lies within tau of a training pattern.

    tau = 0.02 admits 3 flipped pixels at D = 196 (4/196 = 0.0204).
    """
    d_train, _ = nearest_distance(samples, train, mirrors=mirrors,
                                  continuous=continuous)
    return d_train <= tau


def _log_F(separation, overlaps):
    """log F(a), elementwise, without forming F (which overflows)."""
    if isinstance(separation, Exponential):
        return separation.beta * overlaps - np.log(separation.beta)
    if isinstance(separation, Polynomial):
        if separation.order % 2 == 1 and not separation.rectified:
            raise ValueError(
                f"{separation!r} can be negative, so F(xi.sigma) is not a "
                "share of the energy; use an even order or rectified=True")
        base = (np.maximum(overlaps, 0.0) if separation.rectified
                else np.abs(overlaps))
        with np.errstate(divide="ignore"):
            return separation.order * np.log(base)
    raise NotImplementedError(f"no log F for {separation!r}")


def memory_weights(patterns, separation, states, log_weights=None):
    """Each memory's share of the energy at sigma.

    p_mu = F(xi^mu . sigma) / sum_nu F(xi^nu . sigma) [Krotov & Hopfield
    2016]; for the exponential separation, the softmax of beta xi . sigma,
    computed in the log domain.

    Args:
        patterns: (K, D) stored patterns.
        separation: Exponential, or an even or rectified Polynomial.
        log_weights: (M, K) unnormalised log shares, in place of the
            separation (src.energy.circle_am.CircleAM.memory_log_weights).
        states: a (D,) state or (M, D) states.

    Returns:
        (K,) weights for one state, (M, K) for several; uniform where no
        memory carries energy.

    Raises:
        ValueError: for an odd, non-rectified polynomial.
    """
    single = np.asarray(states).ndim == 1
    if log_weights is None:
        overlaps = _as_states(states) @ np.asarray(patterns, dtype=float).T
        log_f = _log_F(separation, overlaps)
    else:
        log_f = np.atleast_2d(np.array(log_weights, dtype=float))
    peak = log_f.max(axis=1, keepdims=True)
    dead = ~np.isfinite(peak[:, 0])
    log_f[dead] = 0.0
    peak[dead] = 0.0
    weights = np.exp(log_f - peak)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights[0] if single else weights


def effective_patterns(patterns, separation, states, log_weights=None):
    """exp(H(p)) of memory_weights: how many memories a state draws on.

    1 for the recall of a single memory, K for a uniform blend. Natural log.
    When no memory carries energy (see memory_weights) the weights are
    uniform and this returns K.
    """
    p = np.atleast_2d(memory_weights(patterns, separation, states,
                                     log_weights=log_weights))
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p), 0.0)
    n_eff = np.exp(-terms.sum(axis=1))
    return float(n_eff[0]) if np.asarray(states).ndim == 1 else n_eff


def class_readout(samples, reference, labels, k=10, chunk=1024,
                  continuous=False):
    """Classify samples by the k nearest held-out digits.

    Args:
        samples: (n, D) states.
        reference: (M, D) labelled states.
        labels: (M,) int classes of the reference.
        k: neighbours that vote.
        chunk: samples per matrix product; bounds memory at chunk x M.

    Returns:
        (cls, confidence, knn_dist): the majority class (ties to the
        smallest), the winning vote fraction, and the mean distance to the k
        neighbours.

    Raises:
        ValueError: if k is out of range or labels and reference differ in
            length.
    """
    samples = _as_states(samples, continuous)
    reference = _as_states(reference, continuous)
    labels = np.asarray(labels)
    if len(labels) != len(reference):
        raise ValueError(
            f"labels has {len(labels)} entries but the reference has "
            f"{len(reference)} states")
    k = int(k)
    if not 1 <= k <= len(reference):
        raise ValueError(
            f"k={k} must be between 1 and the reference size {len(reference)}")
    n_neurons = samples.shape[1]
    classes = np.unique(labels)
    cls = np.empty(len(samples), dtype=classes.dtype)
    confidence = np.empty(len(samples))
    knn_dist = np.empty(len(samples))
    for start in range(0, len(samples), int(chunk)):
        block = samples[start:start + int(chunk)]
        rows = slice(start, start + len(block))
        dist = _distances(block, reference, continuous)
        neighbours = np.argpartition(dist, k - 1, axis=1)[:, :k]
        votes = (labels[neighbours][:, :, None] == classes).sum(axis=1)
        cls[rows] = classes[votes.argmax(axis=1)]
        confidence[rows] = votes.max(axis=1) / k
        knn_dist[rows] = np.take_along_axis(dist, neighbours, axis=1).mean(
            axis=1)
    return cls, confidence, knn_dist


def sample_diversity(samples, continuous=False):
    """How many distinct samples, and their mean pairwise distance.

    continuous: grey states -- distinct up to GREY_MERGE_TOL (group_close),
    distance (1 - cos) / 2.
    """
    samples = _as_states(samples, continuous)
    n, n_neurons = samples.shape
    if continuous:
        n_distinct = int(len(group_close(samples)[0]))
        if n < 2:
            return {"n_distinct": n_distinct, "mean_pairwise": 0.0}
        unit = _unit_rows(samples)
        pairs = n * (n - 1) / 2.0
        total = unit.sum(axis=0)
        dot_sum = (float(total @ total) - float((unit * unit).sum())) / 2.0
        return {"n_distinct": n_distinct,
                "mean_pairwise": float((pairs - dot_sum) / (2.0 * pairs))}
    n_distinct = int(len(np.unique(samples, axis=0)))
    if n < 2:
        return {"n_distinct": n_distinct, "mean_pairwise": 0.0}
    # sum_{i<j} x_i . x_j = (||sum_i x_i||^2 - n D) / 2, so the mean pairwise
    # distance needs O(nD), not the O(n^2) Gram matrix.
    pairs = n * (n - 1) / 2.0
    total = samples.sum(axis=0)
    dot_sum = (float(total @ total) - n * n_neurons) / 2.0
    mean = (n_neurons * pairs - dot_sum) / (2.0 * n_neurons * pairs)
    return {"n_distinct": n_distinct, "mean_pairwise": float(mean)}


def paired_agreement(a, b):
    """Compare two models' samples from the same starts, row by row.

    Returns:
        {"same_frac": fraction of rows with the identical state,
         "mean_distance": mean normalised Hamming distance between rows}.

    Raises:
        ValueError: if a and b are not the same shape.
    """
    a, b = _as_states(a), _as_states(b)
    if a.shape != b.shape:
        raise ValueError(f"cannot pair samples of shapes {a.shape} and "
                         f"{b.shape}")
    distance = (a != b).mean(axis=1)
    return {"same_frac": float((distance == 0).mean()),
            "mean_distance": float(distance.mean())}


def random_states(n, n_neurons, rng):
    """Baseline: n uniform random +-1 states."""
    return rng.choice([-1.0, 1.0], size=(int(n), int(n_neurons)))


def mixture_states(patterns, n, rng, order=3):
    """Baseline: sign of the sum of `order` distinct patterns.

    The classical spurious mixture state [Amit et al. 1985].

    Raises:
        ValueError: if order is even or exceeds the number of patterns.
    """
    patterns = np.asarray(patterns, dtype=float)
    order = int(order)
    if order % 2 == 0:
        raise ValueError(f"order must be odd so the sum is never 0, got {order}")
    if order > len(patterns):
        raise ValueError(
            f"order={order} exceeds the {len(patterns)} stored patterns")
    out = np.empty((int(n), patterns.shape[1]))
    for i in range(int(n)):
        chosen = rng.choice(len(patterns), size=order, replace=False)
        out[i] = sign(patterns[chosen].sum(axis=0))
    return out

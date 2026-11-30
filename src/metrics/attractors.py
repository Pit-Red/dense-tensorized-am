"""Attractors: the minima generation lands on, and whether they share a class.

The deduplicated end states of the dynamics from noise are the reachable
minima, each with a basin size. Beyond capacity many are spurious [Amit et
al. 1985], which Pham et al. 2025 read as the onset of generalisation.
label_mixture reads each minimum's class from the memories carrying its
energy; cluster_minima groups minima by Hamming distance, with k chosen by
the silhouette [Rousseeuw 1987]; cluster_label_agreement scores the
grouping against the classes (ARI [Hubert & Arabie 1985], NMI, purity).
"""

import numpy as np
from scipy.cluster.hierarchy import fcluster
from scipy.cluster.hierarchy import linkage as hierarchical_linkage
from scipy.spatial.distance import pdist, squareform

from src.metrics.generalisation import (cosine_distances, generate,
                                        group_close, memory_weights,
                                        nearest_distance)

KINDS = ("memory", "mirror", "spurious")


def collect_attractors(model, patterns, dynamics, *, n_starts, max_sweeps,
                       rng, mirrors=False, **dynamics_options):
    """The distinct converged end states of the dynamics from noise.

    Args:
        model: an EnergyModel.
        patterns: (K, D) stored patterns.
        dynamics: a src.dynamics.base.Dynamics.
        n_starts: how many random starts.
        max_sweeps: passed to the dynamics.
        rng: a numpy Generator.
        mirrors: label -xi^mu "mirror" (even energies) instead of "spurious".
        **dynamics_options: extra keywords for the dynamics.

    Returns:
        dict: states (M, D) in first-reached order, energies (M,),
        basin_counts (M,), kind (M,) in KINDS, n_unconverged (excluded runs)
        and n_starts.
    """
    states, converged = generate(model, dynamics, n_starts,
                                 max_sweeps=max_sweeps, rng=rng,
                                 **dynamics_options)
    out = attractors_from_states(model, patterns, states, converged,
                                 mirrors=mirrors)
    out["n_starts"] = int(n_starts)
    return out


def attractors_from_states(model, patterns, states, converged, mirrors=False,
                           continuous=False, tol=0.0):
    """The distinct converged states among precomputed end states.

    collect_attractors for states that already exist (e.g. the batched
    descent's output).

    Args:
        model: an EnergyModel, for the energies.
        patterns: (K, D) stored patterns.
        states: (n, D) end states.
        converged: (n,) bool; unconverged states are excluded.
        mirrors: as for collect_attractors.
        continuous: grey states: states within GREY_MERGE_TOL are merged,
            and a state is a memory when its cosine distance to the nearest
            pattern is <= tol.
        tol: see continuous.

    Returns:
        The collect_attractors dict, with n_starts = len(states).
    """
    if continuous:
        return _grey_attractors(model, patterns, states, converged, tol)
    patterns = np.asarray(patterns, dtype=float)
    converged = np.asarray(converged, dtype=bool)
    memories = {p.tobytes() for p in patterns}
    mirrored = {(-p).tobytes() for p in patterns} - memories

    counts, first = {}, []
    for state, ok in zip(np.asarray(states, dtype=float), converged):
        if not ok:
            continue
        key = state.tobytes()
        if key not in counts:
            counts[key] = 0
            first.append(state)
        counts[key] += 1

    kind = []
    for state in first:
        key = state.tobytes()
        if key in memories:
            kind.append("memory")
        elif mirrors and key in mirrored:
            kind.append("mirror")
        else:
            kind.append("spurious")

    n_neurons = patterns.shape[1]
    return {
        "states": (np.array(first) if first
                   else np.empty((0, n_neurons))),
        "energies": np.array([float(model.energy(s)) for s in first]),
        "basin_counts": np.array([counts[s.tobytes()] for s in first],
                                 dtype=int),
        "kind": np.array(kind, dtype="<U8"),
        "n_unconverged": int(np.count_nonzero(~converged)),
        "n_starts": int(len(converged)),
    }


def _grey_attractors(model, patterns, states, converged, tol):
    """attractors_from_states for grey states (src.energy.circle_am)."""
    patterns = np.asarray(patterns, dtype=float)
    converged = np.asarray(converged, dtype=bool)
    kept = np.asarray(states, dtype=float)[converged]
    if len(kept):
        reps, labels = group_close(kept)
        found = kept[reps]
        basin_counts = np.bincount(labels, minlength=len(reps))
    else:
        found = np.empty((0, patterns.shape[1]))
        basin_counts = np.empty(0, dtype=int)
    if len(found):
        distance, _ = nearest_distance(found, patterns, continuous=True)
        kind = np.where(distance <= tol, "memory", "spurious")
    else:
        kind = np.empty(0)
    return {
        "states": found,
        "energies": np.array([float(model.energy(s)) for s in found]),
        "basin_counts": basin_counts.astype(int),
        "kind": np.asarray(kind, dtype="<U8"),
        "n_unconverged": int(np.count_nonzero(~converged)),
        "n_starts": int(len(converged)),
    }


def label_mixture(patterns, labels, separation, states, log_weights=None):
    """Each state's class mixture: q_c = sum_mu p_mu [y_mu = c].

    p is memory_weights, the share of the energy each memory carries. High
    purity is a new member of one class; low purity a blend of several.

    Args:
        patterns: (K, D) stored patterns.
        labels: (K,) classes of the patterns.
        separation: as for memory_weights.
        states: (D,) or (M, D).
        log_weights: as for memory_weights.

    Returns:
        dict: q (M, C), classes (C,) sorted, purity (M,) = max_c q_c,
        dominant (M,) = the class attaining it.
    """
    labels = np.asarray(labels)
    p = np.atleast_2d(memory_weights(patterns, separation, states,
                                     log_weights=log_weights))
    classes = np.unique(labels)
    onehot = (labels[:, None] == classes[None, :]).astype(float)
    q = p @ onehot
    return {"q": q, "classes": classes, "purity": q.max(axis=1),
            "dominant": classes[q.argmax(axis=1)]}


def _pairs(x):
    """x choose 2, elementwise."""
    x = np.asarray(x, dtype=float)
    return x * (x - 1.0) / 2.0


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def effective_attractors(basin_counts):
    """exp(H) of the basin occupation: how many attractors the samples use.

    The perplexity of basin_counts / sum, natural log [Hill 1973]: M for
    equal basins, near 1 when one basin takes almost every sample.

    Raises:
        ValueError: if no basin holds a sample.
    """
    counts = np.asarray(basin_counts, dtype=float)
    if counts.sum() <= 0:
        raise ValueError("effective_attractors needs at least one sample")
    return float(np.exp(_entropy(counts)))


def cluster_label_agreement(cluster_ids, class_ids):
    """How well a clustering matches the classes: ARI, NMI and purity.

    ARI [Hubert & Arabie 1985] is 1 for identical partitions and about 0 for
    independent ones; NMI uses the arithmetic mean of the entropies; purity
    is the fraction of states in their cluster's majority class.

    Raises:
        ValueError: for empty input or unequal lengths.
    """
    cluster_ids, class_ids = np.asarray(cluster_ids), np.asarray(class_ids)
    if len(cluster_ids) != len(class_ids):
        raise ValueError(
            f"cluster_ids and class_ids differ in length: {len(cluster_ids)} "
            f"and {len(class_ids)}")
    if len(cluster_ids) == 0:
        raise ValueError("cannot compare empty labelings")
    n = len(cluster_ids)
    clusters, ci = np.unique(cluster_ids, return_inverse=True)
    classes, ki = np.unique(class_ids, return_inverse=True)
    table = np.zeros((len(clusters), len(classes)))
    np.add.at(table, (ci, ki), 1.0)
    rows, cols = table.sum(axis=1), table.sum(axis=0)

    index = _pairs(table).sum()
    a, b = _pairs(rows).sum(), _pairs(cols).sum()
    expected = a * b / _pairs(n) if n > 1 else 0.0
    maximum = 0.5 * (a + b)
    ari = 1.0 if maximum == expected else (index - expected) / (maximum - expected)

    nz = table > 0
    outer = np.outer(rows, cols)
    mi = float((table[nz] / n * np.log(n * table[nz] / outer[nz])).sum())
    h = 0.5 * (_entropy(rows) + _entropy(cols))
    nmi = 1.0 if h == 0 else mi / h

    return {"ari": float(ari), "nmi": float(nmi),
            "": float(table.max(axis=1).sum() / n),
            "n_clusters": int(len(clusters)), "n_classes": int(len(classes))}


def silhouette(dist, labels):
    """Mean silhouette over a precomputed distance matrix [Rousseeuw 1987].

    s_i = (b_i - a_i) / max(a_i, b_i); 0 for a point alone in its cluster.

    Raises:
        ValueError: with fewer than 2 clusters.
    """
    labels = np.asarray(labels)
    ids, index = np.unique(labels, return_inverse=True)
    if len(ids) < 2:
        raise ValueError(f"silhouette needs at least 2 clusters, got {len(ids)}")
    onehot = np.eye(len(ids))[index]
    sums = np.asarray(dist, dtype=float) @ onehot
    counts = onehot.sum(axis=0)
    rows = np.arange(len(labels))
    own = counts[index]
    a = np.where(own > 1, sums[rows, index] / np.maximum(own - 1, 1), 0.0)
    means = sums / counts
    means[rows, index] = np.inf
    b = means.min(axis=1)
    top = np.maximum(a, b)
    s = np.where((own > 1) & (top > 0), (b - a) / np.where(top > 0, top, 1.0),
                 0.0)
    return float(s.mean())


def cluster_minima(states, k_range=range(2, 21), linkage="average",
                   continuous=False):
    """Hierarchical clustering of states on Hamming distance.

    The number of clusters is the k in k_range with the best silhouette
    (ties to the smaller k).

    Args:
        states: (M, D) states.
        k_range: candidate cluster counts.
        linkage: scipy linkage method.
        continuous: grey states, cosine distance instead of Hamming.

    Returns:
        dict: labels (M,) from 0, k, and silhouette {k: score}. With fewer
        than 3 states, a single cluster and an empty curve.
    """
    states = np.asarray(states, dtype=float)
    m = len(states)
    if m < 3:
        return {"labels": np.zeros(m, dtype=int), "k": int(m > 0),
                "silhouette": {}}
    if continuous:
        # Rounded to 12 decimals: on +-1 states this keeps Hamming's exact
        # ties and ordering, so the tree (and labels) match the binary path.
        square = np.round(np.clip(cosine_distances(states, states), 0.0, 1.0),
                          12)
        np.fill_diagonal(square, 0.0)
        condensed = squareform(square, checks=False)
    else:
        condensed = pdist(states, metric="hamming")
    tree = hierarchical_linkage(condensed, method=linkage)
    dist = squareform(condensed)
    curve, cuts = {}, {}
    for k in sorted(k_range):
        if not 2 <= k < m:
            continue
        labels = fcluster(tree, t=k, criterion="maxclust")
        found = len(np.unique(labels))
        if found < 2 or found in curve:
            continue
        curve[found] = silhouette(dist, labels)
        cuts[found] = labels
    if not curve:
        return {"labels": np.zeros(m, dtype=int), "k": 1, "silhouette": {}}
    # max over the sorted keys returns the first maximum: ties -> smaller k.
    best = max(sorted(curve), key=lambda k: curve[k])
    _, labels = np.unique(cuts[best], return_inverse=True)
    return {"labels": labels, "k": int(best), "silhouette": curve}

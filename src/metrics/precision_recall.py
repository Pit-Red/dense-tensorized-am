"""Improved precision and recall for generative models.

[Kynkäänniemi et al. 2019]. Each set's manifold is the union of balls
around its points, with radius the distance to the k-th nearest neighbour
in the same set:

    precision = share of generated points inside the real manifold,
    recall    = share of real points inside the generated manifold.

Features are those of src.generative.features for images, or the states
under the Hamming distance. Both fall short of 1 in high dimension even
for matched distributions, so they are read against the dense AM.
"""

import numpy as np

METRICS = ("euclidean", "hamming")


def _distances(a, b, metric):
    """(len(a), len(b)) distances. Hamming is the fraction of differing
    spins of +-1 states, (1 - a.b / D) / 2."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if metric == "hamming":
        return (1.0 - (a @ b.T) / a.shape[1]) / 2.0
    squared = ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :]
               - 2.0 * a @ b.T)
    return np.sqrt(np.maximum(squared, 0.0))


def _radii(points, k, metric):
    """Distance from each point to its k-th neighbour in its own set."""
    d = _distances(points, points, metric)
    np.fill_diagonal(d, np.inf)
    return np.partition(d, k - 1, axis=1)[:, k - 1]


def _coverage(queries, centres, radii, metric, chunk=1024):
    """Share of queries inside at least one ball (centres, radii)."""
    inside = 0
    for start in range(0, len(queries), chunk):
        d = _distances(queries[start:start + chunk], centres, metric)
        inside += int((d <= radii[None, :]).any(axis=1).sum())
    return inside / len(queries)


def precision_recall(real, fake, k=3, metric="euclidean"):
    """Improved precision and recall of `fake` against `real`.

    Args:
        real: (M, F) features (or states) of real data.
        fake: (n, F) features (or states) of generated samples.
        k: the neighbour that sets each ball's radius (3 in Kynkäänniemi et
            al. 2019).
        metric: "euclidean" for features, "hamming" for +-1 states.

    Returns:
        (precision, recall), each in [0, 1].

    Raises:
        ValueError: if k is not below both set sizes, or metric is unknown.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {list(METRICS)}, got "
                         f"{metric!r}")
    real, fake = np.asarray(real, dtype=float), np.asarray(fake, dtype=float)
    k = int(k)
    if not 1 <= k < min(len(real), len(fake)):
        raise ValueError(f"k={k} must be at least 1 and below both set sizes "
                         f"({len(real)} real, {len(fake)} generated)")
    precision = _coverage(fake, real, _radii(real, k, metric), metric)
    recall = _coverage(real, fake, _radii(fake, k, metric), metric)
    return precision, recall

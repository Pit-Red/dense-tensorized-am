"""Pattern sources for associative memory experiments.

Stored patterns are the xi^mu of the DenseAM energy [Krotov & Hopfield
2016; Krotov et al. 2025]:

    E(sigma) = - sum_{mu=1..K} F( sum_i xi_i^mu sigma_i )

A pattern matrix has shape (K, D) and holds float64 spins of exactly +-1.
"""

import numpy as np

# 5x5 glyphs from the prototypes; 1 = "on" pixel, 0 = "off".
LETTERS = {
    "T": [1, 1, 1, 1, 1,  0, 0, 1, 0, 0,  0, 0, 1, 0, 0,  0, 0, 1, 0, 0,  0, 0, 1, 0, 0],
    "L": [1, 0, 0, 0, 0,  1, 0, 0, 0, 0,  1, 0, 0, 0, 0,  1, 0, 0, 0, 0,  1, 1, 1, 1, 1],
    "X": [1, 0, 0, 0, 1,  0, 1, 0, 1, 0,  0, 0, 1, 0, 0,  0, 1, 0, 1, 0,  1, 0, 0, 0, 1],
}


def to_spins(bits):
    """Turn a 0/1 sequence into a float64 vector of +1.0 / -1.0."""
    return np.where(np.asarray(bits) == 1, 1.0, -1.0)


def letters_patterns(n_patterns=None):
    """The T / L / X glyphs, shape (K, 25). Smoke-test source."""
    names = list(LETTERS)
    if n_patterns is not None:
        if n_patterns > len(names):
            raise ValueError(
                f"letters source has only {len(names)} patterns, asked for {n_patterns}"
            )
        names = names[:n_patterns]
    return np.array([to_spins(LETTERS[name]) for name in names])


def random_patterns(n_patterns, n_neurons, seed=0):
    """i.i.d. +-1 patterns, shape (n_patterns, n_neurons)."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=(n_patterns, n_neurons))


def cluster_assignments(n_patterns, n_clusters):
    """Which cluster each pattern belongs to, round-robin.

    Cluster sizes differ by at most one, independently of the seed.

    Args:
        n_patterns: K.
        n_clusters: C.

    Returns:
        A (K,) int array with values in [0, min(C, K)).

    Raises:
        ValueError: if either argument is below 1.
    """
    if n_patterns < 1:
        raise ValueError(f"n_patterns must be >= 1, got {n_patterns}")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
    return np.arange(int(n_patterns)) % int(n_clusters)


def cluster_centroids(n_neurons, n_clusters, rng):
    """C i.i.d. +-1 cluster centroids, shape (C, D).

    Args:
        n_neurons: D.
        n_clusters: C.
        rng: a numpy Generator.

    Returns:
        A (C, D) float64 array of +-1 spins.

    Raises:
        ValueError: if either size is below 1.
    """
    if n_neurons < 1:
        raise ValueError(f"n_neurons must be >= 1, got {n_neurons}")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
    return rng.choice([-1.0, 1.0], size=(int(n_clusters), int(n_neurons)))


def clustered_patterns(n_patterns, n_neurons, concentration, n_clusters=1,
                       seed=0, return_centroids=False):
    """Patterns drawn around C centroids with tunable concentration.

    Each bit copies its centroid with probability p = 1/(1+exp(-2q)), so the
    expected within-cluster overlap is D tanh^2(q). q = 0 gives i.i.d.
    patterns; q -> inf gives copies of the centroids. Correlated patterns
    are the classical hard case for associative memory [Amit et al. 1985;
    Krotov & Hopfield 2016].

    Args:
        n_patterns: K.
        n_neurons: D.
        concentration: q >= 0.
        n_clusters: C >= 1; may exceed K (surplus centroids unused).
        seed: seeds the Generator for centroids and flips.
        return_centroids: also return the (C, D) centroids.

    Returns:
        A (K, D) float64 array of +-1 spins, or (patterns, centroids).

    Raises:
        ValueError: if concentration is negative, or a size is below 1.
    """
    concentration = float(concentration)
    if concentration < 0:
        raise ValueError(f"concentration must be >= 0, got {concentration}")
    rng = np.random.default_rng(seed)
    centroids = cluster_centroids(n_neurons, n_clusters, rng)
    assignments = cluster_assignments(n_patterns, n_clusters)
    # 1/(1+exp(-2q)) by hand rather than scipy.special.expit: this module has
    # no other reason to depend on scipy.
    keep_prob = 1.0 / (1.0 + np.exp(-2.0 * concentration))
    keep = rng.random((int(n_patterns), int(n_neurons))) < keep_prob
    patterns = centroids[assignments] * np.where(keep, 1.0, -1.0)
    return (patterns, centroids) if return_centroids else patterns


# Sources drawn from labelled image datasets: they take classes and split.
IMAGE_SOURCES = ("mnist", "fashion_mnist")


def get_patterns(source, *, n_patterns=None, n_neurons=None, seed=0,
                 concentration=0.0, n_clusters=1, classes=None, split=None):
    """Build a (K, D) pattern matrix from a named source.

    Args:
        source: "letters" (5x5 glyphs, D=25), "random" (i.i.d. spins),
            "clustered" (clustered_patterns), "mnist" or "fashion_mnist"
            (class-balanced images resized to sqrt(n_neurons) a side).
        n_patterns: K. Required for "random" and "clustered".
        n_neurons: D. Required for "random" and "clustered".
        seed: seed for the random sources.
        concentration: q for "clustered".
        n_clusters: C for "clustered".
        classes: image sources only; the classes to store, round-robin.
        split: image sources only; "test" (default) or "train".

    Returns:
        (K, D) float64 array of +-1 spins.

    Raises:
        ValueError: if a source is unknown, a required size is missing, or
            classes or split is given for a source without them.
    """
    if classes is not None and source not in IMAGE_SOURCES:
        raise ValueError(
            f"classes selects image classes and applies to the 'mnist' and "
            f"'fashion_mnist' sources only; got source={source!r}. The synthetic counterpart is "
            f"'clustered' with n_clusters."
        )
    if split is not None and source not in IMAGE_SOURCES:
        raise ValueError(
            f"split selects an MNIST split and applies to the 'mnist' and "
            f"'fashion_mnist' sources only; got source={source!r}.")
    if source == "letters":
        return letters_patterns(n_patterns)
    if source == "random":
        if n_patterns is None or n_neurons is None:
            raise ValueError(
                "random source requires both n_patterns and n_neurons"
            )
        return random_patterns(n_patterns, n_neurons, seed)
    if source == "mnist":
        if n_patterns is None or n_neurons is None:
            raise ValueError(
                "mnist source requires both n_patterns and n_neurons"
            )
        from src.patterns.mnist import mnist_patterns
        return mnist_patterns(n_patterns, n_neurons=n_neurons, seed=seed,
                              classes=classes,
                              split="test" if split is None else split)
    if source == "fashion_mnist":
        if n_patterns is None or n_neurons is None:
            raise ValueError(
                "fashion_mnist source requires both n_patterns and n_neurons"
            )
        from src.patterns.fashion_mnist import fashion_patterns
        return fashion_patterns(n_patterns, n_neurons=n_neurons, seed=seed,
                                classes=classes,
                                split="test" if split is None else split)
    if source == "clustered":
        if n_patterns is None or n_neurons is None:
            raise ValueError(
                "clustered source requires both n_patterns and n_neurons"
            )
        return clustered_patterns(n_patterns, n_neurons, concentration,
                                  n_clusters=n_clusters, seed=seed)
    raise ValueError(
        f"Unknown pattern source: {source!r}. Choose 'letters', 'random', "
        f"'clustered', 'mnist' or 'fashion_mnist'."
    )


def corrupt(pattern, n_flips, rng):
    """Flip n_flips randomly chosen spins, returning a new array."""
    pattern = np.asarray(pattern)
    if n_flips > pattern.size:
        raise ValueError(
            f"n_flips ({n_flips}) exceeds the number of neurons ({pattern.size})"
        )
    out = pattern.copy()
    idx = rng.choice(pattern.size, size=n_flips, replace=False)
    out[idx] *= -1.0
    return out

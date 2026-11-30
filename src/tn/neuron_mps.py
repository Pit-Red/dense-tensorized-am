"""The exponential DenseAM energy as an exact MPS over the D neurons.

The exponent of Psi(sigma) = sum_mu exp(beta xi^mu . sigma) splits over
neurons [Demircigil et al. 2017], so a copy tensor on the pattern index
[Schollwöck 2011, section 6.1] gives an exact MPS [Fannes et al. 1992;
Oseledets 2011] with D sites, physical dimension 2 and bond K:

    A^[i]_{mu s nu} = delta_{mu nu} exp(beta (xi_i^mu spin(s) - 1))

with spin(0) = +1, spin(1) = -1. A cut of the chain is a cut of the
neurons, so the ordering of the image pixels on the chain matters.

Scale: every core is divided by exp(beta), so the train carries
Psi / exp(D beta) and log_scale = D beta is returned with it. Then
log ||Psi_hat||^2 = log(sum_{mu nu} G) + D log(1 + e^{-4 beta}) lies
between log K and 2 log K + D log 2, inside float64 up to about a
thousand neurons; log_squared_norm() checks it.

Gram recursion: G^(i) = G^(i-1) . g_i (Hadamard), with g_i = 2 cosh(2 beta)
where two patterns agree at neuron i and 2 where they disagree. The
squared Schmidt values at cut i are the nonzero eigenvalues of
G_left G_right (not symmetric: eigvals, not eigvalsh). This is a test
oracle for the exact tensor; reported entropies come from the train.
"""

import numpy as np

from src.tn.core import TensorTrain

ORDERINGS = ("row", "snake", "snake_column", "hilbert", "random")


def neuron_permutation(n_neurons, ordering, seed=0):
    """Which neuron sits at each MPS site.

    Args:
        n_neurons: D.
        ordering: "row" (raster), "snake" (boustrophedon over the rows of
            the sqrt(D) x sqrt(D) image), "snake_column" (the same down the
            columns), "hilbert" (hilbert_curve) or "random" (seeded).
        seed: for "random" only.

    Returns:
        A (D,) int array; entry k is the neuron at site k.

    Raises:
        ValueError: for an unknown ordering, or a snake or hilbert ordering
            with a D that is not a perfect square.
    """
    n_neurons = int(n_neurons)
    if ordering == "row":
        return np.arange(n_neurons)
    if ordering in ("snake", "snake_column", "hilbert"):
        side = int(round(np.sqrt(n_neurons)))
        if side * side != n_neurons:
            raise ValueError(
                f"{ordering} ordering threads a square image, so the neuron "
                f"count must be a perfect square; got {n_neurons}")
        if ordering == "hilbert":
            return np.array([y * side + x for x, y in hilbert_curve(side, side)])
        grid = np.arange(n_neurons).reshape(side, side)
        if ordering == "snake_column":
            grid = grid.T.copy()
        grid[1::2] = grid[1::2, ::-1]
        return grid.reshape(-1)
    if ordering == "random":
        return np.random.default_rng(seed).permutation(n_neurons)
    raise ValueError(
        f"Unknown ordering: {ordering!r}. Choose one of {list(ORDERINGS)}.")


def hilbert_curve(width, height):
    """(x, y) cells of a width x height grid along a generalised Hilbert curve.

    The "gilbert" recursion [Červený 2019]; on a 2^n x 2^n grid it is the
    Hilbert curve [Hilbert 1891]. Every step is a unit step when a side is
    even. Starts at (0, 0).

    [Červený 2019] J. Červený, "gilbert: generalized Hilbert space-filling
        curve for rectangular domains of arbitrary sizes",
        github.com/jakubcerveny/gilbert (2019).
    [Hilbert 1891] D. Hilbert, Math. Ann. 38:459 (1891).
    """
    def sgn(v):
        return (v > 0) - (v < 0)

    def walk(x, y, ax, ay, bx, by):
        # (ax, ay): the major axis, along which the curve travels; (bx, by):
        # the minor axis.
        w, h = abs(ax + ay), abs(bx + by)
        dax, day, dbx, dby = sgn(ax), sgn(ay), sgn(bx), sgn(by)
        if h == 1:
            for _ in range(w):
                yield x, y
                x, y = x + dax, y + day
            return
        if w == 1:
            for _ in range(h):
                yield x, y
                x, y = x + dbx, y + dby
            return
        ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
        w2, h2 = abs(ax2 + ay2), abs(bx2 + by2)
        if 2 * w > 3 * h:
            # Long and thin: two halves along the major axis.
            if w2 % 2 and w > 2:
                ax2, ay2 = ax2 + dax, ay2 + day
            yield from walk(x, y, ax2, ay2, bx, by)
            yield from walk(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
        else:
            # The Hilbert U: up the first half of the minor axis, across,
            # and back down.
            if h2 % 2 and h > 2:
                bx2, by2 = bx2 + dbx, by2 + dby
            yield from walk(x, y, bx2, by2, ax2, ay2)
            yield from walk(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
            yield from walk(x + (ax - dax) + (bx2 - dbx),
                            y + (ay - day) + (by2 - dby),
                            -bx2, -by2, -(ax - ax2), -(ay - ay2))

    if width >= height:
        yield from walk(0, 0, width, 0, 0, height)
    else:
        yield from walk(0, 0, 0, height, width, 0)


def neuron_mps(patterns, beta, permutation=None, log_weights=None):
    """The exact MPS for Psi / exp(D beta), bond dimension K.

    Args:
        patterns: (K, D) array of +-1 spins.
        beta: inverse temperature of the exponential separation, > 0.
        permutation: site order (neuron_permutation), or None.
        log_weights: (K,) log w_mu, or None; Psi = sum_mu w_mu
            exp(beta xi^mu . sigma), still exact at bond K.

    Returns:
        (train, log_scale): a TensorTrain of D sites, physical dimension 2,
        bond dimension K, and log_scale = D beta.

    Raises:
        ValueError: if patterns is not 2-D, D < 2, beta <= 0, or the
            permutation is invalid.
    """
    patterns = np.asarray(patterns, dtype=float)
    if patterns.ndim != 2:
        raise ValueError(f"patterns must be 2-D (K, D), got shape {patterns.shape}")
    beta = float(beta)
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")
    n_patterns, n_neurons = patterns.shape
    if n_neurons < 2:
        raise ValueError(f"a tensor train needs at least 2 sites, got D={n_neurons}")
    if permutation is not None:
        permutation = np.asarray(permutation, dtype=int)
        if permutation.shape != (n_neurons,) or \
                not np.array_equal(np.sort(permutation), np.arange(n_neurons)):
            raise ValueError(
                f"permutation must be a permutation of range({n_neurons})")
        patterns = patterns[:, permutation]

    # weight[i, mu, s] = exp(beta (xi_i^mu spin(s) - 1)), in (0, 1].
    spins = patterns.T[:, :, None] * np.array([1.0, -1.0])       # (D, K, 2)
    weight = np.exp(beta * (spins - 1.0))
    if log_weights is not None:
        weight[0] *= np.exp(np.asarray(log_weights, dtype=float))[:, None]

    eye = np.eye(n_patterns)
    sites = [weight[0].T.reshape(1, 2, n_patterns)]              # (1, 2, K)
    for i in range(1, n_neurons - 1):
        # delta_{mu nu} weight[i, mu, s], as (K, 2, K) -- one copy per site so
        # canonicalising one in place can never alias another.
        sites.append(np.einsum("ms,mn->msn", weight[i], eye))
    sites.append(weight[-1].reshape(n_patterns, 2, 1))            # (K, 2, 1)
    return TensorTrain(sites), n_neurons * beta


def site_gram(column, beta):
    """g_i: 2 cosh(2 beta) where two patterns agree at a neuron, 2 elsewhere.

    Args:
        column: (K,) the neuron's entry in every pattern, +-1.
        beta: inverse temperature.

    Returns:
        A (K, K) matrix divided by 2 cosh(2 beta), so products over D sites
        cannot overflow.
    """
    column = np.asarray(column, dtype=float)
    agree = np.equal.outer(column, column)
    return np.where(agree, 1.0, 1.0 / np.cosh(2.0 * float(beta)))


def block_gram(patterns, beta, sites):
    """The Hadamard product of g_i over `sites`, a (K, K) matrix."""
    patterns = np.asarray(patterns, dtype=float)
    gram = np.ones((patterns.shape[0],) * 2)
    for i in sites:
        gram = gram * site_gram(patterns[:, i], beta)
    return gram


def gram_schmidt_squared(patterns, beta, cut):
    """Squared Schmidt values of the exact tensor after `cut` sites.

    Args:
        patterns: (K, D) +-1 spins, already in site order.
        beta: inverse temperature.
        cut: number of sites to the left, in 1..D-1.

    Returns:
        A (K,) array, descending, on site_gram's scale.

    Raises:
        ValueError: if cut is outside 1..D-1.
    """
    patterns = np.asarray(patterns, dtype=float)
    n_neurons = patterns.shape[1]
    cut = int(cut)
    if not 1 <= cut <= n_neurons - 1:
        raise ValueError(f"cut must be in [1, {n_neurons - 1}], got {cut}")
    left = block_gram(patterns, beta, range(cut))
    right = block_gram(patterns, beta, range(cut, n_neurons))
    # A product of two PSD matrices is not symmetric: eigvals, never eigvalsh.
    evals = np.linalg.eigvals(left @ right).real
    return np.sort(np.clip(evals, 0.0, None))[::-1]


def log_squared_norm(patterns, beta, log_weights=None):
    """log ||Psi_hat||^2 of the normalised train, from the Gram recursion.

    sum_{mu nu} w_mu w_nu G^(D)_{mu nu} (w = 1 without log_weights).

    Returns:
        A float; -inf when the product underflows.
    """
    patterns = np.asarray(patterns, dtype=float)
    n_neurons = patterns.shape[1]
    gram = block_gram(patterns, beta, range(n_neurons))
    if log_weights is None:
        total = float(gram.sum())
    else:
        w = np.exp(np.asarray(log_weights, dtype=float))
        total = float(w @ gram @ w)
    if total <= 0:
        return -np.inf
    # Undo site_gram's normalisation (2 cosh 2beta per site), then the train's.
    log_gram = np.log(total) + n_neurons * np.log(2.0 * np.cosh(2.0 * beta))
    return float(log_gram - 2.0 * n_neurons * beta)

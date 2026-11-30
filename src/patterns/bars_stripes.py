"""Bars and stripes: every n x n grid whose rows, or columns, are constant.

The toy dataset of MacKay 2003 (section 43), a standard benchmark for MPS
Born machines [Han et al. 2018]: 2^(n+1) - 2 distinct patterns, so a
generator can be scored exactly. Pixels are flattened row by row; spins
are +1 (on) / -1 (off).

[MacKay 2003] D. J. C. MacKay, Information Theory, Inference, and
    Learning Algorithms, Cambridge University Press (2003).
[Han et al. 2018] Z.-Y. Han, J. Wang, H. Fan, L. Wang, P. Zhang,
    Phys. Rev. X 8, 031012 (2018), arXiv:1709.01662.
"""

import itertools

import numpy as np

# Labels: constant rows, constant columns, or both (the uniform grids).
STRIPE, BAR, BOTH = 0, 1, 2


def n_bars_stripes(side):
    """How many distinct patterns an n x n grid has: 2^(n+1) - 2."""
    return 2 ** (int(side) + 1) - 2


def bars_and_stripes(side):
    """Every bars-and-stripes pattern of a side x side grid, once.

    Returns:
        (patterns, labels): (2^(n+1) - 2, n^2) float64 spins (stripes, then
        bars, then the two uniform grids) and (N,) int labels STRIPE / BAR /
        BOTH.

    Raises:
        ValueError: for side < 2.
    """
    side = int(side)
    if side < 2:
        raise ValueError(f"side must be >= 2, got {side}")
    stripes, bars = [], []
    for bits in itertools.product((-1.0, 1.0), repeat=side):
        if len(set(bits)) == 1:          # uniform: added once, below
            continue
        line = np.asarray(bits)
        stripes.append(np.repeat(line[:, None], side, axis=1).ravel())
        bars.append(np.repeat(line[None, :], side, axis=0).ravel())
    uniform = [np.full(side * side, -1.0), np.full(side * side, 1.0)]
    patterns = np.array(stripes + bars + uniform, dtype=np.float64)
    labels = np.array([STRIPE] * len(stripes) + [BAR] * len(bars)
                      + [BOTH, BOTH])
    return patterns, labels


def is_bars_stripes(states, side):
    """True where a state is a bars-and-stripes pattern of the grid.

    Args:
        states: (D,) or (n, D) states of +-1, D = side^2.

    Returns:
        A bool for one state, else (n,) bools.
    """
    states = np.asarray(states)
    grids = np.atleast_2d(states).reshape(-1, int(side), int(side))
    rows = (grids == grids[:, :, :1]).all(axis=(1, 2))
    cols = (grids == grids[:, :1, :]).all(axis=(1, 2))
    valid = rows | cols
    return bool(valid[0]) if states.ndim == 1 else valid

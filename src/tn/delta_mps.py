"""The exact tensor train of the interaction tensor, without forming T.

Giving each pattern factor its own index, tied by Kronecker deltas
[Schollwöck 2011, section 6.1], yields bond dimension exactly K:

    A^[1]_{i, nu}     = xi_i^nu                 shape (1, N, K)
    A^[k]_{mu, i, nu} = delta_{mu nu} xi_i^mu   shape (K, N, K)
    A^[n]_{mu, i}     = xi_i^mu                 shape (K, N, 1)

The N^n dense tensor is never allocated; src.tn.tt_round then reveals
the true Schmidt spectrum.
"""

import numpy as np

from src.tn.core import TensorTrain


def interaction_train(patterns, order):
    """The exact tensor train for T_{i_1...i_n}, bond dimension K.

    Args:
        patterns: (K, N) array of +-1 spins.
        order: the interaction order n, at least 2.

    Returns:
        A TensorTrain of `order` sites, physical dimension N, bond K.

    Raises:
        ValueError: if patterns is not 2-D or order < 2.
    """
    patterns = np.asarray(patterns, dtype=float)
    if patterns.ndim != 2:
        raise ValueError(f"patterns must be 2-D (K, N), got shape {patterns.shape}")
    order = int(order)
    if order < 2:
        raise ValueError(f"order must be >= 2 to have a bond, got {order}")
    n_patterns, n_neurons = patterns.shape

    first = patterns.T.reshape(1, n_neurons, n_patterns)             # (1, N, K)
    last = patterns.reshape(n_patterns, n_neurons, 1)                # (K, N, 1)
    middle = np.einsum("mn,mk->mnk", patterns, np.eye(n_patterns))   # (K, N, K)

    # Each middle site gets its own copy, so that canonicalising one site in
    # place can never alias the others.
    return TensorTrain([first] + [middle.copy() for _ in range(order - 2)] + [last])

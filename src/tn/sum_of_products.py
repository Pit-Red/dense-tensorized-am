"""The energy MPS at bond chi, built without the exact bond-K train.

Each pattern contributes a product state of unit local vectors
u_i^mu = v_i^mu / ||v||, ||v||^2 = 1 + exp(-4 beta), so

    Psi_hat = c Phi,    Phi = sum_mu (x)_i u_i^mu,    log c = D log ||v||

and ||Phi||^2 lies in [K, K^2] at every beta and D. The caller multiplies
the per-site constant back in.

Two stages, both linear in K:

  1. Batched addition with rounding [Oseledets 2011]: add B product states
     at a time to the running train and round back to chi. Cores never
     exceed (chi + B) x 2 x (chi + B); the batch order is a seeded shuffle.
  2. Variational compression [Schollwöck 2011, section 4.5.2]: sweeps in
     mixed canonical form, where the optimal centre is the projection

         M[a, s, b] = sum_mu L^mu[a] u_k^mu[s] R^mu[b].

     ||Phi - A||^2 = ||Phi||^2 - ||M||^2 never increases.

The objective is the best 2-norm approximation of Phi at bond chi, as for
truncating the exact train. Cost: stage 1 (K / B) D (chi + B)^3, stage 2
O(D K chi^2) per sweep with D K chi floats of environments.
"""

import numpy as np
from tqdm.auto import tqdm

from src.tn.core import TensorTrain, robust_svd
from src.tn.tt_round import (keep_by_discarded_weight, to_mixed_canonical,
                             tt_round)


def log_local_norm(beta):
    """log ||v||: the per-site norm of neuron_mps's raw local vector."""
    return 0.5 * float(np.log1p(np.exp(-4.0 * float(beta))))


def local_vectors(patterns, beta, permutation=None):
    """Every pattern's unit local vector at every site, as a (D, K, 2) array.

    Args:
        patterns: (K, D) array of +-1 spins.
        beta: inverse temperature, > 0.
        permutation: site order (src.tn.neuron_mps.neuron_mps), or None.

    Returns:
        u with u[i, mu] = v_i^mu / ||v||, in site order.
    """
    patterns = np.asarray(patterns, dtype=float)
    if permutation is not None:
        patterns = patterns[:, np.asarray(permutation, dtype=int)]
    beta = float(beta)
    spins = patterns.T[:, :, None] * np.array([1.0, -1.0])       # (D, K, 2)
    return np.exp(beta * (spins - 1.0) - log_local_norm(beta))


def weighted_local_vectors(patterns, beta, permutation=None, log_weights=None):
    """Unit local vectors for +-1 or grey patterns, and the per-site log norm.

    For +-1 patterns this equals (local_vectors(...), log_local_norm(beta)).
    A grey pixel's vector norm depends on its value, so each pattern's
    weight sum_i log ||v(x_i^mu)|| is folded into its first site relative
    to the largest one, which is returned spread over the D sites.
    log_weights, (K,) or None, multiply term mu of Psi by
    exp(log_weights[mu]) (src.energy.pattern_weights).

    Returns:
        (u, site_log_norm): a (D, K, 2) array in site order, and a float.
    """
    patterns = np.asarray(patterns, dtype=float)
    if np.all(np.isin(patterns, (-1.0, 1.0))):
        u = local_vectors(patterns, beta, permutation)
        if log_weights is None:
            return u, log_local_norm(beta)
        top = _fold_first_site(u, np.asarray(log_weights, dtype=float))
        return u, log_local_norm(beta) + top / patterns.shape[1]
    if permutation is not None:
        patterns = patterns[:, np.asarray(permutation, dtype=int)]
    beta = float(beta)
    log_v = beta * (patterns.T[:, :, None] * np.array([1.0, -1.0]) - 1.0)
    log_norm = 0.5 * np.logaddexp(2.0 * log_v[..., 0], 2.0 * log_v[..., 1])
    u = np.exp(log_v - log_norm[..., None])
    weight = log_norm.sum(axis=0)
    if log_weights is not None:
        weight = weight + np.asarray(log_weights, dtype=float)
    return u, _fold_first_site(u, weight) / patterns.shape[1]


def _fold_first_site(u, weight):
    """Fold per-term log weights into u's first site, in place, relative to
    their maximum W; return W, which the caller spreads over the D sites."""
    top = float(weight.max())
    u[0] *= np.exp(weight - top)[:, None]
    return top


def product_sum_train(u):
    """The exact train of sum_mu (x)_i u[i, mu]: diagonal cores, bond K.

    Only ever called on one batch, so K here is the batch size.
    """
    n_sites, n_terms, _ = u.shape
    if n_sites < 2:
        raise ValueError(f"a tensor train needs at least 2 sites, got {n_sites}")
    eye = np.eye(n_terms)
    sites = [u[0].T.reshape(1, 2, n_terms)]
    for i in range(1, n_sites - 1):
        sites.append(np.einsum("ms,mn->msn", u[i], eye))
    sites.append(u[-1].reshape(n_terms, 2, 1))
    return TensorTrain(sites)


def add_trains(a, b):
    """The TT sum [Oseledets 2011]: block-diagonal cores, bonds added."""
    sites = [np.concatenate([a.sites[0], b.sites[0]], axis=2)]
    for x, y in zip(a.sites[1:-1], b.sites[1:-1]):
        (la, d, ra), (lb, _, rb) = x.shape, y.shape
        core = np.zeros((la + lb, d, ra + rb))
        core[:la, :, :ra] = x
        core[la:, :, ra:] = y
        sites.append(core)
    sites.append(np.concatenate([a.sites[-1], b.sites[-1]], axis=0))
    return TensorTrain(sites)


def squared_norm(u, chunk=1024):
    """||Phi||^2 = sum_{mu nu} prod_i <u_i^mu, u_i^nu>, without forming Phi.

    O(K^2 D) time, O(chunk K) memory; the reference for the truncation
    error ||Phi - A||^2 = ||Phi||^2 - ||A||^2.
    """
    n_terms = u.shape[1]
    total = 0.0
    for start in range(0, n_terms, int(chunk)):
        rows = slice(start, min(start + int(chunk), n_terms))
        gram = np.ones((rows.stop - rows.start, n_terms))
        for site in u:
            gram *= site[rows] @ site.T
        total += float(gram.sum())
    return total


def log_overlap(a, b):
    """(sign, log|<a|b>|) for two trains of equal shape, never overflowing."""
    env = np.ones((1, 1))
    log_abs = 0.0
    for x, y in zip(a.sites, b.sites):
        # Pairwise, (a,b)x(a,s,c) then x(b,s,d): O(chi^3) per site. A single
        # three-operand einsum loops over all five indices at once, O(chi^4),
        # which at chi = K = 250 is ~10^10 per site.
        env = np.tensordot(np.tensordot(env, x, axes=([0], [0])), y,
                           axes=([0, 1], [0, 1]))
        peak = float(np.abs(env).max())
        if peak == 0.0:
            return 0.0, -np.inf
        env = env / peak
        log_abs += np.log(peak)
    value = float(env[0, 0])
    return float(np.sign(value)), log_abs + float(np.log(abs(value)))


def batched_round(u, chi, batch_size, rng, progress=False):
    """Stage 1: add the product states in batches, rounding to chi after each.

    Args:
        u: (D, K, 2) unit local vectors, from local_vectors.
        chi: the target bond dimension, at least 1.
        batch_size: product states added per rounding, at least 1.
        rng: an np.random.Generator for the batch order.
        progress: show a tqdm bar over the batches.

    Returns:
        A right-canonical TensorTrain for Phi at bond <= chi.

    Raises:
        ValueError: if chi or batch_size is below 1.
    """
    chi, batch_size = int(chi), int(batch_size)
    if chi < 1:
        raise ValueError(f"chi must be at least 1, got {chi}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    order = rng.permutation(u.shape[1])
    running = None
    starts = range(0, order.size, batch_size)
    for start in tqdm(starts, desc=f"rounding (chi={chi})", unit="batch",
                      disable=not progress):
        batch = product_sum_train(u[:, order[start:start + batch_size]])
        total = batch if running is None else add_trains(running, batch)
        running, _ = tt_round(total, chi=chi)
    return running


def _centre(left, u_site, right):
    """M[a, s, b] = sum_mu left[mu, a] u_site[mu, s] right[mu, b]."""
    n_terms, chi_l = left.shape
    weighted = (left[:, :, None] * u_site[:, None, :]).reshape(n_terms, chi_l * 2)
    return (weighted.T @ right).reshape(chi_l, 2, right.shape[1])


def grow_left(left, site, u_site):
    """The left environment one site further right: (K, chi_r).

    new[m, b] = sum_{a, s} left[m, a] site[a, s, b] u_site[m, s], computed
    as one GEMM.
    """
    n_terms = left.shape[0]
    weighted = (left[:, :, None] * u_site[:, None, :]).reshape(n_terms, -1)
    return weighted @ site.reshape(-1, site.shape[2])


def grow_right(right, site, u_site):
    """The right environment one site further left: (K, chi_l).

    new[m, a] = sum_{s, b} site[a, s, b] u_site[m, s] right[m, b], computed
    as one GEMM. Rows can be patterns or states.
    """
    n_terms = right.shape[0]
    weighted = (u_site[:, :, None] * right[:, None, :]).reshape(n_terms, -1)
    return weighted @ site.reshape(site.shape[0], -1).T


def variational_compress(train, u, n_sweeps=20, tol=1e-6, progress=False):
    """Stage 2: single-site sweeps maximising the overlap with Phi.

    One sweep is a left-to-right then a right-to-left pass.

    Args:
        train: the starting TensorTrain, typically from batched_round.
        u: (D, K, 2) unit local vectors, from local_vectors.
        n_sweeps: at most this many sweeps.
        tol: stop once a sweep raises the kept weight by less than this
            fraction of it; 0 runs every sweep.
        progress: show a tqdm bar over the sweeps.

    Returns:
        (train, kept): a right-canonical TensorTrain, and the kept weight
        ||A||^2 after each half-sweep, preceded by stage 1's. The relative
        error of an entry is sqrt(1 - kept / squared_norm(u)).
    """
    n_sites, n_terms, _ = u.shape
    if train.n_sites != n_sites:
        raise ValueError(
            f"train has {train.n_sites} sites but u has {n_sites}")
    sites = [a.copy() for a in to_mixed_canonical(train, 0).sites]
    ones = np.ones((n_terms, 1))

    rights = [None] * (n_sites + 1)
    rights[n_sites] = ones
    for k in range(n_sites - 1, 0, -1):
        rights[k] = grow_right(rights[k + 1], sites[k], u[k])
    start = _centre(ones, u[0], rights[1])
    norm_sq = float((sites[0] ** 2).sum())
    overlap = float((sites[0] * start).sum())
    kept = [overlap ** 2 / norm_sq if norm_sq > 0 else 0.0]

    bar = tqdm(total=int(n_sweeps), desc="sweeps", unit="sweep",
               disable=not progress)
    for _ in range(int(n_sweeps)):
        before = kept[-1]

        lefts = [None] * n_sites
        lefts[0] = ones
        for k in range(n_sites - 1):
            centre = _centre(lefts[k], u[k], rights[k + 1])
            chi_l, d, chi_r = centre.shape
            q, _ = np.linalg.qr(centre.reshape(chi_l * d, chi_r))
            sites[k] = q.reshape(chi_l, d, q.shape[1])
            rights[k + 1] = None
            lefts[k + 1] = grow_left(lefts[k], sites[k], u[k])
        sites[-1] = _centre(lefts[-1], u[-1], ones)
        kept.append(float((sites[-1] ** 2).sum()))

        rights[n_sites] = ones
        for k in range(n_sites - 1, 0, -1):
            centre = _centre(lefts[k], u[k], rights[k + 1])
            chi_l, d, chi_r = centre.shape
            # LQ as the QR of the transpose: Q^T has orthonormal rows.
            q, _ = np.linalg.qr(centre.reshape(chi_l, d * chi_r).T)
            sites[k] = q.T.reshape(q.shape[1], d, chi_r)
            lefts[k] = None
            rights[k] = grow_right(rights[k + 1], sites[k], u[k])
        sites[0] = _centre(ones, u[0], rights[1])
        kept.append(float((sites[0] ** 2).sum()))

        gain = (kept[-1] - before) / kept[-1] if kept[-1] > 0 else 0.0
        bar.set_postfix(kept=f"{kept[-1]:.4g}", gain=f"{gain:.1e}")
        bar.update()
        if kept[-1] - before <= tol * kept[-1]:
            break
    bar.close()
    return TensorTrain(sites), np.array(kept)


def _two_site_centre(left, u_a, u_b, right):
    """M[(a s), (t b)] = sum_mu left[mu, a] u_a[mu, s] u_b[mu, t] right[mu, b].

    Returned as the (2 chi_l, 2 chi_r) matrix the bond's SVD acts on. Two
    (K, 2 chi) factors and one product: O(4 K chi_l chi_r), linear in K.
    """
    n_terms = left.shape[0]
    a = (left[:, :, None] * u_a[:, None, :]).reshape(n_terms, -1)
    b = (u_b[:, :, None] * right[:, None, :]).reshape(n_terms, -1)
    return a.T @ b


def _split(centre, cutoff, chi_max):
    """SVD the two-site centre and keep the rank the cutoff allows.

    Returns (u, s, vt, fraction): the truncated factors and the fraction of
    the centre's squared weight dropped.
    """
    u, s, vt = robust_svd(centre)
    total = float((s ** 2).sum())
    chi, dropped = keep_by_discarded_weight(s, cutoff * total, chi_max)
    fraction = dropped / total if total > 0 else 0.0
    return u[:, :chi], s[:chi], vt[:chi], fraction


def two_site_compress(train, u, cutoff, chi_max=None, n_sweeps=10, tol=1e-6,
                      progress=False):
    """Two-site sweeps that let every bond choose its own width.

    Each update optimises the pair (k, k+1) at once [Schollwöck 2011,
    sections 4.5.2 and 6.3]; the SVD of the projected pair sets the bond,
    which can grow or shrink. At each bond the smallest rank is kept whose
    discarded squared weight is at most `cutoff` times the weight at that
    bond. The error is still ||Phi||^2 - kept, but kept is no longer
    monotone.

    Args:
        train: the starting TensorTrain, typically from batched_round.
        u: (D, K, 2) unit local vectors, from local_vectors.
        cutoff: the fraction of squared weight discardable per bond, >= 0.
        chi_max: cap per bond, or None.
        n_sweeps: at most this many sweeps.
        tol: stop once a sweep changes the kept weight by less than this
            fraction of it; 0 runs every sweep.
        progress: show a tqdm bar over the sweeps.

    Returns:
        (train, kept, discarded): a right-canonical TensorTrain; the kept
        weight after each half-sweep, as in variational_compress; and the
        fraction of weight dropped at each bond on the last half-sweep (above
        `cutoff` where chi_max bound).

    Raises:
        ValueError: if the site counts disagree, cutoff < 0 or chi_max < 1.
    """
    n_sites, n_terms, _ = u.shape
    if train.n_sites != n_sites:
        raise ValueError(
            f"train has {train.n_sites} sites but u has {n_sites}")
    if float(cutoff) < 0:
        raise ValueError(f"cutoff must be >= 0, got {cutoff}")
    if chi_max is not None and int(chi_max) < 1:
        raise ValueError(f"chi_max must be at least 1, got {chi_max}")
    cutoff = float(cutoff)
    chi_max = n_terms if chi_max is None else int(chi_max)
    sites = [a.copy() for a in to_mixed_canonical(train, 0).sites]
    ones = np.ones((n_terms, 1))

    rights = [None] * (n_sites + 1)
    rights[n_sites] = ones
    for k in range(n_sites - 1, 0, -1):
        rights[k] = grow_right(rights[k + 1], sites[k], u[k])
    start = _centre(ones, u[0], rights[1])
    norm_sq = float((sites[0] ** 2).sum())
    overlap = float((sites[0] * start).sum())
    kept = [overlap ** 2 / norm_sq if norm_sq > 0 else 0.0]
    discarded = [0.0] * (n_sites - 1)

    bar = tqdm(total=int(n_sweeps), desc="two-site sweeps", unit="sweep",
               disable=not progress)
    for _ in range(int(n_sweeps)):
        before = kept[-1]

        lefts = [None] * n_sites
        lefts[0] = ones
        for k in range(n_sites - 1):
            centre = _two_site_centre(lefts[k], u[k], u[k + 1], rights[k + 2])
            q, s, vt, discarded[k] = _split(centre, cutoff, chi_max)
            chi_l, chi_r = lefts[k].shape[1], rights[k + 2].shape[1]
            sites[k] = q.reshape(chi_l, 2, s.size)
            sites[k + 1] = (s[:, None] * vt).reshape(s.size, 2, chi_r)
            rights[k + 1] = None
            lefts[k + 1] = grow_left(lefts[k], sites[k], u[k])
        kept.append(float((sites[-1] ** 2).sum()))

        rights[n_sites] = ones
        for k in range(n_sites - 2, -1, -1):
            centre = _two_site_centre(lefts[k], u[k], u[k + 1], rights[k + 2])
            q, s, vt, discarded[k] = _split(centre, cutoff, chi_max)
            chi_l, chi_r = lefts[k].shape[1], rights[k + 2].shape[1]
            sites[k + 1] = vt.reshape(s.size, 2, chi_r)
            sites[k] = (q * s).reshape(chi_l, 2, s.size)
            lefts[k + 1] = None
            rights[k + 1] = grow_right(rights[k + 2], sites[k + 1], u[k + 1])
        kept.append(float((sites[0] ** 2).sum()))

        change = abs(kept[-1] - before) / kept[-1] if kept[-1] > 0 else 0.0
        bar.set_postfix(kept=f"{kept[-1]:.4g}", change=f"{change:.1e}",
                        chi=max(a.shape[2] for a in sites[:-1]))
        bar.update()
        if change <= tol:
            break
    bar.close()
    return TensorTrain(sites), np.array(kept), discarded

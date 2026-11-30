"""Variant A: the energy tensor as an MPS over the D neurons.

The construction is exponential DenseAM [Demircigil et al. 2017]: Psi(sigma) = sum_mu exp(beta
xi^mu . sigma) factorises over neurons, so the 2^D energy table is an EXACT MPS
of D sites, physical dimension 2 and bond dimension K.

Two conventions this suite pins, because both are easy to get subtly wrong:

  * ENERGY SCALE. src.energy.separation.Exponential defines F(a) = exp(beta a)
    / beta, so the project's exponential DenseAM energy is -Psi / beta, not
    -Psi. EnergyMPS follows the repo, not the bare Psi, which is what makes it
    interchangeable with DenseAM under the EnergyModel contract. The two differ
    by a positive constant, so no dynamics, entropy or ordering result moves.

  * SPECTRUM SCALE. The stored train carries Psi / exp(D beta) (see the
    module docstring of src.tn.neuron_mps), so its singular values differ from
    the analytic Gram oracle's by that same factor. Every spectrum comparison
    below is therefore made on NORMALISED spectra, which is also the only scale
    the entropy sees.
"""

import numpy as np
import pytest

from src.dynamics.asynchronous import run_async
from src.dynamics.glauber import run_glauber
from src.energy.base import sign
from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential, Polynomial
from src.energy.tensorized.energy_mps import EnergyMPS
from src.patterns import corrupt, get_patterns
from src.tn.neuron_mps import (gram_schmidt_squared, neuron_mps,
                               neuron_permutation)

ORDERINGS = ["row", "snake", "snake_column", "hilbert", "random"]


def random_patterns(n_patterns, n_neurons, seed):
    return get_patterns("random", n_patterns=n_patterns,
                        n_neurons=n_neurons, seed=seed)


def direct_log_psi(patterns, beta, sigma):
    """log sum_mu exp(beta xi^mu . sigma), by logsumexp.

    The ground truth for group 1: the definition, evaluated without ever
    forming Psi, so it stays valid where exp(beta D) would overflow.
    """
    a = beta * (np.asarray(patterns, dtype=float) @ np.asarray(sigma, dtype=float))
    m = a.max()
    return float(m + np.log(np.exp(a - m).sum()))


def normalised(values, rank):
    """The `rank` largest values, descending, scaled to sum 1, zero-padded."""
    values = np.sort(np.asarray(values, dtype=float))[::-1]
    out = np.zeros(rank)
    take = min(rank, values.size)
    out[:take] = values[:take]
    total = out.sum()
    return out / total if total > 0 else out


@pytest.fixture(scope="module")
def mnist():
    """A small MNIST block, or skip the tests that need real structure."""
    try:
        return get_patterns("mnist", n_patterns=8, n_neurons=49, seed=0)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"MNIST unavailable: {exc}")


# --------------------------------------------------------------------------
# 1. The untruncated MPS energy is the direct sum.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ordering", ORDERINGS)
def test_log_psi_matches_the_direct_sum_for_random_patterns(ordering):
    """Compared in the log domain, which is where the construction lives."""
    patterns = random_patterns(4, 9, seed=0)       # 9 = 3x3, so snake applies
    beta = 0.7
    model = EnergyMPS(patterns, Exponential(beta=beta), ordering=ordering)
    rng = np.random.default_rng(0)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=9)
        sgn, log_abs = model.log_partition(state)
        assert sgn == pytest.approx(1.0)           # Psi > 0 for every state
        assert log_abs == pytest.approx(direct_log_psi(patterns, beta, state),
                                        rel=1e-12)


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_log_psi_matches_the_direct_sum_on_mnist(mnist, ordering):
    """Real patterns, D = 49, where exp(beta D) is already past float32."""
    beta = 0.5
    model = EnergyMPS(mnist, Exponential(beta=beta), ordering=ordering)
    rng = np.random.default_rng(1)
    for _ in range(3):
        state = rng.choice([-1.0, 1.0], size=49)
        _, log_abs = model.log_partition(state)
        assert log_abs == pytest.approx(direct_log_psi(mnist, beta, state),
                                        rel=1e-12)
    for pattern in mnist[:3]:
        _, log_abs = model.log_partition(pattern)
        assert log_abs == pytest.approx(direct_log_psi(mnist, beta, pattern),
                                        rel=1e-12)


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_energy_matches_dense_am_exactly(ordering):
    """The EnergyModel contract: interchangeable with DenseAM, scale included.

    DenseAM's exponential F is exp(beta a) / beta, so this also pins that
    EnergyMPS divides by beta rather than returning the bare -Psi.
    """
    patterns = random_patterns(3, 16, seed=2)
    sep = Exponential(beta=0.4)
    exact = DenseAM(patterns, sep)
    model = EnergyMPS(patterns, sep, ordering=ordering)
    rng = np.random.default_rng(2)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=16)
        assert model.energy(state) == pytest.approx(exact.energy(state), rel=1e-10)


def test_log_energy_carries_the_sign_separately():
    patterns = random_patterns(3, 8, seed=3)
    beta = 0.6
    model = EnergyMPS(patterns, Exponential(beta=beta))
    state = np.random.default_rng(3).choice([-1.0, 1.0], size=8)
    sgn, log_abs = model.log_energy(state)
    assert sgn == pytest.approx(-1.0)              # E = -Psi / beta < 0
    assert log_abs == pytest.approx(
        direct_log_psi(patterns, beta, state) - np.log(beta), rel=1e-12)
    assert model.energy(state) == pytest.approx(-np.exp(log_abs), rel=1e-12)


def test_the_energy_survives_a_size_where_psi_itself_would_not():
    """D beta past float64's exponent range: log_partition still exact."""
    patterns = random_patterns(3, 196, seed=4)
    beta = 4.0                                     # beta * D = 784 >> 709
    model = EnergyMPS(patterns, Exponential(beta=beta))
    state = np.random.default_rng(4).choice([-1.0, 1.0], size=196)
    _, log_abs = model.log_partition(state)
    assert np.isfinite(log_abs)
    assert log_abs == pytest.approx(direct_log_psi(patterns, beta, state),
                                    rel=1e-12)


# --------------------------------------------------------------------------
# 2. The field and the chosen update match DenseAM step for step.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ordering", ORDERINGS)
def test_field_matches_dense_am_exactly(ordering):
    """Psi(+1) - Psi(-1) = 2 sinh(beta) h_i, so the field is exact, not close."""
    patterns = random_patterns(3, 16, seed=10)
    sep = Exponential(beta=0.5)
    exact = DenseAM(patterns, sep)
    model = EnergyMPS(patterns, sep, ordering=ordering)
    rng = np.random.default_rng(10)
    for _ in range(3):
        state = rng.choice([-1.0, 1.0], size=16)
        np.testing.assert_allclose(model.field(state), exact.field(state),
                                   rtol=1e-9, atol=1e-9)


def test_field_at_one_neuron_agrees_with_the_full_field():
    patterns = random_patterns(4, 16, seed=11)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    state = np.random.default_rng(11).choice([-1.0, 1.0], size=16)
    full = model.field(state)
    for i in range(16):
        assert model.field(state, i) == pytest.approx(full[i], rel=1e-9)


def test_stored_patterns_are_fixed_points_of_the_field():
    patterns = random_patterns(4, 16, seed=12)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    for pattern in patterns:
        np.testing.assert_array_equal(sign(model.field(pattern)), pattern)


@pytest.mark.parametrize("mode", ["async", "sync"])
def test_retrieval_matches_dense_am_step_for_step(mode):
    """The same dynamics module, the same trajectory, the same result.

    Sizes follow tests/test_interaction_tt.py: D = 16 makes the leave-one-out
    overlap a sum of 15 terms, and K = 3 keeps the field away from exact ties,
    so the two models see identical signs and the comparison is not
    tie-dependent.
    """
    from src.dynamics.base import get_dynamics

    patterns = random_patterns(3, 16, seed=13)
    sep = Exponential(beta=0.5)
    exact, model = DenseAM(patterns, sep), EnergyMPS(patterns, sep)
    cue = corrupt(patterns[0], 4, np.random.default_rng(13))
    run = get_dynamics(mode)

    from_exact = run(exact, cue, max_sweeps=20, rng=np.random.default_rng(7))
    from_mps = run(model, cue, max_sweeps=20, rng=np.random.default_rng(7))

    np.testing.assert_array_equal(from_mps.state, from_exact.state)
    assert from_mps.n_sweeps == from_exact.n_sweeps
    assert from_mps.converged == from_exact.converged
    np.testing.assert_allclose(from_mps.energies, from_exact.energies, rtol=1e-9)


def test_delta_log_energy_agrees_with_the_field_it_is_derived_from():
    """Both express the same flip: dE = 2 sinh(beta) sigma_i h_i, up to log."""
    patterns = random_patterns(4, 12, seed=14)
    beta = 0.5
    model = EnergyMPS(patterns, Exponential(beta=beta))
    state = np.random.default_rng(14).choice([-1.0, 1.0], size=12)
    field = model.field(state)
    for i in range(12):
        # A flip lowers the energy exactly when it opposes the field, so the
        # log-domain surrogate must carry the same sign as sigma_i h_i.
        expected = state[i] * field[i]
        assert np.sign(model.delta_log_energy(state, i)) == pytest.approx(
            np.sign(expected))


# --------------------------------------------------------------------------
# 3. The SVD spectrum is the Gram-recursion oracle.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ordering", ["row", "snake"])
def test_squared_schmidt_values_are_the_gram_recursion_spectrum(ordering):
    """G^(i) = G^(i-1) . g_i with g_i = 2cosh(2 beta) on agreement, 2 else."""
    n_patterns, n_neurons, beta = 4, 9, 0.6
    patterns = random_patterns(n_patterns, n_neurons, seed=20)
    model = EnergyMPS(patterns, Exponential(beta=beta), ordering=ordering)
    permutation = model.permutation
    for cut in range(1, n_neurons):                # cut after `cut` sites
        rank = min(n_patterns, 2 ** cut, 2 ** (n_neurons - cut))
        got = normalised(model.exact_singular_values[cut - 1] ** 2, rank)
        expected = normalised(
            gram_schmidt_squared(patterns[:, permutation], beta, cut), rank)
        np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-9)


def test_the_gram_fast_path_agrees_with_the_svd():
    """spectrum_from_gram is offered as a fast path, so it must not drift."""
    patterns = random_patterns(4, 9, seed=21)
    model = EnergyMPS(patterns, Exponential(beta=0.6))
    for cut in range(1, 9):
        rank = min(4, 2 ** cut, 2 ** (9 - cut))
        np.testing.assert_allclose(
            normalised(model.spectrum_from_gram(cut), rank),
            normalised(model.exact_singular_values[cut - 1] ** 2, rank),
            rtol=1e-7, atol=1e-9,
        )


def test_beta_near_zero_makes_the_landscape_a_product_state():
    """Psi -> K, a constant, so the chain carries no correlation at all.

    The low-temperature/high-temperature ends bracket what this variant's
    entropy can mean, and they are the two places the answer is known without
    computing anything.
    """
    from scipy.linalg import hadamard

    patterns = hadamard(16).astype(float)[1:5]
    model = EnergyMPS(patterns, Exponential(beta=1e-5))
    for value in model.entropy():
        assert abs(value) < 1e-6


def test_beta_large_drives_orthogonal_patterns_to_log_k():
    """Sharp enough, the K pattern branches separate and the cut sees all of them.

    Note this is NOT variant B's "orthogonal patterns give log K at every
    bond". There the Gram is diagonal by construction and the result is exact
    at any scale; here G_left at cut i only sees agreements among the FIRST i
    neurons, so it is not diagonal and log K is a beta -> infinity limit rather
    than an identity. Pinned because the two variants look alike here and are
    not.
    """
    from scipy.linalg import hadamard

    n_neurons, n_patterns = 16, 4
    patterns = hadamard(n_neurons).astype(float)[1:1 + n_patterns]
    entropies = [max(EnergyMPS(patterns, Exponential(beta=b)).entropy())
                 for b in (0.2, 0.5, 1.0, 2.0)]
    assert entropies == sorted(entropies)
    assert entropies[-1] == pytest.approx(np.log(n_patterns), abs=1e-6)
    assert entropies[0] < np.log(n_patterns) - 0.5


def test_entropy_respects_the_log_of_the_bond_bound():
    """S_i <= log min(K, 2^i, 2^(D-i)), the counting bound on a cut."""
    n_patterns, n_neurons = 6, 9
    model = EnergyMPS(random_patterns(n_patterns, n_neurons, seed=24),
                      Exponential(beta=0.8))
    for i, value in enumerate(model.entropy()):
        cut = i + 1
        bound = np.log(min(n_patterns, 2 ** cut, 2 ** (n_neurons - cut)))
        assert value <= bound + 1e-9, f"bond {i}: {value} > {bound}"


# --------------------------------------------------------------------------
# 4. The bond dimension respects min(K, 2^i, 2^(D - i)).
# --------------------------------------------------------------------------

@pytest.mark.parametrize("ordering", ORDERINGS)
def test_bond_dimensions_respect_the_analytic_bound(ordering):
    n_patterns, n_neurons = 6, 9
    model = EnergyMPS(random_patterns(n_patterns, n_neurons, seed=30),
                      Exponential(beta=0.5), ordering=ordering)
    dims = model.bond_dims()
    assert len(dims) == n_neurons - 1
    for i, dim in enumerate(dims):
        cut = i + 1
        assert dim <= min(n_patterns, 2 ** cut, 2 ** (n_neurons - cut))


def test_the_chain_has_one_site_per_neuron_of_physical_dimension_two():
    """The structural difference from variant B, asserted rather than assumed."""
    model = EnergyMPS(random_patterns(4, 9, seed=31), Exponential(beta=0.5))
    assert model.n_neurons == 9
    assert model.train.n_sites == 9
    assert model.train.phys_dims == (2,) * 9
    assert len(model.entropy()) == 8
    assert len(model.site_entropy()) == 9


def test_a_single_pattern_is_a_product_state():
    patterns = random_patterns(1, 8, seed=32)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    assert model.bond_dims() == [1] * 7
    for value in model.entropy():
        assert value == pytest.approx(0.0, abs=1e-12)


def test_duplicated_patterns_give_finite_entropy():
    base = random_patterns(2, 8, seed=33)
    patterns = np.vstack([base, base[0]])
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    assert all(np.isfinite(v) for v in model.entropy())
    assert all(v >= -1e-12 for v in model.entropy())
    assert all(np.isfinite(v) for v in model.site_entropy())


def test_num_parameters_counts_the_train():
    model = EnergyMPS(random_patterns(4, 9, seed=34), Exponential(beta=0.5))
    assert model.num_parameters() == model.train.num_parameters()


# --------------------------------------------------------------------------
# 5. Truncation: monotone in chi and delta, exact at full rank.
# --------------------------------------------------------------------------

def test_kept_rank_is_monotone_in_chi():
    patterns = random_patterns(6, 12, seed=40)
    sep = Exponential(beta=0.5)
    widths = [max(EnergyMPS(patterns, sep, bond_dim=chi).bond_dims())
              for chi in (1, 2, 4, 6)]
    assert widths == sorted(widths)
    assert widths[0] == 1


def test_kept_rank_is_monotone_in_delta():
    patterns = random_patterns(6, 12, seed=41)
    sep = Exponential(beta=0.5)
    loose = EnergyMPS(patterns, sep, delta=0.5)
    tight = EnergyMPS(patterns, sep, delta=1e-10)
    assert tight.num_parameters() >= loose.num_parameters()
    assert sum(tight.adaptive_discarded) <= sum(loose.adaptive_discarded)
    assert tight.adaptive_chis == tight.bond_dims()


def test_chi_at_the_exact_rank_reproduces_the_energy():
    patterns = random_patterns(5, 12, seed=42)
    sep = Exponential(beta=0.5)
    exact = EnergyMPS(patterns, sep)
    full = EnergyMPS(patterns, sep, bond_dim=max(exact.bond_dims()))
    rng = np.random.default_rng(42)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=12)
        assert full.energy(state) == pytest.approx(exact.energy(state), rel=1e-8)


def test_the_energy_error_grows_as_chi_falls():
    from src.metrics.truncation import energy_error, sample_states

    patterns = random_patterns(6, 12, seed=43)
    sep = Exponential(beta=0.5)
    exact = EnergyMPS(patterns, sep)
    states = sample_states(12, 20, np.random.default_rng(43))
    errors = [energy_error(exact, EnergyMPS(patterns, sep, bond_dim=chi),
                           states)["mae"]
              for chi in (5, 3, 1)]
    assert errors[0] < errors[-1]


def test_truncation_keeps_the_exact_spectrum_for_comparison():
    """The reference the truncation error is measured against stays untouched."""
    model = EnergyMPS(random_patterns(5, 12, seed=44), Exponential(beta=0.5))
    before = [s.copy() for s in model.exact_singular_values]
    model.truncate(2)
    for kept, original in zip(model.exact_singular_values, before):
        np.testing.assert_array_equal(kept, original)
    assert max(len(s) for s in model.singular_values) <= 2


def test_entropy_after_truncation_describes_the_truncated_train():
    model = EnergyMPS(random_patterns(6, 12, seed=45), Exponential(beta=0.5))
    before = model.entropy()
    model.truncate(2)
    for bond, (value, dim) in enumerate(zip(model.entropy(), model.bond_dims())):
        assert len(model.singular_values[bond]) == dim
        assert value <= np.log(2) + 1e-12
    assert any(b > np.log(2) for b in before), "fixture must start above log 2"


def test_bond_dim_reports_the_train_not_the_request():
    model = EnergyMPS(random_patterns(5, 10, seed=46), Exponential(beta=0.5))
    model.truncate(2)
    assert model.bond_dim == 2
    model.truncate(5)                              # truncation is one-way
    assert max(model.bond_dims()) == 2
    assert model.bond_dim == 2
    assert "bond_dim=2" in repr(model)


def test_truncation_below_one_is_rejected():
    model = EnergyMPS(random_patterns(3, 8, seed=47), Exponential(beta=0.5))
    with pytest.raises(ValueError, match="chi"):
        model.truncate(0)


def test_delta_and_bond_dim_are_mutually_exclusive():
    with pytest.raises(ValueError, match="delta"):
        EnergyMPS(random_patterns(4, 8, seed=48), Exponential(beta=0.5),
                  bond_dim=2, delta=0.1)


def test_chi_max_caps_the_adaptive_width():
    with pytest.warns(UserWarning, match="chi_max"):
        model = EnergyMPS(random_patterns(8, 12, seed=49), Exponential(beta=0.5),
                          delta=1e-12, chi_max=2)
    assert max(model.bond_dims()) <= 2


# --------------------------------------------------------------------------
# 6. Ordering moves the spectrum but never the energy.
# --------------------------------------------------------------------------

def test_ordering_leaves_every_energy_invariant(mnist):
    """Permuting the sites relabels the chain; it cannot change Psi."""
    sep = Exponential(beta=0.5)
    models = {o: EnergyMPS(mnist, sep, ordering=o, ordering_seed=3)
              for o in ORDERINGS}
    rng = np.random.default_rng(50)
    for _ in range(4):
        state = rng.choice([-1.0, 1.0], size=49)
        reference = models["row"].log_partition(state)[1]
        for name, model in models.items():
            assert model.log_partition(state)[1] == pytest.approx(
                reference, rel=1e-12), name


def test_ordering_changes_the_entanglement_profile_on_mnist(mnist):
    """The point of variant A: a cut of the chain is a cut of the neurons.

    Raster and snake order differ only in how the 2-D image is threaded onto a
    1-D chain, and that alone must move the profile -- otherwise the ordering
    parameter is decorative.
    """
    sep = Exponential(beta=0.5)
    row = np.array(EnergyMPS(mnist, sep, ordering="row").entropy())
    snake = np.array(EnergyMPS(mnist, sep, ordering="snake").entropy())
    shuffled = np.array(
        EnergyMPS(mnist, sep, ordering="random", ordering_seed=3).entropy())
    assert np.linalg.norm(row - snake) > 1e-6
    assert np.linalg.norm(row - shuffled) > 1e-6


def test_ordering_is_reproducible_and_row_is_the_identity():
    np.testing.assert_array_equal(neuron_permutation(9, "row"), np.arange(9))
    np.testing.assert_array_equal(neuron_permutation(9, "snake"),
                                  [0, 1, 2, 5, 4, 3, 6, 7, 8])
    np.testing.assert_array_equal(neuron_permutation(16, "random", seed=1),
                                  neuron_permutation(16, "random", seed=1))
    assert not np.array_equal(neuron_permutation(16, "random", seed=1),
                              neuron_permutation(16, "random", seed=2))


def test_snake_column_threads_the_columns_alternately():
    """3x3 image, neuron = 3 * row + col: down column 0, up 1, down 2."""
    np.testing.assert_array_equal(neuron_permutation(9, "snake_column"),
                                  [0, 3, 6, 7, 4, 1, 2, 5, 8])


@pytest.mark.parametrize("ordering", ["snake", "snake_column"])
def test_snake_orderings_step_between_grid_neighbours(ordering):
    """Every consecutive pair of sites is horizontally or vertically adjacent."""
    side = 14
    perm = neuron_permutation(side * side, ordering)
    rows, cols = np.divmod(perm, side)
    steps = np.abs(np.diff(rows)) + np.abs(np.diff(cols))
    assert np.all(steps == 1)
    assert sorted(perm) == list(range(side * side))


def test_snake_column_is_snake_on_the_transposed_image():
    side = 5
    grid = np.arange(side * side).reshape(side, side)
    transposed = grid.T.reshape(-1)
    np.testing.assert_array_equal(
        neuron_permutation(side * side, "snake_column"),
        transposed[neuron_permutation(side * side, "snake")])


@pytest.mark.parametrize("side", [2, 3, 5, 6, 7, 14, 28])
def test_hilbert_visits_every_pixel_once(side):
    perm = neuron_permutation(side * side, "hilbert")
    assert sorted(perm) == list(range(side * side))


@pytest.mark.parametrize("side", [2, 4, 6, 8, 14, 28])
def test_hilbert_steps_between_grid_neighbours_on_an_even_side(side):
    """The generalised curve keeps unit steps whenever the side is even --
    MNIST's 28 included, which is not a power of two."""
    rows, cols = np.divmod(neuron_permutation(side * side, "hilbert"), side)
    steps = np.abs(np.diff(rows)) + np.abs(np.diff(cols))
    assert np.all(steps == 1)


@pytest.mark.parametrize("side", [4, 8, 16, 32])
def test_hilbert_on_a_power_of_two_fills_aligned_blocks_in_turn(side):
    """The defining locality of the Hilbert curve: every run of 4^k sites
    starting at a multiple of 4^k is an aligned 2^k x 2^k block."""
    rows, cols = np.divmod(neuron_permutation(side * side, "hilbert"), side)
    k = 1
    while 4 ** k <= side * side:
        block = 2 ** k
        for start in range(0, side * side, 4 ** k):
            r = rows[start:start + 4 ** k] // block
            c = cols[start:start + 4 ** k] // block
            assert np.all(r == r[0]) and np.all(c == c[0])
        k += 1


def test_hilbert_ordering_needs_a_square_image():
    with pytest.raises(ValueError, match="perfect square"):
        neuron_permutation(10, "hilbert")


def test_snake_column_needs_a_square_image():
    with pytest.raises(ValueError, match="perfect square"):
        neuron_permutation(10, "snake_column")


def test_snake_ordering_needs_a_square_image():
    with pytest.raises(ValueError, match="perfect square"):
        neuron_permutation(10, "snake")


def test_an_unknown_ordering_is_rejected():
    with pytest.raises(ValueError, match="ordering"):
        neuron_permutation(9, "diagonal")


# --------------------------------------------------------------------------
# 6b. Per-pattern weights ride on one site of each rank-1 term.
# --------------------------------------------------------------------------

def _weighted(seed=60):
    patterns = random_patterns(6, 16, seed=seed)
    log_w = np.random.default_rng(seed).normal(size=6)
    return patterns, log_w


@pytest.mark.parametrize("construction, width", [
    ("exact", {}),
    ("exact", {"bond_dim": 6}),
    ("variational", {"bond_dim": 6}),
    ("variational", {"bond_dim": 8}),
])
def test_weighted_mps_at_full_rank_matches_the_weighted_dense_energy(
        construction, width):
    patterns, log_w = _weighted()
    sep = Exponential(beta=0.4)
    model = EnergyMPS(patterns, sep, ordering="snake", log_weights=log_w,
                      construction=construction, **width)
    dense = DenseAM(patterns, sep, log_weights=log_w)
    rng = np.random.default_rng(61)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=16)
        assert model.energy(state) == pytest.approx(dense.energy(state),
                                                    rel=1e-9)
        np.testing.assert_allclose(model.field(state), dense.field(state),
                                   rtol=1e-8)


@pytest.mark.parametrize("construction, width", [
    ("exact", {}), ("variational", {"bond_dim": 3})])
def test_zero_log_weights_build_the_unweighted_mps_bit_for_bit(
        construction, width):
    patterns = random_patterns(6, 15, seed=62)   # D not a power of two
    sep = Exponential(beta=0.4)
    plain = EnergyMPS(patterns, sep, construction=construction, **width)
    zero = EnergyMPS(patterns, sep, construction=construction,
                     log_weights=np.zeros(6), **width)
    for a, b in zip(plain.train.sites, zero.train.sites):
        np.testing.assert_array_equal(a, b)
    assert plain.log_scale == zero.log_scale


# --------------------------------------------------------------------------
# 7. Glauber: T -> 0 is deterministic descent, and runs are seed-reproducible.
# --------------------------------------------------------------------------

def test_glauber_at_zero_temperature_reaches_the_deterministic_fixed_point():
    """Outcome equality, not step-for-step: run_glauber draws an acceptance
    variate per visit that run_async does not, so their rng streams diverge
    even though every accepted move is the same one.
    """
    patterns = random_patterns(3, 16, seed=60)
    sep = Exponential(beta=0.5)
    model = EnergyMPS(patterns, sep)
    cue = corrupt(patterns[0], 3, np.random.default_rng(60))

    descent = run_async(model, cue, max_sweeps=20, rng=np.random.default_rng(1))
    cold = run_glauber(model, cue, max_sweeps=20, rng=np.random.default_rng(1),
                       temperature=1e-9)
    np.testing.assert_array_equal(cold.state, descent.state)
    assert cold.converged


def test_glauber_at_zero_temperature_never_raises_the_energy():
    patterns = random_patterns(4, 16, seed=61)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 6, np.random.default_rng(61))
    result = run_glauber(model, cue, max_sweeps=20,
                         rng=np.random.default_rng(2), temperature=1e-9)
    energies = np.array(result.energies)
    tolerance = 1e-9 * np.abs(energies).max()
    assert np.all(np.diff(energies) <= tolerance)


def test_glauber_is_reproducible_per_seed():
    patterns = random_patterns(4, 16, seed=62)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 6, np.random.default_rng(62))
    kwargs = dict(max_sweeps=10, temperature=1.0, temperature_final=0.01)
    a = run_glauber(model, cue, rng=np.random.default_rng(5), **kwargs)
    b = run_glauber(model, cue, rng=np.random.default_rng(5), **kwargs)
    c = run_glauber(model, cue, rng=np.random.default_rng(6), **kwargs)
    np.testing.assert_array_equal(a.state, b.state)
    assert len(a.energies) == len(b.energies)
    np.testing.assert_allclose(a.energies, b.energies, rtol=1e-12)
    # A different seed gives a different trajectory: a different length, or the
    # same length and different energies. Comparing elementwise alone would
    # raise rather than fail when the two runs converge after different sweeps.
    assert (len(a.energies) != len(c.energies)
            or not np.allclose(a.energies, c.energies)), \
        "a new seed must move the run"


def test_the_incremental_site_order_sweep_agrees_with_the_per_neuron_one():
    """local_sweep keeps the environments cached at O(chi^2) per site.

    The right environments are built once and never invalidated -- flipping
    site k touches only sites <= k -- so a sweep is O(D chi^2) rather than the
    O(D^2 chi^2) of rebuilding per neuron. At T -> 0 both routes are pure
    descent, so they must reach the same fixed point despite visiting the
    neurons in a different order.
    """
    patterns = random_patterns(3, 16, seed=65)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 3, np.random.default_rng(65))
    per_neuron = run_glauber(model, cue, max_sweeps=20,
                             rng=np.random.default_rng(3), temperature=1e-9)
    incremental = run_glauber(model, cue, max_sweeps=20,
                              rng=np.random.default_rng(3), temperature=1e-9,
                              site_order=True)
    np.testing.assert_array_equal(incremental.state, per_neuron.state)


def test_a_deterministic_local_sweep_agrees_with_an_async_sweep():
    """local_sweep(temperature=None) is the same rule src.dynamics.sign applies."""
    patterns = random_patterns(3, 16, seed=66)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    state = corrupt(patterns[0], 5, np.random.default_rng(66))
    swept, n_changed = model.local_sweep(state)
    assert n_changed == int((swept != state).sum())
    # Every site now sits at the spin its own field prefers, given the rest.
    np.testing.assert_array_equal(sign(model.field(swept)), swept)


def test_a_warm_glauber_run_explores_where_a_cold_one_does_not():
    """The temperature knob has to do something, or the schedule is decorative."""
    patterns = random_patterns(4, 16, seed=63)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 6, np.random.default_rng(63))
    cold = run_glauber(model, cue, max_sweeps=10, rng=np.random.default_rng(9),
                       temperature=1e-9)
    warm = run_glauber(model, cue, max_sweeps=10, rng=np.random.default_rng(9),
                       temperature=5.0, schedule="constant")
    assert np.max(np.array(warm.energies)) > np.max(np.array(cold.energies))


@pytest.mark.parametrize("schedule", ["constant", "linear", "geometric"])
def test_every_schedule_runs_and_ends_at_the_final_temperature(schedule):
    from src.dynamics.glauber import temperature_at

    temps = [temperature_at(schedule, 1.0, 0.01, sweep, 10) for sweep in range(10)]
    assert temps[0] == pytest.approx(1.0)
    if schedule == "constant":
        assert all(t == pytest.approx(1.0) for t in temps)
    else:
        assert temps[-1] < temps[0]
        assert all(a >= b for a, b in zip(temps, temps[1:]))


def test_glauber_refuses_a_model_without_a_log_domain_energy():
    """DenseAM has no delta_log_energy, and a silent fallback would lie."""
    patterns = random_patterns(3, 12, seed=64)
    model = DenseAM(patterns, Exponential(beta=0.5))
    with pytest.raises(TypeError, match="delta_log_energy"):
        run_glauber(model, patterns[0], max_sweeps=2,
                    rng=np.random.default_rng(0), temperature=1.0)


# --------------------------------------------------------------------------
# Structural guards, mirroring tests/test_interaction_tt.py.
# --------------------------------------------------------------------------

def test_polynomial_separation_is_refused():
    with pytest.raises(NotImplementedError, match="Exponential"):
        EnergyMPS(random_patterns(3, 8, seed=70), Polynomial(order=2))


def test_patterns_that_are_not_spins_are_refused():
    with pytest.raises(ValueError, match=r"\+-1"):
        EnergyMPS(np.array([[0.5, -1.0], [1.0, 1.0]]), Exponential(beta=0.5))


def test_patterns_that_are_not_two_dimensional_are_refused():
    with pytest.raises(ValueError, match="2-D"):
        EnergyMPS(np.array([1.0, -1.0, 1.0]), Exponential(beta=0.5))


def test_a_state_of_the_wrong_shape_is_rejected():
    model = EnergyMPS(random_patterns(3, 8, seed=71), Exponential(beta=0.5))
    with pytest.raises(ValueError, match="shape"):
        model.energy(np.ones(7))


def test_out_of_range_bond_and_site_are_reported_clearly():
    model = EnergyMPS(random_patterns(3, 8, seed=72), Exponential(beta=0.5))
    with pytest.raises(IndexError, match="bond must be in"):
        model.entropy(7)                           # bonds are 0..6
    with pytest.raises(IndexError, match="site must be in"):
        model.site_entropy(8)                      # sites are 0..7


def test_draw_returns_a_diagram():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    model = EnergyMPS(random_patterns(3, 8, seed=73), Exponential(beta=0.5))
    try:
        figure = model.draw(show_inds=False, return_fig=True)
        assert isinstance(figure, plt.Figure)
        assert len(figure.axes) > 0
    finally:
        plt.close("all")


def test_the_builder_never_materialises_more_than_a_core():
    """Do not build anything larger than (K, 2, K): D = 196 must stay cheap."""
    patterns = random_patterns(10, 196, seed=74)
    train, log_scale = neuron_mps(patterns, beta=0.5)
    assert train.n_sites == 196
    assert train.phys_dims == (2,) * 196
    assert all(a.size <= 10 * 2 * 10 for a in train.sites)
    assert log_scale == pytest.approx(196 * 0.5)

"""Variant B: the interaction tensor as a tensor train."""

import numpy as np
import pytest

from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential, Polynomial
from src.energy.tensorized.interaction_tt import InteractionTT
from src.patterns import get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


def random_patterns(n_patterns, n_neurons, seed):
    return get_patterns("random", n_patterns=n_patterns,
                        n_neurons=n_neurons, seed=seed)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_energy_matches_dense_am_exactly(order):
    patterns = random_patterns(3, 12, seed=0)
    sep = Polynomial(order=order)
    exact, model = DenseAM(patterns, sep), InteractionTT(patterns, sep)
    rng = np.random.default_rng(order)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=12)
        assert model.energy(state) == pytest.approx(exact.energy(state), rel=1e-9)


def test_order_two_energy_matches_on_the_letters_fixture(letters):
    sep = Polynomial(order=2)
    exact, model = DenseAM(letters, sep), InteractionTT(letters, sep)
    for state in letters:
        assert model.energy(state) == pytest.approx(exact.energy(state), rel=1e-9)


def test_sites_are_interaction_slots_not_neurons():
    """The train has `order` sites of physical dimension N -- not N sites."""
    model = InteractionTT(random_patterns(4, 9, seed=1), Polynomial(order=3))
    assert model.n_neurons == 9
    assert model.train.n_sites == 3
    assert model.train.phys_dims == (9,) * 3


def test_num_parameters_counts_the_train_not_the_patterns():
    model = InteractionTT(random_patterns(4, 9, seed=2), Polynomial(order=3))
    assert model.num_parameters() == model.train.num_parameters()
    # The train is LARGER than the pattern matrix it encodes.
    assert model.num_parameters() > 4 * 9


def test_exact_spectrum_is_recorded_at_construction():
    model = InteractionTT(random_patterns(4, 9, seed=3), Polynomial(order=4))
    assert len(model.exact_singular_values) == 3
    assert len(model.singular_values) == 3


def test_a_state_of_the_wrong_shape_is_rejected():
    model = InteractionTT(random_patterns(3, 8, seed=4), Polynomial(order=2))
    with pytest.raises(ValueError, match="shape"):
        model.energy(np.ones(7))


def test_exponential_separation_is_refused():
    with pytest.raises(NotImplementedError, match="Polynomial"):
        InteractionTT(random_patterns(3, 8, seed=5), Exponential(beta=0.5))


def test_rectified_polynomial_is_refused():
    with pytest.raises(NotImplementedError, match="rectified"):
        InteractionTT(random_patterns(3, 8, seed=6),
                      Polynomial(order=2, rectified=True))


def test_order_one_is_refused():
    with pytest.raises(ValueError, match="order"):
        InteractionTT(random_patterns(3, 8, seed=7), Polynomial(order=1))


def test_patterns_that_are_not_spins_are_refused():
    """Review Focus 1: a clear message, not a failure inside an einsum."""
    with pytest.raises(ValueError, match=r"\+-1"):
        InteractionTT(np.array([[0.5, -1.0], [1.0, 1.0]]), Polynomial(order=2))


def test_patterns_that_are_not_two_dimensional_are_refused():
    """Review Focus 1, the other half."""
    with pytest.raises(ValueError, match="2-D"):
        InteractionTT(np.array([1.0, -1.0, 1.0]), Polynomial(order=2))


@pytest.mark.parametrize("order", [2, 3, 4])
def test_field_matches_dense_am_exactly(order):
    """The leave-one-out field, the one the EnergyModel contract specifies."""
    patterns = random_patterns(3, 12, seed=10)
    sep = Polynomial(order=order)
    exact, model = DenseAM(patterns, sep), InteractionTT(patterns, sep)
    rng = np.random.default_rng(order)
    for _ in range(3):
        state = rng.choice([-1.0, 1.0], size=12)
        # atol as well as rtol: a field component can legitimately be zero,
        # where a relative tolerance alone is not defined.
        np.testing.assert_allclose(model.field(state), exact.field(state),
                                   rtol=1e-9, atol=1e-9)


def test_field_at_one_neuron_agrees_with_the_full_field(letters):
    model = InteractionTT(letters, Polynomial(order=2))
    full = model.field(letters[0])
    for i in range(letters.shape[1]):
        assert model.field(letters[0], i) == pytest.approx(full[i], rel=1e-9)


def test_gradient_exceeds_the_field_by_the_diagonal_self_term():
    """The distinction is asserted, so it cannot silently rot."""
    patterns = random_patterns(3, 10, seed=11)
    model = InteractionTT(patterns, Polynomial(order=2))
    state = np.random.default_rng(11).choice([-1.0, 1.0], size=10)
    # At order 2, -dE/dx_j - h_j = 2 * T_jj * x_j = 2 * K * x_j.
    np.testing.assert_allclose(
        model.gradient(state) - model.field(state), 2 * 3 * state, atol=1e-9
    )


def test_stored_patterns_are_fixed_points_of_the_field(letters):
    """The retrieval property the field exists to support [Krotov & Hopfield 2016]."""
    from src.energy.base import sign

    model = InteractionTT(letters, Polynomial(order=2))
    for pattern in letters:
        np.testing.assert_array_equal(sign(model.field(pattern)), pattern)


def gram_spectrum(patterns, order, bond):
    """Squared Schmidt values at bond k (1-based).

    The nonzero eigenvalues of G^(k) G^(n-k), with G^(k)_{mu nu} =
    (xi^mu . xi^nu)^k. The product of two positive-semidefinite matrices is NOT
    symmetric, so eigvals is the right call (eigvalsh would be wrong); its
    eigenvalues are real and non-negative here.
    """
    gram = patterns @ patterns.T
    product = (gram ** bond) @ (gram ** (order - bond))
    evals = np.clip(np.linalg.eigvals(product).real, 0.0, None)
    return np.sort(evals)[::-1]


def top(values, rank):
    """The `rank` largest values, descending, zero-padded."""
    values = np.sort(np.asarray(values, dtype=float))[::-1]
    out = np.zeros(rank)
    take = min(rank, values.size)
    out[:take] = values[:take]
    return out


def test_bond_dims_and_entropy_profile_have_one_entry_per_bond():
    model = InteractionTT(random_patterns(4, 9, seed=20), Polynomial(order=4))
    assert len(model.bond_dims()) == 3
    assert len(model.entropy()) == 3
    assert len(model.site_entropy()) == 4          # one per site, not per bond
    assert all(s >= -1e-12 for s in model.entropy())
    assert all(s >= -1e-12 for s in model.site_entropy())


def test_entropy_at_a_bond_agrees_with_the_profile():
    model = InteractionTT(random_patterns(4, 9, seed=21), Polynomial(order=4))
    profile = model.entropy()
    for bond, value in enumerate(profile):
        assert model.entropy(bond) == pytest.approx(value)
    site_profile = model.site_entropy()
    for site, value in enumerate(site_profile):
        assert model.site_entropy(site) == pytest.approx(value)


@pytest.mark.parametrize("order", [3, 4])
def test_squared_schmidt_values_are_the_gram_matrix_spectrum(order):
    """4, the analytic check on the whole construction."""
    n_patterns, n_neurons = 4, 6
    patterns = random_patterns(n_patterns, n_neurons, seed=22)
    model = InteractionTT(patterns, Polynomial(order=order))
    for bond in range(1, order):                   # 1-based spec bond index
        rank = min(n_patterns, n_neurons ** bond, n_neurons ** (order - bond))
        got = top(model.exact_singular_values[bond - 1] ** 2, rank)
        expected = top(gram_spectrum(patterns, order, bond), rank)
        np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-7)


def test_orthogonal_patterns_give_maximal_entropy_at_every_bond():
    """G^(k) = N^k I, so all Schmidt values are equal."""
    from scipy.linalg import hadamard

    n_neurons, n_patterns = 8, 4
    patterns = hadamard(n_neurons).astype(float)[:n_patterns]
    assert np.all(np.isin(patterns, (-1.0, 1.0)))
    np.testing.assert_allclose(patterns @ patterns.T,
                               n_neurons * np.eye(n_patterns))
    model = InteractionTT(patterns, Polynomial(order=4))
    for value in model.entropy():
        assert value == pytest.approx(np.log(n_patterns), abs=1e-9)


def test_a_single_pattern_is_a_product_state():
    """Review Focus 5: K = 1 means bond dimension 1 and zero entropy."""
    patterns = random_patterns(1, 8, seed=23)
    sep = Polynomial(order=3)
    model = InteractionTT(patterns, sep)
    assert model.bond_dims() == [1, 1]
    for value in model.entropy():
        assert value == pytest.approx(0.0, abs=1e-12)
    state = np.random.default_rng(23).choice([-1.0, 1.0], size=8)
    assert model.energy(state) == pytest.approx(
        DenseAM(patterns, sep).energy(state), rel=1e-9
    )


def test_duplicated_patterns_give_finite_entropy():
    """Review Focus 3: rank-deficient Gram, zero Schmidt values, no NaN."""
    base = random_patterns(2, 8, seed=24)
    patterns = np.vstack([base, base[0]])          # pattern 0 stored twice
    model = InteractionTT(patterns, Polynomial(order=3))
    profile = model.entropy()
    assert all(np.isfinite(value) for value in profile)
    assert all(value >= -1e-12 for value in profile)
    assert all(np.isfinite(value) for value in model.site_entropy())


def test_out_of_range_bond_and_site_are_reported_clearly():
    """Review Focus 4: a message naming the range, not a raw IndexError."""
    model = InteractionTT(random_patterns(3, 8, seed=25), Polynomial(order=3))
    with pytest.raises(IndexError, match="bond must be in"):
        model.entropy(2)                           # bonds are 0 and 1
    with pytest.raises(IndexError, match="bond must be in"):
        model.entropy(-1)
    with pytest.raises(IndexError, match="site must be in"):
        model.site_entropy(3)                      # sites are 0, 1, 2


def test_truncation_lowers_the_bond_dimensions():
    model = InteractionTT(random_patterns(5, 10, seed=30), Polynomial(order=4))
    assert max(model.bond_dims()) == 5
    model.truncate(2)
    assert max(model.bond_dims()) <= 2
    assert model.bond_dim == 2


def test_bond_dim_at_construction_truncates():
    model = InteractionTT(random_patterns(5, 10, seed=31),
                          Polynomial(order=4), bond_dim=2)
    assert max(model.bond_dims()) <= 2


def test_truncation_at_or_above_the_current_bond_dimension_is_a_no_op():
    """Review Focus 2: no crash, no growth, no change to the energy."""
    patterns = random_patterns(3, 10, seed=32)
    model = InteractionTT(patterns, Polynomial(order=3))
    before_dims = model.bond_dims()
    state = np.random.default_rng(32).choice([-1.0, 1.0], size=10)
    before_energy = model.energy(state)
    model.truncate(max(before_dims) + 5)
    assert model.bond_dims() == before_dims
    assert model.energy(state) == pytest.approx(before_energy, rel=1e-9)


def test_truncation_keeps_the_exact_spectrum_for_comparison():
    model = InteractionTT(random_patterns(5, 10, seed=33), Polynomial(order=3))
    exact = [s.copy() for s in model.exact_singular_values]
    model.truncate(2)
    for kept, original in zip(model.exact_singular_values, exact):
        np.testing.assert_array_equal(kept, original)
    assert max(len(s) for s in model.singular_values) <= 2


def test_truncation_error_and_energy_error_grow_as_chi_falls():
    """The exact spectrum is what makes discarded weight reportable."""
    from src.metrics.truncation import energy_error, sample_states, truncation_error

    patterns = random_patterns(6, 12, seed=34)
    sep = Polynomial(order=3)
    exact = InteractionTT(patterns, sep)
    states = sample_states(12, 20, np.random.default_rng(34))
    spectrum = exact.exact_singular_values[0]

    errors, discarded = [], []
    for chi in (5, 3, 1):
        truncated = InteractionTT(patterns, sep, bond_dim=chi)
        errors.append(energy_error(exact, truncated, states)["mae"])
        discarded.append(truncation_error(spectrum, chi))
    # Discarded weight is monotone in chi by construction; the energy error is
    # monotone in expectation, so only the endpoints are asserted.
    assert discarded == sorted(discarded)
    assert all(error > 0 for error in errors)
    assert errors[0] < errors[-1]


def test_truncation_below_one_is_rejected():
    model = InteractionTT(random_patterns(3, 8, seed=35), Polynomial(order=3))
    with pytest.raises(ValueError, match="chi"):
        model.truncate(0)


def test_draw_returns_a_diagram():
    """draw() is exercised headless: the default macOS backend would block."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    model = InteractionTT(random_patterns(3, 8, seed=36), Polynomial(order=3))
    try:
        # quimb's draw() shows the figure and returns None unless asked for it;
        # return_fig is what makes the call assertable rather than merely silent.
        figure = model.draw(show_inds=False, return_fig=True)
        assert isinstance(figure, plt.Figure)
        assert len(figure.axes) > 0
    finally:
        plt.close("all")


def test_entropy_after_truncation_describes_the_truncated_train():
    """chi retained values can carry at most log(chi) of entropy.

    Regression: tt_round records each bond's spectrum before discarding, so a
    naive implementation reports the UNtruncated entropy after truncate() --
    silently answering a question about an object that no longer exists.
    """
    model = InteractionTT(random_patterns(6, 12, seed=37), Polynomial(order=3))
    before = model.entropy()
    model.truncate(2)
    for bond, (value, dim) in enumerate(zip(model.entropy(), model.bond_dims())):
        assert len(model.singular_values[bond]) == dim
        assert value <= np.log(2) + 1e-12, f"bond {bond}: {value} > log 2"
    assert any(b > np.log(2) for b in before), "fixture must start above log 2"


def test_untruncated_retrieval_matches_dense_am_step_for_step():
    """The same dynamics, the same trajectory, same result.

    Sizes are chosen so that no field component can be zero, which makes the
    comparison exact rather than tie-dependent: with D = 16 the leave-one-out
    overlap sums 15 terms and is therefore odd, and with K = 3 the field is a
    sum of three odd numbers, hence odd, hence never zero. Both models see the
    same signs, and with the same rng they visit neurons in the same order.
    """
    from src.dynamics.asynchronous import run_async
    from src.patterns import corrupt

    patterns = random_patterns(3, 16, seed=40)
    sep = Polynomial(order=2)
    exact, model = DenseAM(patterns, sep), InteractionTT(patterns, sep)
    cue = corrupt(patterns[0], 4, np.random.default_rng(40))

    from_exact = run_async(exact, cue, max_sweeps=20, rng=np.random.default_rng(7))
    from_train = run_async(model, cue, max_sweeps=20, rng=np.random.default_rng(7))

    np.testing.assert_array_equal(from_train.state, from_exact.state)
    assert from_train.n_sweeps == from_exact.n_sweeps
    assert from_train.converged == from_exact.converged
    np.testing.assert_allclose(from_train.energies, from_exact.energies, rtol=1e-9)


def test_truncation_degrades_retrieval_rather_than_breaking_it():
    """chi below K is lossy but still runs the dynamics to a fixed point."""
    from src.dynamics.asynchronous import run_async
    from src.patterns import corrupt

    patterns = random_patterns(4, 16, seed=41)
    model = InteractionTT(patterns, Polynomial(order=2), bond_dim=1)
    cue = corrupt(patterns[0], 4, np.random.default_rng(41))
    result = run_async(model, cue, max_sweeps=20, rng=np.random.default_rng(8))
    assert result.state.shape == (16,)
    assert np.all(np.isin(result.state, (-1.0, 1.0)))


def single_slot_field(model, state, slot):
    """The leave-one-out field as if only `slot` carried the open leg, times n.

    The single-slot shortcut is wrong in general: it is exact when the coupling
    tensor is symmetric under permuting its slots, which truncation destroys.
    """
    from src.tn.contract import environments

    field = np.empty(model.n_neurons)
    for j in range(model.n_neurons):
        held_out = state.copy()
        held_out[j] = 0.0
        lefts, rights = environments(model.train, held_out)
        site = model.train.sites[slot]
        contribution = np.einsum("ap,pjq,qb->j", lefts[slot], site, rights[slot])
        field[j] = model.order * contribution[j]
    return field


def test_truncated_field_sums_over_slots_rather_than_scaling_one():
    """After truncation the train is not slot-symmetric.

    Regression: replacing the sum over open-leg positions with n * (one slot)
    leaves every untruncated test green, because slot symmetry makes the two
    identical there. Only a truncated train separates them.
    """
    patterns = random_patterns(6, 12, seed=50)
    model = InteractionTT(patterns, Polynomial(order=3), bond_dim=2)
    state = np.random.default_rng(50).choice([-1.0, 1.0], size=12)
    field = model.field(state)

    for slot in range(model.train.n_sites):
        shortcut = single_slot_field(model, state, slot)
        relative = np.linalg.norm(field - shortcut) / np.linalg.norm(field)
        assert relative > 1e-6, (
            f"slot {slot}: the shortcut matched the field (relative {relative:g}), "
            "so the sum over slots is not being taken"
        )


def test_the_shortcut_is_exact_at_full_bond_dimension():
    """The other half: untruncated, slot symmetry makes the two agree.

    This is why the truncated case above is the only one that can catch the
    missing sum -- stated as a test so the reason is not merely asserted.
    """
    patterns = random_patterns(6, 12, seed=50)
    model = InteractionTT(patterns, Polynomial(order=3))
    state = np.random.default_rng(50).choice([-1.0, 1.0], size=12)
    for slot in range(model.train.n_sites):
        np.testing.assert_allclose(
            single_slot_field(model, state, slot), model.field(state),
            rtol=1e-9, atol=1e-9,
        )


def test_field_error_shrinks_as_the_bond_dimension_rises():
    """Truncation degrades the field smoothly towards the exact one."""
    patterns = random_patterns(6, 12, seed=51)
    sep = Polynomial(order=3)
    exact = DenseAM(patterns, sep)
    state = np.random.default_rng(51).choice([-1.0, 1.0], size=12)
    reference = exact.field(state)

    errors = [
        np.linalg.norm(InteractionTT(patterns, sep, bond_dim=chi).field(state)
                       - reference)
        for chi in (1, 3, 6)
    ]
    assert errors[0] > errors[-1]
    assert errors[-1] == pytest.approx(0.0, abs=1e-8)   # chi = K is exact


def test_bond_dim_reports_the_train_not_the_request():
    """Truncation is one-way, so bond_dim must describe the train that exists.

    Regression: recording the argument made a chi sweep -- the experiment spec
    section 9 plans -- label every row with the chi it asked for while the train
    stayed at the smallest chi ever requested, so the rows all described the
    same object under three different names.
    """
    model = InteractionTT(random_patterns(5, 10, seed=52), Polynomial(order=3))
    model.truncate(2)
    assert model.bond_dim == 2

    model.truncate(5)                       # cannot undo an earlier truncation
    assert max(model.bond_dims()) == 2
    assert model.bond_dim == 2, "bond_dim must not claim a width the train lost"
    assert "bond_dim=2" in repr(model)


def test_a_chi_sweep_must_rebuild_rather_than_re_truncate():
    """The honest way to sweep chi: a fresh model per point.

    Pinned because the failure it guards against is silent -- re-truncating one
    model upwards yields identical numbers under different labels.
    """
    patterns = random_patterns(5, 10, seed=53)
    sep = Polynomial(order=3)
    rebuilt = [InteractionTT(patterns, sep, bond_dim=chi) for chi in (1, 3, 5)]
    assert [m.bond_dim for m in rebuilt] == [1, 3, 5]
    assert [max(m.bond_dims()) for m in rebuilt] == [1, 3, 5]
    # Distinct objects, so distinct entropies -- not three labels on one train.
    centre = [m.entropy(0) for m in rebuilt]
    assert centre[0] < centre[-1]


def test_delta_selects_adaptive_compression():
    """delta compresses to an error target; bond_dim to a width."""
    patterns = random_patterns(8, 16, seed=60)
    model = InteractionTT(patterns, Polynomial(order=4), delta=0.1)
    assert model.delta == 0.1
    assert model.adaptive_chis == model.bond_dims()
    assert len(model.adaptive_discarded) == len(model.bond_dims())


def test_a_smaller_delta_keeps_more(the_same_patterns=None):
    patterns = random_patterns(8, 16, seed=61)
    loose = InteractionTT(patterns, Polynomial(order=4), delta=0.5)
    tight = InteractionTT(patterns, Polynomial(order=4), delta=0.01)
    assert tight.num_parameters() >= loose.num_parameters()
    assert sum(tight.adaptive_discarded) <= sum(loose.adaptive_discarded)


def test_delta_and_bond_dim_are_mutually_exclusive():
    """Two different compression policies; asking for both is a mistake."""
    patterns = random_patterns(4, 16, seed=62)
    with pytest.raises(ValueError, match="delta"):
        InteractionTT(patterns, Polynomial(order=3), bond_dim=2, delta=0.1)


def test_adaptive_energy_tracks_the_exact_model_at_a_tight_delta():
    patterns = random_patterns(4, 16, seed=63)
    sep = Polynomial(order=3)
    exact = InteractionTT(patterns, sep)
    tight = InteractionTT(patterns, sep, delta=1e-10)
    state = np.random.default_rng(63).choice([-1.0, 1.0], size=16)
    assert tight.energy(state) == pytest.approx(exact.energy(state), rel=1e-6)


def test_chi_max_caps_the_adaptive_width():
    patterns = random_patterns(8, 16, seed=64)
    with pytest.warns(UserWarning, match="chi_max"):
        model = InteractionTT(patterns, Polynomial(order=3), delta=1e-12,
                              chi_max=2)
    assert max(model.bond_dims()) <= 2

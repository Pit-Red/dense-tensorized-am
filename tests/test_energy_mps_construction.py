"""EnergyMPS(construction="variational"): the chi-train without the K-train.

The exact path (the default, construction="exact") is the oracle wherever it
is feasible. The variational path must keep every public behaviour -- energy
scale, log_scale, fields, dynamics, entropy accessors -- and differ only in
how the train at bond chi is reached. See src.tn.sum_of_products.
"""

import numpy as np
import pytest

from src.dynamics.local import run_local
from src.energy.separation import Exponential
from src.energy.tensorized.energy_mps import EnergyMPS
from src.patterns import corrupt, get_patterns
from src.tn.sum_of_products import log_overlap


def random_patterns(n_patterns, n_neurons, seed):
    return get_patterns("random", n_patterns=n_patterns,
                        n_neurons=n_neurons, seed=seed)


def fidelity(a, b):
    _, ab = log_overlap(a, b)
    _, aa = log_overlap(a, a)
    _, bb = log_overlap(b, b)
    return float(np.exp(ab - 0.5 * (aa + bb)))


def variational(patterns, beta, chi, **kwargs):
    return EnergyMPS(patterns, Exponential(beta=beta), bond_dim=chi,
                     construction="variational", **kwargs)


def test_the_default_construction_is_the_exact_one():
    model = EnergyMPS(random_patterns(4, 9, seed=0), Exponential(beta=0.5))
    assert model.construction == "exact"
    assert model.exact_singular_values is not None


@pytest.mark.parametrize("ordering", ["row", "snake", "random"])
def test_at_full_rank_the_energies_are_the_exact_ones(ordering):
    patterns = random_patterns(6, 16, seed=1)
    exact = EnergyMPS(patterns, Exponential(beta=0.5), ordering=ordering)
    model = variational(patterns, 0.5, chi=8, ordering=ordering)
    rng = np.random.default_rng(0)
    for sigma in [*patterns, *rng.choice([-1.0, 1.0], size=(5, 16))]:
        np.testing.assert_allclose(model.log_energy(sigma)[1],
                                   exact.log_energy(sigma)[1], rtol=1e-10)
    assert model.log_scale == exact.log_scale


@pytest.mark.parametrize("chi", [2, 4, 8])
def test_below_full_rank_it_is_at_least_as_faithful_as_truncation(chi):
    patterns = random_patterns(40, 25, seed=2)
    beta = 0.3
    exact = EnergyMPS(patterns, Exponential(beta=beta))
    truncated = EnergyMPS(patterns, Exponential(beta=beta), bond_dim=chi)
    model = variational(patterns, beta, chi)
    assert (fidelity(model.train, exact.train)
            >= fidelity(truncated.train, exact.train) - 1e-9)
    assert max(model.bond_dims()) <= chi


@pytest.fixture(scope="module")
def mnist():
    """A regime the chi-train approximates well: fidelity ~0.99 at chi=8.

    Agreement between two approximations is only a meaningful demand where
    both are close to the exact memory. Under heavy truncation the 2-norm
    problem has many near-equivalent local optima and the two paths -- and
    two batch orders -- land on different ones.
    """
    try:
        return get_patterns("mnist", n_patterns=12, n_neurons=49, seed=0)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"MNIST unavailable: {exc}")


def test_the_stored_patterns_keep_their_energies_to_truncation_accuracy(mnist):
    truncated = EnergyMPS(mnist, Exponential(beta=0.5), bond_dim=8)
    model = variational(mnist, 0.5, chi=8)
    for sigma in mnist:
        a = truncated.log_energy(sigma)[1]
        b = model.log_energy(sigma)[1]
        assert abs(a - b) < 0.1


def test_retrieval_quality_matches_the_truncated_exact_path(mnist):
    """Statistics, not endpoints: near-ties in the local rule make single
    endpoints sensitive to any perturbation of the energy, and the truncated
    exact path does not reproduce the exact model's endpoints either."""
    truncated = EnergyMPS(mnist, Exponential(beta=0.5), bond_dim=8)
    model = variational(mnist, 0.5, chi=8)
    rng = np.random.default_rng(0)
    overlaps = {"truncated": [], "variational": []}
    for xi in mnist:
        cue = corrupt(xi, 5, rng)
        for name, m in (("truncated", truncated), ("variational", model)):
            overlaps[name].append(run_local(m, cue).state @ xi / xi.size)
    assert abs(np.mean(overlaps["truncated"])
               - np.mean(overlaps["variational"])) < 0.05


def test_the_batch_order_seed_is_reproducible_and_nearly_irrelevant(mnist):
    a = variational(mnist, 0.5, chi=8, construction_seed=0, n_sweeps=10)
    b = variational(mnist, 0.5, chi=8, construction_seed=0, n_sweeps=10)
    c = variational(mnist, 0.5, chi=8, construction_seed=1, n_sweeps=10)
    for x, y in zip(a.train.sites, b.train.sites):
        np.testing.assert_array_equal(x, y)
    assert fidelity(a.train, c.train) > 1 - 1e-6


def test_the_exact_spectrum_is_not_claimed():
    model = variational(random_patterns(10, 9, seed=5), 0.5, chi=3)
    assert model.exact_singular_values is None
    assert len(model.entropy()) == 8
    assert all(np.isfinite(model.entropy()))


def test_relative_error_is_the_true_error():
    patterns = random_patterns(20, 12, seed=6)
    beta = 0.4
    exact = EnergyMPS(patterns, Exponential(beta=beta))
    model = variational(patterns, beta, chi=3, n_sweeps=20)
    dense_exact = exact.train.to_dense()
    dense = model.train.to_dense()
    expected = np.sqrt(((dense_exact - dense) ** 2).sum()
                       / (dense_exact ** 2).sum())
    np.testing.assert_allclose(model.relative_error(), expected, rtol=1e-4)


def test_variational_needs_a_bond_dim():
    with pytest.raises(ValueError, match="bond_dim"):
        EnergyMPS(random_patterns(4, 9, seed=7), Exponential(beta=0.5),
                  construction="variational")


def test_variational_and_delta_are_exclusive():
    with pytest.raises(ValueError, match="delta"):
        EnergyMPS(random_patterns(4, 9, seed=7), Exponential(beta=0.5),
                  delta=1e-3, construction="variational")


def test_an_unknown_construction_is_rejected():
    with pytest.raises(ValueError, match="construction"):
        EnergyMPS(random_patterns(4, 9, seed=7), Exponential(beta=0.5),
                  bond_dim=2, construction="magic")


@pytest.mark.parametrize("beta", [0.25, 2.0])
def test_large_k_is_finite_and_never_builds_the_k_train(beta):
    patterns = random_patterns(3000, 196, seed=8)
    model = variational(patterns, beta, chi=8, n_sweeps=1)
    assert max(model.bond_dims()) <= 8
    assert all(np.all(np.isfinite(a)) for a in model.train.sites)
    sgn, log_abs = model.log_energy(patterns[0])
    assert sgn == -1.0 and np.isfinite(log_abs)
    assert np.all(np.isfinite(model.field(patterns[0])))


def test_progress_is_opt_in(capsys):
    patterns = random_patterns(20, 9, seed=9)
    variational(patterns, 0.5, chi=3)
    assert capsys.readouterr().err == ""
    variational(patterns, 0.5, chi=3, progress=True)
    assert "sweeps" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Adaptive widths: variational with a cutoff instead of a bond_dim.
# --------------------------------------------------------------------------

def adaptive(patterns, beta, cutoff, chi_max=32, **kwargs):
    return EnergyMPS(patterns, Exponential(beta=beta), cutoff=cutoff,
                     chi_max=chi_max, construction="variational", **kwargs)


def test_a_narrow_start_does_not_trap_the_widths():
    """The cutoff is judged on the projected centre, which only sees what the
    current bonds can hold -- so a narrow train looks compressible at every
    bond while missing more of Phi. On this case, grown from chi=4 the sweeps
    stall at chi=5 and 19.5% error; started at chi_max and pruned, 14.1%."""
    patterns = get_patterns("mnist", n_patterns=80, n_neurons=196,
                            seed=0)[:, 84:108]
    model = adaptive(patterns, 0.5, cutoff=1e-3, chi_max=16, n_sweeps=8)
    assert model.relative_error() < 0.17


def test_a_cutoff_needs_a_chi_max():
    with pytest.raises(ValueError, match="chi_max"):
        EnergyMPS(random_patterns(4, 9, seed=7), Exponential(beta=0.5),
                  cutoff=1e-3, construction="variational")


def test_a_tiny_cutoff_reproduces_the_exact_train():
    patterns = random_patterns(8, 10, seed=8)
    exact = EnergyMPS(patterns, Exponential(beta=0.5))
    model = adaptive(patterns, 0.5, cutoff=1e-14)
    assert fidelity(model.train, exact.train) > 1 - 1e-10
    assert model.log_scale == exact.log_scale


def test_a_cutoff_lets_each_bond_choose_its_width():
    patterns = random_patterns(30, 12, seed=9)
    patterns[:, :4] = 1.0
    model = adaptive(patterns, 0.5, cutoff=1e-4)
    assert model.bond_dims()[:4] == [1] * 4
    assert max(model.bond_dims()) > 4
    assert model.adaptive_chis == model.bond_dims()
    # Fractions of the weight at each bond, unlike the exact path's absolute
    # adaptive_discarded -- so a different name.
    assert model.adaptive_discarded is None
    assert len(model.discarded_fraction) == 11
    assert np.all(np.asarray(model.discarded_fraction) <= 1e-4)


def test_chi_max_caps_the_adaptive_width():
    model = adaptive(random_patterns(40, 12, seed=10), 0.5, cutoff=0.0,
                     chi_max=3)
    assert max(model.bond_dims()) <= 3


def test_relative_error_holds_for_the_adaptive_construction():
    patterns = random_patterns(20, 12, seed=11)
    exact = EnergyMPS(patterns, Exponential(beta=0.4))
    model = adaptive(patterns, 0.4, cutoff=1e-3)
    dense_exact = exact.train.to_dense()
    expected = np.sqrt(((dense_exact - model.train.to_dense()) ** 2).sum()
                       / (dense_exact ** 2).sum())
    np.testing.assert_allclose(model.relative_error(), expected, rtol=1e-4)


def test_cutoff_needs_the_variational_construction():
    with pytest.raises(ValueError, match="cutoff"):
        EnergyMPS(random_patterns(4, 9, seed=7), Exponential(beta=0.5),
                  cutoff=1e-3)


def test_cutoff_and_bond_dim_are_exclusive():
    with pytest.raises(ValueError, match="cutoff"):
        EnergyMPS(random_patterns(4, 9, seed=7), Exponential(beta=0.5),
                  bond_dim=2, cutoff=1e-3, construction="variational")

"""CircleMPS: the energy MPS read with the circle feature map."""

import numpy as np
import pytest

from src.energy.circle_am import CircleAM
from src.energy.separation import Exponential
from src.energy.tensorized.circle_mps import CircleMPS
from src.energy.tensorized.energy_mps import EnergyMPS

K, D, BETA = 6, 9, 0.6


@pytest.fixture(params=["binary", "grey"])
def patterns(request):
    rng = np.random.default_rng(0)
    if request.param == "binary":
        return rng.choice([-1.0, 1.0], size=(K, D))
    return rng.uniform(-1.0, 1.0, size=(K, D))


def exact(patterns, ordering="snake"):
    return CircleMPS(patterns, Exponential(beta=BETA), ordering=ordering)


def test_exact_train_has_the_oracle_energy(patterns):
    rng = np.random.default_rng(1)
    model, oracle = exact(patterns), CircleAM(patterns, BETA)
    for s in rng.uniform(-1, 1, size=(5, D)):
        sgn, log_abs = model.log_partition(s)
        assert sgn == 1.0
        np.testing.assert_allclose(log_abs, oracle.log_psi(s)[0], rtol=1e-10)


def test_exact_sweep_matches_the_oracle_sweep(patterns):
    rng = np.random.default_rng(2)
    model, oracle = exact(patterns), CircleAM(patterns, BETA)
    starts = rng.uniform(-1, 1, size=(4, D))
    got, _ = model.batch_sweep(starts)
    want, _ = oracle.batch_sweep(starts, order=model.permutation)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_local_sweep_is_one_row_of_batch_sweep(patterns):
    rng = np.random.default_rng(3)
    model = exact(patterns)
    starts = rng.uniform(-1, 1, size=(3, D))
    batch, _ = model.batch_sweep(starts)
    for row, start in zip(batch, starts):
        single, _ = model.local_sweep(start)
        np.testing.assert_allclose(single, row, atol=1e-12)


def test_corners_agree_with_energy_mps_and_the_first_sign_matches():
    rng = np.random.default_rng(4)
    pats = rng.choice([-1.0, 1.0], size=(K, D))
    circle = exact(pats)
    binary = EnergyMPS(pats, Exponential(beta=BETA), ordering="snake")
    starts = rng.choice([-1.0, 1.0], size=(6, D))
    for s in starts:
        np.testing.assert_allclose(circle.energy(s), binary.energy(s),
                                   rtol=1e-10)
    first = circle.permutation[0]
    grey, _ = circle.batch_sweep(starts)
    spins, _ = binary.batch_sweep(starts)
    np.testing.assert_array_equal(np.where(grey[:, first] >= 0, 1.0, -1.0),
                                  spins[:, first])


def test_variational_at_full_width_is_exact_for_grey_memories():
    rng = np.random.default_rng(5)
    pats = rng.uniform(-1, 1, size=(K, D))
    model = CircleMPS(pats, Exponential(beta=BETA), ordering="snake",
                      construction="variational", bond_dim=K, n_sweeps=4)
    assert model.relative_error() < 1e-6
    s = rng.uniform(-1, 1, size=D)
    np.testing.assert_allclose(model.log_partition(s)[1],
                               CircleAM(pats, BETA).log_psi(s)[0], rtol=1e-8)


def test_a_heavily_truncated_train_still_sweeps_inside_the_box():
    rng = np.random.default_rng(6)
    pats = rng.uniform(-1, 1, size=(20, 16))
    model = CircleMPS(pats, Exponential(beta=1.5), ordering="snake",
                      construction="variational", bond_dim=2, n_sweeps=2)
    states = rng.uniform(-1, 1, size=(10, 16))
    for _ in range(5):
        states, _ = model.batch_sweep(states)
    assert np.all(np.isfinite(states))
    assert states.min() >= -1.0 and states.max() <= 1.0


def test_binary_reading_is_refused_where_it_has_no_meaning(patterns):
    model = exact(patterns)
    with pytest.raises(NotImplementedError):
        model.field(np.zeros(D))
    with pytest.raises(NotImplementedError):
        model.local_sweep(np.zeros(D), temperature=1.0,
                          rng=np.random.default_rng(0))


def test_rejects_values_outside_the_unit_interval():
    with pytest.raises(ValueError):
        CircleMPS(np.full((2, D), 1.2), Exponential(beta=BETA))
    model = exact(np.ones((2, D)))
    with pytest.raises(ValueError):
        model.batch_sweep(np.full((1, D), 1.1))


def test_energy_mps_still_refuses_grey_memories():
    with pytest.raises(ValueError):
        EnergyMPS(np.full((2, D), 0.5), Exponential(beta=BETA))

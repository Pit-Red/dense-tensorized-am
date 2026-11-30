"""The shared-init builder must reproduce the direct EnergyMPS build."""

import numpy as np
import pytest

from src.energy.separation import Exponential
from src.energy.tensorized.energy_mps import EnergyMPS
from src.generative.model import build_init, compress
from src.patterns import get_patterns


def patterns(k=12, d=16, seed=0):
    return get_patterns("random", n_patterns=k, n_neurons=d, seed=seed)


def assert_same_train(a, b):
    assert a.train.bond_dims() == b.train.bond_dims()
    for x, y in zip(a.train.sites, b.train.sites):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("cutoff", [None, 1e-3])
def test_compress_of_a_shared_init_equals_the_direct_build(cutoff):
    p = patterns()
    init = build_init(p, 0.5, 4, ordering="snake")
    via = compress(p, 0.5, init, chi_max=4, cutoff=cutoff, ordering="snake",
                   n_sweeps=5)
    width = ({"bond_dim": 4} if cutoff is None
             else {"cutoff": cutoff, "chi_max": 4})
    direct = EnergyMPS(p, Exponential(beta=0.5), construction="variational",
                       ordering="snake", n_sweeps=5, **width)
    assert_same_train(via, direct)


def test_no_cutoff_is_the_uniform_width_baseline():
    p = patterns()
    model = compress(p, 0.5, build_init(p, 0.5, 4), chi_max=4, n_sweeps=3)
    assert max(model.bond_dims()) == 4 and model.cutoff is None


def test_an_init_wider_than_the_width_is_rejected():
    p = patterns()
    with pytest.raises(ValueError, match="init"):
        compress(p, 0.5, build_init(p, 0.5, 6), chi_max=4)


def test_init_needs_the_variational_construction():
    p = patterns()
    with pytest.raises(ValueError, match="init"):
        EnergyMPS(p, Exponential(beta=0.5), init=build_init(p, 0.5, 4))

import pytest

from src.generative.config import ExperimentConfig
from src.generative.twins import check_energy, check_twins
from tests.generative.test_config import body


def mps(**overrides):
    return ExperimentConfig.from_dict(body(**overrides))


def dense(**overrides):
    d = body(**{"model.type": "dense_am", **overrides})
    d["grid"].update({"chi_maxs": [None], "cutoffs": [None]})
    return ExperimentConfig.from_dict(d)


def test_matching_twins_pass():
    check_twins(mps(), dense())
    check_energy(mps(), dense())


def test_a_different_weight_alpha_fails_both_checks():
    with pytest.raises(ValueError, match="weight_alpha"):
        check_energy(mps(**{"model.weight_alpha": 1.0}), dense())
    with pytest.raises(ValueError, match="weight_alpha"):
        check_twins(mps(**{"model.weight_alpha": 1.0}), dense())


@pytest.mark.parametrize("override, match", [
    ({"data.n_neurons": 25}, "data"),
    ({"generation.n_samples": 7}, "generation"),
    ({"descent.max_sweeps": 3}, "descent"),
    ({"model.ordering": "random"}, "ordering"),
])
def test_twin_check_names_what_differs(override, match):
    with pytest.raises(ValueError, match=match):
        check_twins(mps(), dense(**override))


def test_ordering_is_not_part_of_the_energy():
    check_energy(mps(), dense(**{"model.ordering": "random"}))


def test_the_dense_twin_must_cover_every_mps_point():
    d = body(**{"model.type": "dense_am"})
    d["grid"].update({"chi_maxs": [None], "cutoffs": [None], "seeds": [0]})
    with pytest.raises(ValueError, match="seed 1"):
        check_twins(mps(), ExperimentConfig.from_dict(d))


def test_the_roles_must_be_mps_then_dense():
    with pytest.raises(ValueError, match="dense_am"):
        check_twins(mps(), mps())

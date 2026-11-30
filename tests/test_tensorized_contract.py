"""One contract suite for every tensorized energy representation.

While a variant is a stub, its constructor raises NotImplementedError and the
behavioural tests are xfail. When you implement a variant, DELETE its entry from
STUBBED: a strict XPASS failure is the reminder that the marker is now stale.

Each variant is exercised with the separation function it can represent -- see
CONTRACT_SEPARATION. The contract is the INTERFACE, not the F: a suite-wide
Polynomial would have tested only that energy_mps refuses it.
"""

import inspect

import numpy as np
import pytest

from src.energy.base import EnergyModel
from src.energy.separation import Exponential, Polynomial
from src.energy.tensorized import TENSORIZED_MODELS
from src.energy.tensorized.base import TensorizedEnergy
from src.patterns import get_patterns

STUBBED = {"pattern_mps"}

MODEL_NAMES = sorted(TENSORIZED_MODELS)

# Which separation function each variant is exercised with. The variants are
# not interchangeable in F and never claimed to be: interaction_tt expands
# F(a) = a^n and refuses anything else, while energy_mps factorises
# exp(beta xi . sigma) over neurons and refuses anything else. What the contract
# requires is that each one implements the SAME INTERFACE on the F it supports,
# so the separation is a per-model fixture rather than a suite-wide constant.
DEFAULT_SEPARATION = Polynomial(order=2)
CONTRACT_SEPARATION = {"energy_mps": Exponential(beta=0.5)}


def separation_for(name):
    return CONTRACT_SEPARATION.get(name, DEFAULT_SEPARATION)


STUB_REASON = "tensorized variant is a stub"

# The behavioural tests below are parametrized over this rather than over
# MODEL_NAMES, so the strict xfail applies only while a variant is a stub. An
# implemented variant is simply required to pass; a stale marker shows up as a
# strict XPASS failure, which is the reminder to shrink STUBBED.
BEHAVIOURAL = [
    pytest.param(name, marks=pytest.mark.xfail(
        raises=NotImplementedError, strict=True, reason=STUB_REASON))
    if name in STUBBED else pytest.param(name)
    for name in MODEL_NAMES
]


@pytest.fixture
def letters():
    return get_patterns("letters")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_is_registered_and_subclasses_the_interface(name):
    cls = TENSORIZED_MODELS[name]
    assert issubclass(cls, TensorizedEnergy)
    assert issubclass(cls, EnergyModel)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_constructor_signature_is_uniform(name):
    """Every variant is built the same way, so the runner can dispatch blindly."""
    params = list(inspect.signature(TENSORIZED_MODELS[name].__init__).parameters)
    assert params[:4] == ["self", "patterns", "separation", "bond_dim"]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_module_docstring_cites_its_source(name):
    """The mathematics and its citation live in the docstring."""
    doc = inspect.getmodule(TENSORIZED_MODELS[name]).__doc__ or ""
    assert len(doc) > 200, "the module docstring must state the construction"
    assert "[" in doc and "]" in doc, "the module docstring must carry a citation tag"


@pytest.mark.parametrize("name", sorted(STUBBED))
def test_stub_raises_not_implemented(name, letters):
    with pytest.raises(NotImplementedError):
        TENSORIZED_MODELS[name](letters, separation_for(name), bond_dim=4)


@pytest.mark.parametrize("name", BEHAVIOURAL)
def test_energy_matches_dense_am_at_full_bond_dimension(name, letters):
    """Untruncated, a tensorized energy must reproduce DenseAM exactly."""
    from src.energy.dense_am import DenseAM

    sep = separation_for(name)
    exact = DenseAM(letters, sep)
    model = TENSORIZED_MODELS[name](letters, sep, bond_dim=None)
    rng = np.random.default_rng(0)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=25)
        assert model.energy(state) == pytest.approx(exact.energy(state), rel=1e-8)


@pytest.mark.parametrize("name", BEHAVIOURAL)
def test_field_matches_dense_am_at_full_bond_dimension(name, letters):
    from src.energy.dense_am import DenseAM

    sep = separation_for(name)
    exact = DenseAM(letters, sep)
    model = TENSORIZED_MODELS[name](letters, sep, bond_dim=None)
    state = letters[0]
    np.testing.assert_allclose(model.field(state), exact.field(state), rtol=1e-8)


@pytest.mark.parametrize("name", BEHAVIOURAL)
def test_entropy_profile_has_one_value_per_bond(name, letters):
    model = TENSORIZED_MODELS[name](letters, separation_for(name), bond_dim=4)
    profile = model.entropy()
    assert len(profile) == len(model.bond_dims())
    assert all(s >= -1e-12 for s in profile)


@pytest.mark.parametrize("name", BEHAVIOURAL)
def test_truncation_lowers_the_bond_dimensions(name, letters):
    model = TENSORIZED_MODELS[name](letters, separation_for(name), bond_dim=None)
    before = max(model.bond_dims())
    model.truncate(2)
    assert max(model.bond_dims()) <= 2 <= before

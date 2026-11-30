"""The pattern matrix compressed as an MPS (stub, not implemented).

Keeps E(sigma) = - sum_mu F(xi^mu . sigma) [Krotov & Hopfield 2016] and
compresses Xi (K x D) as an MPS over the neurons with physical dimension
K [Schollwöck 2011, section 4.5]. F stays outside the network, so its
entropy describes pattern correlations, not the energy landscape.
"""

from src.energy.tensorized.base import TensorizedEnergy


class PatternMPS(TensorizedEnergy):
    """The K x D pattern matrix, compressed to an MPS of bond dimension chi."""

    def __init__(self, patterns, separation, bond_dim=None):
        raise NotImplementedError(
            "PatternMPS is a stub: see the module docstring."
        )

    def energy(self, sigma):
        raise NotImplementedError

    def field(self, sigma, i=None):
        raise NotImplementedError

    def num_parameters(self):
        raise NotImplementedError

    def entropy(self, bond=None):
        raise NotImplementedError

    def site_entropy(self, site=None):
        raise NotImplementedError

    def bond_dims(self):
        raise NotImplementedError

    def truncate(self, chi):
        raise NotImplementedError

    def draw(self, **kwargs):
        raise NotImplementedError

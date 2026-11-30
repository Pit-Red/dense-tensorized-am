"""The interface shared by every tensor-network representation of the energy.

A TensorizedEnergy is an EnergyModel stored as a tensor network, so it
also exposes its entanglement [Vidal 2003; Schollwöck 2011] and its bond
dimensions [Eisert et al. 2010].
"""

from abc import abstractmethod

from src.energy.base import EnergyModel


class TensorizedEnergy(EnergyModel):
    """An EnergyModel whose energy is carried by a tensor network."""

    bond_dim = None

    @abstractmethod
    def entropy(self, bond=None):
        """Bipartite entanglement entropy (natural log).

        Args:
            bond: which bond, or None for the whole profile.

        Returns:
            A float when bond is given, otherwise one float per bond.
        """

    @abstractmethod
    def site_entropy(self, site=None):
        """Single-site entanglement entropy (natural log).

        Args:
            site: which site, or None for the whole profile.

        Returns:
            A float when site is given, otherwise a list of floats.
        """

    @abstractmethod
    def bond_dims(self):
        """The current bond dimensions, as a list."""

    @abstractmethod
    def truncate(self, chi):
        """Compress the network to bond dimension chi, in place.

        Truncation keeps the chi largest singular values at each bond
        [Schollwöck 2011 section 4.5]; the discarded weight is what
        src.metrics.truncation.truncation_error measures.
        """

    @abstractmethod
    def draw(self, **kwargs):
        """Draw the tensor network (quimb's diagram)."""

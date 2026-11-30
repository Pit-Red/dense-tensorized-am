"""The many-body interaction tensor of a polynomial DenseAM as a tensor train.

For F(a) = a^n [Krotov & Hopfield 2016] the energy is

    E(sigma) = - sum_{i1..in} T_{i1...in} sigma_{i1} ... sigma_{in},
    T_{i1...in} = sum_mu xi_{i1}^mu ... xi_{in}^mu,

the higher-order generalisation of Hopfield's W_ij [Hopfield 1982], with
every index (diagonal included) over all D neurons. T is stored as a
tensor train [Oseledets 2011] over the n interaction slots: n sites of
physical dimension D. A bipartition therefore splits slots, not neurons.
Only non-rectified Polynomial separation is supported.

The squared Schmidt values at bond k are the nonzero eigenvalues of
G^(k) G^(n-k), G^(k)_{mu nu} = (xi^mu . xi^nu)^k, so the entropy depends
only on the pattern Gram matrix (it is invariant under neuron
permutations) and S_k <= log K [Vidal 2003; Eisert et al. 2010]. The
exact train has bond K and is larger than the pattern matrix.

field() is the leave-one-out field of the EnergyModel contract;
gradient() is the raw -dE/dsigma (src.tn.contract).
"""

import numpy as np

from src.energy.separation import Polynomial
from src.energy.tensorized.base import TensorizedEnergy
from src.tn.contract import contract_state, environments, loo_field, open_leg_sum
from src.tn.delta_mps import interaction_train
from src.metrics.entropy import entropy_from_schmidt
from src.tn.tt_round import (compress_adaptive, site_reduced_density,
                             tt_round)


class InteractionTT(TensorizedEnergy):
    """The interaction tensor T as a tensor train of bond dimension chi."""

    def __init__(self, patterns, separation, bond_dim=None, delta=None,
                 chi_max=None):
        """Build the exact train from the patterns, then optionally truncate.

        Args:
            patterns: (K, D) array of +-1 spins.
            separation: a non-rectified Polynomial of order >= 2.
            bond_dim: truncate every bond to at most this, or None for exact.
            delta: compress to this relative error instead, each bond choosing
                its own width (src.tn.tt_round.compress_adaptive). Excludes
                bond_dim.
            chi_max: cap on the adaptive width (delta only).

        Raises:
            NotImplementedError: for any separation but a non-rectified
                Polynomial.
            ValueError: for invalid patterns, an order below 2, or both
                bond_dim and delta.
        """
        if bond_dim is not None and delta is not None:
            raise ValueError(
                "give bond_dim or delta, not both: a fixed width and an error "
                f"target are different compression policies (got "
                f"bond_dim={bond_dim}, delta={delta})"
            )
        patterns = np.asarray(patterns, dtype=float)
        if patterns.ndim != 2:
            raise ValueError(f"patterns must be 2-D (K, D), got {patterns.shape}")
        if not np.all(np.isin(patterns, (-1.0, 1.0))):
            raise ValueError("patterns must contain only +-1 entries")
        if not isinstance(separation, Polynomial):
            raise NotImplementedError(
                "InteractionTT expands F(a) = a^n, so it needs a Polynomial "
                f"separation; got {separation!r}"
            )
        if separation.rectified:
            raise NotImplementedError(
                "InteractionTT cannot represent a rectified polynomial: "
                "max(a, 0)^n is not a polynomial in a, so it admits no "
                "finite coupling tensor"
            )
        if separation.order < 2:
            raise ValueError(
                f"InteractionTT needs order >= 2 to have a bond, got {separation.order}"
            )

        self.patterns = patterns
        self.separation = separation
        self.order = separation.order
        self.n_patterns, self.n_neurons = patterns.shape

        self.train, self.exact_singular_values = tt_round(
            interaction_train(patterns, self.order)
        )
        self.singular_values = [s.copy() for s in self.exact_singular_values]
        self.bond_dim = None
        self.delta = delta
        self.chi_max = chi_max
        self.adaptive_chis = None
        self.adaptive_discarded = None
        if bond_dim is not None:
            self.truncate(bond_dim)
        elif delta is not None:
            # normalize=False: the train is a coupling tensor, so restoring a
            # norm the truncation removed would rescale every energy.
            self.train, self.adaptive_discarded, self.adaptive_chis = (
                compress_adaptive(self.train, delta=delta, chi_max=chi_max,
                                  normalize=False))
            self.train, self.singular_values = tt_round(self.train)
            self.bond_dim = max(self.bond_dims())

    def energy(self, sigma):
        """E(sigma) = - sum_{i1..in} T_{i1..in} sigma_{i1} ... sigma_{in}."""
        sigma = self._check_state(sigma)
        return -contract_state(self.train, sigma)

    def num_parameters(self):
        """The number of floats stored in the train."""
        return self.train.num_parameters()

    def field(self, sigma, i=None):
        """The leave-one-out local field.

        Args:
            sigma: (D,) spin configuration.
            i: neuron index, or None for every neuron.

        Returns:
            A float when i is given, otherwise a (D,) array.
        """
        sigma = self._check_state(sigma)
        if i is None:
            return loo_field(self.train, sigma)
        held_out = sigma.copy()
        held_out[i] = 0.0
        lefts, rights = environments(self.train, held_out)
        return float(open_leg_sum(self.train, lefts, rights)[i])

    def gradient(self, sigma):
        """The raw -dE/dsigma, without the leave-one-out exclusion.

        At order 2 and full bond it differs from field() by 2 K sigma_j.

        Args:
            sigma: (D,) spin configuration.

        Returns:
            A (D,) array.
        """
        sigma = self._check_state(sigma)
        lefts, rights = environments(self.train, sigma)
        return open_leg_sum(self.train, lefts, rights)

    def bond_dims(self):
        """The current bond dimensions, bond 1 first. Length order - 1."""
        return self.train.bond_dims()

    def entropy(self, bond=None):
        """Entanglement entropy across a cut of interaction slots, natural log.

        Bond 0 is the cut after the first slot [Vidal 2003; Schollwöck 2011,
        section 4.1]; bounded by log K.

        Args:
            bond: which bond, or None for the whole profile.

        Returns:
            A float when bond is given, otherwise a list of order - 1 floats.
        """
        if bond is None:
            return [entropy_from_schmidt(s) for s in self.singular_values]
        n_bonds = len(self.singular_values)
        if not 0 <= bond < n_bonds:
            raise IndexError(f"bond must be in [0, {n_bonds - 1}], got {bond}")
        return entropy_from_schmidt(self.singular_values[bond])

    def site_entropy(self, site=None):
        """Single-slot entanglement entropy (one slot against the rest).

        Natural log, from the (D, D) reduced density matrix [Schollwöck 2011,
        section 4.4].

        Args:
            site: which site, or None for the whole profile.

        Returns:
            A float when site is given, otherwise a list of order floats.
        """
        if site is None:
            return [self.site_entropy(k) for k in range(self.train.n_sites)]
        n_sites = self.train.n_sites
        if not 0 <= site < n_sites:
            raise IndexError(f"site must be in [0, {n_sites - 1}], got {site}")
        rho = site_reduced_density(self.train, site)
        evals = np.clip(np.linalg.eigvalsh(rho), 0.0, None)
        return entropy_from_schmidt(np.sqrt(evals))

    def truncate(self, chi):
        """Compress every bond to at most chi, in place.

        Keeps the largest singular values [Schollwöck 2011, section 4.5].
        exact_singular_values is kept, so the discarded weight stays
        reportable. Truncation is one-way: a larger chi later is a no-op, so
        bond_dim reports the train that exists. Build a fresh model per chi.

        Args:
            chi: the bond-dimension cap, at least 1.

        Returns:
            self.

        Raises:
            ValueError: if chi < 1.
        """
        chi = int(chi)
        if chi < 1:
            raise ValueError(f"chi must be at least 1, got {chi}")
        self.train, self.singular_values = tt_round(self.train, chi=chi)
        self.bond_dim = max(self.bond_dims())
        return self

    def draw(self, **kwargs):
        """Draw the train with quimb's tensor-network diagram.

        quimb's 'lpr' layout expects the end tensors without their
        dimension-1 open bonds, so those axes are dropped first.
        """
        import quimb.tensor as qtn

        arrays = [a.copy() for a in self.train.sites]
        arrays[0] = arrays[0][0]               # (D, bond)
        arrays[-1] = arrays[-1][:, :, 0]       # (bond, D)
        return qtn.MatrixProductState(arrays, shape="lpr").draw(**kwargs)

    def __repr__(self):
        policy = (f"delta={self.delta}" if self.delta is not None
                  else f"bond_dim={self.bond_dim}")
        return (f"InteractionTT(n_patterns={self.n_patterns}, "
                f"n_neurons={self.n_neurons}, order={self.order}, {policy})")

"""The DenseAM energy as an MPS over the D neurons.

Exponential DenseAM [Demircigil et al. 2017], F(a) = exp(beta a) / beta:

    Psi(sigma) = sum_mu exp(beta xi^mu . sigma)
    E(sigma)   = -Psi(sigma) / beta

The exponent splits over neurons, so Psi is an exact MPS [Fannes et al. 1992;
Oseledets 2011] with D sites, physical dimension 2 and bond dimension K
(src.tn.neuron_mps). A cut of this chain is a cut of the neurons, so the
entanglement profile depends on `ordering`; the energy does not. Only
Exponential separation is supported.

Construction: "exact" builds the bond-K train and truncates it;
"variational" reaches bond chi directly, linear in K
(src.tn.sum_of_products), and with `cutoff` lets every bond choose its own
width.

Numerics: terms reach exp(beta D), so Psi is never formed; contractions
accumulate a log scale. energy() may overflow above beta D ~ 709, as
Exponential.sum_F does; log_energy() and log_partition() never do.

Field: with site i left open, Psi(+1) - Psi(-1) = 2 sinh(beta) h_i, so
field() equals DenseAM's leave-one-out field exactly and the dynamics in
src.dynamics drive this model unchanged.
"""

import numpy as np

from src.energy.base import descent_choice
from src.energy.separation import Exponential
from src.energy.tensorized.base import TensorizedEnergy
from src.metrics.entropy import entropy_from_schmidt
from src.tn.log_contract import (collapse_site, feature_map,
                                 local_log_values, log_contract,
                                 open_site_values, rescale,
                                 scaled_environments)
from src.tn.neuron_mps import (log_squared_norm, neuron_mps,
                               neuron_permutation)
from src.tn.core import TensorTrain
from src.tn.sum_of_products import (batched_round, grow_right, squared_norm,
                                    two_site_compress, variational_compress,
                                    weighted_local_vectors)
from src.tn.tt_round import compress_adaptive, site_reduced_density, tt_round

# float64 dies around exp(+-709). The canonicalisation sweeps square the train's
# norm, so the guard is placed on log ||Psi_hat||^2 with a little headroom.
MAX_LOG_SQUARED_NORM = 700.0

CONSTRUCTIONS = ("exact", "variational")
# The variational path's default batch: chi, but never so small that the
# rounding count K / batch_size dominates the run (chi = 1 would round K times).
MIN_DEFAULT_BATCH = 16


def _rescale_rows(matrix):
    """Divide each row by its largest magnitude (zero rows kept)."""
    peak = np.abs(matrix).max(axis=1, keepdims=True)
    peak[peak == 0.0] = 1.0
    return matrix / peak


class EnergyMPS(TensorizedEnergy):
    """The energy tensor over D neurons, as an MPS of bond dimension chi."""

    def __init__(self, patterns, separation, bond_dim=None, delta=None,
                 chi_max=None, ordering="row", ordering_seed=0,
                 construction="exact", batch_size=None, n_sweeps=20,
                 construction_seed=0, progress=False, cutoff=None,
                 init=None, log_weights=None):
        """Build the MPS from the patterns, at full rank or compressed.

        Args:
            patterns: (K, D) array of +-1 spins.
            separation: an Exponential separation; beta is read from it.
            bond_dim: truncate every bond to at most this, or None for exact.
            delta: compress to this relative error instead, each bond choosing
                its own width (src.tn.tt_round.compress_adaptive). Excludes
                bond_dim.
            chi_max: cap on the adaptive width (delta or cutoff only).
            ordering: "row", "snake", "snake_column", "hilbert" or "random"
                (src.tn.neuron_mps.neuron_permutation).
            ordering_seed: seed for the "random" ordering.
            construction: "exact" (bond-K train, then truncation; the only
                route to exact_singular_values) or "variational"
                (src.tn.sum_of_products).
            batch_size: variational; patterns per rounding, default
                max(bond_dim, MIN_DEFAULT_BATCH).
            n_sweeps: variational; at most this many refinement sweeps,
                stopping once the kept weight gains less than 1e-6.
            construction_seed: variational; seeds the batch order.
            progress: variational; show tqdm bars.
            cutoff: variational, instead of bond_dim: the fraction of squared
                weight each bond may discard. Needs chi_max: rounding starts at
                chi_max and two-site sweeps prune each bond to the cutoff.
            init: variational; a precomputed stage-1 train
                (src.generative.model.build_init) to start from.
            log_weights: (K,) per-pattern log weights, or None
                (src.energy.pattern_weights).

        Raises:
            NotImplementedError: for any separation but Exponential.
            ValueError: for invalid patterns, D < 2, an unknown ordering or
                construction, an inconsistent combination of bond_dim, delta,
                cutoff and chi_max, or a beta * D outside float64's reach.
        """
        if bond_dim is not None and delta is not None:
            raise ValueError(
                "give bond_dim or delta, not both: a fixed width and an error "
                f"target are different compression policies (got "
                f"bond_dim={bond_dim}, delta={delta})"
            )
        if init is not None and construction != "variational":
            raise ValueError(
                "init is a precomputed variational starting train; it needs "
                "construction='variational'")
        if construction not in CONSTRUCTIONS:
            raise ValueError(
                f"Unknown construction: {construction!r}. Choose one of "
                f"{list(CONSTRUCTIONS)}.")
        if construction == "variational" and delta is not None:
            raise ValueError(
                "the variational construction compresses to a fixed bond_dim; "
                f"an error target delta={delta} needs construction='exact'")
        if cutoff is not None and bond_dim is not None:
            raise ValueError(
                "give bond_dim or cutoff, not both: a fixed width and a "
                f"per-bond cutoff are different compression policies (got "
                f"bond_dim={bond_dim}, cutoff={cutoff})")
        if cutoff is not None and chi_max is None:
            raise ValueError(
                f"cutoff={cutoff} needs a chi_max: the adaptive train starts "
                "at chi_max and prunes down to the cutoff")
        if cutoff is not None and construction != "variational":
            raise ValueError(
                f"cutoff={cutoff} is the variational construction's error "
                "target; construction='exact' takes delta")
        if construction == "variational" and bond_dim is None and cutoff is None:
            raise ValueError(
                "the variational construction needs a bond_dim or a cutoff: at "
                "full rank there is nothing to avoid, so use "
                "construction='exact'")
        patterns = np.asarray(patterns, dtype=float)
        if patterns.ndim != 2:
            raise ValueError(f"patterns must be 2-D (K, D), got {patterns.shape}")
        self._check_patterns(patterns)
        if not isinstance(separation, Exponential):
            raise NotImplementedError(
                "EnergyMPS factorises exp(beta xi . sigma) over neurons, so it "
                f"needs an Exponential separation; got {separation!r}. "
                "Polynomial separation would need the phi(sigma) = (1, sigma) "
                "embedding, which is a TODO in src.tn.neuron_mps."
            )

        self.patterns = patterns
        self.separation = separation
        self.log_weights = (None if log_weights is None
                            else np.asarray(log_weights, dtype=float))
        if self.log_weights is not None and \
                self.log_weights.shape != (len(patterns),):
            raise ValueError(
                f"log_weights must have one entry per pattern, shape "
                f"({len(patterns)},); got {self.log_weights.shape}")
        self.beta = float(separation.beta)
        self.n_patterns, self.n_neurons = patterns.shape
        self.ordering = ordering
        self.ordering_seed = int(ordering_seed)
        self.permutation = neuron_permutation(self.n_neurons, ordering,
                                              seed=self.ordering_seed)
        # Where each NEURON sits on the chain, the inverse map. field() and
        # delta_log_energy() are indexed by neuron; the train is indexed by site.
        self.site_of = np.argsort(self.permutation)
        self.construction = construction
        self.construction_seed = int(construction_seed)
        self.kept_weight = None
        self.delta = delta
        self.chi_max = chi_max
        self.adaptive_chis = None
        self.adaptive_discarded = None
        self.cutoff = cutoff
        self.discarded_fraction = None
        if construction == "variational":
            self._build_variational(bond_dim, batch_size, n_sweeps, progress,
                                    init=init)
            return
        self._check_representable()

        train, self.log_scale = neuron_mps(patterns, self.beta, self.permutation,
                                           log_weights=self.log_weights)
        self.train, self.exact_singular_values = tt_round(train)
        self.singular_values = [s.copy() for s in self.exact_singular_values]
        self.bond_dim = None
        if bond_dim is not None:
            self.truncate(bond_dim)
        elif delta is not None:
            # normalize=False, as in InteractionTT: the train carries an energy
            # scale, so restoring a norm the truncation removed would rescale
            # every energy.
            self.train, self.adaptive_discarded, self.adaptive_chis = (
                compress_adaptive(self.train, delta=delta, chi_max=chi_max,
                                  normalize=False))
            self.train, self.singular_values = tt_round(self.train)
            self.bond_dim = max(self.bond_dims())

    def _check_representable(self):
        """Refuse a (beta, D) pair whose canonicalisation would leave float64.

        log ||Psi_hat||^2 = log(sum_{mu nu} G) + D log(1 + e^{-4 beta}),
        between log K and 2 log K + D log 2. Checking it names the failure
        instead of leaving silent zeros from the QR sweep.
        """
        log_norm = log_squared_norm(self.patterns, self.beta,
                                    log_weights=self.log_weights)
        if not np.isfinite(log_norm) or abs(log_norm) > MAX_LOG_SQUARED_NORM:
            raise ValueError(
                f"beta={self.beta} at D={self.n_neurons} puts log||Psi||^2 at "
                f"{log_norm:.1f}, outside float64's reach ({MAX_LOG_SQUARED_NORM}); "
                "lower beta or D. See src.tn.neuron_mps for the bound."
            )

    def _check_patterns(self, patterns):
        """+-1 only: the one-hot reading needs binary memories."""
        if not np.all(np.isin(patterns, (-1.0, 1.0))):
            raise ValueError("patterns must contain only +-1 entries")

    def _unit_vectors(self):
        """(u, site_log_norm) for the variational construction, site order."""
        return weighted_local_vectors(self.patterns, self.beta,
                                      self.permutation,
                                      log_weights=self.log_weights)

    def _build_variational(self, chi, batch_size, n_sweeps, progress=False,
                           init=None):
        """The train at bond chi, without the bond-K train or its K x K Gram.

        Compresses Phi, the sum of K unit product states, and multiplies the
        per-site norm back in, so the result follows the exact path's
        convention (Psi / exp(D beta), log_scale = D beta). The
        representability check is applied to the result.
        exact_singular_values stays None.
        """
        adaptive = self.cutoff is not None
        chi = int(self.chi_max) if adaptive else int(chi)
        if chi < 1:
            raise ValueError(f"chi must be at least 1, got {chi}")
        if batch_size is None:
            batch_size = max(chi, MIN_DEFAULT_BATCH)
        u, site_log_norm = self._unit_vectors()
        if init is None:
            init = batched_round(u, chi, batch_size,
                                 np.random.default_rng(self.construction_seed),
                                 progress=progress)
        elif (init.n_sites != self.n_neurons
              or max(init.bond_dims()) > chi):
            raise ValueError(
                f"init has {init.n_sites} sites and widest bond "
                f"{max(init.bond_dims())}; this model needs {self.n_neurons} "
                f"sites and bonds of at most {chi}")
        if adaptive:
            phi, self.kept_weight, self.discarded_fraction = (
                two_site_compress(init, u, self.cutoff, chi_max=self.chi_max,
                                  n_sweeps=n_sweeps, progress=progress))
        else:
            phi, self.kept_weight = variational_compress(init, u, n_sweeps,
                                                         progress=progress)

        log_norm = (np.log(self.kept_weight[-1])
                    + 2.0 * self.n_neurons * site_log_norm)
        if not np.isfinite(log_norm) or abs(log_norm) > MAX_LOG_SQUARED_NORM:
            raise ValueError(
                f"beta={self.beta} at D={self.n_neurons} puts log||Psi||^2 at "
                f"{log_norm:.1f}, outside float64's reach "
                f"({MAX_LOG_SQUARED_NORM}); lower beta or D.")
        scale = np.exp(site_log_norm)
        train = TensorTrain([a * scale for a in phi.sites])
        self.log_scale = self.n_neurons * self.beta
        self.exact_singular_values = None
        self.train, self.singular_values = tt_round(train)
        self.bond_dim = max(self.bond_dims())
        if adaptive:
            self.adaptive_chis = self.bond_dims()

    def relative_error(self):
        """||Psi - Psi_chi|| / ||Psi|| for the variational construction.

        sqrt(1 - ||A||^2 / ||Phi||^2), exact at a variational stationary point.
        ||Phi||^2 costs O(K^2 D) time, so it is computed on request.

        Raises:
            ValueError: for the exact construction (use
                src.metrics.truncation.truncation_error).
        """
        if self.kept_weight is None:
            raise ValueError(
                "relative_error() describes the variational construction; for "
                "construction='exact' read src.metrics.truncation")
        u, _ = self._unit_vectors()
        total = squared_norm(u)
        return float(np.sqrt(max(0.0, 1.0 - self.kept_weight[-1] / total)))

    # -- the energy ---------------------------------------------------------

    def _phi(self, sigma):
        """The one-hot feature map of a state, in SITE order."""
        return feature_map(sigma[self.permutation])

    def log_partition(self, sigma):
        """(sign, log|Psi|) for Psi(sigma) = sum_mu exp(beta xi^mu . sigma).

        Never overflows. The sign is +1 for any untruncated train, since every
        core entry is positive; a truncated one can go negative, which is why
        it is reported rather than assumed.
        """
        sigma = self._check_state(sigma)
        sgn, log_abs = log_contract(self.train, self._phi(sigma))
        return sgn, log_abs + self.log_scale

    def log_energy(self, sigma):
        """(sign, log|E|) for E = -Psi / beta. The overflow-free energy."""
        sgn, log_abs = self.log_partition(sigma)
        return -sgn, log_abs - np.log(self.beta)

    def energy(self, sigma):
        """E(sigma) = -Psi(sigma) / beta.

        Overflows to -inf above beta * D ~ 709, as
        src.energy.separation.Exponential.sum_F does; use log_energy() there.
        """
        sgn, log_abs = self.log_energy(sigma)
        if sgn == 0.0:
            return 0.0
        with np.errstate(over="ignore"):
            return float(sgn * np.exp(log_abs))

    def num_parameters(self):
        """The number of floats stored in the train."""
        return self.train.num_parameters()

    # -- fields and flips ---------------------------------------------------

    def _pinned_log_psi(self, sigma):
        """log Psi with each SITE pinned to each spin, as a (D, 2) array.

        A non-positive value -- only reachable after truncation -- becomes
        -inf, which reads as "that spin is unreachable" everywhere downstream.
        """
        signs, log_abs = local_log_values(self.train, self._phi(sigma))
        return np.where(signs > 0, log_abs + self.log_scale, -np.inf)

    def field(self, sigma, i=None):
        """The leave-one-out local field, identical to DenseAM's.

        field_i = (Psi(sigma_i = +1) - Psi(sigma_i = -1)) / (2 sinh beta), from
        cached environments in O(D chi^2) for the whole field.

        Args:
            sigma: (D,) spin configuration.
            i: neuron index, or None for every neuron.

        Returns:
            A float when i is given, otherwise a (D,) array. The magnitude may
            overflow above beta * D ~ 709; the sign stays exact.
        """
        sigma = self._check_state(sigma)
        log_psi = self._pinned_log_psi(sigma)          # (D, 2), site order
        base = log_psi.max(axis=1)                     # (D,)
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = np.exp(log_psi - base[:, None])
            scaled[~np.isfinite(scaled)] = 0.0
            difference = scaled[:, 0] - scaled[:, 1]
            by_site = np.where(
                difference == 0.0, 0.0,
                difference * np.exp(base) / (2.0 * np.sinh(self.beta)))
        by_neuron = np.empty(self.n_neurons)
        by_neuron[self.permutation] = by_site
        if i is None:
            return by_neuron
        return float(by_neuron[int(i)])

    def delta_log_energy(self, sigma, i):
        """The cost of flipping neuron i on the log-Psi scale.

        Delta E~_i = (log Psi(sigma_i = +1) - log Psi(sigma_i = -1)) sigma_i
        has the sign of the true Delta E but never overflows, so Glauber
        temperatures stay meaningful.

        Args:
            sigma: (D,) spin configuration.
            i: neuron index.

        Returns:
            A float; positive means the flip raises the energy.
        """
        sigma = self._check_state(sigma)
        site = int(self.site_of[int(i)])
        log_psi = self._pinned_log_psi(sigma)[site]
        return self._flip_cost(log_psi, sigma[int(i)])

    @staticmethod
    def _flip_cost(log_psi_pair, spin):
        """(log Psi(+1) - log Psi(-1)) * spin; both vanished counts as 0."""
        plus, minus = float(log_psi_pair[0]), float(log_psi_pair[1])
        if not np.isfinite(plus) and not np.isfinite(minus):
            return 0.0
        if not np.isfinite(minus):
            return float(spin) * np.inf
        if not np.isfinite(plus):
            return -float(spin) * np.inf
        return (plus - minus) * float(spin)

    def local_sweep(self, sigma, *, temperature=None, rng=None):
        """One left-to-right sweep over the chain, O(chi^2) per site.

        Right environments are built once and the left one is extended as the
        sweep advances [White 1992; Schollwöck 2011, section 6]. Neurons are
        visited in site order, not at random (see
        src.dynamics.glauber.run_glauber, site_order=True).

        Args:
            sigma: (D,) spin configuration. Not modified.
            temperature: None for deterministic descent, or T > 0 for Glauber,
                P(flip) = 1 / (1 + exp(dE / T)).
            rng: a numpy Generator, required when temperature is given.

        Returns:
            (new_sigma, n_changed).
        """
        sigma = self._check_state(sigma).copy()
        if temperature is not None and rng is None:
            raise ValueError("a Glauber sweep needs an rng")
        phi = self._phi(sigma)
        _, rights, _, log_right = scaled_environments(self.train, phi)

        left, log_left = np.ones((1, 1)), 0.0
        n_changed = 0
        for site in range(self.train.n_sites):
            block = np.einsum("ap,psq,qb->s", left, self.train.sites[site],
                              rights[site])
            with np.errstate(divide="ignore"):
                log_psi = np.where(block > 0,
                                   np.log(np.abs(block)) + log_left
                                   + log_right[site] + self.log_scale,
                                   -np.inf)
            neuron = int(self.permutation[site])
            spin = sigma[neuron]
            if temperature is None:
                new_spin = 1.0 if log_psi[0] >= log_psi[1] else -1.0
            else:
                cost = self._flip_cost(log_psi, spin)
                probability = 1.0 / (1.0 + np.exp(
                    np.clip(cost / float(temperature), -700.0, 700.0)))
                new_spin = -spin if rng.random() < probability else spin
            if new_spin != spin:
                sigma[neuron] = new_spin
                n_changed += 1
                phi[site] = (1.0, 0.0) if new_spin > 0 else (0.0, 1.0)
            left, scale = rescale(
                left @ collapse_site(self.train.sites[site], phi[site]))
            log_left += scale
        return sigma, n_changed

    def batch_sweep(self, states, order=None):
        """One deterministic chain-order sweep for a batch of states.

        local_sweep's rule for n states at once, O(n chi^2) per site.

        Args:
            states: (n, D) +-1 states, neuron order. Not modified.
            order: None or this model's permutation (the chain fixes the
                order).

        Returns:
            (new_states, changed): (n, D) and an (n,) bool array.
        """
        if order is not None and not np.array_equal(order, self.permutation):
            raise ValueError(
                "an EnergyMPS sweeps in its chain order; pass order=None or "
                "its permutation")
        states = np.array(states, dtype=float, copy=True)
        n = len(states)
        spins = states[:, self.permutation]
        phi = feature_map(spins)
        sites = self.train.sites
        n_sites = len(sites)
        rights = [None] * (n_sites + 1)
        rights[n_sites] = np.ones((n, 1))
        for k in range(n_sites - 1, 0, -1):
            rights[k] = _rescale_rows(grow_right(rights[k + 1], sites[k],
                                                 phi[:, k]))
        left = np.ones((n, 1))
        rows = np.arange(n)
        changed = np.zeros(n, dtype=bool)
        for k in range(n_sites):
            a, d, b = sites[k].shape
            partial = (left @ sites[k].reshape(a, d * b)).reshape(n, d, b)
            block = np.einsum("nsb,nb->ns", partial, rights[k + 1])
            new = descent_choice(block[:, 0], block[:, 1], log_domain=False)
            changed |= new != spins[:, k]
            spins[:, k] = new
            left = _rescale_rows(partial[rows, np.where(new > 0, 0, 1)])
        states[:, self.permutation] = spins
        return states, changed

    # -- entanglement -------------------------------------------------------

    def bond_dims(self):
        """The current bond dimensions, bond 1 first. Length D - 1."""
        return self.train.bond_dims()

    def entropy(self, bond=None):
        """Entanglement entropy across a cut of the neurons, natural log.

        Bond 0 is the cut after the first chain site [Vidal 2003; Schollwöck
        2011, section 4.1]; bounded by log min(K, 2^i, 2^(D-i)).

        Args:
            bond: which bond, or None for the whole profile.

        Returns:
            A float when bond is given, otherwise a list of D - 1 floats.
        """
        if bond is None:
            return [entropy_from_schmidt(s) for s in self.singular_values]
        n_bonds = len(self.singular_values)
        if not 0 <= bond < n_bonds:
            raise IndexError(f"bond must be in [0, {n_bonds - 1}], got {bond}")
        return entropy_from_schmidt(self.singular_values[bond])

    def site_entropy(self, site=None):
        """Single-neuron entanglement entropy (one site against the rest).

        Natural log, at most log 2 [Schollwöck 2011, section 4.4].

        Args:
            site: chain site, or None for all; site k holds neuron
                self.permutation[k].

        Returns:
            A float when site is given, otherwise a list of D floats.
        """
        if site is None:
            return [self.site_entropy(k) for k in range(self.train.n_sites)]
        n_sites = self.train.n_sites
        if not 0 <= site < n_sites:
            raise IndexError(f"site must be in [0, {n_sites - 1}], got {site}")
        rho = site_reduced_density(self.train, site)
        evals = np.clip(np.linalg.eigvalsh(rho), 0.0, None)
        return entropy_from_schmidt(np.sqrt(evals))

    def spectrum_from_gram(self, cut):
        """Squared Schmidt values of the exact tensor at a cut, O(D K^2).

        Ignores any truncation; use entropy() for the stored train.

        Args:
            cut: number of sites to the left, in 1..D-1.

        Returns:
            A (K,) array, descending, on an arbitrary scale.
        """
        from src.tn.neuron_mps import gram_schmidt_squared

        return gram_schmidt_squared(self.patterns[:, self.permutation],
                                    self.beta, cut)

    # -- truncation ---------------------------------------------------------

    def truncate(self, chi):
        """Compress every bond to at most chi, in place.

        Keeps the largest singular values [Schollwöck 2011, section 4.5].
        exact_singular_values is kept, so the discarded weight stays
        reportable. Truncation is one-way: a larger chi later is a no-op.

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
        """Draw the chain with quimb's tensor-network diagram.

        quimb's 'lpr' layout expects the end tensors without their dimension-1
        open bonds, so those axes are dropped first.
        """
        import quimb.tensor as qtn

        arrays = [a.copy() for a in self.train.sites]
        arrays[0] = arrays[0][0]                   # (2, bond)
        arrays[-1] = arrays[-1][:, :, 0]           # (bond, 2)
        return qtn.MatrixProductState(arrays, shape="lpr").draw(**kwargs)

    def __repr__(self):
        policy = (f"delta={self.delta}" if self.delta is not None
                  else f"bond_dim={self.bond_dim}")
        if self.construction != "exact":
            policy += f", construction={self.construction!r}"
        return (f"EnergyMPS(n_patterns={self.n_patterns}, "
                f"n_neurons={self.n_neurons}, beta={self.beta}, "
                f"ordering={self.ordering!r}, {policy})")

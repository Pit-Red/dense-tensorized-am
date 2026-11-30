"""The energy MPS read with the circle feature map: grey states.

The EnergyMPS train over binary pixels [Demircigil et al. 2017;
Schollwöck 2011] contracted with phi(sigma_i) = (cos theta_i,
sin theta_i) [Stoudenmire & Schwab 2016] (src.energy.circle_am):

    Psi(sigma) = sum_s T[s] prod_i phi_{s_i}(sigma_i).

Same train and entanglement; at binary states this is EnergyMPS. A sweep
sets each pixel to the maximum of A cos theta + B sin theta
(src.energy.circle_am.best_angle). Since each phi is a unit vector,
|Psi - Psi_chi| <= ||T - T_chi||. field() and finite temperature raise
NotImplementedError.
"""

import numpy as np

from src.energy.circle_am import best_angle, circle_feature_map
from src.energy.tensorized.energy_mps import (MAX_LOG_SQUARED_NORM,
                                              EnergyMPS, _rescale_rows)
from src.tn.log_contract import collapse_site, rescale, scaled_environments
from src.tn.sum_of_products import grow_right, squared_norm


def _to_spin(theta):
    return np.clip(1.0 - 4.0 * theta / np.pi, -1.0, 1.0)


class CircleMPS(EnergyMPS):
    """EnergyMPS over grey pixels, with +-1 or grey memories."""

    def __init__(self, patterns, separation, *args, tol=1e-6, **kwargs):
        """As EnergyMPS; tol: a pixel moving less than this is unchanged."""
        self.tol = float(tol)
        super().__init__(patterns, separation, *args, **kwargs)

    def _check_patterns(self, patterns):
        if np.any(np.abs(patterns) > 1.0):
            raise ValueError("patterns must lie in [-1, 1]")

    def _check_state(self, sigma):
        sigma = super()._check_state(sigma)
        if np.any(np.abs(sigma) > 1.0):
            raise ValueError("states must lie in [-1, 1]")
        return sigma

    def _check_representable(self):
        """EnergyMPS's guard; for grey memories from the unit vectors."""
        if np.all(np.isin(self.patterns, (-1.0, 1.0))):
            return super()._check_representable()
        u, site_log_norm = self._unit_vectors()
        log_norm = (np.log(squared_norm(u))
                    + 2.0 * self.n_neurons * site_log_norm)
        if not np.isfinite(log_norm) or abs(log_norm) > MAX_LOG_SQUARED_NORM:
            raise ValueError(
                f"beta={self.beta} at D={self.n_neurons} puts log||Psi||^2 "
                f"at {log_norm:.1f}, outside float64's reach "
                f"({MAX_LOG_SQUARED_NORM}); lower beta or D.")
        return None

    def _phi(self, sigma):
        """The circle feature map of a state, in SITE order."""
        return circle_feature_map(sigma[self.permutation])

    def field(self, sigma, i=None):
        raise NotImplementedError(
            "the leave-one-out field rests on binary pixels (2 sinh beta "
            "identity); grey states have no such field")

    def delta_log_energy(self, sigma, i):
        raise NotImplementedError("a flip cost needs binary pixels")

    def local_sweep(self, sigma, *, temperature=None, rng=None):
        """One chain-order sweep of one state, each pixel to its maximum."""
        if temperature is not None:
            raise NotImplementedError(
                "finite temperature for grey pixels (truncated von Mises "
                "sampling) is not built; see the module docstring")
        sigma = self._check_state(sigma).copy()
        phi = self._phi(sigma)
        _, rights, _, _ = scaled_environments(self.train, phi)
        left = np.ones((1, 1))
        n_changed = 0
        for site in range(self.train.n_sites):
            block = np.einsum("ap,psq,qb->s", left, self.train.sites[site],
                              rights[site])
            theta = float(best_angle(block[0], block[1]))
            neuron = int(self.permutation[site])
            new = float(_to_spin(theta))
            if abs(new - sigma[neuron]) > self.tol:
                n_changed += 1
            sigma[neuron] = new
            phi[site] = (np.cos(theta), np.sin(theta))
            left, _ = rescale(
                left @ collapse_site(self.train.sites[site], phi[site]))
        return sigma, n_changed

    def batch_sweep(self, states, order=None):
        """local_sweep for n states at once, O(n chi^2) per site.

        Returns:
            (new_states, changed): (n, D) and an (n,) bool array, True where a
            pixel moved by more than tol.
        """
        if order is not None and not np.array_equal(order, self.permutation):
            raise ValueError(
                "a CircleMPS sweeps in its chain order; pass order=None or "
                "its permutation")
        states = np.array(states, dtype=float, copy=True)
        if np.any(np.abs(states) > 1.0):
            raise ValueError("states must lie in [-1, 1]")
        n = len(states)
        values = states[:, self.permutation]
        phi = circle_feature_map(values)                       # (n, D, 2)
        sites = self.train.sites
        n_sites = len(sites)
        rights = [None] * (n_sites + 1)
        rights[n_sites] = np.ones((n, 1))
        for k in range(n_sites - 1, 0, -1):
            rights[k] = _rescale_rows(grow_right(rights[k + 1], sites[k],
                                                 phi[:, k]))
        left = np.ones((n, 1))
        changed = np.zeros(n, dtype=bool)
        for k in range(n_sites):
            a, d, b = sites[k].shape
            partial = (left @ sites[k].reshape(a, d * b)).reshape(n, d, b)
            block = np.einsum("nsb,nb->ns", partial, rights[k + 1])
            theta = best_angle(block[:, 0], block[:, 1])
            new = _to_spin(theta)
            changed |= np.abs(new - values[:, k]) > self.tol
            values[:, k] = new
            weights = np.stack([np.cos(theta), np.sin(theta)], axis=1)
            left = _rescale_rows(np.einsum("nsb,ns->nb", partial, weights))
        states[:, self.permutation] = values
        return states, changed

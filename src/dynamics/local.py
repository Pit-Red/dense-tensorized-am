"""Deterministic descent by an incremental sweep along the MPS chain.

The asynchronous rule (each neuron to the spin its leave-one-out field
prefers), visiting neurons in chain-site order so the model keeps its
environments cached: O(chi^2) per site instead of O(D chi^2) per neuron
(at D = 196, K = 16, about 86 times faster than run_async). The fixed
order can reach a different fixed point than a random one.
"""

import numpy as np

from src.dynamics.base import Dynamics, DynamicsResult


class LocalDynamics(Dynamics):
    """Deterministic sweeps in chain site order, via model.local_sweep."""

    name = "local"

    def run(self, model, sigma0, *, max_sweeps=20, rng=None,
            record_every=None):
        """Run deterministic site-ordered sweeps until one changes nothing.

        Args:
            model: an EnergyModel providing local_sweep(sigma) (EnergyMPS).
            sigma0: the (D,) initial state. Not modified.
            max_sweeps: maximum number of full sweeps.
            rng: unused; accepted for signature compatibility.
            record_every: snapshot the state every this many sweeps.

        Returns:
            DynamicsResult; `converged` when a sweep left the state unchanged.

        Raises:
            TypeError: if the model has no local_sweep.
        """
        if not hasattr(model, "local_sweep"):
            raise TypeError(
                f"{type(model).__name__} provides no local_sweep(sigma), so there "
                "is no incremental sweep to run; use dynamics mode 'async'."
            )
        sigma = np.array(sigma0, dtype=float, copy=True)
        energies = []
        states = [sigma.copy()] if record_every else []
        converged = False
        sweep = 0

        for sweep in range(1, max_sweeps + 1):
            sigma, changed = model.local_sweep(sigma)
            energies.append(model.energy(sigma))
            if record_every and sweep % record_every == 0:
                states.append(sigma.copy())
            if changed == 0:
                converged = True
                break

        if record_every and (not states or not np.array_equal(states[-1], sigma)):
            states.append(sigma.copy())

        return DynamicsResult(
            state=sigma,
            energies=energies,
            n_sweeps=sweep,
            converged=converged,
            states=states,
        )


run_local = LocalDynamics()

"""Asynchronous dynamics [Hopfield 1982; Krotov & Hopfield 2016].

One neuron at a time, in random order: sigma_i <- Sign[field(sigma, i)].
This derivative form equals the exact energy-difference update [Krotov &
Hopfield 2016, Eq. 4] only at polynomial order 2; for other separations
an update can raise the energy
(tests/test_asynchronous.py::test_energy_can_increase_above_order_two).
`free` clamps all other neurons, for completion from a partial cue.
"""

import numpy as np

from src.dynamics.base import Dynamics, DynamicsResult
from src.energy.base import sign


class AsyncDynamics(Dynamics):
    """Asynchronous updates in a fresh random order every sweep."""

    name = "async"
    needs_rng = True

    def run(self, model, sigma0, *, max_sweeps=20, rng, record_every=None,
            free=None):
        """Run asynchronous updates until a sweep changes nothing.

        Args:
            model: an EnergyModel.
            sigma0: the (D,) initial state. Not modified.
            max_sweeps: maximum number of full sweeps.
            rng: a numpy Generator, supplying the update order.
            record_every: snapshot the state every this many neuron updates;
                None records nothing.
            free: the neuron indices allowed to update; None frees all.

        Returns:
            DynamicsResult; `converged` when a sweep left the state unchanged.

        Raises:
            ValueError: if free holds an index outside [0, D) or a repeat.
        """
        if free is None:
            neurons = model.n_neurons
        else:
            neurons = np.asarray(free, dtype=int).reshape(-1)
            if neurons.size and (neurons.min() < 0
                                 or neurons.max() >= model.n_neurons):
                raise ValueError(
                    f"free indices must lie in [0, {model.n_neurons}), "
                    f"got {neurons.min()}..{neurons.max()}")
            if np.unique(neurons).size != neurons.size:
                raise ValueError("free must not repeat a neuron")
        sigma = np.array(sigma0, dtype=float, copy=True)
        energies = []
        states = [sigma.copy()] if record_every else []
        converged = False
        sweep = 0
        updates = 0

        for sweep in range(1, max_sweeps + 1):
            changed = False
            for i in rng.permutation(neurons):
                new = sign(model.field(sigma, int(i)))
                if new != sigma[i]:
                    sigma[i] = new
                    changed = True
                updates += 1
                if record_every and updates % record_every == 0:
                    states.append(sigma.copy())
            energies.append(model.energy(sigma))
            if not changed:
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


run_async = AsyncDynamics()

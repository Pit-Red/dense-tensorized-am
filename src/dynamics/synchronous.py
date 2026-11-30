"""Synchronous dynamics, the Little model [Little 1974].

Every neuron updates at once: sigma <- Sign[field(sigma)]. With symmetric
couplings this converges to a fixed point or a period-2 cycle [Goles et
al. 1985], which is detected and reported.
"""

import numpy as np

from src.dynamics.base import Dynamics, DynamicsResult
from src.energy.base import sign


class SyncDynamics(Dynamics):
    """Parallel updates of every neuron from the same field [Little 1974]."""

    name = "sync"

    def run(self, model, sigma0, *, max_sweeps=20, rng=None):
        """Run parallel updates until a fixed point or a period-2 cycle.

        Args:
            model: an EnergyModel.
            sigma0: the (D,) initial state. Not modified.
            max_sweeps: maximum number of parallel updates.
            rng: unused; accepted for signature compatibility.

        Returns:
            DynamicsResult, with cycle_detected set on a period-2 cycle.
        """
        sigma = np.array(sigma0, dtype=float, copy=True)
        previous = None
        energies = []
        converged = False
        cycle_detected = False
        sweep = 0

        for sweep in range(1, max_sweeps + 1):
            new = sign(model.field(sigma))
            energies.append(model.energy(new))

            if np.array_equal(new, sigma):
                sigma = new
                converged = True
                break
            if previous is not None and np.array_equal(new, previous):
                sigma = new
                cycle_detected = True
                break

            previous = sigma
            sigma = new

        return DynamicsResult(
            state=sigma,
            energies=energies,
            n_sweeps=sweep,
            converged=converged,
            cycle_detected=cycle_detected,
        )


run_sync = SyncDynamics()

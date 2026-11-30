"""Batched deterministic descent: every sample moves together.

The zero-temperature single-spin rule [Hopfield 1982] applied to n states
at once in a fixed visit order (the model's batch_sweep); converged
samples are frozen. A DenseAM given an EnergyMPS's chain order runs the
same rule on the uncompressed energy.

Precision: a noise state's amplitude sits far below the train's norm, so
at beta = 1, D = 196 roundoff can flip an occasional decision; at
beta <= 0.5 it does not (tests/test_descent.py).
"""

import numpy as np

from src.dynamics.base import BatchResult, Dynamics, DynamicsResult


def _check(model):
    if not hasattr(model, "batch_sweep"):
        raise TypeError(
            f"{type(model).__name__} provides no batch_sweep(states, order), "
            "so there is no batched descent to run; use dynamics mode "
            "'async'.")


class Descent(Dynamics):
    """Zero-temperature descent in a fixed visit order, via batch_sweep."""

    name = "descent"

    def run(self, model, sigma0, *, max_sweeps=20, rng=None, order=None):
        """Descend one state to a fixed point, or until max_sweeps.

        Args:
            model: provides batch_sweep(states, order=None) and energy.
            sigma0: the (D,) initial state. Not modified.
            max_sweeps: at most this many sweeps.
            rng: unused; accepted for signature compatibility.
            order: the visit order, passed to batch_sweep.

        Returns:
            DynamicsResult.
        """
        _check(model)
        sigma = np.array(sigma0, dtype=float, copy=True).reshape(1, -1)
        energies = []
        converged = False
        sweep = 0
        for sweep in range(1, int(max_sweeps) + 1):
            sigma, changed = model.batch_sweep(sigma, order=order)
            energies.append(model.energy(sigma[0]))
            if not changed[0]:
                converged = True
                break
        return DynamicsResult(state=sigma[0], energies=energies,
                              n_sweeps=sweep, converged=converged)

    def run_batch(self, model, starts, *, max_sweeps=20, rng=None,
                  order=None):
        """Descend every start together; a converged sample is frozen.

        Args:
            model: provides batch_sweep(states, order=None).
            starts: (n, D) initial states. Not modified.
            max_sweeps: at most this many sweeps per sample.
            rng: unused; accepted for signature compatibility.
            order: the visit order, passed to batch_sweep.

        Returns:
            BatchResult.
        """
        _check(model)
        order = self.options.get("order") if order is None else order
        states = np.array(starts, dtype=float, copy=True)
        if states.ndim == 1:
            states = states[None, :]
        n = len(states)
        converged = np.zeros(n, dtype=bool)
        n_sweeps = np.zeros(n, dtype=int)
        active = np.arange(n)
        for _ in range(int(max_sweeps)):
            if active.size == 0:
                break
            new, changed = model.batch_sweep(states[active], order=order)
            states[active] = new
            n_sweeps[active] += 1
            converged[active[~changed]] = True
            active = active[changed]
        return BatchResult(states, converged, n_sweeps)


descend = Descent()

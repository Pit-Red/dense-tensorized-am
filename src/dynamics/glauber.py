"""Glauber dynamics with an annealing schedule [Glauber 1963; Kirkpatrick et
al. 1983].

One neuron at a time, P(flip i) = 1 / (1 + exp(Delta E_i / T)): T -> 0 is
deterministic descent, large T a random walk, and lowering T across the
sweeps is simulated annealing.

The flip cost is the model's delta_log_energy, measured on E~ = -log Psi:
it has the sign of the true Delta E but is O(beta) rather than
O(exp(beta D)), so T stays meaningful. Models without it are refused.
"""

import numpy as np

from src.dynamics.base import Dynamics, DynamicsResult

SCHEDULES = ("constant", "linear", "geometric")


def temperature_at(schedule, temperature, temperature_final, sweep, n_sweeps):
    """The temperature for one sweep of an annealing run.

    Args:
        schedule: "constant", "linear" or "geometric" [Kirkpatrick et al.
            1983].
        temperature: T at the first sweep, > 0.
        temperature_final: T at the last sweep; None means constant.
        sweep: 0-based sweep index.
        n_sweeps: total sweeps.

    Returns:
        A float > 0.

    Raises:
        ValueError: for an unknown schedule or a non-positive temperature.
    """
    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if schedule == "constant" or temperature_final is None:
        return temperature
    if schedule not in SCHEDULES:
        raise ValueError(
            f"Unknown schedule: {schedule!r}. Choose one of {list(SCHEDULES)}.")
    temperature_final = float(temperature_final)
    if n_sweeps <= 1:
        return temperature
    fraction = sweep / (n_sweeps - 1)
    if schedule == "linear":
        if temperature_final < 0:
            raise ValueError(
                f"temperature_final must be >= 0, got {temperature_final}")
        return temperature + (temperature_final - temperature) * fraction
    if temperature_final <= 0:
        raise ValueError(
            "a geometric schedule interpolates a ratio, so temperature_final "
            f"must be > 0; got {temperature_final}. Use schedule='linear' to "
            "reach zero.")
    return temperature * (temperature_final / temperature) ** fraction


class GlauberDynamics(Dynamics):
    """Annealed Glauber updates; options bind the schedule."""

    name = "glauber"
    needs_rng = True

    def run(self, model, sigma0, *, max_sweeps=20, rng, temperature=1.0,
            temperature_final=None, schedule="geometric", site_order=False,
            record_every=None):
        """Run annealed Glauber updates.

        Signature-compatible with src.dynamics.asynchronous.run_async.

        Args:
            model: an EnergyModel exposing delta_log_energy(sigma, i).
            sigma0: the (D,) initial state. Not modified.
            max_sweeps: number of full sweeps (no early stop, but a sweep that
                changes nothing sets `converged`).
            rng: a numpy Generator for the visit order and the acceptances.
            temperature: T at the first sweep.
            temperature_final: T at the last sweep, or None for constant T.
            schedule: see temperature_at.
            site_order: sweep in chain-site order via model.local_sweep.
            record_every: snapshot the state every this many neuron updates.

        Returns:
            DynamicsResult, with the energy after each sweep.

        Raises:
            TypeError: if the model has no delta_log_energy, or no local_sweep
                when site_order is set.
        """
        if not hasattr(model, "delta_log_energy"):
            raise TypeError(
                f"{type(model).__name__} provides no delta_log_energy(sigma, i), "
                "so Glauber has no overflow-free flip cost to work from; see the "
                "module docstring of src.dynamics.glauber."
            )
        if site_order and not hasattr(model, "local_sweep"):
            raise TypeError(
                f"{type(model).__name__} provides no local_sweep, so site_order "
                "has no incremental sweep to call")

        sigma = np.array(sigma0, dtype=float, copy=True)
        energies = []
        states = [sigma.copy()] if record_every else []
        converged = False
        sweep = 0
        updates = 0

        for sweep in range(1, max_sweeps + 1):
            current = temperature_at(schedule, temperature, temperature_final,
                                     sweep - 1, max_sweeps)
            if site_order:
                sigma, changed = model.local_sweep(sigma, temperature=current,
                                                   rng=rng)
                updates += model.n_neurons
                if record_every and updates % record_every == 0:
                    states.append(sigma.copy())
            else:
                changed = 0
                for i in rng.permutation(model.n_neurons):
                    cost = model.delta_log_energy(sigma, int(i))
                    probability = 1.0 / (1.0 + np.exp(
                        np.clip(cost / current, -700.0, 700.0)))
                    if rng.random() < probability:
                        sigma[int(i)] = -sigma[int(i)]
                        changed += 1
                    updates += 1
                    if record_every and updates % record_every == 0:
                        states.append(sigma.copy())
            energies.append(model.energy(sigma))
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


run_glauber = GlauberDynamics()

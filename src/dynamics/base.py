"""The Dynamics abstract class, its result types, and the registry.

    dynamics(model, sigma0, *, max_sweeps, rng, **options) -> DynamicsResult
    dynamics.run_batch(model, starts, *, max_sweeps, rng, **options)

run_batch defaults to running row by row on one shared rng; vectorised
rules (src.dynamics.descent) override it. Rules use only the EnergyModel
interface, so they drive every model unchanged. bind(**options) fixes a
rule's own parameters; get_dynamics selects a rule by name.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field as dataclass_field
from typing import List

import numpy as np


@dataclass
class DynamicsResult:
    """The outcome of running the dynamics from one initial state.

    Attributes:
        state: the final (D,) spin configuration.
        energies: the energy after each sweep.
        n_sweeps: how many sweeps were performed.
        converged: True if the run stopped because nothing changed.
        cycle_detected: True if a period-2 orbit was found (synchronous).
        states: the recorded trajectory, if requested (record_every).
    """

    state: np.ndarray
    energies: List[float] = dataclass_field(default_factory=list)
    n_sweeps: int = 0
    converged: bool = False
    cycle_detected: bool = False
    states: List[np.ndarray] = dataclass_field(default_factory=list)


@dataclass
class BatchResult:
    """The outcome of running the dynamics from n initial states.

    Attributes:
        states: the (n, D) final states.
        converged: (n,) bool, True where the run reached a fixed point.
        n_sweeps: (n,) int, the sweeps each run performed.
    """

    states: np.ndarray
    converged: np.ndarray
    n_sweeps: np.ndarray


class Dynamics(ABC):
    """An update rule. Subclasses implement run; see the module docstring.

    Class attributes:
        name: the mode get_dynamics knows the rule by.
        needs_rng: the rule draws random numbers, so a call without an rng
            is refused rather than failing midway.
    """

    name = None
    needs_rng = False

    def __init__(self, **options):
        """options: keywords of run, fixed for every call (see bind)."""
        self.options = dict(options)

    def bind(self, **options):
        """A new Dynamics of this rule with these options fixed as well."""
        return type(self)(**{**self.options, **options})

    def __call__(self, model, sigma0, *, max_sweeps=20, rng=None, **options):
        """Run from one (D,) state; see run."""
        if self.needs_rng and rng is None:
            raise TypeError(
                f"{self.name} dynamics draws random numbers: pass "
                "rng=np.random.default_rng(seed)")
        return self.run(model, sigma0, max_sweeps=max_sweeps, rng=rng,
                        **{**self.options, **options})

    @abstractmethod
    def run(self, model, sigma0, *, max_sweeps, rng, **options):
        """Run from one (D,) initial state, which is not modified.

        Returns:
            DynamicsResult, with `energies` holding the energy after each
            sweep, so len(energies) == n_sweeps.
        """

    def run_batch(self, model, starts, *, max_sweeps=20, rng=None,
                  **options):
        """Run from every row of the (n, D) starts.

        By default each row in turn on the same rng.

        Returns:
            BatchResult.
        """
        starts = np.asarray(starts, dtype=float)
        if starts.ndim == 1:
            starts = starts[None, :]
        states = np.empty_like(starts)
        converged = np.zeros(len(starts), dtype=bool)
        n_sweeps = np.zeros(len(starts), dtype=int)
        for i, start in enumerate(starts):
            result = self(model, start, max_sweeps=max_sweeps, rng=rng,
                          **options)
            states[i] = result.state
            converged[i] = result.converged and not result.cycle_detected
            n_sweeps[i] = result.n_sweeps
        return BatchResult(states, converged, n_sweeps)

    def __repr__(self):
        options = ", ".join(f"{k}={v!r}" for k, v in self.options.items())
        return f"{type(self).__name__}({options})"


def get_dynamics(mode, **options):
    """Return the Dynamics for a named mode.

    Args:
        mode: "async", "sync", "local", "glauber" or "descent".
        **options: bound into the returned Dynamics (e.g. the annealing
            schedule of "glauber").

    Returns:
        A Dynamics.

    Raises:
        ValueError: for an unknown mode, or options given to a mode that
            takes none.
    """
    from src.dynamics.asynchronous import run_async
    from src.dynamics.descent import descend
    from src.dynamics.glauber import run_glauber
    from src.dynamics.local import run_local
    from src.dynamics.synchronous import run_sync

    deterministic = {"async": run_async, "sync": run_sync, "local": run_local,
                     "descent": descend}
    if mode in deterministic:
        if options:
            raise ValueError(
                f"dynamics mode {mode!r} takes no options, got {sorted(options)}")
        return deterministic[mode]
    if mode == "glauber":
        return run_glauber.bind(**options) if options else run_glauber
    raise ValueError(
        f"Unknown dynamics mode: {mode!r}. Choose 'async', 'sync', 'local', "
        "'glauber' or 'descent'.")

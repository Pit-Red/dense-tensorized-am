"""Separation functions F and their derivatives f = F', for DenseAM.

    E(sigma) = - sum_{mu=1..K} F( sum_i xi_i^mu sigma_i )

[Krotov & Hopfield 2016, Eq. 3; Krotov et al. 2025]:

  * polynomial F(a) = a^n, capacity O(D^{n-1}) [Krotov & Hopfield 2016];
    n = 2 is the Hopfield energy, rectified=True gives max(a, 0)^n.
  * exponential F(a) = exp(beta a) / beta, capacity O(2^{D/2})
    [Demircigil et al. 2017].

log-sum-exp [Ramsauer et al. 2020; Krotov & Hopfield 2021] is reserved.
"""

from abc import ABC, abstractmethod

import numpy as np


class Separation(ABC):
    """A separation function F together with its derivative f = F'."""

    name = "separation"

    @abstractmethod
    def F(self, a):
        """The separation function, applied elementwise."""

    @abstractmethod
    def f(self, a):
        """The derivative F', applied elementwise."""

    def sum_F(self, a):
        """sum_mu F(a_mu), as a float.

        Subclasses override this when a naive sum would overflow.
        """
        return float(np.sum(self.F(np.asarray(a, dtype=float))))

    def __repr__(self):
        return f"{type(self).__name__}()"


class Polynomial(Separation):
    """F(a) = a^n, or max(a, 0)^n when rectified [Krotov & Hopfield 2016].

    Non-rectified odd orders are not monotone, so energy descent is not
    guaranteed; use even orders or rectified=True.
    """

    def __init__(self, order=2, rectified=False):
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")
        self.order = int(order)
        self.rectified = bool(rectified)
        self.name = "polynomial"

    def _base(self, a):
        a = np.asarray(a, dtype=float)
        return np.maximum(a, 0.0) if self.rectified else a

    def F(self, a):
        return self._base(a) ** self.order

    def f(self, a):
        if self.rectified and self.order == 1:
            # d/da max(a, 0) is the step function. The general expression
            # below would evaluate 0 ** 0, which numpy makes 1, giving the
            # wrong derivative for a < 0. The project's sign(0) = +1
            # convention puts the boundary value at 1.
            return (np.asarray(a, dtype=float) >= 0.0).astype(float)
        return self.order * self._base(a) ** (self.order - 1)

    def __repr__(self):
        return f"Polynomial(order={self.order}, rectified={self.rectified})"


class Exponential(Separation):
    """F(a) = exp(beta a) / beta, f(a) = exp(beta a) [Demircigil et al. 2017].

    Subtracting the max keeps relative magnitudes, and so the dynamics,
    exact; sum_F returns inf when beta * max(a) exceeds ~709.78.
    """

    def __init__(self, beta=0.5):
        if beta <= 0:
            raise ValueError(f"beta must be positive, got {beta}")
        self.beta = float(beta)
        self.name = "exponential"

    def F(self, a):
        return np.exp(self.beta * np.asarray(a, dtype=float)) / self.beta

    def f(self, a):
        return np.exp(self.beta * np.asarray(a, dtype=float))

    def sum_F(self, a):
        a = np.asarray(a, dtype=float)
        m = a.max()
        with np.errstate(over="ignore"):
            result = (np.exp(self.beta * (a - m)).sum() / self.beta
                      * np.exp(self.beta * m))
        return float(result)

    def __repr__(self):
        return f"Exponential(beta={self.beta})"


def get_separation(name, **kwargs):
    """Build a separation function by name.

    Args:
        name: "polynomial" or "exponential" ("log_sum_exp" is reserved).
        **kwargs: forwarded to the constructor (order, rectified, or beta).

    Returns:
        A Separation instance.
    """
    if name == "polynomial":
        return Polynomial(**kwargs)
    if name == "exponential":
        return Exponential(**kwargs)
    if name == "log_sum_exp":
        raise NotImplementedError(
            "log_sum_exp is reserved for the continuous-state form [Ramsauer et al. 2020]; "
            "it needs continuous dynamics, which this backbone does not provide."
        )
    raise ValueError(
        f"Unknown separation: {name!r}. Choose 'polynomial' or 'exponential'."
    )

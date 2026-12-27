from numbers import Real
from typing import Any

import numpy as np

from .activation import Activation


class Power(Activation, type="module.activation.power"):
    """
    Power: (x + eps * sign(x))^p, derivative p * (x + eps * sign(x))^(p - 1). Covers square (p = 2),
    square root (p = 0.5) and any other exponent. Defined for x >= 0 when p is not an integer.

    eps pushes x away from 0 keeping its sign. It defaults to 1e-7 when p < 1, where x^p (p < 0) or its
    derivative (0 < p < 1) blows up at 0, and to 0 otherwise (no shift needed).

    Efficiency: Python's ** takes numpy's fast paths for p = 2 and 0.5 (about 10x faster than other
    exponents). The derivative avoids a second power when it can: base^(p - 1) is y / base when eps > 0
    (base is never 0), and base itself when p = 2. Reciprocal is the faster version of p = -1.
    """

    def __init__(self, p: float, eps: float | None = None, name: str | None = None):
        if isinstance(p, bool) or not isinstance(p, Real):
            raise TypeError(f"p must be a number, got {p!r}")
        eps = self.check_eps(eps if eps is not None else (1e-7 if p < 1 else 0.0))

        super().__init__(name)
        self.p = float(p)
        self.eps = eps

    def base(self, x: np.ndarray) -> np.ndarray:
        """x shifted away from 0 by eps (x itself when eps = 0)."""
        return self.away_from_zero(x, self.eps) if self.eps else x

    def function(self, x: np.ndarray) -> np.ndarray:
        return self.base(x) ** self.p

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        base = self.base(x)
        if self.eps:  # base is never 0: reuse the output, a division instead of a second power
            gradient = self.y / base
        elif self.p == 2.0:  # base^1, and ** 1 has no numpy fast path
            gradient = base.copy()
        else:
            gradient = base ** (self.p - 1.0)
        gradient *= self.p
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p, "eps": self.eps}

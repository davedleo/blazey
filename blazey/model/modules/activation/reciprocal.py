from typing import Any

import numpy as np

from .activation import Activation


class Reciprocal(Activation, type="module.activation.reciprocal"):
    """
    Reciprocal: 1 / (x + eps * sign(x)), derivative -y^2 from the cached output. eps pushes x away from 0
    keeping its sign, so |y| <= 1 / eps on both sides (eps = 0 gives the plain reciprocal).
    Faster than Power(-1) (numpy has no fast path for ** -1). Divide is a Reciprocal followed by a Multiply.
    """

    def __init__(self, eps: float = 1e-7, name: str | None = None):
        eps = self.check_eps(eps)
        super().__init__(name)
        self.eps = eps

    def function(self, x: np.ndarray) -> np.ndarray:
        y = self.away_from_zero(x, self.eps)
        return np.reciprocal(y, out=y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        gradient = self.y * self.y
        gradient *= dy
        return np.negative(gradient, out=gradient)

    def get_config(self) -> dict[str, Any]:
        return {"eps": self.eps}

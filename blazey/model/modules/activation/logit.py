from typing import Any

import numpy as np

from .activation import Activation


class Logit(Activation, type="module.activation.logit"):
    """
    Logit: log(z / (1 - z)) with z = x clipped to [eps, 1 - eps], 0 <= eps < 0.5: the inverse of Sigmoid.
    Derivative 1 / (z * (1 - z)) inside the range, 0 where x was clipped.
    A shift can't protect both singularities (0 and 1), so eps clips. It must exceed the float resolution
    near 1 (float32: ~6e-8), otherwise 1 - eps rounds to 1: the default 1e-6 is safe in float32.
    """

    def __init__(self, eps: float = 1e-6, name: str | None = None):
        eps = self.check_eps(eps)
        if eps >= 0.5:
            raise ValueError(f"eps must be below 0.5, got {eps}")

        super().__init__(name)
        self.eps = eps

    def function(self, x: np.ndarray) -> np.ndarray:
        z = np.clip(x, self.eps, 1.0 - self.eps)
        y = np.log(z)
        y -= np.log1p(-z)
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        z = np.clip(x, self.eps, 1.0 - self.eps)
        gradient = 1.0 - z
        gradient *= z
        np.divide(dy, gradient, out=gradient)
        gradient[(x < self.eps) | (x > 1.0 - self.eps)] = 0.0
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"eps": self.eps}

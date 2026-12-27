from typing import Any

import numpy as np

from .activation import Activation


class CELU(Activation, type="module.activation.celu"):
    """
    CELU: x if x > 0 else alpha * (exp(x / alpha) - 1), alpha > 0: an ELU with slope 1 at 0 for any alpha
    (continuously differentiable). Derivative 1 for x > 0, y / alpha + 1 otherwise (from the cached output).
    """

    def __init__(self, alpha: float = 1.0, name: str | None = None):
        if alpha <= 0.0:
            raise ValueError(f"alpha must be positive, got {alpha}")

        super().__init__(name)
        self.alpha = float(alpha)

    def function(self, x: np.ndarray) -> np.ndarray:
        negative = np.minimum(x, 0.0)
        negative /= self.alpha
        np.expm1(negative, out=negative)
        negative *= self.alpha
        return np.where(x > 0.0, x, negative)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = np.where(x > 0.0, 1.0, self.y / self.alpha + 1.0)
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"alpha": self.alpha}

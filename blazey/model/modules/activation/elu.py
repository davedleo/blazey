from typing import Any

import numpy as np

from .activation import Activation


class ELU(Activation, type="module.activation.elu"):
    """
    ELU: scale * (x if x > 0 else alpha * (exp(x) - 1)), with alpha >= 0 and scale > 0.
    Derivative scale for x > 0, y + scale * alpha otherwise (from the cached output).
    exp only sees min(x, 0): no overflow for large x, and expm1 is accurate near 0.
    """

    def __init__(
            self,
            alpha: float = 1.0,
            scale: float = 1.0,
            name: str | None = None
    ):
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if scale <= 0.0:
            raise ValueError(f"scale must be positive, got {scale}")

        super().__init__(name)
        self.alpha = float(alpha)
        self.scale = float(scale)

    def function(self, x: np.ndarray) -> np.ndarray:
        negative = np.expm1(np.minimum(x, 0.0))
        negative *= self.alpha
        y = np.where(x > 0.0, x, negative)
        y *= self.scale
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = np.where(x > 0.0, self.scale, self.y + self.scale * self.alpha)
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "scale": self.scale}

from typing import Any

import numpy as np

from .activation import Activation


class LeakyReLU(Activation, type="module.activation.leaky_relu"):
    """LeakyReLU: x if x > 0 else alpha * x, with 0 <= alpha <= 1 (derivative taken as alpha at x = 0)."""

    def __init__(
            self,
            alpha: float = 0.01,
            name: str | None = None
    ):
        if not 0.0 <= alpha <= 1.0:  # max(x, alpha * x) is only valid in this range
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")

        super().__init__(name)
        self.alpha = alpha

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(x, self.alpha * x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return np.where(x > 0.0, dy, self.alpha * dy)

    def get_config(self) -> dict[str, Any]:
        return {"alpha": self.alpha}

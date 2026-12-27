from typing import Any

import numpy as np

from .activation import Activation


class Snake(Activation, type="module.activation.snake"):
    """
    Snake (Ziyin et al., 2020): x + sin(alpha * x)^2 / alpha, alpha > 0, periodic around the identity, for
    periodic signals (audio, time series). Derivative 1 + sin(2 * alpha * x).
    """

    def __init__(self, alpha: float = 1.0, name: str | None = None):
        if alpha <= 0.0:
            raise ValueError(f"alpha must be positive, got {alpha}")

        super().__init__(name)
        self.alpha = float(alpha)

    def function(self, x: np.ndarray) -> np.ndarray:
        y = self.alpha * x
        np.sin(y, out=y)
        y *= y
        y /= self.alpha
        y += x
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = 2.0 * self.alpha * x
        np.sin(gradient, out=gradient)
        gradient += 1.0
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"alpha": self.alpha}

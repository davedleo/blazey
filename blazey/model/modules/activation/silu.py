from typing import Any

import numpy as np

from .activation import Activation


class SiLU(Activation, type="module.activation.silu"):
    """
    SiLU / Swish: x * sigmoid(beta * x), beta > 0 (beta = 1 is SiLU). The sigmoid is computed as
    0.5 * (1 + tanh(z / 2)), no overflow. Derivative s * (1 + beta * x * (1 - s)), s = sigmoid(beta * x).
    """

    def __init__(self, beta: float = 1.0, name: str | None = None):
        if beta <= 0.0:
            raise ValueError(f"beta must be positive, got {beta}")

        super().__init__(name)
        self.beta = float(beta)

    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """sigmoid(beta * x), a new array."""
        s = np.tanh(0.5 * self.beta * x)
        s += 1.0
        s *= 0.5
        return s

    def function(self, x: np.ndarray) -> np.ndarray:
        y = self.sigmoid(x)
        y *= x
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        sigmoid = self.sigmoid(x)
        gradient = 1.0 - sigmoid
        gradient *= self.beta * x
        gradient += 1.0
        gradient *= sigmoid
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"beta": self.beta}

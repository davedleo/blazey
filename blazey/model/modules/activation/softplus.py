from typing import Any

import numpy as np

from .activation import Activation


class Softplus(Activation, type="module.activation.softplus"):
    """
    Softplus: log(1 + exp(beta * x)) / beta, beta > 0, a smooth ReLU (logaddexp: no overflow).
    Derivative sigmoid(beta * x).
    """

    def __init__(self, beta: float = 1.0, name: str | None = None):
        if beta <= 0.0:
            raise ValueError(f"beta must be positive, got {beta}")

        super().__init__(name)
        self.beta = float(beta)

    def function(self, x: np.ndarray) -> np.ndarray:
        y = np.logaddexp(0.0, self.beta * x)
        y /= self.beta
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = np.tanh(0.5 * self.beta * x)  # sigmoid(beta * x) = 0.5 * (1 + tanh(beta * x / 2))
        gradient += 1.0
        gradient *= 0.5
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"beta": self.beta}

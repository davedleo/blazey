from typing import Any

import numpy as np

from .activation import Activation


class Cos(Activation, type="module.activation.cos"):
    """Cos: cos(omega * x), omega > 0, periodic. Derivative -omega * sin(omega * x)."""

    def __init__(self, omega: float = 1.0, name: str | None = None):
        if omega <= 0.0:
            raise ValueError(f"omega must be positive, got {omega}")

        super().__init__(name)
        self.omega = float(omega)

    def function(self, x: np.ndarray) -> np.ndarray:
        y = self.omega * x
        return np.cos(y, out=y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = self.omega * x
        np.sin(gradient, out=gradient)
        gradient *= -self.omega
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"omega": self.omega}

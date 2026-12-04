import numpy as np

from .activation import Activation


class Sigmoid(Activation, type="module.activation.sigmoid"):
    """Sigmoid: 1 / (1 + exp(-x)), computed as 0.5 * (1 + tanh(x / 2)) (no overflow for large |x|)."""

    def __init__(
            self,
            name: str | None = None
    ):
        super().__init__(name)

    def function(self, x: np.ndarray) -> np.ndarray:
        y = np.tanh(0.5 * x)
        y += 1.0
        y *= 0.5
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return dy * self.y * (1.0 - self.y)

import numpy as np

from .activation import Activation


class Abs(Activation, type="module.activation.abs"):
    """Abs: |x|, derivative sign(x) (0 at x = 0)."""

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = np.sign(x)
        gradient *= dy
        return gradient

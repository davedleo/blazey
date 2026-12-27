import numpy as np

from .activation import Activation


class Tanhshrink(Activation, type="module.activation.tanhshrink"):
    """Tanhshrink: x - tanh(x). Derivative tanh(x)^2 = (x - y)^2, from the cached output."""

    def function(self, x: np.ndarray) -> np.ndarray:
        return x - np.tanh(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = x - self.y
        gradient *= gradient
        gradient *= dy
        return gradient

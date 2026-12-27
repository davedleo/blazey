import numpy as np

from .activation import Activation


class Softsign(Activation, type="module.activation.softsign"):
    """Softsign: x / (1 + |x|), a tanh-like squash with polynomial tails. Derivative (1 - |y|)^2."""

    def function(self, x: np.ndarray) -> np.ndarray:
        y = np.abs(x)
        y += 1.0
        return np.divide(x, y, out=y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        gradient = 1.0 - np.abs(self.y)
        gradient *= gradient
        gradient *= dy
        return gradient

import numpy as np

from .activation import Activation


class Tanh(Activation, type="module.activation.tanh"):
    """Tanh: tanh(x), derivative 1 - y^2 from the cached output."""

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return dy * (1.0 - self.y ** 2)  # ** 2 is fast (squared), unlike np.pow

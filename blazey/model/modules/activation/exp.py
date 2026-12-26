import numpy as np

from .activation import Activation


class Exp(Activation, type="module.activation.exp"):
    """Exp: e^x, derivative e^x = y from the cached output. Overflows to inf for x > 88 in float32."""

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.exp(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return dy * self.y

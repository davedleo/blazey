import numpy as np

from .activation import Activation


class Gaussian(Activation, type="module.activation.gaussian"):
    """Gaussian: exp(-x^2), the element-wise radial basis function (local, peak 1 at 0). Derivative -2 * x * y."""

    def function(self, x: np.ndarray) -> np.ndarray:
        y = x ** 2  # ** 2 is fast (squared)
        np.negative(y, out=y)
        return np.exp(y, out=y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = -2.0 * x
        gradient *= self.y
        gradient *= dy
        return gradient

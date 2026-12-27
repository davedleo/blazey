import numpy as np

from .activation import Activation


class Hardsigmoid(Activation, type="module.activation.hardsigmoid"):
    """Hardsigmoid: clip(x / 6 + 0.5, 0, 1), piecewise-linear sigmoid (MobileNetV3). Derivative 1/6 on (-3, 3)."""

    def function(self, x: np.ndarray) -> np.ndarray:
        y = x / 6.0
        y += 0.5
        return np.clip(y, 0.0, 1.0, out=y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return np.where((x > -3.0) & (x < 3.0), dy / 6.0, 0.0)

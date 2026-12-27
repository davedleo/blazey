import numpy as np

from .activation import Activation


class Hardswish(Activation, type="module.activation.hardswish"):
    """
    Hardswish: x * hardsigmoid(x) (MobileNetV3), a piecewise version of SiLU.
    Derivative 0 below -3, 1 above 3, (2x + 3) / 6 between.
    """

    def function(self, x: np.ndarray) -> np.ndarray:
        y = x / 6.0
        y += 0.5
        np.clip(y, 0.0, 1.0, out=y)
        y *= x
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = 2.0 * x
        gradient += 3.0
        gradient /= 6.0  # (2x + 3) / 6, negative between -3 and -1.5
        gradient[x <= -3.0] = 0.0
        gradient[x >= 3.0] = 1.0
        gradient *= dy
        return gradient

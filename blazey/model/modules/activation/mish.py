import numpy as np

from .activation import Activation


class Mish(Activation, type="module.activation.mish"):
    """
    Mish: x * tanh(softplus(x)) (logaddexp: no overflow).
    Derivative t + x * (1 - t^2) * sigmoid(x), t = tanh(softplus(x)).
    """

    def function(self, x: np.ndarray) -> np.ndarray:
        y = np.tanh(np.logaddexp(0.0, x))
        y *= x
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        tanh = np.tanh(np.logaddexp(0.0, x))
        sigmoid = np.tanh(0.5 * x)  # sigmoid(x) = 0.5 * (1 + tanh(x / 2))
        sigmoid += 1.0
        sigmoid *= 0.5
        gradient = 1.0 - tanh * tanh
        gradient *= x
        gradient *= sigmoid
        gradient += tanh
        gradient *= dy
        return gradient

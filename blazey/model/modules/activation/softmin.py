import numpy as np

from .softmax import Softmax


class Softmin(Softmax, type="module.activation.softmin"):
    """Softmin along axis: Softmax(-x), the smallest entries get the most mass. Derivative: minus Softmax's."""

    def function(self, x: np.ndarray) -> np.ndarray:
        return super().function(-x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        gradient = super().gradients(dy)
        return np.negative(gradient, out=gradient)

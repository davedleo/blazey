from typing import Any

import numpy as np

from .activation import Activation


class LogSoftmax(Activation, type="module.activation.log_softmax"):
    """
    LogSoftmax along axis: x - max - log(sum(exp(x - max))), stable where Log(Softmax) underflows to -inf.
    Derivative (Jacobian-vector product): dx = dy - softmax * sum(dy), softmax = exp(y).
    """

    def __init__(self, axis: int = -1, name: str | None = None):
        super().__init__(name)
        self.axis = axis

    def function(self, x: np.ndarray) -> np.ndarray:
        y = x - x.max(axis=self.axis, keepdims=True)
        y -= np.log(np.exp(y).sum(axis=self.axis, keepdims=True))
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        gradient = np.exp(self.y)  # softmax
        gradient *= -dy.sum(axis=self.axis, keepdims=True)
        gradient += dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"axis": self.axis}

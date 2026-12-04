from typing import Any

import numpy as np

from .activation import Activation


class Softmax(Activation, type="module.activation.softmax"):
    """Softmax along axis: exp(x) / sum(exp(x)), shifted by the max for stability."""

    def __init__(
            self,
            axis: int = -1,
            name: str | None = None
    ):
        super().__init__(name)
        self.axis = axis

    def function(self, x: np.ndarray) -> np.ndarray:
        y = np.exp(x - x.max(axis=self.axis, keepdims=True))
        y /= y.sum(axis=self.axis, keepdims=True)
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        # Jacobian-vector product: dx = y * (dy - sum(dy * y))
        dx = dy - (dy * self.y).sum(axis=self.axis, keepdims=True)
        dx *= self.y
        return dx

    def get_config(self) -> dict[str, Any]:
        return {"axis": self.axis}

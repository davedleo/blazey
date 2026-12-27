from typing import Any

import numpy as np

from .activation import Activation


class Threshold(Activation, type="module.activation.threshold"):
    """Threshold: x if x > threshold else value. Derivative 1 above the threshold, 0 elsewhere."""

    def __init__(self, threshold: float, value: float, name: str | None = None):
        for key, v in (("threshold", threshold), ("value", value)):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"{key} must be a number, got {v!r}")

        super().__init__(name)
        self.threshold = float(threshold)
        self.value = float(value)

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.where(x > self.threshold, x, self.value)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return np.where(x > self.threshold, dy, 0.0)

    def get_config(self) -> dict[str, Any]:
        return {"threshold": self.threshold, "value": self.value}

from typing import Any

import numpy as np

from .activation import Activation


class Hardshrink(Activation, type="module.activation.hardshrink"):
    """Hardshrink: x if |x| > threshold else 0, threshold >= 0. Derivative 1 outside [-threshold, threshold], 0 inside."""

    def __init__(self, threshold: float = 0.5, name: str | None = None):
        if threshold < 0.0:
            raise ValueError(f"threshold must be non-negative, got {threshold}")

        super().__init__(name)
        self.threshold = float(threshold)

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(x) > self.threshold, x, 0.0)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return np.where(np.abs(x) > self.threshold, dy, 0.0)

    def get_config(self) -> dict[str, Any]:
        return {"threshold": self.threshold}

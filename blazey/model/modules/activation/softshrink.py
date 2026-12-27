from typing import Any

import numpy as np

from .activation import Activation


class Softshrink(Activation, type="module.activation.softshrink"):
    """
    Softshrink (soft thresholding): x moved toward 0 by threshold >= 0, 0 inside [-threshold, threshold].
    Computed as x - clip(x, -threshold, threshold). Derivative 1 outside the range, 0 inside.
    """

    def __init__(self, threshold: float = 0.5, name: str | None = None):
        if threshold < 0.0:
            raise ValueError(f"threshold must be non-negative, got {threshold}")

        super().__init__(name)
        self.threshold = float(threshold)

    def function(self, x: np.ndarray) -> np.ndarray:
        return x - np.clip(x, -self.threshold, self.threshold)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return np.where(np.abs(x) > self.threshold, dy, 0.0)

    def get_config(self) -> dict[str, Any]:
        return {"threshold": self.threshold}

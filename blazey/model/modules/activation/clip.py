from typing import Any

import numpy as np

from .activation import Activation


class Clip(Activation, type="module.activation.clip"):
    """
    Clip: x limited to [low, high], low < high. Hardtanh is the default range [-1, 1], ReLU6 is [0, 6].
    Derivative 1 strictly inside the range, 0 outside and on the bounds.
    """

    def __init__(
            self,
            low: float = -1.0,
            high: float = 1.0,
            name: str | None = None
    ):
        if not low < high:
            raise ValueError(f"Clip needs low < high, got low={low}, high={high}")

        super().__init__(name)
        self.low = float(low)
        self.high = float(high)

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, self.low, self.high)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return np.where((x > self.low) & (x < self.high), dy, 0.0)

    def get_config(self) -> dict[str, Any]:
        return {"low": self.low, "high": self.high}

from typing import Any

import numpy as np

from .activation import Activation


class RReLU(Activation, type="module.activation.rrelu"):
    """
    RReLU (randomized leaky ReLU): x if x >= 0 else slope * x, 0 <= lower <= upper <= 1.
    In training the slope is drawn uniformly in [lower, upper] for every element (global numpy generator,
    np.random.seed for reproducibility) and cached for backward; in eval it is the mean (lower + upper) / 2.
    Derivative 1 for x >= 0, the slope otherwise.
    """

    def __init__(
            self,
            lower: float = 1.0 / 8.0,
            upper: float = 1.0 / 3.0,
            name: str | None = None
    ):
        if not 0.0 <= lower <= upper <= 1.0:
            raise ValueError(f"RReLU needs 0 <= lower <= upper <= 1, got lower={lower}, upper={upper}")

        super().__init__(name)
        self.lower = float(lower)
        self.upper = float(upper)
        self.slope: np.ndarray | None = None  # drawn by the last training forward, like the cached x and y

    def function(self, x: np.ndarray) -> np.ndarray:
        if self.is_training:
            # uniform draws float64: cast, or float32 inputs would be upcast
            self.slope = np.random.uniform(self.lower, self.upper, x.shape).astype(x.dtype, copy=False)
            return np.where(x >= 0.0, x, self.slope * x)
        return np.where(x >= 0.0, x, 0.5 * (self.lower + self.upper) * x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return np.where(x >= 0.0, dy, self.slope * dy)

    def clear(self):
        super().clear()
        self.slope = None

    def get_config(self) -> dict[str, Any]:
        return {"lower": self.lower, "upper": self.upper}

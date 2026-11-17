from typing import Any

import numpy as np

from .initializer import Initializer


class Uniform(Initializer, type="initializer.uniform"):
    """Samples from U[low, high)."""

    def __init__(self, low: float = -0.05, high: float = 0.05):
        if low >= high:
            raise ValueError(f"low must be smaller than high, got low={low}, high={high}")

        self.low = low
        self.high = high

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.random.uniform(low=self.low, high=self.high, size=shape)

    def get_config(self) -> dict[str, Any]:
        return {"low": self.low, "high": self.high}

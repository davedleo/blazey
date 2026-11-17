from typing import Any

import numpy as np

from .initializer import Initializer


class Gaussian(Initializer, type="initializer.gaussian"):
    """Samples from N(mean, std^2)."""

    def __init__(self, mean: float = 0.0, std: float = 0.05):
        if std < 0:
            raise ValueError(f"std must be non-negative, got {std}")

        self.mean = mean
        self.std = std

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.random.normal(loc=self.mean, scale=self.std, size=shape)

    def get_config(self) -> dict[str, Any]:
        return {"mean": self.mean, "std": self.std}

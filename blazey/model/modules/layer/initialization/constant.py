from typing import Any

import numpy as np

from .initializer import Initializer


class Constant(Initializer, type="initializer.constant"):
    """Fills the array with a single value."""

    def __init__(self, value: float = 0.0):
        self.value = value

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.full(shape, self.value)

    def get_config(self) -> dict[str, Any]:
        return {"value": self.value}


class Zeros(Constant, type="initializer.zeros"):
    """Fills the array with zeros (default for biases)."""

    def __init__(self):
        super().__init__(0.0)

    def get_config(self) -> dict[str, Any]:
        return dict()

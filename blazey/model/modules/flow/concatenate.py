from numbers import Integral
from typing import Any

import numpy as np

from .flow import Flow


class Concatenate(Flow, type="module.flow.concatenate"):
    """
    Joins two or more inputs along an existing axis: (N, 3) + (N, 5) -> (N, 8) with axis = -1. The inputs
    must match on every other axis, and the batch axis (0) can't be the joining one.
    Stack is a Reshape adding a size-1 axis to each input, then a Concatenate along it.

    Forward: one new array.
    Backward: dy split back at the input sizes, as views (no copy).
    """

    _n_inputs: int | None = None
    _min_inputs: int = 2

    def __init__(self, axis: int = -1, name: str | None = None):
        if isinstance(axis, bool) or not isinstance(axis, Integral):
            raise TypeError(f"axis must be an int, got {axis!r}")
        if axis == 0:
            raise ValueError("Concatenate can't join along the batch axis (0)")

        super().__init__(name)
        self.axis = int(axis)

    def function(self, *x: np.ndarray) -> np.ndarray:
        axis = self.normalize_axis(self.axis, x[0].ndim)
        try:
            return np.concatenate(x, axis=axis)
        except ValueError as error:
            shapes = ", ".join(str(xi.shape) for xi in x)
            raise ValueError(f"{self} can't join inputs of shapes {shapes} along axis {self.axis}") from error

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, ...]:
        sizes = [xi.shape[self.axis] for xi in self.x]
        return tuple(np.split(dy, np.cumsum(sizes)[:-1], axis=self.axis))

    def get_config(self) -> dict[str, Any]:
        return {"axis": self.axis}

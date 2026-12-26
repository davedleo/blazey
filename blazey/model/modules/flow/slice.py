from numbers import Integral
from typing import Any

import numpy as np

from .flow import Flow


class Slice(Flow, type="module.flow.slice"):
    """
    x[start:stop] along axis: (N, 10) -> (N, 3) with start = 2, stop = 5, axis = -1. Requires
    0 <= start < stop <= size of the axis, and the batch axis (0) can't be sliced.
    Select is a Slice(i, i + 1) followed by a Reshape dropping the axis; split is one Slice per part.

    Forward: a read-only view.
    Backward: dy written into a zero array of the input shape (one allocation).
    """

    _n_inputs: int | None = 1

    def __init__(
            self,
            start: int,
            stop: int,
            axis: int = -1,
            name: str | None = None
    ):
        if not all(isinstance(v, Integral) and not isinstance(v, bool) for v in (start, stop, axis)):
            raise TypeError(f"start, stop and axis must be ints, got {start!r}, {stop!r}, {axis!r}")
        if not 0 <= start < stop:
            raise ValueError(f"Slice needs 0 <= start < stop, got start={start}, stop={stop}")
        if axis == 0:
            raise ValueError("Slice can't slice the batch axis (0)")

        super().__init__(name)
        self.start = int(start)
        self.stop = int(stop)
        self.axis = int(axis)

        # Index built once, valid for any number of dimensions: axis = 1 -> x[:, start:stop],
        # axis = -2 -> x[..., start:stop, :]
        part = slice(self.start, self.stop)
        if self.axis >= 0:
            self.selection = (slice(None),) * self.axis + (part,)
        else:
            self.selection = (Ellipsis, part) + (slice(None),) * (-self.axis - 1)

    def function(self, x: np.ndarray) -> np.ndarray:
        size = x.shape[self.normalize_axis(self.axis, x.ndim)]
        if self.stop > size:  # numpy would clamp silently and return fewer entries
            raise ValueError(f"{self} slices [{self.start}:{self.stop}] out of an axis of size {size}")
        return self.read_only(x[self.selection])

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        dx = np.zeros_like(x)
        dx[self.selection] = dy
        return dx

    def get_config(self) -> dict[str, Any]:
        return {"start": self.start, "stop": self.stop, "axis": self.axis}

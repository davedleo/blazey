from numbers import Integral
from typing import Any

import numpy as np

from .flow import Flow


class Reshape(Flow, type="module.flow.reshape"):
    """
    Reshapes every sample: (N, ...) -> (N, *shape). shape excludes the batch axis, one entry may be -1
    (inferred from the sample size). Covers the usual special cases:
        - flatten: Reshape((-1,)), (N, C, H, W) -> (N, C * H * W)
        - unflatten: Reshape((28, 28)), (N, 784) -> (N, 28, 28)
        - squeeze / unsqueeze: remove or add 1s, (N, 1, H) <-> (N, H)

    Forward: a read-only view (no copy when x is contiguous).
    Backward: dy reshaped back to the input shape (a view too).
    """

    _n_inputs: int | None = 1  # Flow accepts any number by default

    def __init__(self, shape: tuple[int, ...], name: str | None = None):
        shape = tuple(shape)
        if not all(isinstance(d, Integral) and not isinstance(d, bool) for d in shape):
            raise TypeError(f"shape entries must be ints, got {shape}")
        if any(d == 0 or d < -1 for d in shape):
            raise ValueError(f"shape entries must be positive or -1, got {shape}")
        if shape.count(-1) > 1:
            raise ValueError(f"shape can infer one entry at most (one -1), got {shape}")

        super().__init__(name)
        self.shape = tuple(int(d) for d in shape)

    def function(self, x: np.ndarray) -> np.ndarray:
        try:
            y = x.reshape(len(x), *self.shape)
        except ValueError as error:
            raise ValueError(f"{self} can't reshape samples of shape {x.shape[1:]} into {self.shape}") from error
        return self.read_only(y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        return dy.reshape(x.shape)

    def get_config(self) -> dict[str, Any]:
        return {"shape": list(self.shape)}

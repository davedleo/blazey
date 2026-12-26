from numbers import Integral
from typing import Any

import numpy as np

from .flow import Flow


class Permute(Flow, type="module.flow.permute"):
    """
    Reorders the axes: (N, H, W, C) -> (N, C, H, W) with axes = (0, 3, 1, 2). axes is a permutation of
    0..n-1 that keeps the batch axis first (axes[0] = 0).

    Forward: a read-only view (strided: the next operation that needs contiguous memory copies it).
    Backward: dy permuted back with the inverse permutation, computed once.
    """

    _n_inputs: int | None = 1

    def __init__(self, axes: tuple[int, ...], name: str | None = None):
        axes = tuple(axes)
        if not all(isinstance(a, Integral) and not isinstance(a, bool) for a in axes):
            raise TypeError(f"axes must be ints, got {axes}")
        if not axes or sorted(axes) != list(range(len(axes))):
            raise ValueError(f"axes must be a permutation of 0..{len(axes) - 1}, got {axes}")
        if axes[0] != 0:
            raise ValueError(f"axes must keep the batch axis first (axes[0] = 0), got {axes}")

        super().__init__(name)
        self.forward_permutation = tuple(int(a) for a in axes)
        self.backward_permutation = tuple(int(i) for i in np.argsort(self.forward_permutation))

    def function(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != len(self.forward_permutation):
            raise ValueError(f"{self} permutes {len(self.forward_permutation)} axes, got a {x.ndim}-d input")
        return self.read_only(np.transpose(x, self.forward_permutation))

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return np.transpose(dy, self.backward_permutation)

    def get_config(self) -> dict[str, Any]:
        return {"axes": list(self.forward_permutation)}

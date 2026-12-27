from typing import Any

import numpy as np

from .layer import Layer


class Dropout(Layer, type="module.layer.dropout"):
    """
    Inverted dropout (Srivastava et al., 2014): in training each unit is zeroed with probability p, 0 <= p < 1,
    and the kept ones are scaled by 1 / (1 - p), so every unit keeps its expected value and eval is the identity
    (the input itself is returned). Masks are drawn from the global numpy generator (np.random.seed).

    shared_axes: the axes along which one draw is shared, never the batch axis (0). The mask has size 1 there and
    is broadcast, so the dropped unit is everything along those axes. Standard settings:

        network        input              shared_axes   drops                                   typical p
        MLP            (N, F)             ()            single features                         0.2 - 0.5
        transformer    (N, T, F)          ()            single values                           0.1
        CNN 1d         (N, C, L)          (2,)          whole channels (torch Dropout1d)        0.1 - 0.3
        CNN 2d         (N, C, H, W)       (2, 3)        whole feature maps (torch Dropout2d)    0.1 - 0.3
        CNN 3d         (N, C, D, H, W)    (2, 3, 4)     whole volumes (torch Dropout3d)         0.1 - 0.3
        RNN            (N, T, F)          (1,)          the same features at every time step    0.2 - 0.5
                                                        (locked / variational dropout)

    In conv nets neighbouring positions of a channel are correlated, so dropping single values barely
    regularizes: whole channels must go. Whole samples are DropPath.

    Derivative: dy * mask, the cached 0 or 1 / (1 - p) array, broadcast.
    """

    def __init__(
            self,
            p: float = 0.5,
            shared_axes: tuple[int, ...] = (),
            name: str | None = None
    ):
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p < 1.0:
            raise ValueError(f"p must be a number in [0, 1), got {p!r}")
        shared_axes = tuple(shared_axes)
        if any(isinstance(a, bool) or not isinstance(a, int) for a in shared_axes):
            raise TypeError(f"shared_axes must be ints, got {shared_axes!r}")
        if len(set(shared_axes)) != len(shared_axes):
            raise ValueError(f"shared_axes must be unique, got {shared_axes}")
        if 0 in shared_axes:
            raise ValueError("shared_axes can't include the batch axis (0): one draw would drop the whole batch")

        super().__init__(name)
        self.p = float(p)
        self.shared_axes = shared_axes

    def mask_shape(self, x: np.ndarray) -> tuple[int, ...]:
        """x's shape with size 1 on the shared axes."""
        shape = list(x.shape)
        for axis in self.shared_axes:
            if not -x.ndim <= axis < x.ndim:
                raise ValueError(f"{self} shared axis {axis} is out of range for {x.ndim}-d inputs")
            if axis % x.ndim == 0:
                raise ValueError(f"{self} can't share the batch axis (axis {axis} of {x.ndim}-d inputs)")
            shape[axis] = 1
        return tuple(shape)

    def function(self, x: np.ndarray) -> np.ndarray:
        if not self.is_training or self.p == 0.0:  # p = 0 is how configs switch dropout off: skip the draws
            return x

        mask = (np.random.random(self.mask_shape(x)) >= self.p).astype(x.dtype)
        mask /= 1.0 - self.p
        self.cache["mask"] = mask
        return x * mask

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        if self.p == 0.0:
            return dy
        return dy * self.cache["mask"]

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p, "shared_axes": list(self.shared_axes)}

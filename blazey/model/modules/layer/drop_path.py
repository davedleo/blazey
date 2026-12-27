from typing import Any

import numpy as np

from .dropout import Dropout


class DropPath(Dropout, type="module.layer.drop_path"):
    """
    Stochastic depth (Huang et al., 2016): drops whole samples, one draw per sample shared by every other axis,
    any input dimensions. On a residual branch, x + DropPath(f(x)) skips the block for a fraction p of the
    samples (ViT, ConvNeXt); kept samples are scaled by 1 / (1 - p) as in Dropout.
    """

    def __init__(self, p: float = 0.5, name: str | None = None):
        super().__init__(p, name=name)

    def mask_shape(self, x: np.ndarray) -> tuple[int, ...]:
        return (x.shape[0],) + (1,) * (x.ndim - 1)

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p}

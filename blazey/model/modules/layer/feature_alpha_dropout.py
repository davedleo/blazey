from typing import Any

import numpy as np

from .alpha_dropout import AlphaDropout


class FeatureAlphaDropout(AlphaDropout, type="module.layer.feature_alpha_dropout"):
    """AlphaDropout of whole channels of (N, C, *spatial), any number of spatial axes: for SELU conv nets."""

    def __init__(self, p: float = 0.5, name: str | None = None):
        super().__init__(p, name=name)

    def mask_shape(self, x: np.ndarray) -> tuple[int, ...]:
        return x.shape[:2] + (1,) * (x.ndim - 2)

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p}

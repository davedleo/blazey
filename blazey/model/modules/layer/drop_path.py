# drop_path.py
from typing import Any

import numpy as np

from .dropout import Dropout


class DropPath(Dropout, type="module.layer.drop_path"):
    
    def __init__(self, p: float = 0.5, name: str | None = None):
        super().__init__(p, name=name)

    def mask_shape(self, x: np.ndarray) -> tuple[int, ...]:
        return (x.shape[0],) + (1,) * (x.ndim - 1)

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p}
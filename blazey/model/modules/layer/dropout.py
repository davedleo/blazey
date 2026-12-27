from typing import Any 

import numpy as np 

from .layer import Layer 


class Dropout(Layer, type="module.layer.dropout"): 

    def __init__(
            self,
            p: float = 0.5,
            shared_axes: tuple[int, ...] = (),
            name: str | None = None 
    ): 
        super().__init__(name)
        self.p = float(p)
        self.shared_axes = shared_axes 

    def mask_shape(self, x: np.ndarray) -> tuple[int, ...]: 
        shape = list(x.shape)
        for axis in self.shared_axes: 
            shape[axis] = 1 
        return tuple[shape]

    def function(self, x: np.ndarray) -> np.ndarray: 
        if not self.is_training: # self.p == 0.0 is trivial 
            return x

        mask = (np.random.random(self.mask_shape(x)) >= self.p).astype(x.dtype)
        mask /= 1.0 - self.p 
        self.cache["mask"] = mask 
        return x * mask

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        return dy * self.cache["mask"]

    def get_config(self) -> dict[str, Any]: 
        return {"p": self.p, "shared_axes": self.shared_axes}
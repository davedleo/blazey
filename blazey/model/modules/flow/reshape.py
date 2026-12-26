from typing import Any 

import numpy as np 

from .flow import Flow 


class Reshape(Flow, type="module.flow.reshape"): 

    def __init__(self, shape: tuple[int, ...], name: str | None = None): 
        super().__init__(name)
        self.shape = shape 

    def function(self, x: np.ndarray) -> np.ndarray: 
        return self.read_only(x.reshape(len(x), *self.shape))

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        (x,) = self.x 
        return dy.reshape(x.shape)

    def get_config(self) -> dict[str, Any]: 
        return {"shape": self.shape}
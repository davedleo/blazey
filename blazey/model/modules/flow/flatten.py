from typing import Any

import numpy as np 

from .flow import Flow 


class Flatten(Flow, type="module.flow.flatten"): 

    def __init__(self, start: int = 1, name: str | None = None): 
        super().__init__(name)
        self.start = start 

    def function(self, x: np.ndarray) -> np.ndarray: 
        return self.read_only(x.reshape(*x.shape[:self.start], -1))

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        (x,) = self.x 
        return dy.reshape(x.shape)

    def get_config(self) -> dict[str, Any]: 
        return {"start": self.start}
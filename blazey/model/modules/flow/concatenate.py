from typing import Any 

import numpy as np 

from .flow import Flow 


class Concatenate(Flow, type="module.flow.concatenate"): 

    _n_inputs: int | None = None 

    def __init__(self, axis: int = -1, name: str | None = None): 
        super().__init__(name)
        self.axis = axis 

    def function(self, *x: np.ndarray) -> np.ndarray: 
        return np.concatenate(x, axis=self.axis)

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        sizes = [xi.shape[self.axis] for xi in self.x]
        return tuple(np.split(dy, np.cumsum(sizes)[:-1], axis=self.axis))

    def get_config(self): 
        return {"axis": self.axis}
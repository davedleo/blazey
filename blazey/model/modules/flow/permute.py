from typing import Any 

import numpy as np 

from .flow import Flow 


class Permute(Flow, type="module.flow.permute"): 

    _n_inputs: int | None = 1 

    def __init__(self, axes: tuple[int, ...], name: str | None = None): 
        super().__init__(name)
        self.forward_permutation = axes 
        self.backward_permutation = tuple(int(i) for i in np.argsort(self.axes))

    def function(self, x: np.ndarray) -> np.ndarray: 
        return self.read_only(np.transpose(x, self.forward_permutation))

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        return np.transpose(dy, self.backward_permutation)
    
    def get_config(self) -> dict[str, Any]: 
        return {
            "forward_permutation": self.forward_permutation,
            "backward_permutation": self.backward_permutation
        }
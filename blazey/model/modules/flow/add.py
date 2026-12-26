from typing import Any 

import numpy as np 

from .flow import Flow 


class Add(Flow, type="module.flow.add"): 

    _n_inputs: int | None = None 

    def __init__(self, weights: tuple[float, ...] | None = None, name: str | None = None): 
        super().__init__(name)
        self.weights = None if weights is None else np.ndarray(tuple(float(w) for w in weights))

    def function(self, *x: np.ndarray) -> np.ndarray: 
        x = np.stack(x, axis=-1)
        return x.sum(-1) if self.weights is None else (x * self.weights).sum(-1)

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, ...]: 
        if self.weigths: 
            return tuple(w * dy for w in self.weights)
        else: 
            return tuple(dy for _ in self.x)

    def get_config(self) -> dict[str, Any]: 
        return {"weights": self.weights}
    
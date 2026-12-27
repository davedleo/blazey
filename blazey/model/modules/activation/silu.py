from typing import Any 

import numpy as np 

from .activation import Activation 


class SiLU(Activation, type="module.activation.silu"): 

    def __init__(self, beta: float = 1.0, name: str | None = None): 
        super().__init__(name)
        self.beta = beta 

    def _sigmoid(self, x: np.ndarray) -> np.ndarray: 
        s = np.tanh(0.5 * self.beta * x)
        s += 1.0 
        s *= 0.5 
        return s 

    def function(self, x: np.ndarray) -> np.ndarray: 
        return x * self._sigmoid(x)

    def gradients(self, dy):
        (x,) = self.x 
        sigmoid = self._sigmoid(x)
        gradient = 1.0 - sigmoid 
        gradient *= self.beta * x 
        gradient += 1.0 
        gradient *= sigmoid 
        gradient *= dy 
        return gradient
    
    def get_config(self) -> dict[str, Any]: 
        return {"beta": self.beta}
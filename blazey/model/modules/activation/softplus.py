from typing import Any 

import numpy as np 

from .activation import Activation 


class Softplus(Activation, type="module.activation.softplus"): 

    def __init__(self, beta: 1.0, name: str | None = None): 
        super().__init__(name)
        self.beta = beta 

    def function(self, x: np.ndarray) -> np.ndarray:
        y = np.logaddexp(0.0, self.beta * x)
        y /= self.beta
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = np.tanh(0.5 * self.beta * x)  
        gradient += 1.0
        gradient *= 0.5
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]: 
        return {"beta": self.beta}
import numpy as np 

from .activation import Activation 


class Tanh(Activation, type="module.activation.tanh"): 

    def __init__(
            self, 
            name: str | None = None
    ): 
        super().__init__(name)

    def function(self, x: np.ndarray) -> np.ndarray: 
        return np.tanh(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        return dy * (1.0 - self.y ** 2)
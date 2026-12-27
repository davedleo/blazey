from typing import Any 

import numpy as np 

from .activation import Activation 


class ELU(Activation, type="module.activations.elu"): 

    def __init__(
            self, 
            alpha: float = 1.0, 
            scale: float = 1.0,
            name: str | None = None
    ): 
        super().__init__(name)
        self.alpha = alpha 
        self.scale = scale 

    def function(self, x: np.ndarray) -> np.ndarray: 
        negative = np.expm1(np.minimum(x, 0.0))
        negative *= self.alpha 
        y = np.where(x > 0.0, x, negative)
        y *= self.scale 
        return y 

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        (x,) = self.x 
        gradient = np.where(x > 0.0, self.scale, self.y + self.scale * self.alpha)
        gradient *= dy 
        return gradient

    def get_config(self) -> dict[str, Any]: 
        return {"alpha": self.alpha, "scale": self.scale}
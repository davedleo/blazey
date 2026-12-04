import numpy as np

from .activation import Activation 


class ReLU(Activation, type="module.activation.relu"): 
    """ReLU"""

    def __init__(
            self,
            name: str | None = None
    ): 
        super().__init__(name)

    def function(self, x: np.ndarray) -> np.ndarray: 
        return np.maximum(x, 0.0)

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        (x,) = self.x 
        return np.where(x > 0.0, dy, 0.0)
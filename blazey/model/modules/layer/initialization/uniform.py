import numpy as np 

from blazey.model.modules.layer.initialization import Initializer 


class Uniform(Initializer): 

    def __init__(
            self, 
            low: float = 0.0,
            high: float = 1.0
    ): 
        super().__init__("Uniform")
        self.low = low 
        self.high = high

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray: 
        return np.random.uniform(low=self.low, high=self.high, size=shape)
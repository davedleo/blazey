import numpy as np 

from blazey.model.modules.layer.initialization import Initializer 


class Gaussian(Initializer): 

    def __init__(
            self, 
            mean: float = 0.0,
            std: float = 1.0
    ): 
        super().__init__("Gaussian")
        self.mean = mean 
        self.std = std

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray: 
        return np.random.normal(loc=self.mean, scale=self.std, size=shape)
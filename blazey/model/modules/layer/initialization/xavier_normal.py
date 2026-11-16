from math import sqrt 

import numpy as np 

from blazey.model.modules.layer.initialization import Initializer 


class XavierNormal(Initializer): 

    def __init__(
            self, 
            gain: float = 1.0
    ): 
        super().__init__("XavierNormal")
        self.gain = gain

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray: 
        fan_in = self._fan_in(shape)
        fan_out = self._fan_out(shape)
        std = self.gain * sqrt(2.0 / (fan_in + fan_out))
        return np.random.normal(0.0, std, shape)
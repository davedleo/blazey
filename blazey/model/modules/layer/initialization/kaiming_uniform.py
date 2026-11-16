from math import sqrt 

import numpy as np 

from blazey.model.modules.layer.initialization import Initializer 


class KaimingUniform(Initializer): 

    def __init__(
            self, 
            gain: float = 1.0,
            fan_mode: str = "in"
    ): 
        super().__init__("KaimingUniform")
        self.gain = gain 
        
        if fan_mode not in {"in", "out", "avg"}: 
            raise ValueError()
        
        self.fan_mode = fan_mode

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray: 
        if self.fan_mode == "in": 
            fan = self._fan_in(shape)
        elif self.fan_mode == "out": 
            fan = self._fan_out(shape)
        else: # avg 
            fan_in = self._fan_in(shape)
            fan_out = self._fan_out(shape)
            fan = 0.5 * (fan_in + fan_out)
        
        r = self.gain * sqrt(3.0 / fan)

        return np.random.uniform(-r, r, shape)
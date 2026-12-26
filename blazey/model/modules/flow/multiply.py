from typing import Any 

import numpy as np 

from .flow import Flow 


class Multiply(Flow, type="module.flow.multiply"): 

    _n_inputs: int | None = None 

    def function(self, *x: np.ndarray) -> np.ndarray: 
        y = x[0] * x[1]
        for xi in x[2:]: 
            y *= xi 

        return y 

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, ...]:
    
        prefix = [dy]
        for xi in self.x[:-1]:
            prefix.append(prefix[-1] * xi)

        dx = [None] * len(self.x)
        dx[-1] = prefix[-1]
        suffix = self.x[-1]  
        for i in range(len(self.x) - 2, -1, -1):
            dx[i] = prefix[i] * suffix
            if i > 0:
                suffix = suffix * self.x[i]
        return tuple(dx)


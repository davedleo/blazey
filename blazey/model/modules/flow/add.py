import numpy as np 

from .flow import Flow 


class Add(Flow, type="module.flow.add"): 

    _n_inputs: int | None = None 

    def function(self, *x: np.ndarray) -> np.ndarray: 
        if len(x) == 1: 
            return x[0].copy()

        y = x[0] + x[1]

        for xi in x[2:]: 
            y += xi 

        return y 

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray]: 
        return tuple(dy for _ in self.x) # gradient is 1
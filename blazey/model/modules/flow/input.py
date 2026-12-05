import numpy as np 

from .flow import Flow  


class Input(Flow, type="module.flow.input"): 

    def function(self, x: np.ndarray) -> np.ndarray: 
        return self.read_only(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        return dy 
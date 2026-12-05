import numpy as np 

from .flow import Flow 
from blazey.model.modules.module import Module


class Output(Flow, type="module.flow.output"): 

    def function(self, x: np.ndarray) -> np.ndarray: 
        return self.read_only(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        return dy 

    def link(self, module: Module): 
        raise ValueError()
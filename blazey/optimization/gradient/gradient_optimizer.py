from abc import abstractmethod 
from typing import Any 

import numpy as np 

from blazey.model.modules import Module
from blazey.optimization.optimizer import Optimizer 


class GradientOptimizer(Optimizer): 

    _family: str = "gradient"

    def __init__(self, modules: dict[str, Module]): 
        super().__init__(modules)
        self.state: dict[str, dict[str, np.ndarray]] = {param["key"]: dict for param in self.params}

    @abstractmethod 
    def update(self, param: dict[str, Any], state: dict[str, np.ndarray]): 
        pass

    def step(self): 
        self.steps +=1 
        for param in self.params: 
            self.update(param, self.state[param["key"]])

    def zero_grads(self): 
        for param in self.params: 
            param["grad"].fill(0)
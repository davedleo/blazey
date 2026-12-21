from typing import Any

import numpy as np 

from blazey.model.modules import Module
from .gradient_optimizer import GradientOptimizer 
from .regularization import Regularizer 


class StochasticGradientDescent(GradientOptimizer, type="optimizer.stochastic_gradient_descent"):

    def __init__(
            self, 
            modules: dict[str, Module],
            lr: float = 1e-3,
            beta: float = 0.0,
            dampening: float = 0.0,
            nesterov: bool = False, 
            regularizer: Regularizer | str | dict | None = None,
            decouple_regularization: bool = False
    ): 
        super().__init__(modules, lr, regularizer, decouple_regularization)
        self.beta = beta 
        self.dampening = dampening 
        self.nesterov = nesterov  

    def update(self, param: dict[str, Any], state: dict[str, np.ndarray]): 
        d = self.direction[param] 

        if self.beta: 
            if "momentum" not in state: 
                state["momentum"] = d.copy()
            else: 
                momentum = state["momentum"]
                momentum *= self.beta  
                momentum += (1.0 - self.dampening) * d 
            momentum = state["momentum"]

            if self.nesterov: 
                d += self.beta * momentum 
            else: 
                d = momentum 
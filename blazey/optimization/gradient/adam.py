from typing import Any 

import numpy as np

from blazey.model.modules import Module 
from .gradient_optimizer import GradientOptimizer 
from .regularization import Regularizer 


class Adam(GradientOptimizer, type="optimizer.gradient.adam"): 

    def __init__(
            self, 
            modules: dict[str, Module],
            lr: float = 1e-3,
            beta1: float = 0.9, 
            beta2: float = 0.999,
            eps: float = 1e-8,
            amsgrad: bool = False,
            regularizer: Regularizer | str | dict | None = None,
            decouple_regularization: bool = False
    ): 
        super().__init__(modules, lr, regularizer, decouple_regularization)
        self.beta1 = beta1 
        self.beta2 = beta2
        self.eps = eps 
        self.amsgrad = amsgrad 

    def update(self, param: dict[str, Any], state: dict[str, np.ndarray]): 
        d = self.direction(param)

        if "first_moment" not in state: 
            state["first_moment"] = np.zeros_like(d)
            state["second_moment"] = np.zeros_like(d)
        
            if self.amsgrad: 
                state["max_second_moment"] = np.zeros_like(d)

        m = state["first_moment"]
        m *= self.beta1 
        m += (1.0 - self.beta1) * d

        v = state["second_moment"]
        v *= self.beta2 
        v += (1.0 - self.beta2) * d 

        if self.amsgrad: 
            state["max_second_moment"] = np.maximum(state["max_second_moment"], v)
            v = state["max_second_moment"]

        t = self.steps 
        bias_correction1 = 1.0 - self.beta1 ** t 
        bias_correction2 = 1.0 - self.beta2 ** t 

        d = np.sqrt(v)
        d /= np.sqrt(bias_correction2)
        d *= self.eps 
        d = m / d 
        param["param"] -= (self.lr / bias_correction1) * d 

    def get_config(self) -> dict[str, Any]: 
        return {
            **super().get_config(),
            "beta1": self.beta1, 
            "beta2": self.beta2,
            "eps": self.eps,
            "amsgrad": self.amsgrad
        }
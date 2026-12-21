from abc import abstractmethod 
from typing import Any 

import numpy as np 

from blazey.model.modules import Module
from blazey.optimization.optimizer import Optimizer 
from .regularization import Regularizer


class GradientOptimizer(Optimizer): 

    _family: str = "gradient"

    def __init__(
            self, 
            modules: dict[str, Module], 
            lr: float,
            regularizer: Regularizer | str | dict | None = None,
            decouple_regularization: bool = False
        ): 
        super().__init__(modules)
        self.lr = lr 
        self.regularizer = Regularizer.get(regularizer) if regularizer is not None else None
        self.decouple_regularization = decouple_regularization
        
        self.state: dict[str, dict[str, np.ndarray]] = {param["key"]: dict for param in self.params}

    @abstractmethod 
    def update(self, param: dict[str, Any], state: dict[str, np.ndarray]): 
        pass

    def _regularize(self, param: dict[str, Any]) -> bool: 
        return self.regularizer is not None and param["regularized"]

    def step(self): 
        self.steps +=1 
        for param in self.params: 
            if self._regularize(param) and self.decouple_regularization: 
                param["param"] -= self.lr * self.regularizer.gradient(param["param"])
            self.update(param, self.state[param["key"]])

    def direction(self, param: dict[str, Any]) -> np.ndarray: 
        d = param["grad"].copy()
        if self._regularize(param) and not self.decouple_regularization: 
            d += self.regularizer.gradient(param["param"])
        return d

    def zero_grads(self): 
        for param in self.params: 
            param["grad"].fill(0)

    def get_config(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "regularizer": self.regularizer.to_config() if self.regularizer is not None else None,
            "decoupled": self.decoupled,
        }
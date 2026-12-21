from abc import abstractmethod
from typing import Callable

import numpy as np

from blazey.model.modules import Module
from blazey.optimization.optimizer import Optimizer


class GradientFreeOptimizer(Optimizer):
    _family: str = "gradient_free"

    def __init__(self, modules: dict[str, Module]):
        super().__init__(modules)
        self.size = sum(param["param"].size for param in self.params)

    def step(self, evaluate: Callable[[], float]) -> float:
        self.steps += 1
        return self.search(evaluate)

    @abstractmethod
    def search(self, evaluate: Callable[[], float]) -> float:
        pass

    def get_vector(self) -> np.ndarray:
        return np.concatenate([param["param"].ravel() for param in self.params])

    def set_vector(self, vector: np.ndarray):
        start = 0
        for param in self.params:
            end = start + param["param"].size
            param["param"][...] = vector[start:end].reshape(param["param"].shape)
            start = end

from abc import ABC, abstractmethod
from typing import Any 

import numpy as np 

from blazey.registry import REGULARIZER, parse_type


class Regularizer(ABC):

    _registry: dict[str, type["Regularizer"]] = dict()

    _type: str = REGULARIZER

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        if type is not None:
            parse_type(type, REGULARIZER)
            cls._type = type
            Regularizer._registry[type] = cls

    def __init__(self, gamma: float, forward_evaluation: bool = False): 
        self.gamma = gamma  
        self.forward_evaluation = forward_evaluation

    @classmethod
    def get(cls, spec: "Regularizer | str | dict") -> "Regularizer":
        if isinstance(spec, Regularizer):
            return spec
        if isinstance(spec, str):
            return Regularizer._registry[spec]()
        config = dict(spec)
        return Regularizer._registry[config.pop("type")](**config)

    @abstractmethod 
    def function(self, param: np.ndarray) -> float: 
        pass

    @abstractmethod
    def gradient(self, param: np.ndarray) -> np.ndarray: 
        pass 

    def forward(self, param: np.ndarray) -> float | None: 
        if self.forward_evaluation: 
            return self.function(param)

    def get_config(self) -> dict[str, Any]:
        return {"gamma": self.gamma, "forward_evaluation": self.forward_evaluation}

    def to_config(self) -> dict[str, Any]:
        return {"type": self._type, **self.get_config()}
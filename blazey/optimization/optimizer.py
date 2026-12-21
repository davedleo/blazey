from abc import ABC, abstractmethod 
from typing import Any 

import numpy as np 

from blazey.model.modules import Module 
from blazey.registry import OPTIMIZER, parse_type 


class Optimizer(ABC): 

    _registry: dict[str, type["Optimizer"]] = dict()

    _type: str = OPTIMIZER 
    _root: str = OPTIMIZER 
    _family: str = OPTIMIZER

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        if type is not None: 
            _, family, _ = parse_type(type, OPTIMIZER)
            if cls._family != OPTIMIZER and family != cls._family: 
                raise ValueError()
            cls._type = type 
            cls._family = family  
            Optimizer._registry[type] = cls 

    def __init__(self, modules: dict[str, Module]): 
        self.steps = 0
        self.state: dict = dict() 
        self.params: list[dict[str, Any]] = list()
        for module_key, module in modules.items(): 
            for param_name, param in module.params.items(): 
                self.params.append({
                    "key": module_key,
                    "param": param, 
                    "grad": module.grads[param_name],
                    "regularized": param_name in module.regularized
                })

    @property 
    def type(self) -> str: 
        return self._type 

    @property 
    def family(self) -> str: 
        return self._family 

    @classmethod 
    def from_type(cls, key: str) -> "type[Optimizer]": 
        return Optimizer._registry[key]

    @staticmethod 
    def _copy(state: dict | np.ndarray): 
        if isinstance(state, dict): 
            return {k: Optimizer._copy(v) for k, v in state.items()}
        if isinstance(state, np.ndarray): 
            return state.copy()
        return state

    def get_config(self) -> dict[str, Any]: 
        return dict() 

    def get_state(self) -> dict: 
        return {"steps": self.steps, "state": self._copy(self.state)}

    def load_state(self, state: dict): 
        self.steps = state["steps"]
        self.state = self._copy(state)
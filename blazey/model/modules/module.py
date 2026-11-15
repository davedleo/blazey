from abc import ABC, abstractmethod 

import numpy as np


class Module(ABC): 

    def __init__(self, name: str): 
        self._type = f"module.{name}"
        self._module_type = name.split(".")[0]
        self._is_layer = self._module_type == "layer"
        self._is_training: bool = False
        self.next: dict[str, "Module"] = dict()
        self.prev: dict[str, "Module"] = dict()
        self.x = np.ndarray | tuple[np.ndarray, ...] | None = None
        self.y = np.ndarray | tuple[np.ndarray, ...] | None = None
        self.dy = np.ndarray | tuple[np.ndarray, ...] | None = None
        self.params: dict[str, np.ndarray] = dict()
        self.buffers: dict[str, np.ndarray] = dict()
        self.grads: dict[str, np.ndarray] = dict()

    def __str__(self) -> str: 
        return ".".join([s for s in self._type.split(".")])

    def __repr__(self) -> str: 
        return self.__str__()

    @property 
    def type(self) -> str: 
        return self._type

    @abstractmethod
    def function(self, **x: np.ndarray) -> np.ndarray | tuple[np.ndarray]: 
        pass 

    @abstractmethod
    def gradients(self, **y: np.ndarray) -> np.ndarray | tuple[np.ndarray] | None: 
        pass

    def link(self, module: "Module"): 
        # Loss is a sink and the previous module of a loss has to be one module only (use flow based modules for aggregating)
        if module._module_type == "loss": 
            module.prev = self 

        else: 
            if module not in self.next: 
                self.next.append(module)
            if self not in module.prev: 
                module.prev.append(self)

    def forward(self, **x: np.ndarray) -> np.ndarray | tuple[np.ndarray]: 
        y = self.function(x)

        if self._is_training: 
            self.x = x
            self.y = y

        return y

    def backward(self, **y: np.ndarray) -> np.ndarray | tuple[np.ndarray]: 
        pass

    def train(self): 
        self._is_training = True 

    def eval(self): 
        self._is_training = False 

    def clear(self): 
        self.x = None 
        self.y = None 
        self.dy = None 
        if self._is_layer: 
            self.grads = dict()

    def get_params(self) -> dict[str, np.ndarray]: 
        return self.params

    def get_buffers(self) -> dict[str, np.ndarray]: 
        return self.buffers 

    def get_grads(self) -> dict[str, np.ndarray]: 
        return self.grads 

    def load_params(self, params: dict[str, np.ndarray]): 
        for k, v in params: 
            if k in self.params: 
                self.params[k] = v 

    def load_buffers(self, buffers: dict[str, np.ndarray]): 
        for k, v in buffers: 
            if k in self.buffers: 
                self.buffers[k] = v

    def load_grads(self, grads: dict[str, np.ndarray]): 
        for k, v in grads: 
            if k in self.params: 
                self.grads[k] = v 
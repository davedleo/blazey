from abc import ABC, abstractmethod 

import numpy as np


class Module(ABC): 

    def __init__(self, name: str): 
        self._type = f"module.{name}"
        self._is_layer = "layer" in name
        self._is_training: bool = False
        self.next: list["Module"] = []
        self.prev: list["Module"] = []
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
    def forward(self, **x: np.ndarray): 
        pass 

    @abstractmethod
    def backward(self, **x: np.ndarray): 
        pass

    def train(self): 
        self._is_training = True 

    def eval(self): 
        self._is_training = False 

    def clear(self): 
        self.x = None 
        self.y = None 
        self.dy = None 
        if len(self.params) > 0: 
            self.grads = dict()
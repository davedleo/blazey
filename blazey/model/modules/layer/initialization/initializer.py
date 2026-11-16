from abc import ABC, abstractmethod 

import numpy as np 


DTYPE = np.float32


class Initializer(ABC): 

    def __init__(self, name: str | None = None): 
        self._name: str | None = name 

    def _fan_in(self, shape: tuple[int, ...]) -> int:
        if len(shape) == 2:
            fan_in = shape[0]
        elif len(shape) == 3:
            fan_in = shape[1] * shape[2]
        elif len(shape) == 4:
            fan_in = shape[1] * shape[2] * shape[3]
        else:
            raise ValueError()
        return fan_in

    def _fan_out(self, shape: tuple[int, ...]) -> int:
        if len(shape) == 2:
            fan_out = shape[1]
        elif len(shape) == 3:
            fan_out = shape[0] * shape[2]
        elif len(shape) == 4:
            fan_out = shape[0] * shape[2] * shape[3]
        else:
            raise ValueError()
        return fan_out

    @abstractmethod
    def initialize(self, shape: tuple[np.ndarray, ...]) -> np.ndarray: 
        pass
        
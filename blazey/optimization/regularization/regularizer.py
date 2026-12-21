from abc import ABC, abstractmethod 

import numpy as np 


class Regularizer(ABC):

    def __init__(self, gamma: float = 1e-4, forward_evaluation: bool = False): 
        self.gamma = gamma  
        self.forward_evaluation = forward_evaluation

    @abstractmethod 
    def function(self, param: np.ndarray) -> float: 
        pass

    @abstractmethod
    def gradient(self, param: np.ndarray) -> np.ndarray: 
        pass 

    def forward(self, param: np.ndarray) -> float | None: 
        if self.forward_evaluation: 
            return self.function(param)
import numpy as np 

from .regularizer import Regularizer 

class L2(Regularizer, type="regularizer.l2"): 

    def __init__(self, gamma: float = 1e-4, forward_evaluation: bool = False): 
        super().__init__(gamma, forward_evaluation)

    def function(self, param: np.ndarray) -> float: 
        return 0.5 * self.gamma * np.vdot(param, param)

    def gradient(self, param: np.ndarray) -> float: 
        return self.gamma * param
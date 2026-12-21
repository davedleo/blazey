import numpy as np 

from .regularizer import Regularizer 


class ElasticNet(Regularizer, type="regularizer.elastic_net"): 

    def __init__(
            self, 
            l1: float = 0.5,
            l2: float = 0.5,
            normalize: bool = False,
            gamma: float = 1e-4,
            forward_evaluation: bool = False
    ): 
        super().__init__(gamma, forward_evaluation)
        if normalize: 
            w_tot = l1 + l2 
            l1 = l1 / w_tot 
            l2 = l2 / w_tot  

        self.l1 = l1 
        self.l2 = l2

    def function(self, param: np.ndarray) -> float: 
        l1 = np.abs(param).sum()
        l2 = 0.5 * np.vdot(param, param).sum()
        penalty = self.l1 * l1 + self.l2 * l2 
        return self.gamma * penalty

    def gradient(self, param: np.ndarray) -> np.ndarray: 
        l1 = np.sign(param)
        l2 = param 
        gradient = self.l1 * l1 + self.l2 * l2 
        return self.gamma * gradient
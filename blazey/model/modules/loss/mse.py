import numpy as np 

from .loss import Loss 
from blazey.model.modules.module import Module  


class MSE(Loss, type="module.loss.mse"): 

    _n_inputs: int = 2 

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray: 
        d = y_pred - y_true 
        return np.vdot(d, d) / d.size 

    def gradients(self, dy: None) -> tuple[None, np.ndarray]: 
        y_true, y_pred = self.x 
        dx = y_pred - y_true 
        dx *= 2.0 / dx.size 
        return None, dx
import numpy as np 

from .loss import Loss 


class CrossEntropy(Loss, name="module.loss.cross_entropy"): 

    _n_inputs: int = 2 

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray: 
        z = y_pred - y_pred.max(axis=-1, keepdims=True)
        e = np.exp(z)
        s = e.sum(axis=-1, keepdims=True)
        z -= np.log(s)
        n = y_pred.size // y_pred.shape[-1]

        if self._is_training: 
            e /= s 
            self.cache["p"] = e 

        return -np.vdot(y_true, z) / n 

    def gradients(self, dy: None) -> tuple[None, np.ndarray]:
        y_true, y_pred = self.x
        dx = self.cache["p"] - y_true
        dx *= 1.0 / (dx.size // dx.shape[-1])
        return None, dx
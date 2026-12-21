import numpy as np

from .regularizer import Regularizer


class L1(Regularizer, type="regularizer.l1"):

    def __init__(self, gamma: float = 1e-4, forward_evaluation: bool = False):
        super().__init__(gamma, forward_evaluation)

    def function(self, param: np.ndarray) -> float:
        return self.gamma * np.abs(param).sum()

    def gradient(self, param: np.ndarray) -> np.ndarray:
        return self.gamma * np.sign(param)

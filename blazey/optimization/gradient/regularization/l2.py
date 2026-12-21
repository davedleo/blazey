import numpy as np

from .regularizer import Regularizer


class L2(Regularizer, type="regularizer.l2"):
    """
    Ridge penalty (weight decay), shrinks params proportionally to their size.

        function(w) = gamma / 2 * sum(w ** 2)
        gradient(w) = gamma * w
    """

    def __init__(self, gamma: float = 1e-4, forward_evaluation: bool = False):
        super().__init__(gamma, forward_evaluation)

    def function(self, param: np.ndarray) -> float:
        return 0.5 * self.gamma * float(np.vdot(param, param))

    def gradient(self, param: np.ndarray) -> np.ndarray:
        return self.gamma * param

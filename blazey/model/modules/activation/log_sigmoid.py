import numpy as np

from .activation import Activation


class LogSigmoid(Activation, type="module.activation.log_sigmoid"):
    """
    LogSigmoid: log(sigmoid(x)) = -log(1 + exp(-x)), stable where Log(Sigmoid) underflows to -inf.
    Derivative sigmoid(-x) = 1 - sigmoid(x).
    """

    def function(self, x: np.ndarray) -> np.ndarray:
        y = np.logaddexp(0.0, -x)
        return np.negative(y, out=y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        gradient = np.tanh(-0.5 * x)  # sigmoid(-x) = 0.5 * (1 + tanh(-x / 2))
        gradient += 1.0
        gradient *= 0.5
        gradient *= dy
        return gradient

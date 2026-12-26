from typing import Any

import numpy as np

from .activation import Activation


class Log(Activation, type="module.activation.log"):
    """
    Log: ln(x + eps), defined for x >= 0. eps keeps log(0) and the derivative 1 / (x + eps) finite
    (eps = 0 gives the plain logarithm).
    """

    def __init__(self, eps: float = 1e-7, name: str | None = None):
        eps = self.check_eps(eps)
        super().__init__(name)
        self.eps = eps

    def function(self, x: np.ndarray) -> np.ndarray:
        y = x + self.eps
        return np.log(y, out=y)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        base = x + self.eps
        return np.divide(dy, base, out=base)

    def get_config(self) -> dict[str, Any]:
        return {"eps": self.eps}

import math
from typing import Any

import numpy as np

from .activation import Activation

SQRT_2 = math.sqrt(2.0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def erf(z: np.ndarray) -> np.ndarray:
    t = 1.0 / (1.0 + 0.3275911 * np.abs(z))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.copysign(1.0 - poly * np.exp(-z * z), z)


class GELU(Activation, type="module.activation.gelu"): 

    def __init__(self, approximate: bool = False, name: str | None = None): 
        super().__init__(name)
        self.approximate = approximate

    def function(self, x: np.ndarray) -> np.ndarray: 
        if self.approximate: 
            y = np.tanh(SQRT_2_OVER_PI * (x * 0.044715 * x ** 3))
        else: 
            y = erf(x / SQRT_2)
        y += 1.0 
        y *= 0.5 * x 
        return y 

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        if self.approximate:
            t = np.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x ** 3))
            g = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * SQRT_2_OVER_PI * (1.0 + 3 * 0.044715 * x ** 2)
        else:
            g = 0.5 * (1.0 + erf(x / SQRT_2)) + x * INV_SQRT_2PI * np.exp(-0.5 * x ** 2)
        g *= dy
        return g

    def get_config(self) -> dict[str, Any]: 
        return {"approximate": self.approximate}
import math
from typing import Any

import numpy as np

from .activation import Activation

SQRT_2 = math.sqrt(2.0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
CUBIC = 0.044715  # coefficient of the tanh approximation


def erfc(z: np.ndarray) -> np.ndarray:
    """
    Complementary error function, Numerical Recipes Chebyshev fit (relative error < 1.2e-7 everywhere, so
    the tails stay accurate): numpy has no erf. Computed for |z|, then erfc(z) = 2 - erfc(-z) for z < 0.
    """
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * a)
    poly = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (
        0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    result = t * np.exp(poly - a * a)
    return np.where(z >= 0.0, result, 2.0 - result)


def normal_cdf(x: np.ndarray) -> np.ndarray:
    """Phi(x) = 0.5 * erfc(-x / sqrt(2)): accurate in relative terms in the left tail, where Phi is tiny."""
    return 0.5 * erfc(-x / SQRT_2)


class GELU(Activation, type="module.activation.gelu"):
    """
    GELU: x * Phi(x), Phi the standard normal CDF, computed with an erfc approximation (relative error
    < 1.2e-7).
    approximate = True uses the tanh form 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))),
    cheaper (the GPT-2 variant).

    Derivative: Phi(x) + x * phi(x) (exact form, phi the standard normal density), the derivative of the
    tanh form otherwise.
    """

    def __init__(self, approximate: bool = False, name: str | None = None):
        if not isinstance(approximate, bool):
            raise TypeError(f"approximate must be a bool, got {approximate!r}")

        super().__init__(name)
        self.approximate = approximate

    def function(self, x: np.ndarray) -> np.ndarray:
        if self.approximate:
            y = np.tanh(SQRT_2_OVER_PI * (x + CUBIC * x ** 3))
            y += 1.0
            y *= 0.5 * x
            return y
        y = normal_cdf(x)
        y *= x
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        if self.approximate:
            tanh = np.tanh(SQRT_2_OVER_PI * (x + CUBIC * x ** 3))
            gradient = 0.5 * x * (1.0 - tanh ** 2) * SQRT_2_OVER_PI * (1.0 + 3.0 * CUBIC * x ** 2)
            gradient += 0.5 * (1.0 + tanh)
        else:
            gradient = x * INV_SQRT_2PI * np.exp(-0.5 * x ** 2)
            gradient += normal_cdf(x)
        gradient *= dy
        return gradient

    def get_config(self) -> dict[str, Any]:
        return {"approximate": self.approximate}

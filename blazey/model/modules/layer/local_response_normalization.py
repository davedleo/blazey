from typing import Any

import numpy as np

from .layer import Layer


class LocalResponseNormalization(Layer, type="module.layer.local_response_normalization"):
    """
    Krizhevsky et al. (2012, AlexNet): divides each channel of (N, C, *spatial) by the activity of its size
    neighbouring channels, c - size // 2 to c + (size - 1) // 2, zero padded at the edges (as torch). No parameters,
    same computation in training and eval.

        d = k + alpha / size * window_sum(x^2)
        y = x * d^(-beta)

    Derivative: dy * d^(-beta) - 2 * alpha * beta / size * x * window_sum_T(dy * x * d^(-beta - 1)), where the
    transposed window (before and after swapped) gathers the channels whose window contains c.
    """

    def __init__(
            self,
            size: int,
            alpha: float = 1e-4,
            beta: float = 0.75,
            k: float = 1.0,
            name: str | None = None
    ):
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"size must be a positive int, got {size!r}")
        if alpha < 0 or beta < 0:
            raise ValueError(f"alpha and beta must be non-negative, got alpha={alpha}, beta={beta}")
        if k <= 0:
            raise ValueError(f"k must be positive (it keeps d away from 0), got {k}")

        super().__init__(name)
        self.size = size
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.k = float(k)

    @staticmethod
    def window_sum(a: np.ndarray, before: int, after: int) -> np.ndarray:
        """Sum over the channels c - before to c + after (axis 1, zero padded): size shifted adds, size is small."""
        channels = a.shape[1]
        padding = [(0, 0)] * a.ndim
        padding[1] = (before, after)
        padded = np.pad(a, padding)
        s = padded[:, :channels].copy()
        for shift in range(1, before + after + 1):
            s += padded[:, shift:shift + channels]
        return s

    def function(self, x: np.ndarray) -> np.ndarray:
        if x.ndim < 2:
            raise ValueError(f"{self} expects inputs of shape (N, C, ...), got {x.shape}")

        d = self.window_sum(x * x, self.size // 2, (self.size - 1) // 2)
        d *= self.alpha / self.size
        d += self.k
        scale = d ** -self.beta

        if self.is_training:
            self.cache["d"] = d
            self.cache["scale"] = scale

        return x * scale

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        d, scale = self.cache["d"], self.cache["scale"]

        t = dy * x
        t *= scale
        t /= d  # dy * x * d^(-beta - 1)
        dx = self.window_sum(t, (self.size - 1) // 2, self.size // 2)  # transposed window
        dx *= -2.0 * self.alpha * self.beta / self.size
        dx *= x
        dx += dy * scale
        return dx

    def get_config(self) -> dict[str, Any]:
        return {"size": self.size, "alpha": self.alpha, "beta": self.beta, "k": self.k}
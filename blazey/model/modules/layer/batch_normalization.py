from typing import Any

import numpy as np

from .layer import Layer


class BatchNormalization(Layer, type="module.layer.batch_normalization"):
    """
    Ioffe & Szegedy (2015): normalizes each channel over the batch, then applies a learned affine map.

        x_hat = (x - mean) / sqrt(var + eps)
        y = w * x_hat + b

    Input: (N, C) or (N, C, *spatial), the channel axis is 1. Statistics are computed over every axis but 1.

    Modes:
        - training: batch statistics (biased variance), running statistics updated as
          running = (1 - mu) * running + mu * batch (unbiased variance)
        - eval: running statistics, folded into a single scale and shift

    Parameters (if affine): w (ones), b (zeros), not regularized. Buffers: running_mean (zeros), running_var (ones).
    """

    def __init__(
            self,
            num_features: int,
            mu: float = 0.1,
            eps: float = 1e-5,
            affine: bool = True,
            name: str | None = None
    ):
        if not 0.0 < mu <= 1.0:  # with mu = 0 the running statistics never update
            raise ValueError(f"mu must be in (0, 1], got {mu}")
        if not isinstance(affine, bool):
            raise TypeError(f"affine must be a bool, got {affine!r}")

        super().__init__(name)
        self.num_features = num_features
        self.mu = mu
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.add_param("w", np.ones(num_features))
            self.add_param("b", np.zeros(num_features))
        self.add_buffer("running_mean", np.zeros(num_features))
        self.add_buffer("running_var", np.ones(num_features))

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _axes(x: np.ndarray) -> tuple[int, ...]:
        """Reduction axes: all but the channel axis."""
        return (0, *range(2, x.ndim))

    @staticmethod
    def _expand(v: np.ndarray, ndim: int) -> np.ndarray:
        """(C,) -> (1, C, 1, ...) to broadcast against an input with ndim dimensions."""
        return v.reshape((1, -1) + (1,) * (ndim - 2))

    def _update_running(self, mean: np.ndarray, var: np.ndarray):
        """Exponential moving average of the batch statistics (in place: keeps the references valid)."""
        self.buffers["running_mean"] *= 1.0 - self.mu
        self.buffers["running_mean"] += self.mu * mean
        self.buffers["running_var"] *= 1.0 - self.mu
        self.buffers["running_var"] += self.mu * var

    # ------------------------------------------------------------------ forward

    def function(self, x: np.ndarray) -> np.ndarray:
        if x.ndim < 2 or x.shape[1] != self.num_features:
            raise ValueError(f"expected input of shape (N, {self.num_features}, ...), got {x.shape}")

        if self._is_training:
            return self._function_train(x)
        return self._function_eval(x)

    def _function_train(self, x: np.ndarray) -> np.ndarray:
        """Normalizes with the batch statistics, updates the running ones and caches x_hat for gradients."""
        axes = self._axes(x)
        m = x.size // self.num_features

        mean = x.mean(axis=axes)
        x_c = x - self._expand(mean, x.ndim)
        var = np.mean(x_c * x_c, axis=axes)  # biased: the one the normalization (and its gradient) uses
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = x_c * self._expand(inv_std, x.ndim)

        self._update_running(mean, var * (m / max(m - 1, 1)))
        self.cache["x_hat"] = x_hat
        self.cache["inv_std"] = inv_std

        if not self.affine:
            return x_hat

        y = self._expand(self.params["w"], x.ndim) * x_hat
        y += self._expand(self.params["b"], x.ndim)
        return y

    def _function_eval(self, x: np.ndarray) -> np.ndarray:
        """Normalizes with the running statistics: w * (x - mean) / std + b folded into x * scale + shift."""
        scale = 1.0 / np.sqrt(self.buffers["running_var"] + self.eps)
        if self.affine:
            scale *= self.params["w"]
        shift = -self.buffers["running_mean"] * scale
        if self.affine:
            shift += self.params["b"]

        y = x * self._expand(scale, x.ndim)
        y += self._expand(shift, x.ndim)
        return y

    # ------------------------------------------------------------------ backward

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        x_hat = self.cache["x_hat"]
        inv_std = self.cache["inv_std"]
        axes = self._axes(dy)
        m = dy.size // self.num_features

        sum_dy = dy.sum(axis=axes)
        sum_dy_x_hat = (dy * x_hat).sum(axis=axes)

        if self.affine:
            self.grads["w"] += sum_dy_x_hat
            self.grads["b"] += sum_dy

        # dL/dx = w * inv_std / m * (m * dy - sum(dy) - x_hat * sum(dy * x_hat)), w = 1 without affine
        scale = inv_std / m
        if self.affine:
            scale = scale * self.params["w"]
        scale = self._expand(scale, dy.ndim)
        return scale * (m * dy - self._expand(sum_dy, dy.ndim) - x_hat * self._expand(sum_dy_x_hat, dy.ndim))

    def get_config(self) -> dict[str, Any]:
        return {"num_features": self.num_features, "mu": self.mu, "eps": self.eps, "affine": self.affine}

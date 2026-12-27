# rms_normalization.py
from typing import Any

import numpy as np

from .layer import Layer


class RMSNormalization(Layer, type="module.layer.rms_normalization"):

    def __init__(
            self,
            normalized_shape: int | tuple[int, ...],
            eps: float = 1e-6,
            affine: bool = True,
            name: str | None = None
    ):
        super().__init__(name)
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        self.affine = affine
        self.axes = tuple(range(-len(self.normalized_shape), 0))

        if self.affine:
            self.add_param("w", np.ones(self.normalized_shape))

    def function(self, x: np.ndarray) -> np.ndarray:
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=self.axes, keepdims=True) + self.eps)
        x_hat = x * inv_rms

        if self.is_training:
            self.cache["x_hat"] = x_hat
            self.cache["inv_rms"] = inv_rms

        if not self.affine:
            return x_hat
        return x_hat * self.params["w"]

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        x_hat = self.cache["x_hat"]

        if self.affine:
            leading = tuple(range(dy.ndim - len(self.axes)))
            self.grads["w"] += (dy * x_hat).sum(axis=leading)
            dy = dy * self.params["w"]

        dx = dy - x_hat * np.mean(dy * x_hat, axis=self.axes, keepdims=True)
        dx *= self.cache["inv_rms"]
        return dx

    def get_config(self) -> dict[str, Any]:
        return {"normalized_shape": list(self.normalized_shape), "eps": self.eps, "affine": self.affine}
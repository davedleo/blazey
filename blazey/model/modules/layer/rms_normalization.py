from typing import Any

import numpy as np

from .layer import Layer


class RMSNormalization(Layer, type="module.layer.rms_normalization"):
    """
    Zhang & Sennrich (2019): LayerNormalization without centering and shift, each sample scaled by its root mean
    square over the last axes (normalized_shape). Cheaper than LayerNormalization, used by modern transformers
    (LLaMA). Same computation in training and eval.

        x_hat = x / sqrt(mean(x^2) + eps)
        y = w * x_hat

    Derivative: inv_rms * (g - x_hat * mean(g * x_hat)), g = dy * w, means over the normalized axes.
    Parameters (if affine): w (ones), of shape normalized_shape, not regularized.
    """

    def __init__(
            self,
            normalized_shape: int | tuple[int, ...],
            eps: float = 1e-6,
            affine: bool = True,
            name: str | None = None
    ):
        normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        if not normalized_shape or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in normalized_shape):
            raise ValueError(f"normalized_shape must be positive ints, got {normalized_shape!r}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if not isinstance(affine, bool):
            raise TypeError(f"affine must be a bool, got {affine!r}")

        super().__init__(name)
        self.normalized_shape = normalized_shape
        self.eps = float(eps)
        self.affine = affine
        self.axes = tuple(range(-len(self.normalized_shape), 0))

        if self.affine:
            self.add_param("w", np.ones(self.normalized_shape))

    def function(self, x: np.ndarray) -> np.ndarray:
        if x.ndim <= len(self.normalized_shape) or x.shape[-len(self.normalized_shape):] != self.normalized_shape:
            raise ValueError(f"{self} expects inputs of shape (N, ..., *{self.normalized_shape}), got {x.shape}")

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
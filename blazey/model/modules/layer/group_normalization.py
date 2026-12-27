# group_normalization.py
from typing import Any

import numpy as np

from .layer import Layer


class GroupNormalization(Layer, type="module.layer.group_normalization"):

    def __init__(
            self,
            num_groups: int,
            num_channels: int,
            eps: float = 1e-5,
            affine: bool = True,
            name: str | None = None
    ):
        super().__init__(name)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.add_param("w", np.ones(num_channels))
            self.add_param("b", np.zeros(num_channels))

    def channel_shape(self, ndim: int) -> tuple[int, ...]:
        """(1, C, 1, ...): per-channel arrays broadcast against an (N, C, *spatial) input with ndim dimensions."""
        return (1, self.num_channels) + (1,) * (ndim - 2)

    def function(self, x: np.ndarray) -> np.ndarray:
        groups = x.reshape(x.shape[0], self.num_groups, -1)
        x_hat = groups - groups.mean(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(np.mean(x_hat * x_hat, axis=-1, keepdims=True) + self.eps)
        x_hat *= inv_std
        x_hat = x_hat.reshape(x.shape)

        if self.is_training:
            self.cache["x_hat"] = x_hat
            self.cache["inv_std"] = inv_std

        if not self.affine:
            return x_hat

        y = x_hat * self.params["w"].reshape(self.channel_shape(x.ndim))
        y += self.params["b"].reshape(self.channel_shape(x.ndim))
        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        x_hat = self.cache["x_hat"]

        if self.affine:
            axes = (0, *range(2, dy.ndim))
            self.grads["w"] += (dy * x_hat).sum(axis=axes)
            self.grads["b"] += dy.sum(axis=axes)
            dy = dy * self.params["w"].reshape(self.channel_shape(dy.ndim))

        groups = (dy.shape[0], self.num_groups, -1)
        g, x_hat = dy.reshape(groups), x_hat.reshape(groups)
        dx = g - g.mean(axis=-1, keepdims=True)
        dx -= x_hat * np.mean(g * x_hat, axis=-1, keepdims=True)
        dx *= self.cache["inv_std"]
        return dx.reshape(dy.shape)

    def get_config(self) -> dict[str, Any]:
        return {
            "num_groups": self.num_groups,
            "num_channels": self.num_channels,
            "eps": self.eps,
            "affine": self.affine
        }
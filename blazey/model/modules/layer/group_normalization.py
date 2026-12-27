from typing import Any

import numpy as np

from .layer import Layer


class GroupNormalization(Layer, type="module.layer.group_normalization"):
    """
    Wu & He (2018): splits the channels of (N, C, *spatial) into num_groups groups of consecutive channels and
    normalizes each sample over each group (its channels and spatial positions), then applies a per-channel affine
    map. Independent of the batch size, same computation in training and eval: the batch-free alternative to
    BatchNormalization for small batches. num_groups = 1 normalizes each sample over (C, *spatial); num_groups = C
    is InstanceNormalization.

    Computed on the (N, G, C / G * spatial) view (free for contiguous inputs), whose last axis holds one group:
    statistics and gradients are plain means over it, the fastest reduction layout.

    Derivative: inv_std * (g - mean(g) - x_hat * mean(g * x_hat)), g = dy * w, means over each group.
    Parameters (if affine): w (ones), b (zeros), of shape (num_channels,), not regularized.
    """

    def __init__(
            self,
            num_groups: int,
            num_channels: int,
            eps: float = 1e-5,
            affine: bool = True,
            name: str | None = None
    ):
        for key, v in (("num_groups", num_groups), ("num_channels", num_channels)):
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{key} must be a positive int, got {v!r}")
        if num_channels % num_groups:
            raise ValueError(f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if not isinstance(affine, bool):
            raise TypeError(f"affine must be a bool, got {affine!r}")

        super().__init__(name)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = float(eps)
        self.affine = affine

        if self.affine:
            self.add_param("w", np.ones(num_channels))
            self.add_param("b", np.zeros(num_channels))

    def channel_shape(self, ndim: int) -> tuple[int, ...]:
        """(1, C, 1, ...): per-channel arrays broadcast against an (N, C, *spatial) input with ndim dimensions."""
        return (1, self.num_channels) + (1,) * (ndim - 2)

    def function(self, x: np.ndarray) -> np.ndarray:
        if x.ndim < 2 or x.shape[1] != self.num_channels:
            raise ValueError(f"{self} expects inputs of shape (N, {self.num_channels}, ...), got {x.shape}")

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
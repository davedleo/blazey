from typing import Any

import numpy as np

from .layer import Layer
from .initialization import Initializer


class Linear(Layer, type="module.layer.linear"):
    """
    Affine map on the last axis: (..., in_features) -> (..., out_features).

        y = x @ w + b

    Parameters: w of shape (in_features, out_features), b of shape (out_features,) if use_bias.
    """

    def __init__(
            self,
            in_features: int,
            out_features: int,
            use_bias: bool = True,
            w_init: Initializer | str | dict = "initializer.kaiming_uniform",
            b_init: Initializer | str | dict = "initializer.zeros",
            name: str | None = None
    ):
        super().__init__(name)
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = use_bias

        self.w_init = Initializer.get(w_init)
        self._add_param("w", self.w_init.initialize((in_features, out_features)), regularized=True)

        if self.use_bias:
            self.b_init = Initializer.get(b_init)
            self._add_param("b", self.b_init.initialize((out_features,)))

    def function(self, x: np.ndarray) -> np.ndarray:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected input of shape (..., {self.in_features}), got {x.shape}")

        y = x @ self.params["w"]

        if self.use_bias:
            y += self.params["b"]  # in place: y is a fresh array

        return y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        # Leading axes (batch, sequence, ...) are flattened into one
        x_2d = x.reshape(-1, self.in_features)
        dy_2d = dy.reshape(-1, self.out_features)

        self.grads["w"] += x_2d.T @ dy_2d

        if self.use_bias:
            self.grads["b"] += dy_2d.sum(axis=0)

        return dy @ self.params["w"].T

    def get_config(self) -> dict[str, Any]:
        config = {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "use_bias": self.use_bias,
            "w_init": self.w_init.to_config()
        }

        if self.use_bias:
            config["b_init"] = self.b_init.to_config()

        return config

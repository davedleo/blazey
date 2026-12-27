from typing import Any

import numpy as np

from .layer import Layer
from .initialization import Initializer


class Bilinear(Layer, type="module.layer.bilinear"):
    """
    Bilinear map of two inputs on their last axis, (..., in1_features) and (..., in2_features) with the same
    leading axes, to (..., out_features):

        y[k] = x1 @ w[:, :, k] @ x2 + b[k]

    Computed through the 2-d view w2d = w.reshape(in1_features, in2_features * out_features), one matmul per
    contraction:
        forward:  v = x1 @ w2d, viewed as (..., in2_features, out_features) and cached;  y = x2 @ v
        backward: outer = x2 (x) dy flattened to (..., in2_features * out_features)
                  dx1 = outer @ w2d.T,  dw = x1.T @ outer,  dx2 = v @ dy

    Parameters: w of shape (in1_features, in2_features, out_features), initialized as the 2-d view so the fans
    are (in1_features, in2_features * out_features); b of shape (out_features,) if use_bias.
    """

    _n_inputs = 2

    def __init__(
            self,
            in1_features: int,
            in2_features: int,
            out_features: int,
            use_bias: bool = True,
            w_init: Initializer | str | dict = "initializer.kaiming_uniform",
            b_init: Initializer | str | dict = "initializer.zeros",
            name: str | None = None
    ):
        for key, v in (("in1_features", in1_features), ("in2_features", in2_features), ("out_features", out_features)):
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"{key} must be a positive int, got {v!r}")

        super().__init__(name)
        self.in1_features = in1_features
        self.in2_features = in2_features
        self.out_features = out_features
        self.use_bias = use_bias

        self.w_init = Initializer.get(w_init)
        w2d = self.w_init.initialize((in1_features, in2_features * out_features))
        self.add_param("w", w2d.reshape(in1_features, in2_features, out_features), regularized=True)

        if self.use_bias:
            self.b_init = Initializer.get(b_init)
            self.add_param("b", self.b_init.initialize((out_features,)))

    def function(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        if x1.shape[-1] != self.in1_features or x2.shape[-1] != self.in2_features:
            raise ValueError(
                f"{self} expects inputs of shapes (..., {self.in1_features}) and (..., {self.in2_features}), "
                f"got {x1.shape} and {x2.shape}"
            )
        if x1.shape[:-1] != x2.shape[:-1]:
            raise ValueError(f"{self} needs inputs with the same leading axes, got {x1.shape} and {x2.shape}")

        w2d = self.params["w"].reshape(self.in1_features, -1)
        v = (x1 @ w2d).reshape(*x1.shape[:-1], self.in2_features, self.out_features)

        if self.is_training:
            self.cache["v"] = v

        y = (x2[..., None, :] @ v)[..., 0, :]  # batched (1, in2) @ (in2, out): faster than einsum

        if self.use_bias:
            y += self.params["b"]  # in place: y is a fresh array

        return y

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x1, x2 = self.x
        w2d = self.params["w"].reshape(self.in1_features, -1)

        # Outer product x2 (x) dy, flattened to the columns of w2d: (..., in2_features * out_features)
        outer = (x2[..., :, None] * dy[..., None, :]).reshape(*dy.shape[:-1], -1)

        # Leading axes (batch, sequence, ...) are flattened into one
        self.grads["w"] += (x1.reshape(-1, self.in1_features).T @ outer.reshape(-1, outer.shape[-1])).reshape(
            self.params["w"].shape
        )

        if self.use_bias:
            self.grads["b"] += dy.reshape(-1, self.out_features).sum(axis=0)

        dx1 = outer @ w2d.T
        dx2 = (self.cache["v"] @ dy[..., :, None])[..., 0]  # batched (in2, out) @ (out, 1)
        return dx1, dx2

    def get_config(self) -> dict[str, Any]:
        config = {
            "in1_features": self.in1_features,
            "in2_features": self.in2_features,
            "out_features": self.out_features,
            "use_bias": self.use_bias,
            "w_init": self.w_init.to_config()
        }

        if self.use_bias:
            config["b_init"] = self.b_init.to_config()

        return config

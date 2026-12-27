from typing import Any 

import numpy as np  

from .layer import Layer 
from .initialization import Initializer 


class Bilinear(Layer, type="module.layer.bilinear"): 

    _n_inputs: int | None = 2

    def __init__(
            self,
            in1_features: int,
            in2_features: int,
            out_features: int,
            use_bias: bool = True,
            w_init: Initializer | str | None = "initializer.kaiming_uniform",
            b_init: Initializer | str | None = "initializer.zeros",
            name: str | None = None
    ):
        super().__init__(name)
        self.in1_features = in1_features 
        self.in2_features = in2_features 
        self.out_features = out_features 
        self.use_bias = use_bias 

        self.w_init = Initializer.get(w_init)
        w = self.w_init.initialize((in1_features, in2_features * out_features))
        self.add_param("w", w.reshape(in1_features, in2_features, out_features), regularized=True)

        if self.use_bias: 
            self.b_init = Initializer.get(b_init)
            self.add_param("b", self.b_init.initialize((out_features,)))

    def function(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        w1 = self.params["w"].reshape(self.in1_features, -1)
        v = (x1 @ w1).reshape(*x1.shape[:-1], self.in2_features, self.out_features)

        if self.is_training:
            self.cache["v"] = v

        y = np.einsum("...j,...jk->...k", x2, v)

        if self.use_bias:
            y += self.params["b"]

        return y

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x1, x2 = self.x
        v = self.cache["v"]
        w2 = self.params["w"].reshape(self.in1_features, -1)

        outer = (x2[..., :, None] * dy[..., None, :]).reshape(*dy.shape[:-1], -1)

        self.grads["w"] += (x1.reshape(-1, self.in1_features).T @ outer.reshape(-1, outer.shape[-1])).reshape(
            self.params["w"].shape
        )

        if self.use_bias:
            self.grads["b"] += dy.reshape(-1, self.out_features).sum(axis=0)

        dx1 = outer @ w2.T
        dx2 = np.einsum("...jk,...k->...j", v, dy)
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
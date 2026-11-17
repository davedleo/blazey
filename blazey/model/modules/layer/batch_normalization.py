from typing import Any 

import numpy as np

from blazey.model.modules.layer import Layer 


class BatchNormalization(Layer): 

    def __init__(
            self, 
            num_features: int,
            mu: float = 0.1,
            eps: float = 1e-5,
            name: str | None = None
    ): 
        if not 0.0 < mu <= 1.0: # if momentum is 0 it never updates
            raise ValueError()

        super().__init__(name)
        self.num_features = num_features 
        self.mu = mu 
        self.eps = eps

        self._add_param("w", np.ones(num_features, dtype=float))
        self._add_param("b", np.zeros(num_features, dtype=float))
        self._add_buffer("running_mean", np.zeros(num_features, dtype=float))
        self._add_buffer("running_var", np.ones(num_features, dtype=float))

    @staticmethod
    def _axes(x: np.ndarray) -> tuple[int, ...]:
        return (0, *range(2, x.ndim))

    @staticmethod
    def _expand(v: np.ndarray, ndim: int) -> np.ndarray:
        return v.reshape((1, -1) + (1,) * (ndim - 2))

    def function(self, x: np.ndarray) -> np.ndarray: 
        if self._is_training: 
            axes = self._axes(x)
            mean = x.mean(axis=axes)
            var = x.var(axis=axes, ddof=1)

            self.buffers["running_mean"] *= 1.0 - self.mu
            self.buffers["running_mean"] += self.mu * mean
            self.buffers["running_var"] *= 1.0 - self.mu 
            self.buffers["running_var"] += self.mu * var

        else: 
            mean = self.buffers["running_mean"]
            var = self.buffers["running_var"]

        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - self._expand(mean, x.ndim)) * self._expand(inv_std, x.ndim)

        if self._is_training: 
            self.cache["x_hat"] = x_hat 
            self.cache["inv_std"] = inv_std 

        return self._expand(self.params["gamma"], x.ndim) * x_hat + self._expand(self.params["beta"], x.ndim)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        x_hat = self.cache["x_hat"]
        inv_std = self.cache["inv_std"]
        axes = self._axes(dy)
        m = dy.size // self.num_features

        sum_dy = dy.sum(axis=axes)
        sum_dy_x_hat = (dy * x_hat).sum(axis=axes)

        self.grads["gamma"] += sum_dy_x_hat
        self.grads["beta"] += sum_dy

        scale = self._expand(self.params["gamma"] * inv_std / m, dy.ndim)
        return scale * (m * dy - self._expand(sum_dy, dy.ndim) - x_hat * self._expand(sum_dy_x_hat, dy.ndim))

    def get_config(self) -> dict[str, Any]:
        return {"num_features": self.num_features, "momentum": self.momentum, "eps": self.eps}
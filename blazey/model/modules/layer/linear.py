from typing import Any

import numpy as np 

from blazey.model.modules.layer import Layer 
from blazey.model.modules.layer.initialization import Initializer 


class Linear(Layer, type="layer.linear"):
    """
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
        self._add_param("w", self.w_init.initialize((in_features, out_features)))

        if self.use_bias:
            self.b_init = Initializer.get(b_init)
            self._add_param("b", self.b_init.initialize((out_features,)))

    def function(self, x: np.ndarray) -> np.ndarray: 
        y = x @ self.params["w"] 

        if self.use_bias: 
            y += self.params["b"]

        return y 

    def gradients(self, dy: np.ndarray) -> np.ndarray: 
        (x,) = self.x 
        self.grads["w"] = x.T @ dy 

        if self.use_bias: 
            self.grads["b"] += dy.sum(axis=0)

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
from numbers import Integral, Real
from typing import Any

import numpy as np

from .activation import Activation


class PReLU(Activation, type="module.activation.prelu"):
    """
    PReLU: x if x > 0 else alpha * x, alpha learnable. One alpha shared by every feature (num_parameters = 1)
    or one per feature of the last axis (num_parameters = number of features, as Linear's last axis).

    Parameters: alpha of shape (num_parameters,), initialized to init, not regularized (weight decay would
    push it to 0, turning PReLU into ReLU).
    Gradients: dx = dy where x > 0, alpha * dy elsewhere; dalpha = sum of x * dy over the entries where x <= 0.
    """

    def __init__(
            self,
            num_parameters: int = 1,
            init: float = 0.25,
            name: str | None = None
    ):
        if isinstance(num_parameters, bool) or not isinstance(num_parameters, Integral) or num_parameters < 1:
            raise ValueError(f"num_parameters must be a positive int, got {num_parameters!r}")
        if isinstance(init, bool) or not isinstance(init, Real):
            raise TypeError(f"init must be a number, got {init!r}")

        super().__init__(name)
        self.num_parameters = int(num_parameters)
        self.init = float(init)
        self.add_param("alpha", np.full(self.num_parameters, self.init))

    def function(self, x: np.ndarray) -> np.ndarray:
        if self.num_parameters > 1 and x.shape[-1] != self.num_parameters:
            raise ValueError(f"{self} has {self.num_parameters} slopes, got {x.shape[-1]} features (last axis)")
        return np.where(x > 0.0, x, self.params["alpha"] * x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        negative = np.minimum(x, 0.0)  # x where x <= 0, 0 elsewhere
        negative *= dy
        if self.num_parameters == 1:
            self.grads["alpha"] += negative.sum()
        else:
            self.grads["alpha"] += negative.reshape(-1, self.num_parameters).sum(axis=0)
        return np.where(x > 0.0, dy, self.params["alpha"] * dy)

    def get_config(self) -> dict[str, Any]:
        return {"num_parameters": self.num_parameters, "init": self.init}

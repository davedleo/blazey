from typing import Any

import numpy as np

from blazey.model.modules import Module
from .gradient_optimizer import GradientOptimizer
from .regularization import Regularizer


class StochasticGradientDescent(GradientOptimizer, type="optimizer.gradient.stochastic_gradient_descent"):
    """
    Stochastic gradient descent with momentum, dampening and Nesterov (same update as torch.optim.SGD).

        d = grad (+ regularizer gradient if coupled)
        momentum = d                                        first step
        momentum = beta * momentum + (1 - dampening) * d    next steps
        d = d + beta * momentum                             nesterov
        d = momentum                                        otherwise
        w -= lr * d

    Arguments:
        - beta: momentum coefficient, 0 disables momentum (no buffer is kept)
        - dampening: share of the new direction removed before entering the momentum buffer
        - nesterov: look-ahead along the momentum buffer (needs beta > 0 and dampening = 0)

    State:
        state[param key]["momentum"]: momentum buffer, created on the first step when beta > 0.
    """

    def __init__(
            self,
            modules: dict[str, Module],
            lr: float = 1e-3,
            beta: float = 0.0,
            dampening: float = 0.0,
            nesterov: bool = False,
            regularizer: Regularizer | str | dict | None = None,
            decouple_regularization: bool = False
    ):
        super().__init__(modules, lr, regularizer, decouple_regularization)
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        if not 0.0 <= dampening <= 1.0:
            raise ValueError(f"dampening must be in [0, 1], got {dampening}")
        if nesterov and (beta == 0.0 or dampening != 0.0):
            raise ValueError("nesterov needs beta > 0 and dampening = 0")

        self.beta = beta
        self.dampening = dampening
        self.nesterov = nesterov

    def update(self, param: dict[str, Any], state: dict[str, np.ndarray]):
        d = self.direction(param)  # new array: safe to modify in place

        if self.beta:
            if "momentum" not in state:
                state["momentum"] = d.copy()
            else:
                momentum = state["momentum"]
                momentum *= self.beta
                momentum += (1.0 - self.dampening) * d
            momentum = state["momentum"]

            if self.nesterov:
                d += self.beta * momentum
            else:
                d = momentum

        param["param"] -= self.lr * d

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "beta": self.beta,
            "dampening": self.dampening,
            "nesterov": self.nesterov
        }

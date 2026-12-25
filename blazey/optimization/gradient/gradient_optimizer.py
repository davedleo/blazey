from abc import abstractmethod
from typing import Any

import numpy as np

from blazey.model.modules import Module
from blazey.optimization.optimizer import Optimizer
from .regularization import Regularizer


class GradientOptimizer(Optimizer):
    """
    Base class of the optimizers driven by the gradients accumulated in the modules (family "gradient").

    Step (after model.backward()):
        for every param: [decoupled regularization], then update(param, state[param key])

    Regularization (only on the params flagged as regularized by their module, e.g. weights but not biases):
        - coupled (default): the regularizer gradient is added to the loss gradient in direction(), so it goes
          through momentum and adaptive scaling like the loss gradient (classic L2 / weight decay in SGD)
        - decoupled: the regularizer gradient is applied directly to the param before update,
          w -= lr * regularizer.gradient(w), independent of the optimizer statistics (AdamW style)

    State:
        state[param key] is a dict of per-param buffers (e.g. {"momentum": array}), created by update.

    Subclasses implement update(param, state), typically: d = self.direction(param), transform d with the
    buffers, then param["param"] -= self.lr * d (in place).
    """

    _family: str = "gradient"

    def __init__(
            self,
            modules: dict[str, Module],
            lr: float,
            regularizer: Regularizer | str | dict | None = None,
            decouple_regularization: bool = False
    ):
        super().__init__(modules)
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")

        self.lr = lr
        self.regularizer = Regularizer.get(regularizer) if regularizer is not None else None
        self.decouple_regularization = decouple_regularization

        self.state: dict[str, dict[str, np.ndarray]] = {param["key"]: dict() for param in self.params}

    # ------------------------------------------------------------------ step

    def step(self):
        """Updates every param in place from its accumulated gradient."""
        self.steps += 1
        for param in self.params:
            if self.decouple_regularization and self.is_regularized(param):
                param["param"] -= self.lr * self.regularizer.gradient(param["param"])
            self.update(param, self.state[param["key"]])

    @abstractmethod
    def update(self, param: dict[str, Any], state: dict[str, np.ndarray]):
        """Update math of one param, in place. state holds its buffers between steps."""
        pass

    def direction(self, param: dict[str, Any]) -> np.ndarray:
        """New array: the param gradient, plus the regularizer gradient when coupled."""
        d = param["grad"].copy()
        if not self.decouple_regularization and self.is_regularized(param):
            d += self.regularizer.gradient(param["param"])
        return d

    def zero_grads(self):
        """Resets the accumulated gradients of the optimized params."""
        for param in self.params:
            param["grad"].fill(0)

    def is_regularized(self, param: dict[str, Any]) -> bool:
        """Whether the regularizer applies to param: a regularizer is set and the module flags param as regularized."""
        return self.regularizer is not None and param["regularized"]

    # ------------------------------------------------------------------ config

    def get_config(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "regularizer": self.regularizer.to_config() if self.regularizer is not None else None,
            "decouple_regularization": self.decouple_regularization
        }

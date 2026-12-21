from typing import Any

import numpy as np

from blazey.model.modules import Module
from .gradient_optimizer import GradientOptimizer
from .regularization import Regularizer


class Adam(GradientOptimizer, type="optimizer.gradient.adam"):
    """
    Adam with optional AMSGrad (same update as torch.optim.Adam). With decouple_regularization it is AdamW.

        d = grad (+ regularizer gradient if coupled)
        m = beta1 * m + (1 - beta1) * d           first moment: running mean of the direction
        v = beta2 * v + (1 - beta2) * d ** 2      second moment: running mean of its square, per coordinate
        v_max = max(v_max, v), v = v_max          amsgrad only: v never shrinks
        w -= lr / (1 - beta1 ** t) * m / (sqrt(v / (1 - beta2 ** t)) + eps)

    The (1 - beta ** t) terms correct the bias of m and v toward 0 in the first steps (they start at 0).

    Arguments:
        - beta1, beta2: decay coefficients of the first and second moments, in [0, 1)
        - eps: added to the denominator for numerical stability
        - amsgrad: use the running max of the second moment (non-increasing step sizes)

    State:
        state[param key]: "first_moment", "second_moment" and, with amsgrad, "max_second_moment",
        created on the first step.
    """

    def __init__(
            self,
            modules: dict[str, Module],
            lr: float = 1e-3,
            beta1: float = 0.9,
            beta2: float = 0.999,
            eps: float = 1e-8,
            amsgrad: bool = False,
            regularizer: Regularizer | str | dict | None = None,
            decouple_regularization: bool = False
    ):
        super().__init__(modules, lr, regularizer, decouple_regularization)
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.amsgrad = amsgrad

    def update(self, param: dict[str, Any], state: dict[str, np.ndarray]):
        d = self.direction(param)  # new array: reused as scratch below

        if "first_moment" not in state:
            state["first_moment"] = np.zeros_like(d)
            state["second_moment"] = np.zeros_like(d)
            if self.amsgrad:
                state["max_second_moment"] = np.zeros_like(d)

        m = state["first_moment"]
        m *= self.beta1
        m += (1.0 - self.beta1) * d

        v = state["second_moment"]
        d *= d  # d ** 2, d is not needed anymore
        v *= self.beta2
        v += (1.0 - self.beta2) * d

        if self.amsgrad:
            np.maximum(state["max_second_moment"], v, out=state["max_second_moment"])
            v = state["max_second_moment"]

        t = self.steps
        bias_correction1 = 1.0 - self.beta1 ** t
        bias_correction2 = 1.0 - self.beta2 ** t

        # Denominator built in the scratch d: sqrt(v) / sqrt(bias_correction2) + eps
        np.sqrt(v, out=d)
        d /= np.sqrt(bias_correction2)
        d += self.eps
        np.divide(m, d, out=d)
        param["param"] -= (self.lr / bias_correction1) * d

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "amsgrad": self.amsgrad
        }

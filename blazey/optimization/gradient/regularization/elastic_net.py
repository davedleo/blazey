from typing import Any

import numpy as np

from .regularizer import Regularizer


class ElasticNet(Regularizer, type="regularizer.elastic_net"):
    """
    Weighted mix of L1 and L2.

        function(w) = gamma * (l1 * sum(|w|) + l2 / 2 * sum(w ** 2))
        gradient(w) = gamma * (l1 * sign(w) + l2 * w)

    normalize rescales l1 and l2 to sum to 1 (the stored config holds the rescaled values).
    """

    def __init__(
            self,
            l1: float = 0.5,
            l2: float = 0.5,
            normalize: bool = False,
            gamma: float = 1e-4,
            forward_evaluation: bool = False
    ):
        super().__init__(gamma, forward_evaluation)
        if l1 < 0 or l2 < 0:
            raise ValueError(f"l1 and l2 must be non-negative, got l1={l1}, l2={l2}")

        if normalize:
            total = l1 + l2
            if total == 0:
                raise ValueError("normalize needs l1 + l2 > 0")
            l1 = l1 / total
            l2 = l2 / total

        self.l1 = l1
        self.l2 = l2

    def function(self, param: np.ndarray) -> float:
        l1 = float(np.abs(param).sum())
        l2 = 0.5 * float(np.vdot(param, param))
        return self.gamma * (self.l1 * l1 + self.l2 * l2)

    def gradient(self, param: np.ndarray) -> np.ndarray:
        return self.gamma * (self.l1 * np.sign(param) + self.l2 * param)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "l1": self.l1, "l2": self.l2}

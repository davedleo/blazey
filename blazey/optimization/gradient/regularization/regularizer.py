from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from blazey.registry import REGULARIZER, Registrable


class Regularizer(Registrable, ABC, root=REGULARIZER):
    """
    Base class of the parameter penalties plugged into the gradient optimizers.

    Identity:
        - type: class lineage "regularizer.<name>" (e.g. "regularizer.l2"), set at class definition,
          validated by blazey.registry.parse_type
        - root and family: always "regularizer" (no families, two-segment keys)

    Roles:
        - the module says which params are regularized (module.regularized)
        - the regularizer says what the penalty is: function(w) (value) and gradient(w)
        - the optimizer says how it is applied (coupled or decoupled)

    Usage:
        optimizers accept a Regularizer, a type string ("regularizer.l2") or a config dict
        ({"type": "regularizer.l2", "gamma": 1e-3}), resolved with Regularizer.get.

    Subclasses are declared as `class L2(Regularizer, type="regularizer.l2")` and implement
    `function`, `gradient` and `get_config` (when they add constructor arguments).
    """

    def __init__(self, gamma: float):
        if gamma < 0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")

        self.gamma = gamma

    # ------------------------------------------------------------------ math (to implement)

    @abstractmethod
    def function(self, param: np.ndarray) -> float:
        """Penalty value of param."""
        pass

    @abstractmethod
    def gradient(self, param: np.ndarray) -> np.ndarray:
        """Penalty gradient w.r.t. param, a new array of the same shape."""
        pass

    # ------------------------------------------------------------------ config

    def get_config(self) -> dict[str, Any]:
        return {"gamma": self.gamma}

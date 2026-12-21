from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from blazey.registry import REGULARIZER, parse_type


class Regularizer(ABC):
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

    _registry: dict[str, type["Regularizer"]] = dict()

    _type: str = REGULARIZER
    _root: str = REGULARIZER
    _family: str = REGULARIZER

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        if type is not None:
            _, family, _ = parse_type(type, REGULARIZER)
            if type in Regularizer._registry:
                raise ValueError(f"regularizer type '{type}' already registered")
            cls._type = type
            cls._family = family
            Regularizer._registry[type] = cls

    def __init__(self, gamma: float, forward_evaluation: bool = False):
        if gamma < 0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")

        self.gamma = gamma
        self.forward_evaluation = forward_evaluation

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{self.__class__.__name__}({args})"

    # ------------------------------------------------------------------ identity

    @property
    def type(self) -> str:
        """Class lineage, e.g. "regularizer.l2"."""
        return self._type

    @property
    def root(self) -> str:
        """Root of the hierarchy, always "regularizer"."""
        return self._root

    @property
    def family(self) -> str:
        """Family of the regularizer: always "regularizer" (regularizers have no families)."""
        return self._family

    @classmethod
    def from_type(cls, key: str) -> "type[Regularizer]":
        """Returns the class registered under key."""
        if key not in Regularizer._registry:
            raise KeyError(f"unknown regularizer type '{key}', available: {sorted(Regularizer._registry)}")
        return Regularizer._registry[key]

    @classmethod
    def get(cls, spec: "Regularizer | str | dict[str, Any]") -> "Regularizer":
        """
        Resolves a regularizer specification:
            - Regularizer: returned as is
            - str: type key, the class is built with its default arguments
            - dict: config as returned by to_config ({"type": ..., **constructor arguments})
        """
        if isinstance(spec, Regularizer):
            return spec
        if isinstance(spec, str):
            return cls.from_type(spec)()
        if isinstance(spec, dict):
            config = dict(spec)
            key = config.pop("type")
            return cls.from_type(key)(**config)
        raise TypeError(f"expected Regularizer, str or dict, got {spec.__class__.__name__}")

    # ------------------------------------------------------------------ math (to implement)

    @abstractmethod
    def function(self, param: np.ndarray) -> float:
        """Penalty value of param."""
        pass

    @abstractmethod
    def gradient(self, param: np.ndarray) -> np.ndarray:
        """Penalty gradient w.r.t. param, a new array of the same shape."""
        pass

    def forward(self, param: np.ndarray) -> float | None:
        """Penalty value if forward_evaluation is on, None otherwise (skips the computation)."""
        if self.forward_evaluation:
            return self.function(param)
        return None

    # ------------------------------------------------------------------ config

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments (extend in subclasses)."""
        return {"gamma": self.gamma, "forward_evaluation": self.forward_evaluation}

    def to_config(self) -> dict[str, Any]:
        """Full specification, inverse of Regularizer.get: {"type": ..., **get_config()}."""
        return {"type": self._type, **self.get_config()}

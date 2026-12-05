from abc import ABC, abstractmethod
from math import prod
from typing import Any

import numpy as np

from blazey.dtype import DTYPE
from blazey.registry import INITIALIZER, parse_type


class Initializer(ABC):
    """
    Base class of the parameter initializers used by layers.

    Identity:
        - type: class lineage "initializer.<name>" (e.g. "initializer.xavier_uniform"), set at class definition,
          validated by blazey.registry.parse_type
        - root: first segment of type, always "initializer"
        - family: always "initializer" too, since initializers have no families (two-segment keys)

    Usage:
        - layers accept an Initializer, a type string ("initializer.zeros") or a config dict
          ({"type": "initializer.kaiming_normal", "gain": 1.0}), resolved with Initializer.get
        - initialize(shape) returns a freshly sampled array, cast to DTYPE (float32)
        - randomness comes from the global numpy generator (np.random.seed for reproducibility)

    Shape conventions (used to compute the fans):
        - linear: (in, out), the layer computes x @ W
        - convolution: (out, in, *kernel)

    Subclasses are declared as `class Zeros(Initializer, type="initializer.zeros")` and implement
    `sample` (the math) and `get_config` (constructor arguments).
    """

    _registry: dict[str, type["Initializer"]] = dict()

    _type: str = INITIALIZER
    _root: str = INITIALIZER
    _family: str = INITIALIZER

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        if type is not None:
            _, family, _ = parse_type(type, INITIALIZER)
            if type in Initializer._registry:
                raise ValueError(f"initializer type '{type}' already registered")
            cls._type = type
            cls._family = family
            Initializer._registry[type] = cls

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{self.__class__.__name__}({args})"

    # ------------------------------------------------------------------ identity

    @property
    def type(self) -> str:
        """Class lineage, e.g. "initializer.xavier_uniform"."""
        return self._type

    @property
    def root(self) -> str:
        """Root of the hierarchy: the first segment of type, always "initializer"."""
        return self._root

    @property
    def family(self) -> str:
        """Family of the initializer: always "initializer" (initializers have no families)."""
        return self._family

    @classmethod
    def from_type(cls, key: str) -> "type[Initializer]":
        """Returns the class registered under key."""
        if key not in Initializer._registry:
            raise KeyError(f"unknown initializer type '{key}', available: {sorted(Initializer._registry)}")
        return Initializer._registry[key]

    @classmethod
    def get(cls, spec: "Initializer | str | dict[str, Any]") -> "Initializer":
        """
        Resolves an initializer specification:
            - Initializer: returned as is
            - str: type key, the class is built with its default arguments
            - dict: config as returned by to_config ({"type": ..., **constructor arguments})
        """
        if isinstance(spec, Initializer):
            return spec
        if isinstance(spec, str):
            return cls.from_type(spec)()
        if isinstance(spec, dict):
            config = dict(spec)
            key = config.pop("type")
            return cls.from_type(key)(**config)
        raise TypeError(f"expected Initializer, str or dict, got {spec.__class__.__name__}")

    # ------------------------------------------------------------------ initialization

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray:
        """Returns a freshly sampled DTYPE array of the given shape (any sequence of ints is accepted)."""
        # Cast here, not in sample: subclasses can't forget it (no copy if sample already returns DTYPE)
        return np.asarray(self.sample(tuple(shape)), dtype=DTYPE)

    # ------------------------------------------------------------------ math (to implement)

    @abstractmethod
    def sample(self, shape: tuple[int, ...]) -> np.ndarray:
        """Initialization math. Returns a new array of the given shape."""
        pass

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments (override in subclasses)."""
        return dict()

    def to_config(self) -> dict[str, Any]:
        """Full specification, inverse of Initializer.get: {"type": ..., **get_config()}."""
        return {"type": self._type, **self.get_config()}

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _fans(shape: tuple[int, ...]) -> tuple[int, int]:
        """Returns (fan_in, fan_out) following the shape conventions of the class docstring."""
        if len(shape) < 2:
            raise ValueError(f"fans need a shape with at least 2 dimensions, got {shape}")
        if len(shape) == 2:
            return shape[0], shape[1]

        receptive_field = prod(shape[2:])
        return shape[1] * receptive_field, shape[0] * receptive_field

from abc import ABC, abstractmethod
from math import prod
from typing import Any

import numpy as np

from blazey.dtype import DTYPE
from blazey.registry import INITIALIZER, Registrable


class Initializer(Registrable, ABC, root=INITIALIZER):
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

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def fans(shape: tuple[int, ...]) -> tuple[int, int]:
        """Returns (fan_in, fan_out) following the shape conventions of the class docstring."""
        if len(shape) < 2:
            raise ValueError(f"fans need a shape with at least 2 dimensions, got {shape}")
        if len(shape) == 2:
            return shape[0], shape[1]

        receptive_field = prod(shape[2:])
        return shape[1] * receptive_field, shape[0] * receptive_field

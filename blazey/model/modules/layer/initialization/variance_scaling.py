from math import sqrt
from typing import Any, Literal

import numpy as np

from .initializer import Initializer


FanMode = Literal["in", "out", "avg"]
Distribution = Literal["normal", "uniform"]


class VarianceScaling(Initializer, type="initializer.variance_scaling"):
    """
    Zero-mean samples with standard deviation gain / sqrt(fan).

    fan, depending on mode:
        - "in": fan_in, preserves the variance of the activations in the forward pass
        - "out": fan_out, preserves the variance of the gradients in the backward pass
        - "avg": (fan_in + fan_out) / 2, compromise between the two

    distribution:
        - "normal": N(0, std^2)
        - "uniform": U[-r, r) with r = sqrt(3) * std (same variance)

    Xavier and Kaiming are presets of this class.
    """

    def __init__(self, gain: float = 1.0, mode: FanMode = "in", distribution: Distribution = "normal"):
        if mode not in ("in", "out", "avg"):
            raise ValueError(f"mode must be 'in', 'out' or 'avg', got '{mode}'")
        if distribution not in ("normal", "uniform"):
            raise ValueError(f"distribution must be 'normal' or 'uniform', got '{distribution}'")

        self.gain = gain
        self.mode = mode
        self.distribution = distribution

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray:
        fan_in, fan_out = self._fans(shape)
        if self.mode == "in":
            fan = fan_in
        elif self.mode == "out":
            fan = fan_out
        else:
            fan = 0.5 * (fan_in + fan_out)

        std = self.gain / sqrt(fan)

        if self.distribution == "normal":
            return np.random.normal(loc=0.0, scale=std, size=shape)

        r = sqrt(3.0) * std
        return np.random.uniform(low=-r, high=r, size=shape)

    def get_config(self) -> dict[str, Any]:
        return {"gain": self.gain, "mode": self.mode, "distribution": self.distribution}


class XavierNormal(VarianceScaling, type="initializer.xavier_normal"):
    """Glorot & Bengio (2010): N(0, gain^2 * 2 / (fan_in + fan_out)). Suited to tanh / sigmoid."""

    def __init__(self, gain: float = 1.0):
        super().__init__(gain=gain, mode="avg", distribution="normal")

    def get_config(self) -> dict[str, Any]:
        return {"gain": self.gain}


class XavierUniform(VarianceScaling, type="initializer.xavier_uniform"):
    """Glorot & Bengio (2010): U[-r, r) with r = gain * sqrt(6 / (fan_in + fan_out)). Suited to tanh / sigmoid."""

    def __init__(self, gain: float = 1.0):
        super().__init__(gain=gain, mode="avg", distribution="uniform")

    def get_config(self) -> dict[str, Any]:
        return {"gain": self.gain}


class KaimingNormal(VarianceScaling, type="initializer.kaiming_normal"):
    """He et al. (2015): N(0, gain^2 / fan). The default gain sqrt(2) is suited to ReLU, gain 1 gives LeCun."""

    def __init__(self, gain: float = sqrt(2.0), mode: FanMode = "in"):
        super().__init__(gain=gain, mode=mode, distribution="normal")

    def get_config(self) -> dict[str, Any]:
        return {"gain": self.gain, "mode": self.mode}


class KaimingUniform(VarianceScaling, type="initializer.kaiming_uniform"):
    """He et al. (2015): U[-r, r) with r = gain * sqrt(3 / fan). The default gain sqrt(2) is suited to ReLU."""

    def __init__(self, gain: float = sqrt(2.0), mode: FanMode = "in"):
        super().__init__(gain=gain, mode=mode, distribution="uniform")

    def get_config(self) -> dict[str, Any]:
        return {"gain": self.gain, "mode": self.mode}

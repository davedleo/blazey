from numbers import Real
from typing import Any

import numpy as np

from .flow import Flow


class Add(Flow, type="module.flow.add"):
    """
    Weighted sum of two or more same-shape inputs: y = w0 * x0 + w1 * x1 + ... (all weights 1 by default).
    Covers sum (default), subtraction (weights = (1, -1)), mean (weights = (0.5, 0.5)) and weighted sums.
    weights, when given, has one entry per input, in link order.

    Forward: one new array, then in place. Weights 1 and -1 add and subtract without scaling.
    Backward: input i receives w_i * dy, one array per distinct weight (weight 1 shares dy itself).
    """

    _n_inputs: int | None = None
    _min_inputs: int = 2

    def __init__(self, weights: tuple[float, ...] | None = None, name: str | None = None):
        if weights is not None:
            weights = tuple(weights)
            if not weights or not all(isinstance(w, Real) and not isinstance(w, bool) for w in weights):
                raise TypeError(f"weights must be a non-empty sequence of numbers, got {weights}")
            # Python floats, not a numpy array: float64 weights would upcast float32 inputs
            weights = tuple(float(w) for w in weights)

        super().__init__(name)
        self.weights = weights

    def function(self, *x: np.ndarray) -> np.ndarray:
        weights = self.input_weights(len(x))
        y = x[0] * weights[0]  # new array
        for w, xi in zip(weights[1:], x[1:]):
            if w == 1.0:
                y += xi
            elif w == -1.0:
                y -= xi
            else:
                y += w * xi
        return y

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, ...]:
        weights = self.input_weights(len(self.x))
        shared = dict()  # weight -> gradient, computed once per distinct weight
        for w in weights:
            if w not in shared:
                shared[w] = dy if w == 1.0 else w * dy
        return tuple(shared[w] for w in weights)

    def input_weights(self, n: int) -> tuple[float, ...]:
        """One weight per input: the given weights, or n ones."""
        if self.weights is None:
            return (1.0,) * n
        if len(self.weights) != n:
            raise ValueError(f"{self} has {len(self.weights)} weights for {n} inputs")
        return self.weights

    def get_config(self) -> dict[str, Any]:
        return {"weights": None if self.weights is None else list(self.weights)}

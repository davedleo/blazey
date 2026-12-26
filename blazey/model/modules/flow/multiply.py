import numpy as np

from .flow import Flow


class Multiply(Flow, type="module.flow.multiply"):
    """
    Element-wise product of two or more same-shape inputs: y = x0 * x1 * ... (gating, masks).
    Divide is a Reciprocal followed by a Multiply.

    Forward: one new array, then in place.
    Backward: input i receives dy * (product of the others), built from running prefix and suffix
    products: O(n) multiplications, no division, so zeros are fine. With 2 inputs: (dy * x1, dy * x0).
    """

    _n_inputs: int | None = None
    _min_inputs: int = 2

    def function(self, *x: np.ndarray) -> np.ndarray:
        y = x[0] * x[1]
        for xi in x[2:]:
            y *= xi  # y is a new array, safe in place
        return y

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, ...]:
        # prefix[i] = dy * x0 * ... * x(i-1), dy folded in to save one multiplication per input
        prefix = [dy]
        for xi in self.x[:-1]:
            prefix.append(prefix[-1] * xi)

        dx = [None] * len(self.x)
        dx[-1] = prefix[-1]
        suffix = self.x[-1]  # x(i+1) * ... * x(n-1)
        for i in range(len(self.x) - 2, -1, -1):
            dx[i] = prefix[i] * suffix
            if i > 0:
                suffix = suffix * self.x[i]
        return tuple(dx)

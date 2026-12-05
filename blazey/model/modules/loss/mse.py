import numpy as np

from .loss import Loss


class MSE(Loss, type="module.loss.mse"):
    """
    Mean squared error over all elements: mean((y_pred - y_true)^2), gradient 2 (y_pred - y_true) / size.
    The sum of squares is one BLAS dot product (np.vdot flattens, no d ** 2 temporary).
    """

    _n_inputs: int | None = 2

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        d = y_pred - y_true
        return np.vdot(d, d) / d.size

    def gradients(self, dy: None) -> tuple[None, np.ndarray]:
        y_true, y_pred = self.x
        # Recomputing the difference is one subtraction, cheaper than keeping it cached
        dx = y_pred - y_true
        dx *= 2.0 / dx.size
        return None, dx

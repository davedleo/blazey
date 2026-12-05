import numpy as np

from .loss import Loss


class CrossEntropy(Loss, type="module.loss.cross_entropy"):
    """
    Categorical cross-entropy on logits, softmax fused: -sum(y_true * log_softmax(y_pred)) / N.

    - classes on the last axis, N = number of samples (product of the other axes: (N, C), (N, T, C), ...)
    - y_true: one-hot or probabilities (each row sums to 1)
    - y_pred: logits, not probabilities (put Softmax on the inference branch only)
    - stable for any logits: shifted by the max (exp never overflows) and log-sum-exp (never log(0))
    - gradient (softmax(y_pred) - y_true) / N, with the softmax cached by the training forward
    """

    _n_inputs: int | None = 2

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        z = y_pred - y_pred.max(axis=-1, keepdims=True)  # new array, max 0
        e = np.exp(z)
        s = e.sum(axis=-1, keepdims=True)  # >= 1, log(s) is finite
        z -= np.log(s)  # in place: log_softmax
        n = y_pred.size // y_pred.shape[-1]

        if self._is_training:
            e /= s  # in place: softmax, kept for gradients
            self.cache["p"] = e

        return -np.vdot(y_true, z) / n

    def gradients(self, dy: None) -> tuple[None, np.ndarray]:
        y_true, _ = self.x
        dx = self.cache["p"] - y_true
        dx *= 1.0 / (dx.size // dx.shape[-1])
        return None, dx

import numpy as np

from .loss import Loss


class CrossEntropy(Loss, type="module.loss.cross_entropy"):
    """
    Cross-entropy between target distributions and the softmax of logits: -sum(y_true * log_softmax(y_pred)) / N.

    - y_true: target distributions on the last axis, same shape as y_pred: non-negative, each row sums to 1.
      Soft labels, label smoothing, mixup, distillation targets, or one-hot.
      For integer class labels use CategoricalCrossEntropy (no one-hot needed), for multi-label (multi-hot,
      rows not summing to 1) a binary cross-entropy
    - y_pred: logits, not probabilities (put Softmax on the inference branch only)
    - classes on the last axis, N = number of samples (product of the other axes: (N, C), (N, T, C), ...)
    - stable for any logits: shifted by the max (exp never overflows) and log-sum-exp (never log(0)), so zero
      targets never meet log(0): 0 * log_softmax is always 0
    - gradient (softmax(y_pred) - y_true) / N, with the softmax cached by the training forward. Exact only
      when the rows of y_true sum to 1 (in general it is softmax * sum(y_true) - y_true): checked on every forward
    """

    _n_inputs: int | None = 2

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        if y_true.shape != y_pred.shape:
            raise ValueError(f"y_true must have the shape of y_pred {y_pred.shape}, got {y_true.shape} "
                             f"(for integer class labels use CategoricalCrossEntropy)")
        # One reduction over the targets: a wrong normalization would give a silently wrong gradient
        if not np.allclose(y_true.sum(axis=-1), 1.0, atol=1e-4):
            raise ValueError("y_true rows must be distributions summing to 1 (multi-label targets need a binary "
                             "cross-entropy)")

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

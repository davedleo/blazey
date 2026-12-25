import numpy as np

from .loss import Loss


class CategoricalCrossEntropy(Loss, type="module.loss.categorical_cross_entropy"):
    """
    Cross-entropy with integer class labels, softmax fused: -mean(log_softmax(y_pred)[label]).

    Same value and gradient as CrossEntropy on the one-hot of the labels, without ever building it:
    - y_true: integer class ids in [0, C), shape y_pred.shape[:-1]: (N,) for (N, C) logits, (N, T) for (N, T, C)
    - y_pred: logits, not probabilities (put Softmax on the inference branch only)
    - the value reads one log-probability per sample (a gather), not a dot product over all C classes
    - gradient (softmax(y_pred) - one_hot(y_true)) / N: the cached softmax with 1 subtracted at the true class,
      in place (no (N, C) target matrix, no extra copy)
    - stable for any logits, as CrossEntropy (max shift and log-sum-exp)
    """

    _n_inputs: int | None = 2

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        c = y_pred.shape[-1]
        if y_true.shape != y_pred.shape[:-1]:
            raise ValueError(f"y_true must hold one label per sample, shape {y_pred.shape[:-1]}, got {y_true.shape} "
                             f"(for one-hot or probability targets use CrossEntropy)")
        if not np.issubdtype(y_true.dtype, np.integer):
            raise ValueError(f"y_true must hold integer class labels, got dtype {y_true.dtype}")
        if y_true.size and (y_true.min() < 0 or y_true.max() >= c):
            raise ValueError(f"labels must be in [0, {c}), got values in [{y_true.min()}, {y_true.max()}]")

        n = y_pred.size // c
        labels = y_true.reshape(n)

        z = y_pred - y_pred.max(axis=-1, keepdims=True)  # new array, max 0
        e = np.exp(z)
        s = e.sum(axis=-1, keepdims=True)  # >= 1, log(s) is finite

        # log_softmax only where needed: the true class of each sample
        log_p = z.reshape(n, c)[np.arange(n), labels] - np.log(s).reshape(n)

        if self._is_training:
            e /= s  # in place: softmax, kept for gradients
            self.cache["p"] = e

        return -log_p.sum() / n

    def gradients(self, dy: None) -> tuple[None, np.ndarray]:
        y_true, _ = self.x
        dx = self.cache.pop("p")  # reused in place: the softmax is not needed after this
        c = dx.shape[-1]
        n = dx.size // c
        dx.reshape(n, c)[np.arange(n), y_true.reshape(n)] -= 1.0  # softmax - one_hot, without one_hot
        dx *= 1.0 / n
        return None, dx

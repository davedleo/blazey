import numpy as np

from blazey.model.modules.module import Module


class Loss(Module):
    """
    Base class of the losses. A loss is a sink (it can't feed other modules). The base accepts any number of
    inputs (_n_inputs = None), so a loss can have several components (e.g. a mask or sample weights), and
    each concrete loss declares its own count. The usual case is two inputs:

        y_true.link(loss)    # prev[0]: the target, usually fed by an Input
        y_pred.link(loss)    # prev[1]: the prediction

    Contract for subclasses:
        - cache: intermediate results for gradients, filled during a training forward, emptied by clear()
        - _n_inputs: the number of inputs, declared by every concrete loss (2 for (y_true, y_pred))
        - function(y_true, y_pred, ...) returns the loss as a DTYPE scalar, averaged over the batch
        - gradients(dy) receives dy = None (the loss starts the chain) and returns one gradient per input,
          None for the inputs that need none (the target): nothing is pushed to them
    """

    _family: str = "loss"
    _n_inputs: int | None = None
    _is_sink: bool = True

    def __init__(self, name: str | None = None):
        super().__init__(name)
        # Intermediate results needed by gradients (e.g. the softmax of CrossEntropy), training forward only
        self.cache: dict[str, np.ndarray] = dict()

    def clear(self):
        """Drops the cached x, y, dy and the loss cache."""
        super().clear()
        self.cache.clear()

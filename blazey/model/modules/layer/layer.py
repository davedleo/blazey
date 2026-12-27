import numpy as np

from blazey.model.modules.module import Module


class Layer(Module):
    """
    Base class of the modules with structure beyond element-wise (family "layer"): they may hold trainable
    parameters (Linear), draw randomness (Dropout) or behave differently in training and eval (BatchNormalization).

    Cache:
        Intermediate results needed by gradients (beyond the x and y cached by Module) are stored in
        self.cache during a training forward and dropped by clear().

    Subclasses are declared as `class Linear(Layer, type="module.layer.linear")`.
    """

    _family: str = "layer"

    def __init__(self, name: str | None = None):
        super().__init__(name)
        self.cache: dict[str, np.ndarray] = dict()

    def clear(self):
        """Drops the cached x, y, dy and the layer intermediates."""
        super().clear()
        self.cache.clear()

from typing import Any

import numpy as np

from .activation import Activation


class GLU(Activation, type="module.activation.glu"):
    """
    GLU (gated linear unit): splits x in halves a, b along axis and returns a * activation(b), half the
    size along axis (the one activation that changes the shape). activation = Sigmoid is GLU, SiLU is
    SwiGLU, GELU is GeGLU; it is any element-wise activation, given as an instance, a type or a config.
    Derivative: da = dy * activation(b), db = activation's gradients of dy * a.
    The activation is not a graph node: train, eval and clear are forwarded to it.
    """

    def __init__(
            self,
            axis: int = -1,
            activation: Activation | str | dict = "module.activation.sigmoid",
            name: str | None = None
    ):
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError(f"axis must be an int, got {axis!r}")
        if axis == 0:
            raise ValueError("GLU can't split along the batch axis (0)")

        super().__init__(name)
        self.axis = axis
        self.activation = Activation.get(activation)
        if isinstance(self.activation, GLU):
            raise ValueError("GLU needs an element-wise activation, got another GLU")

    def function(self, x: np.ndarray) -> np.ndarray:
        if self.axis % x.ndim == 0:
            raise ValueError(f"{self} can't split along the batch axis (axis {self.axis} of {x.ndim}-d inputs)")
        if x.shape[self.axis] % 2:
            raise ValueError(f"{self} splits axis {self.axis} in halves, got odd size {x.shape[self.axis]}")

        a, b = np.split(x, 2, axis=self.axis)
        y = self.activation.forward(b)
        return a * y

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        a, _ = np.split(x, 2, axis=self.axis)
        da = dy * self.activation.y
        db = self.activation.gradients(dy * a)
        return np.concatenate([da, db], axis=self.axis)

    def train(self):
        super().train()
        self.activation.train()

    def eval(self):
        super().eval()
        self.activation.eval()

    def clear(self):
        super().clear()
        self.activation.clear()

    def get_config(self) -> dict[str, Any]:
        return {"axis": self.axis, "activation": self.activation.to_config()}

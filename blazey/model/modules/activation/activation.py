import numpy as np

from blazey.model.modules.module import Module


class Activation(Module):
    """
    Base class of the element-wise functions of one input (family "activation"): the classic activations
    (ReLU, Tanh, ...) and the math functions (Exp, Log, Power, ...).

    Contract:
        - one input, one output of the same shape
        - the input is never modified in place (forward keeps a reference to it for backward)
        - usually no parameters, but they are allowed (e.g. a learnable slope): optimizers rely on params,
          not on the family

    Elementwise activations compute gradients as dy * f'(x), reading the cached self.x or self.y,
    whichever makes the derivative cheaper. Non-elementwise ones (Softmax) use a Jacobian-vector product.

    Functions undefined or singular at 0 (Log, Reciprocal, Power with p < 1) take an eps that keeps
    forward and backward finite there.

    Subclasses are declared as `class ReLU(Activation, type="module.activation.relu")`.
    """

    _family: str = "activation"

    @staticmethod
    def check_eps(eps: float) -> float:
        """eps as a float, rejecting negative values (0 disables the safety shift)."""
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or eps < 0:
            raise ValueError(f"eps must be a non-negative number, got {eps!r}")
        return float(eps)

    @staticmethod
    def away_from_zero(x: np.ndarray, eps: float) -> np.ndarray:
        """New array x + eps * sign(x) (0 counts as positive): |result| >= eps, the sign is kept."""
        base = np.copysign(eps, x)
        base += x
        return base

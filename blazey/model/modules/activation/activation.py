from blazey.model.modules.module import Module


class Activation(Module):
    """
    Base class of the activation functions (family "activation").

    Contract:
        - one input, one output of the same shape
        - the input is never modified in place (forward keeps a reference to it for backward)
        - usually no parameters, but they are allowed (e.g. a learnable slope): optimizers rely on params,
          not on the family

    Elementwise activations compute gradients as dy * f'(x), reading the cached self.x or self.y,
    whichever makes the derivative cheaper. Non-elementwise ones (Softmax) use a Jacobian-vector product.

    Subclasses are declared as `class ReLU(Activation, type="module.activation.relu")`.
    """

    _family: str = "activation"

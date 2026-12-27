from .silu import SiLU


class Swish(SiLU, type="module.activation.swish"):
    """Swish: SiLU under its original name (Ramachandran et al., 2017), x * sigmoid(beta * x)."""

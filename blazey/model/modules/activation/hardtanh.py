from .clip import Clip


class Hardtanh(Clip, type="module.activation.hardtanh"):
    """Hardtanh: Clip under its usual name, x limited to [low, high] (default [-1, 1])."""

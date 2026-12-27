from typing import Any

from .dropout import Dropout


class Dropout2d(Dropout, type="module.layer.dropout2d"):
    """Channel dropout for (N, C, H, W): one draw per sample and channel, zeroing whole feature maps."""

    _ndim = 4

    def __init__(self, p: float = 0.5, name: str | None = None):
        super().__init__(p, shared_axes=(2, 3), name=name)

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p}

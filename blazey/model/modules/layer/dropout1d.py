from typing import Any

from .dropout import Dropout


class Dropout1d(Dropout, type="module.layer.dropout1d"):
    """Channel dropout for (N, C, L): one draw per sample and channel, zeroing whole channels, for the correlated features of conv outputs."""

    _ndim = 3

    def __init__(self, p: float = 0.5, name: str | None = None):
        super().__init__(p, shared_axes=(2,), name=name)

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p}

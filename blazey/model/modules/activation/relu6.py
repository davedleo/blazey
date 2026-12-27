from typing import Any

from .clip import Clip


class ReLU6(Clip, type="module.activation.relu6"):
    """ReLU6: min(max(x, 0), 6), the Clip to [0, 6] used by mobile architectures (MobileNet)."""

    def __init__(self, name: str | None = None):
        super().__init__(low=0.0, high=6.0, name=name)

    def get_config(self) -> dict[str, Any]:
        return dict()

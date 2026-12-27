# dropout3d.py
from typing import Any

from .dropout import Dropout


class Dropout3d(Dropout, type="module.layer.dropout3d"):

    def __init__(self, p: float = 0.5, name: str | None = None):
        super().__init__(p, shared_axes=(2, 3, 4), name=name)

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p}
# dropout1d.py
from typing import Any

from .dropout import Dropout


class Dropout1d(Dropout, type="module.layer.dropout1d"):

    def __init__(self, p: float = 0.5, name: str | None = None):
        super().__init__(p, shared_axes=(2,), name=name)

    def get_config(self) -> dict[str, Any]:
        return {"p": self.p}
# instance_normalization.py
from typing import Any

from .group_normalization import GroupNormalization


class InstanceNormalization(GroupNormalization, type="module.layer.instance_normalization"):

    def __init__(
            self,
            num_features: int,
            eps: float = 1e-5,
            affine: bool = False,
            name: str | None = None
    ):
        super().__init__(num_groups=num_features, num_channels=num_features, eps=eps, affine=affine, name=name)

    def get_config(self) -> dict[str, Any]:
        return {"num_features": self.num_channels, "eps": self.eps, "affine": self.affine}
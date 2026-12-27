from typing import Any

from .group_normalization import GroupNormalization


class InstanceNormalization(GroupNormalization, type="module.layer.instance_normalization"):
    """
    Ulyanov et al. (2016): normalizes each channel of each sample over its spatial positions (style transfer,
    generative models). GroupNormalization with one channel per group: its (N, C, spatial) view already puts each
    channel on a contiguous last axis, as fast as a dedicated implementation. No affine map by default, as torch.
    """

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
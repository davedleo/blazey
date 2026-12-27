from typing import Any

from .elu import ELU


class SELU(ELU, type="module.activation.selu"):
    """SELU: ELU with the self-normalizing constants of Klambauer et al. (2017), alpha ~ 1.6733, scale ~ 1.0507."""

    def __init__(self, name: str | None = None):
        super().__init__(alpha=1.6732632423543772, scale=1.0507009873554805, name=name)

    def get_config(self) -> dict[str, Any]:
        return dict()

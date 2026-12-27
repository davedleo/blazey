from typing import Any 

import numpy as np 

from .elu import ELU 


class SELU(ELU, type="module.activation.selu"): 

    def __init__(self, name: str | None = None):
        super().__init__(alpha=1.6732632423543772, scale=1.0507009873554805, name=name)

    def get_config(self) -> dict[str, Any]:
        return dict()
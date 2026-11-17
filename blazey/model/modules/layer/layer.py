import numpy as np

from blazey.model.modules.module import Module 


class Layer(Module): 
    """
    """

    _kind: str = "layer"

    def __init__(self, name: str | None = None): 
        super().__init__(name)
        self.cache: dict[str, np.ndarray] = dict()

    def clear(self): 
        super().clear()
        self.cache.clear()
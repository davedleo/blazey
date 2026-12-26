from typing import Any 

import numpy as np 

from .flow import Flow 


class Slice(Flow, type="module.flow.slice"): 

    _n_inputs: int | None = 1 

    def __init__(
            self, 
            start: int,
            stop: int,
            axis: int = -1,
            name: str | None = None
    ): 
        super().__init__(name)
        self.start = start 
        self.stop = stop 
        self.axis = axis 

        part = slice(start, stop)
        if axis >= 0: 
            self.selection = (slice(None,)) * axis + (part,)
        else: 
            self.selection = (..., part) + (slice(None),) * (-axis - 1)

    def function(self, x: np.ndarray) -> np.ndarray: 
        return self.read_only(x[self.selection])

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        dx = np.zeros_like(x)
        dx[self.selection] = dy
        return dx

    def get_config(self) -> dict[str, Any]:
        return {"start": self.start, "stop": self.stop, "axis": self.axis}
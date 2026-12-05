import numpy as np

from blazey.model.modules.module import Module 


class Flow(Module): 

    _family: str = "flow"

    def read_only(x: np.ndarray) -> np.ndarray: 
        y = x.view()
        y.flags.writeable = False 
        return y
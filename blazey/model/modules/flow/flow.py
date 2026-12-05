import numpy as np

from blazey.model.modules.module import Module


class Flow(Module):
    """
    Base class of the modules that route arrays through the graph without learning (Input, Output, and later
    Add, Flatten, ...). Flows have no params and no buffers.
    """

    _family: str = "flow"

    @staticmethod
    def _read_only(x: np.ndarray) -> np.ndarray:
        """O(1) read-only view of x: same memory, writes through the view raise, x itself stays writable."""
        y = x.view()
        y.flags.writeable = False
        return y

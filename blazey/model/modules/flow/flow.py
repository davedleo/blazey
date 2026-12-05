import numpy as np

from blazey.model.modules.module import Module


class Flow(Module):
    """
    Base class of the modules that route arrays through the graph without learning (Input, Output, and later
    Add, Flatten, ...). Flows have no params and no buffers. They accept any number of inputs by default
    (_n_inputs = None), a concrete flow narrows it (Input takes 0, Output and Flatten take 1).
    """

    _family: str = "flow"
    _n_inputs: int | None = None

    @staticmethod
    def _read_only(x: np.ndarray) -> np.ndarray:
        """O(1) read-only view of x: same memory, writes through the view raise, x itself stays writable."""
        y = x.view()
        y.flags.writeable = False
        return y

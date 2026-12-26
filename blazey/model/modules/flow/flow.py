import numpy as np

from blazey.model.modules.module import Module


class Flow(Module):
    """
    Base class of the modules that route arrays through the graph without learning (Input, Output, and later
    Add, Flatten, ...). Flows have no params and no buffers. They accept any number of inputs by default
    (_n_inputs = None), a concrete flow narrows it (Input takes 0, Output and Reshape take 1).
    """

    _family: str = "flow"
    _n_inputs: int | None = None

    @staticmethod
    def read_only(x: np.ndarray) -> np.ndarray:
        """O(1) read-only view of x: same memory, writes through the view raise, x itself stays writable."""
        y = x.view()
        y.flags.writeable = False
        return y

    def normalize_axis(self, axis: int, ndim: int) -> int:
        """
        axis as a non-negative index into an ndim array. Raises if it is out of range or the batch axis (0):
        joining or slicing along the batch would misalign the samples with their targets.
        """
        if not -ndim <= axis < ndim:
            raise ValueError(f"{self} axis {axis} is out of range for {ndim}-d inputs")
        axis %= ndim
        if axis == 0:
            raise ValueError(f"{self} can't act along the batch axis (0)")
        return axis

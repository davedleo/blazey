import numpy as np

from blazey.model.modules.module import Module

from .flow import Flow


class Output(Flow, type="module.flow.output"):
    """
    Exit point of the graph: marks the arrays returned at inference, where the model runs only the ancestors
    of the outputs (the loss branch and the target Inputs are skipped).

    Forward returns a read-only view of the prediction (O(1), no copy): the prediction is also the previous
    module's cached y (e.g. read by the gradients of Sigmoid), so writing into the returned array would
    corrupt the backward pass. Output is on no path to a loss, so it never receives a gradient and backward
    skips it.
    """

    def function(self, x: np.ndarray) -> np.ndarray:
        return self._read_only(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return dy

    def link(self, module: Module) -> Module:
        raise ValueError(f"{self} is an output, it can't feed other modules")

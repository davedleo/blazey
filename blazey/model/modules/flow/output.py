import numpy as np

from .flow import Flow


class Output(Flow, type="module.flow.output"):
    """
    Exit point of the graph: marks the arrays returned at inference, where the model runs only the ancestors
    of the outputs (the loss branch and the target Inputs are skipped). Takes one input and is a sink: it
    can't feed other modules.

    Forward returns a read-only view of the prediction (O(1), no copy): the prediction is also the previous
    module's cached y (e.g. read by the gradients of Sigmoid), so writing into the returned array would
    corrupt the backward pass. Backward pushes nothing: Output ends an inference branch, which is on no
    path to a loss.
    """

    _n_inputs: int | None = 1
    _is_sink: bool = True

    def function(self, x: np.ndarray) -> np.ndarray:
        return self._read_only(x)

    def gradients(self, dy: None) -> None:
        return None

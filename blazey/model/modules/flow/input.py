import numpy as np

from .flow import Flow


class Input(Flow, type="module.flow.input"):
    """
    Entry point of the graph: every module without prev must be an Input (checked by the model).

    Forward returns a read-only view of the data (O(1), no copy): a module that wrongly writes into its input
    raises instead of corrupting the caller's array. The data is expected to be DTYPE already (converted once
    by the Dataset), Input doesn't cast.
    Backward keeps the gradient with respect to the data in self.dy (saliency maps, adversarial examples).
    """

    def function(self, x: np.ndarray) -> np.ndarray:
        return self._read_only(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return dy

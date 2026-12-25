import numpy as np

from .splitter import Splitter


class RandomSplitter(Splitter, type="splitter.random"):
    """
    Uniformly random split: a random test_size of the samples goes to test, the rest to train.
    No labels needed.
    """

    def __init__(self, test_size: float | int = 0.2):
        super().__init__(test_size)

    def indices(self, n_samples: int, labels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        n_test = self._n_test(n_samples)
        order = np.random.permutation(n_samples)

        train = np.sort(order[n_test:])
        test = np.sort(order[:n_test])

        return train, test

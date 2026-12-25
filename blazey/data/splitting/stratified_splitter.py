import numpy as np

from .splitter import Splitter


class StratifiedSplitter(Splitter, type="splitter.stratified"):
    """
    Split that keeps the class proportions: the same share (test_size) of every class goes to test.

    Each class is rounded separately, so with an int test_size the test part can differ from it by a few samples.
    """

    def __init__(self, test_size: float | int = 0.2, target: str = "y"):
        super().__init__(test_size, target)

    def indices(self, n_samples: int, labels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        labels = self._check_labels(labels, n_samples)
        test_fraction = self._n_test(n_samples) / n_samples

        train, test = list(), list()
        for label in np.unique(labels):
            indices = np.random.permutation(np.flatnonzero(labels == label))
            n_test = round(test_fraction * len(indices))
            train.append(indices[n_test:])
            test.append(indices[:n_test])

        train = np.sort(np.concatenate(train))
        test = np.sort(np.concatenate(test))

        return train, test

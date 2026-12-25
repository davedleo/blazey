import numpy as np

from .splitter import Splitter


class BalancedSplitter(Splitter, type="splitter.balanced"):
    """
    Split with a class-balanced test part: the same number of samples of every class goes to test
    (test_size divided by the number of classes, rounded down), the rest to train.

    Useful to evaluate on imbalanced data without the majority class dominating the metrics.
    Every class needs more samples than its test share, so that it is also represented in train.
    """

    def __init__(self, test_size: float | int = 0.2, target: str = "y"):
        super().__init__(test_size, target)

    def indices(self, n_samples: int, labels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        labels = self._check_labels(labels, n_samples)
        labels_unique, counts = np.unique(labels, return_counts=True)
        n_per_label = self._n_test(n_samples) // len(labels_unique)

        if n_per_label < 1:
            raise ValueError(f"test_size {self.test_size} is too small for {len(labels_unique)} classes, "
                             f"each class needs at least one test sample")
        if counts.min() <= n_per_label:
            smallest = labels_unique[counts.argmin()]
            raise ValueError(f"class {smallest!r} has {counts.min()} samples, more than {n_per_label} are needed "
                             f"({n_per_label} for test, at least one for train)")

        train, test = list(), list()
        for label in labels_unique:
            indices = np.random.permutation(np.flatnonzero(labels == label))
            train.append(indices[n_per_label:])
            test.append(indices[:n_per_label])

        train = np.sort(np.concatenate(train))
        test = np.sort(np.concatenate(test))

        return train, test

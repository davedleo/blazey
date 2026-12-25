import numpy as np 

from .splitter import Splitter 


class BalancedSplitter(Splitter, type="splitter.balanced"): 

    def __init__(self, test_size: float | int = 0.2, target: str = "y"): 
        super().__init__(test_size, target)

    def indices(self, n_samples: int, labels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]: 
        labels_unique = np.unique(labels)
        n_per_label = self._test(n_samples) // len(labels_unique)

        train, test = list()
        for label in labels_unique: 
            indices = np.random.permutation(np.flatnonzero(labels==label))
            train.append(indices[n_per_label:])
            test.append(indices[:n_per_label])

        train = np.sort(np.concatenate(train))
        test = np.sort(np.concatenate(test))

        return train, test
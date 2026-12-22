from typing import Any, Iterator

import numpy as np

from blazey.dtype import DTYPE


class Dataset:
    """
    Named arrays of samples, served in batches ready for model.forward.

    Data:
        Dataset(X=..., y=...): one array per name, the names match the model Inputs. Every array holds one
        sample per row (first axis), so all of them need the same number of samples. Any dtype is accepted
        (numbers, strings, file paths, ...). Floating arrays are cast to DTYPE (float32) once.

    Batches:
        prepare_batches(batch_size, shuffle, drop_last) sets how the data is served (default: one batch with
        every sample, in order). Iterating the dataset yields the batches of one epoch:
            for batch in dataset:   # {"X": X[indices], "y": y[indices]}
        Each batch goes through the two optional hooks, which subclasses override (identity by default):
            - load(batch): e.g. file paths -> images, only for the samples of this batch
            - preprocess(batch): vectorized transforms on the whole batch (normalization, augmentation, ...)
        Batches are new arrays (gathered), so the hooks can modify them in place.
        Floating arrays returned by the hooks are cast to DTYPE.

    State:
        - epoch: completed epochs
        - batch: next batch of the current epoch. Breaking out of the loop keeps it: the next loop resumes
          the same epoch, with the same order
        - order: sample order of the current epoch, drawn from the global numpy generator when shuffling
        get_state / load_state save and restore them (exact resume also needs np.random.get_state()),
        reset() goes back to epoch 0, batch 0, samples in order.
    """

    def __init__(self, **data: Any):
        if not data:
            raise ValueError("a dataset needs at least one array, e.g. Dataset(X=X, y=y)")

        self.data: dict[str, np.ndarray] = {k: self._cast(np.asarray(v)) for k, v in data.items()}

        n_samples = {k: len(v) for k, v in self.data.items()}
        if len(set(n_samples.values())) != 1:
            raise ValueError(f"all arrays need the same number of samples (first axis), got {n_samples}")
        self.n_samples: int = next(iter(n_samples.values()))

        self.reset()
        self.prepare_batches(max(self.n_samples, 1))

    def __len__(self) -> int:
        """Number of samples."""
        return self.n_samples

    def __repr__(self) -> str:
        shapes = ", ".join(f"{k}={v.shape}" for k, v in self.data.items())
        return f"{self.__class__.__name__}({shapes}, batch_size={self.batch_size}, n_batches={self.n_batches})"

    # ------------------------------------------------------------------ hooks (optional)

    def load(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Turns the raw batch into arrays (e.g. reads files). Identity by default."""
        return batch

    def preprocess(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Vectorized transforms of the loaded batch. Identity by default."""
        return batch

    # ------------------------------------------------------------------ batches

    def prepare_batches(self, batch_size: int, shuffle: bool = False, drop_last: bool = False):
        """Sets how the data is served. Restarts the current epoch (in order until the next shuffle), keeps epoch."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.order = np.arange(self.n_samples)
        self.batch = 0

    def reset(self):
        """Back to the start: epoch 0, first batch, samples in order (the batch settings are kept)."""
        self.epoch: int = 0
        self.batch: int = 0
        self.order: np.ndarray = np.arange(self.n_samples)

    @property
    def n_batches(self) -> int:
        """Batches per epoch: the last partial batch counts unless drop_last."""
        if self.drop_last:
            return self.n_samples // self.batch_size
        return -(-self.n_samples // self.batch_size)  # ceil division

    def get_batch(self, i: int) -> dict[str, np.ndarray]:
        """Batch i of the current order, loaded and preprocessed. Doesn't change the state."""
        if not 0 <= i < self.n_batches:
            raise IndexError(f"batch {i} out of range, the dataset has {self.n_batches} batches")

        indices = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        batch = {k: v[indices] for k, v in self.data.items()}
        batch = self.preprocess(self.load(batch))
        return {k: self._cast(v) for k, v in batch.items()}

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        """Yields the remaining batches of the current epoch, then moves to the next one."""
        if self.batch == 0 and self.shuffle:
            self.order = np.random.permutation(self.n_samples)  # new order only at the start of an epoch
        while self.batch < self.n_batches:
            batch = self.get_batch(self.batch)
            self.batch += 1  # counted before yielding: if the loop breaks here, this batch is done
            yield batch
        self.batch = 0
        self.epoch += 1

    # ------------------------------------------------------------------ state

    def get_state(self) -> dict[str, Any]:
        """Copy of the iteration state: {"epoch", "batch", "order"}."""
        return {"epoch": self.epoch, "batch": self.batch, "order": self.order.copy()}

    def load_state(self, state: dict[str, Any]):
        """Restores a state returned by get_state (same data and batch settings expected)."""
        if len(state["order"]) != self.n_samples:
            raise ValueError(f"state order has {len(state['order'])} samples, the dataset has {self.n_samples}")

        self.epoch = state["epoch"]
        self.batch = state["batch"]
        self.order = state["order"].copy()

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _cast(a: Any) -> Any:
        """Floating arrays to DTYPE (no copy if already DTYPE), anything else unchanged."""
        if isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating):
            return a.astype(DTYPE, copy=False)
        return a

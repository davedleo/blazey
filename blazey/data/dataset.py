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
        Each batch goes through the optional hooks, which subclasses override (identity by default):
            gather -> load -> preprocess -> augment (training mode only) -> cast floats to DTYPE
            - load(batch): e.g. file paths -> images, only for the samples of this batch
            - preprocess(batch): vectorized transforms needed in both modes (normalization, one-hot, ...)
            - augment(batch): vectorized transforms for training only (random flips, crops, noise, ...)
        Batches are new arrays (gathered), so the hooks can modify them in place.

    Mode:
        eval by default (as Module), train() / eval() switch it. It only decides whether augment runs
        (is_training is also readable from any hook); shuffling is set separately by prepare_batches.

    Subsets:
        subset(indices) returns a new dataset of the same class with the selected samples (gathered once,
        independent of the source), the same batch settings and mode, and a fresh state. Used by the
        splitters. Subclasses whose constructor takes more than the arrays override it.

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

        self._is_training: bool = False
        self.reset()
        self.prepare_batches(max(self.n_samples, 1))

    def __len__(self) -> int:
        """Number of samples."""
        return self.n_samples

    def __repr__(self) -> str:
        shapes = ", ".join(f"{k}={v.shape}" for k, v in self.data.items())
        return f"{self.__class__.__name__}({shapes}, batch_size={self.batch_size}, n_batches={self.n_batches})"

    # ------------------------------------------------------------------ mode

    @property
    def is_training(self) -> bool:
        """Whether augment runs on the batches."""
        return self._is_training

    def train(self):
        """Training mode: augment runs on every batch."""
        self._is_training = True

    def eval(self):
        """Evaluation mode (default): augment is skipped."""
        self._is_training = False

    # ------------------------------------------------------------------ hooks (optional)

    def load(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Turns the raw batch into arrays (e.g. reads files). Identity by default."""
        return batch

    def preprocess(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Vectorized transforms of the loaded batch, in both modes. Identity by default."""
        return batch

    def augment(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Vectorized transforms of the preprocessed batch, in training mode only. Identity by default."""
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
        """Batch i of the current order, through the hooks. Doesn't change the state."""
        if not 0 <= i < self.n_batches:
            raise IndexError(f"batch {i} out of range, the dataset has {self.n_batches} batches")

        indices = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        batch = {k: v[indices] for k, v in self.data.items()}
        batch = self.preprocess(self.load(batch))
        if self._is_training:
            batch = self.augment(batch)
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

    # ------------------------------------------------------------------ subsets

    def subset(self, indices: np.ndarray) -> "Dataset":
        """New dataset with the samples at indices: same class, batch settings and mode, fresh state."""
        subset = type(self)(**{k: v[indices] for k, v in self.data.items()})
        subset.prepare_batches(self.batch_size, self.shuffle, self.drop_last)
        subset._is_training = self._is_training
        return subset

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

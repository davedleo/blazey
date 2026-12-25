# Data

Datasets serve named arrays in batches ready for `model.forward`, and splitters divide them into train and test parts.

- [Dataset](#dataset)
- [Where transforms go](#where-transforms-go)
- [Mode, state and subsets](#mode-state-and-subsets)
- [Splitters](#splitters)
- [Writing a dataset or a splitter](#writing-a-dataset-or-a-splitter)

## Dataset

`Dataset` ([dataset.py](dataset.py)) holds one array per name, and the names match the model `Input`s. Every array holds one sample per row (first axis), so all of them need the same number of samples.

```python
from blazey.data import Dataset

train = Dataset(X=X_train, y=y_train)          # floating arrays are cast to float32 once
train.prepare_batches(batch_size=64, shuffle=True)

for epoch in range(20):
    for batch in train:                        # {"X": X[indices], "y": y[indices]}
        ...
```

| Member | Meaning |
|---|---|
| `n_samples`, `len(dataset)` | number of samples |
| `prepare_batches(batch_size, shuffle=False, drop_last=False)` | how the data is served; default: one batch with every sample, in order |
| `n_batches` | batches per epoch: the last partial batch counts unless `drop_last` |
| `get_batch(i)` | batch `i` of the current order, without touching the state |
| `iter(dataset)` | the remaining batches of the current epoch, then the epoch counter moves on |

The batch settings are separate from the constructor: the same dataset can be served differently for training and evaluation without being rebuilt. Shuffling draws a new order at the start of each epoch from the global NumPy generator.

Any dtype is accepted (numbers, strings, file paths, ...), so the data doesn't need to fit in memory as arrays: an array of paths plus a `load` hook reads only the files of each batch. Blazey is built for datasets of moderate size, though: every transform works on a whole batch at once (vectorized), never sample by sample.

## Where transforms go

Each batch goes through optional hooks that subclasses override (identity by default):

```
gather -> load -> preprocess -> augment (training mode only) -> cast floats to float32
```

Batches are new arrays (gathered from the data), so the hooks can modify them in place.

| Transform | Where | Example |
|---|---|---|
| fixed and computed once | before building the dataset | normalization with the training statistics, label encoding |
| turns raw entries into arrays | `load(batch)` | file paths → images |
| needed in both modes, per batch | `preprocess(batch)` | one-hot of integer labels, reshaping of loaded data |
| random, for training only | `augment(batch)` | flips, crops, noise |

Normalization statistics belong to the training set and must not change between batches, so compute them once and pass normalized arrays:

```python
mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-8
train = Dataset(X=(X_train - mean) / std, y=y_train)
test = Dataset(X=(X_test - mean) / std, y=y_test)
```

Hooks are for work that can't be done once: per-batch loading, cheap transforms on data too large to store transformed, and randomness.

```python
class Images(Dataset):
    def load(self, batch):
        batch["X"] = np.stack([read_image(path) for path in batch["X"]])
        return batch

    def augment(self, batch):
        flip = np.random.random(len(batch["X"])) < 0.5
        batch["X"][flip] = batch["X"][flip, :, ::-1]
        return batch
```

## Mode, state and subsets

**Mode.** A dataset is in eval mode by default, as modules are. `train()` and `eval()` switch it, and `is_training` reads it, also from inside the hooks. The mode only decides whether `augment` runs; shuffling is set by `prepare_batches`.

```python
train.train()          # augment on
test.eval()            # default, augment off
```

**State.** A dataset tracks where it is in the data:

- `epoch`: completed epochs,
- `batch`: next batch of the current epoch,
- `order`: sample order of the current epoch.

Breaking out of the loop keeps the position: the next loop resumes the same epoch, with the same order. `reset()` goes back to epoch 0, batch 0, samples in order (the batch settings are kept), and `prepare_batches` restarts the current epoch. `get_state()` and `load_state(state)` save and restore it; an exact resume of a shuffled dataset also needs `np.random.get_state()`.

**Subsets.** `subset(indices)` returns a new dataset of the same class with the selected samples, gathered once and independent of the source. It keeps the batch settings and the mode, with a fresh state. The splitters build their parts with it.

## Splitters

Splitters ([splitting/](splitting/)) decide which samples go to the train part and which to the test part.

```python
from blazey.data.splitting import StratifiedSplitter

splitter = StratifiedSplitter(test_size=0.2, target="y")

train, test = splitter.split(dataset)                   # on a Dataset: two subsets
train_idx, test_idx = splitter.indices(len(X), labels)  # on raw arrays: two sorted index arrays
```

`indices(n_samples, labels)` holds the split logic and works on indices only, so it also works on data that isn't a `Dataset` yet: split the indices, compute the statistics on the training part, then build the datasets. `split(dataset)` reads the labels named `target` from the dataset and builds both parts with `dataset.subset`, so subclasses, batch settings and mode carry over.

| Type | Class | Test part | Labels |
|---|---|---|---|
| `splitter.random` | `RandomSplitter(test_size)` | uniformly random samples | no |
| `splitter.stratified` | `StratifiedSplitter(test_size, target="y")` | the same share of every class, so the class proportions are kept | yes |
| `splitter.balanced` | `BalancedSplitter(test_size, target="y")` | the same number of samples of every class | yes |

- `test_size` is a fraction in (0, 1) or a number of samples (int). Both parts need at least one sample.
- Labels are one class per sample (ids or names, not one-hot).
- `StratifiedSplitter` rounds every class separately, so the test part can differ from the requested size by a few samples.
- `BalancedSplitter` gives each class `test_size // n_classes` test samples, and every class needs more than that so it also appears in train. It evaluates imbalanced data without the majority class dominating the metrics.
- Index arrays are sorted (original order); randomness comes from the global NumPy generator, so `np.random.seed` makes splits reproducible.

Splitters are built from configs as the other registered classes are: `Splitter.get("splitter.random")`, `Splitter.get({"type": "splitter.stratified", "test_size": 0.1})`, and back with `to_config()`.

### Train, validation and test

Split twice. The second `test_size` is relative to what is left:

```python
rest, test = StratifiedSplitter(test_size=0.15).split(dataset)
train, val = StratifiedSplitter(test_size=0.15 / 0.85).split(rest)   # 70% / 15% / 15%
```

## Writing a dataset or a splitter

**Dataset.** Subclass `Dataset` and override any of `load`, `preprocess` and `augment`, each taking and returning a batch dict. Keep them vectorized. If the constructor takes more than the arrays (e.g. a root folder), override `subset` too, since the default rebuilds the class from the arrays only.

**Splitter.** Subclass `Splitter` with a type key `splitter.<name>` and implement `indices(n_samples, labels)`, returning the sorted `(train, test)` index arrays. The helpers `_n_test(n_samples)` (test count from `test_size`) and `_check_labels(labels, n_samples)` cover the shared validation. Pass `target` to `super().__init__` when the splitter needs labels, and extend `get_config` if it adds arguments.

```python
class LastSplitter(Splitter, type="splitter.last"):
    """The last test_size samples go to test (e.g. time series)."""

    def __init__(self, test_size: float | int = 0.2):
        super().__init__(test_size)

    def indices(self, n_samples, labels=None):
        n_test = self._n_test(n_samples)
        return np.arange(n_samples - n_test), np.arange(n_samples - n_test, n_samples)
```

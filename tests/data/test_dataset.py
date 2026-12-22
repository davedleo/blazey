import numpy as np
import pytest

from blazey.data import Dataset
from blazey.dtype import DTYPE


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def dataset():
    """10 samples: X[i] = [i, i], y[i] = i (integer labels), so every batch shows which samples it holds."""
    X = np.repeat(np.arange(10, dtype=np.float64)[:, None], 2, axis=1)
    return Dataset(X=X, y=np.arange(10))


def samples(batch: dict) -> list[int]:
    return batch["y"].tolist()


# ---------------------------------------------------------------------- data


def test_data(dataset):
    assert len(dataset) == dataset.n_samples == 10
    assert dataset.data["X"].dtype == DTYPE  # floats cast once
    assert dataset.data["y"].dtype.kind == "i"  # labels keep their integer dtype


def test_any_type():
    dataset = Dataset(path=["a.png", "b.png", "c.png"], y=[0, 1, 0])
    dataset.prepare_batches(2)
    assert next(iter(dataset))["path"].tolist() == ["a.png", "b.png"]


@pytest.mark.parametrize("data", [dict(), dict(X=np.zeros((3, 2)), y=np.zeros(4))])
def test_rejects_invalid_data(data):
    with pytest.raises(ValueError):
        Dataset(**data)


# ---------------------------------------------------------------------- batches


def test_default_is_one_batch(dataset):
    assert dataset.n_batches == 1
    assert samples(dataset.get_batch(0)) == list(range(10))


@pytest.mark.parametrize("batch_size, drop_last, sizes", [
    (3, False, [3, 3, 3, 1]),
    (3, True, [3, 3, 3]),
    (5, False, [5, 5]),
    (5, True, [5, 5]),
    (20, False, [10]),
    (20, True, []),
])
def test_n_batches(dataset, batch_size, drop_last, sizes):
    dataset.prepare_batches(batch_size, drop_last=drop_last)
    batches = list(dataset)
    assert dataset.n_batches == len(sizes)
    assert [len(b["y"]) for b in batches] == sizes


def test_in_order(dataset):
    dataset.prepare_batches(4)
    assert [samples(b) for b in dataset] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_batches_are_aligned_and_float32(dataset):
    dataset.prepare_batches(3, shuffle=True)
    for batch in dataset:
        np.testing.assert_array_equal(batch["X"][:, 0], batch["y"])
        assert batch["X"].dtype == DTYPE


def test_shuffle_covers_every_sample_once_per_epoch(dataset):
    dataset.prepare_batches(3, shuffle=True)
    first = sum((samples(b) for b in dataset), [])
    second = sum((samples(b) for b in dataset), [])
    assert sorted(first) == sorted(second) == list(range(10))
    assert first != second  # a new order every epoch
    assert first != list(range(10))


def test_batches_are_copies(dataset):
    dataset.prepare_batches(5)
    batch = dataset.get_batch(0)
    batch["X"] += 100  # hooks and users may modify batches in place
    assert dataset.data["X"].max() == 9


def test_get_batch_out_of_range(dataset):
    dataset.prepare_batches(5)
    with pytest.raises(IndexError):
        dataset.get_batch(2)
    with pytest.raises(ValueError):
        dataset.prepare_batches(0)


# ---------------------------------------------------------------------- hooks


class Doubled(Dataset):
    """load builds X from the indices stored in the dataset, preprocess centers it (both vectorized)."""

    def load(self, batch):
        batch["X"] = np.stack([batch["index"], batch["index"]], axis=1).astype(np.float64)
        return batch

    def preprocess(self, batch):
        batch["X"] -= 4.5
        return batch


def test_hooks():
    dataset = Doubled(index=np.arange(10))
    dataset.prepare_batches(4)
    batch = dataset.get_batch(1)
    np.testing.assert_array_equal(batch["X"], np.array([[4, 4], [5, 5], [6, 6], [7, 7]]) - 4.5)
    assert batch["X"].dtype == DTYPE  # hook outputs are cast too


# ---------------------------------------------------------------------- state


def test_epoch_and_batch_counters(dataset):
    dataset.prepare_batches(4)
    assert (dataset.epoch, dataset.batch) == (0, 0)

    for i, _ in enumerate(dataset):
        assert dataset.batch == i + 1  # batches consumed so far
    assert (dataset.epoch, dataset.batch) == (1, 0)

    list(dataset)
    assert dataset.epoch == 2


def test_break_resumes_the_same_epoch(dataset):
    dataset.prepare_batches(3, shuffle=True)
    seen = list()
    for batch in dataset:
        seen += samples(batch)
        if len(seen) == 6:
            break
    assert (dataset.epoch, dataset.batch) == (0, 2)

    for batch in dataset:  # same order, no reshuffle
        seen += samples(batch)
    assert sorted(seen) == list(range(10))
    assert dataset.epoch == 1


def test_prepare_batches_restarts_the_epoch(dataset):
    dataset.prepare_batches(3)
    next(iter(dataset))
    assert dataset.batch == 1
    dataset.prepare_batches(5)
    assert dataset.batch == 0


def test_resume_from_state(dataset):
    """Saving mid-epoch (with the random state) and resuming yields the same batches as going on."""
    dataset.prepare_batches(3, shuffle=True)
    iterator = iter(dataset)
    next(iterator)
    state, random_state = dataset.get_state(), np.random.get_state()
    expected = [samples(b) for b in iterator] + [samples(b) for b in dataset]  # rest of epoch 0, then epoch 1

    resumed = Dataset(**dataset.data)
    resumed.prepare_batches(3, shuffle=True)
    resumed.load_state(state)
    np.random.set_state(random_state)
    assert [samples(b) for b in resumed] + [samples(b) for b in resumed] == expected
    assert resumed.epoch == 2


def test_state_is_a_copy(dataset):
    dataset.prepare_batches(3, shuffle=True)
    list(dataset)
    state = dataset.get_state()
    state["order"][:] = 0
    assert sorted(dataset.order.tolist()) == list(range(10))

    with pytest.raises(ValueError):
        dataset.load_state({"epoch": 0, "batch": 0, "order": np.arange(3)})


def test_reset(dataset):
    dataset.prepare_batches(3, shuffle=True)
    list(dataset)
    next(iter(dataset))
    assert (dataset.epoch, dataset.batch) == (1, 1)

    dataset.reset()
    assert (dataset.epoch, dataset.batch) == (0, 0)
    np.testing.assert_array_equal(dataset.order, np.arange(10))
    assert (dataset.batch_size, dataset.shuffle) == (3, True)  # settings kept
    assert sorted(sum((samples(b) for b in dataset), [])) == list(range(10))  # a full epoch again


def test_prepare_batches_keeps_the_epoch(dataset):
    dataset.prepare_batches(3)
    list(dataset)
    dataset.prepare_batches(5)
    assert (dataset.epoch, dataset.batch) == (1, 0)

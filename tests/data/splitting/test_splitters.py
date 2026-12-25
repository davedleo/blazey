import numpy as np
import pytest

from blazey.data import Dataset
from blazey.data.splitting import BalancedSplitter, RandomSplitter, Splitter, StratifiedSplitter
from blazey.dtype import DTYPE


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def labels():
    """Imbalanced: 60 samples of class 0, 30 of class 1, 10 of class 2."""
    return np.repeat([0, 1, 2], [60, 30, 10])


@pytest.fixture
def dataset(labels):
    """X[i, 0] = i, so the samples of each part can be traced back."""
    X = np.stack([np.arange(100), np.zeros(100)], axis=1).astype(np.float64)
    return Dataset(X=X, y=labels)


SPLITTERS = [RandomSplitter(0.2), StratifiedSplitter(0.2), BalancedSplitter(0.24)]


def counts(labels: np.ndarray) -> list[int]:
    return np.bincount(labels, minlength=3).tolist()


# ---------------------------------------------------------------------- identity and config


@pytest.mark.parametrize("cls, key", [
    (RandomSplitter, "splitter.random"),
    (StratifiedSplitter, "splitter.stratified"),
    (BalancedSplitter, "splitter.balanced"),
])
def test_registration(cls, key):
    assert Splitter.from_type(key) is cls
    splitter = cls()
    assert splitter.type == key
    assert splitter.root == splitter.family == "splitter"


@pytest.mark.parametrize("splitter", SPLITTERS, ids=lambda s: s.type)
def test_config_round_trip(splitter):
    rebuilt = Splitter.get(splitter.to_config())
    assert type(rebuilt) is type(splitter)
    assert rebuilt.get_config() == splitter.get_config()


def test_get():
    splitter = RandomSplitter()
    assert Splitter.get(splitter) is splitter
    assert isinstance(Splitter.get("splitter.stratified"), StratifiedSplitter)
    assert Splitter.get({"type": "splitter.random", "test_size": 5}).test_size == 5
    with pytest.raises(KeyError):
        Splitter.get("splitter.unknown")
    with pytest.raises(TypeError):
        Splitter.get(0.2)


def test_rejects_invalid_type():
    registry = dict(Splitter._registry)
    for key in ("splitter.random", "splitter.group.k_fold", "optimizer.random"):
        with pytest.raises(ValueError):
            class Invalid(Splitter, type=key):
                def indices(self, n_samples, labels=None):
                    pass
    assert Splitter._registry == registry


@pytest.mark.parametrize("test_size, error", [
    (0.0, ValueError), (1.0, ValueError), (-0.1, ValueError), (0, ValueError), (True, TypeError), ("0.2", TypeError),
])
def test_rejects_invalid_test_size(test_size, error):
    with pytest.raises(error):
        RandomSplitter(test_size)


# ---------------------------------------------------------------------- indices (shared properties)


@pytest.mark.parametrize("splitter", SPLITTERS, ids=lambda s: s.type)
def test_indices_partition_the_samples(splitter, labels):
    train, test = splitter.indices(100, labels)
    assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)  # sorted, no duplicates
    assert len(np.intersect1d(train, test)) == 0
    assert sorted(np.concatenate([train, test]).tolist()) == list(range(100))


@pytest.mark.parametrize("splitter", SPLITTERS, ids=lambda s: s.type)
def test_indices_are_random(splitter, labels):
    first = splitter.indices(100, labels)[1]
    second = splitter.indices(100, labels)[1]
    assert not np.array_equal(first, second)
    np.random.seed(1)
    again = splitter.indices(100, labels)[1]
    np.random.seed(1)
    np.testing.assert_array_equal(splitter.indices(100, labels)[1], again)  # reproducible with the global seed


def test_test_size_fraction_or_count(labels):
    assert len(RandomSplitter(0.25).indices(100)[1]) == 25
    assert len(RandomSplitter(25).indices(100)[1]) == 25
    assert len(RandomSplitter(np.int64(25)).indices(100)[1]) == 25
    assert len(RandomSplitter(np.float32(0.25)).indices(100)[1]) == 25


@pytest.mark.parametrize("test_size", [0.001, 100, 150])
def test_both_parts_non_empty(test_size):
    with pytest.raises(ValueError):
        RandomSplitter(test_size).indices(100)


# ---------------------------------------------------------------------- strategies


def test_random_ignores_labels():
    train, test = RandomSplitter(0.2).indices(100)
    assert (len(train), len(test)) == (80, 20)


def test_stratified_keeps_proportions(labels):
    train, test = StratifiedSplitter(0.2).indices(100, labels)
    assert counts(labels[test]) == [12, 6, 2]
    assert counts(labels[train]) == [48, 24, 8]


def test_stratified_with_string_labels():
    labels = np.array(["cat"] * 8 + ["dog"] * 2)
    train, test = StratifiedSplitter(0.5).indices(10, labels)
    assert sorted(labels[test].tolist()) == ["cat"] * 4 + ["dog"]


def test_balanced_has_equal_test_classes(labels):
    train, test = BalancedSplitter(0.24).indices(100, labels)
    assert counts(labels[test]) == [8, 8, 8]  # 24 // 3 per class
    assert counts(labels[train]) == [52, 22, 2]  # the rest, every class still in train


def test_balanced_rejects_small_classes(labels):
    with pytest.raises(ValueError):
        BalancedSplitter(0.02).indices(100, labels)  # 2 // 3 = 0 per class
    with pytest.raises(ValueError):
        BalancedSplitter(0.3).indices(100, labels)  # class 2 has 10 samples: 10 for test, none left for train


@pytest.mark.parametrize("splitter", [StratifiedSplitter(), BalancedSplitter()], ids=lambda s: s.type)
def test_label_splitters_check_labels(splitter):
    with pytest.raises(ValueError):
        splitter.indices(100)  # no labels
    with pytest.raises(ValueError):
        splitter.indices(100, np.eye(3)[np.zeros(100, dtype=int)])  # one-hot
    with pytest.raises(ValueError):
        splitter.indices(100, np.zeros(50))  # wrong length


# ---------------------------------------------------------------------- split (datasets)


def test_split_builds_datasets(dataset, labels):
    dataset.prepare_batches(16, shuffle=True)
    dataset.train()
    train, test = StratifiedSplitter(0.2).split(dataset)

    assert (len(train), len(test)) == (80, 20)
    for part in (train, test):
        assert type(part) is Dataset
        assert (part.batch_size, part.shuffle, part.is_training) == (16, True, True)
        assert part.data["X"].dtype == DTYPE
        np.testing.assert_array_equal(labels[part.data["X"][:, 0].astype(int)], part.data["y"])  # aligned
    assert counts(test.data["y"]) == [12, 6, 2]


def test_split_twice_for_validation(dataset):
    train, test = StratifiedSplitter(0.2).split(dataset)
    train, validation = StratifiedSplitter(0.25).split(train)
    assert (len(train), len(validation), len(test)) == (60, 20, 20)
    ids = [set(part.data["X"][:, 0].astype(int).tolist()) for part in (train, validation, test)]
    assert set.union(*ids) == set(range(100)) and sum(map(len, ids)) == 100


def test_split_needs_the_target(dataset):
    with pytest.raises(KeyError):
        StratifiedSplitter(target="labels").split(dataset)
    train, test = RandomSplitter().split(Dataset(X=np.zeros((10, 2))))  # no labels needed
    assert (len(train), len(test)) == (8, 2)

from abc import ABC, abstractmethod
from numbers import Integral, Real
from typing import Any

import numpy as np

from blazey.data.dataset import Dataset
from blazey.registry import SPLITTER, parse_type


class Splitter(ABC):
    """
    Base class of the dataset splitters: they decide which samples go to the train part and which to the test part.

    Identity:
        - type: class lineage "splitter.<name>" (e.g. "splitter.stratified"), set at class definition,
          validated by blazey.registry.parse_type
        - root and family: always "splitter" (no families, two-segment keys)

    Responsibilities:
        - indices(n_samples, labels): the split logic, on indices only (no data). Usable on raw arrays:
              train_idx, test_idx = splitter.indices(len(X), y)
        - split(dataset): reads n_samples (and the labels array named target, when needed) from the dataset
          and builds the two parts with dataset.subset, which keeps the class, batch settings and mode
        Index arrays are sorted (original sample order), randomness comes from the global numpy generator.

    Arguments:
        - test_size: float in (0, 1) for a fraction of the samples, int for a number of samples
        - target: name of the labels array, None for the splitters that don't need labels

    Subclasses are declared as `class RandomSplitter(Splitter, type="splitter.random")` and implement `indices`.
    """

    _registry: dict[str, type["Splitter"]] = dict()

    _type: str = SPLITTER
    _root: str = SPLITTER
    _family: str = SPLITTER

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        if type is not None:
            _, family, _ = parse_type(type, SPLITTER)
            if type in Splitter._registry:
                raise ValueError(f"splitter type '{type}' already registered")
            cls._type = type
            cls._family = family
            Splitter._registry[type] = cls

    def __init__(self, test_size: float | int, target: str | None = None):
        if isinstance(test_size, bool) or not isinstance(test_size, Real):
            raise TypeError(f"test_size must be a float or an int, got {test_size.__class__.__name__}")
        if isinstance(test_size, Integral):
            if test_size < 1:
                raise ValueError(f"test_size as a number of samples must be at least 1, got {test_size}")
        elif not 0.0 < test_size < 1.0:
            raise ValueError(f"test_size as a fraction must be in (0, 1), got {test_size}")

        self.test_size = test_size
        self.target = target

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{self.__class__.__name__}({args})"

    # ------------------------------------------------------------------ identity

    @property
    def type(self) -> str:
        """Class lineage, e.g. "splitter.stratified"."""
        return self._type

    @property
    def root(self) -> str:
        """Root of the hierarchy, always "splitter"."""
        return self._root

    @property
    def family(self) -> str:
        """Family of the splitter: always "splitter" (splitters have no families)."""
        return self._family

    @classmethod
    def from_type(cls, key: str) -> "type[Splitter]":
        """Returns the class registered under key."""
        if key not in Splitter._registry:
            raise KeyError(f"unknown splitter type '{key}', available: {sorted(Splitter._registry)}")
        return Splitter._registry[key]

    @classmethod
    def get(cls, spec: "Splitter | str | dict[str, Any]") -> "Splitter":
        """
        Resolves a splitter specification:
            - Splitter: returned as is
            - str: type key, the class is built with its default arguments
            - dict: config as returned by to_config ({"type": ..., **constructor arguments})
        """
        if isinstance(spec, Splitter):
            return spec
        if isinstance(spec, str):
            return cls.from_type(spec)()
        if isinstance(spec, dict):
            config = dict(spec)
            key = config.pop("type")
            return cls.from_type(key)(**config)
        raise TypeError(f"expected Splitter, str or dict, got {spec.__class__.__name__}")

    # ------------------------------------------------------------------ split

    @abstractmethod
    def indices(self, n_samples: int, labels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Split logic: returns the sorted (train, test) index arrays."""
        pass

    def split(self, dataset: Dataset) -> tuple[Dataset, Dataset]:
        """Splits a dataset into (train, test) datasets, built with dataset.subset."""
        labels = None
        if self.target is not None:
            if self.target not in dataset.data:
                raise KeyError(f"{self.__class__.__name__} needs the labels array '{self.target}', "
                               f"the dataset has {list(dataset.data)}")
            labels = dataset.data[self.target]

        train, test = self.indices(dataset.n_samples, labels)
        return dataset.subset(train), dataset.subset(test)

    # ------------------------------------------------------------------ config

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments."""
        config = {"test_size": self.test_size}
        if self.target is not None:
            config["target"] = self.target
        return config

    def to_config(self) -> dict[str, Any]:
        """Full specification, inverse of Splitter.get: {"type": ..., **get_config()}."""
        return {"type": self._type, **self.get_config()}

    # ------------------------------------------------------------------ helpers

    def _n_test(self, n_samples: int) -> int:
        """Number of test samples: a fraction of n_samples (float) or a count (int). Both parts are non-empty."""
        n_test = int(self.test_size) if isinstance(self.test_size, Integral) else round(self.test_size * n_samples)
        if not 1 <= n_test < n_samples:
            raise ValueError(f"test_size {self.test_size} gives {n_test} test samples out of {n_samples}, "
                             f"both parts need at least one sample")
        return n_test

    @staticmethod
    def _check_labels(labels: np.ndarray | None, n_samples: int) -> np.ndarray:
        """Labels as a 1D array with one entry per sample (class ids or names, not one-hot)."""
        if labels is None:
            raise ValueError("this splitter needs labels")
        labels = np.asarray(labels)
        if labels.shape != (n_samples,):
            raise ValueError(f"labels must have shape ({n_samples},), one class per sample, got {labels.shape}")
        return labels

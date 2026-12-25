from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from blazey.data.dataset import Dataset
from blazey.registry import SPLITTER, parse_type


class Splitter(ABC):

    _registry: dict[str, type["Splitter"]] = dict()

    _type: str = SPLITTER

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        if type is not None:
            parse_type(type, SPLITTER)
            cls._type = type
            Splitter._registry[type] = cls

    def __init__(self, test_size: float | int = 0.2, target: str | None = None):
        self.test_size = test_size
        self.target = target  # name of the labels array, only for the splitters that need labels

    @classmethod
    def get(cls, spec: "Splitter | str | dict") -> "Splitter":
        if isinstance(spec, Splitter):
            return spec
        if isinstance(spec, str):
            return Splitter._registry[spec]()
        config = dict(spec)
        return Splitter._registry[config.pop("type")](**config)

    @abstractmethod
    def indices(self, n_samples: int, labels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        pass 

    def split(self, dataset: Dataset) -> tuple[Dataset, Dataset]:
        labels = dataset.data[self.target] if self.target is not None else None
        train, test = self.indices(dataset.n_samples, labels)
        return dataset.subset(train), dataset.subset(test)

    def _n_test(self, n_samples: int) -> int:
        # float: fraction of the samples, int: number of samples
        if isinstance(self.test_size, float):
            return round(self.test_size * n_samples)
        return self.test_size

    def get_config(self) -> dict[str, Any]:
        config = {"test_size": self.test_size}
        if self.target is not None:
            config["target"] = self.target
        return config

    def to_config(self) -> dict[str, Any]:
        return {"type": self._type, **self.get_config()}
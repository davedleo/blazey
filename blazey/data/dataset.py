from abc import ABC, abstractmethod 
from typing import Any 

import numpy as np

from blazey.dtype import DTYPE


class Dataset: 

    def __init__(self, **data): 
        self.data = {k: np.asarray(v) for k, v in data.items()}
        self.size = len(next(iter(self.data.values())))
        self.prepare_batches(self.size)

    def __len__(self) -> int: 
        return self.size 

    def load(self, batch: dict) -> dict: 
        return batch 

    def preprocess(self, batch: dict) -> dict: 
        return batch 

    def prepare_batches(
            self, 
            batch_size: int,
            shuffle: bool = False,
            drop_last: bool = False
    ): 
        self.batch_size = batch_size 
        self.shuffle = shuffle 
        self.drop_last = drop_last 
        self.order = np.arange(self.size)

    def get_batch(self, i: int) -> dict: 
        indices = self.order[i * self.batch_size : (i + 1) * self.batch_size]
        batch = {k: v[indices] for k, v in self.data.items()}
        batch = self.load(batch)
        return self.preprocess(batch)

    def __iter__(self):
        if self.batch == 0 and self.shuffle:
            self.order = np.random.permutation(self.size)  # new order only at the start of an epoch
        while self.batch < self.n_batches:
            batch = self.get_batch(self.batch)
            self.batch += 1  # counted before yielding: if the loop breaks here, this batch is done
            yield batch
        self.batch = 0
        self.epoch += 1

    def get_state(self) -> dict:
        return {"epoch": self.epoch, "batch": self.batch, "order": self.order.copy()}

    def load_state(self, state: dict):
        self.epoch = state["epoch"]
        self.batch = state["batch"]
        self.order = state["order"].copy()
import numpy as np 

from .graph import Graph
from .modules import Module 
from .modules.flow import Input 


class Model: 

    def __init__(
            self, 
            inputs: Input | list[Input],
            name: str | None = None
    ): 
        self.graph = Graph(inputs) 
        self.name = name 
        self._is_training = False 
        self._last_schedule = list[Module] | None = None # last schedule used for training, needed from backward
        self._result_names = {sink: sink.name for sink in self.graph.sinks}

    @property 
    def modules(self) -> dict[str, Module]: 
        return self.graph.modules 

    @property 
    def is_training(self) -> bool: 
        return self._is_training 

    def forward(self, data: dict[str, np.ndarray]) -> np.ndarray: 
        schedule = self.graph.schedule(data.keys()) # Get the right schedule for the input data (f.e., skip target input during evaluation)
        values = self._run(schedule, data)
        self._last_schedule = schedule if self._is_training else None
        sinks = self.graph.runnable_sinks(data.keys()) # Find runnable sinks given available data
        return {self._result_names[sink]: values[sink] for sink in sinks}

    def _run(self, schedule: list[Module], data: dict[Module, np.ndarray]) -> dict[str, np.ndarray]: 
        values: dict[Module, np.ndarray] = dict()
        for module in schedule: 
            if module.prev: 
                values[module] = module.forward(*[values[prev_module] for prev_module in module.prev]) # arguments are the output of the previous modules
            else: 
                values[module] = module.forward(data[module.name]) # Input argument is by input name
        return values 

    def _backward(self): 
        for module in self._last_schedule: 
            module.zero_dy()
        for module in reversed(self._last_schedule): 
            module.backward()

    def train(self): 
        self._is_training = True 
        for module in self.modules.values(): 
            module.train()

    def eval(self): 
        self._is_training = False 
        self._last_schedule = None
        for module in self.modules.values(): 
            module.eval()

    def zero_grads(self): 
        for module in self.modules.values(): 
            module.zero_grads()
        
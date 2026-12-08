from collections import deque
import numpy as np 

from .modules import Module  
from .modules.flow import Input 


class Graph: 

    def __init__(self, inputs: Input | list[Input]): 
        self.inputs: list[Input] = [inputs] if isinstance(inputs, Input) else inputs 
        
        discovered = self._discover()
        order = self._sort(discovered)
        self.modules = self._assign_keys(order)  
        self.keys_map = {module: key for key, module in self.modules}
        self.sinks = [module for module in order if not module.next] # Output or Loss 
        self._ancestors = {sink: self._ancestors_of(sink) for sink in self.sinks}

    def __len__(self) -> int: 
        return len(self.modules)

    def _discover(self) -> set[Module]: 
        discovered = set(self.inputs) # Each input is already discovered 

        # Buffer existing modules in the stack and run through each branch 
        stack = list(self.inputs)
        while stack: # Iterate until the stack is not empty 
            for module in stack.pop().next: # Remove module from the stack and explore its next list
                if module not in discovered: 
                    discovered.add(module)
                    stack.append(module)

        return discovered

    def _sort(self, discovered: set[Module]) -> list[Module]:
        # Calculate in-degree of each node 
        degree = {module: len(module.prev) for module in discovered}
        queue = deque(self.inputs)
        
        # Find the order via Kahn's algorithm
        order = list()
        while queue: # Iterate until the queue is not empty 
            module = queue.popleft() # Get the first module of the queue 
            order.append(module) # This is the current "starting point"
            for next_module in module.next: 
                degree[next_module] -= 1 # One of the previous modules in the graph has been visited, so the counter is udpated
                if degree[next_module] == 0: # If there are no more previous modules to explore, the current next_module becomes the new root
                    queue.append(next_module)

        if len(order) < len(discovered): # This is not possible, cycle 
            raise ValueError() 

        return order

    def _assign_keys(order: list[Module]) -> dict[str, Module]: 
        counts: dict[str, int] = dict()

        # Module key is module_type.index
        modules: dict[str, Module] = dict()
        for module in order: 
            i = counts.get(module.type, 0)
            counts[module.type] += 1 
            modules[f"{module.type}.{i}"] = module 

        return modules

    def _ancestors_of(module: Module) -> set[Module]: 
        ancestors: set[Module] = {module}

        # Add ancestors similarly to the discovery algorithm 
        stack = [module]
        while stack: 
            for prev_module in stack.pop().prev: 
                if prev_module not in ancestors: 
                    ancestors.add(prev_module)
                    stack.append(prev_module)

        return ancestors
    
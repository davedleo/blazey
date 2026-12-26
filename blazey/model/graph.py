from collections import deque
from collections.abc import Iterable

from .modules import Module
from .modules.flow import Input


class Graph:
    """
    Structure of a model: modules, edges, topological order and keys. Holds no arrays and runs nothing.

    Built once from the inputs, read-only afterwards (link more modules -> build a new Graph):
        - discovery: every module reachable from the inputs through next
        - validation: named and unique inputs, every source is a listed Input, every module has its declared
          inputs, every branch ends in a sink (Output or loss), no cycles
        - order: topological (Kahn), deterministic: inputs in the given order, then next in link order
        - keys: "<type>.<index>", the index counted per type along the order (e.g. "module.layer.linear.0")

    Attributes:
        - inputs: the Inputs, in the given order
        - modules: key -> module, in topological order
        - keys_map: module -> key
        - sinks: modules without next (Outputs and losses), in topological order
    """

    def __init__(self, inputs: Input | list[Input]):
        self.inputs: list[Input] = [inputs] if isinstance(inputs, Input) else list(inputs)
        self._validate_inputs()

        discovered = self._discover()
        self._validate_edges(discovered)  # before sorting: an outside source would look like a cycle
        order = self._sort(discovered)

        self.modules: dict[str, Module] = self._assign_keys(order)
        self.keys_map: dict[Module, str] = {module: key for key, module in self.modules.items()}
        self.sinks: list[Module] = [module for module in order if not module.next]  # Outputs and losses

        # Precomputed per sink: its ancestors (itself included) and the names of the Inputs it needs
        self._ancestors: dict[Module, set[Module]] = {sink: self._ancestors_of(sink) for sink in self.sinks}
        self._needs: dict[Module, frozenset[str]] = {
            sink: frozenset(module.name for module in ancestors if isinstance(module, Input))
            for sink, ancestors in self._ancestors.items()
        }
        self._schedules: dict[frozenset[str], list[Module]] = dict()

    def __len__(self) -> int:
        return len(self.modules)

    def __repr__(self) -> str:
        return f"Graph(inputs={self.input_names}, modules={len(self)}, sinks={len(self.sinks)})"

    @property
    def input_names(self) -> list[str]:
        return [i.name for i in self.inputs]

    # ------------------------------------------------------------------ construction

    def _discover(self) -> set[Module]:
        """Every module reachable from the inputs through next."""
        discovered = set(self.inputs)  # each input is already discovered

        # Depth-first through each branch
        stack = list(self.inputs)
        while stack:
            for module in stack.pop().next:
                if module not in discovered:
                    discovered.add(module)
                    stack.append(module)

        return discovered

    def _sort(self, discovered: set[Module]) -> list[Module]:
        """
        Kahn's algorithm. The in-degree is len(prev), duplicate edges included: next holds the duplicates too,
        so each edge decrements once. Raises on cycles (modules whose in-degree never reaches 0).
        """
        degree = {module: len(module.prev) for module in discovered}
        queue = deque(self.inputs)

        order = list()
        while queue:
            module = queue.popleft()
            order.append(module)
            for next_module in module.next:
                degree[next_module] -= 1  # one more input of next_module is placed
                if degree[next_module] == 0:  # all its inputs are placed: it can be placed too
                    queue.append(next_module)

        if len(order) < len(discovered):
            cycle = sorted(str(m) for m in discovered if degree[m] > 0)
            raise ValueError(f"the graph has a cycle through {cycle}")

        return order

    @staticmethod
    def _assign_keys(order: list[Module]) -> dict[str, Module]:
        """Keys "<type>.<index>", the index counted per type along the order."""
        counts: dict[str, int] = dict()
        modules: dict[str, Module] = dict()
        for module in order:
            i = counts.get(module.type, 0)
            counts[module.type] = i + 1
            modules[f"{module.type}.{i}"] = module

        return modules

    @staticmethod
    def _ancestors_of(module: Module) -> set[Module]:
        """The module and every module it depends on, through prev (same walk as the discovery)."""
        ancestors: set[Module] = {module}
        stack = [module]
        while stack:
            for prev_module in stack.pop().prev:
                if prev_module not in ancestors:
                    ancestors.add(prev_module)
                    stack.append(prev_module)

        return ancestors

    # ------------------------------------------------------------------ validation

    def _validate_inputs(self):
        if not self.inputs:
            raise ValueError("a graph needs at least one Input")
        for i in self.inputs:
            if not isinstance(i, Input):
                raise TypeError(f"inputs must be Input modules, got {i}")
            if i.name is None:
                raise ValueError(f"{i} needs a name: data is fed by Input name")
        if len(set(self.inputs)) < len(self.inputs):
            raise ValueError("the same Input is listed twice")
        names = self.input_names
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"Input names must be unique, duplicated: {duplicates}")

    @staticmethod
    def _validate_edges(discovered: set[Module]):
        for module in discovered:
            outside = [p for p in module.prev if p not in discovered]
            if outside:
                raise ValueError(
                    f"{module} is fed by {[str(p) for p in outside]}, not reachable from the inputs: "
                    f"every source must be an Input listed in the graph"
                )
            if module._n_inputs is not None and len(module.prev) != module._n_inputs:
                raise ValueError(f"{module} takes {module._n_inputs} input(s), linked to {len(module.prev)}")
            if len(module.prev) < module._min_inputs:
                raise ValueError(f"{module} takes at least {module._min_inputs} inputs, linked to {len(module.prev)}")
            if not module.next and not module._is_sink:
                raise ValueError(f"{module} feeds nothing: end every branch with an Output or a loss")

    # ------------------------------------------------------------------ scheduling

    def runnable_sinks(self, fed: Iterable[str]) -> list[Module]:
        """Sinks whose Inputs are all in fed, in topological order."""
        fed = frozenset(fed)
        return [sink for sink in self.sinks if self._needs[sink] <= fed]

    def schedule(self, fed: Iterable[str]) -> list[Module]:
        """
        Modules to run when the Inputs named in fed receive data, in topological order: the ancestors of the
        runnable sinks. E.g. {"x", "y"} runs losses and outputs, {"x"} only the outputs. Fed Inputs that no
        runnable sink needs are skipped. Cached per set of names. Raises KeyError on unknown names.
        """
        fed = frozenset(fed)
        if fed not in self._schedules:
            unknown = fed - set(self.input_names)
            if unknown:
                raise KeyError(f"unknown inputs {sorted(unknown)}, expected names in {self.input_names}")
            needed: set[Module] = set()
            for sink in self.runnable_sinks(fed):
                needed |= self._ancestors[sink]
            self._schedules[fed] = [module for module in self.modules.values() if module in needed]

        return self._schedules[fed]

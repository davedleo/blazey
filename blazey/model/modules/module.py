from abc import ABC, abstractmethod
from itertools import count
from typing import Any

import numpy as np

from blazey.dtype import DTYPE
from blazey.registry import MODULE, MODULE_FAMILIES, parse_type


class Module(ABC):
    """
    Base node of the computational graph.

    Identity:
        - type: class lineage "module.<family>.<name>" (e.g. "module.layer.linear"), set at class definition,
          validated by blazey.registry.parse_type
        - root: first segment of type, always "module"
        - family: second segment of type (layer, activation, flow, loss). A base class can
          fix it (Layer sets _family = "layer"): its subclasses must then use types "module.<family>.<name>"
        - id: unique runtime identifier, never reused within the process
        - name: optional human readable label (the Model identifies modules by type plus a per-model index)

    Graph:
        - prev: ordered inputs, prev[i] feeds the i-th argument of function (duplicates allowed)
        - next: consumers of the output, each one sends back a gradient contribution
        - _n_inputs: number of inputs a class accepts, declared by the class (1 by default, None for any
          number), enforced by link. The model checks that every module is fully linked
        - _is_sink: declared by classes that can't feed other modules (losses, Output), enforced by link

    Backpropagation (modules visited in reverse topological order):
        1. each consumer in next calls accumulate(d) on this module, contributions are summed into self.dy
        2. backward() runs once on the total: gradients(self.dy) returns one gradient per input
        3. each input gradient is pushed to the matching prev module via accumulate
        Sinks run even without dy: losses start the chain (gradients receives None), Output returns None.
        A None input gradient (an input that needs none, e.g. a loss target) is not pushed.
        Multiple losses are summed naturally at shared modules.

    Subclasses are declared as `class Linear(Module, type="module.layer.linear")` and implement
    `function` (forward math) and `gradients` (input gradients + parameter gradients accumulation).
    """

    _registry: dict[str, type["Module"]] = dict()
    _ids = count()

    _type: str = MODULE
    _root: str = MODULE
    _family: str = MODULE

    _n_inputs: int | None = 1
    _is_sink: bool = False

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        # A base class may fix the family of its subclasses (e.g. Layer sets _family = "layer")
        if cls._family != MODULE and cls._family not in MODULE_FAMILIES:
            raise ValueError(f"{cls.__name__}._family must be one of {list(MODULE_FAMILIES)}, got '{cls._family}'")

        if type is not None:
            _, family, _ = parse_type(type, MODULE)
            if cls._family != MODULE and family != cls._family:
                prefix = f"{MODULE}.{cls._family}."
                raise ValueError(f"{cls.__name__} is a '{cls._family}', its type must start with '{prefix}', got '{type}'")
            if type in Module._registry:
                raise ValueError(f"module type '{type}' already registered")
            cls._type = type
            cls._family = family
            Module._registry[type] = cls

    def __init__(self, name: str | None = None):
        self._id: int = next(Module._ids)
        self._name: str | None = name
        self._is_training: bool = False

        self.prev: list["Module"] = list()
        self.next: list["Module"] = list()

        self.x: tuple[np.ndarray, ...] | None = None
        self.y: np.ndarray | None = None
        self.dy: np.ndarray | None = None

        self.params: dict[str, np.ndarray] = dict()
        self.buffers: dict[str, np.ndarray] = dict()
        self.grads: dict[str, np.ndarray] = dict()
        self.regularized: set[str] = set()  # keys of the params the optimizer may regularize (weight decay)

    def __str__(self) -> str:
        return f"{self._name or self._type}#{self._id}"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(type={self._type}, name={self._name}, id={self._id})"

    # ------------------------------------------------------------------ identity

    @property
    def id(self) -> int:
        """Unique runtime identifier (process-wide counter). Not stable across runs: never use it as a save key."""
        return self._id

    @property
    def name(self) -> str | None:
        """Readable identifier, unique within a model. Stable across runs: used as key for saving."""
        return self._name

    @name.setter
    def name(self, name: str):
        self._name = name

    @property
    def type(self) -> str:
        """Class lineage, e.g. "module.layer.linear"."""
        return self._type

    @property
    def root(self) -> str:
        """Root of the hierarchy: the first segment of type, always "module"."""
        return self._root

    @property
    def family(self) -> str:
        """Family of the module: the second segment of type (layer, activation, flow, loss)."""
        return self._family

    @property
    def is_training(self) -> bool:
        """Whether forward caches inputs and outputs for backward."""
        return self._is_training

    @property
    def has_params(self) -> bool:
        """Whether the module owns trainable parameters."""
        return len(self.params) > 0

    @classmethod
    def from_type(cls, key: str) -> "type[Module]":
        """Returns the class registered under key (used to rebuild a saved model)."""
        return Module._registry[key]

    # ------------------------------------------------------------------ math (to implement)

    @abstractmethod
    def function(self, *x: np.ndarray) -> np.ndarray:
        """Forward math. Receives one array per element of prev, in order."""
        pass

    @abstractmethod
    def gradients(self, dy: np.ndarray | None) -> np.ndarray | tuple[np.ndarray, ...]:
        """
        Backward math. Reads self.x / self.y, accumulates (+=) into self.grads and
        returns the gradient w.r.t. each input, in the same order as prev.
        dy is None for losses (they are the source of backpropagation).
        """
        pass

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments (override in subclasses)."""
        return dict()

    # ------------------------------------------------------------------ graph

    def link(self, module: "Module") -> "Module":
        """
        self -> module, returns module (chainable). The order of the calls defines the order of module's inputs.
        Raises ValueError if self is a sink or module already has all the inputs it declares (_n_inputs).
        """
        if self._is_sink:
            raise ValueError(f"{self} can't feed other modules")
        if module._n_inputs is not None and len(module.prev) >= module._n_inputs:
            raise ValueError(f"{module} takes {module._n_inputs} input(s), already linked to {len(module.prev)}")

        self.next.append(module)
        module.prev.append(self)

        return module

    # ------------------------------------------------------------------ propagation

    def forward(self, *x: np.ndarray) -> np.ndarray:
        """
        Computes the output from one array per element of prev, in order.
        In training mode, caches references (not copies) to the inputs (self.x) and the output (self.y).
        """
        y = self.function(*x)

        if self._is_training:
            self.x = x
            self.y = y

        return y

    def accumulate(self, dy: np.ndarray):
        """Receives a gradient contribution from one of the next modules."""
        if self.dy is None:
            self.dy = dy
        else:
            # Not in place: dy may be shared (e.g. an add node returns the same array to every input)
            self.dy = self.dy + dy

    def backward(self) -> tuple[np.ndarray, ...] | None:
        """
        Computes the input gradients from the accumulated dy and dispatches them to prev.
        Must be called in reverse topological order (handled by the model). None gradients are not pushed.
        """
        if self.x is None:
            raise RuntimeError(f"{self} has no cached inputs, run forward in training mode first")
        if self.dy is None and not self._is_sink:
            return None  # not on any path to a loss

        dx = self.gradients(self.dy)
        if not isinstance(dx, tuple):
            dx = (dx,)

        for module, d in zip(self.prev, dx):
            if d is not None:
                module.accumulate(d)

        return dx

    def train(self):
        """Enables caching for backward."""
        self._is_training = True

    def eval(self):
        """Disables caching and frees the cached arrays."""
        self._is_training = False
        self.clear()

    def clear(self):
        """Drops the cached x, y and dy (grads are kept, see zero_grads)."""
        self.x = None
        self.y = None
        self.dy = None

    def zero_grads(self):
        """Resets the gradients in place, keeping the references held by the optimizer valid."""
        for g in self.grads.values():
            g.fill(0)

    def zero_dy(self):
        """Drops the accumulated output gradient, before a new backward pass (x and y are kept)."""
        self.dy = None

    # ------------------------------------------------------------------ state

    def _add_param(self, key: str, value: np.ndarray, regularized: bool = False):
        """
        Registers a trainable parameter (cast to DTYPE) and its zero-initialized gradient.
        regularized: whether the optimizer may apply weight decay to it (weights yes, biases and norms no).
        """
        self.params[key] = np.ascontiguousarray(value, dtype=DTYPE)
        self.grads[key] = np.zeros_like(self.params[key])
        if regularized:
            self.regularized.add(key)

    def _add_buffer(self, key: str, value: np.ndarray):
        """Registers a non-trainable state array (cast to DTYPE, e.g. running statistics), saved but never optimized."""
        self.buffers[key] = np.ascontiguousarray(value, dtype=DTYPE)

    @staticmethod
    def _get(state: dict[str, np.ndarray], copy: bool) -> dict[str, np.ndarray]:
        if copy:
            return {k: v.copy() for k, v in state.items()}
        return state

    @staticmethod
    def _load(state: dict[str, np.ndarray], values: dict[str, np.ndarray], strict: bool):
        if strict:
            missing = state.keys() - values.keys()
            unexpected = values.keys() - state.keys()
            if missing or unexpected:
                raise KeyError(f"missing: {sorted(missing)}, unexpected: {sorted(unexpected)}")

        for k, v in values.items():
            if k not in state:
                continue
            if state[k].shape != v.shape:
                raise ValueError(f"'{k}': expected shape {state[k].shape}, got {v.shape}")
            # In place: keeps the references held by the optimizer valid
            state[k][...] = v

    def get_params(self, copy: bool = False) -> dict[str, np.ndarray]:
        """Returns the parameters: the dict itself by default, independent copies if copy is True."""
        return self._get(self.params, copy)

    def get_buffers(self, copy: bool = False) -> dict[str, np.ndarray]:
        """Returns the buffers: the dict itself by default, independent copies if copy is True."""
        return self._get(self.buffers, copy)

    def get_grads(self, copy: bool = False) -> dict[str, np.ndarray]:
        """Returns the gradients: the dict itself by default, independent copies if copy is True."""
        return self._get(self.grads, copy)

    def load_params(self, params: dict[str, np.ndarray], strict: bool = True):
        """
        Copies values into the existing parameter arrays (in place).
        strict: raises KeyError on missing or unexpected keys, otherwise unknown keys are ignored.
        Raises ValueError on shape mismatch.
        """
        self._load(self.params, params, strict)

    def load_buffers(self, buffers: dict[str, np.ndarray], strict: bool = True):
        """Same as load_params, for buffers."""
        self._load(self.buffers, buffers, strict)

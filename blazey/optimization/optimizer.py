from abc import ABC
from typing import Any

import numpy as np

from blazey.model.modules import Module
from blazey.registry import OPTIMIZER, OPTIMIZER_FAMILIES, parse_type


class Optimizer(ABC):
    """
    Base class of the optimizers: they update the parameters of a set of modules in place.

    Identity:
        - type: class lineage "optimizer.<family>.<name>" (e.g. "optimizer.gradient.stochastic_gradient_descent"),
          set at class definition, validated by blazey.registry.parse_type
        - root: first segment of type, always "optimizer"
        - family: second segment of type (gradient, gradient_free). A base class fixes it
          (GradientOptimizer sets _family = "gradient"): its subclasses must then use types "optimizer.<family>.<name>"

    Parameters:
        Collected once from the modules (model.modules: {key: module}), as a list of entries
            {"key": "<module key>.<param name>", "param": array, "grad": array, "regularized": bool}
        holding references to the module arrays: the optimizer updates them in place, so the modules see the
        new values without re-linking.

    State:
        - steps: number of step() calls
        - state: whatever the optimizer keeps between steps (momentum buffers, populations, ...)
        get_state returns a deep copy of both, load_state restores one (to resume training).

    Subclasses are declared as `class Adam(GradientOptimizer, type="optimizer.gradient.adam")`.
    """

    _registry: dict[str, type["Optimizer"]] = dict()

    _type: str = OPTIMIZER
    _root: str = OPTIMIZER
    _family: str = OPTIMIZER

    def __init_subclass__(cls, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        # A base class may fix the family of its subclasses (e.g. GradientOptimizer sets _family = "gradient")
        if cls._family != OPTIMIZER and cls._family not in OPTIMIZER_FAMILIES:
            raise ValueError(f"{cls.__name__}._family must be one of {list(OPTIMIZER_FAMILIES)}, got '{cls._family}'")

        if type is not None:
            _, family, _ = parse_type(type, OPTIMIZER)
            if cls._family != OPTIMIZER and family != cls._family:
                prefix = f"{OPTIMIZER}.{cls._family}."
                raise ValueError(f"{cls.__name__} is a '{cls._family}', its type must start with '{prefix}', got '{type}'")
            if type in Optimizer._registry:
                raise ValueError(f"optimizer type '{type}' already registered")
            cls._type = type
            cls._family = family
            Optimizer._registry[type] = cls

    def __init__(self, modules: dict[str, Module]):
        self.steps: int = 0
        self.state: dict[str, Any] = dict()

        self.params: list[dict[str, Any]] = list()
        for module_key, module in modules.items():
            for param_name, param in module.params.items():
                self.params.append({
                    "key": f"{module_key}.{param_name}",
                    "param": param,
                    "grad": module.grads[param_name],
                    "regularized": param_name in module.regularized
                })

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{self.__class__.__name__}({args})"

    # ------------------------------------------------------------------ identity

    @property
    def type(self) -> str:
        """Class lineage, e.g. "optimizer.gradient.stochastic_gradient_descent"."""
        return self._type

    @property
    def root(self) -> str:
        """Root of the hierarchy: the first segment of type, always "optimizer"."""
        return self._root

    @property
    def family(self) -> str:
        """Family of the optimizer: the second segment of type (gradient, gradient_free)."""
        return self._family

    @classmethod
    def from_type(cls, key: str) -> "type[Optimizer]":
        """Returns the class registered under key."""
        if key not in Optimizer._registry:
            raise KeyError(f"unknown optimizer type '{key}', available: {sorted(Optimizer._registry)}")
        return Optimizer._registry[key]

    # ------------------------------------------------------------------ config and state

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments, modules excluded (override in subclasses)."""
        return dict()

    def get_state(self) -> dict[str, Any]:
        """Deep copy of the training state: {"steps": int, "state": dict}."""
        return {"steps": self.steps, "state": self._copy(self.state)}

    def load_state(self, state: dict[str, Any]):
        """Restores a state returned by get_state (copied: the source stays untouched)."""
        self.steps = state["steps"]
        self.state = self._copy(state["state"])

    @staticmethod
    def _copy(state: Any) -> Any:
        """Deep copy of nested dicts of arrays (other values are immutable and shared)."""
        if isinstance(state, dict):
            return {k: Optimizer._copy(v) for k, v in state.items()}
        if isinstance(state, np.ndarray):
            return state.copy()
        return state

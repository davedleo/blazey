"""
Type keys of the registered classes.

A type key is the lineage of a class, read left to right: one lowercase snake_case segment per abstract base
in its inheritance chain, then one for the concrete class.

    Module -> Layer -> Linear        "module.layer.linear"
    Initializer -> XavierNormal      "initializer.xavier_normal"

Segments:
    - root: the root base class of the hierarchy (Module, Initializer, Optimizer), which owns the registry
    - family: the abstract base the class belongs to (Layer, Activation, Flow, Loss). Roots without families
      have two-segment keys, and their family is the root itself
    - name: the concrete class

Roots and families are listed once here (HIERARCHY), so every key is unique across the whole project even
though each root keeps its own registry.
"""

import re
from typing import Any


MODULE: str = "module"
INITIALIZER: str = "initializer"
OPTIMIZER: str = "optimizer"
REGULARIZER: str = "regularizer"
SPLITTER: str = "splitter"

MODULE_FAMILIES: tuple[str, ...] = ("layer", "activation", "flow", "loss")
OPTIMIZER_FAMILIES: tuple[str, ...] = ("gradient", "gradient_free")

HIERARCHY: dict[str, tuple[str, ...]] = {
    MODULE: MODULE_FAMILIES,
    OPTIMIZER: OPTIMIZER_FAMILIES,
    INITIALIZER: (),
    REGULARIZER: (),
    SPLITTER: ()
}

_SEGMENT = re.compile(r"[a-z0-9_]+")


def parse_type(key: str, root: str) -> tuple[str, str, str]:
    """
    Splits a type key into (root, family, name) after validating it:
        - a root with families: "<root>.<family>.<name>", with family in HIERARCHY[root]
        - a root without families: "<root>.<name>", and family is the root
    Every segment is lowercase snake_case. Raises ValueError otherwise.
    """
    families = HIERARCHY[root]
    segments = key.split(".")

    if len(segments) != (3 if families else 2) or not all(_SEGMENT.fullmatch(s) for s in segments):
        shape = f"{root}.<family>.<name>" if families else f"{root}.<name>"
        raise ValueError(f"type must be '{shape}' with lowercase snake_case segments, got '{key}'")
    if segments[0] != root:
        raise ValueError(f"type '{key}' must start with '{root}.'")

    if not families:
        return root, root, segments[1]

    _, family, name = segments
    if family not in families:
        raise ValueError(f"unknown {root} family '{family}' in '{key}', expected one of {list(families)}")
    return root, family, name


class Registrable:
    """
    Shared identity of the registered classes: type key, registry, config.

    A root declares itself with `root` and owns one registry; its subclasses register with `type`:

        class Optimizer(Registrable, root="optimizer")
        class GradientOptimizer(Optimizer):              _family = "gradient" (fixes the family of its subclasses)
        class Adam(GradientOptimizer, type="optimizer.gradient.adam")

    Identity:
        - type: class lineage, validated by parse_type ("<root>.<family>.<name>", or "<root>.<name>" for the
          roots without families). Unique within the root, registered at class definition
        - root: first segment of type
        - family: second segment of type, the root itself for the roots without families. A base class may fix
          it (_family), its subclasses must then use types "<root>.<family>.<name>"

    Config:
        - get_config: JSON-serializable constructor arguments (extended by subclasses)
        - to_config: {"type": ..., **get_config()}, inverse of get
        - get(spec, *args): resolves an instance, a type key or a config dict, extra args go first to the
          constructor (e.g. Optimizer.get(spec, model.modules))
    """

    _registry: dict[str, type]
    _type: str
    _root: str
    _family: str

    def __init_subclass__(cls, root: str | None = None, type: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)

        if root is not None:
            if root not in HIERARCHY:
                raise ValueError(f"unknown root '{root}', expected one of {list(HIERARCHY)}")
            cls._registry = dict()
            cls._type = cls._root = cls._family = root
            return

        if not hasattr(cls, "_root"):
            raise TypeError(f"{cls.__name__} must subclass a root, or declare one with root=...")

        families = HIERARCHY[cls._root]
        if cls._family != cls._root and cls._family not in families:
            raise ValueError(f"{cls.__name__}._family must be one of {list(families)}, got '{cls._family}'")

        if type is not None:
            _, family, _ = parse_type(type, cls._root)
            if cls._family != cls._root and family != cls._family:
                prefix = f"{cls._root}.{cls._family}."
                raise ValueError(f"{cls.__name__} is a '{cls._family}', its type must start with '{prefix}', got '{type}'")
            if type in cls._registry:
                raise ValueError(f"{cls._root} type '{type}' already registered")
            cls._type = type
            cls._family = family
            cls._registry[type] = cls

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{self.__class__.__name__}({args})"

    # ------------------------------------------------------------------ identity

    @property
    def type(self) -> str:
        """Class lineage, e.g. "optimizer.gradient.adam"."""
        return self._type

    @property
    def root(self) -> str:
        """Root of the hierarchy: the first segment of type."""
        return self._root

    @property
    def family(self) -> str:
        """Family: the second segment of type, the root itself for the roots without families."""
        return self._family

    @classmethod
    def from_type(cls, key: str) -> type:
        """Returns the class registered under key."""
        if key not in cls._registry:
            raise KeyError(f"unknown {cls._root} type '{key}', available: {sorted(cls._registry)}")
        return cls._registry[key]

    @classmethod
    def get(cls, spec: Any, *args: Any) -> Any:
        """
        Resolves a specification into an instance of cls:
            - instance: returned as is
            - str: type key, the class is built with args and its default arguments
            - dict: config as returned by to_config ({"type": ..., **constructor arguments})
        """
        if isinstance(spec, cls):
            return spec
        if isinstance(spec, str):
            key, config = spec, dict()
        elif isinstance(spec, dict):
            config = dict(spec)
            key = config.pop("type")
        else:
            raise TypeError(f"expected {cls.__name__}, str or dict, got {spec.__class__.__name__}")

        found = cls.from_type(key)
        if not issubclass(found, cls):
            raise TypeError(f"'{key}' is a {found.__name__}, expected a subclass of {cls.__name__}")
        return found(*args, **config)

    # ------------------------------------------------------------------ config

    def get_config(self) -> dict[str, Any]:
        """JSON-serializable constructor arguments (extend in subclasses)."""
        return dict()

    def to_config(self) -> dict[str, Any]:
        """Full specification, inverse of get: {"type": ..., **get_config()}."""
        return {"type": self._type, **self.get_config()}

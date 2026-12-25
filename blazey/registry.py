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

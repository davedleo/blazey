"""
Type keys of the registered classes.

Every registered class is identified by a type key "<family>.<name>" (e.g. "layer.linear",
"initializer.gaussian"). Families are listed once here, so a key is unique across the whole project
even though each root class (Module, Initializer, ...) keeps its own registry.

Families:
    - module families: layer, activation, flow, loss (all subclasses of Module)
    - initializer: parameter initializers (subclasses of Initializer)
    - optimizer: parameter optimizers (subclasses of Optimizer)
"""

import re


MODULE_FAMILIES: tuple[str, ...] = ("layer", "activation", "flow", "loss")
INITIALIZER: str = "initializer"
OPTIMIZER: str = "optimizer"

FAMILIES: tuple[str, ...] = (*MODULE_FAMILIES, INITIALIZER, OPTIMIZER)

_NAME = re.compile(r"[a-z0-9_]+")


def parse_type(key: str, families: tuple[str, ...]) -> tuple[str, str]:
    """
    Splits a type key into (family, name) after validating it:
        - the format is "<family>.<name>", with a lowercase snake_case name
        - the family is one of the given families (a subset of FAMILIES)
    Raises ValueError otherwise.
    """
    family, sep, name = key.partition(".")
    if not sep or _NAME.fullmatch(name) is None:
        raise ValueError(f"type must be '<family>.<name>' with a lowercase snake_case name, got '{key}'")
    if family not in families:
        raise ValueError(f"type '{key}' must start with one of {list(families)}")
    return family, name

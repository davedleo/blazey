import numpy as np
import pytest

from blazey.model.modules.module import Module
from blazey.registry import FAMILIES, INITIALIZER, MODULE_FAMILIES, OPTIMIZER, parse_type


def test_families_are_unique():
    assert len(FAMILIES) == len(set(FAMILIES))
    assert INITIALIZER not in MODULE_FAMILIES and OPTIMIZER not in MODULE_FAMILIES


@pytest.mark.parametrize(
    "key, expected",
    [
        ("layer.linear", ("layer", "linear")),
        ("loss.cross_entropy", ("loss", "cross_entropy")),
        ("initializer.xavier_uniform", ("initializer", "xavier_uniform")),
    ],
)
def test_parse_type(key, expected):
    assert parse_type(key, FAMILIES) == expected


@pytest.mark.parametrize(
    "key",
    [
        "linear",  # no family
        "layer.",  # empty name
        "layr.linear",  # unknown family
        "layer.Linear",  # not snake_case
        "layer.conv.2d",  # extra segment
        "initializer.gaussian",  # family not allowed for this root
    ],
)
def test_parse_type_rejects(key):
    with pytest.raises(ValueError):
        parse_type(key, MODULE_FAMILIES)


@pytest.mark.parametrize("key", ["layr.linear_test", "initializer.linear_test", "layer"])
def test_module_rejects_invalid_type(key):
    with pytest.raises(ValueError):
        class Invalid(Module, type=key):
            def function(self, x: np.ndarray) -> np.ndarray:
                return x

            def gradients(self, dy: np.ndarray) -> np.ndarray:
                return dy

    assert key not in Module._registry

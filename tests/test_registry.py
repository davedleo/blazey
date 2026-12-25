import numpy as np
import pytest

from blazey.model.modules.module import Module
from blazey.registry import HIERARCHY, INITIALIZER, MODULE, OPTIMIZER, REGULARIZER, SPLITTER, parse_type


def test_roots_and_families_are_unique():
    names = [*HIERARCHY, *(f for families in HIERARCHY.values() for f in families)]
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    "key, root, expected",
    [
        ("module.layer.linear", MODULE, ("module", "layer", "linear")),
        ("module.loss.cross_entropy", MODULE, ("module", "loss", "cross_entropy")),
        ("initializer.xavier_uniform", INITIALIZER, ("initializer", "initializer", "xavier_uniform")),
        ("optimizer.gradient.adam", OPTIMIZER, ("optimizer", "gradient", "adam")),
        ("optimizer.gradient_free.particle_swarm", OPTIMIZER, ("optimizer", "gradient_free", "particle_swarm")),
        ("regularizer.l2", REGULARIZER, ("regularizer", "regularizer", "l2")),
        ("splitter.stratified", SPLITTER, ("splitter", "splitter", "stratified")),
    ],
)
def test_parse_type(key, root, expected):
    assert parse_type(key, root) == expected


@pytest.mark.parametrize(
    "key",
    [
        "linear",  # single segment
        "layer.linear",  # missing root
        "module.linear",  # missing family
        "module.layer.",  # empty name
        "module.layr.linear",  # unknown family
        "module.layer.Linear",  # not snake_case
        "module.layer.conv.2d",  # extra segment
        "modules.layer.linear",  # wrong root
        "initializer.layer.linear",  # other root
    ],
)
def test_parse_type_rejects_module_keys(key):
    with pytest.raises(ValueError):
        parse_type(key, MODULE)


@pytest.mark.parametrize(
    "key",
    [
        "gaussian",  # single segment
        "initializer.random.gaussian",  # initializers have no families
        "module.gaussian",  # other root
        "initializer.Gaussian",  # not snake_case
    ],
)
def test_parse_type_rejects_initializer_keys(key):
    with pytest.raises(ValueError):
        parse_type(key, INITIALIZER)


@pytest.mark.parametrize(
    "key",
    [
        "optimizer.adam",  # missing family
        "optimizer.heuristic.particle_swarm",  # unknown family
        "regularizer.l2",  # other root
    ],
)
def test_parse_type_rejects_optimizer_keys(key):
    with pytest.raises(ValueError):
        parse_type(key, OPTIMIZER)


@pytest.mark.parametrize(
    "key",
    ["module.layr.linear_test", "layer.linear_test", "initializer.linear_test", "module", "module.layer"],
)
def test_module_rejects_invalid_type(key):
    with pytest.raises(ValueError):
        class Invalid(Module, type=key):
            def function(self, x: np.ndarray) -> np.ndarray:
                return x

            def gradients(self, dy: np.ndarray) -> np.ndarray:
                return dy

    assert key not in Module._registry

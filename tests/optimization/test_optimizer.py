import numpy as np
import pytest

from blazey.model.modules.layer import Linear
from blazey.optimization import GradientOptimizer, Optimizer, StochasticGradientDescent


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def modules():
    return {"linear.0": Linear(3, 2), "linear.1": Linear(2, 1, use_bias=False)}


class Plain(Optimizer):
    """Concrete optimizer with no update rule, to test the root alone."""


# ---------------------------------------------------------------------- identity


def test_registration():
    assert Optimizer.from_type("optimizer.gradient.stochastic_gradient_descent") is StochasticGradientDescent
    optimizer = StochasticGradientDescent({})
    assert isinstance(optimizer, GradientOptimizer)
    assert optimizer.type == "optimizer.gradient.stochastic_gradient_descent"
    assert optimizer.root == "optimizer"
    assert optimizer.family == "gradient"


def test_from_type_unknown():
    with pytest.raises(KeyError):
        Optimizer.from_type("optimizer.gradient.unknown")


@pytest.mark.parametrize(
    "key",
    [
        "optimizer.gradient_free.wrong_family",  # GradientOptimizer fixes the family to gradient
        "optimizer.wrong_family",  # missing family
        "regularizer.wrong_root",  # other root
        "optimizer.gradient.stochastic_gradient_descent",  # already registered
    ],
)
def test_rejects_invalid_type(key):
    registry = dict(Optimizer._registry)
    with pytest.raises(ValueError):
        class Invalid(GradientOptimizer, type=key):
            def update(self, param, state):
                pass

    assert Optimizer._registry == registry


# ---------------------------------------------------------------------- params


def test_params_are_collected_by_reference(modules):
    optimizer = Plain(modules)
    assert [p["key"] for p in optimizer.params] == ["linear.0.w", "linear.0.b", "linear.1.w"]
    assert [p["regularized"] for p in optimizer.params] == [True, False, True]

    for p in optimizer.params:
        module_key, name = p["key"].rsplit(".", 1)
        assert p["param"] is modules[module_key].params[name]
        assert p["grad"] is modules[module_key].grads[name]


# ---------------------------------------------------------------------- state


def test_get_state_is_a_deep_copy(modules):
    optimizer = Plain(modules)
    optimizer.steps = 3
    optimizer.state = {"a": {"buffer": np.ones(2)}, "scalar": 1.5}

    state = optimizer.get_state()
    optimizer.state["a"]["buffer"] += 1

    assert state["steps"] == 3
    assert state["state"]["scalar"] == 1.5
    np.testing.assert_array_equal(state["state"]["a"]["buffer"], np.ones(2))


def test_load_state_is_a_deep_copy(modules):
    state = {"steps": 5, "state": {"a": {"buffer": np.ones(2)}}}
    optimizer = Plain(modules)
    optimizer.load_state(state)
    optimizer.state["a"]["buffer"] += 1

    assert optimizer.steps == 5
    np.testing.assert_array_equal(state["state"]["a"]["buffer"], np.ones(2))
    np.testing.assert_array_equal(optimizer.state["a"]["buffer"], 2 * np.ones(2))

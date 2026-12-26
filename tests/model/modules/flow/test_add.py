import json

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.flow import Add, Flow, Input
from blazey.model.modules.module import Module
from tests.gradcheck import check_input_gradients


@pytest.fixture
def xs():
    rng = np.random.default_rng(0)
    return [rng.normal(size=(4, 5)).astype(DTYPE) for _ in range(3)]


def forward_backward(m: Add, xs: list[np.ndarray], dy: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    m.train()
    y = m.forward(*xs)
    return y, m.gradients(dy)


# ---------------------------------------------------------------------- identity and config


def test_registration():
    assert Module.from_type("module.flow.add") is Add
    m = Add()
    assert isinstance(m, Flow) and m.family == "flow"
    assert m._n_inputs is None and m._min_inputs == 2
    assert m.get_config() == {"weights": None}


def test_weights_are_python_floats():
    m = Add(np.array([1, -1]))
    assert m.weights == (1.0, -1.0) and all(type(w) is float for w in m.weights)


@pytest.mark.parametrize("weights", [None, [1.0, -1.0], [0.25, 0.25, 0.5]])
def test_config_survives_json(weights):
    m = Add(weights)
    rebuilt = Module.get(json.loads(json.dumps(m.to_config())))
    assert rebuilt.weights == m.weights and rebuilt.get_config() == {"weights": weights}


@pytest.mark.parametrize("weights", [[], [1.0, "2"], [True, 1.0], [None]])
def test_rejects_invalid_weights(weights):
    with pytest.raises(TypeError, match="non-empty sequence of numbers"):
        Add(weights)


def test_weights_must_match_the_inputs(xs):
    with pytest.raises(ValueError, match=r"bad#\d+ has 2 weights for 3 inputs"):
        Add([1.0, 1.0], name="bad").forward(*xs)


# ---------------------------------------------------------------------- forward


@pytest.mark.parametrize(
    "weights, reference",
    [
        (None, lambda a, b, c: a + b + c),
        ([1.0, -1.0, -1.0], lambda a, b, c: a - b - c),
        ([1 / 3, 1 / 3, 1 / 3], lambda a, b, c: (a + b + c) / 3),
        ([2.0, -0.5, 0.0], lambda a, b, c: 2 * a - 0.5 * b),
        ([-1.0, 1.0, 1.0], lambda a, b, c: -a + b + c),
    ],
)
def test_forward(xs, weights, reference):
    y = Add(weights).forward(*xs)
    np.testing.assert_allclose(y, reference(*xs), rtol=1e-6, atol=1e-6)


def test_forward_two_inputs(xs):
    np.testing.assert_array_equal(Add().forward(xs[0], xs[1]), xs[0] + xs[1])


def test_forward_returns_a_new_array_and_keeps_the_inputs(xs):
    before = [x.copy() for x in xs]
    y = Add([1.0, -1.0, 0.5]).forward(*xs)
    assert not any(np.shares_memory(y, x) for x in xs)
    for x, b in zip(xs, before):
        np.testing.assert_array_equal(x, b)


@pytest.mark.parametrize("weights", [None, [0.5, -2.0, 1.0]])
def test_weights_dont_upcast_float32(xs, weights):
    m = Add(weights)
    y, dx = forward_backward(m, xs, np.ones((4, 5), dtype=DTYPE))
    assert y.dtype == DTYPE and all(d.dtype == DTYPE for d in dx)


# ---------------------------------------------------------------------- backward


def test_sum_shares_dy(xs):
    dy = np.ones((4, 5), dtype=DTYPE)
    _, dx = forward_backward(Add(), xs, dy)
    assert all(d is dy for d in dx)  # no allocation


def test_one_array_per_distinct_weight(xs):
    dy = np.full((4, 5), 2.0, dtype=DTYPE)
    _, dx = forward_backward(Add([1.0, -1.0, -1.0]), xs, dy)
    assert dx[0] is dy and dx[1] is dx[2]  # the two -1 inputs share one -dy
    np.testing.assert_array_equal(dx[1], -dy)

    _, dx = forward_backward(Add([1 / 3, 1 / 3, 1 / 3]), xs, dy)
    assert dx[0] is dx[1] is dx[2]


@pytest.mark.parametrize("weights", [None, [1.0, -1.0, -1.0], [2.0, -0.5, 0.3]])
def test_gradient_check(weights):
    rng = np.random.default_rng(1)
    errors = check_input_gradients(Add(weights), [rng.normal(size=(3, 4)) for _ in range(3)])
    assert max(errors) < 1e-6


def test_gradients_dont_modify_dy(xs):
    dy = np.random.default_rng(2).normal(size=(4, 5))
    before = dy.copy()
    forward_backward(Add([2.0, -1.0, 1.0]), xs, dy)
    np.testing.assert_array_equal(dy, before)


@pytest.mark.parametrize("weights, expected", [(None, 2.0), ([1.0, -1.0], 0.0), ([0.5, 0.25], 0.75)])
def test_same_input_twice_accumulates(weights, expected):
    x, m = Input(), Add(weights)
    x.link(m)
    x.link(m)
    for module in (x, m):
        module.train()
    a = np.ones((2, 3), dtype=DTYPE)
    m.forward(x.forward(a), x.forward(a))
    m.accumulate(np.ones((2, 3), dtype=DTYPE))
    m.backward()
    np.testing.assert_allclose(x.dy, expected)

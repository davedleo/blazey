import json

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.activation import Reciprocal
from blazey.model.modules.flow import Flow, Input, Multiply
from blazey.model.modules.module import Module
from tests.gradcheck import check_input_gradients


def inputs(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(3, 4)) for _ in range(n)]


def gradients(xs: list[np.ndarray], dy: np.ndarray) -> tuple[np.ndarray, ...]:
    m = Multiply()
    m.train()
    m.forward(*xs)
    return m.gradients(dy)


# ---------------------------------------------------------------------- identity and config


def test_registration():
    assert Module.from_type("module.flow.multiply") is Multiply
    m = Multiply()
    assert isinstance(m, Flow) and m.family == "flow"
    assert m._n_inputs is None and m._min_inputs == 2
    assert Module.get(json.loads(json.dumps(m.to_config()))).get_config() == dict()


# ---------------------------------------------------------------------- forward


@pytest.mark.parametrize("n", [2, 3, 5])
def test_forward_is_the_product(n):
    xs = inputs(n)
    np.testing.assert_allclose(Multiply().forward(*xs), np.prod(xs, axis=0), rtol=1e-12)


def test_forward_returns_a_new_array_and_keeps_the_inputs():
    xs = inputs(3)
    before = [x.copy() for x in xs]
    y = Multiply().forward(*xs)
    assert not any(np.shares_memory(y, x) for x in xs)
    for x, b in zip(xs, before):
        np.testing.assert_array_equal(x, b)


def test_keeps_float32():
    xs = [x.astype(DTYPE) for x in inputs(3)]
    m = Multiply()
    m.train()
    y = m.forward(*xs)
    assert y.dtype == DTYPE and all(d.dtype == DTYPE for d in m.gradients(np.ones_like(y)))


def test_divide_is_reciprocal_then_multiply():
    a, b = inputs(2)
    b = np.abs(b) + 0.5
    np.testing.assert_allclose(Multiply().forward(a, Reciprocal(eps=0).forward(b)), a / b, rtol=1e-12)


# ---------------------------------------------------------------------- backward


def test_two_inputs_swap():
    a, b = inputs(2)
    dy = inputs(1, seed=1)[0]
    da, db = gradients([a, b], dy)
    np.testing.assert_array_equal(da, dy * b)
    np.testing.assert_array_equal(db, dy * a)


@pytest.mark.parametrize("n", [3, 4, 6])
def test_prefix_suffix_matches_the_naive_formula(n):
    # input i receives dy * product of all the others
    xs = inputs(n)
    dy = inputs(1, seed=1)[0]
    dx = gradients(xs, dy)
    for i in range(n):
        others = np.prod([x for j, x in enumerate(xs) if j != i], axis=0)
        np.testing.assert_allclose(dx[i], dy * others, rtol=1e-10)


def test_zeros_are_fine():
    # No division: a zero input still gives the exact gradient (the others' product), no nan
    xs = inputs(3)
    xs[1][0, :] = 0.0
    dy = np.ones((3, 4))
    dx = gradients(xs, dy)
    assert all(np.all(np.isfinite(d)) for d in dx)
    np.testing.assert_allclose(dx[1], xs[0] * xs[2], rtol=1e-12)
    np.testing.assert_array_equal(dx[0][0], 0.0)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_gradient_check(n):
    errors = check_input_gradients(Multiply(), inputs(n, seed=2))
    assert max(errors) < 1e-6


def test_gradients_dont_modify_dy():
    dy = inputs(1, seed=3)[0]
    before = dy.copy()
    gradients(inputs(3), dy)
    np.testing.assert_array_equal(dy, before)


def test_same_input_twice_is_a_square():
    x, m = Input(), Multiply()
    x.link(m)
    x.link(m)
    for module in (x, m):
        module.train()
    a = np.full((2, 3), 3.0, dtype=DTYPE)
    m.forward(x.forward(a), x.forward(a))
    m.accumulate(np.ones((2, 3), dtype=DTYPE))
    m.backward()
    np.testing.assert_allclose(x.dy, 6.0)  # d(x^2)/dx = 2x

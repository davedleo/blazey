import json

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.flow import Concatenate, Flow
from blazey.model.modules.module import Module
from tests.gradcheck import numerical_gradient


@pytest.fixture
def inputs():
    rng = np.random.default_rng(0)
    return rng.normal(size=(4, 3)).astype(DTYPE), rng.normal(size=(4, 5)).astype(DTYPE), rng.normal(size=(4, 1)).astype(DTYPE)


# ---------------------------------------------------------------------- identity and config


def test_registration():
    assert Module.from_type("module.flow.concatenate") is Concatenate
    m = Concatenate()
    assert isinstance(m, Flow) and m.family == "flow"
    assert m._n_inputs is None
    assert m.get_config() == {"axis": -1}


def test_config_survives_json():
    m = Concatenate(axis=2)
    rebuilt = Module.get(json.loads(json.dumps(m.to_config())))
    assert rebuilt.get_config() == m.get_config()


@pytest.mark.parametrize("axis", [1.0, "1", True])
def test_rejects_non_int_axis(axis):
    with pytest.raises(TypeError, match="must be an int"):
        Concatenate(axis)


def test_rejects_batch_axis():
    with pytest.raises(ValueError, match="batch axis"):
        Concatenate(0)


def test_rejects_negative_axis_resolving_to_batch(inputs):
    with pytest.raises(ValueError, match="batch axis"):
        Concatenate(-2).forward(*inputs)  # 2-d inputs: -2 is axis 0


def test_rejects_axis_out_of_range(inputs):
    with pytest.raises(ValueError, match="out of range"):
        Concatenate(3).forward(*inputs)


# ---------------------------------------------------------------------- forward


def test_forward_joins_along_axis(inputs):
    y = Concatenate().forward(*inputs)
    assert y.shape == (4, 9) and y.dtype == DTYPE
    np.testing.assert_array_equal(y, np.concatenate(inputs, axis=1))


def test_forward_inner_axis():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 1, 4))
    assert Concatenate(axis=1).forward(a, b).shape == (2, 4, 4)
    assert Concatenate(axis=-2).forward(a, b).shape == (2, 4, 4)


def test_stack_is_reshape_then_concatenate():
    from blazey.model.modules.flow import Reshape
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    up = Reshape((3, 1))
    y = Concatenate(axis=-1).forward(up.forward(a), up.forward(b))
    np.testing.assert_array_equal(y, np.stack([a, b], axis=-1))


def test_mismatched_shapes_name_the_module():
    a, b = np.zeros((4, 3, 2)), np.zeros((4, 3, 5))
    with pytest.raises(ValueError, match=r"bad.*\(4, 3, 2\), \(4, 3, 5\)"):
        Concatenate(axis=1, name="bad").forward(a, b)


# ---------------------------------------------------------------------- backward


def test_gradients_are_views_of_dy(inputs):
    m = Concatenate()
    m.train()
    dy = np.arange(36, dtype=DTYPE).reshape(4, 9)
    m.forward(*inputs)
    dx = m.gradients(dy)
    assert [d.shape for d in dx] == [(4, 3), (4, 5), (4, 1)]
    assert all(np.shares_memory(d, dy) for d in dx)
    np.testing.assert_array_equal(np.concatenate(dx, axis=1), dy)


@pytest.mark.parametrize("axis, shapes", [(-1, [(3, 2), (3, 4)]), (1, [(2, 1, 3), (2, 2, 3), (2, 3, 3)])])
def test_gradient_check(axis, shapes):
    rng = np.random.default_rng(3)
    xs = [rng.normal(size=s) for s in shapes]
    m = Concatenate(axis)
    m.train()
    r = rng.normal(size=m.forward(*xs).shape)
    analytic = m.gradients(r)
    for x, a in zip(xs, analytic):
        numeric = numerical_gradient(lambda: float(np.sum(m.function(*xs) * r)), x)
        assert np.abs(a - numeric).max() < 1e-6


def test_same_input_twice_accumulates():
    from blazey.model.modules.flow import Input
    x, m = Input(), Concatenate()
    x.link(m)
    x.link(m)
    for module in (x, m):
        module.train()
    a = np.ones((2, 3), dtype=DTYPE)
    m.forward(x.forward(a), x.forward(a))
    m.accumulate(np.arange(12, dtype=DTYPE).reshape(2, 6))
    m.backward()
    np.testing.assert_array_equal(x.dy, np.arange(12).reshape(2, 6)[:, :3] + np.arange(12).reshape(2, 6)[:, 3:])

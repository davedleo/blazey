import json

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.flow import Flow, Input, Reshape, Slice
from blazey.model.modules.module import Module
from tests.gradcheck import check_gradients


@pytest.fixture
def x():
    return np.random.default_rng(0).normal(size=(4, 6, 5)).astype(DTYPE)


# ---------------------------------------------------------------------- identity and config


def test_registration():
    assert Module.from_type("module.flow.slice") is Slice
    m = Slice(1, 3)
    assert isinstance(m, Flow) and m.family == "flow"
    assert m._n_inputs == 1
    assert m.get_config() == {"start": 1, "stop": 3, "axis": -1}


def test_config_survives_json():
    m = Slice(2, 4, axis=1)
    rebuilt = Module.get(json.loads(json.dumps(m.to_config())))
    assert rebuilt.get_config() == m.get_config() and rebuilt.selection == m.selection


@pytest.mark.parametrize(
    "axis, selection",
    [
        (1, (slice(None), slice(2, 4))),
        (2, (slice(None), slice(None), slice(2, 4))),
        (-1, (Ellipsis, slice(2, 4))),
        (-2, (Ellipsis, slice(2, 4), slice(None))),
    ],
)
def test_selection_is_built_once(axis, selection):
    assert Slice(2, 4, axis).selection == selection


@pytest.mark.parametrize("args", [(1.0, 3), (1, "3"), (1, 3, True)])
def test_rejects_non_ints(args):
    with pytest.raises(TypeError, match="must be ints"):
        Slice(*args)


@pytest.mark.parametrize("start, stop", [(3, 3), (4, 2), (-1, 2)])
def test_rejects_empty_or_negative_ranges(start, stop):
    with pytest.raises(ValueError, match="0 <= start < stop"):
        Slice(start, stop)


def test_rejects_batch_axis(x):
    with pytest.raises(ValueError, match="batch axis"):
        Slice(0, 2, axis=0)
    with pytest.raises(ValueError, match="batch axis"):
        Slice(0, 2, axis=-3).forward(x)  # 3-d input: -3 is axis 0


def test_takes_one_input():
    m = Slice(0, 1)
    Input().link(m)
    with pytest.raises(ValueError, match="takes 1 input"):
        Input().link(m)


# ---------------------------------------------------------------------- forward


@pytest.mark.parametrize("axis, expected", [(1, (4, 2, 5)), (2, (4, 6, 2)), (-1, (4, 6, 2)), (-2, (4, 2, 5))])
def test_forward(x, axis, expected):
    y = Slice(1, 3, axis).forward(x)
    assert y.shape == expected
    np.testing.assert_array_equal(y, np.take(x, [1, 2], axis=axis))


def test_forward_is_a_read_only_view(x):
    y = Slice(1, 3, axis=1).forward(x)
    assert np.shares_memory(y, x)
    with pytest.raises(ValueError):
        y[0, 0, 0] = 1.0


def test_stop_beyond_the_axis_raises_instead_of_clamping(x):
    with pytest.raises(ValueError, match=r"bad#\d+ slices \[2:9\] out of an axis of size 6"):
        Slice(2, 9, axis=1, name="bad").forward(x)
    assert Slice(2, 6, axis=1).forward(x).shape == (4, 4, 5)  # up to the end is fine


def test_select_is_slice_then_reshape(x):
    y = Reshape((5,)).forward(Slice(3, 4, axis=1).forward(x))
    np.testing.assert_array_equal(y, x[:, 3])


# ---------------------------------------------------------------------- backward


def test_gradients_scatter_into_zeros(x):
    m = Slice(1, 3, axis=1)
    m.train()
    y = m.forward(x)
    dx = m.gradients(np.ones_like(y))
    assert dx.shape == x.shape and dx.dtype == DTYPE
    assert dx[:, 1:3].sum() == y.size and dx[:, [0, 3, 4, 5]].sum() == 0


@pytest.mark.parametrize("start, stop, axis", [(1, 3, -1), (0, 2, 1), (2, 4, -2)])
def test_gradient_check(start, stop, axis):
    x = np.random.default_rng(1).normal(size=(2, 4, 5))
    assert check_gradients(Slice(start, stop, axis), x)["x"] < 1e-6

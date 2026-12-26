import json

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.flow import Flow, Input, Permute
from blazey.model.modules.module import Module
from tests.gradcheck import check_gradients


@pytest.fixture
def x():
    return np.random.default_rng(0).normal(size=(2, 3, 4, 5)).astype(DTYPE)


# ---------------------------------------------------------------------- identity and config


def test_registration():
    assert Module.from_type("module.flow.permute") is Permute
    m = Permute((0, 2, 1))
    assert isinstance(m, Flow) and m.family == "flow"
    assert m._n_inputs == 1


def test_permutations_are_tuples_and_config_holds_axes_only():
    m = Permute([0, 3, 1, 2])
    assert m.forward_permutation == (0, 3, 1, 2)
    assert m.backward_permutation == (0, 2, 3, 1)
    assert m.get_config() == {"axes": [0, 3, 1, 2]}


def test_config_survives_json():
    m = Permute((0, 2, 3, 1))
    rebuilt = Module.get(json.loads(json.dumps(m.to_config())))
    assert rebuilt.forward_permutation == m.forward_permutation
    assert rebuilt.backward_permutation == m.backward_permutation


@pytest.mark.parametrize("axes", [(0, 1.0), ("0", 1), (0, True)])
def test_rejects_non_int_axes(axes):
    with pytest.raises(TypeError, match="must be ints"):
        Permute(axes)


@pytest.mark.parametrize("axes", [(0, 0, 1), (0, 2), (0, -1, 1), ()])
def test_rejects_non_permutations(axes):
    with pytest.raises(ValueError, match="permutation"):
        Permute(axes)


def test_rejects_moving_the_batch_axis():
    with pytest.raises(ValueError, match="batch axis first"):
        Permute((1, 0, 2))


def test_takes_one_input():
    m = Permute((0, 1))
    Input().link(m)
    with pytest.raises(ValueError, match="takes 1 input"):
        Input().link(m)


# ---------------------------------------------------------------------- forward and backward


def test_forward_is_a_read_only_view(x):
    y = Permute((0, 3, 1, 2)).forward(x)
    assert y.shape == (2, 5, 3, 4)
    np.testing.assert_array_equal(y, np.transpose(x, (0, 3, 1, 2)))
    assert np.shares_memory(y, x)
    with pytest.raises(ValueError):
        y[0, 0, 0, 0] = 1.0


def test_wrong_number_of_axes_names_the_module(x):
    with pytest.raises(ValueError, match=r"bad#\d+ permutes 3 axes, got a 4-d input"):
        Permute((0, 2, 1), name="bad").forward(x)


def test_gradients_undo_the_permutation(x):
    m = Permute((0, 3, 1, 2))
    m.train()
    y = m.forward(x)
    dx = m.gradients(np.ones_like(y) * y)  # dy = y: permuting back must give x
    np.testing.assert_array_equal(dx, x)


@pytest.mark.parametrize("axes", [(0, 2, 1), (0, 3, 1, 2), (0, 2, 3, 1)])
def test_gradient_check(axes):
    x = np.random.default_rng(1).normal(size=(2, 3, 4, 2)[:len(axes)])
    assert check_gradients(Permute(axes), x)["x"] < 1e-6

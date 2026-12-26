import json

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model import Model
from blazey.model.modules.flow import Flow, Input, Output, Reshape
from blazey.model.modules.layer import Linear
from blazey.model.modules.loss import MSE
from blazey.model.modules.module import Module
from tests.gradcheck import check_gradients


@pytest.fixture
def x():
    return np.random.default_rng(0).normal(size=(4, 3, 2, 2)).astype(DTYPE)


# ---------------------------------------------------------------------- identity and config


def test_registration():
    assert Module.from_type("module.flow.reshape") is Reshape
    m = Reshape((2, 6))
    assert isinstance(m, Flow)
    assert (m.type, m.root, m.family) == ("module.flow.reshape", "module", "flow")
    assert m.params == dict() and m.buffers == dict()
    assert m._n_inputs == 1


def test_shape_is_a_tuple_and_config_a_list():
    m = Reshape([2, 6])
    assert m.shape == (2, 6)
    assert m.get_config() == {"shape": [2, 6]}


def test_config_survives_json():
    m = Reshape((-1, 4))
    config = json.loads(json.dumps(m.to_config()))
    rebuilt = Module.get(config)
    assert rebuilt.shape == m.shape and rebuilt.get_config() == m.get_config()


def test_numpy_ints_are_accepted():
    m = Reshape(np.array([2, 6]))
    assert m.shape == (2, 6) and all(type(d) is int for d in m.shape)


@pytest.mark.parametrize("shape", [(2.0, 6), ("2", 6), (True, 6)])
def test_rejects_non_int_entries(shape):
    with pytest.raises(TypeError, match="must be ints"):
        Reshape(shape)


@pytest.mark.parametrize("shape", [(0, 6), (-2, 6), (3, -5)])
def test_rejects_zero_and_negative_entries(shape):
    with pytest.raises(ValueError, match="positive or -1"):
        Reshape(shape)


def test_rejects_two_inferred_entries():
    with pytest.raises(ValueError, match="one -1"):
        Reshape((-1, -1))


# ---------------------------------------------------------------------- forward


@pytest.mark.parametrize(
    "shape, expected",
    [
        ((-1,), (4, 12)),  # flatten
        ((12,), (4, 12)),
        ((3, 4), (4, 3, 4)),  # unflatten the flattened axes
        ((3, -1), (4, 3, 4)),
        ((1, 3, 2, 2), (4, 1, 3, 2, 2)),  # unsqueeze
        ((3, 2, 2, 1), (4, 3, 2, 2, 1)),
    ],
)
def test_forward_shapes(x, shape, expected):
    y = Reshape(shape).forward(x)
    assert y.shape == expected
    np.testing.assert_array_equal(y.ravel(), x.ravel())  # same values, same order


def test_squeeze():
    x = np.zeros((4, 1, 5), dtype=DTYPE)
    assert Reshape((5,)).forward(x).shape == (4, 5)


def test_empty_shape_gives_one_value_per_sample():
    x = np.arange(4, dtype=DTYPE).reshape(4, 1)
    y = Reshape(()).forward(x)
    assert y.shape == (4,)


def test_batch_size_can_change(x):
    m = Reshape((-1,))
    assert m.forward(x).shape == (4, 12)
    assert m.forward(x[:1]).shape == (1, 12)


def test_forward_is_a_read_only_view(x):
    y = Reshape((-1,)).forward(x)
    assert np.shares_memory(y, x)
    with pytest.raises(ValueError):
        y[0, 0] = 1.0
    assert x.flags.writeable


def test_non_contiguous_input_is_copied_correctly(x):
    xt = x.transpose(0, 2, 3, 1)  # strided: reshape must copy
    y = Reshape((-1,)).forward(xt)
    np.testing.assert_array_equal(y, np.ascontiguousarray(xt).reshape(4, -1))


def test_incompatible_shape_names_the_module(x):
    m = Reshape((5, 5), name="bad")
    with pytest.raises(ValueError, match=r"bad.*\(3, 2, 2\).*\(5, 5\)"):
        m.forward(x)


# ---------------------------------------------------------------------- backward


def test_gradients_restore_the_input_shape(x):
    m = Reshape((3, 4))
    m.train()
    y = m.forward(x)
    dy = np.ones_like(y)
    dx = m.gradients(dy)
    assert dx.shape == x.shape and dx.dtype == DTYPE
    assert np.shares_memory(dx, dy)  # a view: no copy


@pytest.mark.parametrize("shape", [(-1,), (2, 6), (1, 12, 1)])
def test_gradient_check(shape):
    x = np.random.default_rng(1).normal(size=(3, 4, 3))
    errors = check_gradients(Reshape(shape), x)
    assert errors["x"] < 1e-6


# ---------------------------------------------------------------------- in a model


def build() -> Model:
    """(N, 2, 3) images flattened for a Linear regressor."""
    x, y = Input(name="x"), Input(name="y")
    h = x.link(Reshape((-1,))).link(Linear(6, 2))
    h.link(Output(name="pred"))
    y.link(mse := MSE())
    h.link(mse)
    return Model([x, y])


def test_trains_in_a_model():
    np.random.seed(0)
    model = build()
    rng = np.random.default_rng(0)
    batch = {"x": rng.normal(size=(8, 2, 3)).astype(DTYPE), "y": rng.normal(size=(8, 2)).astype(DTYPE)}
    model.train()
    model.forward(batch)
    model.backward()
    assert np.any(model.modules["module.layer.linear.0"].grads["w"] != 0)
    assert model.modules["module.flow.input.0"].dy.shape == (8, 2, 3)  # gradient reaches the data in its shape


def test_save_and_load(tmp_path):
    np.random.seed(0)
    model = build()
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    assert restored.modules["module.flow.reshape.0"].shape == (-1,)
    x = np.random.default_rng(0).normal(size=(5, 2, 3)).astype(DTYPE)
    model.eval()
    restored.eval()
    np.testing.assert_array_equal(model.forward({"x": x})["pred"], restored.forward({"x": x})["pred"])


def test_takes_one_input():
    m = Reshape((-1,))
    Input().link(m)
    with pytest.raises(ValueError, match="takes 1 input"):
        Input().link(m)

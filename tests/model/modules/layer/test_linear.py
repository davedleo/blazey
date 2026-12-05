import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.layer import Layer, Linear
from blazey.model.modules.layer.initialization import Constant, XavierNormal
from tests.gradcheck import check_gradients


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ---------------------------------------------------------------------- identity and state


def test_registration():
    assert Module.from_type("module.layer.linear") is Linear
    layer = Linear(3, 2)
    assert isinstance(layer, Layer)
    assert layer.type == "module.layer.linear"
    assert layer.root == "module"
    assert layer.family == "layer"


def test_params(rng):
    layer = Linear(3, 2)
    assert layer.params["w"].shape == (3, 2)
    assert layer.params["b"].shape == (2,)
    assert all(p.dtype == DTYPE for p in layer.params.values())
    assert np.all(layer.params["b"] == 0)
    assert layer.regularized == {"w"}  # weight decay on the weights, never on the bias


def test_no_bias():
    layer = Linear(3, 2, use_bias=False)
    assert set(layer.params) == {"w"}
    assert layer.regularized == {"w"}
    assert "b_init" not in layer.get_config()


def test_initializers_are_used():
    layer = Linear(3, 2, w_init=Constant(0.5), b_init={"type": "initializer.constant", "value": -1.0})
    assert np.all(layer.params["w"] == 0.5)
    assert np.all(layer.params["b"] == -1.0)


# ---------------------------------------------------------------------- forward


@pytest.mark.parametrize("shape", [(4, 3), (2, 5, 3)])
def test_forward(rng, shape):
    layer = Linear(3, 2)
    x = rng.normal(size=shape)
    y = layer.forward(x)
    assert y.shape == shape[:-1] + (2,)
    assert np.allclose(y, x @ layer.params["w"] + layer.params["b"])


def test_forward_wrong_size_raises(rng):
    with pytest.raises(ValueError):
        Linear(3, 2).forward(rng.normal(size=(4, 5)))


# ---------------------------------------------------------------------- backward


@pytest.mark.parametrize(
    "layer, shape",
    [
        (Linear(5, 4), (3, 5)),
        (Linear(5, 4), (2, 3, 5)),
        (Linear(5, 4, use_bias=False), (3, 5)),
    ],
    ids=["2d", "3d", "no_bias"],
)
def test_gradients(rng, layer, shape):
    errors = check_gradients(layer, rng.normal(size=shape))
    assert max(errors.values()) < 1e-6, errors


def test_gradients_accumulate_in_place(rng):
    layer = Linear(3, 2)
    layer.train()
    x = rng.normal(size=(4, 3))
    dy = rng.normal(size=(4, 2))
    refs = {k: g for k, g in layer.grads.items()}

    layer.forward(x)
    layer.gradients(dy)
    once = {k: g.copy() for k, g in layer.grads.items()}
    layer.gradients(dy)

    for k in refs:
        assert layer.grads[k] is refs[k]  # the optimizer keeps these references
        assert np.allclose(layer.grads[k], 2 * once[k])


# ---------------------------------------------------------------------- config


@pytest.mark.parametrize("use_bias", [True, False])
def test_config_round_trip(use_bias):
    layer = Linear(3, 2, use_bias=use_bias, w_init=XavierNormal(0.5))
    config = layer.get_config()
    assert config["w_init"] == {"type": "initializer.xavier_normal", "gain": 0.5}
    assert Linear(**config).get_config() == config

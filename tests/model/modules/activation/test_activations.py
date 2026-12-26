import warnings

import numpy as np
import pytest

from blazey.model.modules.module import Module
from blazey.model.modules.activation import Activation, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh
from tests.gradcheck import check_gradients


# Fresh instances per test: check_gradients and train() mutate the module
FACTORIES = {
    "relu": lambda: ReLU(),
    "leaky_relu": lambda: LeakyReLU(0.1),
    "sigmoid": lambda: Sigmoid(),
    "tanh": lambda: Tanh(),
    "softmax": lambda: Softmax(),
    "softmax_axis_0": lambda: Softmax(axis=0),
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# Straightforward reference implementations, compared against the optimized ones
REFERENCES = {
    "relu": lambda x: np.where(x > 0, x, 0.0),
    "leaky_relu": lambda x: np.where(x > 0, x, 0.1 * x),
    "sigmoid": _sigmoid,
    "tanh": np.tanh,
    "softmax": lambda x: _softmax(x, -1),
    "softmax_axis_0": lambda x: _softmax(x, 0),
}


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(params=list(FACTORIES))
def key(request):
    return request.param


# ---------------------------------------------------------------------- identity


@pytest.mark.parametrize(
    "cls, type",
    [
        (ReLU, "module.activation.relu"),
        (LeakyReLU, "module.activation.leaky_relu"),
        (Sigmoid, "module.activation.sigmoid"),
        (Tanh, "module.activation.tanh"),
        (Softmax, "module.activation.softmax"),
    ],
)
def test_registration(cls, type):
    assert Module.from_type(type) is cls
    act = cls()
    assert isinstance(act, Activation)
    assert (act.type, act.root, act.family) == (type, "module", "activation")
    assert act.params == dict() and act.buffers == dict()


def test_base_is_not_registered():
    assert Activation._family == "activation"
    assert Activation not in Module._registry.values()


# ---------------------------------------------------------------------- forward


@pytest.mark.parametrize("shape", [(7,), (4, 5), (2, 3, 4)])
def test_forward_matches_reference(rng, key, shape):
    x = rng.normal(scale=3.0, size=shape)
    y = FACTORIES[key]().forward(x)
    assert y.shape == x.shape
    assert np.allclose(y, REFERENCES[key](x))


def test_forward_does_not_modify_input(rng, key):
    act = FACTORIES[key]()
    act.train()
    x = rng.normal(size=(4, 5))
    before = x.copy()
    act.forward(x)
    assert np.array_equal(x, before)


def test_forward_keeps_float32(rng, key):
    x = rng.normal(size=(4, 5)).astype(np.float32)
    assert FACTORIES[key]().forward(x).dtype == np.float32


def test_extreme_inputs_are_stable(key):
    x = np.array([[-1000.0, -50.0, 0.0, 50.0, 1000.0]] * 2, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # overflow and invalid value warnings fail the test
        y = FACTORIES[key]().forward(x)
    assert np.all(np.isfinite(y))


def test_sigmoid_saturates_exactly():
    y = Sigmoid().forward(np.array([-1000.0, 0.0, 1000.0]))
    assert np.array_equal(y, [0.0, 0.5, 1.0])


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_softmax_is_a_distribution(rng, axis):
    y = Softmax(axis=axis).forward(rng.normal(scale=5.0, size=(3, 4, 5)))
    assert np.all(y >= 0)
    assert np.allclose(y.sum(axis=axis), 1.0)


def test_softmax_is_shift_invariant(rng):
    x = rng.normal(size=(3, 4))
    assert np.allclose(Softmax().forward(x), Softmax().forward(x + 100.0))


def test_leaky_relu_limits(rng):
    x = rng.normal(size=(4, 5))
    assert np.array_equal(LeakyReLU(0.0).forward(x), ReLU().forward(x))
    assert np.array_equal(LeakyReLU(1.0).forward(x), x)


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_leaky_relu_invalid_alpha_raises(alpha):
    with pytest.raises(ValueError):
        LeakyReLU(alpha)


# ---------------------------------------------------------------------- backward


@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 4)])
def test_gradients(rng, key, shape):
    errors = check_gradients(FACTORIES[key](), rng.normal(size=shape))
    assert errors["x"] < 1e-6, errors


def test_gradients_keep_float32(rng, key):
    act = FACTORIES[key]()
    act.train()
    x = rng.normal(size=(4, 5)).astype(np.float32)
    act.forward(x)
    assert act.gradients(np.ones_like(x)).dtype == np.float32


def test_gradients_dont_modify_dy(rng, key):
    # Add and Concatenate hand the same dy to several modules: no module may write into it
    act = FACTORIES[key]()
    act.train()
    y = act.forward(rng.normal(size=(4, 5)))
    dy = rng.normal(size=y.shape)
    before = dy.copy()
    act.gradients(dy)
    np.testing.assert_array_equal(dy, before)


@pytest.mark.parametrize("act, expected", [(ReLU(), 0.0), (LeakyReLU(0.1), 0.1)])
def test_derivative_at_zero_is_negative_side(act, expected):
    act.train()
    act.forward(np.zeros(3))
    assert np.allclose(act.gradients(np.ones(3)), expected)


def test_softmax_gradient_sums_to_zero(rng):
    # The outputs sum to 1, so any change of x leaves the sum unchanged: dx sums to 0 along axis
    act = Softmax()
    act.train()
    act.forward(rng.normal(size=(4, 5)))
    dx = act.gradients(rng.normal(size=(4, 5)))
    assert np.allclose(dx.sum(axis=-1), 0.0)


# ---------------------------------------------------------------------- config


def test_config_round_trip(key):
    act = FACTORIES[key]()
    config = act.get_config()
    rebuilt = Module.from_type(act.type)(**config)
    assert rebuilt.get_config() == config


def test_configs():
    assert ReLU().get_config() == dict()
    assert LeakyReLU(0.2).get_config() == {"alpha": 0.2}
    assert Softmax(axis=0).get_config() == {"axis": 0}

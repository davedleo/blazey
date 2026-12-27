import math
import warnings

import numpy as np
import pytest

from blazey.model.modules.module import Module
from blazey.model.modules.activation import (
    ELU, GELU, SELU, Activation, Clip, Hardsigmoid, Hardswish, LeakyReLU, LogSigmoid, LogSoftmax, Mish, PReLU,
    ReLU, ReLU6, Sigmoid, SiLU, Softmax, Softplus, Tanh,
)
from tests.gradcheck import check_gradients


# Fresh instances per test: check_gradients and train() mutate the module
FACTORIES = {
    "relu": lambda: ReLU(),
    "leaky_relu": lambda: LeakyReLU(0.1),
    "sigmoid": lambda: Sigmoid(),
    "tanh": lambda: Tanh(),
    "softmax": lambda: Softmax(),
    "softmax_axis_0": lambda: Softmax(axis=0),
    "prelu": lambda: PReLU(),
    "elu": lambda: ELU(),
    "elu_scaled": lambda: ELU(alpha=0.5, scale=2.0),
    "selu": lambda: SELU(),
    "gelu": lambda: GELU(),
    "gelu_tanh": lambda: GELU(approximate=True),
    "silu": lambda: SiLU(),
    "swish": lambda: SiLU(beta=2.0),
    "mish": lambda: Mish(),
    "softplus": lambda: Softplus(),
    "softplus_beta": lambda: Softplus(beta=3.0),
    "clip": lambda: Clip(),
    "relu6": lambda: ReLU6(),
    "hardsigmoid": lambda: Hardsigmoid(),
    "hardswish": lambda: Hardswish(),
    "log_sigmoid": lambda: LogSigmoid(),
    "log_softmax": lambda: LogSoftmax(),
    "log_softmax_axis_0": lambda: LogSoftmax(axis=0),
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


_erf = np.vectorize(math.erf)


def _elu(x, alpha, scale):
    return scale * np.where(x > 0, x, alpha * (np.exp(np.minimum(x, 0)) - 1))


def _softplus(x, beta):
    return np.log1p(np.exp(-np.abs(beta * x))) / beta + np.maximum(x, 0)


# Straightforward reference implementations, compared against the optimized ones
REFERENCES = {
    "relu": lambda x: np.where(x > 0, x, 0.0),
    "leaky_relu": lambda x: np.where(x > 0, x, 0.1 * x),
    "sigmoid": _sigmoid,
    "tanh": np.tanh,
    "softmax": lambda x: _softmax(x, -1),
    "softmax_axis_0": lambda x: _softmax(x, 0),
    "prelu": lambda x: np.where(x > 0, x, 0.25 * x),
    "elu": lambda x: _elu(x, 1.0, 1.0),
    "elu_scaled": lambda x: _elu(x, 0.5, 2.0),
    "selu": lambda x: _elu(x, 1.6732632423543772, 1.0507009873554805),
    "gelu": lambda x: 0.5 * x * (1 + _erf(x / math.sqrt(2))),
    "gelu_tanh": lambda x: 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3))),
    "silu": lambda x: x * _sigmoid(x),
    "swish": lambda x: x * _sigmoid(2.0 * x),
    "mish": lambda x: x * np.tanh(_softplus(x, 1.0)),
    "softplus": lambda x: _softplus(x, 1.0),
    "softplus_beta": lambda x: _softplus(x, 3.0),
    "clip": lambda x: np.minimum(np.maximum(x, -1.0), 1.0),
    "relu6": lambda x: np.minimum(np.maximum(x, 0.0), 6.0),
    "hardsigmoid": lambda x: np.minimum(np.maximum(x + 3, 0), 6) / 6,
    "hardswish": lambda x: x * np.minimum(np.maximum(x + 3, 0), 6) / 6,
    "log_sigmoid": lambda x: np.log(_sigmoid(x)),
    "log_softmax": lambda x: np.log(_softmax(x, -1)),
    "log_softmax_axis_0": lambda x: np.log(_softmax(x, 0)),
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
        (PReLU, "module.activation.prelu"),
        (ELU, "module.activation.elu"),
        (SELU, "module.activation.selu"),
        (GELU, "module.activation.gelu"),
        (SiLU, "module.activation.silu"),
        (Mish, "module.activation.mish"),
        (Softplus, "module.activation.softplus"),
        (Clip, "module.activation.clip"),
        (ReLU6, "module.activation.relu6"),
        (Hardsigmoid, "module.activation.hardsigmoid"),
        (Hardswish, "module.activation.hardswish"),
        (LogSigmoid, "module.activation.log_sigmoid"),
        (LogSoftmax, "module.activation.log_softmax"),
    ],
)
def test_registration(cls, type):
    assert Module.from_type(type) is cls
    act = cls()
    assert isinstance(act, Activation)
    assert (act.type, act.root, act.family) == (type, "module", "activation")
    assert act.buffers == dict()
    assert act.params == dict() or cls is PReLU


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


def test_new_configs():
    assert ELU(0.5, 2.0).get_config() == {"alpha": 0.5, "scale": 2.0}
    assert SELU().get_config() == dict()
    assert GELU(approximate=True).get_config() == {"approximate": True}
    assert SiLU(2.0).get_config() == {"beta": 2.0}
    assert Softplus(3.0).get_config() == {"beta": 3.0}
    assert Clip(0, 2).get_config() == {"low": 0.0, "high": 2.0}
    assert ReLU6().get_config() == dict()
    assert LogSoftmax(axis=0).get_config() == {"axis": 0}
    assert PReLU(4, 0.1).get_config() == {"num_parameters": 4, "init": 0.1}


# ---------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ELU(alpha=-0.1),
        lambda: ELU(scale=0.0),
        lambda: SiLU(beta=0.0),
        lambda: Softplus(beta=-1.0),
        lambda: Clip(1.0, 1.0),
        lambda: Clip(2.0, -2.0),
        lambda: PReLU(0),
        lambda: PReLU(2.5),
        lambda: PReLU(True),
    ],
)
def test_invalid_arguments_raise(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize("factory", [lambda: GELU(approximate=1), lambda: PReLU(init="0.25")])
def test_invalid_argument_types_raise(factory):
    with pytest.raises(TypeError):
        factory()


# ---------------------------------------------------------------------- named special cases


def test_selu_is_elu_with_fixed_constants(rng):
    x = rng.normal(scale=3.0, size=(4, 5))
    np.testing.assert_array_equal(SELU().forward(x), ELU(1.6732632423543772, 1.0507009873554805).forward(x))
    assert isinstance(SELU(), ELU)


def test_relu6_is_clip_0_6(rng):
    x = rng.normal(scale=5.0, size=(4, 5))
    np.testing.assert_array_equal(ReLU6().forward(x), Clip(0, 6).forward(x))
    assert isinstance(ReLU6(), Clip)


def test_silu_beta_1_is_x_times_sigmoid(rng):
    x = rng.normal(size=(4, 5))
    np.testing.assert_allclose(SiLU().forward(x), x * Sigmoid().forward(x), rtol=1e-12)


# ---------------------------------------------------------------------- accuracy and stability


def test_gelu_is_accurate_in_the_left_tail():
    # Phi(x) is tiny for x << 0: the erfc fit keeps the relative error small there
    x = np.array([-8.0, -6.0, -4.0, -2.0])
    expected = 0.5 * x * np.array([math.erfc(-v / math.sqrt(2)) for v in x])
    np.testing.assert_allclose(GELU().forward(x), expected, rtol=2e-7)


def test_gelu_forms_agree_closely(rng):
    x = rng.normal(scale=2.0, size=(100,))
    assert np.abs(GELU().forward(x) - GELU(approximate=True).forward(x)).max() < 1e-3


def test_log_softmax_stays_finite_where_log_of_softmax_underflows():
    x = np.array([[0.0, 1000.0]])
    with np.errstate(divide="ignore"):
        assert np.isneginf(np.log(Softmax().forward(x))[0, 0])
    np.testing.assert_allclose(LogSoftmax().forward(x), [[-1000.0, 0.0]])


def test_log_sigmoid_stays_finite_where_log_of_sigmoid_underflows():
    x = np.array([-1000.0, 0.0, 1000.0])
    np.testing.assert_allclose(LogSigmoid().forward(x), [-1000.0, math.log(0.5), 0.0])


def test_log_softmax_exponentiates_to_a_distribution(rng):
    y = LogSoftmax().forward(rng.normal(scale=5.0, size=(3, 4)))
    np.testing.assert_allclose(np.exp(y).sum(axis=-1), 1.0)


@pytest.mark.parametrize("x, expected", [(-4.0, 0.0), (-2.0, -1 / 6), (0.0, 0.5), (2.0, 7 / 6), (4.0, 1.0)])
def test_hardswish_derivative_is_piecewise(x, expected):
    act = Hardswish()
    act.train()
    act.forward(np.array([x]))
    assert act.gradients(np.ones(1))[0] == pytest.approx(expected)


# ---------------------------------------------------------------------- PReLU


@pytest.mark.parametrize("num_parameters, shape", [(1, (4, 5)), (5, (4, 5)), (3, (2, 4, 3))])
def test_prelu_gradient_check_includes_alpha(rng, num_parameters, shape):
    act = PReLU(num_parameters)
    act.params["alpha"][...] = rng.uniform(0.05, 0.5, size=num_parameters)
    errors = check_gradients(act, rng.normal(size=shape))
    assert errors["x"] < 1e-6 and errors["alpha"] < 1e-6, errors


def test_prelu_per_feature_slopes(rng):
    act = PReLU(3)
    act.params["alpha"][...] = [0.1, 0.2, 0.3]
    x = -np.ones((2, 3))
    np.testing.assert_allclose(act.forward(x), -np.array([[0.1, 0.2, 0.3]] * 2))


def test_prelu_alpha_is_a_float32_parameter_not_regularized():
    act = PReLU(4, init=0.1)
    assert act.params["alpha"].dtype == np.float32 and act.params["alpha"].shape == (4,)
    np.testing.assert_allclose(act.params["alpha"], 0.1)
    assert "alpha" not in act.regularized


def test_prelu_feature_mismatch_names_the_module():
    with pytest.raises(ValueError, match=r"bad#\d+ has 3 slopes, got 5 features"):
        PReLU(3, name="bad").forward(np.zeros((2, 5)))


def test_prelu_alpha_trains():
    from blazey.optimization import StochasticGradientDescent
    act = PReLU()
    optimizer = StochasticGradientDescent({"prelu": act}, lr=0.1)
    act.train()
    y = act.forward(-np.ones((4, 2), dtype=np.float32))
    act.gradients(np.ones_like(y))  # d(sum y) / d(alpha) = sum(x) over x <= 0 = -8
    np.testing.assert_allclose(act.grads["alpha"], [-8.0])
    optimizer.step()
    np.testing.assert_allclose(act.params["alpha"], [0.25 + 0.8])


def test_prelu_is_saved_and_loaded_with_the_model(tmp_path):
    from blazey.model import Model
    from blazey.model.modules.flow import Input, Output
    from blazey.model.modules.layer import Linear

    np.random.seed(0)
    x = Input(name="x")
    x.link(Linear(3, 4)).link(prelu := PReLU(4)).link(Output(name="y"))
    prelu.params["alpha"][...] = [0.1, 0.2, 0.3, 0.4]
    model = Model(x)
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    np.testing.assert_array_equal(restored.modules["module.activation.prelu.0"].params["alpha"], prelu.params["alpha"])
    data = {"x": np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)}
    np.testing.assert_array_equal(model.forward(data)["y"], restored.forward(data)["y"])

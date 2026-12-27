import math
import warnings

import numpy as np
import pytest

from blazey.model.modules.module import Module
from blazey.model.modules.activation import (
    CELU, ELU, GELU, GLU, SELU, Activation, Clip, Cos, Gaussian, Hardshrink, Hardsigmoid, Hardswish, Hardtanh,
    LeakyReLU, Logit, LogSigmoid, LogSoftmax, Mish, PReLU, ReLU, ReLU6, RReLU, Sigmoid, SiLU, Sin, Snake, Softmax,
    Softmin, Softplus, Softshrink, Softsign, Swish, Tanh, Tanhshrink, Threshold,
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
    "rrelu_fixed": lambda: RReLU(0.2, 0.2),  # lower == upper: deterministic, so gradient checks apply
    "celu": lambda: CELU(),
    "celu_alpha": lambda: CELU(0.5),
    "swish_alias": lambda: Swish(2.0),
    "snake": lambda: Snake(),
    "snake_alpha": lambda: Snake(2.0),
    "hardtanh": lambda: Hardtanh(),
    "threshold": lambda: Threshold(0.1, -2.0),
    "hardshrink": lambda: Hardshrink(),
    "softshrink": lambda: Softshrink(),
    "gaussian": lambda: Gaussian(),
    "softsign": lambda: Softsign(),
    "tanhshrink": lambda: Tanhshrink(),
    "softmin": lambda: Softmin(),
    "softmin_axis_0": lambda: Softmin(axis=0),
    "sin": lambda: Sin(),
    "sin_omega": lambda: Sin(3.0),
    "cos": lambda: Cos(),
    "cos_omega": lambda: Cos(3.0),
    "logit": lambda: Logit(),  # inputs mostly outside (0, 1): covers the clipping, see the Logit tests for the inside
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
    "rrelu_fixed": lambda x: np.where(x >= 0, x, 0.2 * x),
    "celu": lambda x: np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1),
    "celu_alpha": lambda x: np.where(x > 0, x, 0.5 * (np.exp(np.minimum(x, 0) / 0.5) - 1)),
    "swish_alias": lambda x: x * _sigmoid(2.0 * x),
    "snake": lambda x: x + np.sin(x) ** 2,
    "snake_alpha": lambda x: x + np.sin(2.0 * x) ** 2 / 2.0,
    "hardtanh": lambda x: np.minimum(np.maximum(x, -1.0), 1.0),
    "threshold": lambda x: np.where(x > 0.1, x, -2.0),
    "hardshrink": lambda x: np.where(np.abs(x) > 0.5, x, 0.0),
    "softshrink": lambda x: np.sign(x) * np.maximum(np.abs(x) - 0.5, 0.0),
    "gaussian": lambda x: np.exp(-x * x),
    "softsign": lambda x: x / (1 + np.abs(x)),
    "tanhshrink": lambda x: x - np.tanh(x),
    "softmin": lambda x: _softmax(-x, -1),
    "softmin_axis_0": lambda x: _softmax(-x, 0),
    "sin": np.sin,
    "sin_omega": lambda x: np.sin(3.0 * x),
    "cos": np.cos,
    "cos_omega": lambda x: np.cos(3.0 * x),
    "logit": lambda x: (lambda z: np.log(z / (1 - z)))(np.clip(x, 1e-6, 1 - 1e-6)),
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
        (RReLU, "module.activation.rrelu"),
        (CELU, "module.activation.celu"),
        (Swish, "module.activation.swish"),
        (Snake, "module.activation.snake"),
        (Hardtanh, "module.activation.hardtanh"),
        (Threshold, "module.activation.threshold"),
        (Hardshrink, "module.activation.hardshrink"),
        (Softshrink, "module.activation.softshrink"),
        (Gaussian, "module.activation.gaussian"),
        (Softsign, "module.activation.softsign"),
        (Tanhshrink, "module.activation.tanhshrink"),
        (Softmin, "module.activation.softmin"),
        (GLU, "module.activation.glu"),
        (Sin, "module.activation.sin"),
        (Cos, "module.activation.cos"),
        (Logit, "module.activation.logit"),
    ],
)
def test_registration(cls, type):
    assert Module.from_type(type) is cls
    act = cls(0.0, 0.0) if cls is Threshold else cls()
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


def test_special_configs():
    assert RReLU(0.1, 0.3).get_config() == {"lower": 0.1, "upper": 0.3}
    assert CELU(2).get_config() == {"alpha": 2.0}
    assert Swish(2).get_config() == {"beta": 2.0}
    assert Snake(0.5).get_config() == {"alpha": 0.5}
    assert Hardtanh(-2, 2).get_config() == {"low": -2.0, "high": 2.0}
    assert Threshold(1, 0).get_config() == {"threshold": 1.0, "value": 0.0}
    assert Hardshrink(1).get_config() == {"threshold": 1.0}
    assert Softshrink(1).get_config() == {"threshold": 1.0}
    assert Gaussian().get_config() == dict()
    assert Softmin(axis=0).get_config() == {"axis": 0}
    assert Sin(2).get_config() == {"omega": 2.0}
    assert Cos(2).get_config() == {"omega": 2.0}
    assert Logit(1e-3).get_config() == {"eps": 1e-3}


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
        lambda: RReLU(-0.1, 0.2),
        lambda: RReLU(0.3, 0.2),
        lambda: RReLU(0.2, 1.5),
        lambda: CELU(0.0),
        lambda: Snake(-1.0),
        lambda: Hardshrink(-0.1),
        lambda: Softshrink(-0.1),
        lambda: Sin(0.0),
        lambda: Cos(-1.0),
        lambda: Logit(-1e-3),
        lambda: Logit(0.5),
        lambda: GLU(axis=0),
        lambda: GLU(activation=GLU()),
    ],
)
def test_invalid_arguments_raise(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: GELU(approximate=1),
        lambda: PReLU(init="0.25"),
        lambda: Threshold("0", 0.0),
        lambda: Threshold(0.0, None),
        lambda: GLU(axis=1.0),
        lambda: GLU(activation="module.flow.reshape"),  # registered, but not an activation
    ],
)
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


@pytest.mark.parametrize(
    "alias, original",
    [(Hardtanh(-2, 3), Clip(-2, 3)), (Swish(1.5), SiLU(1.5))],
)
def test_aliases_match_the_original(rng, alias, original):
    x = rng.normal(scale=3.0, size=(4, 5))
    np.testing.assert_array_equal(alias.forward(x), original.forward(x))
    assert isinstance(alias, type(original)) and alias.type != original.type


def test_softmin_is_softmax_of_minus_x(rng):
    x = rng.normal(size=(4, 5))
    np.testing.assert_array_equal(Softmin().forward(x), Softmax().forward(-x))
    assert np.allclose(Softmin().forward(x).sum(axis=-1), 1.0)


def test_softshrink_and_hardshrink_differ_only_by_the_shift(rng):
    x = rng.normal(scale=2.0, size=(4, 5))
    hard, soft = Hardshrink(0.5).forward(x), Softshrink(0.5).forward(x)
    np.testing.assert_allclose(hard - soft, np.where(np.abs(x) > 0.5, 0.5 * np.sign(x), 0.0))


def test_celu_has_slope_1_at_zero_for_any_alpha():
    for alpha in (0.1, 1.0, 5.0):
        act = CELU(alpha)
        act.train()
        act.forward(np.array([-1e-9, 1e-9]))
        np.testing.assert_allclose(act.gradients(np.ones(2)), 1.0, atol=1e-6)


def test_sin_and_cos_are_a_quarter_period_apart(rng):
    x = rng.normal(scale=3.0, size=(4, 5))
    np.testing.assert_allclose(Cos(2.0).forward(x), Sin(2.0).forward(x + np.pi / 4))


def test_gaussian_peaks_at_zero():
    np.testing.assert_allclose(Gaussian().forward(np.array([-1.0, 0.0, 1.0])), [math.exp(-1), 1.0, math.exp(-1)])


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


# ---------------------------------------------------------------------- Logit


def test_logit_inverts_sigmoid(rng):
    x = rng.normal(scale=3.0, size=(4, 5))
    np.testing.assert_allclose(Logit().forward(Sigmoid().forward(x)), x, atol=1e-6)


def test_logit_gradients_inside_the_unit_interval(rng):
    errors = check_gradients(Logit(), rng.uniform(0.05, 0.95, size=(4, 5)))
    assert errors["x"] < 1e-6, errors


def test_logit_clips_and_has_zero_gradient_outside():
    act = Logit(1e-3)
    act.train()
    y = act.forward(np.array([-1.0, 0.0, 0.5, 1.0, 2.0]))
    bound = math.log(1e-3 / (1 - 1e-3))
    np.testing.assert_allclose(y, [bound, bound, 0.0, -bound, -bound])
    np.testing.assert_allclose(act.gradients(np.ones(5)), [0.0, 0.0, 4.0, 0.0, 0.0])


def test_logit_default_eps_is_safe_in_float32():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = Logit().forward(np.array([0.0, 1.0], dtype=np.float32))
    assert np.all(np.isfinite(y)) and y.dtype == np.float32


# ---------------------------------------------------------------------- RReLU


def test_rrelu_draws_slopes_in_training(rng):
    act = RReLU(0.1, 0.3)
    act.train()
    x = -np.ones((50, 40))
    slopes = -act.forward(x)
    assert slopes.min() >= 0.1 and slopes.max() <= 0.3 and slopes.std() > 0.01
    np.testing.assert_array_equal(slopes, act.slope)


def test_rrelu_backward_reuses_the_drawn_slopes(rng):
    act = RReLU(0.1, 0.3)
    act.train()
    x = rng.normal(size=(4, 5))
    act.forward(x)
    np.testing.assert_array_equal(act.gradients(np.ones_like(x)), np.where(x >= 0, 1.0, act.slope))


def test_rrelu_is_seeded_by_the_global_generator(rng):
    x = rng.normal(size=(4, 5))
    outputs = []
    for _ in range(2):
        np.random.seed(0)
        act = RReLU()
        act.train()
        outputs.append(act.forward(x))
    np.testing.assert_array_equal(*outputs)


def test_rrelu_uses_the_mean_slope_in_eval(rng):
    x = rng.normal(size=(4, 5))
    np.testing.assert_allclose(RReLU(0.1, 0.3).forward(x), LeakyReLU(0.2).forward(x))


def test_rrelu_float32_slopes_and_clear():
    act = RReLU()
    act.train()
    y = act.forward(-np.ones((2, 3), dtype=np.float32))
    assert y.dtype == act.slope.dtype == np.float32
    act.eval()
    assert act.slope is None


# ---------------------------------------------------------------------- GLU


def _glu(x, gate, axis=-1):
    a, b = np.split(x, 2, axis=axis)
    return a * gate(b)


@pytest.mark.parametrize(
    "act, gate",
    [
        (lambda: GLU(), _sigmoid),
        (lambda: GLU(activation="module.activation.silu"), lambda b: b * _sigmoid(b)),
        (lambda: GLU(activation=GELU()), lambda b: 0.5 * b * (1 + _erf(b / math.sqrt(2)))),
        (lambda: GLU(activation={"type": "module.activation.tanh"}), np.tanh),
    ],
    ids=["glu", "swiglu", "geglu", "tanh_config"],
)
def test_glu_forward_and_gradients(rng, act, gate):
    x = rng.normal(scale=2.0, size=(4, 6))
    y = act().forward(x)
    assert y.shape == (4, 3)
    np.testing.assert_allclose(y, _glu(x, gate))
    errors = check_gradients(act(), x)
    assert errors["x"] < 1e-6, errors


@pytest.mark.parametrize("axis", [1, -2])
def test_glu_axis(rng, axis):
    x = rng.normal(size=(2, 4, 3))
    act = GLU(axis=axis)
    np.testing.assert_allclose(act.forward(x), _glu(x, _sigmoid, axis))
    errors = check_gradients(GLU(axis=axis), x)
    assert errors["x"] < 1e-6, errors


def test_glu_keeps_float32_and_dy(rng):
    act = GLU(activation="module.activation.silu")
    act.train()
    y = act.forward(rng.normal(size=(4, 6)).astype(np.float32))
    dy = np.ones_like(y)
    dx = act.gradients(dy)
    assert y.dtype == dx.dtype == np.float32 and dx.shape == (4, 6)
    np.testing.assert_array_equal(dy, 1.0)


def test_glu_forwards_train_eval_and_clear():
    act = GLU()
    act.train()
    assert act.activation.is_training
    act.forward(np.ones((2, 4)))
    assert act.activation.x is not None
    act.eval()
    assert not act.activation.is_training and act.activation.x is None


def test_glu_rejects_odd_sizes_and_the_batch_axis():
    with pytest.raises(ValueError, match=r"bad#\d+ splits axis -1 in halves, got odd size 5"):
        GLU(name="bad").forward(np.zeros((2, 5)))
    with pytest.raises(ValueError, match="batch axis"):
        GLU(axis=-1).forward(np.zeros(4))


def test_glu_config_round_trip():
    act = GLU(axis=1, activation=SiLU(2.0))
    config = act.get_config()
    assert config == {"axis": 1, "activation": {"type": "module.activation.silu", "beta": 2.0}}
    rebuilt = Module.from_type(act.type)(**config)
    assert isinstance(rebuilt.activation, SiLU) and rebuilt.get_config() == config


def test_glu_is_saved_and_loaded_with_the_model(tmp_path):
    from blazey.model import Model
    from blazey.model.modules.flow import Input, Output
    from blazey.model.modules.layer import Linear

    np.random.seed(0)
    x = Input(name="x")
    x.link(Linear(3, 8)).link(GLU(activation="module.activation.gelu")).link(Linear(4, 2)).link(Output(name="y"))
    model = Model(x)
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    data = {"x": np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)}
    np.testing.assert_array_equal(model.forward(data)["y"], restored.forward(data)["y"])

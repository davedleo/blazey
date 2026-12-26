"""Math activations: Exp, Log, Abs, Reciprocal, Power."""

import json
import warnings

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.activation import Abs, Activation, Exp, Log, Power, Reciprocal
from blazey.model.modules.module import Module
from tests.gradcheck import check_gradients


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def positive(rng, shape=(4, 5)):
    return rng.uniform(0.5, 3.0, size=shape)


def away_from_zero(rng, shape=(4, 5)):
    """Values with |x| in [0.5, 3]: both signs, far from the singularity at 0."""
    return positive(rng, shape) * rng.choice([-1.0, 1.0], size=shape)


# (factory, reference with the same eps, input sampler)
CASES = {
    "exp": (lambda: Exp(), np.exp, lambda rng: rng.normal(size=(4, 5))),
    "log": (lambda: Log(), lambda x: np.log(x + 1e-7), positive),
    "log_plain": (lambda: Log(eps=0), np.log, positive),
    "abs": (lambda: Abs(), np.abs, away_from_zero),
    "reciprocal": (lambda: Reciprocal(), lambda x: 1.0 / (x + np.copysign(1e-7, x)), away_from_zero),
    "reciprocal_plain": (lambda: Reciprocal(eps=0), lambda x: 1.0 / x, away_from_zero),
    "power_2": (lambda: Power(2), np.square, lambda rng: rng.normal(size=(4, 5))),
    "power_3": (lambda: Power(3), lambda x: x ** 3, lambda rng: rng.normal(size=(4, 5))),
    "power_half": (lambda: Power(0.5), lambda x: np.sqrt(x + 1e-7), positive),
    "power_half_plain": (lambda: Power(0.5, eps=0), np.sqrt, positive),
    "power_2_eps": (lambda: Power(2, eps=1e-3), lambda x: (x + np.copysign(1e-3, x)) ** 2, away_from_zero),
    "power_1_7": (lambda: Power(1.7), lambda x: x ** 1.7, positive),
    "power_minus_1": (lambda: Power(-1, eps=0), lambda x: 1.0 / x, away_from_zero),
    "power_minus_2_5": (lambda: Power(-2.5, eps=0), lambda x: x ** -2.5, positive),
}


@pytest.fixture(params=list(CASES))
def case(request):
    return CASES[request.param]


# ---------------------------------------------------------------------- identity and config


@pytest.mark.parametrize(
    "cls, name",
    [(Exp, "exp"), (Log, "log"), (Abs, "abs"), (Reciprocal, "reciprocal")],
)
def test_registration(cls, name):
    assert Module.from_type(f"module.activation.{name}") is cls
    act = cls()
    assert isinstance(act, Activation) and act.family == "activation"
    assert act.params == dict() and act.buffers == dict()


def test_power_registration():
    assert Module.from_type("module.activation.power") is Power
    assert Power(2).family == "activation"


@pytest.mark.parametrize(
    "act, config",
    [
        (Exp(), dict()),
        (Log(), {"eps": 1e-7}),
        (Log(eps=0), {"eps": 0.0}),
        (Reciprocal(eps=1e-3), {"eps": 1e-3}),
        (Power(2), {"p": 2.0, "eps": 0.0}),
        (Power(0.5), {"p": 0.5, "eps": 1e-7}),
        (Power(-1), {"p": -1.0, "eps": 1e-7}),
        (Power(3, eps=1e-4), {"p": 3.0, "eps": 1e-4}),
    ],
)
def test_configs_survive_json(act, config):
    assert act.get_config() == config
    rebuilt = Module.get(json.loads(json.dumps(act.to_config())))
    assert rebuilt.get_config() == config


@pytest.mark.parametrize("cls", [Log, Reciprocal])
@pytest.mark.parametrize("eps", [-1e-7, "1e-7", True])
def test_rejects_invalid_eps(cls, eps):
    with pytest.raises(ValueError, match="eps"):
        cls(eps=eps)


@pytest.mark.parametrize("p", ["2", True, None])
def test_power_rejects_non_number_p(p):
    with pytest.raises(TypeError, match="p must be a number"):
        Power(p)


# ---------------------------------------------------------------------- forward


def test_forward_matches_reference(rng, case):
    factory, reference, sample = case
    x = sample(rng)
    np.testing.assert_allclose(factory().forward(x), reference(x), rtol=1e-12)


def test_forward_does_not_modify_input(rng, case):
    factory, _, sample = case
    x = sample(rng)
    before = x.copy()
    act = factory()
    act.train()
    act.forward(x)
    np.testing.assert_array_equal(x, before)


def test_forward_keeps_float32(rng, case):
    factory, _, sample = case
    assert factory().forward(sample(rng).astype(DTYPE)).dtype == DTYPE


def test_power_covers_square_and_square_root(rng):
    x = rng.normal(size=(4, 5))
    p = positive(rng)
    np.testing.assert_array_equal(Power(2).forward(x), np.square(x))
    np.testing.assert_allclose(Power(0.5).forward(p), np.sqrt(p + 1e-7), rtol=1e-12)
    np.testing.assert_allclose(Power(-1).forward(x), Reciprocal().forward(x), rtol=1e-12)


@pytest.mark.parametrize("p, eps", [(2, 0.0), (0.5, 1e-7), (3, 0.0), (1.7, 0.0), (-1.5, 1e-7), (2, 1e-3)])
def test_power_gradient_paths_agree_with_the_formula(rng, p, eps):
    # The backward picks y / base (eps > 0), base (p = 2) or base ** (p - 1): all must equal p * base^(p - 1)
    x = positive(rng)
    act = Power(p, eps=eps)
    act.train()
    act.forward(x)
    dy = rng.normal(size=x.shape)
    base = x + eps
    np.testing.assert_allclose(act.gradients(dy), dy * p * base ** (p - 1), rtol=1e-10)


def test_power_2_gradient_at_zero_is_zero():
    act = Power(2)
    act.train()
    act.forward(np.zeros(3))
    np.testing.assert_array_equal(act.gradients(np.ones(3)), 0.0)


# ---------------------------------------------------------------------- safety at 0


SINGULAR = {
    "log": lambda: Log(),
    "reciprocal": lambda: Reciprocal(),
    "power_half": lambda: Power(0.5),
    "power_minus_1": lambda: Power(-1),
    "power_minus_2_5": lambda: Power(-2.5),
}


@pytest.mark.parametrize("name", list(SINGULAR))
def test_eps_keeps_forward_and_backward_finite_at_zero(name):
    act = SINGULAR[name]()
    act.train()
    x = np.zeros((2, 3), dtype=DTYPE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # divide by zero and invalid value warnings fail the test
        y = act.forward(x)
        dx = act.gradients(np.ones_like(y))
    assert np.all(np.isfinite(y)) and np.all(np.isfinite(dx))


def test_values_at_zero():
    assert Log().forward(np.zeros(1))[0] == pytest.approx(np.log(1e-7))
    assert Power(0.5).forward(np.zeros(1))[0] == pytest.approx(np.sqrt(1e-7))
    assert Reciprocal().forward(np.zeros(1))[0] == pytest.approx(1e7)


def test_reciprocal_keeps_the_sign_and_is_bounded():
    eps = 1e-3
    x = np.array([-1e-9, -0.0, 0.0, 1e-9, -2.0, 2.0])
    y = Reciprocal(eps=eps).forward(x)
    np.testing.assert_array_equal(np.sign(y), [-1, -1, 1, 1, -1, 1])
    assert np.all(np.abs(y) <= 1.0 / eps)


def test_plain_versions_are_singular_at_zero():
    with np.errstate(divide="ignore"):
        assert np.isneginf(Log(eps=0).forward(np.zeros(1))[0])
        assert np.isinf(Reciprocal(eps=0).forward(np.zeros(1))[0])


# ---------------------------------------------------------------------- backward


def test_gradient_check(rng, case):
    factory, _, sample = case
    errors = check_gradients(factory(), sample(rng))
    assert errors["x"] < 1e-5, errors


def test_gradients_keep_float32(rng, case):
    factory, _, sample = case
    act = factory()
    act.train()
    y = act.forward(sample(rng).astype(DTYPE))
    assert act.gradients(np.ones_like(y)).dtype == DTYPE


def test_gradients_dont_modify_dy(rng, case):
    # Add and Concatenate hand the same dy to several modules: no module may write into it
    factory, _, sample = case
    act = factory()
    act.train()
    y = act.forward(sample(rng))
    dy = rng.normal(size=y.shape)
    before = dy.copy()
    act.gradients(dy)
    np.testing.assert_array_equal(dy, before)


def test_abs_derivative_at_zero_is_zero():
    act = Abs()
    act.train()
    act.forward(np.zeros(3))
    np.testing.assert_array_equal(act.gradients(np.ones(3)), 0.0)

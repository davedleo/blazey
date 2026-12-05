from math import sqrt

import numpy as np
import pytest

from blazey.model.modules.layer.initialization import (
    Constant,
    Gaussian,
    Initializer,
    KaimingNormal,
    KaimingUniform,
    Orthogonal,
    Uniform,
    VarianceScaling,
    XavierNormal,
    XavierUniform,
    Zeros,
)


ALL = [
    Zeros(),
    Constant(0.5),
    Gaussian(1.0, 2.0),
    Uniform(-1.0, 3.0),
    VarianceScaling(2.0, "out", "uniform"),
    XavierNormal(0.5),
    XavierUniform(0.5),
    KaimingNormal(1.0, "out"),
    KaimingUniform(1.0, "avg"),
    Orthogonal(2.0),
]


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


# ---------------------------------------------------------------------- registry and config


@pytest.mark.parametrize("init", ALL, ids=lambda i: i.type)
def test_config_round_trip(init):
    rebuilt = Initializer.get(init.to_config())
    assert type(rebuilt) is type(init)
    assert rebuilt.get_config() == init.get_config()


@pytest.mark.parametrize("init", ALL, ids=lambda i: i.type)
def test_get_from_type_string(init):
    assert type(Initializer.get(init.type)) is type(init)


def test_get_returns_instance_as_is():
    init = Zeros()
    assert Initializer.get(init) is init


def test_get_errors():
    with pytest.raises(KeyError):
        Initializer.get("missing")
    with pytest.raises(TypeError):
        Initializer.get(3)


def test_duplicate_type_raises():
    with pytest.raises(ValueError):
        class Duplicate(Initializer, type="initializer.zeros"):
            def sample(self, shape):
                return np.zeros(shape)


def test_type_needs_initializer_prefix():
    with pytest.raises(ValueError):
        class Unprefixed(Initializer, type="gaussian_test"):
            def sample(self, shape):
                return np.zeros(shape)


@pytest.mark.parametrize("init", ALL, ids=lambda i: i.type)
def test_types_are_prefixed(init):
    assert init.type.startswith("initializer.")
    assert init.root == "initializer"
    assert init.family == "initializer"
    assert Initializer._family == "initializer"


@pytest.mark.parametrize("init", ALL, ids=lambda i: i.type)
def test_call_returns_requested_shape(init):
    assert init.initialize((8, 4, 3, 3)).shape == (8, 4, 3, 3)


# ---------------------------------------------------------------------- fans


@pytest.mark.parametrize(
    "shape, fans",
    [
        ((5, 7), (5, 7)),  # linear (in, out)
        ((8, 4, 3), (12, 24)),  # conv1d (out, in, k)
        ((8, 4, 3, 3), (36, 72)),  # conv2d
        ((8, 4, 3, 3, 3), (108, 216)),  # conv3d
    ],
)
def test_fans(shape, fans):
    assert Initializer._fans(shape) == fans


def test_fans_need_two_dimensions():
    with pytest.raises(ValueError):
        XavierNormal().initialize((10,))


# ---------------------------------------------------------------------- distributions


def test_constant_and_zeros():
    assert np.all(Constant(0.5).initialize((3, 2)) == 0.5)
    assert np.all(Zeros().initialize((3,)) == 0.0)


def test_gaussian_statistics():
    w = Gaussian(1.0, 2.0).initialize((200_000,))
    assert w.mean() == pytest.approx(1.0, abs=0.02)
    assert w.std() == pytest.approx(2.0, rel=0.01)


def test_uniform_bounds():
    w = Uniform(-1.0, 3.0).initialize((200_000,))
    assert w.min() >= -1.0 and w.max() < 3.0
    assert w.mean() == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize(
    "init, expected_std",
    [
        (XavierNormal(), sqrt(2 / (512 + 256))),
        (XavierUniform(), sqrt(2 / (512 + 256))),
        (KaimingNormal(), sqrt(2 / 512)),
        (KaimingUniform(), sqrt(2 / 512)),
        (KaimingNormal(mode="out"), sqrt(2 / 256)),
        (VarianceScaling(3.0, "avg", "normal"), 3.0 / sqrt(384)),
    ],
    ids=lambda x: getattr(x, "type", ""),
)
def test_variance_scaling_std(init, expected_std):
    w = init.initialize((512, 256))
    assert w.mean() == pytest.approx(0.0, abs=0.1 * expected_std)
    assert w.std() == pytest.approx(expected_std, rel=0.02)


def test_uniform_variance_scaling_bound():
    w = XavierUniform().initialize((512, 256))
    r = sqrt(6 / (512 + 256))
    assert np.abs(w).max() <= r


def test_xavier_is_variance_scaling_avg():
    assert XavierNormal(0.7).to_config()["type"] == "initializer.xavier_normal"
    assert XavierNormal(0.7).mode == "avg"


def test_variance_scaling_validation():
    with pytest.raises(ValueError):
        VarianceScaling(mode="sum")
    with pytest.raises(ValueError):
        VarianceScaling(distribution="laplace")


@pytest.mark.parametrize("shape", [(64, 32), (32, 64), (16, 3, 3, 3)])
def test_orthogonal(shape):
    gain = 2.0
    q = Orthogonal(gain).initialize(shape).reshape(shape[0], -1) / gain
    gram = q @ q.T if q.shape[0] <= q.shape[1] else q.T @ q
    assert np.allclose(gram, np.eye(min(q.shape)), atol=1e-6)  # float32 samples: off-diagonals ~1e-7


def test_orthogonal_needs_two_dimensions():
    with pytest.raises(ValueError):
        Orthogonal().initialize((10,))

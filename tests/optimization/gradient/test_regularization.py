import numpy as np
import pytest

from blazey.optimization.gradient.regularization import ElasticNet, L1, L2, Regularizer
from tests.gradcheck import numerical_gradient


@pytest.fixture
def w():
    # Away from 0: L1 is not differentiable there
    w = np.random.default_rng(0).normal(size=(4, 3))
    return w + np.sign(w) * 0.1


REGULARIZERS = [
    L1(gamma=0.1),
    L2(gamma=0.1),
    ElasticNet(l1=0.3, l2=0.7, gamma=0.1),
]


# ---------------------------------------------------------------------- identity and config


@pytest.mark.parametrize("cls, key", [(L1, "regularizer.l1"), (L2, "regularizer.l2"), (ElasticNet, "regularizer.elastic_net")])
def test_registration(cls, key):
    assert Regularizer.from_type(key) is cls
    regularizer = cls()
    assert regularizer.type == key
    assert regularizer.root == "regularizer"
    assert regularizer.family == "regularizer"


def test_get():
    regularizer = L2(gamma=0.5)
    assert Regularizer.get(regularizer) is regularizer
    assert isinstance(Regularizer.get("regularizer.l1"), L1)
    assert Regularizer.get({"type": "regularizer.l2", "gamma": 0.5}).gamma == 0.5
    with pytest.raises(KeyError):
        Regularizer.get("regularizer.unknown")
    with pytest.raises(TypeError):
        Regularizer.get(0.5)


@pytest.mark.parametrize("regularizer", REGULARIZERS, ids=lambda r: r.type)
def test_config_round_trip(regularizer, w):
    rebuilt = Regularizer.get(regularizer.to_config())
    assert type(rebuilt) is type(regularizer)
    assert rebuilt.get_config() == regularizer.get_config()
    np.testing.assert_array_equal(rebuilt.gradient(w), regularizer.gradient(w))


def test_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        L2(gamma=-1.0)
    with pytest.raises(ValueError):
        ElasticNet(l1=-0.1)
    with pytest.raises(ValueError):
        ElasticNet(l1=0.0, l2=0.0, normalize=True)


# ---------------------------------------------------------------------- math


def test_values(w):
    np.testing.assert_allclose(L1(gamma=0.1).function(w), 0.1 * np.abs(w).sum())
    np.testing.assert_allclose(L2(gamma=0.1).function(w), 0.05 * np.sum(w ** 2))
    np.testing.assert_allclose(
        ElasticNet(l1=0.3, l2=0.7, gamma=0.1).function(w),
        0.1 * (0.3 * np.abs(w).sum() + 0.35 * np.sum(w ** 2)),
    )


@pytest.mark.parametrize("regularizer", REGULARIZERS, ids=lambda r: r.type)
def test_gradient(regularizer, w):
    numeric = numerical_gradient(lambda: regularizer.function(w), w)
    np.testing.assert_allclose(regularizer.gradient(w), numeric, atol=1e-6)


def test_l1_subgradient_at_zero():
    np.testing.assert_array_equal(L1(gamma=0.1).gradient(np.zeros(3)), np.zeros(3))


def test_elastic_net_normalize():
    regularizer = ElasticNet(l1=1.0, l2=3.0, normalize=True)
    assert (regularizer.l1, regularizer.l2) == (0.25, 0.75)


def test_forward_evaluation(w):
    assert L2(gamma=0.1).forward(w) is None
    assert L2(gamma=0.1, forward_evaluation=True).forward(w) == L2(gamma=0.1).function(w)

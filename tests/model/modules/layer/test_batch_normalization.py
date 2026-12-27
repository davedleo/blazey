import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.layer import BatchNormalization, Layer
from tests.gradcheck import check_gradients


SHAPES = [(8, 3), (4, 3, 5, 5)]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def batch_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axes = (0, *range(2, x.ndim))
    return x.mean(axis=axes), x.var(axis=axes)


def expand(v: np.ndarray, ndim: int) -> np.ndarray:
    return v.reshape((1, -1) + (1,) * (ndim - 2))


# ---------------------------------------------------------------------- identity and state


def test_registration():
    assert Module.from_type("module.layer.batch_normalization") is BatchNormalization
    layer = BatchNormalization(3)
    assert isinstance(layer, Layer)
    assert layer.root == "module"
    assert layer.family == "layer"


def test_state():
    layer = BatchNormalization(3)
    assert np.all(layer.params["w"] == 1) and np.all(layer.params["b"] == 0)
    assert np.all(layer.buffers["running_mean"] == 0) and np.all(layer.buffers["running_var"] == 1)
    assert all(a.dtype == DTYPE for a in (*layer.params.values(), *layer.buffers.values()))
    assert layer.regularized == set()  # scale and shift are not regularized


@pytest.mark.parametrize("mu", [0.0, -0.1, 1.5])
def test_invalid_mu_raises(mu):
    with pytest.raises(ValueError):
        BatchNormalization(3, mu=mu)


@pytest.mark.parametrize("shape", [(8,), (8, 4), (8, 4, 2, 2)])
def test_wrong_input_raises(rng, shape):
    with pytest.raises(ValueError):
        BatchNormalization(3).forward(rng.normal(size=shape))


# ---------------------------------------------------------------------- training


@pytest.mark.parametrize("shape", SHAPES)
def test_train_normalizes_per_channel(rng, shape):
    layer = BatchNormalization(3)
    layer.train()
    x = rng.normal(loc=5.0, scale=3.0, size=shape)

    mean, var = batch_stats(layer.forward(x))
    assert np.allclose(mean, 0.0, atol=1e-6)
    assert np.allclose(var, 1.0, atol=1e-3)  # eps keeps it slightly below 1


@pytest.mark.parametrize("shape", SHAPES)
def test_train_applies_affine(rng, shape):
    layer = BatchNormalization(3)
    layer.params["w"][...] = [1.0, 2.0, 3.0]
    layer.params["b"][...] = [-1.0, 0.0, 1.0]
    layer.train()
    x = rng.normal(size=shape)

    mean, var = batch_stats(x)
    x_hat = (x - expand(mean, x.ndim)) / np.sqrt(expand(var, x.ndim) + layer.eps)
    expected = expand(layer.params["w"], x.ndim) * x_hat + expand(layer.params["b"], x.ndim)
    assert np.allclose(layer.forward(x), expected, atol=1e-5)


@pytest.mark.parametrize("shape", SHAPES)
def test_train_updates_running_stats(rng, shape):
    mu = 0.3
    layer = BatchNormalization(3, mu=mu)
    layer.train()
    x = rng.normal(loc=2.0, scale=4.0, size=shape)
    layer.forward(x)

    axes = (0, *range(2, x.ndim))
    assert np.allclose(layer.buffers["running_mean"], mu * x.mean(axis=axes), atol=1e-5)
    assert np.allclose(layer.buffers["running_var"], (1 - mu) + mu * x.var(axis=axes, ddof=1), atol=1e-4)


def test_running_stats_keep_references(rng):
    layer = BatchNormalization(3)
    refs = dict(layer.buffers)
    layer.train()
    layer.forward(rng.normal(size=(8, 3)))
    assert all(layer.buffers[k] is refs[k] for k in refs)


def test_train_caches_and_eval_clears(rng):
    layer = BatchNormalization(3)
    layer.train()
    layer.forward(rng.normal(size=(8, 3)))
    assert set(layer.cache) == {"x_hat", "inv_std"}

    layer.eval()
    assert layer.cache == dict()


@pytest.mark.parametrize("shape", SHAPES)
def test_gradients(rng, shape):
    layer = BatchNormalization(3)
    layer.params["w"][...] = rng.normal(size=3)
    layer.params["b"][...] = rng.normal(size=3)
    errors = check_gradients(layer, rng.normal(size=shape))
    assert max(errors.values()) < 1e-6, errors


# ---------------------------------------------------------------------- eval


@pytest.mark.parametrize("shape", SHAPES)
def test_eval_uses_running_stats(rng, shape):
    layer = BatchNormalization(3)
    layer.params["w"][...] = [1.0, 2.0, 3.0]
    layer.params["b"][...] = [-1.0, 0.0, 1.0]
    layer.buffers["running_mean"][...] = [0.5, -1.0, 2.0]
    layer.buffers["running_var"][...] = [1.0, 4.0, 0.25]
    x = rng.normal(size=shape)

    mean, var = layer.buffers["running_mean"], layer.buffers["running_var"]
    expected = expand(layer.params["w"], x.ndim) * (x - expand(mean, x.ndim)) / np.sqrt(expand(var, x.ndim) + layer.eps)
    expected += expand(layer.params["b"], x.ndim)
    assert np.allclose(layer.forward(x), expected, atol=1e-5)


def test_eval_does_not_touch_state(rng):
    layer = BatchNormalization(3)
    before = layer.get_buffers(copy=True)
    layer.forward(rng.normal(size=(8, 3)))

    assert all(np.array_equal(layer.buffers[k], before[k]) for k in before)
    assert layer.cache == dict()


def test_eval_matches_train_on_converged_stats(rng):
    x = rng.normal(loc=1.0, scale=2.0, size=(10_000, 3))
    layer = BatchNormalization(3, mu=1.0)
    layer.train()
    y_train = layer.forward(x)

    layer.eval()
    assert np.allclose(layer.forward(x), y_train, atol=1e-3)  # differ only by the unbiased correction


# ---------------------------------------------------------------------- config


def test_config_round_trip():
    layer = BatchNormalization(3, mu=0.2, eps=1e-3)
    config = layer.get_config()
    assert config == {"num_features": 3, "mu": 0.2, "eps": 1e-3, "affine": True}
    assert BatchNormalization(**config).get_config() == config


# ---------------------------------------------------------------------- affine


def test_without_affine_has_no_params_and_outputs_x_hat(rng):
    layer = BatchNormalization(3, affine=False)
    assert layer.params == layer.grads == dict()
    assert layer.get_config()["affine"] is False
    layer.train()
    y = layer.forward(rng.normal(loc=2.0, scale=3.0, size=(64, 3)))
    np.testing.assert_allclose(y.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(y.std(axis=0), 1.0, atol=1e-3)


def test_without_affine_gradients_and_eval(rng):
    layer = BatchNormalization(3, affine=False)
    errors = check_gradients(layer, rng.normal(size=(6, 3, 2)))
    assert errors["x"] < 1e-6, errors
    layer.eval()
    x = rng.normal(size=(4, 3))
    np.testing.assert_allclose(layer.forward(x), (x - layer.buffers["running_mean"]) / np.sqrt(layer.buffers["running_var"] + 1e-5), rtol=1e-6)


def test_affine_must_be_a_bool():
    with pytest.raises(TypeError):
        BatchNormalization(3, affine=1)

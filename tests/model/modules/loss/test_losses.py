import warnings

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.flow import Input, Output
from blazey.model.modules.layer import Linear
from blazey.model.modules.loss import CrossEntropy, Loss, MSE


# ---------------------------------------------------------------------- base class


def test_base_declarations():
    assert Loss._family == "loss"
    assert Loss._n_inputs is None  # open base: each concrete loss declares its count
    assert Loss._is_sink
    assert Loss not in Module._registry.values()


def test_base_is_abstract():
    with pytest.raises(TypeError):
        Loss()


def test_subclass_must_use_loss_types():
    with pytest.raises(ValueError, match="loss"):
        class Wrong(Loss, type="module.layer.wrong_loss_test"):
            pass


# ---------------------------------------------------------------------- graph


class Half(Loss, type="module.loss.half_test"):
    """0.5 * mean((y_pred - y_true)^2): minimal concrete loss to exercise the base contract."""

    _n_inputs = 2

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        return 0.5 * np.mean((y_pred - y_true) ** 2)

    def gradients(self, dy: None) -> tuple[None, np.ndarray]:
        y_true, y_pred = self.x
        return None, (y_pred - y_true) / y_pred.size


def test_target_first_prediction_second():
    y, pred, loss = Input(), Linear(3, 2), Half()
    y.link(loss)
    pred.link(loss)
    assert loss.prev == [y, pred]


class Masked(Loss, type="module.loss.masked_test"):
    """mean(mask * (y_pred - y_true)^2): a loss with a third component, the mask (no gradient either)."""

    _n_inputs = 3

    def function(self, y_true, y_pred, mask):
        return np.mean(mask * (y_pred - y_true) ** 2)

    def gradients(self, dy):
        y_true, y_pred, mask = self.x
        return None, 2.0 * mask * (y_pred - y_true) / y_pred.size, None


def test_concrete_loss_narrows_inputs():
    loss = Masked()
    for _ in range(3):
        Input().link(loss)
    with pytest.raises(ValueError, match="takes 3 input"):
        Input().link(loss)


def test_loss_with_extra_component_pushes_only_prediction_gradient():
    rng = np.random.default_rng(0)
    y_in, p_in, m_in, loss = Input(), Input(), Input(), Masked()
    for m in (y_in, p_in, m_in):
        m.link(loss)
    for m in (y_in, p_in, m_in, loss):
        m.train()
    t, p = rng.normal(size=(4, 2)), rng.normal(size=(4, 2))
    mask = (rng.random(size=(4, 2)) > 0.5).astype(float)
    loss.forward(y_in.forward(t), p_in.forward(p), m_in.forward(mask))
    loss.backward()
    assert y_in.dy is None and m_in.dy is None
    assert np.allclose(p_in.dy, 2.0 * mask * (p - t) / p.size)


def test_takes_exactly_two_inputs():
    loss = Half()
    Input().link(loss)
    Input().link(loss)
    with pytest.raises(ValueError, match="takes 2 input"):
        Input().link(loss)


def test_cant_feed_other_modules():
    with pytest.raises(ValueError, match="can't feed"):
        Half().link(Output())


def test_backward_starts_chain_and_skips_target():
    rng = np.random.default_rng(0)
    x_in, y_in, lin, loss = Input(), Input(), Linear(3, 2), Half()
    x_in.link(lin)
    y_in.link(loss)
    lin.link(loss)
    for m in (x_in, y_in, lin, loss):
        m.train()

    x = rng.normal(size=(4, 3)).astype(np.float32)
    t = rng.normal(size=(4, 2)).astype(np.float32)
    loss.forward(y_in.forward(t), lin.forward(x_in.forward(x)))

    for m in (loss, lin, y_in, x_in):  # reverse topological order
        m.backward()
    assert y_in.dy is None  # the target received no gradient
    assert np.allclose(lin.dy, (lin.y - t) / t.size)
    assert x_in.dy.shape == x.shape  # the data gradient reached the Input


# ====================================================================== concrete losses


def _log_softmax(x):
    # Reference, valid for moderate logits only
    return np.log(np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True))


def _one_hot(rng, shape):
    labels = rng.integers(0, shape[-1], size=shape[:-1])
    return np.eye(shape[-1])[labels]


def _soft_labels(rng, shape):
    t = rng.random(size=shape)
    return t / t.sum(axis=-1, keepdims=True)


def _numerical_gradient(loss, y_true, y_pred, eps=1e-6):
    """Central differences of the loss value with respect to y_pred (float64)."""
    grad = np.zeros_like(y_pred)
    for i in np.ndindex(y_pred.shape):
        original = y_pred[i]
        y_pred[i] = original + eps
        plus = loss.forward(y_true, y_pred)
        y_pred[i] = original - eps
        minus = loss.forward(y_true, y_pred)
        y_pred[i] = original
        grad[i] = (plus - minus) / (2 * eps)
    return grad


def _backward(loss, y_true, y_pred):
    """Training forward, then the gradients pushed by backward (y_true, y_pred)."""
    loss.clear()
    loss.train()
    value = loss.forward(y_true, y_pred)
    return value, loss.gradients(None)


SHAPES = [(6,), (4, 5), (2, 3, 4)]


# ---------------------------------------------------------------------- identity


@pytest.mark.parametrize("cls, type", [(MSE, "module.loss.mse"), (CrossEntropy, "module.loss.cross_entropy")])
def test_registration(cls, type):
    assert Module.from_type(type) is cls
    loss = cls()
    assert isinstance(loss, Loss)
    assert (loss.type, loss.root, loss.family) == (type, "module", "loss")
    assert cls._n_inputs == 2 and cls._is_sink
    assert loss.params == dict() and loss.buffers == dict() and loss.cache == dict()
    assert Module.from_type(type)(**loss.get_config()).get_config() == loss.get_config() == dict()


# ---------------------------------------------------------------------- MSE


@pytest.mark.parametrize("shape", SHAPES)
def test_mse_matches_reference(shape):
    rng = np.random.default_rng(0)
    t, p = rng.normal(size=shape), rng.normal(size=shape)
    assert np.isclose(MSE().forward(t, p), np.mean((p - t) ** 2))


def test_mse_is_zero_on_perfect_prediction():
    t = np.random.default_rng(0).normal(size=(4, 5))
    assert MSE().forward(t, t.copy()) == 0.0


def test_mse_square_batch_is_a_scalar():
    # The case np.dot would get wrong (matrix product): vdot always flattens
    rng = np.random.default_rng(0)
    t, p = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
    value = MSE().forward(t, p)
    assert np.ndim(value) == 0 and np.isclose(value, np.mean((p - t) ** 2))


@pytest.mark.parametrize("shape", SHAPES)
def test_mse_gradients(shape):
    rng = np.random.default_rng(1)
    t, p = rng.normal(size=shape), rng.normal(size=shape)
    loss = MSE()
    _, (dt, dp) = _backward(loss, t, p)
    assert dt is None
    np.testing.assert_allclose(dp, _numerical_gradient(loss, t, p), rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------- CrossEntropy


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("labels", [_one_hot, _soft_labels])
def test_cross_entropy_matches_reference(shape, labels):
    rng = np.random.default_rng(0)
    t, x = labels(rng, shape), rng.normal(size=shape)
    n = x.size // shape[-1]
    assert np.isclose(CrossEntropy().forward(t, x), -(t * _log_softmax(x)).sum() / n)


def test_cross_entropy_one_hot_is_negative_log_likelihood():
    x = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, -1.0]])
    t = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    p = np.exp(_log_softmax(x))
    assert np.isclose(CrossEntropy().forward(t, x), -(np.log(p[0, 0]) + np.log(p[1, 2])) / 2)


def test_cross_entropy_uniform_logits_is_log_classes():
    t = _one_hot(np.random.default_rng(0), (8, 10))
    assert np.isclose(CrossEntropy().forward(t, np.zeros((8, 10))), np.log(10))


def test_cross_entropy_is_shift_invariant():
    rng = np.random.default_rng(0)
    t, x = _one_hot(rng, (4, 5)), rng.normal(size=(4, 5))
    assert np.isclose(CrossEntropy().forward(t, x), CrossEntropy().forward(t, x + 1000.0))


def test_cross_entropy_extreme_logits_are_stable():
    x = np.array([[-1000.0, 0.0, 1000.0], [1000.0, -1000.0, 0.0]], dtype=DTYPE)
    t = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=DTYPE)  # first row: confidently wrong
    loss = CrossEntropy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # overflow, divide by zero and invalid value warnings fail the test
        value, (_, dx) = _backward(loss, t, x)
    assert np.isfinite(value) and np.all(np.isfinite(dx))
    assert np.isclose(value, 2000.0 / 2)  # -log_softmax of the target: 2000 for row 0, 0 for row 1


@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 4)])
@pytest.mark.parametrize("labels", [_one_hot, _soft_labels])
def test_cross_entropy_gradients(shape, labels):
    rng = np.random.default_rng(1)
    t, x = labels(rng, shape), rng.normal(size=shape)
    loss = CrossEntropy()
    _, (dt, dx) = _backward(loss, t, x)
    assert dt is None
    np.testing.assert_allclose(dx, _numerical_gradient(loss, t, x), rtol=1e-5, atol=1e-8)


def test_cross_entropy_gradient_is_softmax_minus_target():
    rng = np.random.default_rng(0)
    t, x = _one_hot(rng, (4, 5)), rng.normal(size=(4, 5))
    _, (_, dx) = _backward(CrossEntropy(), t, x)
    np.testing.assert_allclose(dx, (np.exp(_log_softmax(x)) - t) / 4)
    np.testing.assert_allclose(dx.sum(axis=-1), 0.0, atol=1e-12)  # targets sum to 1: rows of dx sum to 0


def test_cross_entropy_caches_softmax_only_in_training():
    rng = np.random.default_rng(0)
    t, x = _one_hot(rng, (4, 5)), rng.normal(size=(4, 5))
    loss = CrossEntropy()
    loss.forward(t, x)
    assert loss.cache == dict()

    loss.train()
    loss.forward(t, x)
    np.testing.assert_allclose(loss.cache["p"], np.exp(_log_softmax(x)))
    loss.clear()
    assert loss.cache == dict()

    loss.forward(t, x)
    loss.eval()
    assert loss.cache == dict()


# ---------------------------------------------------------------------- shared behaviour


@pytest.mark.parametrize("cls", [MSE, CrossEntropy])
def test_inputs_are_not_modified(cls):
    rng = np.random.default_rng(0)
    t, x = _one_hot(rng, (4, 5)), rng.normal(size=(4, 5))
    t.flags.writeable = False  # any write raises, as with the read-only views of Input
    x.flags.writeable = False
    _backward(cls(), t, x)


@pytest.mark.parametrize("cls", [MSE, CrossEntropy])
def test_float32_value_and_gradient(cls):
    rng = np.random.default_rng(0)
    t, x = _one_hot(rng, (4, 5)).astype(DTYPE), rng.normal(size=(4, 5)).astype(DTYPE)
    value, (_, dx) = _backward(cls(), t, x)
    assert value.dtype == DTYPE and dx.dtype == DTYPE


@pytest.mark.parametrize("cls", [MSE, CrossEntropy])
def test_graph_backward_reaches_the_data(cls):
    """Input(x) -> Linear -> loss <- Input(y): the Linear weights get the numerical gradient, y nothing."""
    rng = np.random.default_rng(0)
    x_in, y_in, lin, loss = Input(), Input(), Linear(3, 4), cls()
    x_in.link(lin)
    y_in.link(loss)
    lin.link(loss)
    lin.load_params({"w": rng.normal(size=(3, 4)), "b": rng.normal(size=4)})
    order = [x_in, y_in, lin, loss]

    x, t = rng.normal(size=(5, 3)).astype(DTYPE), _one_hot(rng, (5, 4)).astype(DTYPE)
    for m in order:
        m.train()
    loss.forward(y_in.forward(t), lin.forward(x_in.forward(x)))
    for m in reversed(order):
        m.backward()
    assert y_in.dy is None and x_in.dy.shape == x.shape

    # Numerical gradient of the weights, in float64 outside the graph
    w, b = lin.params["w"].astype(np.float64), lin.params["b"].astype(np.float64)
    ref = cls()
    expected = np.zeros_like(w)
    for i in np.ndindex(w.shape):
        wp, wm = w.copy(), w.copy()
        wp[i] += 1e-6
        wm[i] -= 1e-6
        expected[i] = (ref.forward(t, x @ wp + b) - ref.forward(t, x @ wm + b)) / 2e-6
    np.testing.assert_allclose(lin.grads["w"], expected, rtol=1e-3, atol=1e-5)

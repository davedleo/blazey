import numpy as np
import pytest

from blazey.model.modules.module import Module
from blazey.model.modules.flow import Input, Output
from blazey.model.modules.layer import Linear
from blazey.model.modules.loss import Loss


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

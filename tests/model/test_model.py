import numpy as np
import pytest

import blazey
from blazey.model import Graph, Model
from blazey.model.modules.activation import ReLU, Softmax, Tanh
from blazey.model.modules.flow import Input, Output
from blazey.model.modules.layer import BatchNormalization, Linear
from blazey.model.modules.loss import CrossEntropy, MSE
from tests.gradcheck import numerical_gradient


def _softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def classifier(loss_name="loss", out_name="probs", hidden=Tanh):
    """
    x -> linear -> batch_norm -> hidden -> linear -+-> cross_entropy <- y
                                                   +-> softmax -> output
    """
    x, y = Input(name="x"), Input(name="y")
    l1, bn, act, l2 = Linear(4, 6), BatchNormalization(6), hidden(), Linear(6, 3)
    loss, softmax, out = CrossEntropy(name=loss_name), Softmax(), Output(name=out_name)
    x.link(l1).link(bn).link(act).link(l2)
    y.link(loss)
    l2.link(loss)
    l2.link(softmax).link(out)
    return Model([x, y]), locals()


def batch(rng, n=5):
    x = rng.normal(size=(n, 4))
    y = np.eye(3)[rng.integers(0, 3, size=n)]
    return {"x": x, "y": y}


def to_float64(model):
    """Params and grads in float64 for finite differences (float32 is too coarse)."""
    for m in model.modules.values():
        for state in (m.params, m.grads):
            for k in state:
                state[k] = state[k].astype(np.float64)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ---------------------------------------------------------------------- construction


def test_exported_and_wraps_a_graph():
    model, _ = classifier()
    assert blazey.model.Model is Model
    assert isinstance(model.graph, Graph)
    assert model.modules is model.graph.modules
    assert repr(model) == "Model(name=None, inputs=['x', 'y'], modules=9)"


def test_result_names_fall_back_to_keys(rng):
    model, _ = classifier(loss_name=None, out_name=None)
    results = model.forward(batch(rng))
    assert set(results) == {"module.loss.cross_entropy.0", "module.flow.output.0"}


def test_duplicate_result_names_raise():
    with pytest.raises(ValueError, match="unique"):
        classifier(loss_name="same", out_name="same")


def test_graph_validation_applies():
    x = Input(name="x")
    x.link(ReLU())  # dangling
    with pytest.raises(ValueError, match="feeds nothing"):
        Model(x)


# ---------------------------------------------------------------------- forward


def test_forward_training_returns_losses_and_outputs(rng):
    model, m = classifier()
    model.train()
    data = batch(rng)
    results = model.forward(data)
    assert set(results) == {"loss", "probs"}

    # Recompute by hand from the cached intermediates
    logits = m["l2"].y
    assert np.allclose(results["probs"], _softmax(logits), atol=1e-6)
    expected = -(data["y"] * np.log(_softmax(logits.astype(np.float64)))).sum() / len(logits)
    assert np.isclose(results["loss"], expected, rtol=1e-5)


def test_forward_inference_skips_the_loss_branch(rng):
    model, m = classifier()
    model.eval()
    results = model.forward({"x": batch(rng)["x"]})
    assert set(results) == {"probs"}
    assert np.allclose(results["probs"].sum(axis=-1), 1.0, atol=1e-6)


def test_validation_loss_in_eval_mode(rng):
    model, _ = classifier()
    model.eval()
    results = model.forward(batch(rng))
    assert set(results) == {"loss", "probs"}
    assert all(m.x is None and m.y is None for m in model.modules.values())  # nothing cached
    with pytest.raises(RuntimeError, match="training mode"):
        model.backward()


def test_forward_unknown_input_raises(rng):
    model, _ = classifier()
    with pytest.raises(KeyError, match="unknown inputs"):
        model.forward({"x": batch(rng)["x"], "z": np.zeros(3)})


def test_forward_nothing_to_compute_raises(rng):
    model, _ = classifier()
    with pytest.raises(ValueError, match="nothing to compute"):
        model.forward({"y": batch(rng)["y"]})


def test_outputs_are_read_only_and_inputs_untouched(rng):
    model, _ = classifier()
    model.train()
    data = batch(rng)
    before = {k: v.copy() for k, v in data.items()}
    results = model.forward(data)
    model.backward()
    with pytest.raises(ValueError):
        results["probs"][0, 0] = 1.0
    assert all(np.array_equal(data[k], before[k]) for k in data)


# ---------------------------------------------------------------------- modes


def test_train_and_eval_propagate(rng):
    model, _ = classifier()
    model.train()
    assert model.is_training and all(m.is_training for m in model.modules.values())
    model.forward(batch(rng))
    model.eval()
    assert not model.is_training and not any(m.is_training for m in model.modules.values())
    assert all(m.x is None for m in model.modules.values())


# ---------------------------------------------------------------------- backward


def test_backward_without_forward_raises():
    model, _ = classifier()
    model.train()
    with pytest.raises(RuntimeError, match="training mode"):
        model.backward()


def test_backward_after_inference_forward_raises(rng):
    model, _ = classifier()
    model.train()
    model.forward({"x": batch(rng)["x"]})
    with pytest.raises(RuntimeError, match="no loss"):
        model.backward()


@pytest.mark.parametrize("hidden", [Tanh, ReLU])
def test_gradients_match_finite_differences(rng, hidden):
    """Every parameter of the model, and the data gradient, against central differences of the loss."""
    model, m = classifier(hidden=hidden)
    to_float64(model)
    model.train()
    data = batch(rng)

    model.zero_grads()
    model.forward(data)
    model.backward()

    def loss():
        return float(model.forward(data)["loss"])

    for key, module in model.modules.items():
        for k, g in module.grads.items():
            expected = numerical_gradient(loss, module.params[k])
            np.testing.assert_allclose(g, expected, rtol=1e-5, atol=1e-7, err_msg=f"{key}.{k}")

    model.forward(data)
    model.backward()  # restore the dy of the inputs (the loop above ran forwards only)
    np.testing.assert_allclose(m["x"].dy, numerical_gradient(loss, data["x"]), rtol=1e-5, atol=1e-7)
    assert m["y"].dy is None  # the target receives no gradient


def test_multiple_losses_sum_at_the_shared_trunk(rng):
    """x -> trunk -> {head1 -> mse <- y1, head2 -> mse <- y2}: trunk gradient = sum of both heads."""
    def build():
        np.random.seed(0)
        x, y1, y2 = Input(name="x"), Input(name="y1"), Input(name="y2")
        trunk, h1, h2 = Linear(4, 4), Linear(4, 2), Linear(4, 3)
        l1, l2 = MSE(name="l1"), MSE(name="l2")
        x.link(trunk)
        y1.link(l1)
        trunk.link(h1).link(l1)
        y2.link(l2)
        trunk.link(h2).link(l2)
        return Model([x, y1, y2]), trunk

    data = {"x": rng.normal(size=(5, 4)), "y1": rng.normal(size=(5, 2)), "y2": rng.normal(size=(5, 3))}
    grads = dict()
    for fed in (("x", "y1"), ("x", "y2"), ("x", "y1", "y2")):
        model, trunk = build()
        model.train()
        model.forward({k: data[k] for k in fed})
        model.backward()
        grads[fed] = trunk.grads["w"].copy()
    np.testing.assert_allclose(grads[("x", "y1", "y2")], grads[("x", "y1")] + grads[("x", "y2")], rtol=1e-5)


def test_gradient_accumulation_over_micro_batches(rng):
    model, m = classifier(hidden=ReLU)
    model.train()
    a, b = batch(rng), batch(rng)

    def grads_of(*batches):
        model.zero_grads()
        for data in batches:
            model.forward(data)
            model.backward()
        return {k: {p: g.copy() for p, g in mod.grads.items()} for k, mod in model.modules.items()}

    ga, gb, gab = grads_of(a), grads_of(b), grads_of(a, b)
    for k in gab:
        for p in gab[k]:
            np.testing.assert_allclose(gab[k][p], ga[k][p] + gb[k][p], rtol=1e-4, atol=1e-6)


def test_dy_is_reset_between_steps(rng):
    # Same step twice with zero_grads in between: identical grads (no stale dy carried over)
    model, m = classifier()
    model.train()
    data = batch(rng)
    results = list()
    for _ in range(2):
        model.zero_grads()
        model.forward(data)
        model.backward()
        results.append(m["l1"].grads["w"].copy())
    np.testing.assert_allclose(results[0], results[1], rtol=1e-6)


def test_backward_twice_doubles_gradients(rng):
    # dy is reset at the start of every backward, so repeating it adds exactly the same gradients
    model, m = classifier()
    model.train()
    model.forward(batch(rng))
    model.zero_grads()
    model.backward()
    once = m["l1"].grads["w"].copy()
    model.backward()
    np.testing.assert_allclose(m["l1"].grads["w"], 2 * once, rtol=1e-5)


def test_zero_grads_resets_every_module(rng):
    model, _ = classifier()
    model.train()
    model.forward(batch(rng))
    model.backward()
    model.zero_grads()
    assert all(not g.any() for m in model.modules.values() for g in m.grads.values())

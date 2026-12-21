import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.layer import Linear
from blazey.optimization import Optimizer, StochasticGradientDescent
from blazey.optimization.gradient.regularization import L2


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


def make_modules() -> dict:
    np.random.seed(0)
    return {"linear.0": Linear(4, 3), "linear.1": Linear(3, 2)}


def fill_grads(modules: dict, rng: np.random.Generator):
    """Random gradients, as if a backward pass had just run."""
    for module in modules.values():
        for g in module.grads.values():
            g[...] = rng.normal(size=g.shape)


def reference_sgd(w, grads, lr, beta=0.0, dampening=0.0, nesterov=False, weight_decay=0.0, decoupled=False):
    """torch.optim.SGD written out step by step (weight_decay = coupled L2), float64."""
    w = w.astype(np.float64)
    buffer = None
    for g in grads:
        if decoupled:
            w = w - lr * weight_decay * w
        elif weight_decay:
            g = g + weight_decay * w
        if beta:
            buffer = g.copy() if buffer is None else beta * buffer + (1 - dampening) * g
            g = g + beta * buffer if nesterov else buffer
        w = w - lr * g
    return w


CONFIGS = [
    dict(),
    dict(beta=0.9),
    dict(beta=0.9, dampening=0.5),
    dict(beta=0.9, nesterov=True),
    dict(beta=0.9, weight_decay=0.1),
    dict(beta=0.9, nesterov=True, weight_decay=0.1, decoupled=True),
]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: ",".join(c) or "plain")
def test_matches_reference(config):
    modules = make_modules()
    weight_decay = config.pop("weight_decay", 0.0)
    decoupled = config.pop("decoupled", False)
    optimizer = StochasticGradientDescent(
        modules,
        lr=0.1,
        regularizer=L2(gamma=weight_decay) if weight_decay else None,
        decouple_regularization=decoupled,
        **config,
    )

    initial = {p["key"]: p["param"].copy() for p in optimizer.params}
    history = {p["key"]: list() for p in optimizer.params}
    rng = np.random.default_rng(1)
    for _ in range(5):
        fill_grads(modules, rng)
        for p in optimizer.params:
            history[p["key"]].append(p["grad"].astype(np.float64))
        optimizer.step()

    assert optimizer.steps == 5
    for p in optimizer.params:
        decay = weight_decay if p["regularized"] else 0.0  # biases are never regularized
        expected = reference_sgd(initial[p["key"]], history[p["key"]], 0.1, weight_decay=decay, decoupled=decoupled, **config)
        assert p["param"].dtype == DTYPE
        np.testing.assert_allclose(p["param"], expected, rtol=1e-5, atol=1e-6)


def test_updates_modules_in_place():
    modules = make_modules()
    w = modules["linear.0"].params["w"]
    optimizer = StochasticGradientDescent(modules, lr=0.1)
    fill_grads(modules, np.random.default_rng(1))
    expected = w - 0.1 * modules["linear.0"].grads["w"]

    optimizer.step()
    assert modules["linear.0"].params["w"] is w
    np.testing.assert_allclose(w, expected)


def test_no_momentum_keeps_no_state():
    modules = make_modules()
    optimizer = StochasticGradientDescent(modules, lr=0.1)
    fill_grads(modules, np.random.default_rng(1))
    optimizer.step()
    assert all(state == dict() for state in optimizer.state.values())


def test_does_not_modify_grads():
    modules = make_modules()
    optimizer = StochasticGradientDescent(modules, lr=0.1, beta=0.9, nesterov=True, regularizer=L2(gamma=0.1))
    fill_grads(modules, np.random.default_rng(1))
    grads = [p["grad"].copy() for p in optimizer.params]
    optimizer.step()
    optimizer.step()
    for p, g in zip(optimizer.params, grads):
        np.testing.assert_array_equal(p["grad"], g)


def test_zero_grads():
    modules = make_modules()
    optimizer = StochasticGradientDescent(modules)
    fill_grads(modules, np.random.default_rng(1))
    optimizer.zero_grads()
    assert all(np.all(g == 0) for module in modules.values() for g in module.grads.values())


def test_resume_from_state():
    """Stopping after 3 steps and resuming from get_state gives the same params as an uninterrupted run."""
    grads_rng = np.random.default_rng(1)
    grads = [[grads_rng.normal(size=p.shape) for m in make_modules().values() for p in m.params.values()] for _ in range(6)]

    def run(optimizer, steps):
        for step in steps:
            for p, g in zip(optimizer.params, grads[step]):
                p["grad"][...] = g
            optimizer.step()

    full = StochasticGradientDescent(make_modules(), lr=0.1, beta=0.9)
    run(full, range(6))

    first = StochasticGradientDescent(make_modules(), lr=0.1, beta=0.9)
    run(first, range(3))
    resumed = StochasticGradientDescent({}, lr=0.1, beta=0.9)
    resumed.params = first.params  # same modules, new optimizer
    resumed.load_state(first.get_state())
    run(resumed, range(3, 6))

    assert resumed.steps == 6
    for a, b in zip(full.params, resumed.params):
        np.testing.assert_array_equal(a["param"], b["param"])


def test_config_round_trip():
    optimizer = StochasticGradientDescent(
        make_modules(), lr=0.05, beta=0.9, nesterov=True, regularizer=L2(gamma=0.1), decouple_regularization=True
    )
    config = optimizer.get_config()
    rebuilt = Optimizer.from_type(optimizer.type)(make_modules(), **config)
    assert rebuilt.get_config() == config
    assert isinstance(rebuilt.regularizer, L2)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(lr=0.0),
        dict(beta=1.0),
        dict(beta=-0.1),
        dict(dampening=1.5),
        dict(nesterov=True),  # no momentum
        dict(beta=0.9, dampening=0.1, nesterov=True),
    ],
)
def test_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        StochasticGradientDescent(make_modules(), **kwargs)


def test_reduces_loss():
    """Least squares on a Linear layer: a few steps with momentum must lower the loss."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 4)).astype(DTYPE)
    y = x @ rng.normal(size=(4, 1)).astype(DTYPE)
    layer = Linear(4, 1)
    layer.train()
    optimizer = StochasticGradientDescent({"linear": layer}, lr=0.05, beta=0.9)

    losses = list()
    for _ in range(50):
        r = layer.forward(x) - y
        losses.append(float(np.mean(r ** 2)))
        optimizer.zero_grads()
        layer.gradients(2 * r / len(x))
        optimizer.step()

    assert losses[-1] < 0.01 * losses[0]
